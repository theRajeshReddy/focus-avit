"""Guarded Cutie improvement: keep frozen planner and encoder, modify memory policies locally."""
import argparse,hashlib,json,sys,time,types
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
HERE=Path(__file__).resolve().parent
import long_boundary as LB
P=LB.P;H=P.H
from cutie.model.utils.memory_utils import get_similarity,do_softmax
ARMS=('strict','sensory_all','sensory_selective','adaptive_area','stable_retry','partial')
SEED=42

def measurement(prob):
    hard=prob>.5
    areas=hard.sum((0,2,3))
    conf=(prob*hard).sum((0,2,3))/areas.clamp_min(1)
    return hard,areas,conf

def split_for_subset(memory,accepted):
    """Partition existing shared FIFO buckets only on partial writes; preserve per-object histories."""
    assert not memory.use_long_term
    store=memory.work_mem
    assert not store.save_usage and not store.save_selection
    keep=set(accepted)
    for bid,objects in list(store.buckets.items()):
        yes=[o for o in objects if o in keep];no=[o for o in objects if o not in keep]
        if not yes or not no:continue
        new=store.global_bucket_id;store.global_bucket_id+=1
        assert new not in store.buckets
        store.buckets[bid]=yes;store.buckets[new]=no
        # Existing tensors are read-only here; subsequent appends/FIFO use new tensors.
        store.k[new]=store.k[bid]
        store.s[new]=store.s[bid]
        store.perm_end_pt[new]=store.perm_end_pt[bid]
    validate_store(memory)

def validate_store(memory):
    store=memory.work_mem
    objects=[]
    for bid,bucket in store.buckets.items():
        objects.extend(bucket);n=store.k[bid].shape[-1]
        assert 0<store.perm_end_pt[bid]<=n
        assert store.s[bid].shape[-1]==n
        assert all(store.v[o].shape[-1]==n for o in bucket)
    assert len(objects)==len(set(objects)) and set(objects)==set(store.v)

def joint_split_read(memory,pix_feat,query_key,selection,last_mask,network):
    """Per-bucket affinities, followed by a joint all-object fusion/transformer readout."""
    assert not memory.use_long_term and not memory.save_aux
    if len(memory.work_mem.buckets)==1:
        from cutie.inference.memory_manager import MemoryManager
        return MemoryManager.read(memory,pix_feat,query_key,selection,last_mask,network)
    h,w=pix_feat.shape[-2:];bs=pix_feat.shape[0]
    q=query_key.flatten(start_dim=2);sel=selection.flatten(start_dim=2)
    all_visual={}
    for bid,bucket in memory.work_mem.buckets.items():
        sim=get_similarity(memory.work_mem.key[bid],memory.work_mem.shrinkage[bid],q,sel)
        affinity=do_softmax(sim,top_k=memory.top_k,inplace=True)
        values=memory._get_visual_values_by_ids(bucket)
        visual=memory._readout(affinity,values).view(bs,len(bucket),memory.CV,h,w)
        for i,oid in enumerate(bucket):all_visual[oid]=visual[:,i]
    ids=memory.object_manager.all_obj_ids
    visual=memory.object_manager.realize_dict(all_visual)
    sensory=memory.get_sensory(ids)
    fused=network.pixel_fusion(pix_feat,visual,sensory,last_mask)
    obj=memory._get_object_mem_by_ids(ids)
    out,_=network.readout_query(fused,obj.unsqueeze(2) if obj is not None else None)
    return {oid:out[:,i] for i,oid in enumerate(ids)}

class GuardCore(H.InferenceCore):
    def __init__(self,*a,mode='strict',**kw):
        super().__init__(*a,**kw)
        self.mode=mode
        self.anchor_areas=None
        self.ref_area=None
        self.memory_events=[]
        self.sensory_events=[]
        self.prev_hard=None
        self.prev_conf=None
        self.last_conf=None
        self.overlap=None
        self.last_object_writes=None
        assert not self.memory.use_long_term and self.mem_every==5
    def _segment(self,key,selection,pix_feat,ms_features,update_sensory=True):
        gap=self.curr_ti-self.last_mem_ti
        stale=gap>self.mem_every
        remedy=stale and self.mode in ('sensory_all','sensory_selective','stable_retry','partial')
        old=self.memory.sensory.copy() if remedy and self.mode!='sensory_all' else None
        prob=super()._segment(key,selection,pix_feat,ms_features,update_sensory=update_sensory or remedy)
        hard,areas,conf=measurement(prob[None,1:])
        if self.prev_hard is None:overlap=torch.ones_like(conf)
        else:
            inter=(hard&self.prev_hard).sum((0,2,3))
            union=(hard|self.prev_hard).sum((0,2,3))
            overlap=inter/union.clamp_min(1)
        self.overlap=overlap.detach()
        self.last_conf=self.prev_conf
        self.prev_conf=conf.detach()
        self.prev_hard=hard.detach()
        if remedy:
            reliable=(areas>=.2*self.anchor_areas.clamp_min(1))&(conf>=.85)
            applied=[True]*len(reliable) if self.mode=='sensory_all' else reliable.tolist()
            if old is not None:
                for i,oid in enumerate(self.object_manager.all_obj_ids):
                    if not applied[i]:self.memory.sensory[oid]=old[oid]
            self.sensory_events.append(dict(frame=self.curr_ti,gap=gap,areas=areas.tolist(),confidence=conf.tolist(),applied=applied))
        return prob

    def _add_memory(self,image,pix_feat,prob,key,shrinkage,selection,*,is_deep_update=True,force_permanent=False):
        hard,areas,conf=measurement(prob)
        ids=self.object_manager.all_obj_ids
        gap=self.curr_ti-self.last_mem_ti
        if self.curr_ti==0:
            self.anchor_areas=areas.detach().clone()
            self.ref_area=self.anchor_areas.float().clone()
            self.last_object_writes=[0]*len(ids)
            self.prev_hard=hard.detach()
            self.prev_conf=conf.detach()
        static=(areas>=.2*self.anchor_areas.clamp_min(1))&(conf>=.85)
        threshold=.2*self.anchor_areas.float()
        if self.mode=='adaptive_area':
            threshold=.2*torch.maximum(.4*self.anchor_areas.float(),self.ref_area)
        reliable=(areas>=threshold.clamp_min(.2))&(conf>=.85)
        chosen=[];reason='skip'
        if self.curr_ti==0 or bool(reliable.all()):
            chosen=list(ids);reason='anchor' if self.curr_ti==0 else 'strict' if bool(static.all()) else 'adaptive_area'
        elif self.mode=='stable_retry' and gap>=15 and self.overlap is not None and self.last_conf is not None:
            moderate=(areas>=.08*self.anchor_areas.clamp_min(1))&(conf>=.75)&(self.last_conf>=.70)&(self.overlap>=.5)
            if bool(moderate.all()):chosen=list(ids);reason='stable_retry'
        elif self.mode=='partial' and bool(static.any()):
            chosen=[oid for i,oid in enumerate(ids) if bool(static[i])];reason='partial'
        if chosen and len(chosen)==len(ids):
            super()._add_memory(image,pix_feat,prob,key,shrinkage,selection,is_deep_update=is_deep_update,force_permanent=force_permanent)
            if self.mode=='adaptive_area' and self.curr_ti>0:
                self.ref_area=.9*self.ref_area+.1*areas.float()
        elif chosen:
            assert self.mode=='partial' and self.curr_ti>0 and not force_permanent
            split_for_subset(self.memory,chosen)
            self.memory.read=types.MethodType(joint_split_read,self.memory)
            self.memory.initialize_sensory_if_needed(key,ids)
            msk,sensory,obj,_=self.network.encode_mask(image,pix_feat,self.memory.get_sensory(ids),prob,
                        deep_update=is_deep_update,chunk_size=self.chunk_size,need_weights=self.save_aux)
            indices=[ids.index(o) for o in chosen]
            self.memory.add_memory(key,shrinkage,msk[:,indices],obj[:,indices] if obj is not None else None,chosen,
                                   selection=selection,as_permanent='first')
            self.last_mem_ti=self.curr_ti
            if is_deep_update:self.memory.update_sensory(sensory[:,indices],chosen)
            validate_store(self.memory)
        for oid in chosen:self.last_object_writes[ids.index(oid)]=self.curr_ti
        self.memory_events.append(dict(frame=self.curr_ti,event='write' if chosen else 'skip_write',
            reason=reason,areas=areas.tolist(),confidence=conf.tolist(),threshold=threshold.tolist(),static_reliable=static.tolist(),
            accepted_ids=chosen,ids=list(ids),gap=gap,overlap=self.overlap.tolist() if self.overlap is not None else [],
            previous_confidence=self.last_conf.tolist() if self.last_conf is not None else [],
            last_object_writes=self.last_object_writes.copy(),buckets=[list(b) for b in self.memory.work_mem.buckets.values()]))
@torch.inference_mode()
def run(mode,images,initial):
    ids,first=P.init_video(images[0],initial)
    proc=GuardCore(H.net,cfg=H.cfg,mode=mode);proc.max_internal_size=-1
    preds=[];steps=[];host=[]
    torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();base=torch.cuda.memory_allocated()
    for i,im in enumerate(images):
        start=time.perf_counter();t=P.image_tensor(im);torch.cuda.synchronize();t0=time.perf_counter()
        if i==0:
            out=proc.step(t,mask=first,objects=ids);pred=first
        else:
            out=proc.step(t);pred=proc.output_prob_to_mask(out).long()
        H.enc.planner.observe(pred,None if i==0 else out)
        torch.cuda.synchronize();steps.append(1000*(time.perf_counter()-t0))
        if i:H.enc.set_prev_mask(pred)
        preds.append(pred.cpu().numpy().astype(np.uint8));host.append(1000*(time.perf_counter()-start))
    r=P.result(preds,steps,host,base,proc.memory_events)
    r['sensory_events']=proc.sensory_events
    return r
