"""Exact-policy latency optimization for selective object memory."""
import argparse,hashlib,json,math,sys,time,types
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
HERE=Path(__file__).resolve().parent
import guard_v2 as G
P=G.P;H=G.H;LB=G.LB
from cutie.model.utils.memory_utils import do_softmax
ARMS=('reference','lazy','cached')

class CacheReader:
    """Cache only deterministic functions of unchanged memory; keep per-bucket readout layout."""
    def __init__(self,memory,history):
        self.memory=memory;self.history=history
        self.entries={}
        self.stats=dict(reads=0,split_reads=0,similarity_calls=0,key_square_hits=0,value_stack_hits=0,shared_affinities=0,max_buckets=0)
    def entry(self,bid,bucket):
        self.stats['max_buckets']=max(self.stats['max_buckets'],len(self.memory.work_mem.buckets))
        store=self.memory.work_mem
        key=store.key[bid];shrink=store.shrinkage[bid]
        values=[store.value[o] for o in bucket]
        old=self.entries.get(bid)
        if old is not None and old['key'] is key and old['shrink'] is shrink:
            self.stats['key_square_hits']+=1
            key_t=old['key_t'];square=old['square'];scale=old['scale']
        else:
            key_t=key.flatten(start_dim=2).transpose(1,2)
            square=key_t.pow(2);scale=shrink.flatten(start_dim=1).unsqueeze(2)
        if old is not None and old['ids']==tuple(bucket) and len(old['values'])==len(values) and all(a is b for a,b in zip(old['values'],values)):
            self.stats['value_stack_hits']+=1
            stacked=old['stacked']
        else:stacked=self.memory._get_visual_values_by_ids(bucket)
        entry=dict(key=key,shrink=shrink,key_t=key_t,square=square,scale=scale,ids=tuple(bucket),values=values,stacked=stacked)
        self.entries[bid]=entry
        return entry
    def __call__(self,pix_feat,query_key,selection,last_mask,network):
        m=self.memory;store=m.work_mem
        assert not m.use_long_term and not m.save_aux and m.chunk_size<1
        h,w=pix_feat.shape[-2:];bs=pix_feat.shape[0]
        q=query_key.flatten(start_dim=2);sel=selection.flatten(start_dim=2)
        q_weight=q*sel;b_sq=(sel*q.pow(2)).sum(1,keepdim=True)
        self.stats['reads']+=1
        if len(store.buckets)>1:self.stats['split_reads']+=1
        groups={}
        for bid,bucket in store.buckets.items():
            history=tuple(self.history[bucket[0]])
            assert all(tuple(self.history[o])==history for o in bucket)
            assert len(history)*m.HW==store.key[bid].shape[-1]
            groups.setdefault(history,[]).append((bid,bucket))
        all_visual={}
        for history,buckets in groups.items():
            affinity=None
            for bid,bucket in buckets:
                e=self.entry(bid,bucket)
                if affinity is None:
                    # Exactly the original weighted L2 arithmetic and top-k normalization.
                    a_sq=e['square']@sel
                    two_ab=2*(e['key_t']@q_weight)
                    similarity=(-a_sq+two_ab-b_sq)*e['scale']/math.sqrt(query_key.shape[1])
                    affinity=do_softmax(similarity,top_k=m.top_k,inplace=True)
                    self.stats['similarity_calls']+=1
                else:
                    self.stats['shared_affinities']+=1
                visual=m._readout(affinity,e['stacked']).view(bs,len(bucket),m.CV,h,w)
                for i,oid in enumerate(bucket):all_visual[oid]=visual[:,i]
            # Release large affinity and intermediate matrices before distinct history groups.
            del affinity
        if len(store.buckets)==1:
            # Match the upstream one-bucket path, including indexing and object ordering.
            ids=next(iter(store.buckets.values()))
            visual=visual
            sensory=m._get_sensory_by_ids(ids);mask=m._get_mask_by_ids(last_mask,ids)
        else:
            ids=m.object_manager.all_obj_ids;visual=m.object_manager.realize_dict(all_visual)
            sensory=m.get_sensory(ids);mask=last_mask
        fused=network.pixel_fusion(pix_feat,visual,sensory,mask)
        obj=m._get_object_mem_by_ids(ids)
        out,_=network.readout_query(fused,obj.unsqueeze(2) if obj is not None else None)
        return {oid:out[:,i] for i,oid in enumerate(ids)}

class LazyGuard(G.GuardCore):
    """The exact partial policy with reliability and overlap computed only at write candidates."""
    def __init__(self,*a,cache=False,**kw):
        super().__init__(*a,mode='partial',**kw)
        self.prev_prob=None;self.current_measure=None;self.current_measure_prob=None
        self.history={};self.reader=CacheReader(self.memory,self.history) if cache else None
        self.optim_stats=dict(segment_frames=0,measurement_frames=0,measurement_reuses=0)
        if self.reader is not None:self.memory.read=self.reader
    def _segment(self,key,selection,pix_feat,ms_features,update_sensory=True):
        gap=self.curr_ti-self.last_mem_ti;remedy=gap>self.mem_every
        old=self.memory.sensory.copy() if remedy else None
        prob=H.InferenceCore._segment(self,key,selection,pix_feat,ms_features,update_sensory=update_sensory or remedy)
        current=prob[None,1:]
        self.optim_stats['segment_frames']+=1
        self.current_measure=None;self.current_measure_prob=None
        if gap>=self.mem_every:
            hard,areas,conf=G.measurement(current)
            self.current_measure=(hard,areas,conf)
            self.current_measure_prob=current
            self.optim_stats['measurement_frames']+=1
            if self.prev_prob is None:
                self.overlap=torch.ones_like(conf);self.last_conf=None
            else:
                old_hard,_,old_conf=G.measurement(self.prev_prob)
                inter=(hard&old_hard).sum((0,2,3));union=(hard|old_hard).sum((0,2,3))
                self.overlap=(inter/union.clamp_min(1)).detach();self.last_conf=old_conf.detach()
            if remedy:
                reliable=(areas>=.2*self.anchor_areas.clamp_min(1))&(conf>=.85)
                # One explicit host transfer for the sensory decision and its audit fields.
                a,c,r=torch.stack((areas.float(),conf.float(),reliable.float())).tolist()
                applied=[bool(x) for x in r]
                for i,oid in enumerate(self.object_manager.all_obj_ids):
                    if not applied[i]:self.memory.sensory[oid]=old[oid]
                self.sensory_events.append(dict(frame=self.curr_ti,gap=gap,areas=[int(x) for x in a],confidence=c,applied=applied))
        self.prev_prob=current.detach()
        return prob
    def _add_memory(self,image,pix_feat,prob,key,shrinkage,selection,*,is_deep_update=True,force_permanent=False):
        if self.curr_ti>0 and self.current_measure is not None and self.current_measure_prob.data_ptr()==prob.data_ptr():
            hard,areas,conf=self.current_measure;self.optim_stats['measurement_reuses']+=1
        else:hard,areas,conf=G.measurement(prob)
        ids=self.object_manager.all_obj_ids;gap=self.curr_ti-self.last_mem_ti
        if self.curr_ti==0:
            self.anchor_areas=areas.detach().clone();self.ref_area=self.anchor_areas.float().clone()
            self.last_object_writes=[0]*len(ids);self.prev_prob=prob.detach()
            self.history.update({oid:[] for oid in ids})
        static=(areas>=.2*self.anchor_areas.clamp_min(1))&(conf>=.85)
        threshold=.2*self.anchor_areas.float()
        fields=[areas.float(),conf.float(),threshold,static.float()]
        if self.overlap is not None:fields.append(self.overlap.float())
        if self.last_conf is not None:fields.append(self.last_conf.float())
        packed=torch.stack(fields).tolist()
        a,c,threshold_list,rel=packed[:4];flags=[bool(x) for x in rel]
        at=4;overlap=[];last_conf=[]
        if self.overlap is not None:overlap=packed[at];at+=1
        if self.last_conf is not None:last_conf=packed[at]
        chosen=[];reason='skip'
        if self.curr_ti==0 or all(flags):
            chosen=list(ids);reason='anchor' if self.curr_ti==0 else 'strict'
        elif any(flags):chosen=[oid for oid,ok in zip(ids,flags) if ok];reason='partial'
        if chosen and len(chosen)==len(ids):
            H.InferenceCore._add_memory(self,image,pix_feat,prob,key,shrinkage,selection,is_deep_update=is_deep_update,force_permanent=force_permanent)
        elif chosen:
            assert self.curr_ti>0 and not force_permanent
            G.split_for_subset(self.memory,chosen)
            if self.reader is None:self.memory.read=types.MethodType(G.joint_split_read,self.memory)
            self.memory.initialize_sensory_if_needed(key,ids)
            msk,sensory,obj,_=self.network.encode_mask(image,pix_feat,self.memory.get_sensory(ids),prob,deep_update=is_deep_update,chunk_size=self.chunk_size,need_weights=self.save_aux)
            indices=[ids.index(o) for o in chosen]
            self.memory.add_memory(key,shrinkage,msk[:,indices],obj[:,indices] if obj is not None else None,chosen,selection=selection,as_permanent='first')
            self.last_mem_ti=self.curr_ti
            if is_deep_update:self.memory.update_sensory(sensory[:,indices],chosen)
            G.validate_store(self.memory)
        for oid in chosen:
            ix=ids.index(oid);self.last_object_writes[ix]=self.curr_ti
            hist=self.history[oid];hist.append(self.curr_ti)
            if len(hist)>self.memory.max_mem_frames+1:
                self.history[oid]=hist[:1]+hist[-self.memory.max_mem_frames:]
        self.memory_events.append(dict(frame=self.curr_ti,event='write' if chosen else 'skip_write',reason=reason,
            areas=[int(x) for x in a],confidence=c,threshold=threshold_list,static_reliable=flags,accepted_ids=chosen,ids=list(ids),gap=gap,overlap=overlap,
            previous_confidence=last_conf,last_object_writes=self.last_object_writes.copy(),buckets=[list(b) for b in self.memory.work_mem.buckets.values()]))


class Profile:
    """CUDA events recorded without intervening synchronization."""
    def __init__(self):self.events={};self.edits=[]
    def instrument(self,obj,name,label):
        original=getattr(obj,name)
        def wrap(*a,**kw):
            start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True);start.record()
            result=original(*a,**kw);end.record();self.events.setdefault(label,[]).append((start,end));return result
        setattr(obj,name,wrap);self.edits.append((obj,name,original))
    def restore(self):
        for obj,name,original in reversed(self.edits):setattr(obj,name,original)
    def result(self):
        torch.cuda.synchronize()
        return {k:dict(count=len(v),mean_ms=float(np.mean([a.elapsed_time(b) for a,b in v])),total_ms=float(sum(a.elapsed_time(b) for a,b in v))) for k,v in self.events.items()}

@torch.inference_mode()
def run(arm,images,initial,profile=False):
    ids,first=P.init_video(images[0],initial)
    if arm=='reference':proc=G.GuardCore(H.net,cfg=H.cfg,mode='partial')
    else:proc=LazyGuard(H.net,cfg=H.cfg,cache=arm=='cached')
    proc.max_internal_size=-1
    profiler=Profile() if profile else None
    if profiler:
        from cutie.inference import memory_manager as MM
        profiler.instrument(MM,'get_similarity','upstream_similarity')
        profiler.instrument(MM,'do_softmax','upstream_softmax')
        profiler.instrument(G,'get_similarity','split_similarity')
        profiler.instrument(G,'do_softmax','split_softmax')
        profiler.instrument(proc.memory,'_readout','value_readout')
        profiler.instrument(proc.network,'pixel_fusion','pixel_fusion')
        profiler.instrument(proc.network,'readout_query','query_transformer')
        profiler.instrument(proc.network,'encode_mask','encode_mask')
        if arm=='cached':
            profiler.instrument(proc.reader,'entry','cache_entry')
        profiler.instrument(proc,'_segment','segment')
        profiler.instrument(proc,'_add_memory','memory_write')
    try:
        preds=[];steps=[];host=[]
        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();base=torch.cuda.memory_allocated()
        for i,im in enumerate(images):
            start=time.perf_counter();t=P.image_tensor(im);torch.cuda.synchronize();t0=time.perf_counter()
            if i==0:out=proc.step(t,mask=first,objects=ids);pred=first
            else:out=proc.step(t);pred=proc.output_prob_to_mask(out).long()
            H.enc.planner.observe(pred,None if i==0 else out)
            torch.cuda.synchronize();steps.append(1000*(time.perf_counter()-t0))
            if i:H.enc.set_prev_mask(pred)
            preds.append(pred.cpu().numpy().astype(np.uint8));host.append(1000*(time.perf_counter()-start))
        r=P.result(preds,steps,host,base,proc.memory_events)
        r['sensory_events']=proc.sensory_events
        if arm!='reference':
            r['optimization_stats']=proc.optim_stats
            if proc.reader:r['optimization_stats'].update(proc.reader.stats)
        if profiler:r['profile']=profiler.result()
        return r
    finally:
        if profiler:profiler.restore()

def manifests():
    return dict(davis=json.loads((H.d/'val30.json').read_text()),vost=json.loads((ROOT/'vost70/dataset/manifest.json').read_text())['videos'])
