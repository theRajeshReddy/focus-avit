"""Residual exact runtime optimization screen after the fresh matched comparisons."""
import argparse,hashlib,json,math,sys,time
from pathlib import Path
import numpy as np
import torch
import publication_study as S
from cutie.inference import memory_manager as MM
HERE=Path(__file__).resolve().parent
G=S.G;E=S.E;Base=E.Runtime
ARMS=('reference','inplace_similarity','key_square_only','stack_only','dense_token_pool')
class OptRuntime(Base):
    active=()
    def install(self):
        super().install()
        self.extra_stats=dict(similarity_calls=0,square_hits=0,stack_hits=0,dense_token_calls=0)
        if 'dense_token_pool' in self.active:
            original=E.TS.tokens
            def tokens(scenes,layouts):
                if len(layouts)==1 and np.all(layouts[0].boxes[:,2]==16) and self.can_pool(scenes,layouts):
                    layout=layouts[0];self.key=(scenes.shape[-1],layout.Sr,layout.boxes.tobytes(),tuple(layout.fr[0]))
                    self.extra_stats['dense_token_calls']+=1
                    return self.pool_tokens(scenes,layout)
                return original(scenes,layouts)
            self.patch(E.TS,'tokens',tokens)
        if 'inplace_similarity' in self.active or 'key_square_only' in self.active:
            old=G.get_similarity;squares={}
            def similarity(mk,ms,qk,qe,add_batch_dim=False):
                if add_batch_dim or qe is None or ms is None:return old(mk,ms,qk,qe,add_batch_dim)
                self.extra_stats['similarity_calls']+=1
                key=mk.flatten(start_dim=2).transpose(1,2);sel=qe.flatten(start_dim=2);q=qk.flatten(start_dim=2)
                if 'key_square_only' in self.active:
                    ix=id(mk);entry=squares.get(ix)
                    if entry is not None and entry[0] is mk:
                        square=entry[1];self.extra_stats['square_hits']+=1
                    else:
                        square=key.pow(2)
                        if len(squares)>=8:squares.clear()
                        squares[ix]=(mk,square)
                else:square=key.pow(2)
                a=square@sel;b=2*(key@(q*sel));c=(sel*q.pow(2)).sum(1,keepdim=True);scale=ms.flatten(start_dim=1).unsqueeze(2)
                if 'inplace_similarity' in self.active:return a.neg_().add_(b).sub_(c).mul_(scale).div_(math.sqrt(mk.shape[1]))
                return (-a+b-c)*scale/math.sqrt(mk.shape[1])
            self.patch(G,'get_similarity',similarity);self.patch(MM,'get_similarity',similarity)
        if 'stack_only' in self.active:
            for name,store_fn in [('_get_visual_values_by_ids',lambda m,ids:[m.work_mem.value[o] for o in ids]),('_get_object_mem_by_ids',lambda m,ids:[m.obj_v.get(o) for o in ids])]:
                original=getattr(MM.MemoryManager,name);cache={}
                def get(m,ids,original=original,store_fn=store_fn,cache=cache):
                    if m.use_long_term:return original(m,ids)
                    refs=store_fn(m,ids);key=(id(m),tuple(ids));entry=cache.get(key)
                    if entry is not None and len(refs)==len(entry[0]) and all(a is b for a,b in zip(refs,entry[0])):
                        self.extra_stats['stack_hits']+=1;return entry[1]
                    value=original(m,ids)
                    if len(cache)>=8:cache.clear()
                    cache[key]=(refs,value);return value
                self.patch(MM.MemoryManager,name,get)
    def restore(self):
        self.stats.update(self.extra_stats);super().restore()
def run(arm,images,initial):
    OptRuntime.active=() if arm=='reference' else tuple(arm.split('+'))
    E.Runtime=OptRuntime
    try:return S.run(S.BASE['latest'],images,initial)
    finally:E.Runtime=Base
def main():
    p=argparse.ArgumentParser();p.add_argument('phase',choices=('pilot','full'));a=p.parse_args();phase=a.phase
    dest=HERE/'residual'/phase;dest.mkdir(parents=True,exist_ok=True)
    proto=HERE/'residual/protocol.json'
    protocol=dict(source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),arms=ARMS,pilot=S.PILOT,selection='Require 8/8 mask, memory, sensory and token exactness; choose fastest mean paired step only if faster than reference. Full paired 30/70. No weight, thresholds, or policy changes.')
    if proto.exists():assert json.loads(proto.read_text())==json.loads(json.dumps(protocol))
    else:proto.write_text(json.dumps(protocol,indent=2))
    if phase=='pilot':arms=ARMS
    else:
        selected=json.loads((HERE/'residual/selection.json').read_text())['selected']
        if selected=='reference':print('No faster exact residual candidate; full run unnecessary',flush=True);return
        arms=('reference',selected)
    for ds,manifest in S.L.manifests().items():
        vids=S.PILOT[ds] if phase=='pilot' else list(manifest)
        for index,v in enumerate(vids):
            images,initial,gt,rescued=S.load_data(ds,v,manifest[v])
            order=arms[index%len(arms):]+arms[:index%len(arms)]
            for arm in order:
                folder=dest/ds/arm;folder.mkdir(parents=True,exist_ok=True);path=folder/f'{v}.json'
                if path.exists():continue
                r=run(arm,images,initial);pred=r.pop('preds');r.update(dataset=ds,video=v,arm=arm,phase='residual_'+phase,config=S.BASE['latest'],frames=len(images),data_size=[pred.shape[2],pred.shape[1]],initial_rescued=rescued)
                if gt is not None:
                    ids=sorted(int(x) for x in np.unique(initial) if 0<x<255);off,_=S.H.score_video_davis_both(pred,gt,ids,device='cuda');r['J_F']={str(k):[100*j,100*f] for k,(j,f) in off.items()};r['JF']=float(np.mean(list(r['J_F'].values())))
                with path.with_suffix('.incomplete').open('wb') as f:np.savez_compressed(f,preds=pred)
                path.with_suffix('.incomplete').replace(path.with_suffix('.npz'))
                tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(r,allow_nan=False));tmp.replace(path)
                print('evaluation residual',phase,ds,index+1,len(vids),v,arm,r['step_ms'],r['mask_sha256'],flush=True)
    print('DONE residual',phase,flush=True)
if __name__=='__main__':main()

