"""Frozen local publication study: matched baseline and causal memory interventions."""
import argparse,hashlib,inspect,json,sys,time,textwrap,types
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'focus_runtime'))
import encoder_cutie_opt as E
L=E.L;G=L.G;H=E.H;P=E.P;LB=E.LB
COMPONENTS=('cutie_exact','avit_unmask','canvas_cache')
PILOT=E.PILOT
# (precision, spatial path, memory policy, stale sensory, runtime optimization)
BASE={
 'dense_default':('default','dense','native',False,False),
 'dense_default_fast':('default','dense','native',False,True),
 'dense_tf32':('tf32','dense','native',False,False),
 'dense_tf32_fast':('tf32','dense','native',False,True),
 'original_focus':('default','original','native',False,False),
 'original_focus_fast':('default','original','native',False,True),
 'latest':('tf32','anchor','partial',True,True),
}
# Each combination is specified before seeing new outcomes. Native always writes;
# no stale recovery occurs with periodic native writes so use one no-guard arm per anchor condition.
ABL={
 'anchor_none':('tf32','anchor','none',False,True),
 'noanchor_none':('tf32','noanchor','none',False,True),
 'anchor_strict_off':('tf32','anchor','strict',False,True),
 'anchor_strict_on':('tf32','anchor','strict',True,True),
 'noanchor_strict_off':('tf32','noanchor','strict',False,True),
 'noanchor_strict_on':('tf32','noanchor','strict',True,True),
 'anchor_partial_off':('tf32','anchor','partial',False,True),
 'noanchor_partial_off':('tf32','noanchor','partial',False,True),
 'noanchor_partial_on':('tf32','noanchor','partial',True,True),
 'latest':BASE['latest'],
}
ADAPT={
 'uiid1_reset':('tf32','uiid1_reset','native',False,True),
 'uiid3_reset':('tf32','uiid3_reset','native',False,True),
 'uiid3_carry':('tf32','uiid3_carry','native',False,True),
 'obj_tile_mask_proxy':('tf32','obj_tile_mask_proxy','native',False,True),
 'latest':BASE['latest'],
}

class AblationGuard(L.LazyGuard):
    def __init__(self,*a,guard='partial',sensory=True,**kw):
        super().__init__(*a,**kw);self.guard=guard;self.sensory_recovery=sensory
    # Preserve the exact lazy implementation and intervene only at the specific policy decisions.
for method,replacements in [('_segment',[('remedy=gap>self.mem_every','remedy=self.sensory_recovery and gap>self.mem_every')]),('_add_memory',[("if chosen and len(chosen)==len(ids):","if self.curr_ti>0 and self.guard=='none':chosen=list(ids);reason='unconditional'\n    elif self.curr_ti>0 and self.guard=='strict' and not all(flags):chosen=[];reason='skip'\n    if chosen and len(chosen)==len(ids):")])]:
    fn=getattr(L.LazyGuard,method);src=textwrap.dedent(inspect.getsource(fn))
    for a,b in replacements:
        assert src.count(a)==1,(method,a)
        src=src.replace(a,b)
    env=dict(fn.__globals__);exec(src,env);setattr(AblationGuard,method,env[method])

class NativeLog(H.InferenceCore):
    def __init__(self,*a,**kw):
        super().__init__(*a,**kw);self.memory_events=[];self.sensory_events=[]
    def _add_memory(self,*a,**kw):
        super()._add_memory(*a,**kw)
        self.memory_events.append(dict(frame=self.curr_ti,accepted_ids=list(self.object_manager.all_obj_ids),reason='native'))

def init(initial,precision,spatial):
    ids=sorted(int(x) for x in np.unique(initial) if 0<x<255)
    kind='conditional_anchor' if spatial in ('anchor','noanchor') else 'native_tile64' if spatial=='obj_tile_mask_proxy' else 'original'
    H.set_arm(precision,kind)
    mode='full16' if spatial=='dense' else 'uiid' if spatial.startswith('uiid') else 'obj_tile' if spatial=='obj_tile_mask_proxy' else 'focus'
    carry='carry' if spatial=='uiid3_carry' else 'reset'
    H.enc.reset_video(eval_mode=mode,canvas_mode=carry,b_max=256,orig_hw=initial.shape,uiid_glimpses=3 if spatial.startswith('uiid3') else 1,uiid_seed=0)
    if spatial=='anchor':H.enc.planner=P.Anchor(H.enc.planner_cfg,ids)
    elif spatial=='noanchor':H.enc.planner=H.ConditionalPlanner(H.enc.planner_cfg,ids,False)
    first=torch.from_numpy(initial.copy()).long().cuda();H.enc.set_prev_mask(first)
    return ids,first

@torch.inference_mode()
def run(config,images,initial,profile=False):
    precision,spatial,guard,sensory,fast=config
    ids,first=init(initial,precision,spatial)
    proc=NativeLog(H.net,cfg=H.cfg) if guard=='native' else AblationGuard(H.net,cfg=H.cfg,guard=guard,sensory=sensory)
    proc.max_internal_size=-1
    runtime=E.Runtime(COMPONENTS if fast else ())
    runtime.install();prof=L.Profile() if profile else None
    if prof:
        runner=H.enc._avit_runner
        for obj,name,label in [(runner,'run','avit_runner'),(runner.enc,'forward','avit_backbone'),(runner.m,'glimpse','canvas_glimpse'),(E.TS,'tokens','token_extraction'),(H.enc,'forward','pixel_encoder'),(H.net.object_transformer,'forward','object_transformer'),(H.net,'segment','cutie_segment'),(proc.network,'encode_mask','encode_mask'),(proc.memory,'_readout','value_readout'),(proc,'_segment','segment'),(proc,'_add_memory','memory_write')]:
            prof.instrument(obj,name,label)
    try:
        preds=[];steps=[];host=[]
        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();base=torch.cuda.memory_allocated()
        for i,im in enumerate(images):
            start=time.perf_counter();t=P.image_tensor(im);torch.cuda.synchronize();t0=time.perf_counter()
            if i==0:out=proc.step(t,mask=first,objects=ids);pred=first
            else:out=proc.step(t);pred=proc.output_prob_to_mask(out).long()
            if spatial in ('anchor','noanchor'):H.enc.planner.observe(pred,None if i==0 else out)
            torch.cuda.synchronize();steps.append((time.perf_counter()-t0)*1000)
            if i:H.enc.set_prev_mask(pred)
            preds.append(pred.cpu().numpy().astype(np.uint8));host.append((time.perf_counter()-start)*1000)
        stack=np.stack(preds);fs=H.enc.frame_stats
        r=dict(preds=stack,steps=steps,host=host,step_ms=float(np.median(steps[1:])),host_ms=float(np.median(host[1:])),p95=float(np.percentile(steps[1:],95)),first_ms=steps[0],tokens=float(np.mean([x['tokens'] for x in fs[1:]])),frame_tokens=[float(x['tokens']) for x in fs],encoder_ms=float(np.median([x['ms_enc'] for x in fs[1:]])),peak_increment_MiB=(torch.cuda.max_memory_allocated()-base)/2**20,resident_MiB=base/2**20,mask_sha256=hashlib.sha256(stack.tobytes()).hexdigest(),memory_events=proc.memory_events,sensory_events=proc.sensory_events,policy_trace=getattr(H.enc.planner,'trace',[]) if spatial in ('anchor','noanchor') else [],runtime_stats=runtime.stats)
        if prof:r['profile']=prof.result()
        return r
    finally:
        if prof:prof.restore()
        runtime.restore()

def load_data(ds,v,meta):
    if ds=='davis':
        images,gt=H.data(v);return images,gt[0],gt,[]
    images,initial,rescued=LB.vost_data(v,meta)
    return images,initial,None,rescued

def main():
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['baseline_pilot','baseline','memory_pilot','memory','adaptive','profile']);a=p.parse_args()
    phase=a.phase
    protocol=dict(source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),baseline=BASE,memory=ABL,adaptive=ADAPT,pilot=PILOT,notes='Rotate arm order per video. Full 30 DAVIS and 70 VOST. Baseline fast arms only qualify as exact alternatives if masks match raw on pilot and all full videos. Memory factorial includes no-guard off, strict on/off, partial on/off crossed with dense anchor on/off. All 10 arms retained. No post-score tuning.')
    f=HERE/'protocol.json'
    if f.exists():assert json.loads(f.read_text())==json.loads(json.dumps(protocol))
    else:f.write_text(json.dumps(protocol,indent=2))
    arms={k:BASE[k] for k in ('dense_default_fast','dense_tf32_fast','latest')} if phase.startswith('baseline') else ABL if phase.startswith('memory') else ADAPT if phase=='adaptive' else {'latest':BASE['latest']}
    for ds,manifest in L.manifests().items():
        vids=PILOT[ds] if phase.endswith('pilot') else PILOT[ds][:2] if phase=='profile' else list(manifest)
        for index,v in enumerate(vids):
            images,initial,gt,rescued=load_data(ds,v,manifest[v])
            order=list(arms);order=order[index%len(order):]+order[:index%len(order)]
            for arm in order:
                folder=HERE/phase/ds/arm;folder.mkdir(parents=True,exist_ok=True);path=folder/f'{v}.json'
                if path.exists():
                    r=json.loads(path.read_text())
                    with np.load(path.with_suffix('.npz')) as z:assert hashlib.sha256(z['preds'].tobytes()).hexdigest()==r['mask_sha256']
                    continue
                r=run(arms[arm],images,initial,phase=='profile');pred=r.pop('preds')
                assert np.array_equal(pred[0],initial)
                r.update(video=v,dataset=ds,arm=arm,phase=phase,config=arms[arm],frames=len(images),data_size=[pred.shape[2],pred.shape[1]],initial_rescued=rescued)
                if gt is not None:
                    ids=sorted(int(x) for x in np.unique(initial) if 0<x<255)
                    off,_=H.score_video_davis_both(pred,gt,ids,device='cuda')
                    r['J_F']={str(k):[100*j,100*f] for k,(j,f) in off.items()};r['JF']=float(np.mean(list(r['J_F'].values())))
                with path.with_suffix('.incomplete').open('wb') as stream:np.savez_compressed(stream,preds=pred)
                path.with_suffix('.incomplete').replace(path.with_suffix('.npz'))
                tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(r,allow_nan=False));tmp.replace(path)
                print('evaluation',phase,ds,index+1,len(vids),v,arm,r.get('JF','deferred'),r['step_ms'],r['mask_sha256'],flush=True)
            print('complete',phase,ds,index+1,len(vids),v,flush=True)
    print('DONE',phase,flush=True)
if __name__=='__main__':main()

