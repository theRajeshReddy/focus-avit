"""Matched per-object write schedule controls for the selected dense-anchor policy.
Retrospective exact global write schedule and per-object accepted counts; no claim of causal deployability.
"""
import argparse,hashlib,inspect,json,sys,textwrap
from pathlib import Path
import numpy as np
import publication_study as S
HERE=Path(__file__).resolve().parent
ARMS=('random_membership','periodic_membership')
PROTO=HERE/'memory_controls/protocol.json'
def schedule(ref,arm):
    events=[e for e in ref['memory_events'] if e['frame']>0 and e['accepted_ids']]
    times=[e['frame'] for e in events];sets=[list(e['accepted_ids']) for e in events]
    if arm=='random_membership':
        rng=np.random.default_rng(42);order=rng.permutation(len(sets))
    else:
        # Deterministic proportional round-robin over unique accepted membership sets.
        from collections import Counter
        counts=Counter(tuple(s) for s in sets);used={k:0 for k in counts};queues={k:[i for i,s in enumerate(sets) if tuple(s)==k] for k in counts};order=[]
        for i in range(len(sets)):
            k=max((k for k in counts if used[k]<counts[k]),key=lambda k:((i+1)*counts[k]/len(sets)-used[k],tuple(-x for x in k)))
            order.append(queues[k][used[k]]);used[k]+=1
    result={t:sets[ix] for t,ix in zip(times,order)}
    return result
class ScheduleGuard(S.AblationGuard):
    plan={}
fn=S.AblationGuard._add_memory
# Use the inspected frozen base source rather than dynamically created method.
fn0=S.L.LazyGuard._add_memory
src=textwrap.dedent(inspect.getsource(fn0))
old='if chosen and len(chosen)==len(ids):'
new="if self.curr_ti>0:\n        chosen=self.plan.get(self.curr_ti,[]);reason='matched_schedule' if chosen else 'skip'\n    if chosen and len(chosen)==len(ids):"
assert src.count(old)==1
env=dict(fn0.__globals__);exec(src.replace(old,new),env);ScheduleGuard._add_memory=env['_add_memory']
def run(arm,ref,images,initial):
    plan=schedule(ref,arm);ScheduleGuard.plan=plan
    old=S.AblationGuard;S.AblationGuard=ScheduleGuard
    try:r=S.run(S.BASE['latest'],images,initial)
    finally:S.AblationGuard=old
    accepted={e['frame']:e['accepted_ids'] for e in r['memory_events'] if e['frame']>0 and e['accepted_ids']}
    assert accepted==plan,(arm,accepted,plan)
    original=[e for e in ref['memory_events'] if e['accepted_ids'] and e['frame']>0]
    assert set(accepted)=={e['frame'] for e in original}
    ids=ref['memory_events'][0]['accepted_ids']
    for oid in ids:assert sum(oid in z for z in accepted.values())==sum(oid in e['accepted_ids'] for e in original)
    return r
def main():
    p=argparse.ArgumentParser();p.add_argument('phase',choices=('pilot','full'));a=p.parse_args();phase=a.phase
    dest=HERE/'memory_controls'/phase;dest.mkdir(parents=True,exist_ok=True)
    protocol=dict(source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),seed=42,arms=ARMS,rule='Reference accepted frame schedule held fixed, permute accepted nonempty object sets, preserving exact global cadence, per-object counts and object-set histogram. Random seed and deterministic proportional periodic membership; sensory still applies live reliable gate. Noncausal schedule-matched mechanism diagnostic.')
    if PROTO.exists():assert json.loads(PROTO.read_text())==json.loads(json.dumps(protocol))
    else:PROTO.write_text(json.dumps(protocol,indent=2))
    for ds,manifest in S.L.manifests().items():
        vids=S.PILOT[ds] if phase=='pilot' else list(manifest)
        for i,v in enumerate(vids):
            ref=json.loads((HERE/('memory_pilot' if phase=='pilot' else 'memory')/ds/'latest'/f'{v}.json').read_text())
            images,initial,gt,rescued=S.load_data(ds,v,manifest[v])
            for arm in ARMS[i%2:]+ARMS[:i%2]:
                folder=dest/ds/arm;folder.mkdir(parents=True,exist_ok=True);p=folder/f'{v}.json'
                if p.exists():continue
                r=run(arm,ref,images,initial);pred=r.pop('preds')
                r.update(dataset=ds,video=v,arm=arm,phase='memory_controls_'+phase,config=['tf32','anchor','matched',True,True],frames=len(images),data_size=[pred.shape[2],pred.shape[1]],initial_rescued=rescued,reference_mask_sha256=ref['mask_sha256'])
                if gt is not None:
                    ids=sorted(int(x) for x in np.unique(initial) if 0<x<255);off,_=S.H.score_video_davis_both(pred,gt,ids,device='cuda');r['J_F']={str(k):[100*j,100*f] for k,(j,f) in off.items()};r['JF']=float(np.mean(list(r['J_F'].values())))
                with p.with_suffix('.incomplete').open('wb') as stream:np.savez_compressed(stream,preds=pred)
                p.with_suffix('.incomplete').replace(p.with_suffix('.npz'));tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(r,allow_nan=False));tmp.replace(p)
                print('memory_control',phase,ds,i+1,len(vids),v,arm,r.get('JF','deferred'),r['step_ms'],flush=True)
    print('DONE memory_controls',phase,flush=True)
if __name__=='__main__':main()

