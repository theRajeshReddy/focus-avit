"""Read-only planned mechanism contrasts from full verified object/video data."""
import csv
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent
P=H/'memory'
def read(p):
    with p.open(newline='') as f:return list(csv.DictReader(f))
CONTRASTS=[
 ('guard_partial_vs_none_anchor',[('anchor_partial_off',1),('anchor_none',-1)]),
 ('guard_partial_vs_none_noanchor',[('noanchor_partial_off',1),('noanchor_none',-1)]),
 ('partial_vs_strict_anchor_off',[('anchor_partial_off',1),('anchor_strict_off',-1)]),
 ('partial_vs_strict_anchor_on',[('latest',1),('anchor_strict_on',-1)]),
 ('partial_vs_strict_noanchor_off',[('noanchor_partial_off',1),('noanchor_strict_off',-1)]),
 ('partial_vs_strict_noanchor_on',[('noanchor_partial_on',1),('noanchor_strict_on',-1)]),
 ('sensory_when_partial_anchor',[('latest',1),('anchor_partial_off',-1)]),
 ('sensory_when_partial_noanchor',[('noanchor_partial_on',1),('noanchor_partial_off',-1)]),
 ('sensory_when_strict_anchor',[('anchor_strict_on',1),('anchor_strict_off',-1)]),
 ('sensory_when_strict_noanchor',[('noanchor_strict_on',1),('noanchor_strict_off',-1)]),
 ('anchor_no_guard',[('anchor_none',1),('noanchor_none',-1)]),
 ('anchor_partial_on',[('latest',1),('noanchor_partial_on',-1)]),
 ('anchor_partial_off',[('anchor_partial_off',1),('noanchor_partial_off',-1)]),
 ('anchor_strict_on',[('anchor_strict_on',1),('noanchor_strict_on',-1)]),
 ('anchor_strict_off',[('anchor_strict_off',1),('noanchor_strict_off',-1)]),
 ('guard_x_sensory_anchor',[('latest',1),('anchor_partial_off',-1),('anchor_strict_on',-1),('anchor_strict_off',1)]),
 ('guard_x_anchor_sensory_on',[('latest',1),('anchor_strict_on',-1),('noanchor_partial_on',-1),('noanchor_strict_on',1)]),
]
def main():
    obs=read(P/'object_results.csv');videos=read(P/'video_results.csv');rows=[]
    for ds in ('davis','vost'):
        vs=sorted({x['video'] for x in videos if x['dataset']==ds})
        for label,terms in CONTRASTS:
            for key in (('JF','J','F') if ds=='davis' else ('J','Jlast'))+('step_ms','host_ms','tokens','writes','accepted_objects','stale_sensory'):
                diff=[];weights=[]
                for v in vs:
                    values=[];w=1
                    for arm,sign in terms:
                        if key in ('J','F','JF','Jlast'):
                            a=[float(x[key]) for x in obs if x['dataset']==ds and x['video']==v and x['arm']==arm];assert a;w=len(a);value=np.mean(a)
                        else:value=float(next(x[key] for x in videos if x['dataset']==ds and x['video']==v and x['arm']==arm))
                        values.append(sign*value)
                    diff.append(sum(values));weights.append(w)
                d=np.array(diff);w=np.array(weights);ix=np.random.default_rng(42).integers(0,len(vs),(10000,len(vs)))
                sample=(d[ix]*w[ix]).sum(1)/w[ix].sum(1)
                rows.append(dict(dataset=ds,contrast=label,metric=key,delta=float(np.average(d,weights=w)),lo=float(np.percentile(sample,2.5)),hi=float(np.percentile(sample,97.5)),positive=int((d>0).sum()),negative=int((d<0).sum()),ties=int((d==0).sum())))
    with (P/'factorial_contrasts.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print('factorial contrasts',len(rows))
if __name__=='__main__':main()

