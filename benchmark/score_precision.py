"""Independently score saved masks using the previously verified evaluator."""
import argparse,csv,importlib.util,json,os,sys
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent
enh=here.parent
inputs=Path(os.environ['FOCUS_INPUT_ROOT']).resolve()
p=argparse.ArgumentParser();p.add_argument('phase',choices=['precision_pilot','precision_full','system_pilot','system_full']);a=p.parse_args()
dest=here/a.phase
protocol=json.loads((dest/'run_protocol.json').read_text())
arms=list(protocol['arms'])
runner=here/'verify_publication_study.py'
os.environ['FOCUS_INPUT_ROOT']=str(inputs)
spec=importlib.util.spec_from_file_location('verify_precision',runner)
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
manifests={'davis':json.loads((inputs/'val30.json').read_text()),'vost':json.loads((enh/'vost70/dataset/manifest.json').read_text())['videos']}
rows=[];objects=[];checks=0;maxerr=0
for ds,manifest in manifests.items():
    vids=protocol['pilot'][ds] if a.phase.endswith('_pilot') else list(manifest)
    for v in vids:
        result=m.score_one(ds,v,manifest[v],arms,a.phase)
        rows.extend(result['rows']);objects.extend(result['objects']);checks+=result['checks'];maxerr=max(maxerr,result['maxerr'])
        print('VERIFIED',ds,v,flush=True)
summary=[]
for ds in manifests:
    for arm in arms:
        rs=[r for r in rows if r['dataset']==ds and r['arm']==arm];obs=[o for o in objects if o['dataset']==ds and o['arm']==arm]
        r=dict(dataset=ds,arm=arm,videos=len(rs),objects=len(obs),frames=sum(x['frames'] for x in rs))
        for k in ('J','F','JF','Jlast','J_void','Jlast_void'):r[k]=float(np.mean([o[k] for o in obs])) if obs[0][k]!='' else ''
        for k in ('step_ms','host_ms','p95','tokens','encoder_ms','first_ms','peak_increment_MiB','resident_MiB'):r[k]=float(np.mean([x[k] for x in rs]))
        summary.append(r)
for name,data in [('summary.csv',summary),('video_results.csv',rows),('object_results.csv',objects)]:m.table(dest/name,data)
paired=[]
for ds in manifests:
    for arm in arms:
        if arm=='latest':continue
        for key in (['JF','J','F'] if ds=='davis' else ['J','Jlast'])+['step_ms','host_ms','p95','tokens']:
            paired.append(m.bootstrap(rows,objects,ds,arm,'latest',key))
m.table(dest/'paired.csv',paired)
lookup={(x['dataset'],x['arm']):x for x in summary}
decisions=[]
for c in arms:
    if not c.startswith('latest_'):continue
    info={'candidate':c}
    for ds,metrics in [('davis',['JF']),('vost',['J','Jlast'])]:
        ref=lookup[ds,'latest'];new=lookup[ds,c];dense=lookup[ds,'dense_default_fast']
        info[ds]={'accuracy_delta':{k:float(new[k]-ref[k]) for k in metrics},'speed_improvement':float(1-new['step_ms']/ref['step_ms']),'vs_dense_speed_ratio':float(dense['step_ms']/new['step_ms'])}
    info['qualifies']=all(all(v>=-1e-8 for v in info[ds]['accuracy_delta'].values()) and info[ds]['speed_improvement']>=0.03 for ds in manifests)
    if c=='latest_exact':
        parity=[]
        for ds,manifest in manifests.items():
            vids=protocol['pilot'][ds] if a.phase.endswith('_pilot') else list(manifest)
            for v in vids:
                ref=json.loads((dest/ds/'latest'/f'{v}.json').read_text()); new=json.loads((dest/ds/c/f'{v}.json').read_text())
                parity.append(all(ref[k]==new[k] for k in ('mask_sha256','frame_tokens','memory_events','sensory_events','policy_trace')))
        info['exact_parity_count']=sum(parity);info['exact_parity_total']=len(parity)
        info['qualifies']=info['qualifies'] and all(parity)
    decisions.append(info)
eligible=[x for x in decisions if x['qualifies']]
selected=max(eligible,key=lambda x:np.mean([x[ds]['speed_improvement'] for ds in manifests]))['candidate'] if eligible else None
audit=dict(phase=a.phase,video_arms=len(rows),objects=len(objects),frames=sum(x['frames'] for x in rows),upstream_checks=checks,max_metric_error=maxerr,decisions=decisions,selected=selected)
(dest/'audit.json').write_text(json.dumps(audit,indent=2))
print('AUDIT',json.dumps(audit),flush=True)

