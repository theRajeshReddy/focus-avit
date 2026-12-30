import csv,json,hashlib
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent
ROOT=Path(__file__).resolve().parents[1]
protocol=json.loads((H/'residual/protocol.json').read_text())
def read(p):
    r=json.loads(p.read_text())
    with np.load(p.with_suffix('.npz')) as z:assert hashlib.sha256(z['preds'].tobytes()).hexdigest()==r['mask_sha256']
    return r
def decisions(r):return ([(e['frame'],e['accepted_ids'],e['buckets'],e['static_reliable']) for e in r['memory_events']],[(e['frame'],e['applied']) for e in r['sensory_events']])
rows=[]
for arm in protocol['arms']:
    values=[]
    for ds,vs in protocol['pilot'].items():
        for v in vs:
            a=read(H/'residual/pilot'/ds/arm/f'{v}.json');b=read(H/'residual/pilot'/ds/'reference'/f'{v}.json')
            old=json.loads((ROOT/'encoder_cutie_optimization/full'/ds/'combined'/f'{v}.json').read_text())
            values.append((a['mask_sha256']==b['mask_sha256'],decisions(a)==decisions(b),a['frame_tokens']==b['frame_tokens'],a['policy_trace']==b['policy_trace'],b['mask_sha256']==old['mask_sha256'],a['step_ms'],a['host_ms']))
    rows.append(dict(arm=arm,videos=len(values),exact=sum(x[0] for x in values),decisions=sum(x[1] for x in values),tokens=sum(x[2] for x in values),policy=sum(x[3] for x in values),historical=sum(x[4] for x in values),step_ms=float(np.mean([x[5] for x in values])),host_ms=float(np.mean([x[6] for x in values]))))
eligible=[r for r in rows if r['videos']==r['exact']==r['decisions']==r['tokens']==r['policy']==r['historical']]
selected=min(eligible,key=lambda r:r['step_ms'])
with (H/'residual/pilot_summary.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
(H/'residual/selection.json').write_text(json.dumps(dict(selected=selected['arm'],eligible=eligible,results=rows),indent=2))
print(rows,flush=True)

