import csv,json,os
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent;R=Path(__file__).resolve().parents[1]
def read(p):
    with p.open(newline='') as f:return list(csv.DictReader(f))
def write(p,rows):
    with p.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
rows=read(H/'failure_audit/frames.csv')
vost=json.loads((R/'vost70/dataset/manifest.json').read_text())['videos']
areas={}
for r in read(H/'failure_audit/videos.csv'):
    v=r['video'];ds=r['dataset']
    if ds=='vost':size=vost[v]['source_size']
    else:size=json.loads((R/'encoder_cutie_optimization/full'/ds/'combined'/f'{v}.json').read_text())['data_size']
    areas[(ds,v)]=int(size[0])*int(size[1])
length={(r['dataset'],r['video']):int(r['frames']) for r in read(H/'failure_audit/videos.csv')}
strata={}
for r in rows:
    if r['visible']!='True':continue
    ds=r['dataset'];v=r['video'];j=float(r['J']);dense=float(r['dense_J']);fraction=int(r['gt_area'])/areas[(ds,v)]
    size='small <1%' if fraction<.01 else 'medium 1-5%' if fraction<.05 else 'large >=5%'
    gap=int(r['object_write_gap']);gap='<=5' if gap<=5 else '6-15' if gap<=15 else '>15'
    n=length[(ds,v)];duration='<60' if n<60 else '60-120' if n<=120 else '>120'
    for name,value in [('object_size',size),('planner_action',r['decision']),('object_write_gap',gap),('video_length',duration)]:
        key=(ds,name,value);strata.setdefault(key,[]).append((j,dense))
out=[]
for (ds,name,value),values in sorted(strata.items()):
    a=np.array(values)
    out.append(dict(dataset=ds,stratum=name,group=value,visible_frames=len(a),J=float(a[:,0].mean()*100),dense_J=float(a[:,1].mean()*100),failure_rate=float(np.mean(a[:,0]<.1)*100),dense_failure_rate=float(np.mean(a[:,1]<.1)*100),delta_J=float(np.mean(a[:,0]-a[:,1])*100)))
write(H/'failure_audit/stratified_summary.csv',out)
print('strata',len(out))

