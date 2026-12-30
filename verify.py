import json,csv,sys,hashlib,os
from pathlib import Path
import numpy as np
from PIL import Image
import cv2,math
cv2.setNumThreads(1)
def score_mask_official(p,g):
 u=cv2.countNonZero((p|g).view(np.uint8))
 j=cv2.countNonZero((p&g).view(np.uint8))/u if u else 1.
 h,w=g.shape;r=math.ceil(0.008*math.hypot(h,w))
 y,x=np.ogrid[-r:r+1,-r:r+1];kern=np.uint8(x*x+y*y<=r*r)
 def edge(m):
  m=m.view(np.uint8)
  padded=cv2.copyMakeBorder(m,0,1,0,1,cv2.BORDER_REPLICATE)
  return (m^padded[1:,1:])|(m^padded[:-1,1:])|(m^padded[1:,:-1])
 a,b=edge(p),edge(g)
 na,nb=cv2.countNonZero(a),cv2.countNonZero(b)
 if not na or not nb:return j,float(na==nb)
 precision=cv2.countNonZero(a & cv2.dilate(b,kern))/na
 recall=cv2.countNonZero(b & cv2.dilate(a,kern))/nb
 return j,2*precision*recall/(precision+recall) if precision+recall else 0.

def main():
 d=Path(os.environ['FOCUS_INPUT_ROOT'])
 e=Path(__file__).parent
 roots=sorted((e/'results').iterdir())
 existing=set()
 output=e/'verified.csv'
 if output.exists():
  with output.open(newline='') as f:
   existing={(r['session'],r['arm'],r['video'],r['object']) for r in csv.DictReader(f)}
 manifest=json.loads((d/'val30.json').read_text())
 external=json.loads((e/'external/manifest.json').read_text())['videos']
 with output.open('a',newline='') as f:
  w=csv.writer(f)
  if not existing:w.writerow(['video','session','arm','object','J_cpu','F_cpu','error_points'])
  for name in list(manifest)+list(external):
   ext=name in external
   if ext:
    gt=np.stack([np.array(Image.open(p).resize((854,480),Image.Resampling.NEAREST)) for p in sorted((e/'external/clips'/name/'Annotations').glob('*.png'))])
   else:
    gt=np.stack([np.array(Image.open(p)) for p in sorted((d/'DAVIS/Annotations/480p'/name).glob('*.png'))])
   cache={}
   for root in roots:
    for a in sorted(root.iterdir()):
     if not a.is_dir():continue
     for p in sorted(a.glob(f'{name}_*.json')):
      r=json.loads(p.read_text())
      with np.load(p.with_suffix('.npz')) as z:pred=z['preds']
      assert pred.shape==gt.shape and hashlib.sha256(pred.tobytes()).hexdigest()==r['mask_sha256']
      assert np.array_equal(pred[0],gt[0])
      for oid in r['objects']:
       if (root.name,a.name,name,str(oid)) in existing:continue
       key=(r['mask_sha256'],oid)
       if key not in cache:
        cache[key]=np.mean([score_mask_official((p==oid)&(g!=255),g==oid) for p,g in zip(pred[1:-1],gt[1:-1])],axis=0)*100
       x=cache[key];err=np.max(np.abs(x-r['J_F'][str(oid)]))
       assert err<1e-8,(name,a.name,oid,err)
       w.writerow([name,root.name,a.name,oid,*x,err])
      if 'policy_trace' in r:
       trace=r['policy_trace']
       assert len(trace)==len(r['frame_tokens'])==len(r['steps'])==r['frames']
       assert trace[0]['decision']=='mask'
       assert all(t['frame']==i and r['frame_tokens'][i]<=t['cap'] for i,t in enumerate(trace))
       if r['planner'] in ('conditional','conditional_cap256','conditional_controlled'):
        last_dense=-100
        for i,t in enumerate(trace[1:],1):
         if t['decision']=='dense':
          assert i-last_dense>=6 and t['severe']
          last_dense=i
         if r['planner']=='conditional_cap256':assert t['cap']<=256
         if t['decision']=='recovery':assert t['risk'] or t['severe']
         if t['decision']=='rgb':assert t['periodic'] and not (t['severe'] or t['risk'])
         if t['decision']=='mask':assert not (t['risk'] or t['severe'] or t['periodic'])
   f.flush()
   print('checked',name,flush=True)

if __name__=='__main__':main()
