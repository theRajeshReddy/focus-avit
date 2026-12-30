"""Additional frozen external SegTrack V2 benchmark, using published ImageSets and overlap convention."""
import csv,hashlib,io,json,zipfile
from pathlib import Path
import numpy as np
from PIL import Image
import publication_study as S
H=Path(__file__).resolve().parent
Z=H.parent/'segtrack_cache/SegTrackv2.zip'
SHA='947bea619d956b382ff1118cd01b09c8b8e76127908bdf94409ff26b285ecf26'
ARMS=('dense_default_fast','dense_tf32_fast','latest')
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(z,path):return Image.open(io.BytesIO(z.read(path)))
def table(p,rows):
    with p.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def data(z,v):
    root='SegTrackv2';stems=[x.strip() for x in z.read(f'{root}/ImageSets/{v}.txt').decode().splitlines() if x.strip()][1:]
    names=[x for x in z.namelist() if x.lower().endswith(('.png','.jpg','.jpeg','.bmp','.tif'))]
    images={Path(x).stem:x for x in names if x.startswith(f'{root}/JPEGImages/{v}/')}
    gt=[x for x in names if x.startswith(f'{root}/GroundTruth/{v}/')]
    byobj={}
    for x in gt:
        rel=Path(x).relative_to(f'{root}/GroundTruth/{v}');oid=int(rel.parts[0]) if len(rel.parts)>1 else 1
        byobj.setdefault(oid,{})[Path(x).stem]=x
    assert all(f in images for f in stems),(v,'images')
    assert all(f in values for values in byobj.values() for f in stems),(v,'annotations')
    size=read(z,images[stems[0]]).size;scale=480/min(size);input_size=(round(size[0]*scale),round(size[1]*scale))
    rgb=[np.array(read(z,images[x]).convert('RGB').resize(input_size,Image.Resampling.BILINEAR)) for x in stems]
    gt={o:[np.array(read(z,values[f]))[:,:,0] if np.array(read(z,values[f])).ndim==3 else np.array(read(z,values[f])) for f in stems] for o,values in byobj.items()}
    first=np.zeros((input_size[1],input_size[0]),np.uint8);rescued=[]
    for oid in sorted(gt):
        m=np.array(Image.fromarray((gt[oid][0]>128).astype(np.uint8)).resize(input_size,Image.Resampling.NEAREST))>0
        first[m]=oid
    for oid in sorted(gt):
        if np.any(first==oid):continue
        yy,xx=np.nonzero(gt[oid][0]>128);assert len(yy)
        cy=min(input_size[1]-1,int(yy[len(yy)//2]*input_size[1]/size[1]));cx=min(input_size[0]-1,int(xx[len(xx)//2]*input_size[0]/size[0]))
        free=np.argwhere(first==0);loc=free[np.argmin(((free-[cy,cx])**2).sum(1))];first[tuple(loc)]=oid;rescued.append(oid)
    return rgb,first,gt,size,rescued
def main():
    assert digest(Z)==SHA
    dest=H/'segtrack';dest.mkdir(exist_ok=True);p=dest/'protocol.json'
    protocol=dict(source=digest(Path(__file__)),dataset_sha256=SHA,source_page='https://web.engr.oregonstate.edu/~lif/SegTrack2/dataset.html',arms=ARMS,metric='Published overlap convention: first channel foreground >224; valid pixels >224 or <32; first frame excluded; supplied first mask >128; native size, nearest upsample. All official ImageSets entries, object weight and video weight reported. Frozen 480 short-edge common inference.')
    if p.exists():assert json.loads(p.read_text())==json.loads(json.dumps(protocol))
    else:p.write_text(json.dumps(protocol,indent=2))
    rows=[];videos=[]
    with zipfile.ZipFile(Z) as z:
        vids=[x.strip().strip('*') for x in z.read('SegTrackv2/ImageSets/all.txt').decode().splitlines() if x.strip()];assert len(vids)==14
        for i,v in enumerate(vids):
            rgb,first,gt,size,rescued=data(z,v)
            for arm in ARMS[i%len(ARMS):]+ARMS[:i%len(ARMS)]:
                folder=dest/arm;folder.mkdir(exist_ok=True);p=folder/f'{v}.json'
                if p.exists():
                    r=json.loads(p.read_text())
                    with np.load(p.with_suffix('.npz')) as a:assert hashlib.sha256(a['preds'].tobytes()).hexdigest()==r['mask_sha256']
                else:
                    r=S.run(S.BASE[arm],rgb,first);pred=r.pop('preds');obs=[]
                    for oid,gts in gt.items():
                        vals=[]
                        for j,g in enumerate(gts[1:],1):
                            up=np.array(Image.fromarray(pred[j]).resize(size,Image.Resampling.NEAREST))==oid;truth=g>224;valid=(g>224)|(g<32);union=np.count_nonzero((up|truth)&valid)
                            vals.append(np.count_nonzero(up&truth&valid)/union if union else 1.)
                        obs.append(dict(video=v,arm=arm,object=oid,frames=len(vals),J=float(np.mean(vals)*100)))
                    r.update(video=v,arm=arm,frames=len(rgb),objects=len(obs),object_scores=obs,initial_rescued=rescued)
                    with p.with_suffix('.incomplete').open('wb') as f:np.savez_compressed(f,preds=pred)
                    p.with_suffix('.incomplete').replace(p.with_suffix('.npz'));tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(r,allow_nan=False));tmp.replace(p)
                rows.extend(r['object_scores']);videos.append(dict(video=v,arm=arm,frames=r['frames'],objects=r['objects'],J=float(np.mean([o['J'] for o in r['object_scores']])),step_ms=r['step_ms'],host_ms=r['host_ms'],tokens=r['tokens']))
                print('evaluation segtrack',i+1,len(vids),v,arm,videos[-1]['J'],r['step_ms'],flush=True)
    sums=[]
    for a in ARMS:
        vv=[r for r in videos if r['arm']==a];oo=[r for r in rows if r['arm']==a]
        sums.append(dict(arm=a,videos=len(vv),objects=len(oo),frames=sum(r['frames'] for r in vv),J_object=float(np.mean([r['J'] for r in oo])),J_video=float(np.mean([r['J'] for r in vv])),step_ms=float(np.mean([r['step_ms'] for r in vv])),host_ms=float(np.mean([r['host_ms'] for r in vv])),tokens=float(np.mean([r['tokens'] for r in vv]))))
    table(dest/'objects.csv',rows);table(dest/'videos.csv',videos);table(dest/'summary.csv',sums)
    (dest/'audit.json').write_text(json.dumps(dict(video_arms=len(videos),object_arms=len(rows),metric=protocol['metric'])))
    print('AUDIT COMPLETE',sums,flush=True)
if __name__=='__main__':main()

