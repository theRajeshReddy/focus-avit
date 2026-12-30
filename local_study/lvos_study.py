"""Evaluate the official LVOS V1 validation (also the 50-video V2 overlap) using pinned native metric functions."""
import csv,hashlib,io,json,sys,zipfile
from pathlib import Path
import numpy as np
from PIL import Image
HERE=Path(__file__).resolve().parent
ARCHIVE=HERE.parent/'lvos_v2_cache/valid_v1.zip'
EXPECTED='2c0e476a4ee8698b0ce4e66747ee3789ffaaf37ba11f6918ec181e57ce4ee747'
META=HERE/'lvos_valid_meta.json'
EVAL=HERE/'lvos_evaluator/lvos-evaluation-25cb02d1455b5d0c964a9836ff5242fb51df55ee'
ARMS=('dense_default_fast','dense_tf32_fast','latest')
def read_image(z,path):return Image.open(io.BytesIO(z.read(path)))
def save(path,data):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(data,allow_nan=False));tmp.replace(path)
def table(p,rows):
    with p.open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def manifest(z):
    m=json.loads(META.read_text())['videos'];names=set(z.namelist());out={}
    assert len(m)==50 and sum(len(x['objects']) for x in m.values())==65
    for v,x in sorted(m.items()):
        ranges={int(o):r['frame_range'] for o,r in x['objects'].items()}
        groups={}
        for oid,r in ranges.items():
            start=int(r['start']);end=int(r['end']);frames=list(range(start,end,5));assert len(frames)==int(r['frame_nums'])
            groups.setdefault(start,[]).append(oid)
            for f in frames:
                assert f'valid/JPEGImages/{v}/{f:08d}.jpg' in names and f'valid/Annotations/{v}/{f:08d}.png' in names,(v,f)
        first=min(groups);final=max(int(r['end']) for r in ranges.values())
        mask=read_image(z,f'valid/Annotations/{v}/{first:08d}.png')
        native=mask.size;scale=480/min(native);size=(round(native[0]*scale),round(native[1]*scale))
        out[v]=dict(ranges=ranges,groups=groups,first=first,final=final,native=native,size=size)
    return out
class Frames:
    def __init__(self,z,v,frames,size):self.z=z;self.v=v;self.frames=frames;self.size=size
    def __len__(self):return len(self.frames)
    def __iter__(self):
        for f in self.frames:yield np.array(read_image(self.z,f'valid/JPEGImages/{self.v}/{f:08d}.jpg').convert('RGB').resize(self.size,Image.Resampling.BILINEAR))
def initial_mask(z,v,start,ids,size):
    native=np.array(read_image(z,f'valid/Annotations/{v}/{start:08d}.png'));m=np.array(Image.fromarray(native).resize(size,Image.Resampling.NEAREST))
    m=np.where(np.isin(m,ids),m,0).astype(np.uint8);rescued=[]
    for o in ids:
        assert np.any(native==o)
        if np.any(m==o):continue
        yy,xx=np.nonzero(native==o);cy=min(size[1]-1,int(yy[len(yy)//2]*size[1]/native.shape[0]));cx=min(size[0]-1,int(xx[len(xx)//2]*size[0]/native.shape[1]))
        free=np.argwhere(m==0);loc=free[np.argmin(((free-[cy,cx])**2).sum(1))];m[tuple(loc)]=o;rescued.append(o)
    return m,rescued
def infer():
    import publication_study as S
    dest=HERE/'lvos_v1';dest.mkdir(exist_ok=True)
    assert digest(ARCHIVE)==EXPECTED
    with zipfile.ZipFile(ARCHIVE) as z:
        meta=manifest(z)
        protocol=dict(source=digest(Path(__file__)),archive_sha256=EXPECTED,meta_sha256=digest(META),official_evaluator='25cb02d1455b5d0c964a9836ff5242fb51df55ee',arms=ARMS,videos=50,objects=65,note='Official LVOS V1 valid, subset of V2; not a new untouched dataset for original paper. Native stride-5 metric/exclusions. 480p short edge. Same start objects jointly predicted; late-start group separately initialized and merged with later group precedence on overlap, uniformly all arms. No post-score tuning.')
        p=dest/'protocol.json'
        if p.exists():assert json.loads(p.read_text())==json.loads(json.dumps(protocol))
        else:save(p,protocol);save(dest/'manifest.json',meta)
        for i,(v,m) in enumerate(meta.items()):
            allframes=list(range(m['first'],m['final'],5))
            order=ARMS[i%len(ARMS):]+ARMS[:i%len(ARMS)]
            for arm in order:
                folder=dest/arm;folder.mkdir(exist_ok=True);p=folder/f'{v}.json'
                if p.exists():
                    r=json.loads(p.read_text())
                    with np.load(p.with_suffix('.npz')) as f:assert hashlib.sha256(f['preds'].tobytes()).hexdigest()==r['mask_sha256']
                    continue
                merged=np.zeros((len(allframes),m['size'][1],m['size'][0]),np.uint8)
                step=np.zeros(len(allframes));host=np.zeros(len(allframes));tokens=np.zeros(len(allframes));groups=[];overlaps=0
                for start,ids in sorted(m['groups'].items()):
                    end=max(int(m['ranges'][o]['end']) for o in ids);frames=list(range(start,end,5));initial,rescued=initial_mask(z,v,start,ids,m['size'])
                    r=S.run(S.BASE[arm],Frames(z,v,frames,m['size']),initial);pred=r.pop('preds')
                    assert np.array_equal(pred[0],initial)
                    off=(start-m['first'])//5;chunk=merged[off:off+len(frames)];mask=pred>0;overlaps+=int(np.count_nonzero((chunk>0)&mask));chunk[mask]=pred[mask]
                    step[off:off+len(frames)]+=r['steps'];host[off:off+len(frames)]+=r['host'];tokens[off:off+len(frames)]+=r['frame_tokens']
                    r.update(start=start,objects=ids,rescued=rescued);groups.append(r)
                r=dict(video=v,arm=arm,frames=len(allframes),frame_ids=allframes,shape=list(merged.shape),mask_sha256=hashlib.sha256(merged.tobytes()).hexdigest(),step_ms=float(np.median(step[1:])),host_ms=float(np.median(host[1:])),p95=float(np.percentile(step[1:],95)),tokens=float(tokens[1:].mean()),first_ms=float(step[0]),steps=step.tolist(),host=host.tolist(),frame_tokens=tokens.tolist(),groups=groups,overlap_pixels=overlaps)
                with p.with_suffix('.incomplete').open('wb') as f:np.savez_compressed(f,preds=merged)
                p.with_suffix('.incomplete').replace(p.with_suffix('.npz'));save(p,r)
                print('evaluation lvos_v1',i+1,len(meta),v,arm,len(allframes),r['step_ms'],flush=True)
            print('complete lvos_v1',i+1,len(meta),v,flush=True)
def score():
    sys.path.insert(0,str(EVAL));from lvos.metrics import db_eval_iou,db_eval_boundary
    from lvos.utils import db_statistics,db_statistics_var
    dest=HERE/'lvos_v1';meta=json.loads((dest/'manifest.json').read_text());seen=set((EVAL/'unseen_videos.txt').read_text().split())
    rows=[];videos=[]
    with zipfile.ZipFile(ARCHIVE) as z:
        for i,(v,m) in enumerate(meta.items()):
            for arm in ARMS:
                cache=dest/'scores'/arm/f'{v}.json';cache.parent.mkdir(parents=True,exist_ok=True)
                p=dest/arm/f'{v}.json';r=json.loads(p.read_text())
                if cache.exists():obs=json.loads(cache.read_text())
                else:
                    with np.load(p.with_suffix('.npz')) as f:pred=f['preds']
                    assert hashlib.sha256(pred.tobytes()).hexdigest()==r['mask_sha256']
                    obs=[]
                    for oid,rg in m['ranges'].items():
                        oid=int(oid);frames=list(range(int(rg['start']),int(rg['end']),5))[1:-1];j=[];ff=[]
                        assert len(frames)==int(rg['frame_nums'])-2
                        for f in frames:
                            gt=np.array(read_image(z,f'valid/Annotations/{v}/{f:08d}.png'))==oid
                            pm=pred[(f-m['first'])//5];up=np.array(Image.fromarray(pm).resize(tuple(m['native']),Image.Resampling.NEAREST))==oid
                            j.append(float(db_eval_iou(gt,up,None)));ff.append(float(db_eval_boundary(gt,up,None,use_cache=False)))
                        ja=np.array(j)[None];fa=np.array(ff)[None];jm,jr,_=db_statistics(ja);fm,fr,_=db_statistics(fa)
                        obs.append(dict(video=v,arm=arm,object=oid,frames=len(frames),unseen=v in seen,J=float(jm*100),F=float(fm*100),JF=float((jm+fm)*50),Jrecall=float(jr*100),Frecall=float(fr*100),V=float(db_statistics_var(ja,fa)*100),Jlast=float(np.mean(j[int(.75*len(j)):])*100),j=j,f=ff))
                    save(cache,obs)
                for o in obs:rows.append({k:v for k,v in o.items() if k not in ('j','f')})
                videos.append(dict(video=v,arm=arm,objects=len(obs),frames=r['frames'],JF=float(np.mean([o['JF'] for o in obs])),step_ms=r['step_ms'],host_ms=r['host_ms'],p95=r['p95'],tokens=r['tokens']))
            print('verified lvos_v1',i+1,len(meta),v,flush=True)
    assert len(videos)==150 and len(rows)==195
    sums=[]
    for arm in ARMS:
        vv=[r for r in videos if r['arm']==arm];oo=[r for r in rows if r['arm']==arm]
        sums.append(dict(arm=arm,videos=len(vv),objects=len(oo),frames=sum(r['frames'] for r in vv),**{k:float(np.mean([r[k] for r in oo])) for k in ('J','F','JF','V','Jlast')},**{k:float(np.mean([r[k] for r in vv])) for k in ('step_ms','host_ms','p95','tokens')}))
    table(dest/'objects.csv',rows);table(dest/'videos.csv',videos);table(dest/'summary.csv',sums);save(dest/'audit.json',dict(video_arms=len(videos),object_arms=len(rows),evaluator='pinned official J/F and V; native stride5 and exclusions',dataset='LVOS V1 validation / 50-video overlap of V2'))
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['infer','score','inspect']);a=p.parse_args()
    if a.phase=='infer':infer()
    elif a.phase=='score':score()
    else:
        with zipfile.ZipFile(ARCHIVE) as z:
            m=manifest(z);print('videos',len(m),'objects',sum(len(v['ranges']) for v in m.values()),'frames',sum((v['final']-v['first'])//5 for v in m.values()),'multi-start',[(k,v['groups']) for k,v in m.items() if len(v['groups'])>1])

