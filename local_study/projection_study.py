"""Local 3-seed projection-only supervised training sensitivity and backbone feasibility.
This is a 256px two-frame training diagnostic, not a reproduction of original 480px 3000-iteration training.
"""
import argparse,csv,hashlib,io,json,os,random,sys,time,zipfile
from pathlib import Path
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
import publication_study as S
H=S.H;HERE=Path(__file__).resolve().parent
DEST=HERE/'projection';DEST.mkdir(exist_ok=True)
SEEDS=(17,42,73);STEPS=600;SIZE=256;PREFIX=('pix_feat_proj.','key_proj.pix_feat_proj.')
def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def tensor_digest(d):
    h=hashlib.sha256()
    for k,v in sorted(d.items()):
        h.update(k.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()
def projection():return {k:v for k,v in H.net.state_dict().items() if k.startswith(PREFIX)}
def rest():return {k:v for k,v in H.net.state_dict().items() if not k.startswith(PREFIX)}
def protocol():
    p=DEST/'protocol.json';v=dict(source=digest(Path(__file__)),seeds=SEEDS,steps=STEPS,size=SIZE,optimizer='AdamW lr 3e-4 weight decay 1e-4',train='official DAVIS 2017 train only; five uniformly spaced annotated frames per video; fixed two-frame pairs with common annotated objects; 256 square input; frozen pretrained multi-fovea encoder and all nonprojection Cutie parameters; two newly initialized projection convs, joint segmentation cross-entropy plus foreground dice. No validation selection. Full DAVIS and VOST each seed.')
    if p.exists():assert json.loads(p.read_text())==json.loads(json.dumps(v))
    else:p.write_text(json.dumps(v,indent=2))
def im(z,name):return Image.open(io.BytesIO(z.read(name)))
@torch.no_grad()
def cache_features():
    root=DEST/'features';root.mkdir(exist_ok=True)
    H.set_arm('tf32','original')
    with zipfile.ZipFile(H.d/'davis.zip') as z:
        vids=z.read('DAVIS/ImageSets/2017/train.txt').decode().split()
        val=z.read('DAVIS/ImageSets/2017/val.txt').decode().split()
        assert len(vids)==60 and not set(vids)&set(val)
        names=z.namelist()
        for i,v in enumerate(vids):
            path=root/f'{v}.pt'
            if path.exists():continue
            images=sorted(x for x in names if x.startswith(f'DAVIS/JPEGImages/480p/{v}/') and x.endswith('.jpg'))
            idx=np.unique(np.linspace(0,len(images)-1,5).round().astype(int));records=[]
            for ix in idx:
                name=images[ix];frame=Path(name).stem
                src=np.array(im(z,name).convert('RGB').resize((SIZE,SIZE),Image.Resampling.BILINEAR))
                mask=np.array(im(z,f'DAVIS/Annotations/480p/{v}/{frame}.png').resize((SIZE,SIZE),Image.Resampling.NEAREST))
                H.enc.reset_video(eval_mode='full16',canvas_mode='reset',b_max=256,orig_hw=mask.shape)
                img=torch.from_numpy(src.copy()).permute(2,0,1).float()[None].cuda()/255
                fs=H.enc((img-H.net.pixel_mean)/H.net.pixel_std)
                records.append(dict(frame=frame,rgb=torch.from_numpy(src.copy()),mask=torch.from_numpy(mask.copy()),features=tuple(t.detach().cpu().half() for t in fs)))
            tmp=path.with_suffix('.tmp');torch.save(records,tmp);tmp.replace(path)
            print('cached',i+1,len(vids),v,len(records),flush=True)
def load_cache():
    root=DEST/'features';paths=sorted(root.glob('*.pt'));assert len(paths)==60
    data={p.stem:torch.load(p,map_location='cpu',weights_only=True) for p in paths}
    for records in data.values():
        for rec in records:
            rec['rgb']=rec['rgb'].numpy()
            rec['mask']=rec['mask'].numpy()
    pairs=[]
    for v,recs in data.items():
        for i in range(len(recs)-1):
            for j in range(i+1,len(recs)):
                ids=sorted((set(np.unique(recs[i]['mask']))&set(np.unique(recs[j]['mask'])))-{0,255})
                if ids:pairs.append((v,i,j,[int(x) for x in ids[:2]]))
    return data,pairs
def tens(rec):
    rgb=torch.from_numpy(rec['rgb'].copy()).permute(2,0,1)[None].float().cuda()/255
    return rgb,[x.cuda().float() for x in rec['features']]
def mask_labels(mask,ids):
    out=np.zeros(mask.shape,np.int64)
    for k,o in enumerate(ids,1):out[mask==o]=k
    return torch.from_numpy(out)[None].cuda()
def train_step(net,a,b,ids):
    rgb0,fs0=tens(a);rgb1,fs1=tens(b);y0=mask_labels(a['mask'],ids);y1=mask_labels(b['mask'],ids)
    obj=torch.tensor(range(1,len(ids)+1),device='cuda')[None,:,None,None]
    m0=(y0[:,None]==obj).float();m1=(y1[:,None]==obj).float();selector=torch.ones((1,len(ids),1,1),device='cuda')
    p0=net.pix_feat_proj(fs0[0]);p1=net.pix_feat_proj(fs1[0])
    k0,s0,_=net.transform_key(fs0[0]);k1,_,q1=net.transform_key(fs1[0])
    sensory=torch.zeros((1,len(ids),net.sensory_dim,*k0.shape[-2:]),device='cuda')
    value,sensory,sums,_=net.encode_mask(rgb0,p0,sensory,m0)
    # The pinned training wrapper returns an auxiliary attention mask only in training mode.
    # Keep frozen Cutie in eval mode and execute its identical memory-read arithmetic without the unused auxiliary keys.
    from cutie.model.utils.memory_utils import get_affinity,readout
    with torch.autocast('cuda',enabled=False):
        affinity=get_affinity(k0.unsqueeze(2).float(),s0.unsqueeze(2).float(),k1.float(),q1.float())
        visual=readout(affinity,value.unsqueeze(3).flatten(1,2).float()).view(1,len(ids),net.value_dim,*k1.shape[-2:])
    fused=net.pixel_fusion(p1,visual,sensory,m0)
    read,_=net.readout_query(fused,sums.unsqueeze(2),selector=selector)
    _,logits,prob=net.segment(fs1,read,sensory,selector=selector)
    ce=F.cross_entropy(logits,y1)
    pp=prob[:,1:];dice=1-((2*(pp*m1).sum((2,3))+1)/(pp.sum((2,3))+m1.sum((2,3))+1)).mean()
    return ce+dice
def train():
    protocol();cache_features();data,pairs=load_cache();print('training pairs',len(pairs),flush=True)
    net=H.net;net.eval()
    allparam=dict(net.named_parameters());trainable=[v for k,v in allparam.items() if k.startswith(PREFIX)]
    assert sum(v.numel() for v in trainable)==393728
    for k,p in allparam.items():p.requires_grad_(k.startswith(PREFIX))
    resthash=tensor_digest(rest())
    for seed in SEEDS:
        checkpoint=DEST/f'seed{seed}.pt'
        if checkpoint.exists():continue
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
        net.pix_feat_proj.reset_parameters();net.key_proj.pix_feat_proj.reset_parameters()
        init_hash=tensor_digest(projection());rng=np.random.default_rng(seed)
        opt=torch.optim.AdamW(trainable,lr=3e-4,weight_decay=1e-4);losses=[]
        for step in range(STEPS):
            v,i,j,ids=pairs[int(rng.integers(len(pairs)))];a,b=data[v][i],data[v][j]
            opt.zero_grad(set_to_none=True);loss=train_step(net,a,b,ids)
            assert bool(torch.isfinite(loss));loss.backward();torch.nn.utils.clip_grad_norm_(trainable,5.)
            opt.step();losses.append(float(loss.detach()))
            if (step+1)%50==0:print('train',seed,step+1,STEPS,float(np.mean(losses[-50:])),flush=True)
        assert tensor_digest(rest())==resthash
        state={k:v.detach().cpu().clone() for k,v in projection().items()};tmp=checkpoint.with_suffix('.tmp');torch.save(state,tmp);tmp.replace(checkpoint)
        (DEST/f'seed{seed}.json').write_text(json.dumps(dict(seed=seed,steps=STEPS,losses=losses,initial_hash=init_hash,projection_hash=tensor_digest(state),other_weights_hash=resthash,checkpoint_sha256=digest(checkpoint),trainable=sum(v.numel() for v in trainable))))
        print('trained',seed,digest(checkpoint),flush=True)
    print('DONE projection_train',flush=True)
def set_projection(d):
    with torch.no_grad():
        current=H.net.state_dict()
        assert set(d)==set(projection())
        for k,v in d.items():current[k].copy_(v)
def save_case(phase,ds,v,arm,r,images,initial,gt,rescued):
    folder=HERE/phase/ds/arm;folder.mkdir(parents=True,exist_ok=True);p=folder/f'{v}.json'
    pred=r.pop('preds');assert np.array_equal(pred[0],initial)
    r.update(video=v,dataset=ds,arm=arm,phase=phase,config=S.BASE['latest'],frames=len(images),data_size=[pred.shape[2],pred.shape[1]],initial_rescued=rescued)
    if gt is not None:
        ids=sorted(int(x) for x in np.unique(initial) if 0<x<255);off,_=H.score_video_davis_both(pred,gt,ids,device='cuda');r['J_F']={str(k):[100*j,100*f] for k,(j,f) in off.items()};r['JF']=float(np.mean(list(r['J_F'].values())))
    with p.with_suffix('.incomplete').open('wb') as f:np.savez_compressed(f,preds=pred)
    p.with_suffix('.incomplete').replace(p.with_suffix('.npz'));tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(r,allow_nan=False));tmp.replace(p)
    print('evaluation',phase,ds,v,arm,r.get('JF','deferred'),r['step_ms'],flush=True)
def evaluate():
    protocol();original={k:v.detach().cpu().clone() for k,v in projection().items()};states={'latest':original}
    for seed in SEEDS:states[f'seed{seed}']=torch.load(DEST/f'seed{seed}.pt',map_location='cpu',weights_only=True)
    arms=list(states)
    for ds,manifest in S.L.manifests().items():
        for i,(v,meta) in enumerate(manifest.items()):
            images,initial,gt,rescued=S.load_data(ds,v,meta)
            for arm in arms[i%len(arms):]+arms[:i%len(arms)]:
                p=HERE/'projection_eval'/ds/arm/f'{v}.json'
                if p.exists():continue
                set_projection(states[arm]);r=S.run(S.BASE['latest'],images,initial);save_case('projection_eval',ds,v,arm,r,images,initial,gt,rescued)
            print('complete projection_eval',ds,i+1,len(manifest),v,flush=True)
    set_projection(original);print('DONE projection_eval',flush=True)
def alternate():
    import avit
    path=HERE/'avit_levelsets.pt';assert digest(path)=='fd6a6304af88fa69a1ceea1f76c9ea33eab9c3add2501029455453c536370b61'
    # This is cross-checkpoint transfer with existing projection, explicitly a feasibility diagnostic.
    runner=H.enc._avit_runner
    original=runner
    original.m.cpu();original.enc.cpu();object.__setattr__(H.enc,'_avit_runner',None)
    del runner
    torch.cuda.empty_cache()
    new=avit.load(str(path),device='cuda');new.m.eval().requires_grad_(False);new.enc.eval().requires_grad_(False)
    object.__setattr__(H.enc,'_avit_runner',new)
    for ds,manifest in S.L.manifests().items():
        for v in S.PILOT[ds]:
            images,initial,gt,rescued=S.load_data(ds,v,manifest[v]);p=HERE/'alternate_backbone'/ds/'levelsets'/f'{v}.json'
            if p.exists():continue
            r=S.run(S.BASE['latest'],images,initial);save_case('alternate_backbone',ds,v,'levelsets',r,images,initial,gt,rescued)
    print('DONE alternate_backbone',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['train','eval','alternate']);a=p.parse_args()
    {'train':train,'eval':evaluate,'alternate':alternate}[a.phase]()

