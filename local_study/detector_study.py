"""Actual YOLO11n + ByteTrack guided aViT comparator, common image and decoder geometry."""
import hashlib,json,os,sys,time
from pathlib import Path
import numpy as np
import torch
import publication_study as S
H=S.H;E=S.E;P=S.P;HERE=Path(__file__).resolve().parent
deps=HERE.parent/'publication_detector_deps';sys.path.insert(0,str(deps))
os.environ['YOLO_CONFIG_DIR']=str(HERE/'yolo_config')
from ultralytics import YOLO
from focus_avit.aspect import letterbox_frame
WEIGHTS=HERE/'yolo11n.pt'
CHECK='0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1'
def iou(a,b):
    inter=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    union=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter
    return inter/union if union else 0.
def load_model():
    assert hashlib.sha256(WEIGHTS.read_bytes()).hexdigest()==CHECK
    prev=os.environ.pop('TORCH_FORCE_WEIGHTS_ONLY_LOAD',None)
    try:return YOLO(str(WEIGHTS))
    finally:
        if prev is not None:os.environ['TORCH_FORCE_WEIGHTS_ONLY_LOAD']=prev
@torch.inference_mode()
def run(images,initial):
    ids=sorted(int(i) for i in np.unique(initial) if 0<i<255)
    H.set_arm('tf32','original')
    H.enc.reset_video(eval_mode='obj_tile',canvas_mode='reset',b_max=256,orig_hw=initial.shape)
    first=torch.from_numpy(initial.copy()).long().cuda();H.enc.set_prev_mask(first)
    h,w=initial.shape;side=min(h,w);left=(w-side)//2;top=(h-side)//2
    _,info=letterbox_frame(torch.zeros((3,h,w),dtype=torch.uint8),target_side=720)
    held={};owner={i:None for i in ids}
    for i in ids:
        y,x=np.nonzero(initial==i);held[i]=[float(x.min()),float(y.min()),float(x.max()+1),float(y.max()+1)]
    model=load_model()
    proc=S.NativeLog(H.net,cfg=H.cfg);proc.max_internal_size=-1
    runtime=E.Runtime(S.COMPONENTS);runtime.install()
    try:
        preds=[];steps=[];host=[];det_ms=[];trace=[]
        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();base=torch.cuda.memory_allocated()
        for n,im in enumerate(images):
            start=time.perf_counter();t=P.image_tensor(im);torch.cuda.synchronize();t0=time.perf_counter()
            square=im[top:top+side,left:left+side,::-1].copy()
            det=model.track(square,persist=True,tracker='bytetrack.yaml',agnostic_nms=True,imgsz=640,verbose=False,device='0')[0]
            tracks={}
            if det.boxes is not None and det.boxes.id is not None:
                for tid,b in zip(det.boxes.id.int().tolist(),det.boxes.xyxy.cpu().numpy()):
                    tracks[tid]=[float(b[0]+left),float(b[1]+top),float(b[2]+left),float(b[3]+top)]
            taken={o for o in owner.values() if o in tracks}
            src={}
            for oid in ids:
                if n>0 and owner[oid] in tracks:held[oid]=tracks[owner[oid]];src[str(oid)]='track';continue
                best=max([(iou(b,held[oid]),tid) for tid,b in tracks.items() if tid not in taken],default=(0.,None))
                src[str(oid)]='given' if n==0 else 'held'
                if best[0]>=.3:
                    owner[oid]=best[1];taken.add(best[1])
                    if n>0:held[oid]=tracks[best[1]];src[str(oid)]='track'
            fixes=[]
            for b in held.values():
                x=(b[0]+b[2])/2;y=(b[1]+b[3])/2
                fixes.append((int(np.clip(info.left+x*info.active_w/w,0,719)),int(np.clip(info.top+y*info.active_h/h,0,719))))
            H.enc.obj_tile_fixations=[fixes]
            torch.cuda.synchronize();det_ms.append((time.perf_counter()-t0)*1000)
            if n==0:out=proc.step(t,mask=first,objects=ids);pred=first
            else:out=proc.step(t);pred=proc.output_prob_to_mask(out).long()
            torch.cuda.synchronize();steps.append(1000*(time.perf_counter()-t0))
            if n:H.enc.set_prev_mask(pred)
            preds.append(pred.cpu().numpy().astype(np.uint8));host.append(1000*(time.perf_counter()-start));trace.append(src)
        stack=np.stack(preds);fs=H.enc.frame_stats
        return dict(preds=stack,steps=steps,host=host,step_ms=float(np.median(steps[1:])),host_ms=float(np.median(host[1:])),p95=float(np.percentile(steps[1:],95)),first_ms=steps[0],tokens=float(np.mean([x['tokens'] for x in fs[1:]])),frame_tokens=[float(x['tokens']) for x in fs],encoder_ms=float(np.median([x['ms_enc'] for x in fs[1:]])),detector_ms=float(np.median(det_ms[1:])),detector_frame_ms=det_ms,peak_increment_MiB=(torch.cuda.max_memory_allocated()-base)/2**20,resident_MiB=base/2**20,mask_sha256=hashlib.sha256(stack.tobytes()).hexdigest(),memory_events=proc.memory_events,sensory_events=[],policy_trace=[],tracker_trace=trace,runtime_stats=runtime.stats)
    finally:runtime.restore()
def main():
    phase='detector';dest=HERE/phase
    from ultralytics import __version__
    assert __version__=='8.4.211'
    protocol=dict(source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),detector_sha256=CHECK,ultralytics=__version__,comparison='YOLO11n/ByteTrack center-square upstream detection, mapped back to common letterboxed VOS input, first frame annotation association (no later ground truth), hold track on disappearance, no oracle mover, detector wall time included. Same TF32 and exact runtime applied.')
    dest.mkdir(exist_ok=True);p=dest/'protocol.json'
    if p.exists():assert json.loads(p.read_text())==protocol
    else:p.write_text(json.dumps(protocol,indent=2))
    for ds,manifest in S.L.manifests().items():
        for index,(v,meta) in enumerate(manifest.items()):
            folder=dest/ds/'obj_tile_detector';folder.mkdir(parents=True,exist_ok=True);p=folder/f'{v}.json'
            if p.exists():
                r=json.loads(p.read_text())
                with np.load(p.with_suffix('.npz')) as z:assert hashlib.sha256(z['preds'].tobytes()).hexdigest()==r['mask_sha256']
                continue
            images,initial,gt,rescued=S.load_data(ds,v,meta);r=run(images,initial);pred=r.pop('preds')
            r.update(video=v,dataset=ds,arm='obj_tile_detector',phase=phase,config=['tf32','obj_tile_detector','native',False,True],frames=len(images),data_size=[pred.shape[2],pred.shape[1]],initial_rescued=rescued)
            if gt is not None:
                ids=sorted(int(x) for x in np.unique(initial) if 0<x<255);off,_=H.score_video_davis_both(pred,gt,ids,device='cuda');r['J_F']={str(k):[100*j,100*f] for k,(j,f) in off.items()};r['JF']=float(np.mean(list(r['J_F'].values())))
            with p.with_suffix('.incomplete').open('wb') as f:np.savez_compressed(f,preds=pred)
            p.with_suffix('.incomplete').replace(p.with_suffix('.npz'))
            tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(r,allow_nan=False));tmp.replace(p)
            print('evaluation',phase,ds,index+1,len(manifest),v,r.get('JF','deferred'),r['step_ms'],r['detector_ms'],flush=True)
    print('DONE detector',flush=True)
if __name__=='__main__':main()

