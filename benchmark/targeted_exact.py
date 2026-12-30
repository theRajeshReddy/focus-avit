"""Frozen L4 precision screen; selected candidate can be evaluated on the full splits."""
import argparse,base64,contextlib,hashlib,json,sys
from pathlib import Path
import numpy as np
import torch
import publication_study as S
from exact_runtime import optimized
HERE=Path(__file__).resolve().parent
ARMS={
 'dense_default_fast':S.BASE['dense_default_fast'],
 'latest':S.BASE['latest'],
 'latest_exact':S.BASE['latest'],
}
def run_arm(arm,images,initial,profile=False):
    with optimized(S) if arm=='latest_exact' else contextlib.nullcontext():
        return S.run(ARMS[arm],images,initial,profile=profile)
def emit(path):
    data=path.read_bytes()
    print('artifact',path.relative_to(HERE).as_posix(),hashlib.sha256(data).hexdigest(),flush=True)
def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,allow_nan=False))
    tmp.replace(path)
    emit(path)
def save_run(phase,ds,v,meta,arm,images,initial,gt,rescued):
    path=HERE/phase/ds/arm/f'{v}.json'
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        with np.load(path.with_suffix('.npz')) as z:
            assert hashlib.sha256(z['preds'].tobytes()).hexdigest()==json.loads(path.read_text())['mask_sha256']
        return
    r=run_arm(arm,images,initial);pred=r.pop('preds')
    assert np.array_equal(pred[0],initial)
    fs=S.H.enc.frame_stats[1:]
    r['encoder_subtimings']={k:float(np.median([x[k] for x in fs])) for k in ('ms_plan','ms_qt','ms_avit','ms_enc') if fs and all(k in x for x in fs)}
    r.update(video=v,dataset=ds,arm=arm,phase=phase,config=ARMS[arm],frames=len(images),data_size=[pred.shape[2],pred.shape[1]],initial_rescued=rescued)
    if gt is not None:
        ids=sorted(int(x) for x in np.unique(initial) if 0<x<255)
        off,_=S.H.score_video_davis_both(pred,gt,ids,device='cuda')
        r['J_F']={str(k):[100*j,100*f] for k,(j,f) in off.items()}
        r['JF']=float(np.mean(list(r['J_F'].values())))
    with path.with_suffix('.incomplete').open('wb') as stream:np.savez_compressed(stream,preds=pred)
    path.with_suffix('.incomplete').replace(path.with_suffix('.npz'))
    emit(path.with_suffix('.npz'));write(path,r)
    print('evaluation',phase,ds,v,arm,r.get('JF','deferred'),r['step_ms'],r['mask_sha256'],flush=True)
def main():
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['system_pilot','system_full']);p.add_argument('--candidate',choices=list(ARMS)[2:]);a=p.parse_args()
    assert 'L4' in torch.cuda.get_device_name(),torch.cuda.get_device_name()
    arms=list(ARMS) if a.phase=='system_pilot' else ['dense_default_fast','latest',a.candidate]
    assert all(arms)
    write(HERE/a.phase/'run_protocol.json',dict(phase=a.phase,arms={k:ARMS[k] for k in arms},pilot=S.PILOT,torch=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(),source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    for ds,manifest in S.L.manifests().items():
        vids=S.PILOT[ds] if a.phase=='system_pilot' else list(manifest)
        for index,v in enumerate(vids):
            images,initial,gt,rescued=S.load_data(ds,v,manifest[v])
            # Warm the first video (prefix, excluded from evaluation).
            if index==0:
                for arm in arms:run_arm(arm,images[:min(8,len(images))],initial)
            order=arms[index%len(arms):]+arms[:index%len(arms)]
            for arm in order:
                save_run(a.phase,ds,v,manifest[v],arm,images,initial,gt,rescued)
            if a.phase=='system_pilot' and index==0:
                for arm in arms:
                    result=run_arm(arm,images[:min(32,len(images))],initial,profile=True)
                    result.pop('preds')
                    # Instrumented runs are diagnostic only.
                    write(HERE/a.phase/'profile'/ds/(arm+'.json'),dict(video=v,frames=len(result['steps']),profile=result['profile'],step_ms=result['step_ms'],runtime_stats=result['runtime_stats']))
            print('complete',a.phase,ds,index+1,len(vids),v,flush=True)
    print('DONE',a.phase,flush=True)
if __name__=='__main__':main()

