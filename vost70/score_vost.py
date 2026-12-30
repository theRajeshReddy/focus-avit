"""Streaming implementation of the pinned official VOST J / J_last evaluation.

The native-sized evaluator allocates several huge float64 arrays per sequence.
These integer cell counts are algebraically identical to its nearest-upsampled
mask intersections/unions, and are checked against its actual functions.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path
import warnings
import numpy as np
from PIL import Image
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'official_source/evaluation'))
from source.metrics import db_eval_iou
from source.utils import db_statistics


def cell_mapping(size,native_size):
    w,h=size
    return np.array(Image.fromarray(np.arange(w*h,dtype=np.int32).reshape(h,w)).resize(native_size,Image.Resampling.NEAREST)).ravel()


def frame_counts(gt,mapping,weight,num_objects):
    flat=gt.ravel()
    assert len(flat)==len(mapping)
    void=np.bincount(mapping[flat==255],minlength=len(weight))
    cells=[np.bincount(mapping[flat==oid],minlength=len(weight)) for oid in range(1,num_objects+1)]
    return np.stack(cells),void


def jaccard(pred,counts,void,weight):
    n=len(counts)
    flat=pred.ravel()
    pred_area=np.bincount(flat,weights=weight,minlength=n+1)[1:n+1]
    pred_void=np.bincount(flat,weights=void,minlength=n+1)[1:n+1]
    inter=np.array([cells[flat==oid].sum() for oid,cells in enumerate(counts,1)])
    gt_area=counts.sum(1)
    union=gt_area+pred_area-inter
    union_void=union-pred_void
    j=np.divide(inter,union,out=np.ones(n,dtype=float),where=union>0)
    j_void=np.divide(inter,union_void,out=np.ones(n,dtype=float),where=union_void>0)
    return j,j_void


def stats(values):
    """Exact official db_statistics including its decay-bin implementation."""
    last=int(np.floor(len(values)*.75))
    return dict(J=list(map(float,db_statistics(values))),J_last=list(map(float,db_statistics(values[last:]))))


def score_video(video,result_root,expected_arms=None,force=False):
    manifest=json.loads((HERE/'dataset/manifest.json').read_text(encoding='utf-8'))
    meta=manifest['videos'][video]
    files=list(sorted(result_root.glob(f'*/{video}_*.json')))
    if expected_arms is not None:assert {p.parent.name for p in files}==set(expected_arms),(video,len(files))
    if not files:return
    destination=HERE/'scores'/result_root.name/f'{video}.json'
    destination.parent.mkdir(parents=True,exist_ok=True)
    if destination.exists() and not force:
        saved=json.loads(destination.read_text())
        assert set(saved['arms'])=={p.parent.name for p in files}
        return
    predictions={};records={}
    for p in files:
        r=json.loads(p.read_text())
        with np.load(p.with_suffix('.npz')) as z:pred=z['preds']
        assert hashlib.sha256(pred.tobytes()).hexdigest()==r['mask_sha256']
        assert pred.shape[0]==meta['frames'] and set(np.unique(pred)).issubset({0,*meta['initial_ids']})
        predictions[p.parent.name]=pred
        records[p.parent.name]=r
    sizes={tuple(r['data_size']) for r in records.values()}
    assert len(sizes)==1,(video,sizes)
    size=sizes.pop();native_size=tuple(meta['source_size'])
    mapping=cell_mapping(size,native_size)
    weight=np.bincount(mapping,minlength=size[0]*size[1])
    n=meta['max_id']
    masks=sorted((HERE/'dataset/Annotations'/video).glob('*.png'))
    assert len(masks)==meta['frames']
    official={a:[] for a in predictions};corrected={a:[] for a in predictions}
    parity_count=0
    sample_frames={1,(len(masks)-2)//2,len(masks)-2}
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        for i in range(1,len(masks)-1):
            gt=np.array(Image.open(masks[i]))
            assert gt.shape==native_size[::-1]
            counts,void=frame_counts(gt,mapping,weight,n)
            for a,pred in predictions.items():
                j,j_void=jaccard(pred[i],counts,void,weight)
                official[a].append(j);corrected[a].append(j_void)
                if i in sample_frames:
                    native_pred=np.array(Image.fromarray(pred[i]).resize(native_size,Image.Resampling.NEAREST))
                    for oid in range(1,n+1):
                        ref=db_eval_iou(gt==oid,native_pred==oid,None)
                        ref_void=db_eval_iou(gt==oid,native_pred==oid,gt==255)
                        assert abs(j[oid-1]-ref)<1e-12,(a,video,i,oid)
                        assert abs(j_void[oid-1]-ref_void)<1e-12,(a,video,i,oid)
                        parity_count+=2
    outputs={}
    for a in predictions:
        arr=np.array(official[a]).T;arr_void=np.array(corrected[a]).T
        outputs[a]=dict(official={str(i+1):stats(x) for i,x in enumerate(arr)},
                        void_aware={str(i+1):stats(x) for i,x in enumerate(arr_void)},
                        frame_J=arr.tolist(),frame_J_void=arr_void.tolist(),mask_sha256=records[a]['mask_sha256'])
    out=dict(video=video,frames=meta['frames'],objects=n,native_size=native_size,inference_size=size,parity_checks=parity_count,arms=outputs)
    tmp=destination.with_suffix('.tmp');tmp.write_text(json.dumps(out,allow_nan=False));tmp.replace(destination)
    print('official scored',video,len(outputs),'arms',n,'objects',parity_count,'reference checks',flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('session')
    p.add_argument('--force',action='store_true')
    p.add_argument('--video')
    args=p.parse_args()
    root=HERE/'runs'/args.session
    manifest=json.loads((HERE/'dataset/manifest.json').read_text())['videos']
    for v in ([args.video] if args.video else manifest):
        score_video(v,root,force=args.force)

if __name__=='__main__':main()
