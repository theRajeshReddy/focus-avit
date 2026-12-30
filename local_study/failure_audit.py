"""Read-only failure/recovery audit of the immutable latest and historical dense predictions."""
import os,csv,json,hashlib,sys
from pathlib import Path
import numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parents[1]
HERE=Path(__file__).resolve().parent
D=Path(os.environ['FOCUS_INPUT_ROOT'])
sys.path.insert(0,str(ROOT/'vost70'));from score_vost import cell_mapping,frame_counts,jaccard
def read_csv(p):
    with p.open(newline='') as f:return list(csv.DictReader(f))
def table(p,rows):
    with p.open('w',newline='',encoding='utf8') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def get_dense(ds,v):
    if ds=='davis':
        p=ROOT/'results/timing02/default_original_0'/f'{v}_0.json'
        return p
    base=ROOT/'vost70'
    # Find the exact source referenced by the historical row, match digest.
    rr=next(r for r in read_csv(base/'full_videos.csv') if r['video']==v and r['arm']=='dense_default')
    candidates=list((base/'runs').glob(f'**/dense_default/{v}_*.json'))
    for c in candidates:
        r=json.loads(c.read_text())
        if r.get('mask_sha256')==rr['mask_sha256']:return c
    raise FileNotFoundError((v,candidates))
def load(p):
    r=json.loads(p.read_text())
    with np.load(p.with_suffix('.npz')) as z:pred=z['preds']
    assert hashlib.sha256(pred.tobytes()).hexdigest()==r['mask_sha256'];return r,pred
def main():
    dest=HERE/'failure_audit';dest.mkdir(exist_ok=True)
    if all((dest/name).is_file() for name in ('frames.csv','objects.csv','episodes.csv','videos.csv','summary.csv','stratified_summary.csv')):
        print('Existing completed failure audit retained',flush=True);return
    rows=[];objs=[];episodes=[];video_rows=[]
    manifests=dict(davis=json.loads((D/'val30.json').read_text()),vost=json.loads((ROOT/'vost70/dataset/manifest.json').read_text())['videos'])
    for ds,m in manifests.items():
        for v,meta in m.items():
            cache=dest/'cache'/ds/f'{v}.json';cache.parent.mkdir(parents=True,exist_ok=True)
            if cache.exists():
                x=json.loads(cache.read_text());rows.extend(x['rows']);objs.extend(x['objects']);episodes.extend(x['episodes']);video_rows.extend(x['videos']);continue
            rec,pred=load(ROOT/'encoder_cutie_optimization/full'/ds/'combined'/f'{v}.json')
            old,base=load(get_dense(ds,v))
            assert pred.shape==base.shape
            paths=sorted((D/'DAVIS/Annotations/480p'/v if ds=='davis' else ROOT/'vost70/dataset/Annotations'/v).glob('*.png'))
            first=np.array(Image.open(paths[0]));ids=sorted(int(i) for i in np.unique(first) if 0<i<255)
            if ds=='vost':
                size=tuple(rec['data_size']);native=tuple(meta['source_size']);mapping=cell_mapping(size,native);weight=np.bincount(mapping,minlength=size[0]*size[1]);n=meta['max_id']
            events={e['frame']:e for e in rec['memory_events']};last=0;last_writes={o:0 for o in ids}
            current=[]
            for i in range(1,len(paths)-1):
                gt=np.array(Image.open(paths[i]))
                if ds=='vost':
                    counts,void=frame_counts(gt,mapping,weight,n);j,jv=jaccard(pred[i],counts,void,weight);b,bv=jaccard(base[i],counts,void,weight)
                else:
                    j=[];b=[]
                    for oid in ids:
                        g=gt==oid;pp=pred[i]==oid;bb=base[i]==oid
                        a=np.count_nonzero(g|pp);z=np.count_nonzero(g|bb)
                        j.append(np.count_nonzero(g&pp)/a if a else 1.);b.append(np.count_nonzero(g&bb)/z if z else 1.)
                ev=events.get(i);oldgap=i-last
                if ev and ev['accepted_ids']:
                    last=i
                    for o in ev['accepted_ids']:last_writes[o]=i
                for k,oid in enumerate(ids):
                    ix=oid-1 if ds=='vost' else k
                    area=int(np.count_nonzero(gt==oid));pa=int(np.count_nonzero(pred[i]==oid))
                    t=rec['policy_trace'][i]
                    current.append(dict(dataset=ds,video=v,frame=i,object=oid,gt_area=area,pred_area=pa,J=float(j[ix]),dense_J=float(b[ix]),delta=float(j[ix]-b[ix]),visible=area>=10,absent_pred=pa==0,decision=t['decision'],cap=t['cap'],tokens=rec['frame_tokens'][i],write_gap=oldgap,object_write_gap=i-last_writes[oid],write_candidate=ev is not None,accepted=oid in ev['accepted_ids'] if ev else False,confidence=float(ev['confidence'][ev['ids'].index(oid)]) if ev and oid in ev['ids'] else None))
            co=[];ce=[]
            for oid in ids:
                rr=[r for r in current if r['object']==oid];visible=[r for r in rr if r['visible']]
                fail=[r for r in visible if r['J']<.1];densefail=[r for r in visible if r['dense_J']<.1];absent=[r for r in visible if r['absent_pred']]
                active=None
                for r in rr:
                    if r['visible'] and r['J']<.1 and active is None:active=r['frame']
                    if active is not None and r['visible'] and r['J']>=.5:
                        ce.append(dict(dataset=ds,video=v,object=oid,start=active,end=r['frame'],duration=r['frame']-active,recovered=True));active=None
                if active is not None:ce.append(dict(dataset=ds,video=v,object=oid,start=active,end=rr[-1]['frame'],duration=rr[-1]['frame']-active+1,recovered=False))
                co.append(dict(dataset=ds,video=v,object=oid,visible_frames=len(visible),failure_frames=len(fail),dense_failure_frames=len(densefail),absent_frames=len(absent),J=float(np.mean([r['J'] for r in rr])),dense_J=float(np.mean([r['dense_J'] for r in rr])),mean_gt_area=float(np.mean([r['gt_area'] for r in visible])) if visible else 0.,max_object_write_gap=max(r['object_write_gap'] for r in rr)))
            cv=[dict(dataset=ds,video=v,frames=rec['frames'],objects=len(ids),J=float(np.mean([r['J'] for r in co])),dense_J=float(np.mean([r['dense_J'] for r in co])),visible_frames=sum(r['visible_frames'] for r in co),failure_frames=sum(r['failure_frames'] for r in co),dense_failure_frames=sum(r['dense_failure_frames'] for r in co),episodes=len(ce),recovered=sum(r['recovered'] for r in ce),step_ms=rec['step_ms'],tokens=rec['tokens'],dense_frames=sum(t['decision']=='dense' for t in rec['policy_trace']),rgb_frames=sum(t['decision']=='rgb' for t in rec['policy_trace']),recovery_frames=sum(t['decision']=='recovery' for t in rec['policy_trace']),mask_frames=sum(t['decision']=='mask' for t in rec['policy_trace']))]
            x=dict(rows=current,objects=co,episodes=ce,videos=cv)
            tmp=cache.with_suffix('.tmp');tmp.write_text(json.dumps(x,allow_nan=False));tmp.replace(cache)
            rows.extend(current);objs.extend(co);episodes.extend(ce);video_rows.extend(cv)
            print('audited',ds,v,len(current),len(ce),flush=True)
    table(dest/'frames.csv',rows);table(dest/'objects.csv',objs);table(dest/'episodes.csv',episodes);table(dest/'videos.csv',video_rows)
    summary=[]
    for ds in manifests:
        rs=[r for r in rows if r['dataset']==ds and r['visible']];es=[e for e in episodes if e['dataset']==ds]
        summary.append(dict(dataset=ds,visible_object_frames=len(rs),latest_J_lt_0_1=sum(r['J']<.1 for r in rs),dense_J_lt_0_1=sum(r['dense_J']<.1 for r in rs),latest_absent=sum(r['absent_pred'] for r in rs),episodes=len(es),recovered=sum(e['recovered'] for e in es),median_recovery_frames=float(np.median([e['duration'] for e in es if e['recovered']]))))
    table(dest/'summary.csv',summary)
    print('AUDIT COMPLETE',summary,flush=True)
if __name__=='__main__':main()

