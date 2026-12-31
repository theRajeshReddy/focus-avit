"""Independent metric verification and per-phase summaries for the local study."""
import argparse,csv,hashlib,json,os,sys,warnings
from pathlib import Path
import numpy as np
from PIL import Image
HERE=Path(__file__).resolve().parent
ROOT=Path(__file__).resolve().parents[1]
D=Path(os.environ['FOCUS_INPUT_ROOT'])
sys.path.insert(0,str(ROOT));from verify import score_mask_official
sys.path.insert(0,str(ROOT/'vost70'));from score_vost import cell_mapping,frame_counts,jaccard,stats,db_eval_iou
def table(path,rows):
    with path.open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def save(p,x):
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(x,allow_nan=False));tmp.replace(p)
def load(path):
    r=json.loads(path.read_text())
    with np.load(path.with_suffix('.npz')) as z:pred=z['preds']
    assert hashlib.sha256(pred.tobytes()).hexdigest()==r['mask_sha256']
    assert len(pred)==r['frames']==len(r['frame_tokens'])==len(r['steps'])==len(r['host'])
    return r,pred
def audit_memory(r,ids):
    _,spatial,guard,sensory,_=r['config'];events=r['memory_events']
    if not events:return
    assert events[0]['frame']==0 and events[0]['accepted_ids']==ids
    if guard=='native':
        assert all(e['accepted_ids']==ids for e in events)
        return
    anchor=np.array(events[0]['areas'],np.float32)
    last=0;pers=[0]*len(ids);ed={e['frame']:e for e in events};sd={e['frame']:e for e in r['sensory_events']}
    for i in range(r['frames']):
        gap=i-last
        assert (i in sd)==(sensory and gap>5),(r['arm'],i,gap)
        if i in sd:
            s=sd[i];rel=(np.array(s['areas'],np.float32)>=.2*anchor.clip(min=1))&(np.array(s['confidence'],np.float32)>=np.float32(.85))
            assert rel.tolist()==s['applied']
        assert (i in ed)==(i==0 or gap>=5),(r['arm'],i,gap)
        if i not in ed:continue
        e=ed[i];rel=(np.array(e['areas'],np.float32)>=.2*anchor.clip(min=1))&(np.array(e['confidence'],np.float32)>=np.float32(.85))
        chosen=ids if i==0 or guard=='none' or (guard=='strict' and rel.all()) else [] if guard=='strict' else [o for o,b in zip(ids,rel) if b]
        if guard=='matched':chosen=e['accepted_ids']
        assert e['accepted_ids']==chosen and e['static_reliable']==rel.tolist(),(r['arm'],i,e,chosen)
        if chosen:
            last=i
            for o in chosen:pers[ids.index(o)]=i
        assert e['last_object_writes']==pers
        bucket=[o for b in e['buckets'] for o in b];assert sorted(bucket)==ids
    if spatial in ('anchor','noanchor'):
        assert len(r['policy_trace'])==r['frames']
        assert all(t['frame']==i and r['frame_tokens'][i]<=t['cap'] for i,t in enumerate(r['policy_trace']))
        if spatial=='anchor':assert r['policy_trace'][0]['decision']=='dense'
def score_one(ds,v,meta,arms,phase):
    cache=HERE/phase/'scores'/ds/f'{v}.json';cache.parent.mkdir(parents=True,exist_ok=True)
    # Recompute from verified inputs instead of trusting an earlier score file.
    records={};preds={}
    for arm in arms:records[arm],preds[arm]=load(HERE/phase/ds/arm/f'{v}.json')
    ref=records[arms[0]];size=tuple(ref['data_size'])
    paths=sorted((D/'DAVIS/Annotations/480p'/v if ds=='davis' else ROOT/'vost70/dataset/Annotations'/v).glob('*.png'))
    native=np.array(Image.open(paths[0]));ids=sorted(int(i) for i in np.unique(native) if 0<i<255)
    first=np.array(Image.open(paths[0]).resize(size,Image.Resampling.NEAREST));first=np.where(first==255,0,first).astype(np.uint8)
    rescued=[]
    if ds=='vost':
        w,h=meta['source_size']
        for oid in ids:
            if np.any(first==oid):continue
            yy,xx=np.nonzero(native==oid);cy=min(size[1]-1,int(yy[len(yy)//2]*size[1]/h));cx=min(size[0]-1,int(xx[len(xx)//2]*size[0]/w))
            free=np.argwhere(first==0);loc=free[np.argmin(((free-[cy,cx])**2).sum(1))];first[tuple(loc)]=oid;rescued.append(oid)
    for arm in arms:
        r=records[arm];pred=preds[arm]
        assert len(paths)==len(pred) and np.array_equal(pred[0],first) and set(np.unique(pred))<=set([0,*ids])
        assert r['initial_rescued']==rescued
        audit_memory(r,ids)
        if r['config'][2]=='matched':
            source='memory_pilot' if phase.endswith('pilot') else 'memory'
            old=json.loads((HERE/source/ds/'latest'/f'{v}.json').read_text())
            a={e['frame']:e['accepted_ids'] for e in r['memory_events'] if e['accepted_ids']};b={e['frame']:e['accepted_ids'] for e in old['memory_events'] if e['accepted_ids']}
            assert a.keys()==b.keys()
            for oid in ids:assert sum(oid in x for x in a.values())==sum(oid in x for x in b.values())
    unique={}
    for arm in arms:unique.setdefault(records[arm]['mask_sha256'],arm)
    scores={};checks=0;maxerr=0.
    if ds=='davis':
        gt=[np.array(Image.open(p)) for p in paths]
        for sha,a in unique.items():
            obs=[]
            for oid in ids:
                seq=np.array([score_mask_official(p==oid,g==oid) for p,g in zip(preds[a][1:-1],gt[1:-1])])
                j,f=seq.mean(0)*100;obs.append(dict(object=oid,J=float(j),F=float(f),JF=float((j+f)/2),Jlast='',J_void='',Jlast_void=''))
            scores[sha]=obs
        for arm in arms:
            for o in scores[records[arm]['mask_sha256']]:
                e=max(abs(o['J']-records[arm]['J_F'][str(o['object'])][0]),abs(o['F']-records[arm]['J_F'][str(o['object'])][1]));assert e<1e-8;maxerr=max(maxerr,e)
    else:
        native_size=tuple(meta['source_size']);mapping=cell_mapping(size,native_size);weight=np.bincount(mapping,minlength=size[0]*size[1]);n=meta['max_id']
        samples={1,(len(paths)-2)//2,len(paths)-2}
        values={a:[] for a in unique.values()};void_values={a:[] for a in unique.values()}
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',RuntimeWarning)
            for i in range(1,len(paths)-1):
                gt=np.array(Image.open(paths[i]));counts,void=frame_counts(gt,mapping,weight,n)
                for a in unique.values():
                    p=preds[a][i];j,jv=jaccard(p,counts,void,weight);values[a].append(j);void_values[a].append(jv)
                    if i in samples:
                        up=np.array(Image.fromarray(p).resize(native_size,Image.Resampling.NEAREST))
                        for k in range(n):
                            e=max(abs(db_eval_iou(gt==k+1,up==k+1,None)-j[k]),abs(db_eval_iou(gt==k+1,up==k+1,gt==255)-jv[k]));assert e<1e-12;maxerr=max(maxerr,100*e);checks+=2
        for sha,a in unique.items():
            obs=[]
            for k,seq in enumerate(np.array(values[a]).T):
                s=stats(seq);sv=stats(np.array(void_values[a])[:,k])
                obs.append(dict(object=k+1,J=100*s['J'][0],F='',JF='',Jlast=100*s['J_last'][0],J_void=100*sv['J'][0],Jlast_void=100*sv['J_last'][0]))
            scores[sha]=obs
    rows=[];objects=[]
    for arm in arms:
        r=records[arm];obs=scores[r['mask_sha256']]
        row=dict(dataset=ds,video=v,arm=arm,frames=r['frames'],objects=len(obs))
        for k in ('J','F','JF','Jlast','J_void','Jlast_void'):row[k]=float(np.mean([o[k] for o in obs])) if obs[0][k]!='' else ''
        for k in ('step_ms','host_ms','p95','tokens','encoder_ms','first_ms','peak_increment_MiB','resident_MiB'):row[k]=r[k]
        row['detector_ms']=r.get('detector_ms','')
        row.update(writes=sum(bool(e['accepted_ids']) for e in r['memory_events']),accepted_objects=sum(len(e['accepted_ids']) for e in r['memory_events']),stale_sensory=len(r['sensory_events']),mask_sha256=r['mask_sha256'],all_tokens=float(np.mean(r['frame_tokens'])),all_step=float(np.mean(r['steps'])),all_host=float(np.mean(r['host'])))
        rows.append(row);objects.extend(dict(dataset=ds,video=v,arm=arm,**o) for o in obs)
    result=dict(rows=rows,objects=objects,checks=checks,maxerr=maxerr,unique_masks=len(unique))
    save(cache,result);return result
def bootstrap(rows,objects,ds,arm,baseline,key):
    vids=sorted({r['video'] for r in rows if r['dataset']==ds});diff=[];w=[]
    for v in vids:
        if key in ('J','F','JF','Jlast'):
            a=[o[key] for o in objects if o['dataset']==ds and o['video']==v and o['arm']==arm];b=[o[key] for o in objects if o['dataset']==ds and o['video']==v and o['arm']==baseline]
            diff.append(np.mean(a)-np.mean(b));w.append(len(a))
        else:
            a=next(r[key] for r in rows if r['dataset']==ds and r['video']==v and r['arm']==arm);b=next(r[key] for r in rows if r['dataset']==ds and r['video']==v and r['arm']==baseline)
            diff.append(float(a-b));w.append(1)
    d=np.array(diff);w=np.array(w);ix=np.random.default_rng(42).integers(0,len(d),(10000,len(d)));samples=(d[ix]*w[ix]).sum(1)/w[ix].sum(1)
    return dict(dataset=ds,arm=arm,baseline=baseline,metric=key,delta=float(np.average(d,weights=w)),lo=float(np.percentile(samples,2.5)),hi=float(np.percentile(samples,97.5)),positive=int((d>0).sum()),negative=int((d<0).sum()),ties=int((d==0).sum()))
def main():
    p=argparse.ArgumentParser();p.add_argument('phase');a=p.parse_args();phase=a.phase;protocol=json.loads((HERE/'protocol.json').read_text())
    arms=list(protocol['baseline'] if phase.startswith('baseline') else protocol['memory'] if phase.startswith('memory') else protocol['adaptive'] if phase=='adaptive' else ['obj_tile_detector'] if phase=='detector' else ['latest'])
    if phase.startswith('memory_controls/'):
        arms=['random_membership','periodic_membership']
    if phase=='residual/full':
        chosen=json.loads((HERE/'residual/selection.json').read_text())['selected'];arms=['reference',chosen]
    if phase=='alternate_backbone':
        arms=['levelsets']
    if phase=='projection_eval':
        arms=['seed17','seed42','seed73','latest']
    manifests=dict(davis=json.loads((D/'val30.json').read_text()),vost=json.loads((ROOT/'vost70/dataset/manifest.json').read_text())['videos'])
    rows=[];objects=[];checks=0;errors=[];unique=0
    for ds,m in manifests.items():
        vids=protocol['pilot'][ds] if phase.endswith('pilot') or phase=='alternate_backbone' else protocol['pilot'][ds][:2] if phase=='profile' else list(m)
        for i,v in enumerate(vids):
            r=score_one(ds,v,m[v],arms,phase);rows.extend(r['rows']);objects.extend(r['objects']);checks+=r['checks'];errors.append(r['maxerr']);unique+=r['unique_masks']
            print('verified',phase,ds,i+1,len(vids),v,flush=True)
    sums=[];paired=[];parity=[]
    for ds in manifests:
        for arm in arms:
            rs=[r for r in rows if r['dataset']==ds and r['arm']==arm];obs=[o for o in objects if o['dataset']==ds and o['arm']==arm];assert rs and obs
            s=dict(dataset=ds,arm=arm,videos=len(rs),objects=len(obs),frames=sum(r['frames'] for r in rs))
            for k in ('J','F','JF','Jlast','J_void','Jlast_void'):s[k]=float(np.mean([o[k] for o in obs])) if obs[0][k]!='' else ''
            for k in ('step_ms','host_ms','p95','tokens','encoder_ms','first_ms','peak_increment_MiB','resident_MiB','writes','accepted_objects','stale_sensory'):s[k]=float(np.mean([r[k] for r in rs]))
            s['detector_ms']=float(np.mean([r['detector_ms'] for r in rs])) if rs[0].get('detector_ms','')!='' else ''
            for k in ('all_tokens','all_step','all_host'):s[k]=float(np.average([r[k] for r in rs],weights=[r['frames'] for r in rs]))
            sums.append(s)
            if arm=='latest' or ('latest' not in arms and 'reference' not in arms) or arm=='reference':continue
            b='latest' if 'latest' in arms else 'reference'
            for key in (['JF','J','F'] if ds=='davis' else ['J','Jlast'])+['step_ms','host_ms','p95','tokens']:
                paired.append(bootstrap(rows,objects,ds,arm,b,key))
            if arm.endswith('_fast') and arm[:-5] in arms:
                raw=arm[:-5];aa={r['video']:r for r in rs};bb={r['video']:r for r in rows if r['dataset']==ds and r['arm']==raw}
                traces=[]
                for v in aa:
                    ar=json.loads((HERE/phase/ds/arm/f'{v}.json').read_text());br=json.loads((HERE/phase/ds/raw/f'{v}.json').read_text());traces.append((ar['frame_tokens']==br['frame_tokens'],ar['memory_events']==br['memory_events'],ar['sensory_events']==br['sensory_events']))
                parity.append(dict(dataset=ds,arm=arm,raw=raw,videos=len(aa),exact=sum(aa[v]['mask_sha256']==bb[v]['mask_sha256'] for v in aa),tokens_equal=sum(t[0] for t in traces),memory_equal=sum(t[1] for t in traces),sensory_equal=sum(t[2] for t in traces)))
    dest=HERE/phase
    for name,value in [('video_results.csv',rows),('object_results.csv',objects),('summary.csv',sums),('paired.csv',paired),('fast_parity.csv',parity)]:
        if value:table(dest/name,value)
    audit=dict(phase=phase,video_arms=len(rows),object_arms=len(objects),frames=sum(x['frames'] for x in rows),unique_masks=unique,upstream_checks=checks,max_metric_error=max(errors),fast_parity=parity)
    save(dest/'audit.json',audit);print('AUDIT COMPLETE',json.dumps(audit),flush=True)
if __name__=='__main__':main()

