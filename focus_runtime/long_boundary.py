"""Native VOST image and initial-mask preparation."""
from pathlib import Path
import numpy as np
from PIL import Image
import decoder_study as P
H=P.H
ROOT=Path(__file__).resolve().parents[1]

def vost_data(v,meta):
    source=ROOT/'vost70/dataset'
    w,h=meta['source_size'];ratio=480/min(w,h);size=tuple(2*round(q*ratio/2) for q in (w,h))
    x=sorted((source/'JPEGImages'/v).glob('*.jpg'));y=sorted((source/'Annotations'/v).glob('*.png'))
    assert len(x)==len(y)==meta['frames'] and [a.stem for a in x]==[a.stem for a in y]
    native=np.array(Image.open(y[0]))
    ids=sorted(int(i) for i in np.unique(native) if 0<i<255)
    initial=np.array(Image.open(y[0]).resize(size,Image.Resampling.NEAREST))
    initial=np.where(initial==255,0,initial).astype(np.uint8);rescued=[]
    for oid in ids:
        if np.any(initial==oid):continue
        yy,xx=np.nonzero(native==oid)
        cy=min(size[1]-1,int(yy[len(yy)//2]*size[1]/h));cx=min(size[0]-1,int(xx[len(xx)//2]*size[0]/w))
        free=np.argwhere(initial==0);loc=free[np.argmin(((free-[cy,cx])**2).sum(1))]
        initial[tuple(loc)]=oid;rescued.append(oid)
    assert set(ids)==set(int(i) for i in np.unique(initial) if i)
    images=[np.array(Image.open(f).convert('RGB').resize(size,Image.Resampling.BILINEAR)) for f in x]
    return images,initial,rescued

