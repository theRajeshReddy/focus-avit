"""Runtime-only aViT/Cutie optimizations, exact-policy selection and full benchmark."""
import argparse,hashlib,inspect,json,math,sys,textwrap,types
from collections import OrderedDict
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
ROOT=Path(__file__).resolve().parents[1]
HERE=Path(__file__).resolve().parent
import latency_opt as L
P=L.P;H=L.H;LB=L.LB
import avit.tokensets as TS
import avit.dinov3 as DINO
from cutie.model.transformer.positional_encoding import PositionalEncoding
from cutie.model.transformer.transformer_layers import SelfAttention
COMPONENTS=('token_pool','canvas_cache','cutie_exact','qkv','avit_unmask','cutie_self')
ARMS=('reference',)+COMPONENTS
PILOT=dict(davis=['lab-coat','india','gold-fish','cows'],vost=['1179_cut_onion','5253_open_package','5118_squeeze_bag','1206_cut_mango'])

class Runtime:
    """All patches are scoped to a single run, and restored afterwards."""
    def __init__(self,components):
        self.components=set(components);self.edits=[];self.key=None
        self.geometry=OrderedDict();self.geom_cache=OrderedDict();self.angles=OrderedDict();self.start_cache={}
        self.stats=dict(token_pool_calls=0,token_fallbacks=0,geometry_hits=0,canvas_hits=0,angle_hits=0,start_hits=0,position_hits=0)
    def patch(self,obj,name,new):
        self.edits.append((obj,name,getattr(obj,name)));setattr(obj,name,new)
    def restore(self):
        for obj,name,old in reversed(self.edits):setattr(obj,name,old)
    @staticmethod
    def memo(cache,key,build,limit=8):
        if key in cache:
            cache.move_to_end(key);return cache[key],True
        value=build();cache[key]=value
        if len(cache)>limit:cache.popitem(last=False)
        return value,False
    def install(self):
        runner=H.enc._avit_runner;model=runner.m;encoder=runner.enc;d=encoder.backbone
        original=TS.tokens
        if 'token_pool' in self.components or 'canvas_cache' in self.components:
            def token_wrapper(scenes,layouts):
                layout=layouts[0] if len(layouts)==1 else None
                self.key=None if layout is None else (scenes.shape[-1],layout.Sr,layout.boxes.tobytes(),tuple(layout.fr[0]))
                if 'token_pool' in self.components and self.can_pool(scenes,layouts):
                    result=self.pool_tokens(scenes,layout)
                    self.stats['token_pool_calls']+=1
                else:
                    result=original(scenes,layouts)
                    if 'token_pool' in self.components:self.stats['token_fallbacks']+=1
                return result
            self.patch(TS,'tokens',token_wrapper)
        if 'canvas_cache' in self.components:
            original_start=model.start
            def start(batch):
                key=(batch,torch.is_autocast_enabled('cuda'),torch.get_autocast_dtype('cuda'))
                if key not in self.start_cache:self.start_cache[key]=original_start(batch).detach()
                else:self.stats['start_hits']+=1
                return self.start_cache[key].clone()
            self.patch(model,'start',start)
            original_geom=model._geom
            def geom(g):
                if self.key is None:return original_geom(g)
                result,hit=self.memo(self.geom_cache,self.key,lambda:original_geom(g))
                self.stats['canvas_hits']+=hit
                return result
            self.patch(model,'_geom',geom)
            original_angle=d.token_angles
            def angles(ctr,side):
                if self.key is None:return original_angle(ctr,side)
                result,hit=self.memo(self.angles,self.key,lambda:original_angle(ctr,side))
                self.stats['angle_hits']+=hit
                return result
            self.patch(d,'token_angles',angles)
        if 'cutie_exact' in self.components:
            assert not H.cfg.save_aux and not H.net.training
            query=H.net.object_transformer
            fn=type(query)._get_aux_mask
            src=textwrap.dedent(inspect.getsource(fn))
            old='aux_mask[torch.where(aux_mask.sum(-1) == aux_mask.shape[-1])] = False'
            assert old in src
            env=dict(fn.__globals__);exec(src.replace(old,'aux_mask.masked_fill_(aux_mask.all(-1, keepdim=True), False)'),env)
            self.patch(query,'_get_aux_mask',types.MethodType(env['_get_aux_mask'],query))
            fn=type(query).forward;src=textwrap.dedent(inspect.getsource(fn))
            old='if self.training or i <= self.num_blocks - 1 or need_weights:'
            assert old in src
            env=dict(fn.__globals__);exec(src.replace(old,'if self.training or i < self.num_blocks - 1 or need_weights:'),env)
            self.patch(query,'forward',types.MethodType(env['forward'],query))
            for mod in H.net.modules():
                if isinstance(mod,PositionalEncoding):
                    orig=mod.forward;cache={}
                    def pos(t,orig=orig,cache=cache):
                        key=(tuple(t.shape),t.device,t.dtype)
                        if key in cache:self.stats['position_hits']+=1;return cache[key]
                        val=orig(t)
                        if len(cache)>=4:cache.clear()
                        cache[key]=val
                        return val
                    self.patch(mod,'forward',pos)
        if 'qkv' in self.components:
            weights={}
            for layer in d.net.layer:
                a=layer.attention;ps=(a.q_proj,a.k_proj,a.v_proj)
                weights[id(layer)]=(torch.cat([p.weight.detach() for p in ps]),torch.cat([p.bias.detach() if p.bias is not None else torch.zeros(p.weight.shape[0],device=p.weight.device,dtype=p.weight.dtype) for p in ps]))
            fn=type(d).layer;src=textwrap.dedent(inspect.getsource(fn))
            old='q, k, v = (f(y).view(B, T, self.H, self.hd).transpose(1, 2) for f in (a.q_proj, a.k_proj, a.v_proj))'
            new='q, k, v = (z.view(B, T, self.H, self.hd).transpose(1, 2) for z in F.linear(y, *fused_weights[id(L)]).chunk(3, dim=-1))'
            assert old in src
            env=dict(fn.__globals__);env['fused_weights']=weights;exec(src.replace(old,new),env)
            self.patch(d,'layer',types.MethodType(env['layer'],d))
        if 'avit_unmask' in self.components:
            original_run=runner.run
            def run(*a,**kw):
                sc=a[0] if a else kw['scenes'];boxes=kw.get('boxes')
                if boxes is None or sc.dim()!=4 or sc.shape[0]!=1:return original_run(*a,**kw)
                old=F.scaled_dot_product_attention
                def no_pad(q,k,v,attn_mask=None,*aa,**kk):
                    # Single native box-layout batch has no padded tokens. All canvas/DINO keep masks are all-valid.
                    if attn_mask is not None and attn_mask.dtype==torch.bool and attn_mask.shape[-2]==1:attn_mask=None
                    return old(q,k,v,attn_mask=attn_mask,*aa,**kk)
                F.scaled_dot_product_attention=no_pad
                try:return original_run(*a,**kw)
                finally:F.scaled_dot_product_attention=old
            self.patch(runner,'run',run)
        if 'cutie_self' in self.components:
            for mod in H.net.modules():
                if isinstance(mod,SelfAttention):
                    fn=type(mod).forward;src=textwrap.dedent(inspect.getsource(fn))
                    old='key_padding_mask=key_padding_mask)[0]'
                    assert old in src
                    env=dict(fn.__globals__);exec(src.replace(old,'key_padding_mask=key_padding_mask, need_weights=False)[0]'),env)
                    self.patch(mod,'forward',types.MethodType(env['forward'],mod))
    @staticmethod
    def can_pool(scenes,layouts):
        if len(layouts)!=1 or scenes.shape[0]!=1 or layouts[0].Sr!=scenes.shape[-1]:return False
        b=layouts[0].boxes;s=scenes.shape[-1];steps=b[:,2]//16
        return bool(len(b)>0 and np.isin(steps,[1,2,4,8,16]).all() and (b[:,2]==steps*16).all() and
                    (s%steps==0).all() and (b[:,:2]>=0).all() and (b[:,:2]+b[:,2:]<=s).all() and (b[:,:2]%steps[:,None]==0).all())
    def pool_tokens(self,scenes,layout):
        b=layout.boxes;S=scenes.shape[-1];dev=scenes.device;M=len(b)
        def build():
            boxes=torch.from_numpy(np.asarray(b,dtype=np.int64)).to(dev)
            x0,y0,s=boxes.unbind(-1)
            ctr=torch.stack((x0+s//2,y0+s//2),-1).float()[None]
            size=s.float()[None]
            pos=torch.stack((ctr[...,1],ctr[...,0]),-1)/S*2-1
            rel=torch.stack((x0+s//2-int(layout.fr[0][0]),y0+s//2-int(layout.fr[0][1])),-1).float()[None]
            level=torch.from_numpy(TS.level_of(b[:,2])).to(dev)[None]
            g=dict(valid=torch.ones((1,M),device=dev,dtype=torch.bool),pos=pos,ctr=ctr,size=size,level=level)
            groups=[]
            ar=np.arange(16,dtype=np.int64)
            for step in sorted(set((b[:,2]//16).tolist())):
                rows=np.flatnonzero(b[:,2]==16*step);base=b[rows,:2]//step
                index=((base[:,1,None,None]+ar[None,:,None])*(S//step)+base[:,0,None,None]+ar[None,None,:]).reshape(-1)
                groups.append((step,torch.from_numpy(rows).to(dev),torch.from_numpy(index).to(dev)))
            return g,rel,size,groups
        key=self.key
        result,hit=self.memo(self.geometry,key,build)
        self.stats['geometry_hits']+=hit
        g,rel,size,groups=result
        tok=torch.empty((1,M,3,16,16),device=dev,dtype=torch.uint8)
        for step,rows,index in groups:
            # Integer pixel sums are exactly representable in float32; power-of-two mean and floor match integral-image floor division.
            image=scenes if step==1 else F.avg_pool2d(scenes.float(),step,step).floor().to(torch.uint8)
            pixels=image.flatten(2).index_select(2,index).view(1,3,len(rows),16,16).permute(0,2,1,3,4)
            tok.index_copy_(1,rows,pixels)
        return tok,dict(g),rel,size

@torch.inference_mode()
def run(components,images,initial,profile=False):
    runtime=Runtime(components);profiler=L.Profile() if profile else None
    runtime.install()
    try:
        if profiler:
            runner=H.enc._avit_runner
            profiler.instrument(runner,'run','avit_runner')
            profiler.instrument(runner.enc,'forward','avit_backbone')
            profiler.instrument(runner.m,'glimpse','canvas_glimpse')
            profiler.instrument(runner.m,'predict','canvas_head')
            profiler.instrument(TS,'tokens','token_extraction')
            profiler.instrument(H.enc,'forward','pixel_encoder')
            profiler.instrument(H.net.object_transformer,'forward','object_transformer')
            profiler.instrument(H.net,'segment','cutie_segment')
        r=L.run('lazy',images,initial,profile=profile)
        if profiler:r['stage_profile']=profiler.result()
        r['runtime_stats']=runtime.stats
        return r
    finally:
        if profiler:profiler.restore()
        runtime.restore()
