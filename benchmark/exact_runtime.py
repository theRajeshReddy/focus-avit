"""Runtime-only candidate: cache prior mask resizing and merge redundant host syncs.

Controller math, thresholds, model weights, token sorting and memory rules are held fixed.
Remove internal timing barriers only; the external synchronized end-to-end timer remains.
"""
import contextlib,functools,types,sys
import torch
import torch.nn.functional as F

@functools.lru_cache(maxsize=16)
def displacement_table(radius):
    result=[(dy,dx) for dy in range(-radius,radius+1) for dx in range(-radius,radius+1)]
    return tuple(sorted(result,key=lambda v:(v[0]**2+v[1]**2,v)))

def cached_resize(cache,mask,size,device):
    for old,old_size,old_device,result in cache:
        if old is mask and old_size==size and old_device==device:return result
    result=F.interpolate(mask.float()[None,None],size=size,mode='nearest')[0,0].long().to(device)
    cache.append((mask,size,device,result))
    if len(cache)>3:cache.pop(0)
    return result

@contextlib.contextmanager
def optimized(S):
    H=S.H
    original_forward=H.packed_forward
    original_fast=H.fast
    cache=[]
    try:
        source=H.source
        old_return='return tuple(int(v) for v in d[best].tolist())'
        assert source.count(old_return)==2,source.count(old_return)
        source=source.replace(old_return,'return displacement_table(r_cam)[best]',1)
        source=source.replace(old_return,'return displacement_table(r_obj)[best]',1)
        # Preserve all reductions and float values. Transfer object-core flags in the existing batched host record.
        old1='pack = torch.stack([areas_all, c1y_all, c1x_all, areas2, c2y_all, c2x_all], dim=1).cpu().tolist()'
        old2='pack = torch.stack([areas_all, c1y_all, c1x_all, zeros, zeros, zeros], dim=1).cpu().tolist()'
        assert old1 in source and old2 in source
        source=source.replace(old1,old1.replace('.cpu().tolist()',''))
        source=source.replace(old2,old2.replace('.cpu().tolist()',''))
        old='T_any = T_all.flatten(1).any(dim=1).cpu().tolist()'
        assert old in source
        source=source.replace(old,'combined = torch.cat((pack, T_all.flatten(1).any(dim=1).to(pack.dtype)[:,None]), dim=1).cpu().tolist()\n        pack = [row[:6] for row in combined]\n        T_any = [bool(row[6]) for row in combined]')
        mod=types.ModuleType('l4_exact_planner')
        sys.modules[mod.__name__]=mod
        mod.__dict__['displacement_table']=displacement_table
        exec(compile(source,'l4_exact_planner.py','exec'),mod.__dict__)
        H.fast=mod
        forward=H.forward_src.replace(H.before,H.after)
        for attr,local in (('_prev_mask_orig','m1_lb'),('_prev2_mask_orig','m2_lb')):
            old=f'F.interpolate(\n                self.{attr}.float()[None, None], size=(info.active_h, info.active_w), mode="nearest"\n            )[0, 0].long().to(dev)'
            # Match using whitespace-independent regex; the original function has nested indents.
            import re
            pattern=r'F\.interpolate\(\s*self\.'+attr+r'\.float\(\)\[None, None\], size=\(info\.active_h, info\.active_w\), mode="nearest"\s*\)\[0, 0\]\.long\(\)\.to\(dev\)'
            forward,count=re.subn(pattern,f'_cached_resize(_resize_cache, self.{attr}, (info.active_h, info.active_w), dev)',forward)
            assert count==1,(attr,count)
        # The original timer uses four CUDA barriers. Removing them changes only internal timing attribution.
        import re
        forward,count=re.subn(r'(?m)^    if dev\.type == "cuda":\n        torch\.cuda\.synchronize\(\)\n','',forward)
        assert count==4,count
        H.namespace['_cached_resize']=cached_resize
        H.namespace['_resize_cache']=cache
        exec(compile(forward,'l4_exact_forward.py','exec'),H.namespace)
        H.packed_forward=types.MethodType(H.namespace['_forward_eval_single'],H.enc)
        yield
    finally:
        H.packed_forward=original_forward
        H.fast=original_fast
        cache.clear()

