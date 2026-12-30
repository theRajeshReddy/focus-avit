"""Shared frozen aViT and adapted Cutie inference harness."""
import os, sys, time, json, gc, hashlib, random
from pathlib import Path
d=Path(os.environ['FOCUS_INPUT_ROOT']).resolve()
sys.path.insert(0,str(d))
cut=d/'Cutie-ec5cdd4cf16f75c73ad785a2f96fb97dbad4125a'
sys.path.insert(0,str(cut))
os.environ.update(TORCH_HOME=str(d/'cache'),TORCH_FORCE_WEIGHTS_ONLY_LOAD='1',AVIT_CKPT=str(d/'avit.pt'),AVIT_DEVICE='cuda',AVIT_EVAL_MODE='full16',CUTIE_IMAGENET_NORM='1',HF_HUB_OFFLINE='1')
import torch, numpy as np, psutil
from torchvision.transforms.functional import to_tensor
from PIL import Image
from focus_avit.cutie_encoder import AvitPixelEncoder
from focus_avit.metrics import score_video_davis_both
import cutie.model.big_modules as bm
import cutie.model.cutie as cm
from cutie.inference.inference_core import InferenceCore
from cutie.inference.utils.args_utils import get_dataset_cfg
from hydra import compose, initialize_config_dir
from omegaconf import open_dict
random.seed(42);np.random.seed(42);torch.manual_seed(42)
torch.set_num_threads(4)
print(torch.__version__,torch.version.cuda,torch.cuda.get_device_name(),torch.cuda.mem_get_info(),torch.cuda.is_bf16_supported())
for path,prefix in [('avit.pt','ac453a607cc67c13106671cf899da0e6f6a5e441cd3c192f3e26f5f61f1c4a60'),('proj.pth','ac99dbdb83c8a1aa58930e7e2c6902db9fd041a4dedc9fb6ddfc90bef7bfaaa8'),('cache/hub/checkpoints/resnet18-5c106cde.pth','5c106cde')]:
 with open(d/path,'rb') as f: assert hashlib.file_digest(f,'sha256').hexdigest().startswith(prefix),path
bm.PixelEncoder=cm.PixelEncoder=AvitPixelEncoder
with initialize_config_dir(version_base='1.3.2',config_dir=str(cut/'cutie/config'),job_name='pilot'):
 cfg=compose(config_name='eval_config',overrides=['model=small','model.pixel_encoder.ms_dims=[768,128,64]','dataset=d17-val'])
with open_dict(cfg):cfg['weights']=str(d/'proj.pth')
get_dataset_cfg(cfg)
from cutie.model.utils import resnet
# Avoid legacy ResNet initialization. Require all inference weights from verified checkpoint.
original=resnet.resnet18
resnet.resnet18=lambda *args,**kw:original(*args,**dict(kw,pretrained=False))
try: net=cm.CUTIE(cfg).cuda().eval()
finally: resnet.resnet18=original
sd=torch.load(d/'proj.pth',map_location='cpu',weights_only=True)
net.load_weights(sd)
missing=[k for k,t in net.state_dict().items() if not k.endswith('num_batches_tracked') and (k not in sd or not torch.equal(t.cpu(),sd[k]))]
print('unverified model tensors',missing)
assert not missing
del sd
enc=net.pixel_encoder
print('model ready, MiB',torch.cuda.memory_allocated()/2**20)
def data(v):
 if v=='synthetic':
  imgs=[];gts=[]
  for i in range(12):
   a=np.zeros((480,854,3),np.uint8);a[:,:,1]=45
   m=np.zeros((480,854),np.uint8);m[125:310,153+i*8:270+i*8]=1
   a[m>0]=[221,50,120];imgs.append(a);gts.append(m)
  return imgs,gts
 x=sorted((d/'DAVIS/JPEGImages/480p'/v).glob('*.jpg'));y=sorted((d/'DAVIS/Annotations/480p'/v).glob('*.png'))
 assert len(x)>3 and [p.stem for p in x]==[p.stem for p in y]
 return [np.array(Image.open(p).convert('RGB')) for p in x],[np.array(Image.open(p)) for p in y]
@torch.inference_mode()
def run(v,images,gt,b):
 ids=sorted(int(i) for i in np.unique(gt[0]) if 0<i<255)
 assert ids and not set(np.unique(np.stack(gt))).difference([0]+ids+([255] if globals().get('external_evaluation') else []))
 enc.reset_video(eval_mode='uiid' if planner_kind.startswith('uiid') else 'focus' if b else 'full16',canvas_mode='carry' if planner_kind=='uiid3carry' else 'reset',b_max=b or 256,orig_hw=gt[0].shape,uiid_glimpses=3 if planner_kind=='uiid3carry' else 1,uiid_seed=0)
 if b and (planner_kind.startswith('conditional') or planner_kind in ['fast_gpu','cpu','mask_matched','rgb_matched','full_matched','conditional','conditional_cap256','mask_native']):
  enc.planner=make_planner(planner_kind,ids)
 proc=InferenceCore(net,cfg=cfg);proc.max_internal_size=-1
 gc.collect();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
 steps=[];wall=[];preds=[]
 print('starting',v,b,len(images),ids)
 for i,im in enumerate(images):
  start=time.perf_counter()
  t=to_tensor(Image.fromarray(im)).cuda()
  torch.cuda.synchronize();t0=time.perf_counter()
  if i==0:
   pred=torch.from_numpy(gt[0]).long().cuda();enc.set_prev_mask(pred)
   proc.step(t,mask=pred,objects=ids)
  else:
   out=proc.step(t);pred=proc.output_prob_to_mask(out).long()
  if planner_kind.startswith('conditional'):
   enc.planner.observe(pred, None if i==0 else out)
  torch.cuda.synchronize();steps.append((time.perf_counter()-t0)*1000)
  if i:enc.set_prev_mask(pred)
  preds.append(pred.cpu().numpy().astype(np.uint8))
  wall.append((time.perf_counter()-start)*1000)
  if i and i%25==0:print(v,b,i,round(steps[-1],2))
 assert len(enc.frame_stats)==len(images)
 stats=enc.frame_stats[1:]
 res=dict(video=v,budget=b,frames=len(images),objects=ids,step_ms=float(np.median(steps[1:])),p95=float(np.percentile(steps[1:],95)),host_ms=float(np.median(wall[1:])),allocated_MiB=torch.cuda.max_memory_allocated()/2**20,reserved_MiB=torch.cuda.max_memory_reserved()/2**20,ram_free_GiB=psutil.virtual_memory().available/2**30)
 for k in ['tokens','ms_avit','ms_plan','ms_qt','ms_enc']:
  res[k]=float((np.mean if k=='tokens' else np.median)([x[k] for x in stats]))
 if planner_kind.startswith('conditional'):
  assert len(enc.planner.trace)==len(images)
  res['policy_trace']=enc.planner.trace
  res['mode_counts']={k:sum(t['decision']==k for t in enc.planner.trace[1:]) for k in ['mask','rgb','recovery','dense']}
 assert np.isfinite(steps).all()
 if v!='synthetic':
  score_preds=[np.where(g==255,0,p) for p,g in zip(preds,gt)] if globals().get('external_evaluation') else preds
  off,custom=score_video_davis_both(score_preds,gt,ids,device='cuda')
  res['JF_legacy']={str(k):50*(j+f) for k,(j,f) in custom.items()}
  res['J_F']={str(k):[100*j,100*f] for k,(j,f) in off.items()}
  res['mask_sha256']=hashlib.sha256(np.stack(preds).tobytes()).hexdigest()
  res['frame_tokens']=[float(x['tokens']) for x in enc.frame_stats]
  outpath=folder/(v+'_'+str(b)+'.npz')
  if not outpath.exists():
   with outpath.with_suffix('.incomplete').open('wb') as mf:np.savez_compressed(mf,preds=preds)
   outpath.with_suffix('.incomplete').rename(outpath)
  else:
   with np.load(outpath) as mf:assert hashlib.sha256(mf['preds'].tobytes()).hexdigest()==res['mask_sha256']
  res['JF_by_object']={str(k):50*(j+f) for k,(j,f) in off.items()}
  res['JF']=float(np.mean(list(res['JF_by_object'].values())))
 print('result',v,b,res.get('JF'),res['step_ms'],res['allocated_MiB'])
 return dict(**res,steps=steps,wall=wall)


import avit.inference as ai
import avit.encoder as ae
import focus_avit.planner_bridge as pb
from torch.nn.attention import SDPBackend,sdpa_kernel
import types,contextlib,re
class AutocastProxy:
 def __init__(self,dtype):self.dtype=dtype
 def __getattr__(self,key):return getattr(torch,key)
 def autocast(self,*args,**kwargs):
  if kwargs.get('enabled',True) is False:return torch.autocast('cuda',enabled=False)
  return torch.autocast('cuda',enabled=self.dtype is not None,dtype=self.dtype or torch.float16)
orig_run=enc._run_avit_once
default_tf32=(torch.backends.cuda.matmul.allow_tf32,torch.backends.cudnn.allow_tf32)
print('initial TF32 flags',default_tf32)
def select(mode):
 ai.torch=ae.torch=torch
 torch.backends.cuda.matmul.allow_tf32=default_tf32[0]
 torch.backends.cudnn.allow_tf32=default_tf32[1]
 enc._run_avit_once=orig_run
 if mode=='outer_off':ai.torch=AutocastProxy(None)
 elif mode in ('fp32_strict','tf32'):
  ai.torch=ae.torch=AutocastProxy(None)
  torch.backends.cuda.matmul.allow_tf32=mode=='tf32'
  torch.backends.cudnn.allow_tf32=mode=='tf32'
 elif mode.startswith('fp16'):
  ai.torch=ae.torch=AutocastProxy(torch.float16)
 if mode.endswith('_math'):
  def math_run(*a,**k):
   with sdpa_kernel(SDPBackend.MATH):return orig_run(*a,**k)
  enc._run_avit_once=math_run
 elif mode.endswith('_flash') or mode.endswith('_efficient') or mode.endswith('_cudnn'):
  backend={'flash':SDPBackend.FLASH_ATTENTION,'efficient':SDPBackend.EFFICIENT_ATTENTION,'cudnn':SDPBackend.CUDNN_ATTENTION}[mode.rsplit('_',1)[1]]
  def forced(*a,**k):
   with sdpa_kernel(backend):return orig_run(*a,**k)
  enc._run_avit_once=forced
# Candidate module uses identical rules, with fewer dynamic GPU indexing and host round trips.
source=Path(pb.__file__).read_text()
source=source.replace('int(d[best, 0].item()), int(d[best, 1].item())','tuple(int(v) for v in d[best].tolist())')
source=source.replace('return (tuple(int(v) for v in d[best].tolist()))','return tuple(int(v) for v in d[best].tolist())')
source=source.replace('present = [int(v) for v in torch.unique(idx1).tolist() if v > 0]','present = [oid for oid, seen in zip(self.valid_ids, (idx1[None] == self.valid_ids_t[:,None,None]).flatten(1).any(1).tolist()) if seen]')
for var in ['tier','prio']:
 source=re.sub(r'(?m)^(\s*)'+var+r'\[([^\]\n]+)\] = ([1243])$',lambda m:m[1]+var+'.masked_fill_('+m[2]+', '+m[3]+')',source)
fast=types.ModuleType('local_fast_planner');sys.modules[fast.__name__]=fast
exec(compile(source,'local_fast_planner.py','exec'),fast.__dict__)
class CPUPlanner(pb.FocusPlanner):
 def step(self,active_rgb_uint8,prev_mask=None,prev2_mask=None,current_oracle_mask=None):
  def cpu(x):return None if x is None else x.cpu()
  return super().step(cpu(active_rgb_uint8),cpu(prev_mask),cpu(prev2_mask),cpu(current_oracle_mask))
def make_planner(kind,ids):
 if kind=='cpu':return CPUPlanner(enc.planner_cfg)
 obj=fast.FocusPlanner(enc.planner_cfg)
 obj.valid_ids=ids
 obj.valid_ids_t=torch.tensor(ids,device='cuda')
 return obj
# Profile the planner on the fixed previously saved causal predictions from three videos.
from focus_avit.aspect import letterbox_frame
from focus_avit.quadtree import compile_focus_quadtree
import torch.nn.functional as F
@torch.inference_mode()
def replay():
 rows=[]
 for v in ['blackswan','bike-packing','soapbox']:
  ims,gt=data(v);ids=sorted(int(i) for i in np.unique(gt[0]) if i)
  with np.load(d/'davis30_local_v1'/f'{v}_256.npz') as z:pred=z['preds']
  planners={'original':pb.FocusPlanner(enc.planner_cfg),'fast_gpu':make_planner('fast_gpu',ids),'cpu':make_planner('cpu',ids)}
  for i,img in enumerate(ims):
   scene,info=letterbox_frame(torch.from_numpy(img.copy()).permute(2,0,1).cuda(),target_side=720)
   rgb=scene[:,info.top:info.top+info.active_h,info.left:info.left+info.active_w]
   def mask(j):
    if j<0:return None
    return F.interpolate(torch.from_numpy(pred[j]).cuda().float()[None,None],size=(info.active_h,info.active_w),mode='nearest')[0,0].long()
   m1,m2=mask(max(0,i-1)),mask(i-2)
   maps={}
   for k in ['original','fast_gpu','cpu']:
    torch.cuda.synchronize();t=time.perf_counter()
    p=planners[k].step(rgb,m1,m2)
    torch.cuda.synchronize()
    tier,prio=p.tier_map.cpu().numpy(),p.sub_priority.cpu().numpy()
    elapsed=(time.perf_counter()-t)*1000
    t0=time.perf_counter()
    tf=np.zeros((45,45),np.int64);pf=tf.copy()
    tf[info.gh0:info.gh0+info.gh,info.gw0:info.gw0+info.gw]=tier
    pf[info.gh0:info.gh0+info.gh,info.gw0:info.gw0+info.gw]=prio
    boxes=compile_focus_quadtree(tf,pf,info.active_mask,720,b_max=256)
    maps[k]=(tier,prio,boxes,p.fixation_xy,p.g_t,p.is_cut)
    same=all(np.array_equal(a,b) for a,b in zip(maps['original'],maps[k]))
    rows.append(dict(video=v,frame=i,kind=k,plan_ms=elapsed,tree_ms=(time.perf_counter()-t0)*1000,same=same))
 with (root/'planner_replay.json').open('x') as f:json.dump(rows,f)
 print('replay finished',len(rows),flush=True)

import focus_avit.cutie_encoder as ce
import torch.nn.functional as F
import inspect,textwrap,functools
orig_tree=ce.compile_focus_quadtree
orig_reset=enc.reset_video
@functools.lru_cache(maxsize=128)
def cached_layout(tier,prio,active,side,cap):
 G=side//16
 return orig_tree(np.frombuffer(tier,dtype=np.int64).reshape(G,G),np.frombuffer(prio,dtype=np.int64).reshape(G,G),np.frombuffer(active,dtype=np.bool_).reshape(G,G),side,b_max=cap)
def cached_tree(tier,prio,active,scene_side,b_max=256,**kw):
 if kw:return orig_tree(tier,prio,active,scene_side,b_max=b_max,**kw)
 return cached_layout(np.asarray(tier,dtype=np.int64).tobytes(),np.asarray(prio,dtype=np.int64).tobytes(),np.asarray(active,dtype=np.bool_).tobytes(),scene_side,b_max).copy()
# Exact-count geometric experiment: keep partial 64px roots split to valid 16px cells;
# split complete roots by cue priority in four-child increments until the common cap.
def matched_tree(tier,prio,active,scene_side,b_max=256,**kwargs):
 G=scene_side//16
 boxes=[]
 for y in range(0,G,4):
  for x in range(0,G,4):
   sub=active[y:y+4,x:x+4]
   if sub.shape==(4,4) and sub.all():boxes.append((x,y,4))
   else:
    for j,k in zip(*np.nonzero(sub)):boxes.append((x+k,y+j,1))
 assert len(boxes)<=b_max,(len(boxes),b_max)
 while len(boxes)+3<=b_max:
  eligible=[(i,x,y,w) for i,(x,y,w) in enumerate(boxes) if w>1]
  if not eligible:break
  def priority(q):
   i,x,y,w=q
   p=prio[y:y+w,x:x+w];t=tier[y:y+w,x:x+w]
   return (int(p.max()),int(t.max()),int(p.sum()),w,-y,-x)
  i,x,y,w=max(eligible,key=priority)
  h=w//2
  boxes[i:i+1]=[(x,y,h),(x+h,y,h),(x,y+h,h),(x+h,y+h,h)]
 return np.array([(x*16,y*16,w*16) for x,y,w in boxes],dtype=np.int64)
class CuePlanner(pb.FocusPlanner):
 def __init__(self,cfg,kind):super().__init__(cfg);self.kind=kind
 def step(self,rgb,prev_mask=None,prev2_mask=None,current_oracle_mask=None):
  _,h,w=rgb.shape;gh,gw=h//16,w//16
  if self.kind=='mask_matched':
   high=pb.grow_bool(F.avg_pool2d((prev_mask>0).float()[None,None],16)[0,0]>=self.cfg.theta,self.cfg.margin) if prev_mask is not None else torch.zeros((gh,gw),dtype=torch.bool,device=rgb.device)
   tier=high.long()*2;prio=high.long()*4;zero=torch.zeros_like(high)
   p=pb.PlanOutput(tier,prio,(0,0),zero,zero.float(),zero,False,False,self.frame_idx==0,(w//2,h//2));self.frame_idx+=1
  else:p=super().step(rgb,prev_mask if self.kind=='full_matched' else None,prev2_mask if self.kind=='full_matched' else None)
  p.fixation_xy=(w//2,h//2)
  return p
original_make=make_planner
def make_planner(kind,ids):
 if kind.endswith('_matched'):return CuePlanner(enc.planner_cfg,kind)
 return original_make(kind,ids)
# Native U-IID uses the backbone's existing foveated glimpse pattern, not our quadtree.
# Add native multi-fixation tile64 and budget with causal object centroids, using existing wrapper branch.
original_forward=enc._forward_eval_single
forward_src=textwrap.dedent(inspect.getsource(ce.AvitPixelEncoder._forward_eval_single))
before='tier_full[info.gh0:info.gh0 + info.gh, info.gw0:info.gw0 + info.gw] = plan.tier_map.cpu().numpy()\n        prio_full[info.gh0:info.gh0 + info.gh, info.gw0:info.gw0 + info.gw] = plan.sub_priority.cpu().numpy()'
after='packed_maps = torch.stack((plan.tier_map, plan.sub_priority)).cpu().numpy()\n        tier_full[info.gh0:info.gh0 + info.gh, info.gw0:info.gw0 + info.gw] = packed_maps[0]\n        prio_full[info.gh0:info.gh0 + info.gh, info.gw0:info.gw0 + info.gw] = packed_maps[1]'
assert before in forward_src
namespace=dict(vars(ce))
exec(forward_src.replace(before,after),namespace)
packed_forward=types.MethodType(namespace['_forward_eval_single'],enc)
def native_forward(x):
 mask=enc._prev_mask_orig
 h,w=enc.orig_hw
 points=[]
 if mask is not None:
  arr=mask.cpu().numpy()
  scale=min(720/h,720/w)
  # exact geometry from project's letterbox rather than implicit resized square
  from focus_avit.aspect import letterbox_frame
  _,info=letterbox_frame(torch.zeros((3,h,w),dtype=torch.uint8),target_side=720)
  for oid in np.unique(arr):
   if oid<=0:continue
   yy,xx=np.nonzero(arr==oid)
   if len(xx):points.append((int(np.clip(info.left+(xx.mean()+.5)*info.active_w/w,0,719)),int(np.clip(info.top+(yy.mean()+.5)*info.active_h/h,0,719))))
 if not points:points=[(360,360)]
 enc.obj_tile_fixations=[points]
 return original_forward(x)
def set_arm(mode,kind):
 global planner_kind
 planner_kind=kind
 select(mode);ce.compile_focus_quadtree=matched_tree if kind.endswith('_matched') else orig_tree
 cached_layout.cache_clear()
 namespace['compile_focus_quadtree']=cached_tree
 enc._forward_eval_single=native_forward if kind.startswith('native_') else packed_forward if kind=='fast_gpu' else original_forward
 if kind.startswith('native_'):
  def reset(*a,**kw):kw['eval_mode']='obj_tile';return orig_reset(*a,**kw)
  enc.reset_video=reset
  wrapped=enc._run_avit_once
  def native_call(*a,**kw):
   if kw.get('case')=='tile64':kw['case']=kind.removeprefix('native_')
   return wrapped(*a,**kw)
  enc._run_avit_once=native_call
 else:enc.reset_video=orig_reset

# Causal decision state. Thresholds fixed before the real comparison.
# Track area, confidence, and overlap only from predictions at t-1 and earlier.
class ConditionalPlanner(pb.FocusPlanner):
 def __init__(self,cfg,ids,limited):
  super().__init__(cfg)
  self.ids=ids;self.ids_t=torch.tensor(ids,device='cuda')[:,None,None]
  self.limited=limited;self.previous=None;self.reference=None
  self.risk=False;self.severe=False;self.dense_last=-100;self.last_rgb=None
  self.rgb_planner=None;self.rgb_last=-100;self.trace=[];self.observation={}
 def observe(self,pred,prob):
  masks=pred[None]==self.ids_t
  areas=masks.sum((1,2))
  if prob is None:confidence=torch.ones_like(areas,dtype=torch.float32)
  else:
   confidence=(masks*prob.amax(0)[None]).sum((1,2))/areas.clamp_min(1)
  if self.previous is None:intersection=areas
  else:intersection=(masks&self.previous).sum((1,2))
  snapshot=torch.stack((areas.float(),confidence,intersection.float()),1).cpu().numpy()
  area,conf,inter=snapshot.T
  if self.reference is None:self.reference=area.copy()
  prev_area=self.last_area if self.previous is not None else area
  ratio=area/np.maximum(self.reference,1)
  consecutive=area/np.maximum(prev_area,1)
  iou=inter/np.maximum(area+prev_area-inter,1)
  # Small but reliably present objects do not trigger merely for being small.
  lost=(area==0)|((ratio<.2)&(conf<.85))
  self.severe=bool(lost.any())
  self.risk=bool(((conf<.85)|(consecutive<.6)|(iou<.35)|(ratio<.5)).any())
  # Slowly track ordinary scale changes only when the current object is reliable.
  reliable=(conf>=.85)&(ratio>=.5)&(area>0)
  self.reference=np.where(reliable,.9*self.reference+.1*area,self.reference)
  self.last_area=area;self.previous=masks
  self.observation={'min_confidence':float(conf.min()),'min_area_ratio':float(ratio.min()),'min_overlap':float(iou.min()),'risk':self.risk,'severe':self.severe}
 def step(self,rgb,prev_mask=None,prev2_mask=None,current_oracle_mask=None):
  frame=len(self.trace)
  _,h,w=rgb.shape;gh,gw=h//16,w//16
  periodic=frame>0 and frame%12==0
  if self.severe and not self.limited and frame-self.dense_last>=6:
   decision='dense';self.dense_last=frame;enc.b_max=2025
   high=torch.ones((gh,gw),device=rgb.device,dtype=torch.bool)
   zeros=torch.zeros_like(high);p=pb.PlanOutput(high.long()*2,high.long()*4,(0,0),zeros,zeros.float(),zeros,False,False,frame==0,(w//2,h//2))
  elif self.risk or self.severe or periodic:
   decision='recovery' if self.risk or self.severe else 'rgb'
   enc.b_max=256 if self.limited or decision=='rgb' else 384
   if self.rgb_planner is None or self.rgb_last!=frame-1:
    self.rgb_planner=original_make('fast_gpu',self.ids)
    if self.last_rgb is not None:
     self.rgb_planner.step(self.last_rgb,prev2_mask,None)
   p=self.rgb_planner.step(rgb,prev_mask,prev2_mask)
   self.rgb_last=frame
  else:
   decision='mask';enc.b_max=256
   high=pb.grow_bool(F.avg_pool2d((prev_mask>0).float()[None,None],16)[0,0]>=self.cfg.theta,self.cfg.margin) if prev_mask is not None else torch.zeros((gh,gw),dtype=torch.bool,device=rgb.device)
   zero=torch.zeros_like(high)
   p=pb.PlanOutput(high.long()*2,high.long()*4,(0,0),zero,zero.float(),zero,False,False,frame==0,(w//2,h//2))
  self.last_rgb=rgb.detach()
  self.trace.append(dict(frame=frame,decision=decision,cap=enc.b_max,periodic=periodic,**self.observation))
  return p
existing_make=make_planner
def make_planner(kind,ids):
 if kind.startswith('conditional'):return ConditionalPlanner(enc.planner_cfg,ids,kind=='conditional_cap256')
 if kind=='mask_native':return CuePlanner(enc.planner_cfg,'mask_matched')
 return existing_make(kind,ids)
from focus_avit.quadtree import compile_full_16px_boxes
def conditional_tree(tier,prio,active,scene_side,b_max=256,**kw):
 if b_max==2025:return compile_full_16px_boxes(active)
 return cached_tree(tier,prio,active,scene_side,b_max,**kw)
existing_set=set_arm
def set_arm(mode,kind):
 existing_set(mode,kind)
 if kind.startswith('conditional') or kind=='mask_native':
  enc._forward_eval_single=packed_forward
  namespace['compile_focus_quadtree']=conditional_tree
