"""Dense-anchor and common inference helpers for the adapted Cutie pipeline."""
import hashlib
import sys
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from torchvision.transforms.functional import to_tensor
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import harness as H

class Anchor(H.ConditionalPlanner):
    def __init__(self, cfg, ids):
        super().__init__(cfg,ids,False)
    def step(self,rgb,prev_mask=None,prev2_mask=None,current_oracle_mask=None):
        if self.trace:
            return super().step(rgb,prev_mask,prev2_mask)
        _,h,w=rgb.shape
        H.enc.b_max=2025
        high=torch.ones((h//16,w//16),dtype=torch.bool,device=rgb.device)
        zero=torch.zeros_like(high)
        self.trace.append(dict(frame=0,decision='dense',cap=2025))
        self.last_rgb=rgb.detach()
        return H.pb.PlanOutput(high.long()*2,high.long()*4,(0,0),zero,zero.float(),zero,False,False,True,(w//2,h//2))


def init_video(im,initial):
    ids=sorted(int(x) for x in np.unique(initial) if 0<x<255)
    H.set_arm('tf32','conditional_anchor')
    H.enc.reset_video(eval_mode='focus',canvas_mode='reset',b_max=256,orig_hw=initial.shape)
    H.enc.planner=Anchor(H.enc.planner_cfg,ids)
    first=torch.from_numpy(initial.copy()).long().cuda()
    H.enc.set_prev_mask(first)
    return ids,first


def image_tensor(im):
    return to_tensor(Image.fromarray(im)).cuda()


def result(preds,steps,host,base,events,cache=None):
    stack=np.stack(preds)
    return dict(preds=stack,step_ms=float(np.median(steps[1:])),host_ms=float(np.median(host[1:])),
                p95=float(np.percentile(steps[1:],95)),first_ms=steps[0],steps=steps,host=host,
                tokens=float(np.mean([x['tokens'] for x in H.enc.frame_stats[1:]])),
                frame_tokens=[float(x['tokens']) for x in H.enc.frame_stats],
                encoder_ms=float(np.median([x['ms_enc'] for x in H.enc.frame_stats[1:]])),
                peak_increment_MiB=(torch.cuda.max_memory_allocated()-base)/2**20,
                resident_MiB=base/2**20,policy_trace=H.enc.planner.trace,memory_events=events,
                mask_sha256=hashlib.sha256(stack.tobytes()).hexdigest(),cache=cache)

