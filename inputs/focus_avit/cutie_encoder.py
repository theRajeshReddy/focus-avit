"""Cutie PixelEncoder bridge backed by frozen aViT-B (720_multifovea) + ResNet-18 skips."""
from __future__ import annotations

import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .aspect import PadInfo, letterbox_frame, slice_active_grid
from .mc_canvas import warp_and_gate_canvas
from .planner_bridge import FocusPlanner, PlannerConfig
from .quadtree import compile_focus_quadtree, compile_full_16px_boxes


def _unnormalize_to_uint8(x: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    """Convert Cutie normalized float tensor (B, 3, H, W) back to uint8 RGB [0, 255]."""
    rgb = x.float() * std + mean
    return rgb.clamp(0.0, 1.0).mul(255.0).round().to(torch.uint8)


class AvitPixelEncoder(nn.Module):
    """Drop-in replacement for Cutie's PixelEncoder returning (f16, f8, f4).

    - f8, f4 come from Cutie's ResNet-18 stem (conv1..layer2, BN frozen in train()).
    - f16 comes from frozen aViT-B (720_multifovea.pt):
      * Training mode (B, 3, 480, 480): centered inside (B, 3, 720, 720) at (120, 120)
        with fixed 30x30=900 16px boxes -> exact (B, 768, 30, 30) f16 (zero interpolation).
      * Inference mode (1, 3, H_pad, W_pad): aspect-preserving letterbox into 720x720,
        focus quadtree + MC-Canvas (or full16 / uiid), sliced active grid bilinearly
        interpolated to (H_pad // 16, W_pad // 16).
    """

    def __init__(self, model_cfg):
        super().__init__()
        from cutie.model.utils import resnet

        net = resnet.resnet18(pretrained=True, model_dir=model_cfg.get("resnet_model_path"))
        self.conv1, self.bn1, self.relu, self.maxpool = net.conv1, net.bn1, net.relu, net.maxpool
        self.res2, self.layer2 = net.layer1, net.layer2

        # Configured via environment variables so Hydra configs stay untouched
        self.avit_ckpt = os.environ.get("AVIT_CKPT", "")
        self.avit_device = os.environ.get("AVIT_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
        self.use_imagenet_norm = os.environ.get("CUTIE_IMAGENET_NORM", "1") == "1"

        if self.use_imagenet_norm:
            mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
            std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        else:
            mean = torch.zeros(1, 3, 1, 1)
            std = torch.ones(1, 3, 1, 1)
        self.register_buffer("_norm_mean", mean, persistent=False)
        self.register_buffer("_norm_std", std, persistent=False)

        # Load frozen aViT inside a non-trainable holder (keeps state_dict clean & avoids Cutie saving aViT weights!)
        import avit
        device = self.avit_device
        if self.avit_ckpt:
            runner = avit.load(self.avit_ckpt, device=device)
        else:
            raise ValueError("AVIT_CKPT environment variable must point to a .pt checkpoint")
        runner.m.eval().requires_grad_(False)
        runner.enc.eval().requires_grad_(False)
        # Keep runner outside nn.Module parameter tree so Cutie checkpoints stay tiny (~50MB)
        object.__setattr__(self, "_avit_runner", runner)

        # Fixed 30x30 16px box grid placeholder (populated per exact (H, W) in _forward_train)
        self._train_boxes = None
        self._train_fix = (360, 360)
        self._train_box_key = None

        # Precompute autocast policy (native bf16 on Ampere/Ada; emulated bf16 on T4 under PyTorch 2.14)
        self._use_bf16 = device.startswith("cuda") and torch.cuda.is_bf16_supported()

        # Inference controller state (configured per video/setting by eval script)
        self.eval_mode: str = os.environ.get("AVIT_EVAL_MODE", "full16")       # "train", "full16", "uiid", "focus"
        self._logged_train_range: bool = False
        self.canvas_mode: str = "reset"      # "reset", "carry", "full", "soft", "soft_smooth", "adaptive"
        self.b_max: int = 256
        self.soft_tau: float = 0.25
        self.smooth_k: int = 3
        self.pan_thr: int = 2
        self.srp_frac_thr: float = 0.20
        self.adaptive_base: str = "full"
        self.planner_cfg: PlannerConfig = PlannerConfig(thr=0.06, margin=1, r_cam=4, r_obj=8)
        self.planner: FocusPlanner = FocusPlanner(self.planner_cfg)
        self.uiid_seed: int = 0
        self.uiid_glimpses: int = 1
        self.obj_tile_fixations: list[list[tuple[int, int]]] | None = None
        self.record_last_boxes: bool = False
        self.last_boxes: np.ndarray | None = None
        self.last_pad_info: PadInfo | None = None
        self._frame_idx: int = 0
        self._rng = np.random.default_rng(self.uiid_seed)
        self._canvas = None
        self._prev_mask_orig: torch.Tensor | None = None
        self._prev2_mask_orig: torch.Tensor | None = None
        self._cached_pad_info: PadInfo | None = None
        self._cached_full16: np.ndarray | None = None
        self._cached_shape: tuple[int, int] | None = None
        self.orig_hw: tuple[int, int] | None = None
        self.frame_stats: list[dict] = []
        self.trigger_log: dict[str, int] = {}

    def reset_video(
        self,
        eval_mode: str = "full16",
        canvas_mode: str = "reset",
        b_max: int = 256,
        soft_tau: float = 0.25,
        smooth_k: int = 3,
        pan_thr: int = 2,
        srp_frac_thr: float = 0.20,
        adaptive_base: str = "full",
        uiid_seed: int = 0,
        uiid_glimpses: int = 1,
        obj_tile_fixations: list[list[tuple[int, int]]] | None = None,
        record_last_boxes: bool = False,
        orig_hw: tuple[int, int] | None = None,
    ) -> None:
        self.eval_mode = eval_mode
        self.canvas_mode = canvas_mode
        self.b_max = int(b_max)
        self.soft_tau = float(soft_tau)
        self.smooth_k = int(smooth_k)
        self.pan_thr = int(pan_thr)
        self.srp_frac_thr = float(srp_frac_thr)
        self.adaptive_base = adaptive_base
        self.uiid_seed = int(uiid_seed)
        self.uiid_glimpses = max(1, int(uiid_glimpses))
        self.obj_tile_fixations = obj_tile_fixations
        self.record_last_boxes = bool(record_last_boxes)
        self.last_boxes = None
        self.last_fix_xy = None
        self.last_pad_info = None
        self.last_scene_t = None
        self.last_act_rgb = None
        self.last_pre_m1 = None
        self.last_pre_m2 = None
        self._frame_idx = 0
        self._rng = np.random.default_rng(self.uiid_seed)
        self.planner = FocusPlanner(self.planner_cfg)
        self._canvas = None
        self._prev_mask_orig = None
        self._prev2_mask_orig = None
        self._cached_pad_info = None
        self._cached_full16 = None
        self._cached_shape = None
        self.orig_hw = orig_hw
        self.frame_stats = []
        self.trigger_log = {}

    def set_prev_mask(self, mask_hw: torch.Tensor | None) -> None:
        self._prev2_mask_orig = self._prev_mask_orig
        self._prev_mask_orig = None if mask_hw is None else mask_hw.detach().long()

    def overlay_new_mask(self, new_mask_hw: torch.Tensor) -> None:
        """Overlay newly appearing mid-video object mask(s) onto _prev_mask_orig without shifting _prev2_mask_orig."""
        m = new_mask_hw.detach().long()
        if self._prev_mask_orig is None:
            self._prev_mask_orig = m
        else:
            self._prev_mask_orig = torch.where(m > 0, m, self._prev_mask_orig.to(m.device))

    def update_after_step(self, pred_hw: torch.Tensor, prev_before_overlay: torch.Tensor | None) -> None:
        """Advance mask history after a step using the pre-overlay previous mask for exact t-2 velocity."""
        self._prev2_mask_orig = None if prev_before_overlay is None else prev_before_overlay.detach().long()
        self._prev_mask_orig = pred_hw.detach().long()

    def _run_avit_once(
        self,
        scenes_u8: torch.Tensor,
        fixations,
        boxes_list,
        canvas=None,
        case: str | None = None,
        return_boxes: bool = False,
    ):
        """Call frozen aViT using native bf16 on Ampere/Ada GPUs or fp32/emulated bf16 on T4."""
        runner = self._avit_runner
        kwargs = dict(
            fixations=fixations,
            boxes=boxes_list,
            canvas=canvas,
            return_canvas=False,
            to_cpu=False,
        )
        if case is not None:
            kwargs["case"] = case
        if return_boxes:
            kwargs["return_boxes"] = True
        with torch.no_grad():
            if self._use_bf16:
                return runner.run(scenes_u8, **kwargs)
            # T4 fallback: disable bf16 autocast inside runner.run
            orig_autocast = torch.autocast
            with orig_autocast("cuda", enabled=False):
                return runner.run(scenes_u8, **kwargs)

    def _forward_train(self, x: torch.Tensor) -> torch.Tensor:
        """Fast aligned 16px-grid embedding for arbitrary (B, 3, H, W) <= 720 training crops."""
        B, _, H, W = x.shape
        assert H % 16 == 0 and W % 16 == 0 and H <= 720 and W <= 720, f"bad train shape {(H, W)}"
        gh, gw = H // 16, W // 16
        # Align top-left offset to exact 16px cell boundary (e.g. 480 -> off=112 = 7*16)
        off_y = ((720 - H) // 2 // 16) * 16
        off_x = ((720 - W) // 2 // 16) * 16
        gh0, gw0 = off_y // 16, off_x // 16

        rgb_u8 = _unnormalize_to_uint8(x, self._norm_mean, self._norm_std)
        if not self._logged_train_range:
            print(
                f"[AvitPixelEncoder train] x={tuple(x.shape)} min={float(x.min()):.3f} max={float(x.max()):.3f} "
                f"| rgb_u8 min={int(rgb_u8.min())} max={int(rgb_u8.max())} | norm={self.use_imagenet_norm} "
                f"| bf16={self._use_bf16}",
                flush=True,
            )
            self._logged_train_range = True
        scenes = torch.zeros((B, 3, 720, 720), dtype=torch.uint8, device=rgb_u8.device)
        scenes[:, :, off_y:off_y + H, off_x:off_x + W] = rgb_u8

        cache_key = (H, W)
        if getattr(self, "_train_box_key", None) != cache_key:
            ys_g, xs_g = np.meshgrid(
                np.arange(gh) * 16 + off_y,
                np.arange(gw) * 16 + off_x,
                indexing="ij",
            )
            self._train_boxes = np.stack(
                [xs_g.ravel(), ys_g.ravel(), np.full(gh * gw, 16)], axis=1
            ).astype(np.int64)
            self._train_fix = (off_x + W // 2, off_y + H // 2)
            self._train_box_key = cache_key

        boxes_list = [[self._train_boxes for _ in range(B)]]
        fix = torch.tensor([[self._train_fix] for _ in range(B)], dtype=torch.long)
        out = self._run_avit_once(scenes, fix, boxes_list, canvas=None)
        feats = out["features"][:, 0, gh0:gh0 + gh, gw0:gw0 + gw, :]  # (B, gh, gw, 768)
        return feats.permute(0, 3, 1, 2).contiguous().float()

    def _forward_eval_single(self, x: torch.Tensor) -> torch.Tensor:
        """Single-frame aspect-preserving inference with Focus-Quadtree & MC-Canvas."""
        assert x.shape[0] == 1
        _, _, H_pad, W_pad = x.shape
        dev = x.device
        t_start = time.perf_counter()

        # Un-pad back to original frame dimensions if Cutie padded symmetrically
        if self.orig_hw is not None and (self.orig_hw[0] != H_pad or self.orig_hw[1] != W_pad):
            oh, ow = self.orig_hw
            lh = (H_pad - oh) // 2
            lw = (W_pad - ow) // 2
            x_orig = x[:, :, lh:lh + oh, lw:lw + ow]
        else:
            oh, ow = H_pad, W_pad
            x_orig = x

        rgb_u8_chw = _unnormalize_to_uint8(x_orig, self._norm_mean, self._norm_std)[0]

        # Build / cache PadInfo for letterbox into 720x720 (keep on GPU, zero CPU round-trip!)
        scene_t, info_now = letterbox_frame(rgb_u8_chw, target_side=720)
        if self._cached_shape != (oh, ow):
            self._cached_pad_info = info_now
            self._cached_full16 = compile_full_16px_boxes(info_now.active_mask)
            self._cached_shape = (oh, ow)
        info = self._cached_pad_info
        scene_t = scene_t.to(dev)
        act_rgb = scene_t[:, info.top:info.top + info.active_h, info.left:info.left + info.active_w]

        # Focus planning
        if dev.type == "cuda":
            torch.cuda.synchronize()
        tp0 = time.perf_counter()
        if self.eval_mode == "focus":
            pm1 = None
            pm2 = None
            if self._prev_mask_orig is not None:
                m1_lb = F.interpolate(
                    self._prev_mask_orig.float()[None, None], size=(info.active_h, info.active_w), mode="nearest"
                )[0, 0].long().to(dev)
                pm1 = m1_lb
            if self._prev2_mask_orig is not None:
                m2_lb = F.interpolate(
                    self._prev2_mask_orig.float()[None, None], size=(info.active_h, info.active_w), mode="nearest"
                )[0, 0].long().to(dev)
                pm2 = m2_lb
            if self.record_last_boxes:
                self.last_scene_t = scene_t.detach().clone()
                self.last_act_rgb = act_rgb.detach().clone()
                self.last_pre_m1 = pm1.detach().clone() if pm1 is not None else None
                self.last_pre_m2 = pm2.detach().clone() if pm2 is not None else None
            plan = self.planner.step(act_rgb, prev_mask=pm1, prev2_mask=pm2)
            g_t, srp_m, trl_m, srp_e, is_cut, srp_frac = (
                plan.g_t, plan.surprise_mask, plan.vacated_trail, plan.surprise_e, plan.is_cut, plan.srp_frac
            )
            fix_xy = (plan.fixation_xy[0] + info.left, plan.fixation_xy[1] + info.top)
        else:
            plan = None
            g_t, srp_m, trl_m, srp_e, is_cut, srp_frac = (0, 0), None, None, None, False, 0.0
            rs, cs = np.nonzero(info.active_mask)
            idx_r = int(self._rng.integers(0, len(rs)))
            fix_xy = (int(cs[idx_r] * 16 + 8), int(rs[idx_r] * 16 + 8))
        if dev.type == "cuda":
            torch.cuda.synchronize()
        ms_plan = (time.perf_counter() - tp0) * 1000.0

        # Box compilation
        tq0 = time.perf_counter()
        if self.eval_mode == "full16":
            boxes = self._cached_full16
            boxes_arg = [[boxes]]
            n_tok = int(len(boxes))
            if self.record_last_boxes:
                self.last_scene_t = scene_t.detach().clone()
                self.last_act_rgb = act_rgb.detach().clone()
                self.last_boxes = boxes.copy()
                self.last_fix_xy = fix_xy
                self.last_pad_info = info
        elif self.eval_mode == "uiid":
            # Native built-in aViT U-IID layout (1 or multiple sequential glimpses)
            boxes_arg = None
            n_tok = 97 * self.uiid_glimpses
        elif self.eval_mode == "obj_tile":
            boxes_arg = None
            n_tok = 0  # filled from out["tokens"] below
        else:
            tier_full = np.zeros((45, 45), dtype=np.int64)
            prio_full = np.zeros((45, 45), dtype=np.int64)
            tier_full[info.gh0:info.gh0 + info.gh, info.gw0:info.gw0 + info.gw] = plan.tier_map.cpu().numpy()
            prio_full[info.gh0:info.gh0 + info.gh, info.gw0:info.gw0 + info.gw] = plan.sub_priority.cpu().numpy()
            boxes = compile_focus_quadtree(tier_full, prio_full, info.active_mask, 720, b_max=self.b_max)
            boxes_arg = [[boxes]]
            n_tok = int(len(boxes))
            if self.record_last_boxes:
                self.last_scene_t = scene_t.detach().clone()
                self.last_act_rgb = act_rgb.detach().clone()
                self.last_boxes = boxes.copy()
                self.last_fix_xy = fix_xy
                self.last_pad_info = info
        ms_qt = (time.perf_counter() - tq0) * 1000.0

        # Canvas warp & gate
        tm0 = time.perf_counter()
        if self._canvas is not None:
            canvas_in = warp_and_gate_canvas(
                self._canvas, self._avit_runner.m, g_t=g_t,
                surprise_mask=srp_m, vacated_trail=trl_m, surprise_e=srp_e,
                is_cut=is_cut, pad_info=info, mode=self.canvas_mode,
                soft_tau=self.soft_tau, smooth_k=self.smooth_k,
                pan_thr=self.pan_thr, srp_frac_thr=self.srp_frac_thr,
                srp_frac=srp_frac, adaptive_base=self.adaptive_base,
                frame_idx=self._frame_idx, trigger_log=self.trigger_log,
            )
        else:
            canvas_in = None
        if dev.type == "cuda":
            torch.cuda.synchronize()
        ms_mc = (time.perf_counter() - tm0) * 1000.0

        # aViT forward pass(es)
        ta0 = time.perf_counter()
        if self.eval_mode == "uiid" and self.uiid_glimpses > 1:
            rs, cs = np.nonzero(info.active_mask)
            cur_canvas = canvas_in
            n_tok_sum = 0
            for g in range(self.uiid_glimpses):
                if g == 0:
                    fx_g = fix_xy
                else:
                    idx_r = int(self._rng.integers(0, len(rs)))
                    fx_g = (int(cs[idx_r] * 16 + 8), int(rs[idx_r] * 16 + 8))
                fix_t = torch.tensor([[fx_g]], dtype=torch.long)
                out = self._run_avit_once(scene_t.unsqueeze(0), fix_t, None, canvas=cur_canvas)
                if "tokens" in out:
                    n_tok_sum += int(out["tokens"][0, 0].item())
                cur_canvas = out["last"]
            if n_tok_sum > 0:
                n_tok = n_tok_sum
            self._canvas = cur_canvas
        elif self.eval_mode == "obj_tile":
            if self.obj_tile_fixations is not None and len(self.obj_tile_fixations) > 0:
                f_idx = min(self._frame_idx, len(self.obj_tile_fixations) - 1)
                fix_list = [(int(np.clip(x, 0, 719)), int(np.clip(y, 0, 719))) for x, y in self.obj_tile_fixations[f_idx]]
            else:
                fix_list = [fix_xy]
            fix_t = torch.tensor([[fix_list]], dtype=torch.long)  # (1, 1, F, 2)
            out = self._run_avit_once(
                scene_t.unsqueeze(0), fix_t, None, canvas=canvas_in, case="tile64", return_boxes=True
            )
            self._canvas = out["last"]
            n_tok = int(out["tokens"][0, 0].item())
            if self.record_last_boxes:
                self.last_boxes = np.asarray(out["boxes"][0][0], dtype=np.float32).copy()
                self.last_fix_xy = tuple(fix_list[0]) if fix_list else None
                self.last_pad_info = info
        else:
            fix_t = torch.tensor([[fix_xy]], dtype=torch.long)
            out = self._run_avit_once(scene_t.unsqueeze(0), fix_t, boxes_arg, canvas=canvas_in)
            if self.eval_mode == "uiid" and "tokens" in out:
                n_tok = int(out["tokens"][0, 0].item())
            self._canvas = out["last"]
        feats_full = out["features"][0, 0]  # (45, 45, 768)
        feats_act = slice_active_grid(feats_full, info)  # (gh, gw, 768)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        ms_avit = (time.perf_counter() - ta0) * 1000.0
        self._frame_idx += 1

        f16 = feats_act.permute(2, 0, 1).unsqueeze(0).float()  # (1, 768, gh, gw)
        target_hw = (H_pad // 16, W_pad // 16)
        if f16.shape[-2:] != target_hw:
            f16 = F.interpolate(f16, size=target_hw, mode="bilinear", align_corners=False)

        ms_enc = (time.perf_counter() - t_start) * 1000.0
        self.frame_stats.append({
            "tokens": n_tok,
            "ms_plan": ms_plan,
            "ms_qt": ms_qt,
            "ms_mc": ms_mc,
            "ms_avit": ms_avit,
            "ms_enc": ms_enc,
            "is_cut": bool(is_cut),
        })
        return f16

    def forward(self, x: torch.Tensor):
        f4 = self.res2(self.maxpool(self.relu(self.bn1(self.conv1(x)))))
        f8 = self.layer2(f4)
        if x.shape[0] > 1 or self.training or self.eval_mode == "train":
            f16 = self._forward_train(x)
        else:
            f16 = self._forward_eval_single(x)
        return f16, f8, f4

    def train(self, mode: bool = True):
        """Keep BN stats and frozen aViT always in eval mode (matches Cutie & dino_encoder.py)."""
        self.training = False
        for m in self.children():
            m.train(False)
        self._avit_runner.m.eval()
        self._avit_runner.enc.eval()
        return self
