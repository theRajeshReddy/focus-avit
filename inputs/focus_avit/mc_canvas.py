"""Training-free Motion-Compensated & Surprise-Gated Canvas (MC-Canvas) for aViT."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .aspect import PadInfo, embed_active_grid


def estimate_canvas_homography(
    prev_rgb_u8: np.ndarray | torch.Tensor,
    curr_rgb_u8: np.ndarray | torch.Tensor,
    pad_info: PadInfo | None = None,
    n_features: int = 300,
    ransac_px: float = 3.0,
    min_inliers: int = 8,
) -> np.ndarray | None:
    """Estimate previous-to-current homography in full canvas grid-cell coordinates.

    Returns a (3, 3) float32 matrix H such that p_curr_grid ~ H @ p_prev_grid
    where cell centres are indexed 0..G-1 (matching align_corners=True in grid_sample),
    or None if OpenCV is unavailable, matches/inliers are insufficient, or H is degenerate.
    """
    try:
        import cv2
    except ImportError:
        return None

    def _to_gray(x: np.ndarray | torch.Tensor) -> np.ndarray:
        arr = x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)
        if arr.ndim == 3 and arr.shape[0] == 3 and arr.shape[-1] != 3:
            arr = np.transpose(arr, (1, 2, 0))
        arr = np.ascontiguousarray(arr, dtype=np.uint8)
        return cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)

    g0 = _to_gray(prev_rgb_u8)
    g1 = _to_gray(curr_rgb_u8)
    orb = cv2.ORB_create(nfeatures=int(n_features))
    kp0, des0 = orb.detectAndCompute(g0, None)
    kp1, des1 = orb.detectAndCompute(g1, None)
    if des0 is None or des1 is None or len(kp0) < min_inliers or len(kp1) < min_inliers:
        return None

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = matcher.match(des0, des1)
    if len(matches) < min_inliers:
        return None

    pts0 = np.float32([kp0[m.queryIdx].pt for m in matches])
    pts1 = np.float32([kp1[m.trainIdx].pt for m in matches])
    H_px, inlier_mask = cv2.findHomography(pts0, pts1, cv2.RANSAC, float(ransac_px))
    if H_px is None or inlier_mask is None or int(inlier_mask.sum()) < min_inliers:
        return None

    cell_px = float(pad_info.cell_px) if pad_info is not None else 16.0
    left = float(pad_info.left) if pad_info is not None else 0.0
    top = float(pad_info.top) if pad_info is not None else 0.0
    # Active-pixel coordinate corresponding to canvas cell centre (xg, yg)
    S = np.array(
        [[cell_px, 0.0, 0.5 * cell_px - left], [0.0, cell_px, 0.5 * cell_px - top], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    S_inv = np.linalg.inv(S)
    H_grid = S_inv @ H_px.astype(np.float64) @ S
    if abs(H_grid[2, 2]) < 1e-8 or not np.all(np.isfinite(H_grid)):
        return None
    H_grid = H_grid / H_grid[2, 2]
    det2 = abs(float(np.linalg.det(H_grid[:2, :2])))
    if not (0.25 <= det2 <= 4.0):
        return None
    return H_grid.astype(np.float32)


def _warp_spatial_homography(
    sp: torch.Tensor,
    homog_prev_to_curr: np.ndarray | torch.Tensor,
    fill_vec: torch.Tensor,
    norm_cells_fn,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Bilinearly warp (B, G, G, D) spatial canvas via prev->curr grid homography H.

    Resets out-of-bounds / border cells (bilinear validity < 0.99) to fill_vec and
    renormalizes spatial cells with norm_cells_fn to preserve canvas RMS.
    """
    B, G, _, D = sp.shape
    dev = sp.device
    H_np = (
        homog_prev_to_curr.detach().cpu().numpy()
        if torch.is_tensor(homog_prev_to_curr)
        else np.asarray(homog_prev_to_curr)
    ).astype(np.float64)
    H_inv = np.linalg.inv(H_np)
    H_inv_t = torch.from_numpy(H_inv).to(device=dev, dtype=torch.float32)

    ys, xs = torch.meshgrid(
        torch.arange(G, device=dev, dtype=torch.float32),
        torch.arange(G, device=dev, dtype=torch.float32),
        indexing="ij",
    )
    ones = torch.ones_like(xs)
    dst_h = torch.stack([xs, ys, ones], dim=-1)  # (G, G, 3)
    src_h = torch.einsum("ij,hwj->hwi", H_inv_t, dst_h)
    w = src_h[..., 2:3]
    valid_w = w.abs() > 1e-6
    safe_w = torch.where(valid_w, w, torch.ones_like(w))
    src_xy = src_h[..., :2] / safe_w
    # Convert [0, G-1] cell centres to [-1, 1] for align_corners=True
    scale = max(float(G - 1), 1.0)
    grid = (2.0 * src_xy / scale - 1.0).unsqueeze(0)  # (1, G, G, 2)
    grid = torch.where(valid_w.unsqueeze(0), grid, torch.full_like(grid, 2.0))

    sp_nchw = sp.permute(0, 3, 1, 2).float()
    warped = F.grid_sample(sp_nchw, grid.expand(B, -1, -1, -1), mode="bilinear", padding_mode="zeros", align_corners=True)
    ones_m = torch.ones((1, 1, G, G), device=dev, dtype=torch.float32)
    validity = F.grid_sample(ones_m, grid, mode="bilinear", padding_mode="zeros", align_corners=True)[0, 0]
    border = validity < 0.99

    warped_bhwd = warped.permute(0, 2, 3, 1)
    warped_bhwd = norm_cells_fn(warped_bhwd.reshape(B, G * G, D)).reshape(B, G, G, D).to(sp.dtype)
    fill_b = fill_vec.view(1, 1, 1, D).to(sp.dtype)
    warped_bhwd = torch.where(border.view(1, G, G, 1), fill_b, warped_bhwd)
    return warped_bhwd, border


def _shift_spatial_grid(sp: torch.Tensor, dy: int, dx: int, fill_vec: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Shift (B, G, G, D) spatial canvas by integer patch shift (dy, dx).

    Matches expect.py sign convention: content_now[y, x] == content_prev[y - dy, x - dx].
    Returns (shifted (B, G, G, D), exposed_border (G, G) bool).
    """
    B, G, _, D = sp.shape
    out = fill_vec.view(1, 1, 1, D).to(sp.dtype).expand(B, G, G, D).clone()
    border = torch.ones((G, G), dtype=torch.bool, device=sp.device)
    if abs(dy) >= G or abs(dx) >= G:
        return out, border

    dst_y0, dst_y1 = max(dy, 0), G + min(dy, 0)
    src_y0, src_y1 = max(-dy, 0), G + min(-dy, 0)
    dst_x0, dst_x1 = max(dx, 0), G + min(dx, 0)
    src_x0, src_x1 = max(-dx, 0), G + min(-dx, 0)

    out[:, dst_y0:dst_y1, dst_x0:dst_x1, :] = sp[:, src_y0:src_y1, src_x0:src_x1, :]
    border[dst_y0:dst_y1, dst_x0:dst_x1] = False
    return out, border


@torch.no_grad()
def warp_and_gate_canvas(
    canvas: torch.Tensor | None,
    model_m,
    g_t: tuple[int, int] = (0, 0),
    surprise_mask: torch.Tensor | None = None,
    vacated_trail: torch.Tensor | None = None,
    surprise_e: torch.Tensor | None = None,
    is_cut: bool = False,
    pad_info: PadInfo | None = None,
    mode: str = "full",
    soft_tau: float = 0.25,
    smooth_k: int = 3,
    pan_thr: int = 2,
    srp_frac_thr: float = 0.20,
    srp_frac: float = 0.0,
    adaptive_base: str = "full",
    homog_matrix: np.ndarray | torch.Tensor | None = None,
    rand_reset_p: float = 0.65,
    rand_reset_rng: np.random.Generator | None = None,
    periodic_k: int = 2,
    frame_idx: int = 0,
    reset_frames: set[int] | None = None,
    trigger_log: dict[str, int] | None = None,
) -> torch.Tensor | None:
    """Apply MC-Canvas warp & selective reset before the next aViT glimpse.

    Modes (for clean ablations):
      - "carry":                 leave canvas completely untouched
      - "reset":                 full reset to model_m.start(B)
      - "warp_only":             integer camera shift g_t + exposed border reset (registers kept)
      - "surprise_only":         no shift, reset surprise_mask cells to c0_cell (registers kept)
      - "warp_surprise":         shift g_t + reset exposed border + surprise_mask (registers kept)
      - "full":                  shift g_t + reset exposed border + surprise_mask + vacated_trail (registers kept)
      - "soft":                  shift g_t + soft alpha blend by clip(e / soft_tau, 0, 1) + vacated_trail, RMS-rescaled
      - "soft_smooth":           same as "soft" plus smooth_k x smooth_k avg-pool feathering before blending
      - "adaptive":              full reset if cut or |dy|+|dx| >= pan_thr or srp_frac >= srp_frac_thr, else adaptive_base
      - "random_reset":          cut-aware stochastic control: cut forces reset; else full reset with Bernoulli(rand_reset_p)
      - "periodic_reset":        cut-aware periodic control: cut forces reset; else full reset when frame_idx % periodic_k == 0
      - "random_reset_uncond":   unconditional stochastic control (bypasses cut override): full reset with Bernoulli(rand_reset_p), else adaptive_base(is_cut=False)
      - "periodic_reset_uncond": unconditional periodic control (bypasses cut override): full reset when frame_idx % periodic_k == 0, else adaptive_base(is_cut=False)
      - "trace_reset_uncond":    diagnostic exact-count control (bypasses cut override): full reset iff frame_idx in reset_frames, else adaptive_base(is_cut=False)
      - "trace_reset_cond":      diagnostic exact-count cut-conditioned control: cut forces reset; else full reset iff frame_idx in reset_frames
      - "homography":            bilinear homography warp + border/surprise/vacated_trail resets (falls back to g_t if None)
      - "homography_only":       bilinear homography warp + border reset only (falls back to g_t if None)
    """
    if canvas is None or mode == "carry":
        return canvas

    B = canvas.shape[0]
    # Unconditional controls MUST run BEFORE the cut override so cuts do not raise realized reset rate.
    if mode in ("random_reset_uncond", "periodic_reset_uncond", "trace_reset_uncond"):
        if mode == "random_reset_uncond":
            p_val = float(rand_reset_rng.random()) if rand_reset_rng is not None else float(np.random.random())
            do_reset = p_val < rand_reset_p
        elif mode == "periodic_reset_uncond":
            do_reset = (periodic_k > 0) and (frame_idx % periodic_k == 0)
        else:
            do_reset = (reset_frames is not None) and (frame_idx in reset_frames)
        if do_reset:
            if trigger_log is not None:
                trigger_log["full"] = trigger_log.get("full", 0) + 1
                if is_cut:
                    trigger_log["overlap_cut"] = trigger_log.get("overlap_cut", 0) + 1
            return model_m.start(B)
        if trigger_log is not None:
            trigger_log["partial"] = trigger_log.get("partial", 0) + 1
            if is_cut:
                trigger_log["bypassed_cut"] = trigger_log.get("bypassed_cut", 0) + 1
        return warp_and_gate_canvas(
            canvas, model_m, g_t=g_t, surprise_mask=surprise_mask, vacated_trail=vacated_trail,
            surprise_e=surprise_e, is_cut=False, pad_info=pad_info,
            mode=adaptive_base, soft_tau=soft_tau, smooth_k=smooth_k,
        )

    if mode == "reset" or is_cut:
        if trigger_log is not None:
            trigger_log["cut" if (is_cut and mode != "reset") else "full"] = trigger_log.get("cut" if (is_cut and mode != "reset") else "full", 0) + 1
        return model_m.start(B)

    if mode == "trace_reset_cond":
        if reset_frames is not None and frame_idx in reset_frames:
            if trigger_log is not None:
                trigger_log["full"] = trigger_log.get("full", 0) + 1
            return model_m.start(B)
        if trigger_log is not None:
            trigger_log["partial"] = trigger_log.get("partial", 0) + 1
        return warp_and_gate_canvas(
            canvas, model_m, g_t=g_t, surprise_mask=surprise_mask, vacated_trail=vacated_trail,
            surprise_e=surprise_e, is_cut=False, pad_info=pad_info,
            mode=adaptive_base, soft_tau=soft_tau, smooth_k=smooth_k,
        )

    if mode == "adaptive":
        pan_hit = (abs(int(g_t[0])) + abs(int(g_t[1])) >= pan_thr)
        srp_hit = (srp_frac >= srp_frac_thr)
        if pan_hit or srp_hit:
            if trigger_log is not None:
                key = "both" if (pan_hit and srp_hit) else ("pan" if pan_hit else "srp")
                trigger_log[key] = trigger_log.get(key, 0) + 1
                trigger_log["full"] = trigger_log.get("full", 0) + 1
            return model_m.start(B)
        if trigger_log is not None:
            trigger_log["partial"] = trigger_log.get("partial", 0) + 1
        return warp_and_gate_canvas(
            canvas, model_m, g_t=g_t, surprise_mask=surprise_mask, vacated_trail=vacated_trail,
            surprise_e=surprise_e, is_cut=is_cut, pad_info=pad_info,
            mode=adaptive_base, soft_tau=soft_tau, smooth_k=smooth_k,
        )

    if mode == "random_reset":
        p_val = float(rand_reset_rng.random()) if rand_reset_rng is not None else float(np.random.random())
        if p_val < rand_reset_p:
            if trigger_log is not None:
                trigger_log["full"] = trigger_log.get("full", 0) + 1
            return model_m.start(B)
        if trigger_log is not None:
            trigger_log["partial"] = trigger_log.get("partial", 0) + 1
        return warp_and_gate_canvas(
            canvas, model_m, g_t=g_t, surprise_mask=surprise_mask, vacated_trail=vacated_trail,
            surprise_e=surprise_e, is_cut=is_cut, pad_info=pad_info,
            mode=adaptive_base, soft_tau=soft_tau, smooth_k=smooth_k,
        )

    if mode == "periodic_reset":
        if periodic_k > 0 and (frame_idx % periodic_k == 0):
            if trigger_log is not None:
                trigger_log["full"] = trigger_log.get("full", 0) + 1
            return model_m.start(B)
        if trigger_log is not None:
            trigger_log["partial"] = trigger_log.get("partial", 0) + 1
        return warp_and_gate_canvas(
            canvas, model_m, g_t=g_t, surprise_mask=surprise_mask, vacated_trail=vacated_trail,
            surprise_e=surprise_e, is_cut=is_cut, pad_info=pad_info,
            mode=adaptive_base, soft_tau=soft_tau, smooth_k=smooth_k,
        )

    npre = int(model_m.npre)
    G = int(model_m.c.grid)
    D = canvas.shape[-1]
    dev = canvas.device

    # Normalized learned initial cell vector (preserves RMS = rho_c = 1.0)
    c0_cell = model_m.norm_cells(model_m.c0_cell.to(dev)).to(canvas.dtype).view(D)

    regs = canvas[:, :npre, :]
    sp = canvas[:, npre:, :].reshape(B, G, G, D)

    if mode in ("homography", "homography_only") and homog_matrix is not None:
        sp_w, border = _warp_spatial_homography(sp, homog_matrix, c0_cell, model_m.norm_cells)
    else:
        dy, dx = (0, 0) if mode == "surprise_only" else (int(g_t[0]), int(g_t[1]))
        sp_w, border = _shift_spatial_grid(sp, dy, dx, c0_cell)

    def _to_canvas_bool(m: torch.Tensor | None) -> torch.Tensor | None:
        if m is None:
            return None
        mt = m.to(dev).bool()
        if mt.shape == (G, G):
            return mt
        assert pad_info is not None, f"grid {tuple(mt.shape)} != ({G}, {G}) requires pad_info"
        return embed_active_grid(mt, pad_info, fill_value=False)

    srp_c = _to_canvas_bool(surprise_mask)
    trl_c = _to_canvas_bool(vacated_trail)

    if mode in ("soft", "soft_smooth"):
        assert surprise_e is not None, f"{mode} mode requires surprise_e"
        et = surprise_e.to(dev).float()
        if et.shape != (G, G):
            assert pad_info is not None
            et = embed_active_grid(et, pad_info, fill_value=0.0)
        alpha = (et / max(1e-6, soft_tau)).clamp(0.0, 1.0)
        alpha = torch.where(border, torch.ones_like(alpha), alpha)
        if trl_c is not None:
            alpha = torch.where(trl_c, torch.ones_like(alpha), alpha)
        if mode == "soft_smooth" and smooth_k >= 3:
            pad_k = smooth_k // 2
            alpha = F.avg_pool2d(alpha[None, None], smooth_k, stride=1, padding=pad_k)[0, 0].clamp(0.0, 1.0)
            alpha = torch.where(border, torch.ones_like(alpha), alpha)
        a = alpha.view(1, G, G, 1).to(sp_w.dtype)
        sp_out = (1.0 - a) * sp_w + a * c0_cell.view(1, 1, 1, D)
        sp_out = model_m.norm_cells(sp_out.reshape(B, G * G, D)).reshape(B, G, G, D)
        return torch.cat([regs, sp_out.reshape(B, G * G, D)], dim=1)

    reset_mask = torch.zeros((G, G), dtype=torch.bool, device=dev)
    if mode in ("warp_only", "warp_surprise", "full", "homography", "homography_only"):
        reset_mask |= border
    if mode in ("surprise_only", "warp_surprise", "full", "homography") and srp_c is not None:
        reset_mask |= srp_c
    if mode in ("full", "homography") and trl_c is not None:
        reset_mask |= trl_c

    if bool(reset_mask.any()):
        rm = reset_mask.view(1, G, G, 1)
        sp_w = torch.where(rm, c0_cell.view(1, 1, 1, D), sp_w)

    return torch.cat([regs, sp_w.reshape(B, G * G, D)], dim=1)
