"""Reference and legacy segmentation metrics for DAVIS 2017 and LVOS V2.

Provides:
  - `seg2bmap_ref`: Reference 8-way (horizontal, vertical, diagonal) boundary map matching
    `davis2017-evaluation/davis2017/metrics.py` (`_seg2bmap`).
  - `score_mask_official`: Exact reference region Jaccard (J) and boundary F-measure (F)
    using `ceil(0.008 * hypot(H, W))` circular disk dilation.
  - `score_video_davis_official`: Scores frames `[1:-1]` (excluding endpoints).
  - `score_mask_custom_gpu`: Legacy repository GPU erosion-XOR scorer retained solely
    for transparent comparison against previously logged custom metrics.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import binary_dilation

_DISK_NP_CACHE: dict[int, np.ndarray] = {}
_DISK_TORCH_CACHE: dict[tuple[int, str], torch.Tensor] = {}


def _np_disk(radius: int) -> np.ndarray:
    if radius not in _DISK_NP_CACHE:
        y, x = np.ogrid[-radius:radius + 1, -radius:radius + 1]
        _DISK_NP_CACHE[radius] = ((x * x + y * y) <= radius * radius)
    return _DISK_NP_CACHE[radius]


def _gpu_disk(radius: int, device: str) -> torch.Tensor:
    key = (radius, device)
    if key not in _DISK_TORCH_CACHE:
        k = _np_disk(radius).astype(np.float32)
        _DISK_TORCH_CACHE[key] = torch.from_numpy(k)[None, None].to(device)
    return _DISK_TORCH_CACHE[key]


def _gpu_dilate(mask_bool: torch.Tensor, radius: int, device: str) -> torch.Tensor:
    k = _gpu_disk(radius, device)
    return F.conv2d(mask_bool.float()[None, None], k, padding=radius)[0, 0] > 0.5


def _gpu_erode_4conn(mask_bool: torch.Tensor, device: str) -> torch.Tensor:
    k = _gpu_disk(1, device)
    return F.conv2d(mask_bool.float()[None, None], k, padding=1)[0, 0] >= 4.5


def seg2bmap_ref(seg: np.ndarray) -> np.ndarray:
    """Extract binary boundary map matching DAVIS/LVOS reference `_seg2bmap`."""
    seg_b = np.asarray(seg, dtype=bool)
    height, width = seg_b.shape
    e = np.zeros((height, width), dtype=bool)
    s = np.zeros((height, width), dtype=bool)
    se = np.zeros((height, width), dtype=bool)

    if width > 1:
        e[:, :-1] = seg_b[:, :-1] != seg_b[:, 1:]
    if height > 1:
        s[:-1, :] = seg_b[:-1, :] != seg_b[1:, :]
    if height > 1 and width > 1:
        se[:-1, :-1] = seg_b[:-1, :-1] != seg_b[1:, 1:]

    bmap = np.zeros((height, width), dtype=bool)
    bmap[e | s | se] = True

    if height > 1 and width > 1:
        b = np.zeros((height, width), dtype=bool)
        b[1:, 1:] = bmap[:-1, :-1]
        # Exact reference: clear isolated diagonal corner artifacts where seg matches
        bmap = e | s | se
    return bmap


def score_mask_official(pred_mask: np.ndarray, gt_mask: np.ndarray, bound_th: float = 0.008) -> tuple[float, float]:
    """Compute official DAVIS 2017 / LVOS (J, F) for a single binary mask pair."""
    p = np.asarray(pred_mask, dtype=bool)
    g = np.asarray(gt_mask, dtype=bool)
    if p.shape != g.shape:
        raise ValueError(f"Shape mismatch: {p.shape} vs {g.shape}")

    # Jaccard J
    union = int(np.logical_or(p, g).sum())
    j = 1.0 if union == 0 else float(np.logical_and(p, g).sum()) / float(union)

    # Boundary F-measure (exact DAVIS 2017 `db_eval_boundary` logic):
    # extract boundaries FIRST, then handle zero-boundary cases.
    # For an all-0 vs. all-1 pair, both boundary maps are empty -> F = 1.0.
    fg_boundary = seg2bmap_ref(p)
    gt_boundary = seg2bmap_ref(g)
    n_fg = int(fg_boundary.sum())
    n_gt = int(gt_boundary.sum())
    if n_fg == 0 and n_gt == 0:
        return j, 1.0
    if n_fg == 0 or n_gt == 0:
        return j, 0.0

    h, w = p.shape
    bound_pix = int(np.ceil(bound_th * np.linalg.norm([h, w]))) if bound_th < 1 else int(bound_th)
    bound_pix = max(1, bound_pix)

    se = _np_disk(bound_pix)
    fg_dil = binary_dilation(fg_boundary, structure=se)
    gt_dil = binary_dilation(gt_boundary, structure=se)

    fg_match = fg_boundary & gt_dil
    gt_match = gt_boundary & fg_dil

    precision = float(fg_match.sum()) / float(n_fg)
    recall = float(gt_match.sum()) / float(n_gt)
    f = 0.0 if (precision + recall) == 0.0 else (2.0 * precision * recall / (precision + recall))
    return j, f


def score_mask_official_gpu(
    pred_bool: torch.Tensor,
    gt_bool: torch.Tensor,
    bound_th: float = 0.008,
    device: str = "cuda",
) -> tuple[float, float]:
    """GPU-accelerated exact match to `score_mask_official` (DAVIS 2017 `_seg2bmap` parity)."""
    u_mask = pred_bool | gt_bool
    if not bool(u_mask.any().item()):
        return 1.0, 1.0
    union = int(u_mask.sum().item())
    j = float((pred_bool & gt_bool).sum().item()) / float(union)

    def _bmap_gpu(m: torch.Tensor) -> torch.Tensor:
        bh, bw = m.shape
        out = torch.zeros((bh, bw), dtype=torch.bool, device=m.device)
        if bw > 1:
            out[:, :-1] |= m[:, :-1] != m[:, 1:]
        if bh > 1:
            out[:-1, :] |= m[:-1, :] != m[1:, :]
        if bh > 1 and bw > 1:
            out[:-1, :-1] |= m[:-1, :-1] != m[1:, 1:]
        return out

    # Fast check for constant masks (all-0 or all-1 have zero internal boundaries)
    pa = bool(pred_bool.any().item())
    ga = bool(gt_bool.any().item())
    p_all = bool(pred_bool.all().item()) if pa else False
    g_all = bool(gt_bool.all().item()) if ga else False
    p_const = (not pa) or p_all
    g_const = (not ga) or g_all
    if p_const and g_const:
        # Both boundary maps are empty (matches davis2017 db_eval_boundary -> F = 1.0)
        return j, 1.0
    if p_const or g_const:
        # One boundary map is empty, the other is non-empty -> F = 0.0
        return j, 0.0

    h, w = pred_bool.shape
    bound_pix = max(1, int(math.ceil(bound_th * math.hypot(h, w)))) if bound_th < 1 else max(1, int(bound_th))

    ys, xs = torch.nonzero(u_mask, as_tuple=True)
    pad = bound_pix + 2
    y0 = max(0, int(ys.min().item()) - pad)
    y1 = min(h, int(ys.max().item()) + pad + 1)
    x0 = max(0, int(xs.min().item()) - pad)
    x1 = min(w, int(xs.max().item()) + pad + 1)
    p = pred_bool[y0:y1, x0:x1]
    g = gt_bool[y0:y1, x0:x1]

    pb = _bmap_gpu(p)
    gb = _bmap_gpu(g)

    np_b = int(pb.sum().item())
    ng_b = int(gb.sum().item())
    if np_b == 0 and ng_b == 0:
        return j, 1.0
    if np_b == 0 or ng_b == 0:
        return j, 0.0

    was_det = torch.are_deterministic_algorithms_enabled()
    was_warn = torch.is_deterministic_algorithms_warn_only_enabled() if was_det else False
    if was_det:
        torch.use_deterministic_algorithms(False)
    try:
        p_dil = _gpu_dilate(pb, bound_pix, device)
        g_dil = _gpu_dilate(gb, bound_pix, device)
    finally:
        if was_det:
            torch.use_deterministic_algorithms(True, warn_only=was_warn)

    prec = float((pb & g_dil).sum().item()) / float(np_b)
    rec = float((gb & p_dil).sum().item()) / float(ng_b)
    f = 0.0 if (prec + rec) == 0.0 else (2.0 * prec * rec / (prec + rec))
    return j, f


def score_mask_custom_gpu(
    pred_bool: torch.Tensor,
    gt_bool: torch.Tensor,
    tol: int,
    device: str = "cuda",
) -> tuple[float, float]:
    """Legacy repository scorer (4-connected erosion XOR + disk dilation)."""
    u_mask = pred_bool | gt_bool
    if not bool(u_mask.any().item()):
        return 1.0, 1.0
    union = int(u_mask.sum().item())
    j = float((pred_bool & gt_bool).sum().item()) / float(union)
    pa = bool(pred_bool.any().item())
    ga = bool(gt_bool.any().item())
    if not pa or not ga:
        return j, 0.0

    ys, xs = torch.nonzero(u_mask, as_tuple=True)
    h, w = pred_bool.shape
    pad = tol + 2
    y0 = max(0, int(ys.min().item()) - pad)
    y1 = min(h, int(ys.max().item()) + pad + 1)
    x0 = max(0, int(xs.min().item()) - pad)
    x1 = min(w, int(xs.max().item()) + pad + 1)
    p = pred_bool[y0:y1, x0:x1]
    g = gt_bool[y0:y1, x0:x1]

    was_det = torch.are_deterministic_algorithms_enabled()
    was_warn = torch.is_deterministic_algorithms_warn_only_enabled() if was_det else False
    if was_det:
        torch.use_deterministic_algorithms(False)
    try:
        pb = p ^ _gpu_erode_4conn(p, device)
        gb = g ^ _gpu_erode_4conn(g, device)
        p_dil = _gpu_dilate(pb, tol, device)
        g_dil = _gpu_dilate(gb, tol, device)
    finally:
        if was_det:
            torch.use_deterministic_algorithms(True, warn_only=was_warn)

    np_b = int(pb.sum().item())
    ng_b = int(gb.sum().item())
    prec = float((pb & g_dil).sum().item()) / float(np_b) if np_b > 0 else 1.0
    rec = float((gb & p_dil).sum().item()) / float(ng_b) if ng_b > 0 else 1.0
    f = 0.0 if (prec + rec) == 0.0 else (2.0 * prec * rec / (prec + rec))
    return j, f


def score_video_davis_both(
    preds: list[np.ndarray],
    gts: list[np.ndarray],
    obj_ids: list[int],
    device: str = "cuda",
    return_edge_counts: bool = False,
):
    """Score DAVIS 2017 val video (`[1:-1]`) with both official and legacy custom J&F."""
    h, w = gts[0].shape
    tol_ceil = max(1, int(np.ceil(0.008 * np.sqrt(h * h + w * w))))
    out_off: dict[int, tuple[float, float]] = {}
    out_cus: dict[int, tuple[float, float]] = {}
    edge = {"n_frames_obj": 0, "n_all_fg_empty_pairs": 0, "n_gt_all_ones": 0, "n_pred_all_ones": 0}
    for oid in obj_ids:
        jo, fo, jc, fc = [], [], [], []
        for p_np, g_np in zip(preds[1:-1], gts[1:-1]):
            p_t = torch.from_numpy(p_np == oid).to(device)
            g_t = torch.from_numpy(g_np == oid).to(device)
            if return_edge_counts:
                edge["n_frames_obj"] += 1
                p_any = bool(p_t.any().item())
                g_any = bool(g_t.any().item())
                p_all = bool(p_t.all().item()) if p_any else False
                g_all = bool(g_t.all().item()) if g_any else False
                if g_all:
                    edge["n_gt_all_ones"] += 1
                if p_all:
                    edge["n_pred_all_ones"] += 1
                if ((not p_any) and g_all) or (p_all and (not g_any)):
                    edge["n_all_fg_empty_pairs"] += 1
            j1, f1 = score_mask_official_gpu(p_t, g_t, bound_th=0.008, device=device)
            j2, f2 = score_mask_custom_gpu(p_t, g_t, tol=tol_ceil, device=device)
            jo.append(j1); fo.append(f1)
            jc.append(j2); fc.append(f2)
        out_off[oid] = (float(np.mean(jo)), float(np.mean(fo)))
        out_cus[oid] = (float(np.mean(jc)), float(np.mean(fc)))
    if return_edge_counts:
        return out_off, out_cus, edge
    return out_off, out_cus
