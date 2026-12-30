"""Aspect-preserving letterboxing and square-crop helpers for aViT canvases."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class PadInfo:
    """Geometry mapping between original (orig_h, orig_w) frame and (scene_side, scene_side) canvas."""
    orig_h: int
    orig_w: int
    scene_side: int
    active_h: int       # resized content height (<= scene_side)
    active_w: int       # resized content width  (<= scene_side)
    top: int            # top padding in px (multiple of 16)
    left: int           # left padding in px (multiple of 16)
    cell_px: int = 16
    mode: str = "letterbox"   # "letterbox" or "square_crop"
    # For square_crop, (crop_y0, crop_x0, crop_side) records the square taken from original frame
    crop_y0: int = 0
    crop_x0: int = 0
    crop_side: int = 0

    @property
    def grid_side(self) -> int:
        return self.scene_side // self.cell_px

    @property
    def gh0(self) -> int:
        return self.top // self.cell_px

    @property
    def gw0(self) -> int:
        return self.left // self.cell_px

    @property
    def gh(self) -> int:
        return self.active_h // self.cell_px

    @property
    def gw(self) -> int:
        return self.active_w // self.cell_px

    @property
    def active_mask(self) -> np.ndarray:
        """(G, G) bool mask of canvas cells that contain real image pixels."""
        G = self.grid_side
        m = np.zeros((G, G), dtype=bool)
        m[self.gh0:self.gh0 + self.gh, self.gw0:self.gw0 + self.gw] = True
        return m


def _to_chw_uint8(img: np.ndarray | torch.Tensor) -> torch.Tensor:
    if isinstance(img, np.ndarray):
        t = torch.from_numpy(img if img.flags.writeable else img.copy())
    else:
        t = img
    if t.ndim == 3 and t.shape[-1] == 3 and t.shape[0] != 3:
        t = t.permute(2, 0, 1)
    assert t.ndim == 3 and t.shape[0] == 3, f"expected (3, H, W) or (H, W, 3), got {tuple(t.shape)}"
    return t.to(torch.uint8).contiguous()


def letterbox_frame(img: np.ndarray | torch.Tensor, target_side: int = 720, cell_px: int = 16) -> tuple[torch.Tensor, PadInfo]:
    """Scale proportionally so max(H, W) fits target_side with multiple-of-16 inner size, zero-padded to square."""
    assert target_side % cell_px == 0
    x = _to_chw_uint8(img)
    _, H, W = x.shape
    scale = target_side / float(max(H, W))
    ah = max(cell_px, min(target_side, int(round((H * scale) / cell_px)) * cell_px))
    aw = max(cell_px, min(target_side, int(round((W * scale) / cell_px)) * cell_px))
    # Ensure padding starts on a 16 px cell boundary so active grid slices cleanly
    top_cells = (target_side // cell_px - ah // cell_px) // 2
    left_cells = (target_side // cell_px - aw // cell_px) // 2
    top = top_cells * cell_px
    left = left_cells * cell_px

    if (ah, aw) != (H, W):
        mode = "area" if ah * aw < H * W else "bicubic"
        xf = x.unsqueeze(0).float()
        if mode == "bicubic":
            xf = F.interpolate(xf, size=(ah, aw), mode="bicubic", align_corners=False)
        else:
            xf = F.interpolate(xf, size=(ah, aw), mode="area")
        xr = xf.round().clamp(0, 255).to(torch.uint8)[0]
    else:
        xr = x

    out = torch.zeros((3, target_side, target_side), dtype=torch.uint8, device=x.device)
    out[:, top:top + ah, left:left + aw] = xr
    info = PadInfo(
        orig_h=H, orig_w=W, scene_side=target_side,
        active_h=ah, active_w=aw, top=top, left=left,
        cell_px=cell_px, mode="letterbox",
    )
    return out, info


def square_crop_frame(img: np.ndarray | torch.Tensor, target_side: int = 512, cell_px: int = 16) -> tuple[torch.Tensor, PadInfo]:
    """Centre square crop resized to (target_side, target_side), matching aViT's scene_from_image."""
    x = _to_chw_uint8(img)
    _, H, W = x.shape
    side = min(H, W)
    y0 = (H - side) // 2
    x0 = (W - side) // 2
    crop = x[:, y0:y0 + side, x0:x0 + side]
    if side != target_side:
        mode = "area" if target_side < side else "bicubic"
        xf = crop.unsqueeze(0).float()
        xf = F.interpolate(xf, size=(target_side, target_side), mode=mode, **({} if mode == "area" else {"align_corners": False}))
        out = xf.round().clamp(0, 255).to(torch.uint8)[0]
    else:
        out = crop.contiguous()
    info = PadInfo(
        orig_h=H, orig_w=W, scene_side=target_side,
        active_h=target_side, active_w=target_side, top=0, left=0,
        cell_px=cell_px, mode="square_crop",
        crop_y0=y0, crop_x0=x0, crop_side=side,
    )
    return out, info


def letterbox_mask(mask: np.ndarray | torch.Tensor, info: PadInfo) -> torch.Tensor:
    """Nearest-resize an integer (H, W) label mask into (scene_side, scene_side) int64 tensor."""
    m = torch.from_numpy(mask) if isinstance(mask, np.ndarray) else mask
    assert m.ndim == 2
    m = m.long()
    if info.mode == "square_crop":
        crop = m[info.crop_y0:info.crop_y0 + info.crop_side, info.crop_x0:info.crop_x0 + info.crop_side]
        return F.interpolate(crop[None, None].float(), size=(info.scene_side, info.scene_side), mode="nearest")[0, 0].long()
    mr = F.interpolate(m[None, None].float(), size=(info.active_h, info.active_w), mode="nearest")[0, 0].long()
    out = torch.zeros((info.scene_side, info.scene_side), dtype=torch.long, device=m.device)
    out[info.top:info.top + info.active_h, info.left:info.left + info.active_w] = mr
    return out


def unletterbox_mask(mask_ss: np.ndarray | torch.Tensor, info: PadInfo) -> torch.Tensor:
    """Map a (scene_side, scene_side) integer mask back to (orig_h, orig_w)."""
    m = torch.from_numpy(mask_ss) if isinstance(mask_ss, np.ndarray) else mask_ss
    assert m.ndim == 2
    if info.mode == "square_crop":
        out = torch.zeros((info.orig_h, info.orig_w), dtype=torch.long, device=m.device)
        resized = F.interpolate(m[None, None].float(), size=(info.crop_side, info.crop_side), mode="nearest")[0, 0].long()
        out[info.crop_y0:info.crop_y0 + info.crop_side, info.crop_x0:info.crop_x0 + info.crop_side] = resized
        return out
    inner = m[info.top:info.top + info.active_h, info.left:info.left + info.active_w]
    return F.interpolate(inner[None, None].float(), size=(info.orig_h, info.orig_w), mode="nearest")[0, 0].long()


def slice_active_grid(feat: torch.Tensor, info: PadInfo) -> torch.Tensor:
    """Slice (..., G, G, D) feature map down to the active (..., gh, gw, D) grid."""
    return feat[..., info.gh0:info.gh0 + info.gh, info.gw0:info.gw0 + info.gw, :]


def embed_active_grid(active_grid: torch.Tensor, info: PadInfo, fill_value: float = 0.0) -> torch.Tensor:
    """Embed (gh, gw, ...) active-grid tensor into full (G, G, ...) canvas grid."""
    G = info.grid_side
    shape = (G, G) + tuple(active_grid.shape[2:])
    out = torch.full(shape, fill_value, dtype=active_grid.dtype, device=active_grid.device)
    out[info.gh0:info.gh0 + info.gh, info.gw0:info.gw0 + info.gw] = active_grid
    return out
