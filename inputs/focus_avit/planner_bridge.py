"""Training-free RGB spatiotemporal Focus Planner.

Vectorized & cached implementation (~4.3-5.3 ms/frame on L4, ~15.6 ms median on CPU):
- 4x4-pooled RGB pixel features (pix, 48-D per 16x16 patch)
- Global integer camera shift g_t within r_cam=4 patches (content_now[y, x] == content_prev[y-dy, x-dx])
- Expectation (High tier): union of velocity-shifted & block-matched (r_obj=8) masks, grown by margin
- Camera-compensated surprise S_t with variance floor sigma=0.05 (+1e-5 stabilizer) & 9-offset tol=1 (±4px), e >= thr
- Speed-scaled rings (max of centroid speed and block-match displacement) & lost-object expanding search (Mid tier)
- Scene-cut / global surprise flag when strictly >50% of out-of-focus patches fire
- Vacated foreground trail (shift(prev_fg_mask, g_t) & ~high_exp_mask) for MC-Canvas reset
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class PlannerConfig:
    r_cam: int = 4
    r_obj: int = 8
    sigma: float = 0.05
    tol: int = 1                  # offsets in {-tol..tol} of 4-px steps (9 offsets at tol=1)
    thr: float = 0.06
    global_frac: float = 0.5
    margin: int = 1               # dilation patches on expectation core
    theta: float = 0.01           # patch coverage threshold for object masks
    ring: bool = True
    search: bool = True
    motion: bool = True
    reloc: bool = True
    rr_refresh_period: int = 0    # optional round-robin background refresh stripes (open-loop)


@dataclass
class PlanOutput:
    tier_map: torch.Tensor        # (Gh, Gw) int64: 0=Low, 1=Mid, 2=High
    sub_priority: torch.Tensor    # (Gh, Gw) int64: 0=Low, 1=Mid-srp, 2=Mid-ring/search, 3=High-srp, 4=High-exp
    g_t: tuple[int, int]          # (dy, dx) in patches: content_now[y,x] ~= content_prev[y-dy,x-dx]
    surprise_mask: torch.Tensor   # (Gh, Gw) bool: fired surprise or border
    surprise_e: torch.Tensor      # (Gh, Gw) float32: mismatch score in [0, ~2]
    vacated_trail: torch.Tensor   # (Gh, Gw) bool: prev foreground patches no longer in expectation
    is_cut: bool
    is_fallback: bool
    is_first: bool
    fixation_xy: tuple[int, int]  # (x, y) in scene px (centroid of High tier or image center)
    objects_tracked: int = 0
    srp_frac: float = 0.0         # fraction of out-of-focus patches firing surprise


_DISPS_CACHE: dict[tuple[int, torch.device], torch.Tensor] = {}
_CAM_CACHE: dict[tuple[int, int, int, torch.device], tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
_GRID_CACHE: dict[tuple[int, int, torch.device], tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def _unit_pix(f: torch.Tensor) -> torch.Tensor:
    """(h, w, D) -> frame-centred, layer-normalised, unit-length float32 (matches surprise.unit)."""
    f = f.float()
    f = f - f.reshape(-1, f.shape[-1]).mean(0)
    return F.normalize(F.layer_norm(f, (f.shape[-1],)), dim=-1)


def _pooled_rgb_01(scene_chw_uint8: torch.Tensor) -> torch.Tensor:
    """(3, H, W) uint8 -> RGB in [0, 1] average-pooled over 4x4 px blocks (3, H/4, W/4)."""
    x = scene_chw_uint8.float() * (1.0 / 255.0)
    return F.avg_pool2d(x.unsqueeze(0), 4)[0]


def _patch_grid(P: torch.Tensor, oy: int, ox: int, gh: int, gw: int, pad: int) -> torch.Tensor:
    Pp = F.pad(P.unsqueeze(0), (pad,) * 4, mode="replicate")[0] if pad else P
    Q = Pp[:, pad + oy:pad + oy + 4 * gh, pad + ox:pad + ox + 4 * gw]
    return Q.reshape(3, gh, 4, gw, 4).permute(1, 3, 0, 2, 4).reshape(gh, gw, 48)


def _floor_norm(f: torch.Tensor, mu: torch.Tensor, sigma: float) -> torch.Tensor:
    f = f - mu
    f = f - f.mean(-1, keepdim=True)
    return f * torch.rsqrt(f.var(-1, unbiased=False, keepdim=True) + sigma ** 2 + 1e-5)


def _disps(r: int, device: torch.device) -> torch.Tensor:
    key = (r, device)
    out = _DISPS_CACHE.get(key)
    if out is None:
        d = [(dy, dx) for dy in range(-r, r + 1) for dx in range(-r, r + 1)]
        d.sort(key=lambda v: (v[0] ** 2 + v[1] ** 2, v))
        out = torch.tensor(d, device=device)
        _DISPS_CACHE[key] = out
    return out


def _get_grid_coords(gh: int, gw: int, device: torch.device):
    key = (gh, gw, device)
    out = _GRID_CACHE.get(key)
    if out is None:
        yy, xx = torch.meshgrid(torch.arange(gh, device=device), torch.arange(gw, device=device), indexing="ij")
        out = (yy, xx, yy.float(), xx.float())
        _GRID_CACHE[key] = out
    return out


def _get_cam_tables(gh: int, gw: int, r_cam: int, device: torch.device):
    key = (gh, gw, r_cam, device)
    out = _CAM_CACHE.get(key)
    if out is None:
        d = _disps(r_cam, device)
        yy, xx, _, _ = _get_grid_coords(gh, gw, device)
        p = torch.stack([yy.flatten(), xx.flatten()], 1)
        q = p[None] - d[:, None]
        ok = (q[..., 0] >= 0) & (q[..., 0] < gh) & (q[..., 1] >= 0) & (q[..., 1] < gw)
        qi = q[..., 0].clamp(0, gh - 1) * gw + q[..., 1].clamp(0, gw - 1)
        pi = torch.arange(gh * gw, device=device)[None].expand_as(qi)
        ok_f = ok.float()
        ok_sum = ok_f.sum(1).clamp_min(1.0)
        out = (d, pi, qi, ok_f, ok_sum)
        _CAM_CACHE[key] = out
    return out


def shift_bool(m: torch.Tensor, dy: int, dx: int) -> torch.Tensor:
    """out[y + dy, x + dx] = m[y, x] (matches expect.shift)."""
    out = torch.zeros_like(m)
    H, W = m.shape
    if abs(dy) >= H or abs(dx) >= W:
        return out
    out[max(dy, 0):H + min(dy, 0), max(dx, 0):W + min(dx, 0)] = m[
        max(-dy, 0):H + min(-dy, 0), max(-dx, 0):W + min(-dx, 0)
    ]
    return out


def grow_bool(m: torch.Tensor, r: int) -> torch.Tensor:
    if r <= 0:
        return m.clone()
    return F.max_pool2d(m.float()[None, None], 2 * r + 1, 1, r)[0, 0] > 0


def estimate_camera_shift(S: torch.Tensor, gh: int, gw: int, r_cam: int) -> tuple[int, int]:
    """S (N, N): S[p, q] = cos(f_now[p], f_prev[q]). Returns (dy, dx) s.t. now[p] ~= prev[p - g]."""
    d, pi, qi, ok_f, ok_sum = _get_cam_tables(gh, gw, r_cam, S.device)
    scores = (S[pi, qi] * ok_f).sum(1) / ok_sum
    best = int(torch.argmax(scores).item())
    return (int(d[best, 0].item()), int(d[best, 1].item()))


def block_match(S: torch.Tensor, M: torch.Tensor, gh: int, gw: int, r_obj: int) -> tuple[int, int]:
    """Displacement (dy, dx) maximizing mean S[q + d, q] over q in M (>=50% inside)."""
    dev = S.device
    q = torch.nonzero(M.flatten(), as_tuple=False).flatten()
    if q.numel() == 0:
        return (0, 0)
    qy, qx = q // gw, q % gw
    d = _disps(r_obj, dev)
    py, px = qy[None] + d[:, :1], qx[None] + d[:, 1:]
    ok = (py >= 0) & (py < gh) & (px >= 0) & (px < gw)
    pi = py.clamp(0, gh - 1) * gw + px.clamp(0, gw - 1)
    ok_sum = ok.sum(1)
    s = (S[pi, q[None].expand_as(pi)] * ok.float()).sum(1) / ok_sum.clamp_min(1).float()
    s = s.masked_fill(ok_sum * 2 < q.numel(), -math.inf)
    best = int(torch.argmax(s).item())
    return (int(d[best, 0].item()), int(d[best, 1].item()))


def floor_mismatch(Pn: torch.Tensor, Pp: torch.Tensor, gh: int, gw: int,
                   g: tuple[int, int], sigma: float, tol: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Batched mismatch over all (2*tol+1)^2 sub-patch offsets. Returns e (gh, gw) float32, border (gh, gw) bool."""
    dev = Pn.device
    fn = _patch_grid(Pn, 0, 0, gh, gw, 0)
    an = _floor_norm(fn, fn.reshape(-1, 48).mean(0), sigma)
    mu_p = _patch_grid(Pp, 0, 0, gh, gw, 0).reshape(-1, 48).mean(0)
    yy, xx, _, _ = _get_grid_coords(gh, gw, dev)
    py, px = yy - g[0], xx - g[1]
    border = (py < 0) | (py >= gh) | (px < 0) | (px >= gw)
    qy, qx = py.clamp(0, gh - 1), px.clamp(0, gw - 1)

    if tol == 0:
        bp = _floor_norm(_patch_grid(Pp, 0, 0, gh, gw, 0), mu_p, sigma)[qy, qx]
        best = ((an - bp) ** 2).sum(-1) * (1.0 / 96.0)
        return best.masked_fill(border, 1.0), border

    Pp_pad = F.pad(Pp.unsqueeze(0), (tol,) * 4, mode="replicate")[0]
    h4, w4 = 4 * gh, 4 * gw
    grids = [
        Pp_pad[:, tol + oy:tol + oy + h4, tol + ox:tol + ox + w4]
        for oy in range(-tol, tol + 1)
        for ox in range(-tol, tol + 1)
    ]
    K = len(grids)
    Q = torch.stack(grids, 0).reshape(K, 3, gh, 4, gw, 4).permute(0, 2, 4, 1, 3, 5).reshape(K, gh, gw, 48)
    bp_all = _floor_norm(Q, mu_p.view(1, 1, 1, 48), sigma)[:, qy, qx, :]
    err_all = ((an.unsqueeze(0) - bp_all) ** 2).sum(-1) * (1.0 / 96.0)
    best = err_all.min(dim=0).values
    return best.masked_fill(border, 1.0), border


class FocusPlanner:
    """Stateful per-video training-free planner returning tier maps, g_t, surprise, and vacated trail."""

    def __init__(self, cfg: PlannerConfig | None = None):
        self.cfg = cfg or PlannerConfig()
        self.reset()

    def reset(self) -> None:
        self.prev_feat: torch.Tensor | None = None
        self.prev_pool: torch.Tensor | None = None
        self.prev_fg_mask: torch.Tensor | None = None
        self.grid: tuple[int, int] | None = None
        self.ostate: dict[int, dict] = {}
        self.appeared_ids: set[int] = set()
        self.frame_idx: int = 0

    def _objects_from_masks(self, idx1: torch.Tensor, idx2: torch.Tensor | None, gh: int, gw: int):
        """Batched conversion of (H, W) predicted object-id masks at t-1, t-2 into per-object states."""
        cfg = self.cfg
        H, W = idx1.shape
        assert H == gh * 16 and W == gw * 16, f"mask shape {(H, W)} vs grid {(gh * 16, gw * 16)}"

        # Single sync to get present object IDs
        present = [int(v) for v in torch.unique(idx1).tolist() if v > 0]
        self.appeared_ids.update(present)
        ids = sorted(self.appeared_ids)
        if not ids:
            return [], False

        dev = idx1.device
        ids_t = torch.tensor(ids, dtype=idx1.dtype, device=dev).view(-1, 1, 1)
        m1_all = idx1.unsqueeze(0) == ids_t  # (O, H, W)
        O = len(ids)

        # Single batched pool2d + area sum + centroid coordinates
        m1_f = m1_all.float()
        fr_all = F.avg_pool2d(m1_f.unsqueeze(1), 16).squeeze(1)  # (O, gh, gw)
        areas_all = m1_f.sum(dim=(1, 2))                         # (O,)
        row_idx = torch.arange(H, device=dev, dtype=torch.float32)
        col_idx = torch.arange(W, device=dev, dtype=torch.float32)
        denom1 = areas_all.clamp_min(1.0)
        c1y_all = (((m1_f.sum(dim=2) * row_idx).sum(dim=1) / denom1) - 7.5) * (1.0 / 16.0)
        c1x_all = (((m1_f.sum(dim=1) * col_idx).sum(dim=1) / denom1) - 7.5) * (1.0 / 16.0)

        if idx2 is not None:
            m2_f = (idx2.unsqueeze(0) == ids_t).float()
            areas2 = m2_f.sum(dim=(1, 2))
            denom2 = areas2.clamp_min(1.0)
            c2y_all = (((m2_f.sum(dim=2) * row_idx).sum(dim=1) / denom2) - 7.5) * (1.0 / 16.0)
            c2x_all = (((m2_f.sum(dim=1) * col_idx).sum(dim=1) / denom2) - 7.5) * (1.0 / 16.0)
            pack = torch.stack([areas_all, c1y_all, c1x_all, areas2, c2y_all, c2x_all], dim=1).cpu().tolist()
        else:
            zeros = torch.zeros_like(areas_all)
            pack = torch.stack([areas_all, c1y_all, c1x_all, zeros, zeros, zeros], dim=1).cpu().tolist()

        M_all = fr_all >= cfg.theta
        T_all = fr_all >= 0.5
        T_any = T_all.flatten(1).any(dim=1).cpu().tolist()

        objs = []
        for i, oid in enumerate(ids):
            a1_f, c1y, c1x, a2_f, c2y, c2x = pack[i]
            a1 = int(a1_f)
            st = self.ostate.setdefault(oid, {"areas": [], "c": None, "v": (0.0, 0.0), "n": 0, "M": None})
            hist = st["areas"][-10:]
            ref = float(sorted(hist)[len(hist) // 2]) if hist else 0.0
            lost = a1 < max(16, 0.1 * ref)
            M = M_all[i]
            T = T_all[i] if T_any[i] else M
            c1 = (c1y, c1x) if a1 > 0 else None
            c2 = (c2y, c2x) if (idx2 is not None and a2_f > 0) else None
            dv = (c1[0] - c2[0], c1[1] - c2[1]) if (c1 is not None and c2 is not None) else (0.0, 0.0)
            core = (M | shift_bool(M, int(round(dv[0])), int(round(dv[1])))) if cfg.motion else M.clone()
            if lost:
                st["n"] += 1
            else:
                st["areas"].append(a1)
                st["c"], st["v"], st["n"], st["M"] = c1, dv, 0, M
            objs.append({
                "id": oid, "M": M, "T": T, "core": core, "speed": math.hypot(*dv),
                "lost": lost, "n": st["n"], "c": st["c"], "v": st["v"], "Mlast": st["M"],
            })
        all_lost = bool(objs) and all(o["lost"] for o in objs)
        return objs, all_lost

    def step(
        self,
        active_rgb_uint8: torch.Tensor,
        prev_mask: torch.Tensor | None = None,
        prev2_mask: torch.Tensor | None = None,
        current_oracle_mask: torch.Tensor | None = None,
    ) -> PlanOutput:
        """Plan frame t.

        active_rgb_uint8: (3, active_h, active_w) uint8, multiples of 16.
        prev_mask / prev2_mask: optional (active_h, active_w) int64 object-id masks at t-1, t-2.
        current_oracle_mask: optional GT (active_h, active_w) int64 mask at t (for O_focus_curr / O_joint).
        """
        cfg = self.cfg
        dev = active_rgb_uint8.device
        _, H, W = active_rgb_uint8.shape
        gh, gw = H // 16, W // 16
        N = gh * gw

        pool = _pooled_rgb_01(active_rgb_uint8)
        f = _unit_pix(_patch_grid(pool, 0, 0, gh, gw, 0)).reshape(N, 48)
        self.frame_idx += 1

        is_first = self.prev_feat is None or self.grid != (gh, gw)
        if is_first:
            if self.grid is not None and self.grid != (gh, gw):
                self.ostate.clear()
                self.appeared_ids.clear()
                self.prev_fg_mask = None
            self.prev_feat, self.prev_pool, self.grid = f, pool, (gh, gw)
            high = torch.zeros((gh, gw), dtype=torch.bool, device=dev)
            if current_oracle_mask is not None:
                fg0 = F.avg_pool2d((current_oracle_mask > 0).float()[None, None], 16)[0, 0] >= cfg.theta
                high = grow_bool(fg0, cfg.margin)
                self.prev_fg_mask = fg0
            elif prev_mask is not None:
                fg0 = F.avg_pool2d((prev_mask > 0).float()[None, None], 16)[0, 0] >= cfg.theta
                high = grow_bool(fg0, cfg.margin)
                self.prev_fg_mask = fg0
            else:
                self.prev_fg_mask = None
            tier = torch.where(high, 2, 0).long()
            prio = torch.where(high, 4, 0).long()
            cx, cy = self._fixation_center(high, W, H)
            return PlanOutput(
                tier_map=tier, sub_priority=prio, g_t=(0, 0),
                surprise_mask=torch.zeros((gh, gw), dtype=torch.bool, device=dev),
                surprise_e=torch.zeros((gh, gw), dtype=torch.float32, device=dev),
                vacated_trail=torch.zeros((gh, gw), dtype=torch.bool, device=dev),
                is_cut=False, is_fallback=False, is_first=True,
                fixation_xy=(cx, cy), objects_tracked=int(high.any().item()),
                srp_frac=0.0,
            )

        S = f @ self.prev_feat.T
        g_t = estimate_camera_shift(S, gh, gw, cfg.r_cam)
        e, border = floor_mismatch(pool, self.prev_pool, gh, gw, g_t, cfg.sigma, cfg.tol)
        fired = (e >= cfg.thr) | border

        # Oracle current mask mode (O_focus_curr / O_joint)
        if current_oracle_mask is not None:
            fg_curr = F.avg_pool2d((current_oracle_mask > 0).float()[None, None], 16)[0, 0] >= cfg.theta
            high_exp = grow_bool(fg_curr, cfg.margin)
            mid_ring = grow_bool(fg_curr, cfg.margin + 1) & ~high_exp
            prev_fg_shifted = shift_bool(self.prev_fg_mask, *g_t) if self.prev_fg_mask is not None else torch.zeros_like(high_exp)
            vacated = prev_fg_shifted & ~high_exp
            low_base = ~high_exp
            counts = torch.stack([(fired & low_base).sum(), low_base.sum(), fg_curr.any().long()]).cpu().tolist()
            n_fired_low, n_low, has_obj = counts[0], max(1, counts[1]), counts[2]
            srp_frac = float(n_fired_low) / float(n_low)
            is_cut = n_fired_low > cfg.global_frac * n_low
            tier = torch.zeros((gh, gw), dtype=torch.long, device=dev)
            prio = torch.zeros((gh, gw), dtype=torch.long, device=dev)
            tier[mid_ring] = 1
            prio[mid_ring] = 2
            tier[high_exp] = 2
            prio[high_exp] = 4
            self.prev_feat, self.prev_pool, self.prev_fg_mask = f, pool, fg_curr
            cx, cy = self._fixation_center(high_exp, W, H)
            return PlanOutput(
                tier_map=tier, sub_priority=prio, g_t=g_t,
                surprise_mask=fired, surprise_e=e, vacated_trail=vacated,
                is_cut=is_cut, is_fallback=False, is_first=False,
                fixation_xy=(cx, cy), objects_tracked=int(has_obj),
                srp_frac=srp_frac,
            )

        # Open-loop mask-free mode: RGB surprise only
        if prev_mask is None:
            low = torch.ones((gh, gw), dtype=torch.bool, device=dev)
            n_fired = int(fired.sum().item())
            srp_frac = float(n_fired) / float(max(1, N))
            is_cut = n_fired > cfg.global_frac * N
            tier = torch.zeros((gh, gw), dtype=torch.long, device=dev)
            prio = torch.zeros((gh, gw), dtype=torch.long, device=dev)
            if is_cut:
                tier.fill_(1)
                prio.fill_(1)
            else:
                tier[fired] = 2
                prio[fired] = 3
                if cfg.rr_refresh_period > 0:
                    col = (self.frame_idx - 1) % gw
                    refresh = tier[:, col] == 0
                    tier[refresh, col] = 1
                    prio[refresh, col] = 1
            self.prev_feat, self.prev_pool, self.prev_fg_mask = f, pool, None
            cx, cy = self._fixation_center(fired if n_fired > 0 else low, W, H)
            return PlanOutput(
                tier_map=tier, sub_priority=prio, g_t=g_t,
                surprise_mask=fired, surprise_e=e,
                vacated_trail=torch.zeros_like(low),
                is_cut=is_cut, is_fallback=False, is_first=False,
                fixation_xy=(cx, cy), objects_tracked=0,
                srp_frac=srp_frac,
            )

        # Closed-loop / O_focus_prev mode
        objs, all_lost = self._objects_from_masks(prev_mask, prev2_mask, gh, gw)
        fg_prev_now = F.avg_pool2d((prev_mask > 0).float()[None, None], 16)[0, 0] >= cfg.theta
        high_exp = torch.zeros((gh, gw), dtype=torch.bool, device=dev)
        mid_zone = torch.zeros_like(high_exp)
        zone = torch.zeros_like(high_exp)
        tracked_count = 0

        for o in objs:
            if o["lost"]:
                if cfg.search and o.get("Mlast") is not None:
                    n = o["n"]
                    disc = grow_bool(
                        shift_bool(o["Mlast"], int(round(n * o["v"][0])), int(round(n * o["v"][1]))),
                        min(2 + n, gh + gw),
                    )
                    mid_zone |= disc
                    zone |= disc
                continue
            tracked_count += 1
            core = o["core"].clone()
            speed = float(o["speed"])
            if cfg.reloc:
                d = block_match(S, o["T"], gh, gw, cfg.r_obj)
                core |= shift_bool(o["M"], *d)
                speed = max(speed, math.hypot(*d))
            high_exp |= grow_bool(core, cfg.margin)
            r = 1 + max(1, math.ceil(speed))
            ring = grow_bool(core, r)
            zone |= ring
            if cfg.ring:
                mid_zone |= ring

        high_exp |= fg_prev_now
        low_base = ~high_exp
        fired_low = fired & low_base

        # Single sync for cut / fallback / srp_frac
        stats = torch.stack([
            fired_low.sum(), low_base.sum(), high_exp.any().long(), mid_zone.any().long(), fired.any().long()
        ]).cpu().tolist()
        n_fired_low, n_low = stats[0], max(1, stats[1])
        has_high, has_mid, has_fired = bool(stats[2]), bool(stats[3]), bool(stats[4])

        is_fallback = all_lost or (not has_high and not has_mid)
        srp_frac = float(n_fired_low) / float(n_low)
        is_cut = n_fired_low > cfg.global_frac * n_low

        high_srp = fired_low & zone
        mid_srp = low_base if is_cut else (fired_low & ~zone)

        tier = torch.zeros((gh, gw), dtype=torch.long, device=dev)
        prio = torch.zeros((gh, gw), dtype=torch.long, device=dev)
        if is_fallback:
            fb_mask = mid_zone | fired
            tier[fb_mask] = 1
            prio[fb_mask] = 2
        else:
            tier[mid_srp] = 1
            prio[mid_srp] = 1
            mz_in = mid_zone & low_base
            tier[mz_in] = 1
            prio[mz_in] = 2
            tier[high_srp] = 2
            prio[high_srp] = 3
            tier[high_exp] = 2
            prio[high_exp] = 4

        prev_fg_shifted = shift_bool(fg_prev_now, *g_t)
        vacated_trail = prev_fg_shifted & ~high_exp

        self.prev_feat, self.prev_pool, self.prev_fg_mask = f, pool, fg_prev_now
        fix_mask = high_exp if has_high else (fired if has_fired else torch.ones_like(high_exp))
        cx, cy = self._fixation_center(fix_mask, W, H)
        return PlanOutput(
            tier_map=tier, sub_priority=prio, g_t=g_t,
            surprise_mask=fired, surprise_e=e, vacated_trail=vacated_trail,
            is_cut=is_cut, is_fallback=is_fallback, is_first=False,
            fixation_xy=(cx, cy), objects_tracked=tracked_count,
            srp_frac=srp_frac,
        )

    @staticmethod
    def _fixation_center(mask_hw: torch.Tensor, W: int, H: int) -> tuple[int, int]:
        gh, gw = mask_hw.shape
        _, _, yyf, xxf = _get_grid_coords(gh, gw, mask_hw.device)
        mf = mask_hw.float()
        vals = torch.stack([mf.sum(), (mf * xxf).sum(), (mf * yyf).sum()]).cpu().tolist()
        cnt = vals[0]
        if cnt <= 0.0:
            return (W // 2, H // 2)
        cx = int(round((vals[1] / cnt + 0.5) * 16.0))
        cy = int(round((vals[2] / cnt + 0.5) * 16.0))
        return (max(0, min(W - 1, cx)), max(0, min(H - 1, cy)))
