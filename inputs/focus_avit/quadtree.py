"""Budget-capped top-down quadtree compiler converting 3-tier patch maps into aViT boxes."""
from __future__ import annotations

import heapq

import numpy as np
import torch


def _to_np(x: np.ndarray | torch.Tensor) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def compile_focus_quadtree_ref(
    tier_map: np.ndarray | torch.Tensor,
    sub_priority: np.ndarray | torch.Tensor,
    active_mask: np.ndarray | torch.Tensor,
    scene_side: int,
    b_max: int = 256,
    low_side: int = 128,
    mid_side: int = 32,
    high_side: int = 16,
    cell_px: int = 16,
) -> np.ndarray:
    """Reference top-down quadtree compiler (kept for exact bit-level equivalence tests)."""
    assert scene_side % cell_px == 0
    G = scene_side // cell_px
    tier = _to_np(tier_map).astype(np.int64)
    prio = _to_np(sub_priority).astype(np.int64)
    active = _to_np(active_mask).astype(bool)
    assert tier.shape == (G, G) and prio.shape == (G, G) and active.shape == (G, G)
    assert low_side in (64, 128) and mid_side in (32, 64) and high_side == 16

    target = np.full((G, G), low_side, dtype=np.int64)
    target[tier == 1] = mid_side
    target[tier == 2] = high_side

    def box_stats(x0: int, y0: int, side: int):
        c0 = max(0, x0 // cell_px)
        r0 = max(0, y0 // cell_px)
        c1 = min(G, (x0 + side) // cell_px)
        r1 = min(G, (y0 + side) // cell_px)
        if r0 >= r1 or c0 >= c1:
            return False, low_side, -1, 0
        am = active[r0:r1, c0:c1]
        if not am.any():
            return False, low_side, -1, 0
        t_sub = target[r0:r1, c0:c1][am]
        p_sub = prio[r0:r1, c0:c1][am]
        min_t = int(t_sub.min())
        need_split = t_sub < side
        if need_split.any():
            max_p = int(p_sub[need_split].max())
            n_need = int(need_split.sum())
        else:
            max_p = -1
            n_need = 0
        return True, min_t, max_p, n_need

    boxes: list[tuple[int, int, int]] = []
    heap: list[tuple[int, int, int, int, int]] = []
    uid = 0

    n_root = -(-scene_side // 128)
    for ry in range(n_root):
        for rx in range(n_root):
            x0, y0, s = rx * 128, ry * 128, 128
            ok, min_t, max_p, n_need = box_stats(x0, y0, s)
            if not ok:
                continue
            idx = len(boxes)
            boxes.append((x0, y0, s))
            if min_t < s:
                heapq.heappush(heap, (-max_p, -s, -n_need, uid, idx))
                uid += 1

    alive = [True] * len(boxes)
    n_alive = len(boxes)
    if b_max < n_alive:
        raise ValueError(f"Budget b_max={b_max} is below minimum required 128px root blocks ({n_alive}).")

    while heap:
        _, _, _, _, idx = heapq.heappop(heap)
        if not alive[idx]:
            continue
        x0, y0, s = boxes[idx]
        hs = s // 2
        children = []
        for dy in (0, hs):
            for dx in (0, hs):
                cx0, cy0 = x0 + dx, y0 + dy
                if cx0 >= scene_side or cy0 >= scene_side:
                    continue
                ok, c_min_t, c_max_p, c_n_need = box_stats(cx0, cy0, hs)
                if ok:
                    children.append((cx0, cy0, hs, c_min_t, c_max_p, c_n_need))
        if not children:
            continue
        net_delta = len(children) - 1
        if n_alive + net_delta > b_max:
            if net_delta > 0:
                continue
        alive[idx] = False
        n_alive += net_delta
        for cx0, cy0, cs, c_min_t, c_max_p, c_n_need in children:
            c_idx = len(boxes)
            boxes.append((cx0, cy0, cs))
            alive.append(True)
            if cs > 16 and c_min_t < cs:
                heapq.heappush(heap, (-c_max_p, -cs, -c_n_need, uid, c_idx))
                uid += 1

    out = [b for b, a in zip(boxes, alive) if a]
    return np.asarray(out, dtype=np.int64).reshape(-1, 3)


def compile_focus_quadtree(
    tier_map: np.ndarray | torch.Tensor,
    sub_priority: np.ndarray | torch.Tensor,
    active_mask: np.ndarray | torch.Tensor,
    scene_side: int,
    b_max: int = 256,
    low_side: int = 128,
    mid_side: int = 32,
    high_side: int = 16,
    cell_px: int = 16,
) -> np.ndarray:
    """Vectorized top-down quadtree compiler bit-exact with compile_focus_quadtree_ref.

    Precomputes (act, min_t, max_p, n_need) bottom-up across levels (16->32->64->128 px)
    with NumPy 2x2 block reductions, then runs priority-queue splitting with O(1) lookups.
    """
    assert scene_side % cell_px == 0
    G = scene_side // cell_px
    tier = _to_np(tier_map)
    prio = _to_np(sub_priority)
    active = _to_np(active_mask).astype(bool, copy=False)
    assert tier.shape == (G, G) and prio.shape == (G, G) and active.shape == (G, G)
    assert low_side in (64, 128) and mid_side in (32, 64) and high_side == 16

    # Pad to multiple of 8 cells (128 px) with active=False
    n_root = (G + 7) // 8
    G_pad = n_root * 8

    # Fast int32 target grid via tiny lookup table: 0->low_side, 1->mid_side, 2->high_side
    if G_pad != G:
        act_p = np.zeros((G_pad, G_pad), dtype=bool)
        act_p[:G, :G] = active
        t_p = np.full((G_pad, G_pad), low_side, dtype=np.int32)
        t_sub = t_p[:G, :G]
        t_sub[tier == 1] = mid_side
        t_sub[tier == 2] = high_side
        p_p = np.full((G_pad, G_pad), -1, dtype=np.int32)
        p_p[:G, :G] = prio
    else:
        act_p = active
        t_p = np.full((G, G), low_side, dtype=np.int32)
        t_p[tier == 1] = mid_side
        t_p[tier == 2] = high_side
        p_p = prio.astype(np.int32, copy=False)

    # Bottom-up 2x2 reductions (16->32->64->128 px)
    t_masked = np.where(act_p, t_p, low_side + 1)

    def _reduce2(a_in, mt_in):
        b = a_in.shape[0] >> 1
        a_out = a_in.reshape(b, 2, b, 2).any(axis=(1, 3))
        mt_out = mt_in.reshape(b, 2, b, 2).min(axis=(1, 3))
        return a_out, mt_out

    def _need_stats(s: int, k: int):
        b = G_pad // k
        need = act_p & (t_p < s)
        need_r = need.reshape(b, k, b, k)
        n_need = need_r.sum(axis=(1, 3)).tolist()
        max_p = np.where(need, p_p, -1).reshape(b, k, b, k).max(axis=(1, 3)).tolist()
        return max_p, n_need

    a3, mt3 = act_p, t_masked                      # 16 px (k=1)
    a2, mt2 = _reduce2(a3, mt3)                    # 32 px (k=2)
    a1, mt1 = _reduce2(a2, mt2)                    # 64 px (k=4)
    a0, mt0 = _reduce2(a1, mt1)                    # 128 px (k=8)

    # Only compute need_stats at splittable levels (128, 64, 32)
    mp0, nn0 = _need_stats(128, 8)
    mp1, nn1 = _need_stats(64, 4)
    mp2, nn2 = _need_stats(32, 2)

    lev_act = (a0.tolist(), a1.tolist(), a2.tolist(), a3.tolist())
    lev_mt = (mt0.tolist(), mt1.tolist(), mt2.tolist(), mt3.tolist())
    lev_mp = (mp0, mp1, mp2, None)
    lev_nn = (nn0, nn1, nn2, None)
    sides = (128, 64, 32, 16)
    dims = (n_root, n_root * 2, n_root * 4, G_pad)

    # Pre-allocated flat lists & local bindings for low-overhead Python heap loop
    bx_l: list[int] = []
    by_l: list[int] = []
    lv_l: list[int] = []
    ry_l: list[int] = []
    rx_l: list[int] = []
    alive: list[bool] = []
    heap: list[tuple[int, int, int, int, int]] = []
    heappush = heapq.heappush
    heappop = heapq.heappop
    uid = 0

    la0, lmt0, lmp0, lnn0 = lev_act[0], lev_mt[0], lev_mp[0], lev_nn[0]
    for ry in range(n_root):
        ar = la0[ry]
        mr = lmt0[ry]
        pr = lmp0[ry]
        nr = lnn0[ry]
        y0 = ry << 7
        for rx in range(n_root):
            if not ar[rx]:
                continue
            idx = len(bx_l)
            bx_l.append(rx << 7)
            by_l.append(y0)
            lv_l.append(0)
            ry_l.append(ry)
            rx_l.append(rx)
            alive.append(True)
            if mr[rx] < 128:
                heappush(heap, (-pr[rx], -128, -nr[rx], uid, idx))
                uid += 1

    n_alive = len(bx_l)
    if b_max < n_alive:
        raise ValueError(f"Budget b_max={b_max} is below minimum required 128px root blocks ({n_alive}).")

    while heap:
        _, _, _, _, idx = heappop(heap)
        if not alive[idx]:
            continue
        clev = lv_l[idx] + 1
        cs = sides[clev]
        by2 = ry_l[idx] << 1
        bx2 = rx_l[idx] << 1
        x0 = bx_l[idx]
        y0 = by_l[idx]
        b_dim = dims[clev]
        act_c = lev_act[clev]

        # Collect up to 4 active children directly
        c0_valid = False
        c1_valid = False
        c2_valid = False
        c3_valid = False
        n_ch = 0
        if y0 < scene_side and by2 < b_dim:
            arow = act_c[by2]
            if x0 < scene_side and bx2 < b_dim and arow[bx2]:
                c0_valid = True
                n_ch += 1
            if x0 + cs < scene_side and bx2 + 1 < b_dim and arow[bx2 + 1]:
                c1_valid = True
                n_ch += 1
        if y0 + cs < scene_side and by2 + 1 < b_dim:
            arow = act_c[by2 + 1]
            if x0 < scene_side and bx2 < b_dim and arow[bx2]:
                c2_valid = True
                n_ch += 1
            if x0 + cs < scene_side and bx2 + 1 < b_dim and arow[bx2 + 1]:
                c3_valid = True
                n_ch += 1

        if n_ch == 0:
            continue
        net_delta = n_ch - 1
        if n_alive + net_delta > b_max and net_delta > 0:
            continue

        alive[idx] = False
        n_alive += net_delta
        can_push = clev < 3
        mt_c = lev_mt[clev]
        mp_c = lev_mp[clev]
        nn_c = lev_nn[clev]

        if c0_valid:
            c_idx = len(bx_l)
            bx_l.append(x0); by_l.append(y0); lv_l.append(clev); ry_l.append(by2); rx_l.append(bx2); alive.append(True)
            if can_push and mt_c[by2][bx2] < cs:
                heappush(heap, (-mp_c[by2][bx2], -cs, -nn_c[by2][bx2], uid, c_idx)); uid += 1
        if c1_valid:
            c_idx = len(bx_l)
            bx_l.append(x0 + cs); by_l.append(y0); lv_l.append(clev); ry_l.append(by2); rx_l.append(bx2 + 1); alive.append(True)
            if can_push and mt_c[by2][bx2 + 1] < cs:
                heappush(heap, (-mp_c[by2][bx2 + 1], -cs, -nn_c[by2][bx2 + 1], uid, c_idx)); uid += 1
        if c2_valid:
            c_idx = len(bx_l)
            bx_l.append(x0); by_l.append(y0 + cs); lv_l.append(clev); ry_l.append(by2 + 1); rx_l.append(bx2); alive.append(True)
            if can_push and mt_c[by2 + 1][bx2] < cs:
                heappush(heap, (-mp_c[by2 + 1][bx2], -cs, -nn_c[by2 + 1][bx2], uid, c_idx)); uid += 1
        if c3_valid:
            c_idx = len(bx_l)
            bx_l.append(x0 + cs); by_l.append(y0 + cs); lv_l.append(clev); ry_l.append(by2 + 1); rx_l.append(bx2 + 1); alive.append(True)
            if can_push and mt_c[by2 + 1][bx2 + 1] < cs:
                heappush(heap, (-mp_c[by2 + 1][bx2 + 1], -cs, -nn_c[by2 + 1][bx2 + 1], uid, c_idx)); uid += 1

    out = [(bx_l[i], by_l[i], sides[lv_l[i]]) for i in range(len(bx_l)) if alive[i]]
    return np.asarray(out, dtype=np.int64).reshape(-1, 3)


def compile_full_16px_boxes(active_mask: np.ndarray | torch.Tensor, cell_px: int = 16) -> np.ndarray:
    """All-16px non-overlapping boxes covering every active cell (for O_avit_ceil ceiling)."""
    active = _to_np(active_mask).astype(bool)
    rs, cs = np.nonzero(active)
    boxes = np.stack([cs * cell_px, rs * cell_px, np.full_like(cs, cell_px)], axis=1).astype(np.int64)
    return boxes
