"""Two-Stage Adaptive Cross-View Geometry Filter and Point-Cloud Denoising Baselines.

Key properties of the filter:
  0 training / weight updates
  0 model confidence map dependency
  0 camera intrinsic (K) dependency
  0 camera pose (extrinsics) dependency
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from .config import GeometryFilterConfig


# ---------------------------------------------------------------------------
# Two-Stage Adaptive Cross-View Geometry Filter: 2D Relative Depth-Gradient + Adaptive 3D Cross-View Support
# ---------------------------------------------------------------------------

def compute_2d_depth_grad_mask(
    depth: np.ndarray,
    support_mask: np.ndarray,
    *,
    rel_grad_thresh: float = 0.05,
    min_retain_frac: float = 0.20,
) -> np.ndarray:
    """Reject flying pixels where 4-connected relative depth jump exceeds `rel_grad_thresh`.

    Includes a per-view soft fallback to `2 * rel_grad_thresh` if strict thresholding
    would discard more than `1 - min_retain_frac` of a view's foreground pixels
    (protects very small clean seedlings from over-pruning).
    """
    depth = np.asarray(depth, dtype=np.float64)
    support_mask = np.asarray(support_mask, dtype=bool)
    if depth.ndim != 3 or depth.shape != support_mask.shape:
        raise ValueError(f"Expected [V, H, W] matching shapes, got {depth.shape} vs {support_mask.shape}")

    V, H, W = depth.shape
    max_rel_diff = np.zeros((V, H, W), dtype=np.float64)
    valid_d = np.isfinite(depth) & (depth > 0)

    for dv, du in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        sv0, sv1 = max(0, -dv), H - max(0, dv)
        su0, su1 = max(0, -du), W - max(0, du)
        dv0, dv1 = max(0, dv), H - max(0, -dv)
        du0, du1 = max(0, du), W - max(0, -du)
        d_cur = depth[:, sv0:sv1, su0:su1]
        d_nbr = depth[:, dv0:dv1, du0:du1]
        both = valid_d[:, sv0:sv1, su0:su1] & valid_d[:, dv0:dv1, du0:du1]
        diff = np.zeros_like(d_cur)
        diff[both] = np.abs(d_nbr[both] - d_cur[both]) / np.maximum(d_cur[both], 1e-9)
        max_rel_diff[:, sv0:sv1, su0:su1] = np.maximum(max_rel_diff[:, sv0:sv1, su0:su1], diff)

    keep = support_mask & valid_d & (max_rel_diff <= rel_grad_thresh)
    if min_retain_frac > 0.0:
        for i in range(V):
            n_sup = int((support_mask[i] & valid_d[i]).sum())
            if n_sup == 0:
                continue
            if int(keep[i].sum()) < int(math.ceil(min_retain_frac * n_sup)):
                keep[i] = support_mask[i] & valid_d[i] & (max_rel_diff[i] <= 2.0 * rel_grad_thresh)
    return keep


def compute_adaptive_min_views(
    n_views: int,
    *,
    adaptive: bool = True,
    floor: int = 3,
    alpha: float = 0.15,
    fixed_min_views: int = 3,
) -> int:
    """Compute view-count-adaptive unique-view support threshold.

    m_min(V) = min(max(floor, ceil(alpha * V)), max(1, V - 1)).
    Examples (alpha=0.08, floor=3): V=15 -> 3; V=67 -> 6; V=214 -> 18.
    """
    if n_views <= 1:
        return 1
    if not adaptive:
        return int(min(max(1, fixed_min_views), n_views - 1))
    raw = max(int(floor), int(math.ceil(float(alpha) * n_views)))
    return int(min(raw, n_views - 1))


def _popcount_u64(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.uint64, copy=True)
    x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
    x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
    x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return ((x * np.uint64(0x0101010101010101)) >> np.uint64(56)).astype(np.int32)


def filter_3d_cross_view_support(
    points: np.ndarray,
    view_ids: np.ndarray,
    *,
    radius_frac: float = 0.015,
    min_unique_views: int | None = None,
    adaptive: bool = True,
    min_views_floor: int = 3,
    min_views_alpha: float = 0.15,
    min_retain_point_frac: float = 0.15,
    max_box_diag_mult: float = 10.0,
    subsample_for_scale: int = 50_000,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Pose-free, intrinsic-free, scale-free 3D cross-view unique-view support filter.

    Runs in O(N log N) via sorted int64 voxel keys + multi-word uint64 view bitmasks
    (supports arbitrary view counts V > 64, e.g. 214+ views).
    """
    pts = np.asarray(points, dtype=np.float64)
    vids = np.asarray(view_ids, dtype=np.int32)
    N = len(pts)
    if N == 0:
        return np.zeros(0, dtype=bool), {
            "unique_view_counts": np.zeros(0, dtype=np.int32),
            "effective_min_views": 0,
            "n_unique_views_total": 0,
            "robust_diag": 0.0,
            "voxel_size": 0.0,
            "annealed": False,
        }

    unique_views = np.unique(vids)
    n_total_views = int(len(unique_views))
    target_min_views = (
        int(min_unique_views)
        if min_unique_views is not None
        else compute_adaptive_min_views(
            n_total_views,
            adaptive=adaptive,
            floor=min_views_floor,
            alpha=min_views_alpha,
        )
    )

    sub = pts[np.linspace(0, N - 1, subsample_for_scale, dtype=int)] if N > subsample_for_scale else pts
    lo = np.quantile(sub, 0.05, axis=0)
    hi = np.quantile(sub, 0.95, axis=0)
    center = 0.5 * (lo + hi)
    robust_diag = float(np.linalg.norm(hi - lo))
    voxel_size = max(robust_diag * radius_frac, 1e-6)

    # Guard against extreme flying pixels overflowing int64 voxel hashing
    max_span = max_box_diag_mult * max(robust_diag, 1e-6)
    in_box = np.all(np.abs(pts - center) <= max_span, axis=1)
    counts = np.ones(N, dtype=np.int32)

    if np.any(in_box):
        pts_box = pts[in_box]
        vids_box = vids[in_box]
        _, compact_vids = np.unique(vids_box, return_inverse=True)
        compact_vids = compact_vids.astype(np.int32)
        n_views_box = int(compact_vids.max()) + 1

        ijk = np.floor(pts_box / voxel_size).astype(np.int64)
        ijk_shift = ijk - ijk.min(axis=0) + 1
        dims = ijk_shift.max(axis=0) + 3
        stride_x = int(dims[1] * dims[2])
        stride_y = int(dims[2])
        vhash = ijk_shift[:, 0] * stride_x + ijk_shift[:, 1] * stride_y + ijk_shift[:, 2]

        unique_vh, inv = np.unique(vhash, return_inverse=True)
        n_words = (n_views_box + 63) // 64
        vox_masks = np.zeros((len(unique_vh), n_words), dtype=np.uint64)
        word_idx = compact_vids // 64
        bit_pos = (compact_vids % 64).astype(np.uint64)
        for w in range(n_words):
            sel = word_idx == w
            if np.any(sel):
                np.bitwise_or.at(vox_masks[:, w], inv[sel], np.uint64(1) << bit_pos[sel])

        nbr_masks = vox_masks.copy()
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    if dx == 0 and dy == 0 and dz == 0:
                        continue
                    off = dx * stride_x + dy * stride_y + dz
                    query = unique_vh + off
                    pos = np.searchsorted(unique_vh, query)
                    in_bounds = pos < len(unique_vh)
                    hit = np.zeros(len(unique_vh), dtype=bool)
                    hit[in_bounds] = unique_vh[pos[in_bounds]] == query[in_bounds]
                    nbr_masks[hit] |= vox_masks[pos[hit]]

        counts_vox = np.zeros(len(unique_vh), dtype=np.int32)
        for w in range(n_words):
            counts_vox += _popcount_u64(nbr_masks[:, w])
        counts[in_box] = counts_vox[inv]

    eff_min = target_min_views
    keep = counts >= eff_min
    annealed = False
    min_keep_pts = max(10, int(math.ceil(min_retain_point_frac * N)))
    while int(keep.sum()) < min_keep_pts and eff_min > 2:
        eff_min = max(2, eff_min // 2)
        keep = counts >= eff_min
        annealed = True
    if int(keep.sum()) < min(10, N):
        eff_min = 1
        keep = counts >= 1
        annealed = True

    return keep, {
        "unique_view_counts": counts,
        "target_min_views": int(target_min_views),
        "effective_min_views": int(eff_min),
        "n_unique_views_total": n_total_views,
        "robust_diag": robust_diag,
        "voxel_size": voxel_size,
        "annealed": annealed,
        "retain_frac": float(keep.mean()),
    }


def run_adaptive_cross_view_filter(
    points: np.ndarray,
    view_ids: np.ndarray,
    *,
    pixel_vu: np.ndarray | None = None,
    depth: np.ndarray | None = None,
    support_mask: np.ndarray | None = None,
    view_id_to_slot: dict[int, int] | None = None,
    config: GeometryFilterConfig | None = None,
    enable_2d_grad: bool = True,
    enable_3d_support: bool = True,
) -> dict[str, Any]:
    """Run the full two-stage adaptive cross-view geometry filter (with Stage-1 / Stage-2 ablation toggles)."""
    cfg = config or GeometryFilterConfig()
    pts = np.asarray(points, dtype=np.float64)
    vids = np.asarray(view_ids, dtype=np.int32)
    N = len(pts)
    keep_2d = np.ones(N, dtype=bool)

    if enable_2d_grad and depth is not None and support_mask is not None and pixel_vu is not None:
        grad_mask = compute_2d_depth_grad_mask(
            depth,
            support_mask,
            rel_grad_thresh=cfg.rel_grad_thresh,
            min_retain_frac=cfg.grad_min_retain_frac,
        )
        vu = np.asarray(pixel_vu, dtype=np.int32)
        if view_id_to_slot is None:
            slots = vids
        else:
            slots = np.array([view_id_to_slot[int(v)] for v in vids], dtype=np.int32)
        keep_2d = grad_mask[slots, vu[:, 0], vu[:, 1]]

    pts_mid = pts[keep_2d]
    vids_mid = vids[keep_2d]

    if enable_3d_support and len(pts_mid) > 0:
        min_v = None if cfg.adaptive_min_views else cfg.fixed_min_views
        keep_3d_local, info_3d = filter_3d_cross_view_support(
            pts_mid,
            vids_mid,
            radius_frac=cfg.radius_frac,
            min_unique_views=min_v,
            adaptive=cfg.adaptive_min_views,
            min_views_floor=cfg.min_views_floor,
            min_views_alpha=cfg.min_views_alpha,
            min_retain_point_frac=cfg.min_retain_point_frac,
            max_box_diag_mult=cfg.max_box_diag_mult,
            subsample_for_scale=cfg.subsample_for_scale,
        )
        keep_full = np.zeros(N, dtype=bool)
        keep_full[np.nonzero(keep_2d)[0][keep_3d_local]] = True
    else:
        keep_full = keep_2d.copy()
        info_3d = {"effective_min_views": 0, "annealed": False, "retain_frac": float(keep_full.mean()) if N else 0.0}

    return {
        "points": pts[keep_full],
        "view_ids": vids[keep_full],
        "keep_mask": keep_full,
        "retain_2d_frac": float(keep_2d.mean()) if N else 0.0,
        "retain_total_frac": float(keep_full.mean()) if N else 0.0,
        "support_3d_info": {k: v for k, v in info_3d.items() if k != "unique_view_counts"},
    }


# ---------------------------------------------------------------------------
# Point-Cloud Denoising Baselines (SOR, ROR, 2D Reprojection Consensus)
# ---------------------------------------------------------------------------

def filter_sor(
    points: np.ndarray,
    *,
    nb_neighbors: int = 20,
    std_ratio: float = 1.0,
    max_tree_points: int = 300_000,
    workers: int = -1,
) -> np.ndarray:
    """Open3D-equivalent Statistical Outlier Removal (SOR) via scipy cKDTree."""
    pts = np.asarray(points, dtype=np.float64)
    n = len(pts)
    if n <= nb_neighbors + 1:
        return np.ones(n, dtype=bool)
    if n > max_tree_points:
        sub_idx = np.linspace(0, n - 1, max_tree_points, dtype=int)
        tree = cKDTree(pts[sub_idx])
        dists, _ = tree.query(pts, k=nb_neighbors, workers=workers)
        mean_d = dists.mean(axis=1)
    else:
        tree = cKDTree(pts)
        dists, _ = tree.query(pts, k=nb_neighbors + 1, workers=workers)
        mean_d = dists[:, 1:].mean(axis=1)
    return mean_d <= (float(mean_d.mean()) + std_ratio * float(mean_d.std()))


def filter_ror(
    points: np.ndarray,
    *,
    radius_frac: float = 0.015,
    min_neighbors: int = 16,
    max_tree_points: int = 300_000,
    subsample_for_scale: int = 50_000,
    workers: int = -1,
) -> np.ndarray:
    """Scale-free Radius Outlier Removal (ROR) baseline matching our 3D radius scale."""
    pts = np.asarray(points, dtype=np.float64)
    n = len(pts)
    if n <= min_neighbors:
        return np.ones(n, dtype=bool)
    sub = pts[np.linspace(0, n - 1, subsample_for_scale, dtype=int)] if n > subsample_for_scale else pts
    lo = np.quantile(sub, 0.05, axis=0)
    hi = np.quantile(sub, 0.95, axis=0)
    radius = max(float(np.linalg.norm(hi - lo)) * radius_frac, 1e-6)

    if n > max_tree_points:
        sub_idx = np.linspace(0, n - 1, max_tree_points, dtype=int)
        tree = cKDTree(pts[sub_idx])
        scale_factor = n / float(max_tree_points)
        eff_k = max(2, int(round(min_neighbors / scale_factor)))
    else:
        tree = cKDTree(pts)
        eff_k = min_neighbors + 1
    dists, _ = tree.query(pts, k=eff_k, workers=workers)
    kth = dists[:, -1] if dists.ndim == 2 else dists
    return kth <= radius


def filter_2d_reprojection_consensus(
    points: np.ndarray,
    view_ids: np.ndarray,
    depth: np.ndarray,
    fg_mask: np.ndarray,
    K: np.ndarray,
    R_w2c: np.ndarray,
    t_w2c: np.ndarray,
    *,
    rel_depth_tol: float = 0.05,
    min_agree_ratio: float = 0.15,
    min_agree_views: int = 2,
    max_check_views: int = 24,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Baseline: visibility-adaptive 2D reprojection consensus.

    Requires camera intrinsics K and extrinsics (R_w2c, t_w2c).
    """
    pts = np.asarray(points, dtype=np.float64)
    vids = np.asarray(view_ids, dtype=np.int32)
    V, H, W = depth.shape
    N = len(pts)

    check_views = np.linspace(0, V - 1, max_check_views, dtype=int) if V > max_check_views else np.arange(V, dtype=int)
    n_vis = np.zeros(N, dtype=np.int32)
    n_agree = np.zeros(N, dtype=np.int32)

    for u_idx in check_views:
        other = vids != u_idx
        if not np.any(other):
            continue
        p_other = pts[other]
        cam = p_other @ R_w2c[u_idx].T + t_w2c[u_idx]
        z = cam[:, 2]
        in_front = z > 1e-6
        if not np.any(in_front):
            continue
        idx_other = np.nonzero(other)[0][in_front]
        cam_f = cam[in_front]
        z_f = z[in_front]
        proj = cam_f @ K[u_idx].T
        px = np.floor(proj[:, 0] / proj[:, 2]).astype(np.int64)
        py = np.floor(proj[:, 1] / proj[:, 2]).astype(np.int64)
        inside = (px >= 0) & (px < W) & (py >= 0) & (py < H)
        if not np.any(inside):
            continue
        idx_in = idx_other[inside]
        px_in, py_in, z_in = px[inside], py[inside], z_f[inside]

        is_fg = fg_mask[u_idx, py_in, px_in]
        if not np.any(is_fg):
            continue
        idx_fg = idx_in[is_fg]
        n_vis[idx_fg] += 1

        d_u = depth[u_idx, py_in[is_fg], px_in[is_fg]]
        rel_err = np.abs(z_in[is_fg] - d_u) / np.maximum(d_u, 1e-9)
        ok = rel_err <= rel_depth_tol
        n_agree[idx_fg[ok]] += 1

    ratio = n_agree / np.maximum(1, n_vis)
    keep = (n_agree >= min_agree_views) & (ratio >= min_agree_ratio)
    return keep, {"n_vis": n_vis, "n_agree": n_agree, "ratio": ratio}


def estimate_pinhole_intrinsics_from_local_points(
    local_points: np.ndarray,
    *,
    valid_mask: np.ndarray | None = None,
    max_samples_per_view: int = 20_000,
    n_irls_iters: int = 5,
    huber_delta_px: float = 2.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Estimate per-view pinhole intrinsics K = [fx, 0, cx; 0, fy, cy; 0, 0, 1] via Huber-IRLS.

    Fits (u + 0.5) = fx * (Xc / Zc) + cx and (v + 0.5) = fy * (Yc / Zc) + cy
    to camera-frame `local_points` [V, H, W, 3] (used for intrinsic-free pointmap backbones such as Pi3X).
    """
    lp = np.asarray(local_points, dtype=np.float64)
    if lp.ndim != 4 or lp.shape[-1] != 3:
        raise ValueError(f"Expected local_points [V, H, W, 3], got {lp.shape}")
    V, H, W, _ = lp.shape
    vv_grid, uu_grid = np.mgrid[:H, :W]
    u_center = (uu_grid + 0.5).astype(np.float64)
    v_center = (vv_grid + 0.5).astype(np.float64)

    K_est = np.zeros((V, 3, 3), dtype=np.float64)
    per_view_med_px: list[float] = []
    per_view_p90_px: list[float] = []
    per_view_inlier_frac: list[float] = []
    fx_list: list[float] = []
    fy_list: list[float] = []
    n_fallback = 0

    def _fit_1d_irls(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
        # Leverage-proof initialization via sorted upper-vs-lower median slope (50% breakdown point)
        n = len(x)
        half = n // 2
        if half >= 8:
            order = np.argsort(x)
            xs, ys = x[order], y[order]
            dx_p = xs[half : 2 * half] - xs[:half]
            dy_p = ys[half : 2 * half] - ys[:half]
            valid_p = np.abs(dx_p) > 1e-4
            if np.any(valid_p):
                a = float(np.median(dy_p[valid_p] / dx_p[valid_p]))
                b = float(np.median(y - a * x))
            else:
                a, b = 1.0, 0.0
        else:
            a, b = 1.0, 0.0

        for _ in range(max(1, n_irls_iters)):
            res = np.abs(a * x + b - y)
            scale = max(huber_delta_px, float(np.median(res)) * 1.4826)
            # Zero out extreme leverage outliers (> 6*scale) and Huber-weight the rest
            w = np.where(res <= scale, 1.0, np.where(res <= 6.0 * scale, scale / np.maximum(res, 1e-9), 0.0))
            w_sum = float(w.sum())
            if w_sum <= 1e-12:
                break
            mx = float(np.dot(w, x) / w_sum)
            my = float(np.dot(w, y) / w_sum)
            dx = x - mx
            dy = y - my
            denom = float(np.dot(w, dx * dx))
            if denom <= 1e-12:
                break
            a = float(np.dot(w, dx * dy) / denom)
            b = my - a * mx
        return a, b

    for i in range(V):
        pts_i = lp[i]
        z = pts_i[..., 2]
        ok = np.isfinite(pts_i).all(axis=-1) & (z > 1e-4)
        if valid_mask is not None:
            ok_masked = ok & np.asarray(valid_mask[i], dtype=bool)
            if int(ok_masked.sum()) >= 50:
                ok = ok_masked

        idx_v, idx_u = np.nonzero(ok)
        n_ok = len(idx_u)
        if n_ok < 16:
            # Degenerate view fallback
            f_def = float(max(H, W))
            K_est[i] = np.array([[f_def, 0.0, W * 0.5], [0.0, f_def, H * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)
            n_fallback += 1
            continue

        if n_ok > max_samples_per_view:
            sel = np.linspace(0, n_ok - 1, max_samples_per_view, dtype=int)
            idx_v, idx_u = idx_v[sel], idx_u[sel]

        xc = pts_i[idx_v, idx_u, 0]
        yc = pts_i[idx_v, idx_u, 1]
        zc = pts_i[idx_v, idx_u, 2]
        nx = xc / zc
        ny = yc / zc
        tu = u_center[idx_v, idx_u]
        tv = v_center[idx_v, idx_u]

        fx, cx = _fit_1d_irls(nx, tu)
        fy, cy = _fit_1d_irls(ny, tv)

        if not (np.isfinite(fx) and np.isfinite(fy) and fx > 1.0 and fy > 1.0):
            f_def = float(max(H, W))
            K_est[i] = np.array([[f_def, 0.0, W * 0.5], [0.0, f_def, H * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)
            n_fallback += 1
            continue

        K_est[i] = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
        err_px = np.hypot(fx * nx + cx - tu, fy * ny + cy - tv)
        per_view_med_px.append(float(np.median(err_px)))
        per_view_p90_px.append(float(np.quantile(err_px, 0.90)))
        per_view_inlier_frac.append(float((err_px <= huber_delta_px).mean()))
        fx_list.append(float(fx))
        fy_list.append(float(fy))

    stats = {
        "n_views": int(V),
        "n_views_fitted": int(V - n_fallback),
        "n_views_fallback": int(n_fallback),
        "estK_reproj_px": round(float(np.median(per_view_med_px)), 4) if per_view_med_px else float("nan"),
        "estK_reproj_px_mean": round(float(np.mean(per_view_med_px)), 4) if per_view_med_px else float("nan"),
        "estK_reproj_px_p90": round(float(np.median(per_view_p90_px)), 4) if per_view_p90_px else float("nan"),
        "estK_inlier_frac": round(float(np.mean(per_view_inlier_frac)), 4) if per_view_inlier_frac else 0.0,
        "fx_median": round(float(np.median(fx_list)), 3) if fx_list else float("nan"),
        "fy_median": round(float(np.median(fy_list)), 3) if fy_list else float("nan"),
    }
    return K_est, stats


def compute_sor_mean_distances(
    points: np.ndarray,
    *,
    nb_neighbors: int = 20,
    max_tree_points: int = 300_000,
    workers: int = -1,
) -> np.ndarray:
    """Compute per-point mean kNN distance used by SOR (reusable across sweeps & AUROC)."""
    pts = np.asarray(points, dtype=np.float64)
    n = len(pts)
    if n <= nb_neighbors + 1:
        return np.zeros(n, dtype=np.float64)
    if n > max_tree_points:
        sub_idx = np.linspace(0, n - 1, max_tree_points, dtype=int)
        tree = cKDTree(pts[sub_idx])
        dists, _ = tree.query(pts, k=nb_neighbors, workers=workers)
        return np.asarray(dists.mean(axis=1), dtype=np.float64)
    tree = cKDTree(pts)
    dists, _ = tree.query(pts, k=nb_neighbors + 1, workers=workers)
    return np.asarray(dists[:, 1:].mean(axis=1), dtype=np.float64)


def compute_local_voxel_counts(
    points: np.ndarray,
    *,
    radius_frac: float = 0.015,
    max_box_diag_mult: float = 10.0,
    subsample_for_scale: int = 50_000,
) -> tuple[np.ndarray, dict[str, float]]:
    """O(N log N) 3x3x3 voxel neighborhood total point count matching our 3D filter scale."""
    pts = np.asarray(points, dtype=np.float64)
    N = len(pts)
    if N == 0:
        return np.zeros(0, dtype=np.int32), {"robust_diag": 0.0, "voxel_size": 0.0}

    sub = pts[np.linspace(0, N - 1, subsample_for_scale, dtype=int)] if N > subsample_for_scale else pts
    lo = np.quantile(sub, 0.05, axis=0)
    hi = np.quantile(sub, 0.95, axis=0)
    center = 0.5 * (lo + hi)
    robust_diag = float(np.linalg.norm(hi - lo))
    voxel_size = max(robust_diag * radius_frac, 1e-6)

    max_span = max_box_diag_mult * max(robust_diag, 1e-6)
    in_box = np.all(np.abs(pts - center) <= max_span, axis=1)
    counts = np.ones(N, dtype=np.int32)

    if np.any(in_box):
        pts_box = pts[in_box]
        ijk = np.floor(pts_box / voxel_size).astype(np.int64)
        ijk_shift = ijk - ijk.min(axis=0) + 1
        dims = ijk_shift.max(axis=0) + 3
        stride_x = int(dims[1] * dims[2])
        stride_y = int(dims[2])
        vhash = ijk_shift[:, 0] * stride_x + ijk_shift[:, 1] * stride_y + ijk_shift[:, 2]

        unique_vh, inv, vox_cnt = np.unique(vhash, return_inverse=True, return_counts=True)
        vox_cnt = vox_cnt.astype(np.int64)
        nbr_cnt = vox_cnt.copy()
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    if dx == 0 and dy == 0 and dz == 0:
                        continue
                    off = dx * stride_x + dy * stride_y + dz
                    query = unique_vh + off
                    pos = np.searchsorted(unique_vh, query)
                    in_bounds = pos < len(unique_vh)
                    hit = np.zeros(len(unique_vh), dtype=bool)
                    hit[in_bounds] = unique_vh[pos[in_bounds]] == query[in_bounds]
                    nbr_cnt[hit] += vox_cnt[pos[hit]]
        counts[in_box] = np.clip(nbr_cnt[inv], 0, np.iinfo(np.int32).max).astype(np.int32)

    return counts, {"robust_diag": robust_diag, "voxel_size": voxel_size}
