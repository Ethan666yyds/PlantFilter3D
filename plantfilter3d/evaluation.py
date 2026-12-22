"""Independent Sim(3) registration, geometric accuracy/completeness metrics,
thin-stem recall, and 3D canopy phenotyping trait evaluation.
"""
from __future__ import annotations

from typing import Any, Callable

import numpy as np
from scipy.spatial import ConvexHull, cKDTree

from .config import EvalConfig

PGT_STEM_LABELS = (2, 7)
PGT_FOLIAGE_LABELS = (0, 1, 3, 6, 8, 9)


def fit_umeyama_sim3(source: np.ndarray, target: np.ndarray) -> dict[str, Any]:
    """Closed-form least-squares Sim(3) alignment (Umeyama, IEEE TPAMI 1991)."""
    src = np.asarray(source, dtype=np.float64)
    tgt = np.asarray(target, dtype=np.float64)
    if src.ndim != 2 or src.shape[1] != 3 or src.shape != tgt.shape or len(src) < 3:
        raise ValueError(f"Expected matched (N>=3, 3) point sets, got {src.shape} vs {tgt.shape}")

    mu_s = src.mean(axis=0)
    mu_t = tgt.mean(axis=0)
    X = src - mu_s
    Y = tgt - mu_t
    var_s = float(np.mean(np.sum(X * X, axis=1)))
    if var_s <= 1e-15:
        raise ValueError("Degenerate zero-variance source point set")

    cov = (Y.T @ X) / float(len(src))
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3, dtype=np.float64)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[-1, -1] = -1.0
    R = U @ S @ Vt
    scale = float(np.sum(D * np.diag(S)) / var_s)
    t = mu_t - scale * (mu_s @ R.T)
    return {"scale": scale, "rotation": R, "translation": t}


def apply_sim3(points: np.ndarray, sim3: dict[str, Any]) -> np.ndarray:
    """Apply a Sim(3) similarity transformation {scale, rotation, translation} to 3D points."""
    pts = np.asarray(points, dtype=np.float64)
    s = float(sim3["scale"])
    R = np.asarray(sim3["rotation"], dtype=np.float64)
    t = np.asarray(sim3["translation"], dtype=np.float64)
    return s * (pts @ R.T) + t


def register_trimmed_icp_sim3(
    source: np.ndarray,
    target: np.ndarray,
    *,
    max_points: int = 8000,
    n_iters: int = 25,
    trim_fraction: float = 0.80,
) -> dict[str, Any]:
    """PCA initialization (4 proper sign disambiguations) + iterative trimmed-ICP Umeyama Sim(3)."""
    src = np.asarray(source, dtype=np.float64)
    tgt = np.asarray(target, dtype=np.float64)
    src_s = src[np.linspace(0, len(src) - 1, max_points, dtype=int)] if len(src) > max_points else src
    tgt_s = tgt[np.linspace(0, len(tgt) - 1, max_points, dtype=int)] if len(tgt) > max_points else tgt

    mu_s, mu_t = src_s.mean(axis=0), tgt_s.mean(axis=0)
    _, _, vt_s = np.linalg.svd(src_s - mu_s, full_matrices=False)
    _, _, vt_t = np.linalg.svd(tgt_s - mu_t, full_matrices=False)
    B_s, B_t = vt_s.T, vt_t.T
    if np.linalg.det(B_s) < 0:
        B_s[:, -1] *= -1.0
    if np.linalg.det(B_t) < 0:
        B_t[:, -1] *= -1.0

    rad_s = float(np.median(np.linalg.norm(src_s - mu_s, axis=1)))
    rad_t = float(np.median(np.linalg.norm(tgt_s - mu_t, axis=1)))
    s0 = rad_t / max(rad_s, 1e-9)

    tgt_tree = cKDTree(tgt_s)
    best_obj = float("inf")
    best_sim3: dict[str, Any] | None = None

    sign_flips = (
        np.diag([1.0, 1.0, 1.0]),
        np.diag([1.0, -1.0, -1.0]),
        np.diag([-1.0, 1.0, -1.0]),
        np.diag([-1.0, -1.0, 1.0]),
    )
    for S in sign_flips:
        R = B_t @ S @ B_s.T
        scale = s0
        t = mu_t - scale * (mu_s @ R.T)
        for _ in range(n_iters):
            cur = scale * (src_s @ R.T) + t
            d_st, idx_st = tgt_tree.query(cur)
            keep = d_st <= np.quantile(d_st, trim_fraction)
            if int(keep.sum()) < 10:
                break
            try:
                fit = fit_umeyama_sim3(src_s[keep], tgt_s[idx_st[keep]])
            except ValueError:
                break
            delta = (
                abs(fit["scale"] - scale)
                + float(np.linalg.norm(fit["translation"] - t))
                + float(np.linalg.norm(fit["rotation"] - R))
            )
            scale, R, t = fit["scale"], fit["rotation"], fit["translation"]
            if delta < 1e-6:
                break
        cur = scale * (src_s @ R.T) + t
        d1 = tgt_tree.query(cur)[0]
        d2 = cKDTree(cur).query(tgt_s)[0]
        obj = 0.5 * (
            float(np.sort(d1)[: max(1, int(len(d1) * trim_fraction))].mean())
            + float(np.sort(d2)[: max(1, int(len(d2) * trim_fraction))].mean())
        )
        if obj < best_obj:
            best_obj = obj
            best_sim3 = {
                "scale": float(scale),
                "rotation": R.tolist(),
                "translation": t.tolist(),
                "symmetric_trimmed_mean_m": obj,
            }

    assert best_sim3 is not None
    return best_sim3


def compute_geometry_metrics(
    predicted: np.ndarray,
    reference: np.ndarray,
    *,
    config: EvalConfig | None = None,
    ref_tree: cKDTree | None = None,
    ref_diag_m: float | None = None,
    workers: int = -1,
) -> dict[str, Any]:
    """Compute both absolute (mm) and scale-normalized (% diag) geometry metrics."""
    cfg = config or EvalConfig()
    pred = np.asarray(predicted, dtype=np.float64)
    ref = np.asarray(reference, dtype=np.float64)
    if len(pred) < 10:
        return {"status": "collapsed", "n_pred_points": int(len(pred))}

    orig_n = len(pred)
    sampled = (
        pred[np.linspace(0, orig_n - 1, cfg.max_eval_points, dtype=int)]
        if orig_n > cfg.max_eval_points
        else pred
    )
    if ref_tree is None:
        ref_tree = cKDTree(ref)
    if ref_diag_m is None:
        ref_diag_m = float(np.linalg.norm(ref.max(axis=0) - ref.min(axis=0)))
    diag_mm = max(ref_diag_m * 1000.0, 1e-9)

    ref_q = (
        ref[np.linspace(0, len(ref) - 1, cfg.max_ref_query_points, dtype=int)]
        if len(ref) > cfg.max_ref_query_points
        else ref
    )

    acc_d = ref_tree.query(sampled, workers=workers)[0]
    comp_d = cKDTree(sampled).query(ref_q, workers=workers)[0]

    acc_mm = float(acc_d.mean() * 1000.0)
    comp_mm = float(comp_d.mean() * 1000.0)
    cd_mm = 0.5 * (acc_mm + comp_mm)

    t_abs = cfg.fscore_abs_mm / 1000.0
    p_abs = float((acc_d <= t_abs).mean())
    r_abs = float((comp_d <= t_abs).mean())
    f_abs = 2.0 * p_abs * r_abs / (p_abs + r_abs + 1e-12)

    t_rel = cfg.fscore_rel_diag_frac * ref_diag_m
    p_rel = float((acc_d <= t_rel).mean())
    r_rel = float((comp_d <= t_rel).mean())
    f_rel = 2.0 * p_rel * r_rel / (p_rel + r_rel + 1e-12)

    return {
        "status": "ok",
        "chamfer_mm": cd_mm,
        "accuracy_mm": acc_mm,
        "completeness_mm": comp_mm,
        "f_score_5mm": f_abs,
        "n_cd_pct": cd_mm / diag_mm * 100.0,
        "n_acc_pct": acc_mm / diag_mm * 100.0,
        "n_comp_pct": comp_mm / diag_mm * 100.0,
        "f_score_1pct_diag": f_rel,
        "prec_1pct_diag": p_rel,
        "rec_1pct_diag": r_rel,
        "acc_p95_mm": float(np.quantile(acc_d, 0.95) * 1000.0),
        "acc_median_mm": float(np.median(acc_d) * 1000.0),
        "n_pred_points": int(orig_n),
        "n_ref_points": int(len(ref)),
        "ref_diag_m": float(ref_diag_m),
    }


def compute_organ_metrics(
    predicted: np.ndarray,
    reference: np.ndarray,
    ref_semantics: np.ndarray,
    *,
    config: EvalConfig | None = None,
    workers: int = -1,
) -> dict[str, Any]:
    """Organ-level Completeness & Recall breakdown on real TomatoPGT reconstruction references.

    Separates published stem labels (`PGT_STEM_LABELS = (2, 7)`) from foliage labels
    to quantitatively evaluate thin-stem preservation .
    """
    cfg = config or EvalConfig()
    pred = np.asarray(predicted, dtype=np.float64)
    ref = np.asarray(reference, dtype=np.float64)
    sem = np.asarray(ref_semantics, dtype=np.int32)
    if len(pred) < 10 or len(ref) != len(sem):
        return {}

    sampled = (
        pred[np.linspace(0, len(pred) - 1, cfg.max_eval_points, dtype=int)]
        if len(pred) > cfg.max_eval_points
        else pred
    )
    pred_tree = cKDTree(sampled)
    diag_m = max(float(np.linalg.norm(ref.max(axis=0) - ref.min(axis=0))), 1e-9)
    t_rel = cfg.fscore_rel_diag_frac * diag_m
    t_abs = cfg.fscore_abs_mm / 1000.0

    out: dict[str, Any] = {}
    groups = {
        "stem": np.isin(sem, PGT_STEM_LABELS),
        "foliage": np.isin(sem, PGT_FOLIAGE_LABELS),
    }
    for name, mask in groups.items():
        pts_g = ref[mask]
        if len(pts_g) == 0:
            continue
        if len(pts_g) > cfg.max_ref_query_points:
            pts_g = pts_g[np.linspace(0, len(pts_g) - 1, cfg.max_ref_query_points, dtype=int)]
        d = pred_tree.query(pts_g, workers=workers)[0]
        comp_mm = float(d.mean() * 1000.0)
        out[name] = {
            "completeness_mm": comp_mm,
            "n_comp_pct": comp_mm / (diag_m * 1000.0) * 100.0,
            "recall_5mm": float((d <= t_abs).mean()),
            "recall_1pct_diag": float((d <= t_rel).mean()),
            "n_ref_points": int(mask.sum()),
        }
    return out


def compute_phenotyping_traits(
    predicted: np.ndarray,
    reference: np.ndarray,
    *,
    vertical_axis: int | None = None,
    max_hull_points: int = 50_000,
) -> dict[str, Any]:
    """Compute downstream 3D plant phenotyping traits (Height, Canopy Width, Convex Hull Volume)
    and relative Absolute Percentage Errors (APE%) relative to the reference cloud.

    If `vertical_axis` is None (arbitrary orientation real plants), uses the reference
    cloud's fixed PCA basis so measurements are rotation-invariant and strictly aligned
    between predicted and reference clouds.
    """
    pred = np.asarray(predicted, dtype=np.float64)
    ref = np.asarray(reference, dtype=np.float64)
    if len(pred) < 10 or len(ref) < 10:
        return {"status": "collapsed"}

    if vertical_axis is not None:
        v_ax = int(vertical_axis)
        h_axes = [ax for ax in (0, 1, 2) if ax != v_ax]

        def _extract(pts: np.ndarray) -> dict[str, float]:
            h = float(pts[:, v_ax].max() - pts[:, v_ax].min())
            w = float(max(pts[:, h_axes[0]].max() - pts[:, h_axes[0]].min(), pts[:, h_axes[1]].max() - pts[:, h_axes[1]].min()))
            hp = pts[np.linspace(0, len(pts) - 1, max_hull_points, dtype=int)] if len(pts) > max_hull_points else pts
            try:
                vol = float(ConvexHull(hp).volume)
            except Exception:
                vol = float("nan")
            return {"height": h, "width": w, "hull_volume": vol}
    else:
        centered = ref - ref.mean(axis=0)
        _, vecs = np.linalg.eigh(np.cov(centered.T))
        basis = vecs[:, ::-1]

        def _extract(pts: np.ndarray) -> dict[str, float]:
            proj = pts @ basis
            h = float(proj[:, 0].max() - proj[:, 0].min())
            w = float(max(proj[:, 1].max() - proj[:, 1].min(), proj[:, 2].max() - proj[:, 2].min()))
            hp = pts[np.linspace(0, len(pts) - 1, max_hull_points, dtype=int)] if len(pts) > max_hull_points else pts
            try:
                vol = float(ConvexHull(hp).volume)
            except Exception:
                vol = float("nan")
            return {"height": h, "width": w, "hull_volume": vol}

    tr_ref = _extract(ref)
    tr_pred = _extract(pred)
    ape = {
        f"{k}_ape_pct": float(abs(tr_pred[k] - tr_ref[k]) / max(abs(tr_ref[k]), 1e-12) * 100.0)
        for k in ("height", "width", "hull_volume")
    }
    return {
        "status": "ok",
        "reference": tr_ref,
        "predicted": tr_pred,
        "ape": ape,
    }


def evaluate_point_cloud(
    predicted: np.ndarray,
    reference: np.ndarray,
    *,
    protocol: str = "U-Native",
    register_fn: Callable[..., dict[str, Any]] | None = None,
    ref_semantics: np.ndarray | None = None,
    vertical_axis: int | None = None,
    config: EvalConfig | None = None,
    ref_tree: cKDTree | None = None,
    ref_diag_m: float | None = None,
    workers: int = -1,
) -> dict[str, Any]:
    """End-to-end independent evaluation for a single method output cloud.

    Under `U-Native`, ALWAYS registers `predicted` independently to `reference`
    via `register_fn` (never reusing another method's alignment).
    Under `R-RefCam`, assumes `predicted` is already in reference camera coordinates.
    """
    cfg = config or EvalConfig()
    pred = np.asarray(predicted, dtype=np.float64)
    ref = np.asarray(reference, dtype=np.float64)
    if len(pred) < 100:
        return {"status": "collapsed", "n_pred_points": int(len(pred)), "protocol": protocol}

    if protocol == "U-Native" and cfg.independent_registration:
        reg = register_fn or register_trimmed_icp_sim3
        alignment = reg(pred, ref)
        aligned = apply_sim3(pred, alignment)
    else:
        alignment = {"scale": 1.0, "rotation": np.eye(3).tolist(), "translation": [0.0, 0.0, 0.0]}
        aligned = pred

    geom = compute_geometry_metrics(
        aligned,
        ref,
        config=cfg,
        ref_tree=ref_tree,
        ref_diag_m=ref_diag_m,
        workers=workers,
    )
    if geom.get("status") != "ok":
        return geom

    traits = compute_phenotyping_traits(
        aligned,
        ref,
        vertical_axis=vertical_axis,
        max_hull_points=cfg.max_hull_points,
    )
    organs = (
        compute_organ_metrics(aligned, ref, ref_semantics, config=cfg, workers=workers)
        if ref_semantics is not None
        else {}
    )
    return {
        **geom,
        "protocol": protocol,
        "alignment_scale": float(alignment["scale"]),
        "alignment_sym_trim_m": float(alignment.get("symmetric_trimmed_mean_m", float("nan"))),
        "traits": traits,
        "organs": organs,
    }
