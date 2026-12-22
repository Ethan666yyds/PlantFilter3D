"""Configuration dataclasses for two-stage cross-view filtering and 3D evaluation."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class GeometryFilterConfig:
    """Unified default operating point across all 180 benchmark runs (alpha = 0.15, floor = 3)."""

    rel_grad_thresh: float = 0.05
    grad_min_retain_frac: float = 0.20
    radius_frac: float = 0.015
    adaptive_min_views: bool = True
    min_views_floor: int = 3
    min_views_alpha: float = 0.15
    fixed_min_views: int = 3
    min_retain_point_frac: float = 0.15
    max_box_diag_mult: float = 10.0
    subsample_for_scale: int = 50_000


@dataclass(frozen=True)
class EvalConfig:
    """Independent Sim(3) registration and 3D geometric/phenotyping evaluation parameters."""

    independent_registration: bool = True
    max_eval_points: int = 300_000
    max_ref_query_points: int = 150_000
    max_hull_points: int = 50_000
    fscore_abs_mm: float = 5.0
    fscore_rel_diag_frac: float = 0.01
