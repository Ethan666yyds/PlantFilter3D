"""PlantFilter3D: Two-stage adaptive cross-view geometry filter and 3D phenotyping evaluation."""
from .config import EvalConfig, GeometryFilterConfig
from .geometry_filter import (
    compute_2d_depth_grad_mask,
    compute_adaptive_min_views,
    compute_local_voxel_counts,
    estimate_pinhole_intrinsics_from_local_points,
    filter_2d_reprojection_consensus,
    filter_3d_cross_view_support,
    filter_ror,
    filter_sor,
    run_adaptive_cross_view_filter,
)
from .evaluation import (
    PGT_FOLIAGE_LABELS,
    PGT_STEM_LABELS,
    apply_sim3,
    compute_geometry_metrics,
    compute_organ_metrics,
    compute_phenotyping_traits,
    evaluate_point_cloud,
    fit_umeyama_sim3,
    register_trimmed_icp_sim3,
)

__all__ = [
    "EvalConfig",
    "GeometryFilterConfig",
    "PGT_FOLIAGE_LABELS",
    "PGT_STEM_LABELS",
    "apply_sim3",
    "compute_2d_depth_grad_mask",
    "compute_adaptive_min_views",
    "compute_geometry_metrics",
    "compute_local_voxel_counts",
    "compute_organ_metrics",
    "compute_phenotyping_traits",
    "estimate_pinhole_intrinsics_from_local_points",
    "evaluate_point_cloud",
    "filter_2d_reprojection_consensus",
    "filter_3d_cross_view_support",
    "filter_ror",
    "filter_sor",
    "fit_umeyama_sim3",
    "register_trimmed_icp_sim3",
    "run_adaptive_cross_view_filter",
]
