"""Behavior tests for PlantFilter3D two-stage cross-view filtering and Sim(3) evaluation."""
from __future__ import annotations

import unittest
import numpy as np

from plantfilter3d import (
    GeometryFilterConfig,
    apply_sim3,
    compute_2d_depth_grad_mask,
    compute_adaptive_min_views,
    compute_phenotyping_traits,
    filter_3d_cross_view_support,
    fit_umeyama_sim3,
    register_trimmed_icp_sim3,
    run_adaptive_cross_view_filter,
)


class TestPlantFilter3D(unittest.TestCase):
    def test_adaptive_min_views_scaling(self) -> None:
        self.assertEqual(compute_adaptive_min_views(15, floor=3, alpha=0.15), 3)
        self.assertEqual(compute_adaptive_min_views(63, floor=3, alpha=0.15), 10)
        self.assertEqual(compute_adaptive_min_views(67, floor=3, alpha=0.15), 11)
        self.assertEqual(compute_adaptive_min_views(214, floor=3, alpha=0.15), 33)

    def test_stage1_depth_jump_gate_and_seedling_safeguard(self) -> None:
        depth = np.ones((2, 8, 8), dtype=np.float64) * 1.5
        mask = np.ones((2, 8, 8), dtype=bool)
        # Inject a 30% silhouette jump at pixel (4, 4) in view 0
        depth[0, 4, 4] = 2.1
        keep = compute_2d_depth_grad_mask(depth, mask, rel_grad_thresh=0.05, min_retain_frac=0.20)
        self.assertFalse(bool(keep[0, 4, 4]))
        self.assertTrue(bool(keep[0, 0, 0]))
        self.assertTrue(bool(keep[1].all()))

    def test_stage2_multiword_bitmask_separates_dense_flyers_from_thin_stem(self) -> None:
        rng = np.random.default_rng(0)
        # True slender stem along z in [0, 0.02] observed sparsely across 80 distinct cameras (V = 80 > 64!)
        v_stem = np.arange(80, dtype=np.int32)
        stem_pts = np.column_stack([
            rng.normal(0.0, 0.001, size=80),
            rng.normal(0.0, 0.001, size=80),
            np.linspace(0.0, 0.02, 80),
        ])
        # Coherent multi-view leaf surfaces at z = +/-0.4 observed across the 80 views
        angles = np.linspace(0.0, 2.0 * np.pi, 400, endpoint=False)
        canopy_pts = np.column_stack([
            0.25 * np.cos(angles) + rng.normal(0.0, 0.002, size=400),
            0.25 * np.sin(angles) + rng.normal(0.0, 0.002, size=400),
            np.where(np.arange(400) < 200, 0.35, -0.35) + rng.normal(0.0, 0.002, size=400),
        ])
        canopy_vids = np.arange(400, dtype=np.int32) % 80

        # Locally VERY DENSE flyer cluster (120 points!) stacked from only 3 adjacent cameras (views 0, 1, 2)
        flyer_pts = np.array([1.2, 1.2, 1.2]) + rng.normal(0.0, 0.0005, size=(120, 3))
        flyer_vids = np.arange(120, dtype=np.int32) % 3

        pts = np.vstack([stem_pts, canopy_pts, flyer_pts])
        vids = np.concatenate([v_stem, canopy_vids, flyer_vids])

        cfg = GeometryFilterConfig(min_views_alpha=0.15, min_views_floor=3, radius_frac=0.015)
        res = run_adaptive_cross_view_filter(pts, vids, config=cfg, enable_2d_grad=False, enable_3d_support=True)
        keep = res["keep_mask"]

        self.assertFalse(res["support_3d_info"]["annealed"])
        self.assertEqual(res["support_3d_info"]["effective_min_views"], 12)
        self.assertGreater(keep[:80].mean(), 0.95)
        self.assertEqual(int(keep[-120:].sum()), 0)

    def test_stage2_annealing_safeguard_under_pose_drift(self) -> None:
        rng = np.random.default_rng(7)
        # Disjoint drifted points where <15% meet m_min = 6 (V = 40)
        pts = rng.uniform(-0.5, 0.5, size=(300, 3))
        vids = np.arange(300, dtype=np.int32) % 40
        keep, info = filter_3d_cross_view_support(pts, vids, min_views_alpha=0.15, min_views_floor=3)
        self.assertTrue(info["annealed"])
        self.assertEqual(info["target_min_views"], 6)
        self.assertEqual(info["effective_min_views"], 2)

    def test_sim3_registration_and_hull_trait_recovery(self) -> None:
        from plantfilter3d import evaluate_point_cloud

        rng = np.random.default_rng(42)
        ref = rng.uniform(-0.25, 0.25, size=(600, 3))
        pred_clean = apply_sim3(ref, {"scale": 0.5, "rotation": np.eye(3), "translation": np.array([-0.25, 0.15, -0.5])})

        est = register_trimmed_icp_sim3(pred_clean, ref)
        aligned = apply_sim3(pred_clean, est)
        traits = compute_phenotyping_traits(aligned, ref)
        self.assertEqual(traits["status"], "ok")
        self.assertLess(traits["ape"]["hull_volume_ape_pct"], 1.0)
        self.assertAlmostEqual(fit_umeyama_sim3(pred_clean, ref)["scale"], 2.0, places=5)

        # Verify public end-to-end `evaluate_point_cloud()` entry point on a 120-point cloud
        res_e2e = evaluate_point_cloud(pred_clean[:120], ref[:120])
        self.assertEqual(res_e2e["status"], "ok")
        self.assertEqual(res_e2e["traits"]["status"], "ok")
        self.assertLess(res_e2e["n_cd_pct"], 0.1)


if __name__ == "__main__":
    unittest.main()
