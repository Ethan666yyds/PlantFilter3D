# PlantFilter3D

PlantFilter3D is a two-stage adaptive cross-view geometry filter for calibration-free 3D plant phenotyping. It processes predictions from frozen 3D foundation models such as VGGT, Pi3X, and DA3, and includes tools for evaluating geometry and canopy traits.

![PlantFilter3D pipeline](assets/pipeline.png)

## Overview

Silhouette depth interpolation can produce outlier points that inflate canopy convex-hull volumes. Local point density alone can make these outliers difficult to distinguish from thin stems.

1. **Stage 1 — 2D Silhouette Depth-Jump Gate** (`compute_2d_depth_grad_mask`): Severs 4-neighbor relative depth discontinuities ($\tau_g = 0.05$, with automatic $2\tau_g$ relaxation below 20% view foreground retention).
2. **Stage 2 — 3D Cross-View Voxel Bitmask Support** (`filter_3d_cross_view_support`): Quantizes 3D space using a quantile-normalized voxel size ($r = 0.015\,d_{\mathrm{rob}}$) and counts independent observing views across $3 \times 3 \times 3$ Moore neighborhoods via multi-word `uint64` bitwise-OR and hardware-style `popcount` in $O(N \log N)$ time under a single view-count-adaptive threshold ($\alpha = 0.15$, floor $= 3$).

---

## Installation

Requires Python 3.9+ with NumPy and SciPy.

```bash
python -m pip install -e .
```

---

## Quick Start

```python
from plantfilter3d import GeometryFilterConfig, run_adaptive_cross_view_filter

# Inputs from any frozen 3D depth or pointmap foundation model:
#   depth:        (V, H, W) float array of predicted scalar depths
#   fg_mask:      (V, H, W) boolean array of 2D plant foreground masks
#   points:       (N, 3) float array of unprojected foreground 3D points
#   view_ids:     (N,) int array of source camera indices in [0, V - 1]
#   pixel_vu:     (N, 2) int array of (row, col) pixel coordinates per point

cfg = GeometryFilterConfig(
    rel_grad_thresh=0.05,
    radius_frac=0.015,
    min_views_floor=3,
    min_views_alpha=0.15,
)

result = run_adaptive_cross_view_filter(
    points,
    view_ids,
    pixel_vu=pixel_vu,
    depth=depth,
    support_mask=fg_mask,
    config=cfg,
)
clean_points = result["points"]
```

---

## Results and tests

The [benchmark summaries](results/tables_data.json) contain the reported metrics. Run the [table script](scripts/print_paper_tables.py) to print Table II.

```bash
python3 scripts/print_paper_tables.py
```

Run the behavior tests with bytecode generation disabled.

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s tests -v
```

---

## Benchmark Datasets

The evaluation uses published reconstruction references from three public multi-view plant benchmarks.

- **TomatoWUR** (44 plants, 15 views/plant): van Marrewijk *et al.*, *Data in Brief*, vol. 61, Art. no. 111852, 2025.
- **TomatoPGT** (6 multi-view scans with stem labels, 67 views/scan): Nethala *et al.*, *Data in Brief*, vol. 66, Art. no. 112642, 2026.
- **GaussianPlant** (10 photographed physical artificial plants, 63–214 views/plant): Yang *et al.*, *arXiv:2512.14087*, 2025.

---

## License

Released under the [MIT License](LICENSE).
