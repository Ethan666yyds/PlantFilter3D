"""Print the paper's cross-platform benchmark summary tables from `results/tables_data.json`."""
from __future__ import annotations

import json
from pathlib import Path


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    data = json.loads((root / "results/tables_data.json").read_text(encoding="utf-8"))

    print("=== TABLE II: Main Cross-Platform Results (alpha = 0.15, floor = 3) ===")
    header = f"{'Platform':15s} {'Backbone':8s} {'Method':22s} {'nCD (%)':>8s} {'F@1% (%)':>9s} {'Stem R5 (%)':>12s} {'Vol APE (%)':>12s}"
    print(header)
    print("-" * len(header))
    for r in data["table2"]:
        sr = f"{r['sr5']:.1f}" if r["ds"] == "tomatopgt" and r["sr5"] is not None else "—"
        print(
            f"{r['ds_name']:15s} {r['bb']:8s} {r['lbl_plain']:22s} "
            f"{r['ncd']:8.3f} {r['f1']:9.1f} {sr:>12s} {r['vol_ape']:12.1f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
