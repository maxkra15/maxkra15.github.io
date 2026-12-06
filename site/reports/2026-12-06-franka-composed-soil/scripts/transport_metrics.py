"""Score signed volume and the two parts of a physically generated target.

Run on a policy endpoint archive and its frozen demonstration reference archive.
All maps are in metres on the full 56 x 70 cm tabletop. Only the demonstration
supplies the intermediate surface used to define the two regions.
"""

import argparse
import json
from pathlib import Path

import numpy as np


def signed_volume_coverage(requested, achieved, cell_area):
    """Return target volume, correctly placed volume, and excess, in mL."""
    correct = np.minimum(requested, achieved).sum() * cell_area * 1e6
    wanted = requested.sum() * cell_area * 1e6
    excess = np.maximum(achieved - requested, 0).sum() * cell_area * 1e6
    return {
        "requested_ml": float(wanted),
        "matched_ml": float(correct),
        "excess_ml": float(excess),
        "coverage": float(correct / wanted) if wanted > 0 else None,
    }


def evaluate(initial, first, target, achieved):
    delta = target - initial
    moved = achieved - initial
    cell_area = 0.56 * 0.70 / delta.size
    cut = signed_volume_coverage(np.maximum(-delta, 0), np.maximum(-moved, 0), cell_area)
    fill = signed_volume_coverage(np.maximum(delta, 0), np.maximum(moved, 0), cell_area)
    # The final target distinguishes removed and deposited material. Attribute only
    # cells with at least a 1 mm requested change to the pass that changed them most.
    significant = np.abs(delta) >= 0.001
    first_dominates = np.abs(first - initial) >= np.abs(target - first)
    progress = []
    areas = []
    for mask in (significant & first_dominates, significant & ~first_dominates):
        areas.append(int(mask.sum()))
        initial_error = np.abs(delta[mask]).sum()
        final_error = np.abs((achieved - target)[mask]).sum()
        progress.append(float(1 - final_error / initial_error) if initial_error > 0 else None)
    qualified = all(count >= 2 for count in areas)
    return {
        "cut": cut,
        "fill": fill,
        "pass_cells": areas,
        "pass_error_reduction": progress,
        "both_passes_resolved": qualified,
        "both_passes_improved_55pct": bool(qualified and min(progress) >= 0.55),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("endpoints", type=Path)
    parser.add_argument("--reference", type=Path, required=True, help="Frozen target maps and measured intermediate surfaces.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with np.load(args.endpoints, allow_pickle=False) as archive, np.load(args.reference, allow_pickle=False) as ref:
        ids = archive["case_id"]
        ref_ids = ref["case_id"]
        if len(set(ref_ids)) != len(ref_ids) or len(set(ids)) != len(ids):
            raise ValueError("Expected distinct case IDs in each archive")
        by_id = {int(i): row for row, i in enumerate(ref_ids)}
        rows = [by_id[int(i)] for i in ids]
        target = archive["target"]
        np.testing.assert_allclose(ref["target"][rows], target, rtol=0, atol=1e-7)
        maps = [archive["initial_surface"], ref["first_pass_surface"][rows], target, archive["final_surface"]]
        maps = [np.asarray(height, dtype=np.float64) for height in maps]
        if len(maps[0].shape) != 3 or any(m.shape != maps[0].shape or not np.isfinite(m).all() for m in maps):
            raise ValueError("Expected finite matching [case, y, x] height maps")
        if len(ids) != len(maps[0]):
            raise ValueError("Expected one case ID per aligned set of maps")
        cases = [{"case_id": int(key), **evaluate(*points)} for key, *points in zip(ids, *maps)]
    summary = {
        "cases": len(cases),
        "resolved_both": sum(c["both_passes_resolved"] for c in cases),
        "improved_both": sum(c["both_passes_improved_55pct"] for c in cases),
    }
    for part in ("cut", "fill"):
        total = sum(c[part]["requested_ml"] for c in cases)
        summary[f"{part}_volume_coverage"] = sum(c[part]["matched_ml"] for c in cases) / total if total else None
    args.output.write_text(json.dumps({"summary": summary, "cases": cases}, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
