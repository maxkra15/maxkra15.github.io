# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Collect the column-collapse diagnostics into data/collapse_diagnostics.json.

    python export_collapse_diagnostics.py <diagnostics folder> <data dir>

The folder holds the outputs of collapse_diag.py (``out/<variant>.json``) and sliding_layer.py
(``out/sliding_layer.json``). Every number is read from those records; nothing is simulated.
"""

import json
import sys
from pathlib import Path

import numpy as np

LABELS = {
    "base": "default numerics (as calibrated)",
    "tight": "solver tolerance 1e-7, up to 5000 iterations",
    "dt2": "half the time step (0.125 ms)",
    "fine": "half the voxel size (1.25 mm) and time step",
    "vr05": "overpacking recovery, 0.05 s",
    "vr10": "overpacking recovery, 0.1 s",
    "vr05_long": "overpacking recovery, 0.05 s, to 1 s",
    "vr05_dt2": "overpacking recovery, 0.05 s, half the time step",
    "fine_vr05": "overpacking recovery, 0.05 s, half the voxel size and time step",
    "vr02p": "overpacking recovery, 0.02 s, particle measurement",
    "strainP1d": "P1d strain basis",
    "strainQ1": "Q1 strain basis",
    "strainPIC8": "particle strain basis (pic8)",
    "pic": "PIC transfer",
    "gimp": "GIMP integration",
    "colliderQ1": "Q1 collider basis",
    "colliderPIC": "particle collider basis",
    "colliderPIC_vr05": "particle collider basis with overpacking recovery",
    "floor10": "floor friction 10",
}


SPACING = 0.00125
OUTLINE_VARIANTS = ("base", "vr05", "fine_vr05")
RUNOUT_TIMES = ("0.1096", "0.1726", "0.2355", "0.3355", "0.6075")


def _outline(x, z, bin_width=0.0025):
    """Free surface [m]: the top particle of each 2.5 mm bin plus half a particle spacing."""
    index = np.floor(np.asarray(x) / bin_width).astype(int)
    top = np.full(index.max() + 1, -np.inf)
    np.maximum.at(top, index, np.asarray(z))
    keep = np.isfinite(top)
    return {"x_m": np.round((np.flatnonzero(keep) + 0.5) * bin_width, 5).tolist(),
            "z_m": np.round(top[keep] + 0.5 * SPACING, 5).tolist()}


def _front(x, z, spacing=SPACING, min_height=0.0015, max_gap=3):
    """Runout [m] as scored by the case: the far edge of the deposit at least one rod thick."""
    index = np.floor(np.asarray(x) / spacing).astype(np.int64)
    top = np.full(index.max() + 1, -np.inf)
    np.maximum.at(top, index, np.asarray(z))
    thick = np.flatnonzero(top + 0.5 * spacing >= min_height)
    front = thick[0]
    for b in thick[1:]:
        if b - front > max_gap + 1:
            break
        front = b
    return float((front + 1) * spacing)


def _series(run, key):
    return [[round(s["t"], 4), round(float(s[key]), 5)] for s in run["series"] if key in s]


def main(folder: Path, data: Path):
    out = {"schema": "mpm-soil-report/collapse-diagnostics/1", "friction": 0.373, "variants": {}}
    for name, label in LABELS.items():
        path = folder / "out" / f"{name}.json"
        if not path.is_file():
            continue
        run = json.loads(path.read_text())
        last = {s["t"]: s for s in run["series"]}
        at = lambda t: min(last, key=lambda u: abs(u - t))  # noqa: E731
        s06 = last[at(0.6)]
        out["variants"][name] = {
            "label": label,
            "numeric_overrides": run["variant"].get("numeric", {}),
            "floor_friction": run["variant"].get("floor_friction", 1.0),
            "deposit": {k: run["scores"]["deposit"][k] for k in ("objective", "max_error")},
            "flow": {k: run["scores"]["flow"][k] for k in ("objective", "max_error")},
            "early_front_error_scales": float(np.ravel(run["scores"]["flow"]["errors_scales"])[9]),
            "final_runout_m": run["final_runout_m"],
            "area_change_pct_at_0p6s": round(100 * (s06["area_cm2"] / 200.0 - 1.0), 2),
            "farthest_particle_m_at_0p6s": s06["farthest_particle"],
            "p99_speed_m_per_s_at_0p6s": s06["p99_speed"],
            "area_cm2": _series(run, "area_cm2"),
            "farthest_particle_m": _series(run, "farthest_particle"),
            "p99_speed_m_per_s": _series(run, "p99_speed"),
            "nn_median_rel": _series(run, "nn_median_rel"),
        }
        if name in OUTLINE_VARIANTS:
            profiles = run["profiles"]
            spacing = run["spacing"]
            out["variants"][name]["outlines"] = {
                key: _outline(profiles[key]["x"], profiles[key]["z"]) for key in ("0.1090", "0.2350", "0.6070")
            }
            out["variants"][name]["runout_m"] = {
                key: _front(profiles[key]["x"], profiles[key]["z"], spacing=spacing) for key in RUNOUT_TIMES
            }
    vel = folder / "out" / "base_vel.json"
    if vel.is_file():
        snap = json.loads(vel.read_text())["velocity_snapshots"]["0.6000"]
        x, z, vx, vz = (np.asarray(snap[k]) for k in ("x", "z", "vx", "vz"))
        speed = np.hypot(vx, vz)
        index = np.floor(x / 0.0025).astype(int)
        top = np.full(index.max() + 1, -np.inf)
        np.maximum.at(top, index, z)
        moving = speed > 0.05
        front = x > 0.5
        out["moving_at_0p6s"] = {
            "fraction_faster_than_5cm_per_s": float(moving.mean()),
            "surface_layer": {
                "x_range_m": [float(np.percentile(x[moving & ~front], 5)), float(np.percentile(x[moving & ~front], 95))],
                "median_depth_below_surface_mm": float(1000 * np.median((top[index] - z)[moving & ~front])),
            },
            "front_monolayer": {
                "particles": int(front.sum()),
                "median_thickness_mm": float(1000 * np.median(top[index][front] + 0.000625)),
                "median_speed_m_per_s": float(np.median(speed[front])),
            },
        }
    sliding = folder / "out" / "sliding_layer.json"
    if sliding.is_file():
        out["sliding_layer"] = json.loads(sliding.read_text())
    path = data / "collapse_diagnostics.json"
    path.write_text(json.dumps(out, allow_nan=False) + "\n")
    print(f"wrote {path} ({path.stat().st_size} bytes), {len(out['variants'])} variants")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
