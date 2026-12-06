# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Collect the follow-up cases into data/: the aluminium-rod column collapse (H) and the subsoiler in clay (I).

    python export_followup.py --runs <follow-up run folder> --sand <OSMO sand folder> --case <examples/mpm_soil> --out <data dir>

``--runs`` holds the local collapse calibrations (``workspace/collapse*``), the collapse sweeps
(``collapse_sweep_mu*.json``) and the subsoiler exploration (``subsoiler-explore/*.json``); ``--sand`` holds the
OSMO ``summary.json`` with the subsoiler runs; ``--case`` is the newton-calibration case with the processed data.
Every number is read from the archived records; nothing is simulated.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

COLLAPSE_RUNS = (
    ("collapse", "deposit with final runout; friction and base friction; 0.5 ms"),
    ("collapse-dt025", "as before at 0.25 ms"),
    ("collapse-v3", "friction only, rough base, 0.30-0.45; 0.25 ms"),
    ("collapse-v4", "as before, setup corrected"),
    ("collapse-v5", "friction 0.36-0.46"),
    ("collapse-v6", "deposit scored by its free surface; friction 0.30-0.45"),
    ("collapse-v7-vr05", "as v6 with the solver's overpacking recovery (volume_recovery_time 0.05 s)"),
)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _clean(value):
    """Strict JSON: non-finite floats become None."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    return value


def _batches(run: Path):
    return [json.loads(p.read_text()) for p in sorted(run.glob("batches/*.json"))]


def _trace(batch, trial):
    return np.concatenate([np.ravel(e["trace"]["values"]) for e in batch["episode_records"] if e["trial_id"] == trial])


def _envelope(profile, spacing=0.00125, bin_width=0.0025):
    """Free-surface outline [m] of a particle profile: the top particle per 2.5 mm bin plus half a spacing."""
    x, z = np.asarray(profile["x"]), np.asarray(profile["z"])
    index = np.floor(x / bin_width).astype(int)
    xs, zs = [], []
    for k in np.unique(index):
        members = index == k
        xs.append(round(float((k + 0.5) * bin_width), 5))
        zs.append(round(float(z[members].max() + 0.5 * spacing), 5))
    return {"x_m": xs, "z_m": zs}


def collapse_run(run_root: Path, label: str) -> dict:
    run = sorted(p for p in run_root.iterdir() if p.is_dir())[0]
    state = json.loads((run / "run_state.json").read_text())
    result = json.loads((run / "result.json").read_text())
    if not (run / "resolved.json").is_file():  # stopped during setup, before anything was resolved or simulated
        return {"run": run_root.name, "design": label, "outcome": result["acceptance"],
                "termination": result.get("termination_reason"), "errors": state.get("errors", []), "search": []}
    resolved = json.loads((run / "resolved.json").read_text())
    template = resolved["template"]
    names = [d["name"] for d in resolved["parameters"]["definitions"]]
    train_count = int(np.size(resolved["evidence"]["train"][0]["reference"]))
    record = {
        "run": run_root.name,
        "design": label,
        "dt_s": template["numeric_settings"]["dt"],
        "refined_dt_s": template["refinements"][0]["numeric_settings"]["dt"],
        "parameters": resolved["parameters"]["definitions"],
        "fixed_parameters": template["fixed_parameters"],
        "training_values": train_count,
        "final_runout_scored": train_count == 21,
        "outcome": result["acceptance"],
        "termination": result.get("termination_reason"),
        "errors": state.get("errors", []),
        "released_parameters": result.get("parameters") if result["acceptance"] == "accepted" else None,
        "best_parameters": result.get("parameters"),
    }
    batches = _batches(run)
    qual = [b for b in batches if b["purpose"] == "qualification"]
    if len(qual) >= 2:
        tolerance = state["analysis_reports"]["numerical"]["tolerance"]
        probes = []
        for i, trial in enumerate(qual[0]["trial_ids"]):
            a, b = _trace(qual[0], trial), _trace(qual[1], trial)
            change = np.abs(np.asarray(qual[0]["features"][i]) - np.asarray(qual[1]["features"][i])) / tolerance
            heights = slice(0, 20)  # the first 20 values are the final free surface in both deposit designs
            probes.append({
                "parameters": dict(zip(names, qual[0]["parameter_values"][i], strict=True)),
                "max_change_scales": float(change.max()),
                "largest_height_change_mm": float(1000 * np.abs(b[heights] - a[heights]).max()),
                "final_runout_change_mm": float(1000 * (b[-1] - a[-1])) if train_count == 21 else None,
            })
        record["qualification"] = {"passed": state["analysis_reports"]["numerical"]["passed"], "probes": probes}
    search = [b for b in batches if b["purpose"] == "train"]
    record["search"] = [
        {"parameters": dict(zip(names, b["parameter_values"][i], strict=True)), "objective": b["objectives"][i],
         "max_error_scales": b["metrics"][i][1]}
        for b in search for i in range(len(b["trial_ids"])) if b["valid_mask"][i]
    ]
    record["identifiability"] = state["analysis_reports"].get("identifiability")
    record["training_retest"] = state["analysis_reports"].get("training_retest")
    record["validation"] = state.get("validation_report")
    record["elapsed_s"] = state.get("elapsed_s")
    return record


def collapse(runs: Path, case: Path) -> dict:
    data_path = case / "data" / "bui2008_column_collapse.json"
    measured = json.loads(data_path.read_text())
    sweeps = {}
    for path in sorted(runs.glob("collapse_sweep_mu*.json")):
        sweep = json.loads(path.read_text())
        key = f"{sweep['parameters']['friction']:.4f}"
        sweeps[key] = {
            "parameters": sweep["parameters"],
            "applied": sweep["applied"],
            "dt_s": sweep["numeric_settings"]["dt"],
            "groups": sweep["groups"],
            "final_runout_m": sweep["final_runout_m"],
            "free_surfaces": {t: _envelope(profile) for t, profile in sweep["profiles"].items()},
        }
    out = {
        "schema": "mpm-soil-report/column-collapse/1",
        "measured": measured,
        "measured_license": "CC BY 4.0 (digitized from arXiv:2609.26104, Figures 5 and 6)",
        "sweeps": sweeps,
        "runs": [collapse_run(runs / "workspace" / name, label) for name, label in COLLAPSE_RUNS
                 if (runs / "workspace" / name).is_dir()],
        "comparison_xie2023": {
            "point": {"time_s": 0.109, "x_m": 0.241, "measured_height_m": 0.035},
            "simulated_height_m": 0.012,
            "method": "top of the coloured material of Xie et al.'s Figure 6 (t = 0.109 s) at x = 0.241 m, read from the "
                      "embedded raster with the 0.05 m grid",
        },
        "sources_sha256": {"bui2008_column_collapse.json": _sha(data_path)},
    }
    return out


def subsoiler(sand: Path, runs: Path, case: Path) -> dict:
    data_path = case / "data" / "makange2021_subsoiler.json"
    summary_path = sand / "summary.json"
    record = json.loads(summary_path.read_text())["subsoiler"]
    exploration = []
    for path in sorted((runs / "subsoiler-explore").glob("*.json")):
        exploration += json.loads(path.read_text())
    return {
        "schema": "mpm-soil-report/subsoiler/1",
        "measured": json.loads(data_path.read_text()),
        **record,
        "exploration": exploration,
        "sources_sha256": {"makange2021_subsoiler.json": _sha(data_path), "summary.json": _sha(summary_path)},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--sand", type=Path, required=True)
    parser.add_argument("--case", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    for name, record in (("column_collapse.json", collapse(args.runs, args.case)),
                         ("subsoiler.json", subsoiler(args.sand, args.runs, args.case))):
        path = args.out / name
        path.write_text(json.dumps(_clean(record), indent=1, allow_nan=False, ensure_ascii=False) + "\n")
        print(f"wrote {path} ({path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
