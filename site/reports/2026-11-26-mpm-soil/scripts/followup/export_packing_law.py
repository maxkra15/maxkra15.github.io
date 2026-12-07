# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Collect the packing-law tests into data/packing_law.json.

    python export_packing_law.py --cloud <OSMO results folder> --local <packing-law folder> --case <examples/mpm_soil> --out <data dir>

Rod intrusion (B): predicted slopes per packing for the constant friction (archived literature sweeps, and with the
overpacking recovery), the packing law with the tabulated friction as critical-state friction and slopes k = 1-16,
and the packing-law calibrations. Plate intrusion (A): the closely packed media predicted from the loose packing's
friction with and without the law. Every number is read from the run records; nothing is simulated.
"""

import argparse
import json
from pathlib import Path

import numpy as np

MEDIA = {"sand": "sand", "glass_beads": "glass", "lhs1": "lhs1"}


def _sweep(path: Path):
    files = sorted(path.glob("sweep_*.json")) if path.is_dir() else [path]
    if not files or not files[0].is_file():
        return None
    r = json.loads(files[0].read_text())
    if "predicted_slope_N_per_m" in r:
        return {"packings": r["packings"], "slope_N_per_m": r["predicted_slope_N_per_m"],
                "parameters": r.get("parameters"), "numeric": {k: v for k, v in r.get("numeric_settings", {}).items()
                                                               if k in ("dt", "voxel_size", "volume_recovery_time")}}
    return {"packings": r["packings"], "slope_N_per_m": r["simulated_slope"], "parameters": r["spec"]["material"],
            "numeric": r["spec"].get("numeric", {})}


def _calibration(run: Path):
    summary = run / "calibration_summary.json"
    if not summary.is_file():
        return None
    record = json.loads(summary.read_text())
    workspace = next((p for p in sorted((run / "workspace").iterdir()) if p.is_dir()), None)
    out = {"acceptance": record.get("acceptance"), "termination": record.get("termination_reason"),
           "parameters": record.get("parameters")}
    if workspace is not None:
        state = json.loads((workspace / "run_state.json").read_text())
        reports = state.get("analysis_reports", {})
        out["numerical"] = {k: reports.get("numerical", {}).get(k) for k in ("passed", "tolerance")}
        out["identifiability"] = reports.get("identifiability")
        out["training_retest"] = reports.get("training_retest")
        out["validation"] = state.get("validation_report")
        out["elapsed_s"] = state.get("elapsed_s")
        batches = [json.loads(p.read_text()) for p in sorted((workspace / "batches").glob("*.json"))]
        names = ("mu_c", "packing_slope")
        out["search"] = [
            {"parameters": dict(zip(names, b["parameter_values"][i], strict=True)), "objective": b["objectives"][i],
             "max_error_scales": b["metrics"][i][1]}
            for b in batches if b["purpose"] == "train" for i in range(len(b["trial_ids"])) if b["valid_mask"][i]
        ]
        search = [b for b in batches if b["purpose"] == "train"]
        best = None
        for b in search:
            for i, trial in enumerate(b["trial_ids"]):
                if b["valid_mask"][i] and (best is None or b["objectives"][i] < best[0]):
                    values = np.ravel([e["trace"]["values"] for e in b["episode_records"] if e["trial_id"] == trial])
                    best = (b["objectives"][i], dict(zip(names, b["parameter_values"][i], strict=True)), values)
        if best is not None:
            out["best_search"] = {"objective": best[0], "parameters": best[1], "train_slopes": best[2].tolist()}
        retest = [b for b in batches if b["purpose"] == "training_retest"]
        validation = [b for b in batches if b["purpose"] == "validation"]
        if retest:
            out["train_slopes"] = np.ravel([e["trace"]["values"] for e in retest[0]["episode_records"]]).tolist()
        if validation:
            out["heldout_slopes"] = np.ravel([e["trace"]["values"] for e in validation[0]["episode_records"]]).tolist()
        qual = [b for b in batches if b["purpose"] == "qualification"]
        if len(qual) >= 2 and out["numerical"]["tolerance"]:
            tol = out["numerical"]["tolerance"]
            out["qualification_probes"] = [
                {"parameters": dict(zip(names, qual[0]["parameter_values"][i], strict=True)),
                 "max_change_scales": float(np.max(np.abs(np.ravel(qual[0]["features"][i])
                                                          - np.ravel(qual[1]["features"][i]))) / tol)}
                for i in range(len(qual[0]["trial_ids"]))
            ]
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cloud", type=Path, required=True)
    parser.add_argument("--local", type=Path, required=True)
    parser.add_argument("--case", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    data = json.loads((args.case / "data" / "ruck2025_intrusion.json").read_text())
    out = {"schema": "mpm-soil-report/packing-law/1", "law": {
        "friction": "mu = mu_c + k (phi - phi_c), with phi = phi_0 / Jp bounded below by min(phi_0, phi_c)",
        "dilatancy": "tan psi = k max(phi - phi_c, 0)", "critical_packing": "phi_c of Ruck et al. per medium"},
        "rod": {}, "plate": {}}
    for medium, short in MEDIA.items():
        spec = data["media"][medium]
        entry = {"critical_fraction": spec["critical_fraction"], "friction_deg": spec["friction_deg"], "sweeps": {}}
        entry["sweeps"]["constant"] = _sweep(args.cloud / f"rod-{short}-lit3")
        for name, folder in ((f"constant_recovery", f"rod-{short}-lit-vr05"), ("law_k4", f"rodlaw-{short}-k4"),
                             ("law_k4_recovery", f"rodlaw-{short}-k4-vr05")):
            if (args.cloud / folder).is_dir():
                entry["sweeps"][name] = _sweep(args.cloud / folder)
        for k in (1, 2, 8, 16):
            if (args.cloud / f"rodlaw-{short}-k{k}").is_dir():
                entry["sweeps"][f"law_k{k}"] = _sweep(args.cloud / f"rodlaw-{short}-k{k}")
        local = args.local / "out" / f"{short}_k4.json"
        if local.is_file() and "law_k4" not in entry["sweeps"]:
            entry["sweeps"]["law_k4"] = _sweep(local)
        entry["calibrations"] = {}
        for suffix, design in (("cal", "0.5 ms, mu_c 0.35-0.8, k 1-20"), ("cal2", "0.25 ms, mu_c 0.35-0.75, k 1-12"),
                               ("cal3", "0.25 ms, mu_c 0.35-0.65, k 1-8")):
            folder = args.cloud / f"rodlaw-{short}-{suffix}"
            if folder.is_dir():
                record = _calibration(folder)
                if record is not None:
                    entry["calibrations"][suffix] = {"design": design, **record}
        out["rod"][medium] = {k: v for k, v in entry.items() if v is not None}
    def plate(r):
        return {"medium": r["medium"], "parameters": r["parameters"], "rmse_N_per_cm3": r["rmse_N_per_cm3"],
                "measured": r["measured"], "predicted": r["predicted"], "points": r["points"]}

    archive = args.case / "archive"
    for medium, short in (("poppy_seeds_CP", "poppy"), ("glass_0p3mm_CP", "glass")):
        for kind, name in (("literature", f"rft_sweep_literature_{medium}.json"),
                           ("calibrated_constant", f"rft_sweep_calibrated_{medium}.json")):
            if (archive / name).is_file():
                out["plate"][f"{short}_CP_{kind}"] = plate(json.loads((archive / name).read_text()))
    for path in sorted((args.local / "rft").glob("*_CP_*.json")):
        if path.name.endswith(".params.json"):
            continue
        out["plate"][path.stem] = plate(json.loads(path.read_text()))
    path = args.out / "packing_law.json"
    path.write_text(json.dumps(out, allow_nan=False) + "\n")
    print(f"wrote {path} ({path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
