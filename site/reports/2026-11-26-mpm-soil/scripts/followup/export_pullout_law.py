# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Collect the pull-out runs with the packing law into data/pullout_packing_law.json.

    python export_pullout_law.py <folder with the pullout_law_sweep.py outputs> <out.json>

Reads constant.json and the four law runs k3_c059, k3_c057, k4_c059 and k4_c057 (k = 3 or 4, phi_c = 0.59 or 0.57),
and keeps per rod the measured and predicted peak force. Nothing is simulated.
"""

import json
import sys
from pathlib import Path

RUNS = ("constant", "k3_c059", "k3_c057", "k4_c059", "k4_c057")


def main(folder: Path, out: Path):
    runs = {}
    for name in RUNS:
        r = json.loads((folder / f"{name}.json").read_text())
        runs[name] = {
            "packing_law": r["packing_law"],
            "parameters": r["parameters"],
            "numeric_settings": r["numeric_settings"],
            "predicted_N": r["predicted_N"],
            "normalized_error": r["normalized_error"],
            "rmse_N": r["rmse_N"],
            "normalized_rmse": r["normalized_rmse"],
            "wall_seconds": r["wall_seconds"],
        }
    first = json.loads((folder / "constant.json").read_text())
    record = {
        "schema": "mpm-soil-report/pullout-packing-law/1",
        "description": "Rod pull-out (Douglas et al. 2026): peak forces of the 15 straight rods predicted with the "
        "constant friction and with the packing law, without fitting. The law takes the tilt-table friction as "
        "critical-state friction and phi_0 = bulk density / 2650 kg/m^3 (grain density assumed).",
        "geometries": first["geometries"],
        "measured_N": first["measured_N"],
        "std_N": first["std_N"],
        "runs": runs,
    }
    out.write_text(json.dumps(record, indent=1) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
