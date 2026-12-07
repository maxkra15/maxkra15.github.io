# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Rod pull-out (C) with the packing law: predicted peak forces of the 15 straight rods, without fitting.

    python pullout_law_sweep.py <out.json> [k phi_c]

Without k, the constant friction of the case's literature prediction. With k and phi_c, the packing law with the
tilt-table friction as critical-state friction and the initial packing phi_0 = bulk density / 2650 kg/m^3 (quartz
grains; the grain density is assumed, as is phi_c). Everything else is the case's literature setup. Set
NEWTON_CALIBRATION to a newton-calibration checkout. The runs of 7 December 2026 used Newton's attribute names of that
day (mpm:packing_dilatancy, mpm:packing_fraction, mpm:critical_packing_fraction); this copy uses the names proposed to
Newton (mpm:solid_fraction_slope, mpm:solid_fraction, mpm:solid_fraction_critical), with the same law.
"""

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.environ.get("NEWTON_CALIBRATION", "."))  # a newton-calibration checkout

import examples.mpm_soil.rod_pullout.backend as backend  # noqa: E402
from examples.mpm_soil.rod_pullout import run as case  # noqa: E402
from examples.mpm_soil.rod_pullout.protocol import literature_parameters, load_dataset  # noqa: E402

GRAIN_DENSITY = 2650.0


def main(out, k=None, phi_c=None):
    dataset = load_dataset()
    phi_0 = float(dataset["sand"]["bulk_density"]) / GRAIN_DENSITY
    if k is not None:
        original = backend.simulate_vertical_pullout

        def with_law(worlds, numeric, **kwargs):
            for world in worlds:
                world.update(solid_fraction_slope=float(k), solid_fraction=phi_0, solid_fraction_critical=float(phi_c))
            return original(worlds, numeric, **kwargs)

        backend.simulate_vertical_pullout = with_law
    result = case.sweep(literature_parameters(dataset), Path(out))
    result["packing_law"] = None if k is None else {"k": float(k), "phi_c": float(phi_c), "phi_0": phi_0,
                                                    "grain_density_assumed": GRAIN_DENSITY}
    Path(out).write_text(json.dumps(result) + "\n")
    ratios = [p / m for p, m in zip(result["predicted_N"], result["measured_N"], strict=True)]
    print(Path(out).stem, "normalized RMSE %.2f" % result["normalized_rmse"],
          "| predicted/measured %.2f-%.2f" % (min(ratios), max(ratios)))


if __name__ == "__main__":
    args = sys.argv[1:]
    main(args[0], *(float(a) for a in args[1:3]))
