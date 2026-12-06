"""Repeat the column-collapse calibration (design v6) with the solver's volume recovery enabled.

    python calibrate_vr.py <workspace> [volume_recovery_time]

Same parameters, bounds, grid, training (final free surface) and held-out data (free surfaces at 0.109 and
0.235 s, runout at four times) as the v6 run; only ``volume_recovery_time`` is added to the numerics.
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, os.environ.get("NEWTON_CALIBRATION", "."))  # a newton-calibration checkout

from examples.mpm_soil.column_collapse.run import NUMERIC_SETTINGS, build_tuning  # noqa: E402


def main(workspace, recovery_time=0.05):
    numeric = dict(NUMERIC_SETTINGS)
    numeric["volume_recovery_time"] = float(recovery_time)
    result = build_tuning(workspace=workspace, numeric=numeric).run()
    print(result)


if __name__ == "__main__":
    main(sys.argv[1], *(float(a) for a in sys.argv[2:]))
