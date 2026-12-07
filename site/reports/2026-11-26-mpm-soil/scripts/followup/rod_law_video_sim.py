"""Rod intrusion into the loosest and densest sand with the calibrated packing law, recording each particle's packing.

    python rod_law_video_sim.py <out.npz>

Calibrated law of the 0.25 ms sand calibration: mu_c 0.6054, k 3.873, critical packing 0.59. The particles next to the
symmetry plane y = 0 are recorded every 10 ms with their plastic volume ratio, so the packing fraction phi_0 / Jp can
be shown.
"""

import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.environ.get("NEWTON_CALIBRATION", "."))  # a newton-calibration checkout

import examples.mpm_soil.common.vertical_intrusion as vi  # noqa: E402
from examples.mpm_soil.rod_intrusion import protocol as P  # noqa: E402
from examples.mpm_soil.rod_intrusion.backend import ROD_HALF_LENGTH  # noqa: E402
from examples.mpm_soil.rod_intrusion.run import NUMERIC_SETTINGS  # noqa: E402

LAW = {"mu_c": 0.6054296585465793, "k": 3.873415145077838}
PACKINGS = (0.55, 0.615)


class PackingRecorder(vi.SlabRecorder):
    """Slab recorder that also keeps the plastic volume ratio of the recorded particles."""

    def record(self, step, state):
        if step % self.every:
            return
        super().record(step, state)
        jp = state.mpm.particle_Jp.numpy()
        self.frames[-1]["jp"] = [jp[index].astype(np.float32) for index in self.indices]


def main(out):
    vi.SlabRecorder = PackingRecorder
    dataset = P.load_dataset()
    fixed = P.fixed_parameters(dataset, "sand")
    numeric = dict(NUMERIC_SETTINGS)
    numeric.update({"particles_per_cell_axis": 2, "dt": 0.00025, "snapshot_every": 40})
    spacing = float(numeric["voxel_size"]) / 2
    numeric["snapshot_slab"] = spacing
    worlds = [
        {
            "friction": LAW["mu_c"],
            "packing_dilatancy": LAW["k"],
            "packing_fraction": phi,
            "critical_packing_fraction": fixed["critical_fraction"],
            "bulk_density": fixed["grain_density"] * phi,
            "gravity": fixed["gravity"],
            "radius": 0.5 * float(numeric["rod_diameter"]),
            "half_length": ROD_HALF_LENGTH,
            "surface_friction": fixed["rod_friction"],
        }
        for phi in PACKINGS
    ]
    snapshots = []
    curves = vi.simulate_vertical_intrusion(worlds, numeric, seed=13, snapshots=snapshots)
    payload = {"packings": np.array(PACKINGS), "dt": numeric["dt"], "spacing": spacing,
               "steps": np.array([f["step"] for f in snapshots])}
    for w in range(len(PACKINGS)):
        payload[f"depth_{w}"] = np.asarray(curves[w][0])
        payload[f"force_{w}"] = np.asarray(curves[w][1])
        payload[f"tool_{w}"] = np.array([f["tool"][w] for f in snapshots])
        payload[f"points_{w}"] = np.stack([f["points"][w] for f in snapshots])
        payload[f"jp_{w}"] = np.stack([f["jp"][w] for f in snapshots])
    np.savez_compressed(out, **payload)
    print("wrote", out, len(snapshots), "frames;", "slopes", [round(P.slope(*c), 1) for c in curves])


if __name__ == "__main__":
    main(sys.argv[1])
