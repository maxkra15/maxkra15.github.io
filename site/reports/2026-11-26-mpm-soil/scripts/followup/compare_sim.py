"""Simulate the column collapse for the comparison video: positions and speeds every 10 ms to 0.9 s.

    python compare_sim.py <variant.json> <out.npz>
"""

import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.environ.get("NEWTON_CALIBRATION", "."))  # a newton-calibration checkout

import newton  # noqa: E402
import warp as wp  # noqa: E402
from newton.solvers import SolverImplicitMPM  # noqa: E402

from examples.mpm_soil.column_collapse import backend, protocol  # noqa: E402
from examples.mpm_soil.column_collapse.run import NUMERIC_SETTINGS  # noqa: E402
from examples.mpm_soil.common.mpm import make_solver_config  # noqa: E402


def main(variant_path, out_path):
    variant = json.loads(Path(variant_path).read_text())
    numeric = dict(NUMERIC_SETTINGS)
    numeric.update(variant.get("numeric", {}))
    dataset = protocol.load_dataset()
    world = {"friction": float(variant.get("friction", 0.373)), "floor_friction": 1.0,
             "bulk_density": protocol.bulk_density(dataset)}
    voxel = float(numeric["voxel_size"])
    spacing = voxel / 2
    wp.init()
    builder = newton.ModelBuilder(up_axis=newton.Axis.Z, gravity=(0.0, 0.0, -9.81))
    SolverImplicitMPM.register_custom_attributes(builder)
    builder.add_world(backend._world_builder(numeric, spacing, 0, world, dataset["column"]))
    model = builder.finalize()
    n = model.particle_count
    mass = np.full(n, world["bulk_density"] * spacing**3, dtype=np.float32)
    model.mpm.friction.fill_(world["friction"])
    model.mpm.yield_stress.zero_()
    model.mpm.young_modulus.fill_(1.0e15)
    model.particle_mass.assign(mass)
    model.particle_inv_mass.assign(1.0 / mass)
    solver = SolverImplicitMPM(model, make_solver_config(numeric, separate_worlds=True))
    state = model.state()
    solver.reset(state)
    dt = float(numeric["dt"])
    every = int(round(0.01 / dt))
    steps = int(round(float(variant.get("t_end", 0.9)) / dt))
    times, xs, zs, speeds = [], [], [], []

    def record(i):
        q = state.particle_q.numpy()
        v = state.particle_qd.numpy()
        times.append(i * dt)
        xs.append(q[:, 0].astype(np.float32))
        zs.append(q[:, 2].astype(np.float32))
        speeds.append(np.linalg.norm(v, axis=1).astype(np.float32))

    record(0)
    for i in range(1, steps + 1):
        solver.step(state, state, None, None, dt)
        if i % every == 0:
            record(i)
    np.savez_compressed(out_path, t=np.array(times), x=np.stack(xs), z=np.stack(zs), speed=np.stack(speeds),
                        spacing=spacing)
    print("wrote", out_path, len(times), "frames")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
