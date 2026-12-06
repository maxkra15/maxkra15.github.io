"""Minimal reproducer: does a thin granular layer launched along a rough floor stop?

    python sliding_layer.py <out.json> [collider_basis ...]

Layers 1, 2, 4 and 8 particles thick (2.5 mm voxels, 1.25 mm particles), 0.1 m long, start at 0.3 m/s
along x on a floor with Coulomb friction 1.0, internal friction 0.373, rigid-plastic. A Coulomb block
would stop within v^2 / (2 mu g) = 4.6 mm (floor friction) or 12 mm (internal friction) and 0.03-0.08 s.
"""

import json
import sys
from pathlib import Path

import numpy as np

import newton
import warp as wp
from newton.solvers import SolverImplicitMPM


def run(layers: int, collider_basis: str, steps=1200, dt=0.00025):
    voxel, spacing = 0.0025, 0.00125
    builder = newton.ModelBuilder(up_axis=newton.Axis.Z, gravity=(0.0, 0.0, -9.81))
    SolverImplicitMPM.register_custom_attributes(builder)
    builder.add_particle_grid(
        pos=wp.vec3(0.05 + 0.5 * spacing, -0.005 + 0.5 * spacing, 0.5 * spacing),
        rot=wp.quat_identity(),
        vel=wp.vec3(0.3, 0.0, 0.0),
        dim_x=80,
        dim_y=8,
        dim_z=layers,
        cell_x=spacing,
        cell_y=spacing,
        cell_z=spacing,
        mass=2080.0 * spacing**3,
        radius_mean=0.5 * spacing,
        jitter=0.0,
    )
    t = 0.02
    smooth = newton.ModelBuilder.ShapeConfig(mu=0.0, density=0.0)
    for y in (-0.005 - 0.5 * t, 0.005 + 0.5 * t):
        builder.add_shape_box(body=-1, xform=wp.transform(wp.vec3(0.3, y, 0.05), wp.quat_identity()),
                              hx=0.32, hy=0.5 * t, hz=0.05, cfg=smooth)
    builder.add_shape_box(body=-1, xform=wp.transform(wp.vec3(0.3, 0.0, -0.5 * t), wp.quat_identity()),
                          hx=0.32, hy=0.005 + t, hz=0.5 * t, cfg=newton.ModelBuilder.ShapeConfig(mu=1.0, density=0.0))
    model = builder.finalize()
    model.mpm.friction.fill_(0.373)
    model.mpm.young_modulus.fill_(1.0e15)
    config = SolverImplicitMPM.Config(voxel_size=voxel, max_iterations=1000, tolerance=1.0e-5,
                                      collider_basis=collider_basis, separate_worlds=False)
    solver = SolverImplicitMPM(model, config)
    state = model.state()
    solver.reset(state)
    x0 = state.particle_q.numpy()[:, 0].copy()
    record = []
    for i in range(1, steps + 1):
        solver.step(state, state, None, None, dt)
        if i % 40 == 0:
            q = state.particle_q.numpy()
            v = state.particle_qd.numpy()
            record.append({"t": i * dt, "mean_vx": float(v[:, 0].mean()), "max_speed": float(np.linalg.norm(v, axis=1).max()),
                           "mean_dx_mm": float(1000 * (q[:, 0] - x0).mean()), "front_mm": float(1000 * q[:, 0].max()),
                           "min_z_mm": float(1000 * q[:, 2].min())})
    return record


def main(out, *bases):
    results = {}
    for basis in bases or ("S2", "pic"):
        for layers in (1, 2, 4, 8):
            rec = run(layers, basis)
            results[f"{basis}-{layers}"] = rec
            stop = next((r["t"] for r in rec if abs(r["mean_vx"]) < 0.01), None)
            print(f"basis {basis:4s} layers {layers}: mean vx at 0.05/0.1/0.3 s = "
                  f"{rec[4]['mean_vx']:.3f}/{rec[9]['mean_vx']:.3f}/{rec[-1]['mean_vx']:.3f} m/s; "
                  f"mean travel {rec[-1]['mean_dx_mm']:.1f} mm; stopped (<1 cm/s) at {stop}", flush=True)
    Path(out).write_text(json.dumps(results))


if __name__ == "__main__":
    main(sys.argv[1], *sys.argv[2:])
