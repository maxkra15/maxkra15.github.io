"""Diagnose the column-collapse replica: volume, packing, energy, solver convergence and scores through time.

    python collapse_diag.py <variant.json> <out.json>

The variant file holds ``{"name", "friction", "floor_friction", "numeric": {...overrides}, "t_end", "verbose"}``;
``numeric`` overrides the calibration's NUMERIC_SETTINGS and may name any SolverImplicitMPM.Config field.
Set NEWTON_CALIBRATION to a newton-calibration checkout with the mpm_soil case.
"""

import json
import os
import logging
import re
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, os.environ.get("NEWTON_CALIBRATION", "."))  # a newton-calibration checkout

import newton  # noqa: E402
import warp as wp  # noqa: E402
from newton.solvers import SolverImplicitMPM  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

from examples.mpm_soil.column_collapse import backend, protocol  # noqa: E402
from examples.mpm_soil.column_collapse.run import NUMERIC_SETTINGS  # noqa: E402
from examples.mpm_soil.common.mpm import make_solver_config  # noqa: E402


class IterationLog(logging.Handler):
    PATTERN = re.compile(r"terminated after (\d+) iterations with residuals (\S+), (\S+)")

    def __init__(self):
        super().__init__()
        self.records = []

    def emit(self, record):
        m = self.PATTERN.search(record.getMessage())
        if m:
            self.records.append((int(m.group(1)), float(m.group(2)), float(m.group(3))))


def envelope_area(x, z, spacing, bin_width):
    index = np.floor(x / bin_width).astype(np.int64)
    top = np.full(index.max() + 1, -np.inf)
    np.maximum.at(top, index, z)
    filled = np.isfinite(top)
    return float(np.sum(np.where(filled, top + 0.5 * spacing, 0.0)) * bin_width)


def main(variant_path, out_path):
    variant = json.loads(Path(variant_path).read_text())
    numeric = dict(NUMERIC_SETTINGS)
    numeric.update(variant.get("numeric", {}))
    dataset = protocol.load_dataset()
    column = dataset["column"]
    world = {
        "friction": float(variant.get("friction", 0.3730)),
        "floor_friction": float(variant.get("floor_friction", 1.0)),
        "bulk_density": protocol.bulk_density(dataset),
    }
    voxel = float(numeric["voxel_size"])
    spacing = voxel / int(numeric.get("particles_per_cell_axis", 2))
    wp.init()
    with wp.ScopedDevice(numeric.get("device", "cuda:0")):
        builder = newton.ModelBuilder(up_axis=newton.Axis.Z, gravity=(0.0, 0.0, -9.81))
        SolverImplicitMPM.register_custom_attributes(builder)
        builder.add_world(backend._world_builder(numeric, spacing, 0, world, column))
        model = builder.finalize()
        n = model.particle_count
        mass = np.full(n, world["bulk_density"] * spacing**3, dtype=np.float32)
        model.mpm.friction.assign(np.full(n, world["friction"], dtype=np.float32))
        model.mpm.yield_stress.zero_()
        model.mpm.young_modulus.fill_(1.0e15)
        for key, value in variant.get("material", {}).items():  # e.g. {"dilatancy": 0.0}
            getattr(model.mpm, key).fill_(float(value))
        model.particle_mass.assign(mass)
        model.particle_inv_mass.assign(1.0 / mass)

        log = IterationLog()
        verbose = bool(variant.get("verbose", True))
        if verbose:
            lg = logging.getLogger("newton._src.solvers.implicit_mpm.solve_rheology")
            lg.setLevel(logging.INFO)
            lg.addHandler(log)
        config = make_solver_config(numeric, separate_worlds=True)
        solver = SolverImplicitMPM(model, config, verbose=verbose)
        state = model.state()
        solver.reset(state)

        dt = float(numeric["dt"])
        t_end = float(variant.get("t_end", 0.7))
        steps = int(round(t_end / dt))
        record_every = max(1, int(round(float(variant.get("record_interval", 0.01)) / dt)))
        snap_times = sorted({*protocol.snapshot_times("deposit"), *protocol.snapshot_times("flow"),
                             protocol.FINAL_RUNOUT_TIME})
        snap_steps = {int(round(t / dt)): t for t in snap_times}
        series = []
        snapshots = {}
        velocity_steps = {int(round(t / dt)) for t in variant.get("velocity_times", [])}
        velocity_snapshots = {}
        q0 = state.particle_q.numpy().astype(np.float64)
        nn0 = float(np.median(cKDTree(q0).query(q0, k=2)[0][:, 1]))
        start = time.time()

        def measure(step):
            q = state.particle_q.numpy().astype(np.float64)
            v = state.particle_qd.numpy().astype(np.float64)
            x, z = q[:, 0], q[:, 2]
            speed = np.linalg.norm(v, axis=1)
            nn = cKDTree(q).query(q, k=2)[0][:, 1]
            body = z > 2.0 * spacing  # exclude the floor layer from packing statistics
            rec = {
                "t": step * dt,
                "runout_1p5mm": protocol.front_position(x, z, spacing),
                "runout_5mm": protocol.front_position(x, z, spacing, min_height=0.005),
                "farthest_particle": float(x.max()),
                "area_cm2": 1e4 * envelope_area(x, z, spacing, voxel),
                "area5_cm2": 1e4 * envelope_area(x, z, spacing, 2 * voxel),
                "max_speed": float(speed.max()),
                "p99_speed": float(np.percentile(speed, 99)),
                "ke_per_mass": float(0.5 * np.mean(speed**2)),
                "nn_median_rel": float(np.median(nn[body]) / nn0),
                "nn_p10_rel": float(np.percentile(nn[body], 10) / nn0),
                "below_floor_mm": float(-1000 * min(0.0, z.min())),
                "jp_mean": float(np.mean(state.mpm.particle_Jp.numpy())),
                "jp_max": float(np.max(state.mpm.particle_Jp.numpy())),
                "wall_clock_s": time.time() - start,
            }
            if log.records:
                its = [r[0] for r in log.records]
                rec["iters_mean"] = float(np.mean(its))
                rec["iters_max"] = int(np.max(its))
                rec["hit_max"] = int(np.sum(np.asarray(its) > int(numeric["max_iterations"])))
                rec["res_l2_max"] = float(np.max([r[1] for r in log.records]))
                log.records.clear()
            series.append(rec)

        measure(0)
        for i in range(1, steps + 1):
            solver.step(state, state, None, None, dt)
            if i in snap_steps:
                q = state.particle_q.numpy().astype(np.float64)
                snapshots[snap_steps[i]] = (q[:, 0], q[:, 2])
            if i in velocity_steps:
                q = state.particle_q.numpy().astype(np.float64)
                v = state.particle_qd.numpy().astype(np.float64)
                velocity_snapshots[f"{i * dt:.4f}"] = {"x": q[:, 0].tolist(), "y": q[:, 1].tolist(), "z": q[:, 2].tolist(),
                                                     "vx": v[:, 0].tolist(), "vz": v[:, 2].tolist()}
            if i % record_every == 0 or i == steps:
                measure(i)
                if not np.all(np.isfinite(state.particle_q.numpy())):
                    break

    scores = {}
    for group in protocol.GROUPS:
        times = protocol.snapshot_times(group)
        if all(t in snapshots for t in times):
            obs = protocol.observe(dataset, group, {t: snapshots[t] for t in times}, spacing)
            ref = protocol.reference(dataset, group)
            s = protocol.scale(dataset, group)
            err = (obs - ref) / s
            scores[group] = {"objective": float(np.mean(err**2)), "max_error": float(np.max(np.abs(err))),
                             "observed": obs.tolist(), "errors_scales": err.tolist()}
    final = snapshots.get(protocol.FINAL_RUNOUT_TIME)
    result = {
        "variant": variant,
        "numeric": numeric,
        "particles": int(n),
        "spacing": spacing,
        "scores": scores,
        "final_runout_m": protocol.front_position(*final, spacing) if final is not None else None,
        "series": series,
        "velocity_snapshots": velocity_snapshots,
        "profiles": {f"{t:.4f}": {"x": np.round(snapshots[t][0], 5).tolist(), "z": np.round(snapshots[t][1], 5).tolist()}
                     for t in snapshots if variant.get("keep_profiles", True)},
    }
    Path(out_path).write_text(json.dumps(result))
    last = series[-1]
    summary = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in last.items()}
    print(variant["name"], "| deposit J %.3f emax %.2f | flow J %.3f emax %.2f | final runout %.4f" % (
        scores.get("deposit", {}).get("objective", np.nan), scores.get("deposit", {}).get("max_error", np.nan),
        scores.get("flow", {}).get("objective", np.nan), scores.get("flow", {}).get("max_error", np.nan),
        result["final_runout_m"] or np.nan))
    print("   last record", summary)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
