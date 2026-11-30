# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Render the simulation videos of the MPM soil paper from the newton-calibration mpm_soil case.

Run from a newton-calibration checkout with the examples/mpm_soil case and Newton installed:

    uv run --no-sync python <this folder>/make_videos.py rod pullout probe plate rft clay

Simulation results of the sand and soil cases are cached in ``cache/<case>.pkl`` next to this script, so
that frames can be redrawn without simulating again. High-resolution frames go to ``frames/<case>/``;
the compact GIFs of the repository go to ``docs/media/mpm_soil/``.
"""

import pickle
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(Path.cwd()))

DPI = 150
GIFS = Path("docs/media/mpm_soil")

ROD_LAW = {"mu_loose": 0.4790567190183256, "mu_c": 0.590182685637179, "mu_dense": 0.7099291434602416}
"""Released packing law of the final sand calibration (rod-sand-cal6)."""


def cached(name, simulate):
    path = HERE / "cache" / f"{name}.pkl"
    if path.is_file():
        return pickle.loads(path.read_bytes())
    began = time.monotonic()
    result = simulate()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps(result))
    print(f"{name}: simulated in {time.monotonic() - began:.0f} s", flush=True)
    return result


def rod():
    from examples.mpm_soil.common.render import save_frames, save_gif
    from examples.mpm_soil.rod_intrusion import render as case
    from examples.mpm_soil.rod_intrusion.protocol import load_dataset, packings
    from examples.mpm_soil.rod_intrusion.run import NUMERIC_SETTINGS

    available = packings(load_dataset(), "sand")
    selected = [min(available), max(available)]
    numeric = {**NUMERIC_SETTINGS, "snapshot_every": 25}
    curves, snapshots, _ = cached("rod", lambda: case.simulate(ROD_LAW, "sand", selected, numeric))
    label = "calibrated packing law"
    save_frames(case.frames(curves, snapshots, "sand", selected, numeric, label, dpi=DPI), HERE / "frames" / "rod")
    images = case.frames(curves, snapshots, "sand", selected, numeric, label, dpi=72, stride=2)
    return save_gif(images, GIFS / "rod_intrusion.gif", fps=10)


def pullout():
    from examples.mpm_soil.common.render import save_frames, save_gif
    from examples.mpm_soil.rod_pullout import render as case
    from examples.mpm_soil.rod_pullout.protocol import literature_parameters, load_dataset
    from examples.mpm_soil.rod_pullout.run import NUMERIC_SETTINGS

    names = list(case.GEOMETRIES)
    numeric = {**NUMERIC_SETTINGS, "snapshot_every": 8}
    records, snapshots, worlds, numeric, full = cached(
        "pullout", lambda: case.simulate(literature_parameters(load_dataset()), names, numeric)
    )
    label = "literature frictions"
    save_frames(case.frames(records, snapshots, worlds, names, numeric, full, label, dpi=DPI), HERE / "frames" / "pullout")
    images = case.frames(records, snapshots, worlds, names, numeric, full, label, dpi=72, stride=2)
    return save_gif(images, GIFS / "rod_pullout.gif", fps=10)


def probe():
    from examples.mpm_soil.common.render import save_frames, save_gif
    from examples.mpm_soil.probe_penetration import render as case
    from examples.mpm_soil.probe_penetration.protocol import generic_parameters
    from examples.mpm_soil.probe_penetration.run import NUMERIC_SETTINGS

    shapes = ["cylindrical", "conical"]
    numeric = {**NUMERIC_SETTINGS, "snapshot_every": 30}
    curves, snapshots, worlds, numeric = cached("probe", lambda: case.simulate(generic_parameters(), 11.0, shapes, numeric))
    label = "generic soil"
    save_frames(case.frames(curves, snapshots, worlds, shapes, 11.0, numeric, label, dpi=DPI), HERE / "frames" / "probe")
    images = case.frames(curves, snapshots, worlds, shapes, 11.0, numeric, label, dpi=72, stride=2)
    return save_gif(images, GIFS / "probe_penetration.gif", fps=10)


def plate():
    import math

    from examples.mpm_soil.common.render import save_frames, save_gif
    from examples.mpm_soil.plate_sinkage import render as case
    from examples.mpm_soil.plate_sinkage.protocol import lab_parameters, load_dataset
    from examples.mpm_soil.plate_sinkage.run import NUMERIC_SETTINGS

    method = 4
    lab = lab_parameters(load_dataset(), method)
    sets = [{"friction": lab["friction"], "cohesion": lab["cohesion"]}, dict(case.GRID_BEST)]
    labels = [
        f"lab: {math.degrees(math.asin(lab['friction'])):.1f}°, no cohesion",
        f"grid: {math.degrees(math.asin(case.GRID_BEST['friction'])):.1f}°, {case.GRID_BEST['cohesion'] / 1000:.0f} kPa",
    ]
    numeric = {**NUMERIC_SETTINGS, "snapshot_every": 40}
    curves, snapshots = cached("plate", lambda: case.simulate(sets, method, numeric))
    save_frames(case.frames(curves, snapshots, sets, labels, method, numeric, dpi=DPI), HERE / "frames" / "plate")
    images = case.frames(curves, snapshots, sets, labels, method, numeric, dpi=72, stride=2)
    return save_gif(images, GIFS / "plate_sinkage.gif", fps=10)


def rft():
    import math

    from examples.mpm_soil.rft_plate.protocol import load_dataset
    from examples.mpm_soil.rft_plate.render import render
    from examples.mpm_soil.rft_plate.run import literature_parameters

    values = literature_parameters(load_dataset(), "poppy_seeds_LP")
    return render(values, "literature parameters", math.pi / 6, math.pi / 4, GIFS / "rft_plate.gif",
                  frames=HERE / "frames" / "rft", frames_dpi=DPI)


def clay():
    from examples.mpm_soil.clay_plate.protocol import load_dataset
    from examples.mpm_soil.clay_plate.render import render
    from examples.mpm_soil.clay_plate.run import laboratory_parameters

    values = laboratory_parameters(load_dataset())
    return render(values, "shansep", "laboratory strength", "test1", GIFS / "clay_plate.gif",
                  frames=HERE / "frames" / "clay", frames_dpi=DPI)


CASES = {"rod": rod, "pullout": pullout, "probe": probe, "plate": plate, "rft": rft, "clay": clay}

if __name__ == "__main__":
    for name in sys.argv[1:]:
        began = time.monotonic()
        path = CASES[name]()
        frames = len(list((HERE / "frames" / name).glob("frame_*.png")))
        print(f"{name}: {path} ({path.stat().st_size} bytes), {frames} frames, {time.monotonic() - began:.0f} s", flush=True)
