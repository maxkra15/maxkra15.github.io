"""Subsoiler at the training depth (0.20 m) with low soil-tool friction, outside both calibration designs.

Soil friction stays at the repose-angle value; cohesion [Pa] and tool friction vary. Only the training depth is
simulated, so the held-out depths stay blind.

    cd <newton-calibration checkout> && .venv/bin/python <this file> '<json list of {"cohesion": .., "tool_friction": ..}>'
"""

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))
OUT = Path(__file__).resolve().parents[1] / "subsoiler-explore"


def main(sets):
    from examples.mpm_soil.subsoiler.backend import simulate_subsoiler
    from examples.mpm_soil.subsoiler.protocol import load_dataset, prior_parameters, reference, steady_mean
    from examples.mpm_soil.subsoiler.run import NUMERIC_SETTINGS

    dataset = load_dataset()
    prior = prior_parameters(dataset)
    numeric = {**NUMERIC_SETTINGS, "particles_per_cell_axis": 2}
    worlds = [{"friction": prior["friction"], "cohesion": float(s["cohesion"]), "tool_friction": float(s["tool_friction"]),
               "depth": 0.20} for s in sets]
    began = time.monotonic()
    outputs = simulate_subsoiler(worlds, numeric, seed=13, dataset=dataset)
    measured = reference(dataset, [0.20])[0]
    rows = []
    for world, (travel, horizontal, vertical, applied) in zip(worlds, outputs, strict=True):
        h, v = steady_mean(travel, horizontal), steady_mean(travel, vertical)
        errors = [(h - measured[0]) / (0.1 * measured[0]), (v - measured[1]) / (0.1 * measured[1])]
        rows.append({"parameters": world, "applied": applied, "horizontal_N": h, "vertical_N": v,
                     "errors_scales": errors, "objective": sum(e * e for e in errors) / 2})
        print(f"c {world['cohesion'] / 1000:4.1f} kPa, tool mu {world['tool_friction']:.2f}: H {h:6.0f} N, V {v:5.0f} N, "
              f"V/H {v / h:.2f} (measured {measured[1] / measured[0]:.2f}); errors {errors[0]:+.1f} / {errors[1]:+.1f} scales",
              flush=True)
    print(f"{len(worlds)} worlds in {time.monotonic() - began:.0f} s")
    OUT.mkdir(exist_ok=True)
    (OUT / f"tool_friction_{int(time.time())}.json").write_text(json.dumps(rows, indent=1) + "\n")


if __name__ == "__main__":
    main(json.loads(sys.argv[1]))
