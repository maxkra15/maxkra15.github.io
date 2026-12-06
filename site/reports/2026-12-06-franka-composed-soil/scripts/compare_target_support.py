"""Compare commissioned test deltas with unmodified, physically achieved training surfaces."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from isaaclab_tasks.contrib.franka_sand_shaping.goals import heightmap_cell_centers, sample_shape_target


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--training", type=Path, required=True)
    p.add_argument("--evaluated", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    with np.load(args.training) as d:
        ids = d["case_id"]
        bank = torch.from_numpy(d["target"] - d["initial_surface"]).flatten(1).cuda()
    evals = json.loads(args.evaluated.read_text())
    cells = heightmap_cell_centers((.23,.79),(-.35,.35),(28,32),device="cpu")
    sobol = torch.quasirandom.SobolEngine(10, scramble=True, seed=710213)
    draws = sobol.draw_base2(14)[:evals["n"]]
    target, families = sample_shape_target(cells, draws, torch.zeros(len(draws),2), heldout=True)
    target = target.flatten(1).cuda()
    initial = target.abs().mean(1)
    np.testing.assert_allclose(initial.cpu().numpy()*1000,
                               [r["initial_mae_mm"] for r in evals["cases"]], atol=1e-5)
    distance = torch.cdist(target, bank, p=1) / target.shape[1]
    best, index = distance.min(1)
    progress = 1 - best / initial
    result = {"training_surfaces":len(bank), "test_targets":len(target),
              "any_recorded_surface_clears_height_threshold":int((progress>=.55).sum()),
              "any_recorded_surface_better_than_flat":int((progress>0).sum()),
              "maximum_best_error_reduction":float(progress.max()),
              "median_best_error_reduction":float(progress.median()),
              "cases":[{"case_id":int(r["case"]),"family":int(f),"closest_training_id":int(ids[j]),
                        "best_error_reduction":float(v)} for r,f,j,v in zip(evals["cases"],families,index.cpu(),progress.cpu())]}
    args.output.write_text(json.dumps(result, indent=2)+"\n")
    print({k:v for k,v in result.items() if k != "cases"})


if __name__ == "__main__":
    main()
