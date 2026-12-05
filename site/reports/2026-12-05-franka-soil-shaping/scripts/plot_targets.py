"""Export five example target maps from the pinned Isaac Lab task."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from isaaclab_tasks.contrib.franka_sand_shaping.goals import heightmap_cell_centers
from isaaclab_tasks.contrib.franka_sand_shaping.shape_task import SoilShapeTask

out = Path(__file__).resolve().parents[1]
cells = heightmap_cell_centers((0.23, 0.79), (-0.35, 0.35), (28, 32), device="cpu")
n = 32
maps = []
names = ["Near-tool cut", "Curved cut", "Two cuts", "Fork", "Corner"]
for split in ("train", "heldout"):
    task = SoilShapeTask(cells, n, seed=42, split=split, discount=0.99)
    ids = torch.arange(n)
    task.reset(ids, torch.zeros(n, 28, 32), torch.tensor([[0.50, 0.0]]).expand(n, -1), case_ids=ids)
    for family in task.family.unique().tolist():
        case = int(torch.where(task.family == family)[0][0])
        maps.append((family, case, split, task.target[case].numpy().copy()))
maps.sort(key=lambda row: row[0])
fig, axes = plt.subplots(1, 5, figsize=(9, 2.7), layout="constrained")
for ax, (family, case, split, target) in zip(axes, maps, strict=True):
    im = ax.imshow(1000 * target, origin="lower", extent=(23, 79, -35, 35), interpolation="nearest", vmin=-20, vmax=20, cmap="RdBu_r")
    ax.set(title=names[family], xticks=[], yticks=[], xlabel=f"{split} · case {case}")
fig.colorbar(im, ax=axes, shrink=0.75, label="Target change (mm)")
fig.savefig(out / "figures" / "target-maps.png", dpi=175)
np.savez_compressed(out / "data" / "target-maps.npz", changes_m=np.stack([row[3] for row in maps]), case=[row[1] for row in maps], family=[row[0] for row in maps])
