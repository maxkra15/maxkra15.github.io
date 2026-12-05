"""Plot the first complete signed-bend pair at a common physical scale."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parents[1]
with np.load(root / "data/curve-policy.npz") as curved, np.load(root / "data/curve-forward-policy.npz") as forward:
    order = np.argsort(curved["case_id"])[:2]
    assert np.array_equal(curved["case_id"][order], [512, 513])
    assert np.array_equal(curved["target"], forward["target"])
    initial = curved["initial_surface"][order]
    surfaces = (curved["target"][order], curved["final_surface"][order], forward["final_surface"][order])
    fields = 1000 * (np.stack(surfaces, axis=1) - initial[:, None])

limit = np.ceil(np.abs(fields).max())
fig, axes = plt.subplots(2, 3, figsize=(7.7, 4.7), sharex=True, sharey=True, layout="constrained")
for i, row in enumerate(axes):
    for j, ax in enumerate(row):
        im = ax.imshow(fields[i, j], origin="lower", extent=(23, 79, -35, 35), interpolation="nearest",
                       cmap="RdBu_r", vmin=-limit, vmax=limit)
        ax.set(xlim=(45, 64), ylim=(-11, 8), aspect="equal")
        if i == 0:
            ax.set_title(("Target", "Curve-trained", "Forward-only")[j])
        if j == 0:
            ax.set_ylabel(("Negative bend", "Positive bend")[i] + "\nLateral (cm)")
        if i == 1:
            ax.set_xlabel("Forward position (cm)")
fig.colorbar(im, ax=axes, shrink=.82, label="Height change (mm)")
fig.savefig(root / "figures/curved-policy.png", dpi=180)
