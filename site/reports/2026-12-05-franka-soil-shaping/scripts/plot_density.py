"""Plot the measured surface on a common scale for a matched diagonal tool stroke."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

base = Path(__file__).resolve().parents[1]
with np.load(base / "data/density-replay.npz") as data:
    delta = 1000 * (data["final_m"][:, 0] - data["initial_m"][:, 0])
fig, axes = plt.subplots(1, 3, figsize=(7.8, 3.15), layout="constrained")
for ax, change, label in zip(axes, delta, ("Full MPM · 1 sample", "Streaming · 1 sample", "Full MPM · 2 samples"), strict=True):
    image = ax.imshow(change, extent=(23, 79, -35, 35), origin="lower", interpolation="nearest",
                      cmap="RdBu_r", vmin=-16, vmax=16)
    # Crop identically to the working region. Full observed maps are provided as data.
    ax.set(title=label, xlim=(41, 68), ylim=(-15, 20), xticks=(45, 55, 65), xlabel="Forward (cm)")
axes[0].set_ylabel("Lateral (cm)")
fig.colorbar(image, ax=axes, shrink=0.8, label="Height change (mm)", extend="both")
fig.savefig(base / "figures/density-replay.png", dpi=180)
