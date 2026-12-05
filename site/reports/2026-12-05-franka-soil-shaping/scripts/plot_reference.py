"""Plot a captured joint-command replay in the deformable height field."""
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import CenteredNorm

root = Path(__file__).resolve().parents[1]
with np.load(root / "data/reference-motion.npz") as tape:
    change = 1000 * (tape["final"] - tape["initial"])
    force = tape["forces"]
fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.1), layout="constrained")
image = axes[0].imshow(change, origin="lower", extent=(23, 79, -35, 35), cmap="RdBu_r", norm=CenteredNorm(), interpolation="nearest")
axes[0].set(xlabel="Forward position (cm)", ylabel="Lateral position (cm)")
fig.colorbar(image, ax=axes[0], label="Achieved height change (mm)")
t = np.arange(1, len(force) + 1) / 30
axes[1].plot(t, force[:, 2], color="#234d7d", linewidth=3, label="Vertical")
axes[1].plot(t, np.linalg.norm(force[:, :2], axis=1), color="#aa580b", linestyle="--", label="Horizontal magnitude")
axes[1].set(xlabel="Time (s)", ylabel="Soil reaction (N)", xlim=(0, t[-1]))
axes[1].legend(frameon=False)
fig.savefig(root / "figures/reference-motion.png", dpi=175)
