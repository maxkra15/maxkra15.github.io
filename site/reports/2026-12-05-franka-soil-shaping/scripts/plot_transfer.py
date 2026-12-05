"""Plot the first prespecified goal from the two frozen-policy evaluations."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

report = Path(__file__).resolve().parents[1]
with np.load(report / "data/forward-transfer-maps.npz") as data:
    maps = data["height_changes_mm"]
    x_edges = data["x_edges_cm"]
    y_edges = data["y_edges_cm"]

rows, cols = np.where(np.abs(maps).max(axis=0) > 1.0)
r0, r1 = max(0, rows.min() - 2), min(maps.shape[1], rows.max() + 3)
c0, c1 = max(0, cols.min() - 2), min(maps.shape[2], cols.max() + 3)
bound = max(4, 2 * int(np.ceil(np.abs(maps).max() / 2)))
colors = LinearSegmentedColormap.from_list("sand", ["#215c89", "#f8f6ef", "#ac4a1a"], N=257)
fig, axes = plt.subplots(1, 3, figsize=(7.1, 3.25), sharex=True, sharey=True)
fig.subplots_adjust(left=0.083, right=0.985, bottom=0.28, top=0.79, wspace=0.13)
for axis, surface, title in zip(axes, maps, ("Requested surface", "Height-field rollout", "Streaming MPM rollout"), strict=True):
    image = axis.pcolormesh(x_edges[c0:c1 + 1], y_edges[r0:r1 + 1], surface[r0:r1, c0:c1],
                            shading="flat", cmap=colors, norm=TwoSlopeNorm(0, -bound, bound), rasterized=True)
    axis.set_aspect("equal")
    axis.set_title(title, fontsize=10.5, pad=6)
    axis.set_xticks([v for v in np.arange(20, 85, 5) if x_edges[c0] < v < x_edges[c1]])
    axis.set_yticks([v for v in np.arange(-35, 40, 5) if y_edges[r0] < v < y_edges[r1]])
    axis.tick_params(labelsize=8, length=3, pad=2)
    for spine in axis.spines.values():
        spine.set_color("#707476")
        spine.set_linewidth(0.55)
axes[0].set_ylabel("Tray $y$ (cm)", fontsize=9)
axes[1].set_xlabel("Tray $x$ (cm)", fontsize=9)
bar = fig.colorbar(image, cax=fig.add_axes([0.30, 0.14, 0.4, 0.032]), orientation="horizontal",
                   ticks=np.linspace(-bound, bound, 5))
bar.ax.tick_params(labelsize=8, length=2, pad=2)
bar.set_label("Surface height change (mm)", fontsize=9, labelpad=2)
fig.savefig(report / "figures/forward-transfer.png", dpi=220, bbox_inches="tight", pad_inches=0.06)
