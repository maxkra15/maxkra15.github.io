"""Show the first held-out case and paired final error for every reserved forward goal."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

base = Path(__file__).resolve().parents[1]
p = np.load(base / "data/forward-policy.npz")
z = np.load(base / "data/forward-zero.npz")
w = np.load(base / "data/forward-shuffled.npz")
i = int(np.argmin(p["case_id"]))
extent = (23.0, 79.0, -35.0, 35.0)
ds = [1000 * (p[key][i] - p["initial_surface"][i]) for key in ("target", "final_surface")]
fig, axes = plt.subplots(1, 3, figsize=(9, 2.9), width_ratios=[1, 1, 1.4], layout="constrained")
nonzero = np.argwhere(np.abs(ds[0]) > 1)
x = 23 + (nonzero[:, 1].mean() + 0.5) * 56/32
y = -35 + (nonzero[:, 0].mean() + 0.5) * 70/28
hi = max(1, np.max(np.abs(ds)))
for ax, data, title in zip(axes[:2], ds, ("Target", "Learned policy"), strict=True):
    im = ax.imshow(data, origin="lower", extent=extent, interpolation="nearest", cmap="RdBu_r", vmin=-hi, vmax=hi)
    ax.set(xlim=(x-13,x+13), ylim=(y-13,y+13), title=title, xlabel="Forward (cm)")
axes[0].set_ylabel("Lateral (cm)")
fig.colorbar(im, ax=axes[:2], shrink=.74, label="Change (mm)")
for record, label, col in ((z,"Zero action","#536174"),(w,"Wrong goal","#ac6c21"),(p,"Correct goal","#245cab")):
    v = 100 * (1 - record["final_mae_mm"] / record["initial_mae_mm"])
    axes[2].plot(np.arange(1,len(v)+1), np.sort(v), label=label, color=col, linewidth=1.8)
axes[2].axhline(55, color="#999999", ls=":", lw=1)
axes[2].set(title="All 64 held-out goals", xlabel="Trials sorted within each control", ylabel="Error reduction (%)")
axes[2].legend(frameon=False, fontsize=8)
fig.savefig(base/"figures/forward-policy.png", dpi=180)
