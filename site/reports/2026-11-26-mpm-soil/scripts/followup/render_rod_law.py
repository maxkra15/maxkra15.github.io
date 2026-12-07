"""Render the rod-intrusion video with the calibrated packing law: packing fraction around the rod and force.

    python render_rod_law.py <rod_law.npz> <frames dir>
"""

import json
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import TwoSlopeNorm  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

DATA = Path(os.environ.get("NEWTON_CALIBRATION", ".")) / "examples/mpm_soil/data/ruck2025_intrusion.json"
INK, MUTED = "#192333", "#536174"
COLOURS = ("#c2410c", "#1d4ed8")
PHI_C, HALF_LENGTH, RADIUS, BED = 0.59, 0.075, 0.00635, 0.15


def running_mean(values, window):
    kernel = np.ones(window) / window
    return np.convolve(values, kernel, mode="same")


def main(npz, frames_dir):
    d = np.load(npz)
    dataset = json.loads(DATA.read_text())
    grid = np.asarray(dataset["depth_grid"])
    packings = [float(p) for p in d["packings"]]
    measured = [np.asarray(dataset["media"]["sand"]["packings"][f"{p:.4f}"]["force_mean_N"], dtype=float) for p in packings]
    dt = float(d["dt"])
    steps = d["steps"]
    out = Path(frames_dir)
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("frame_*.png"):
        old.unlink()
    norm = TwoSlopeNorm(vmin=0.50, vcenter=PHI_C, vmax=0.63)
    smooth = [running_mean(d[f"force_{w}"], 120) for w in range(2)]
    moving = [i for i in range(len(steps)) if d["tool_0"][i][2] < 0.2295]
    first = max(0, moving[0] - 2)
    n = 0
    for i in range(first, len(steps)):
        tip = d["tool_0"][i][2] - HALF_LENGTH
        depth = BED - tip
        figure = plt.figure(figsize=(10.0, 5.2), dpi=120)
        sections = [figure.add_axes((0.05, 0.12, 0.25, 0.74)), figure.add_axes((0.33, 0.12, 0.25, 0.74))]
        cax = figure.add_axes((0.595, 0.12, 0.010, 0.74))
        fx = figure.add_axes((0.70, 0.12, 0.28, 0.74))
        for w, ax in enumerate(sections):
            points = d[f"points_{w}"][i]
            phi = np.clip(packings[w] / np.maximum(d[f"jp_{w}"][i], 1e-6), 0.45, 0.65)
            x = np.concatenate([points[:, 0], -points[:, 0]]) * 100
            z = np.concatenate([points[:, 1], points[:, 1]]) * 100
            sc = ax.scatter(x, z, c=np.concatenate([phi, phi]), s=1.2, cmap="RdBu", norm=norm, linewidths=0,
                            rasterized=True)
            ax.add_patch(Rectangle((-RADIUS * 100, tip * 100), 2 * RADIUS * 100, (BED + 0.03 - tip) * 100,
                                   facecolor="#cbd5e1", edgecolor=INK, lw=0.8, zorder=4))
            ax.set_xlim(-10.8, 10.8)
            ax.set_ylim(0, 18)
            ax.set_aspect("equal")
            ax.set_title(f"initial packing φ = {packings[w]:.3f}" + (" (dense)" if packings[w] > PHI_C else " (loose)"),
                         fontsize=9, color=COLOURS[w])
            ax.set_xlabel("x [cm]", fontsize=8)
            ax.tick_params(labelsize=7)
            if w == 0:
                ax.set_ylabel("height [cm]", fontsize=8)
        cb = figure.colorbar(sc, cax=cax)
        cb.set_label("packing fraction φ = φ₀ / Jp", fontsize=7.5)
        cb.ax.tick_params(labelsize=7)
        cb.ax.axhline(PHI_C, color=INK, lw=0.8)
        for w in range(2):
            fx.plot(grid[: len(measured[w])] * 100, measured[w], color=COLOURS[w], lw=1.0, ls=(0, (3, 1.5)),
                    label=f"measured, φ = {packings[w]:.3f}")
            depth_w, force_w = d[f"depth_{w}"], smooth[w]
            shown = (depth_w <= depth) & (depth_w <= 0.0885) & (depth_w >= 0.003)
            fx.plot(depth_w[shown] * 100, force_w[shown], color=COLOURS[w], lw=1.5,
                    label=f"simulated, φ = {packings[w]:.3f}")
        fx.axvline(depth * 100, color=MUTED, lw=0.6)
        fx.set_xlim(0, 9.5)
        fx.set_ylim(0, 75)
        fx.set_xlabel("tip depth [cm]", fontsize=8)
        fx.set_ylabel("force on the rod [N]", fontsize=8)
        fx.tick_params(labelsize=7)
        fx.grid(color="#dce1e7", lw=0.6)
        fx.legend(loc="upper left", fontsize=6.5, frameon=False)
        for side in ("top", "right"):
            fx.spines[side].set_visible(False)
        figure.text(0.05, 0.94, f"Rod intrusion into sand with the calibrated packing law  ·  tip depth {max(depth, 0) * 100:.1f} cm",
                    fontsize=10, color=INK, fontweight="bold")
        figure.savefig(out / f"frame_{n:04d}.png", dpi=120)
        plt.close(figure)
        n += 1
    print("wrote", n, "frames to", out)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
