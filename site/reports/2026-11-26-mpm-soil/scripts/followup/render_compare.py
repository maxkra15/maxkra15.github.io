"""Render the column-collapse comparison video: default discretization against overpacking recovery.

    python render_compare.py <default.npz> <recovery.npz> <frames dir>

Each frame shows both simulations coloured by particle speed, the measured free surface at the three measured
times (with a pause), and the runout and farthest particle against time next to the measured runout.
"""

import json
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402

DATA = Path(os.environ.get("NEWTON_CALIBRATION", ".")) / "examples/mpm_soil/data/bui2008_column_collapse.json"
INK, MUTED, BLUE, TEAL = "#192333", "#536174", "#2563eb", "#0d9488"
MEASURED_TIMES = {"0.109": 0.109, "0.235": 0.235, "0.607": 0.607}
PAUSE = 12
REST = 0.607


def front(x, z, spacing, min_height=0.0015, max_gap=3):
    index = np.floor(x / spacing).astype(np.int64)
    top = np.full(index.max() + 1, -np.inf)
    np.maximum.at(top, index, z)
    thick = np.flatnonzero(top + 0.5 * spacing >= min_height)
    f = thick[0]
    for b in thick[1:]:
        if b - f > max_gap + 1:
            break
        f = b
    return (f + 1) * spacing


def area(x, z, spacing, width=0.0025):
    index = np.floor(x / width).astype(np.int64)
    top = np.full(index.max() + 1, -np.inf)
    np.maximum.at(top, index, z)
    ok = np.isfinite(top)
    return float(np.sum(top[ok] + 0.5 * spacing) * width)


def main(default_path, recovery_path, frames_dir):
    runs = {"default": np.load(default_path), "recovery": np.load(recovery_path)}
    measured = json.loads(DATA.read_text())
    t = runs["default"]["t"]
    spacing = float(runs["default"]["spacing"])
    series = {}
    for name, r in runs.items():
        series[name] = {
            "runout": np.array([front(r["x"][i], r["z"][i], spacing) for i in range(len(t))]),
            "far": r["x"].max(axis=1),
            "area": np.array([area(r["x"][i], r["z"][i], spacing) for i in range(len(t))]),
        }
    out = Path(frames_dir)
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("frame_*.png"):
        old.unlink()
    norm = LogNorm(vmin=1e-3, vmax=1.0)
    titles = {"default": "Default discretization", "recovery": "With the solver's overpacking recovery"}
    nearest = {key: int(np.argmin(np.abs(t - value))) for key, value in MEASURED_TIMES.items()}
    frame_no = 0
    for i in range(len(t)):
        shown = [key for key, j in nearest.items() if j == i]
        figure = plt.figure(figsize=(10.0, 6.4), dpi=120)
        axes = [figure.add_axes((0.07, 0.71, 0.80, 0.22)), figure.add_axes((0.07, 0.43, 0.80, 0.22))]
        cax = figure.add_axes((0.89, 0.43, 0.012, 0.50))
        bx = figure.add_axes((0.07, 0.08, 0.80, 0.25))
        for ax, name in zip(axes, ("default", "recovery")):
            r = runs[name]
            speed = np.clip(r["speed"][i], 1e-3, 1.0)
            order = np.argsort(speed)
            sc = ax.scatter(r["x"][i][order] * 100, r["z"][i][order] * 100, c=speed[order], s=0.6, cmap="magma_r",
                            norm=norm, linewidths=0, rasterized=True)
            if shown:
                surface = measured["free_surface"][shown[0]]
                ax.plot(np.asarray(surface["x_m"]) * 100, np.asarray(surface["z_m"]) * 100, "o", ms=4.5, mfc="white",
                        mec=INK, mew=1.0, zorder=5)
            change = 100 * (series[name]["area"][i] / 0.02 - 1.0)
            ax.text(0.995, 0.92, f"{titles[name]}  ·  volume {change:+.1f} %", transform=ax.transAxes, ha="right",
                    va="top", fontsize=8.5, color=INK)
            ax.set_xlim(0, 75)
            ax.set_ylim(0, 11)
            ax.set_aspect("equal")
            ax.set_yticks([0, 5, 10])
            ax.set_ylabel("height [cm]", fontsize=8)
            ax.tick_params(labelsize=7.5)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
        axes[0].set_xticklabels([])
        axes[1].set_xlabel("distance from the wall [cm]", fontsize=8)
        cb = figure.colorbar(sc, cax=cax)
        cb.set_label("particle speed [m/s]", fontsize=7.5)
        cb.ax.tick_params(labelsize=7)
        label = f"t = {t[i]:.2f} s"
        if shown:
            label += f"   ·   measured free surface at {shown[0]} s"
        if t[i] >= REST:
            label += "   ·   the rods are at rest"
        figure.text(0.07, 0.965, label, fontsize=10, color=INK, fontweight="bold")
        mt = np.asarray(measured["runout"]["time_s"])
        bx.plot(mt, np.asarray(measured["runout"]["runout_m"]) * 100, "*", ms=8, color=INK, zorder=6,
                label="measured runout")
        for name, colour in (("default", BLUE), ("recovery", TEAL)):
            s = series[name]
            bx.plot(t[: i + 1], s["runout"][: i + 1] * 100, color=colour, lw=1.6,
                    label=f"runout, {titles[name].lower()}")
            bx.plot(t[: i + 1], s["far"][: i + 1] * 100, color=colour, lw=0.9, ls=(0, (2, 2)),
                    label=f"farthest particle, {titles[name].lower()}")
        bx.axvline(REST, color=MUTED, lw=0.8, ls=(0, (3, 2)))
        bx.text(REST + 0.008, 22, "rods at rest", fontsize=7.5, color=MUTED)
        bx.set_xlim(0, float(t[-1]))
        bx.set_ylim(18, 75)
        bx.set_xlabel("time since release [s]", fontsize=8)
        bx.set_ylabel("runout [cm]", fontsize=8)
        bx.tick_params(labelsize=7.5)
        bx.grid(color="#dce1e7", lw=0.6)
        bx.legend(loc="upper left", fontsize=6.5, ncol=2, frameon=False)
        for side in ("top", "right"):
            bx.spines[side].set_visible(False)
        repeats = PAUSE if shown else 1
        for _ in range(repeats):
            figure.savefig(out / f"frame_{frame_no:04d}.png", dpi=120)
            frame_no += 1
        plt.close(figure)
    print("wrote", frame_no, "frames to", out)
    print({name: {"runout_0.6": round(float(np.interp(0.607, t, s["runout"])), 4), "far_0.9": round(float(s["far"][-1]), 4),
                  "area_change_0.6_pct": round(float(100 * (np.interp(0.607, t, s["area"]) / 0.02 - 1)), 2)}
           for name, s in series.items()})


if __name__ == "__main__":
    main(*sys.argv[1:4])
