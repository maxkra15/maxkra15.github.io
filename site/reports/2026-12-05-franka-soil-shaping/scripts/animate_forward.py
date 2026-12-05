"""Render the measured evolution of the first held-out forward target with ffmpeg."""

import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import rcParams
from matplotlib.animation import FFMpegWriter
from matplotlib.colors import LinearSegmentedColormap

root = Path(__file__).resolve().parents[1]
rcParams["animation.ffmpeg_path"] = os.getenv("FFMPEG", "ffmpeg")
with np.load(root / "data/forward-time-series.npz") as data:
    target, frames, steps = data["target_change_mm"], data["measured_changes_mm"], data["controls"]
    stops, hertz = data["termination_controls"], int(data["control_hz"])
    x, y = data["x_edges_cm"], data["y_edges_cm"]

# Use one spatial crop and one metric scale for the entire movie.
extent = (42.25, 65.0, -12.5, 10.0)
fig, axes = plt.subplots(1, 3, figsize=(8, 3.5), sharex=True, sharey=True)
fig.subplots_adjust(left=0.08, right=0.98, top=0.80, bottom=0.28, wspace=0.14)
colors = LinearSegmentedColormap.from_list("sand", ["#215c89", "#f8f6ef", "#ac4a1a"], N=257)
images = []
for ax, values, title in zip(axes, [target, frames[0, 0], frames[1, 0]],
                             ["Target", "Height field", "Streaming MPM"], strict=True):
    im = ax.pcolormesh(x, y, values, cmap=colors, vmin=-12, vmax=12, shading="flat")
    images.append(im)
    ax.set(xlim=extent[:2], ylim=extent[2:], aspect="equal", title=title)
    ax.tick_params(labelsize=9)
axes[0].set_ylabel("Tray y (cm)")
axes[1].set_xlabel("Tray x (cm)")
time_text = fig.text(0.50, 0.93, "", ha="center", fontsize=12)
bar = fig.colorbar(images[0], cax=fig.add_axes([0.30, 0.12, 0.40, 0.03]), orientation="horizontal",
                   ticks=[-12, -6, 0, 6, 12], extend="both")
bar.set_label("Change from the initial surface (mm)")
bar.ax.tick_params(labelsize=9)
movie = root / "media/forward-transfer.mp4"
movie.parent.mkdir(exist_ok=True)
writer = FFMpegWriter(fps=15, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-movflags", "+faststart", "-crf", "20"])
with writer.saving(fig, str(movie), dpi=120):
    for index, step in enumerate(steps):
        for i, name in enumerate(("Height field", "Streaming MPM")):
            images[i + 1].set_array(frames[i, index])
            suffix = " · final" if step >= stops[i] else ""
            axes[i + 1].set_title(name + suffix)
        time_text.set_text(f"Forward stroke · {step / hertz:.1f} s")
        writer.grab_frame()
