"""Plot end-to-end throughput and peak process memory from the paired L40 replay."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parents[1]
records = json.loads((root / "data/mpm-sparse-reserves-l40.json").read_text())["summary"]
fig, axes = plt.subplots(1, 2, figsize=(8.1, 2.8), layout="constrained")
labels = ["Original reserves", "Compact reserves"]
metrics = [
    ("mean_warm_control_steps_per_s", "Control transitions/s", 1, 90),
    ("reported_peak_memory_mib", "Peak training memory (GiB)", 1024, 12),
]
for ax, (key, title, divisor, upper) in zip(axes, metrics, strict=True):
    values = [float(np.mean(records[profile][key])) / divisor for profile in ("A", "B")]
    for row, value in enumerate(values):
        ax.barh(row, value, color=("#899aa8", "#216786")[row], height=0.45)
        ax.text(value + upper * 0.018, row, f"{value:.1f}", va="center", fontsize=10)
    ax.set(xlim=(0, upper), ylim=(1.6, -0.6), title=title, yticks=(0, 1))
    ax.set_yticklabels(labels if ax is axes[0] else ["", ""])
    ax.grid(axis="x", alpha=0.2)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
fig.savefig(root / "figures/mpm-buffer-cost.png", dpi=160, bbox_inches="tight", pad_inches=0.08)
