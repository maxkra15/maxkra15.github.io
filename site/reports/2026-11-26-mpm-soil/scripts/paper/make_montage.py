"""Figure 1 of the paper: the replicas, cropped from the video posters and one comparison-video frame."""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402

media, frames, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
pi = Image.open(media / "plate-intrusion.jpg").convert("RGB")
tiles = {
    "plate": (pi.crop((0, 48, 540, pi.size[1])), "Plate intrusion in dry granular media"),
    "rod": (Image.open(media / "rod-intrusion.jpg").convert("RGB").crop((30, 30, 760, 505)), "Rod intrusion at controlled packing"),
    "sinkage": (Image.open(media / "plate-sinkage.jpg").convert("RGB").crop((10, 30, 770, 505)), "Plate sinkage in moist field sand"),
    "collapse": (Image.open(sorted(frames.glob("frame_*.png"))[45]).convert("RGB").crop((0, 280, 1050, 470)), "Column collapse of aluminium rods"),
    "rake": (Image.open(media / "franka-rake.jpg").convert("RGB").crop((0, 0, 400, 260)), "Robot raking (synthetic logs)"),
}
fig = plt.figure(figsize=(7.4, 3.9), layout="constrained")
gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 0.62], width_ratios=[1.0, 1.25, 1.25])
spec = {"plate": gs[0, 0], "rod": gs[0, 1], "sinkage": gs[0, 2], "collapse": gs[1, 0:2], "rake": gs[1, 2]}
for n, (key, (im, title)) in enumerate(tiles.items()):
    ax = fig.add_subplot(spec[key])
    ax.imshow(im)
    ax.set_axis_off()
    ax.set_title(f"{'abcde'[n]}  {title}", fontsize=7.2, loc="left")
for ext in ("png", "pdf", "svg"):
    fig.savefig(out / f"replicas.{ext}", dpi=220)
print("saved", Image.open(out / "replicas.png").size)
