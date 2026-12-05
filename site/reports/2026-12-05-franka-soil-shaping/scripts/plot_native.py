"""Render the first prescribed mirrored pair from the paired native MPM rollout archive."""
from pathlib import Path
from zipfile import ZipFile

import matplotlib.pyplot as plt
import numpy as np

report = Path(__file__).resolve().parents[1]
with ZipFile(report / "data/native-mpm-paired-rollouts.zip") as archive:
    outcomes = {}
    for name in ("learned", "baseline"):
        with archive.open(f"{name}.npz") as f, np.load(f, allow_pickle=False) as group:
            assert group["case_id"][:2].tolist() == [512, 513]
            outcomes[name] = {k: group[k][:2] for k in ("initial_surface", "target", "final_surface")}
assert np.array_equal(outcomes["learned"]["target"], outcomes["baseline"]["target"])
initial = outcomes["learned"]["initial_surface"]
result = (outcomes["learned"]["target"], outcomes["learned"]["final_surface"], outcomes["baseline"]["final_surface"])
delta = 1000 * (np.stack(result, axis=1) - initial[:, None])
bound = max(1, np.ceil(np.abs(delta).max()))
fig, axes = plt.subplots(2, 3, figsize=(8.2, 4.8), sharex=True, sharey=True, layout="constrained")
for i, axes_row in enumerate(axes):
    for j, ax in enumerate(axes_row):
        image = ax.imshow(delta[i, j], origin="lower", extent=(23, 79, -35, 35),
                          interpolation="nearest", cmap="RdBu_r", vmin=-bound, vmax=bound)
        ax.set(xlim=(45, 64), ylim=(-11, 8), aspect="equal")
        if i == 0:
            ax.set_title(("Native MPM target", "MPM-trained actor", "Height-field-trained actor")[j], fontsize=12)
        if j == 0:
            ax.set_ylabel(("Negative bend", "Positive bend")[i] + "\nLateral (cm)")
        if i == 1:
            ax.set_xlabel("Forward position (cm)")
fig.colorbar(image, ax=axes, shrink=.82, label="Height change (mm)")
fig.savefig(report / "figures/native-mpm-policy.png", dpi=180)
