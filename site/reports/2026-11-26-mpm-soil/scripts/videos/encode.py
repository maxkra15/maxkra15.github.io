# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Encode the rendered frames as web videos with poster images for the MPM soil paper.

    uvx --from imageio-ffmpeg --with pillow python <this folder>/encode.py <report media dir>

Each ``frames/<case>/frame_*.png`` sequence becomes ``<name>.mp4`` (H.264, about 9 s long at 8 to 20
frames per second, the last frame held for 1.5 s, no audio) and ``<name>.jpg``, the last frame, which is the poster and the
print version. The rake animation is converted from the repository GIF, because rendering it needs
an X server.
"""

import subprocess
import sys
from pathlib import Path

import imageio_ffmpeg
from PIL import Image

HERE = Path(__file__).resolve().parent
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
NAMES = {
    "rft": "plate-intrusion",
    "rod": "rod-intrusion",
    "pullout": "rod-pullout",
    "probe": "probe-penetration",
    "plate": "plate-sinkage",
    "clay": "clay-plate",
    "collapse": "column-collapse",
}
VIDEO_FILTER = "scale=trunc(iw/2)*2:trunc(ih/2)*2,tpad=stop_mode=clone:stop_duration=1.5,format=yuv420p"
X264 = ["-c:v", "libx264", "-preset", "slow", "-crf", "26", "-movflags", "+faststart", "-an", "-map_metadata", "-1"]


def encode(source: list[str], mp4: Path):
    command = [FFMPEG, "-y", "-loglevel", "error", *source, "-vf", VIDEO_FILTER, *X264, str(mp4)]
    subprocess.run(command, check=True)


def main(out: Path):
    out.mkdir(parents=True, exist_ok=True)
    for case, name in NAMES.items():
        frames = sorted((HERE / "frames" / case).glob("frame_*.png"))
        if not frames:
            print(f"{case}: no frames, skipped")
            continue
        rate = min(20, max(8, round(len(frames) / 9)))
        encode(["-framerate", str(rate), "-i", str(HERE / "frames" / case / "frame_%04d.png")], out / f"{name}.mp4")
        Image.open(frames[-1]).convert("RGB").save(out / f"{name}.jpg", quality=85, optimize=True)
        print(f"{name}: {len(frames)} frames at {rate} per second, {(out / f'{name}.mp4').stat().st_size} bytes")
    gif = Path.cwd() / "docs" / "media" / "mpm_soil" / "franka_rake.gif"
    if gif.is_file():
        encode(["-i", str(gif)], out / "franka-rake.mp4")
        with Image.open(gif) as image:
            image.seek(image.n_frames - 1)
            image.convert("RGB").save(out / "franka-rake.jpg", quality=85, optimize=True)
        print(f"franka-rake: from the GIF, {(out / 'franka-rake.mp4').stat().st_size} bytes")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
