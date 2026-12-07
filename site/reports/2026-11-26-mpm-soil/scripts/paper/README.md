<!--
SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
SPDX-License-Identifier: CC-BY-4.0
-->

# The paper page

`build_paper.py` writes `index.html`, the short paper, from its sections: `python3 build_paper.py <report dir>`.
It reuses the style and script of the report (`head.html`, `tail.html`), the reference list (`refs.json`,
`refs_new.json`) and the calibration lifecycle diagram (`fig_lifecycle.html`), and reads figure sizes from
`figures/`. `make_montage.py` builds Figure 2 from the video posters and a frame of the collapse video:
`python make_montage.py <media dir> <collapse frames dir> <figures dir>`. The full record is `supplement.html`.
