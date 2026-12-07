<!--
SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
SPDX-License-Identifier: CC-BY-4.0
-->

# Follow-up cases (H, I)

Scripts behind the column collapse (H) and the subsoiler (I), added after the main study.

- `extract_collapse.py` reads the experimental markers of Figures 5 and 6 of Xie, Navas & López-Querol (2023)
  from the vector graphics of the CC BY 4.0 preprint arXiv:2609.26104 (runout against normalized time; free
  surfaces at 0.109, 0.235 and 0.607 s) and maps them to metres with the axis labels and the 0.05 m grid of each
  panel. It needs PyMuPDF: `uvx --from pymupdf python -I extract_collapse.py <pdf> <out.json>`. The processed
  record is `examples/mpm_soil/data/bui2008_column_collapse.json` of the newton-calibration case.
- `explore_subsoiler_tool.py` is the diagnostic outside both subsoiler calibration designs: the training depth
  (0.20 m) at low soil-tool friction, with the soil friction of the prior. Run from a newton-calibration checkout.

The collapse calibrations ran on the workstation GPU with the `column_collapse` case; the subsoiler predictions
and calibrations ran on OSMO (`../osmo-rev3/sand`, kinds `subsoiler_sweep` and `subsoiler_calibrate`).
`../export_followup.py` collects both into `data/column_collapse.json` and `data/subsoiler.json`.

Column-collapse diagnosis (revision of 6 December 2026):

- `collapse_diag.py` runs the collapse replica at the measured friction with one numerical variant
  (time step, voxel size, strain or collider basis, transfer, integration, overpacking recovery, floor
  friction) and records the material's area, packing, speeds, solver iterations and the scores
  through time. `export_collapse_diagnostics.py` collects the variants into
  `data/collapse_diagnostics.json`.
- `sliding_layer.py` launches layers one to eight particles thick along a rough floor and records
  how far they slide, the check that the floor contact stops thin layers.
- `calibrate_vr.py` repeats the declared collapse calibration with the solver's overpacking recovery.

Videos of the paper (revision of 7 December 2026; set `NEWTON_CALIBRATION` to a newton-calibration checkout):

- `compare_sim.py` simulates the column collapse at the measured friction to 0.9 s with one numerical variant and
  stores positions and speeds every 10 ms; `render_compare.py` renders the default against the overpacking recovery,
  coloured by speed, with the runout and the farthest particle against time.
- `rod_law_video_sim.py` simulates rod intrusion into the loosest and densest sand with the calibrated packing law and
  records each particle's plastic volume ratio; `render_rod_law.py` renders the packing fraction around the rod and the
  force against depth.

Rod pull-out with the packing law (revision of 7 December 2026):

- `pullout_law_sweep.py` predicts the 15 straight rods of the pull-out case (C) with the constant friction or with the
  packing law at one slope and critical packing; `export_pullout_law.py` collects the five runs into
  `data/pullout_packing_law.json`.
- The runs used Newton's attribute names of that day, `mpm:packing_dilatancy`, `mpm:packing_fraction` and
  `mpm:critical_packing_fraction`. These scripts and `rod_law_video_sim.py` use the names proposed to Newton,
  `mpm:solid_fraction_slope`, `mpm:solid_fraction` and `mpm:solid_fraction_critical`, for the same law.
