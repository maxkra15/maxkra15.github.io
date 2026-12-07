"""Build the short paper (index.html) of the MPM soil study from its sections, reusing the report's style.

    python3 build_paper.py <report dir>

The full record moves to supplement.html (see make_supplement.py); this page cites it for every detail.
"""

import json

PR = '<a href="https://github.com/newton-physics/newton/pull/5885">newton-physics/newton#5885</a>'
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

TITLE = "Implicit MPM soil in Newton: what it predicts from measured parameters, and what calibration adds"
DESCRIPTION = ("Newton's implicit material point method tested against published soil experiments with open force data "
               "(granular plate and rod intrusion, a granular column collapse, plate sinkage in moist sand and a robot "
               "raking workflow), predicted from independently measured parameters and calibrated with newton-calibration "
               "on declared training data, with a packing law added to the solver.")

FIGURES = {}   # id -> number, filled in order of appearance
VIDEOS = {}
TABLES = {}


def fig(kind, key):
    store = {"fig": FIGURES, "video": VIDEOS, "table": TABLES}[kind]
    if key not in store:
        store[key] = len(store) + 1
    return store[key]


def figure(key, src, w, h, alt, caption, exports=True):
    n = fig("fig", key)
    links = (f'<div class="exports"><a href="figures/{src}.svg">SVG</a><a href="figures/{src}.pdf">PDF</a>'
             f'<a href="figures/{src}.png">PNG</a></div>') if exports else ""
    return (f'<figure id="fig-{key}"><img src="figures/{src}.svg" width="{w}" height="{h}" alt="{alt}" loading="lazy">'
            f"<figcaption><strong>Figure {n}.</strong> {caption}</figcaption>{links}</figure>\n")


def video(key, name, w, h, alt, caption, narrow=False):
    n = fig("video", key)
    cls = "video-figure narrow" if narrow else "video-figure"
    return (f'<figure id="video-{key}" class="{cls}"><video class="loop" muted loop playsinline preload="metadata" '
            f'poster="media/{name}.jpg" width="{w}" height="{h}" aria-label="{alt}"><source src="media/{name}.mp4" '
            f'type="video/mp4"></video><img class="poster" src="media/{name}.jpg" width="{w}" height="{h}" alt="{alt}" '
            f'loading="lazy"><figcaption><strong>Video {n}.</strong> {caption}</figcaption><div class="exports"><a '
            f'href="media/{name}.mp4">MP4</a><a href="media/{name}.jpg">Poster</a><span>loops; click to pause</span>'
            f"</div></figure>\n")


def size(report, src):
    from PIL import Image  # noqa: PLC0415

    return Image.open(report / "figures" / f"{src}.png").size


def cite(key, text):
    return f'<a href="#ref-{key}">{text}</a>'


def build(report: Path):
    head = (HERE / "head.html").read_text()
    head = re.sub(r"<title>.*?</title>", f"<title>{TITLE}</title>", head, count=1)
    head = re.sub(r'<meta name="description" content="[^"]*">', f'<meta name="description" content="{DESCRIPTION}">',
                  head, count=1)
    tail = (HERE / "tail.html").read_text()
    refs = json.loads((HERE / "refs.json").read_text())
    refs.update(json.loads((HERE / "refs_new.json").read_text()))
    body = []
    S = body.append

    # ---------------------------------------------------------------- header and abstract
    S('<body><main>\n<header><p class="no-print" style="font-size:13px;margin:0 0 22px"><a href="../../">← All '
      'reports</a></p><div class="eyebrow">Newton · Implicit material point method · Soil–tool interaction</div>\n'
      f"<h1>{TITLE}</h1>\n"
      '<p class="subtitle">Five published experiments with open force data, from granular intrusion to moist field '
      "sand and a robot workflow, replicated in Newton's implicit material point method, predicted from independently "
      "measured parameters and calibrated from forces with newton-calibration.</p>\n"
      '<div class="byline">Maximilian Krause · 26 November 2026, revised 7 December 2026 · Newton 1.9.0.dev0 '
      "(<code>9deb629</code>) with a local packing-law change · Warp 1.20 development builds · NVIDIA RTX PRO 6000 "
      'Blackwell and, through OSMO, L40S GPUs · <a href="supplement.html">Supplement: the full record</a></div>'
      "</header>\n")
    S('<nav aria-label="Report sections"><a href="#abstract">Abstract</a><a href="#introduction">Introduction</a>'
      '<a href="#background">Background</a><a href="#method">Newton\'s MPM</a><a href="#experiments">Experiments</a>'
      '<a href="#predictions">Predictions</a><a href="#calibration">Calibration</a><a href="#packing">Packing law</a>'
      '<a href="#discussion">Discussion</a><a href="#conclusion">Conclusion</a><a href="#open">Open items</a><a href="#references">References</a>'
      '<a href="supplement.html">Supplement</a></nav>\n\n')
    S('<section id="abstract"><h2>Abstract</h2>\n<p class="abstract">Robots that dig, rake or drive on soil are trained '
      "in simulators whose soil forces are rarely checked against measurements. We test the implicit material point "
      "method (MPM) of the Newton physics engine, which treats soil as a continuum with pressure-dependent plastic "
      "strength, against published experiments with open force data, and calibrate it with newton-calibration, which "
      "fits material parameters on declared training data, checks that the result does not depend on the time step, and "
      "validates it on held-out conditions. From independently measured friction angles, MPM predicts plate intrusion "
      "into loose and coarse dry granular media within 7–12 % of the largest measured stress and, once a numerical loss "
      "of volume is corrected, the deposit of a collapsing granular column within the measurement scatter; calibrating "
      "on that deposit recovers the measured friction angle within 0.4°. With one constant friction, MPM misses wherever "
      "the soil's state sets the force: rod resistance rises 5- to 16-fold with packing while a constant friction rises 1.1-fold, closely packed "
      "media come out twice too stiff, and moist field sand reaches a tenth of the measured pressure. Calibration was "
      "accepted for three granular media and for a robot raking workflow on synthetic logs, and refused, with a reason, "
      "where the model could not represent the data. A packing law we added to the solver, in which friction and "
      "dilatancy follow each particle's packing, reproduces the packing effect in rod intrusion, predicts closely "
      "packed media from loose ones with a small slope, and raises the pull-out force of buried rods from about half "
      "of the measured one to 55–101 %; it is proposed to Newton as an experimental feature.</p>\n"
      '<div class="findings">'
      "<div class=\"finding\"><b>7–12 %</b><p>Error of plate-intrusion stresses predicted from measured friction for "
      "loose and coarse granular media; a granular collapse is predicted within the scatter once volume is conserved."
      "</p></div>"
      "<div class=\"finding\"><b>5–16×</b><p>Rise of rod resistance with packing. A constant friction gives 1.1×; a "
      "packing law in the solver reproduces the rise.</p></div>"
      "<div class=\"finding\"><b>4 of 44</b><p>Calibrations accepted. Every other run stopped with a named reason: the "
      "model, the search or the numerics.</p></div></div>\n</section>\n\n")

    # ---------------------------------------------------------------- 1 introduction
    S('<section id="introduction"><h2><span class="n">1</span>Introduction</h2>\n'
      "<p>Robots that dig, rake, plough or drive on deformable ground act on soil through forces that decide whether a "
      "scoop fills, a wheel slips or a tool stalls. Learning such behaviour in simulation needs those forces to be "
      "right, yet soil simulators are usually tuned until the motion looks plausible, and their forces are rarely "
      f"compared with measurements. Newton, an open GPU physics engine for robotics {cite('newton', '(Newton contributors, 2026a)')}, "
      "includes an implicit material point method (MPM) for granular and soil-like materials that is fast enough to "
      "simulate many soil scenes in parallel.</p>\n"
      "<p>We ask two questions. How well does this MPM predict soil–tool forces from material parameters that were "
      "measured independently, without fitting? And where it does not, can calibration from measured forces close the "
      "gap, and how can a user tell whether a calibrated model can be trusted? We follow verification and validation "
      f"practice {cite('oberkampf2010', '(Oberkampf &amp; Roy, 2010)')}: we replicate published experiments as built, "
      "predict them from independent parameters, calibrate on declared training data, validate on held-out conditions, "
      "and check that the numerics do not decide the result. The paper contributes:</p>\n<ul>"
      "<li>five experiments with open data, chosen to cover dry granular intrusion, granular flow, packing and moist "
      "natural sand, plus a robot workflow, replicated in Newton (Section 4);</li>"
      "<li>the predictions from independent parameters and their limits, including a numerical loss of volume that "
      "biased a granular collapse (Section 5);</li>"
      "<li>what calibration with newton-calibration delivered and what its guards refused (Section 6);</li>"
      "<li>a packing law in Newton's solver, in which friction and dilatancy follow each particle's packing, and its "
      "first tests (Section 7).</li></ul>\n"
      "<p>Runs that ended without a conclusion about the model, stopped by a compute budget or by a time step that was "
      "not converged, are listed as open items in Section 10, at the end. The <a href=\"supplement.html\">supplement</a> holds the "
      "full record: nine experiments, every calibration run, the study of numerical uncertainty and the details of each "
      "replica.</p>\n</section>\n\n")

    # ---------------------------------------------------------------- 2 background
    t1 = fig("table", "approaches")
    S('<section id="background"><h2><span class="n">2</span>Background: how soil–tool forces are modelled</h2>\n'
      f"<p>Four families of models predict forces between tools or vehicles and soil (Table {t1}). They trade "
      "generality against cost and against the number of parameters that must be measured for each soil.</p>\n"
      '<div class="table-scroll"><table class="text" id="table-approaches"><caption><strong>Table '
      f"{t1}.</strong> Approaches to soil–tool forces.</caption><thead><tr><th>Approach</th><th>How it works</th>"
      "<th>Strengths</th><th>Limits</th></tr></thead><tbody>"
      f"<tr><th>Terramechanics {cite('wong2008', '(Wong, 2008)')}</th><td>empirical relations of pressure to sinkage "
      "and shear stress to slip, fitted to plate tests (bevameters) of the ground</td><td>fast; standard for wheels and "
      "tracks</td><td>valid for the geometry and soil state tested; no material flow</td></tr>"
      f"<tr><th>Resistive force theory {cite('li2013', '(Li et al., 2013;')} {cite('askari2016', 'Askari &amp; Kamrin, 2016)')}"
      "</th><td>force on an intruder as the sum of local stresses on its surface elements, tabulated from plate "
      "experiments in the medium</td><td>real time; accurate for dry granular media at low speed</td><td>needs a "
      "stress table per medium; no flow or history</td></tr>"
      f"<tr><th>Discrete elements {cite('cundall1979', '(Cundall &amp; Strack, 1979)')}</th><td>every grain a rigid body "
      "with contact laws</td><td>packing, dilatancy and flow emerge</td><td>millions of grains for a robot-scale bed; "
      "contact parameters calibrated to bulk tests</td></tr>"
      f"<tr><th>Continuum: FEM, SPH, MPM {cite('sulsky1994', '(Sulsky et al., 1994;')} "
      f"{cite('bui2008', 'Bui et al., 2008)')}</th><td>soil as a continuum with a plasticity model such as Drucker–Prager "
      f"{cite('drucker1952', '(Drucker &amp; Prager, 1952)')}</td><td>bulk parameters from standard tests; any tool "
      "geometry; MPM follows large deformation and flow</td><td>accuracy set by the constitutive model and the "
      "discretization</td></tr></tbody></table></div>\n"
      f"<p>The material point method {cite('sulsky1994', '(Sulsky et al., 1994;')} "
      f"{cite('devaucorbeil2020', 'de Vaucorbeil et al., 2020)')} carries the material on particles and solves the "
      "equations of motion on a background grid at every step, so it follows large deformations, free surfaces and "
      "contact without a deforming mesh. With a pressure-dependent yield criterion it has reproduced granular collapses, "
      f"silo flows and intrusion {cite('dunatunga2015', '(Dunatunga &amp; Kamrin, 2015;')} "
      f"{cite('xie2023', 'Xie et al., 2023)')} and forces on wheels in dry sand {cite('agarwal2019', '(Agarwal et al., 2019)')}, "
      f"and it animates sand in graphics {cite('klar2016', '(Klár et al., 2016)')}. "
      f"{cite('daviet2016', 'Daviet and Bertails-Descoubes (2016)')} made it implicit for rigid-plastic granular "
      "material, so that the time step is no longer limited by the material's stiffness; Newton's solver follows that "
      "formulation.</p>\n"
      "<p>All these continuum models share the limitation this paper keeps returning to: one friction angle describes a "
      "granular material at one state, while the strength of real soil depends on its packing, moisture and history. "
      "Critical-state soil mechanics describes how dense soil dilates and loose soil contracts towards a critical "
      f"packing {cite('been1985', '(Been &amp; Jefferies, 1985;')} {cite('bolton1986', 'Bolton, 1986)')}, granular "
      f"physics expresses the same idea as a dilatancy law {cite('roux1998', '(Roux &amp; Radjai, 1998;')} "
      f"{cite('pailha2009', 'Pailha &amp; Pouliquen, 2009)')}, and a density-dependent critical-state model in finite "
      f"elements {cite('kruger2026', '(Kruger et al., 2026)')} was recently fitted to one of the datasets used here."
      "</p>\n</section>\n\n")

    # ---------------------------------------------------------------- 3 method
    lifecycle = (HERE / "fig_lifecycle.html").read_text()
    n_life = fig("fig", "lifecycle")
    lifecycle = re.sub(r'<figure id="fig3">', '<figure id="fig-lifecycle">', lifecycle)
    lifecycle = re.sub(
        r"<figcaption>.*?</figcaption>",
        f"<figcaption><strong>Figure {n_life}.</strong> Calibration lifecycle of newton-calibration, used for every "
        "experiment. Every simulated candidate, trace and decision is archived with hashes of the inputs, so the reported "
        "scores can be recomputed without simulation.</figcaption>", lifecycle, flags=re.S)
    S('<section id="method"><h2><span class="n">3</span>Newton\'s implicit MPM and newton-calibration</h2>\n'
      "<p><strong>The solver.</strong> Newton's <code>SolverImplicitMPM</code> represents soil as particles that carry "
      "mass, velocity and a plastic state, on a sparse grid of voxels where each step solves momentum, plasticity and "
      "contact together. The material is rigid-plastic: it does not deform until the shear stress reaches the yield "
      "limit √<i>J</i><sub>2</sub> ≤ <i>c</i>′ + <i>μp</i>, where <i>J</i><sub>2</sub> measures the shear stress, "
      "<i>p</i> is the pressure, <i>μ</i> the friction coefficient and <i>c</i>′ a cohesion term; it cannot be "
      "compressed but may separate freely. For flow in a vertical plane without dilatancy, <i>μ</i> = sin <i>φ</i> and "
      "<i>c</i>′ = <i>c</i> cos <i>φ</i> give the Mohr–Coulomb strength of friction angle <i>φ</i> and cohesion "
      "<i>c</i>. Optional parameters add a compaction cap that hardens under compression, dilatancy, viscosity and, new "
      "in this work, a packing law (Section 7). Rigid tools and walls are colliders with Coulomb friction. The numerical "
      "choices that matter are the voxel size, the time step, the number of solver iterations and the bases on which the "
      "solver represents stress and contact; the supplement shows how much each moves the results.</p>\n"
      f"<p><strong>Calibration.</strong> newton-calibration {cite('newtoncal', '(newton-calibration contributors, 2026)')} "
      f"turns measured forces into calibrated parameters through a fixed sequence (Figure {n_life}). It simulates the "
      "prior parameters; repeats the training simulations at half the time step at three points of the parameter box and "
      "stops if any value moves by more than one observation scale (the <em>time-step check</em>); tests which parameter "
      f"combinations the data determine; searches the box with CMA-ES {cite('hansen2001', '(Hansen &amp; Ostermeier, 2001)')} "
      "or a grid; retests the best candidate; and validates it on held-out conditions. Errors are counted in observation "
      "scales, the scatter of repeated tests or a stated fraction of the measured value. A calibration is accepted only "
      "if the mean squared error on the held-out data is at most one scale² and no held-out value is more than three "
      "scales off. Every run ends with an outcome that says why it stopped: <code>accepted</code>, "
      "<code>rejected_numerics</code> (time-step check failed), <code>no_feasible_candidate</code> (no parameters keep "
      "every training value within four scales) or <code>rejected_validation</code> (fits training, misses held-out data)."
      "</p>\n" + lifecycle + "\n</section>\n\n")

    # ---------------------------------------------------------------- 4 experiments
    t2 = fig("table", "experiments")
    w, h = size(report, "replicas")
    n_rep = fig("fig", "replicas")
    S('<section id="experiments"><h2><span class="n">4</span>Experiments and why we chose them</h2>\n'
      "<p>We looked for experiments with open force data, independently measured material parameters and a geometry "
      f"that can be built as in the laboratory, and chose five that each test one thing a soil simulator for robots "
      f"must get right (Table {t2}, Figure {n_rep}). Each replica follows the laboratory setup: tool geometry and speed, "
      "container, bulk density and the measured friction angle or strength; assumptions are stated in the supplement. "
      "The supplement also covers four further experiments: rod pull-out from sand and a subsoiler in clay, which the "
      "model could not fit, and probe penetration into loam and plate loading of clay in a centrifuge, which remained "
      "inconclusive (Section 10).</p>\n"
      f'<div class="table-scroll"><table class="text" id="table-experiments"><caption><strong>Table {t2}.</strong> The '
      "experiments of this paper.</caption><thead><tr><th>Experiment</th><th>Data</th><th>What it tests</th><th>Why it "
      "matters for robots</th></tr></thead><tbody>"
      f"<tr><th>Plate intrusion {cite('li2013', '(Li et al., 2013)')}</th><td>stress on a 3.8 × 2.5 cm plate moved "
      "through five dry granular media at 78–91 combinations of attack and travel angle; loose and close packings</td>"
      "<td>friction-only granular strength</td><td>the reference data of resistive force theory, used for legged and "
      "wheeled locomotion</td></tr>"
      f"<tr><th>Rod intrusion {cite('ruck2025', '(Ruck et al., 2025)')}</th><td>force against depth of a 12.7 mm rod "
      "pushed into sand, glass beads and a lunar simulant at 10–14 packings each</td><td>strength against packing</td>"
      "<td>packing changes by a few per cent from bed to bed and from site to site</td></tr>"
      f"<tr><th>Column collapse {cite('bui2008', '(Bui et al., 2008)')}</th><td>free surfaces at three times and runout of "
      f"a 0.2 × 0.1 m column of aluminium rods, digitized by {cite('xie2023', 'Xie et al. (2023)')}</td><td>granular flow "
      "and arrest</td><td>the standard benchmark of continuum granular flow; tests dynamics, not only forces</td></tr>"
      f"<tr><th>Plate sinkage {cite('kruger2023', '(Kruger et al., 2023;')} {cite('kruger2025', 'Kruger, 2025)')}</th>"
      "<td>bevameter pressure against sinkage after five preparations of a moist field sand</td><td>moist natural "
      "soil</td><td>the standard terramechanics test for vehicles</td></tr>"
      "<tr><th>Robot raking (synthetic)</th><td>a Franka arm drags a rake through a bin; force logs generated with known "
      "parameters</td><td>calibration from robot logs</td><td>the workflow a robot team would run; known parameters "
      "test whether it recovers them</td></tr></tbody></table></div>\n")
    S(figure("replicas", "replicas", w, h,
             "Five panels: a plate moving through a granular bed, a rod pushed into loose and dense sand beds, a plate "
             "sinking into moist sand, a granular column collapsing along a floor, and a robot arm raking soil in a bin.",
             "The five experiments as replicated in Newton's implicit MPM: (a) plate intrusion, coloured by displacement; "
             "(b) rod intrusion into the loosest and densest sand; (c) plate sinkage in moist sand with the laboratory "
             "parameters and a calibrated grid point; (d) column collapse at 0.23 s, coloured by particle speed, with the "
             "measured free surface; (e) the robot rake."))
    S("</section>\n\n")

    # ---------------------------------------------------------------- 5 predictions
    w4, h4 = size(report, "rft-media")
    w5, h5 = size(report, "column-collapse")
    w6, h6 = size(report, "collapse-diagnostics")
    n_media = fig("fig", "rft-media")
    S('<section id="predictions"><h2><span class="n">5</span>What MPM predicts from measured parameters</h2>\n'
      '<h3 id="intrusion"><span class="n">5.1</span>Dry granular intrusion</h3>\n'
      "<p>With the friction from the tabulated angle of repose, the replica predicts the stresses on the plate within "
      "7–12 % of the largest measured stress, over all 78–91 motions, for the loosely packed poppy seeds and 0.3 mm glass "
      f"beads and for the coarse 3 mm glass beads (Figure {n_media}). The closely packed poppy seeds and fine glass beads "
      "come out about twice too stiff: their tabulated angles, 47° and 35°, measured on the dense packings, overstate the "
      "strength the plate meets, and frictions calibrated on these media lie close to those of the loose packings "
      f"(Section 6). Video {fig('video', 'plate')} shows one plate motion.</p>\n")
    S(figure("rft-media", "rft-media", w4, h4,
             "Scatter plots of simulated against measured plate stress for five granular media.",
             "Plate intrusion: simulated against measured stress per unit depth for the five media of Li et al. (2013), with "
             "parameters from the literature (blue) and calibrated (amber), 73 held-out motions each. Diagonal: perfect "
             "agreement."))
    S(video("plate", "plate-intrusion", 960, 495,
            "A plate moving through a granular bed coloured by displacement, beside stress against depth.",
            "Plate intrusion into loosely packed poppy seeds with parameters from the literature: the bed, coloured by "
            "the displacement since the start, and the simulated stress on the plate against depth next to the fit of "
            "the measured stresses."))
    n_col = fig("fig", "column-collapse")
    n_diag = fig("fig", "collapse-diagnostics")
    n_v1 = fig("video", "collapse")
    S('<h3 id="flow"><span class="n">5.2</span>Granular flow: the column collapse</h3>\n'
      "<p>With the measured friction angle of the rods (21.9°), the first replica of the column collapse followed the "
      "measured free surfaces within a few millimetres and the runout within 8 mm until 0.34 s, but left the final "
      "deposit about 3 mm low. The cause was numerical. With the solver's default discretization the particles pack "
      f"slightly closer as they flow, and the material loses 4 % of its volume by 0.6 s, 7 % at half the voxel size "
      f"(Figure {n_diag}a). The solver's experimental overpacking recovery, which feeds the measured packing back into "
      "its incompressibility constraint, keeps the volume within 2 %; the measured deposit is 1.5 % larger than the "
      "column. With it, the measured friction predicts the final deposit within the measurement scatter, and halving "
      f"the time step or the voxel size changes the prediction by less than 0.6 scales (Figure {n_col}).</p>\n"
      "<p>Two features are still missed. 0.11 s after the release the experiment's front is steep, 35 mm high 1 cm "
      "behind its tip, while every simulation, like a published implicit MPM (Xie et al., 2023), has a thin tongue there. "
      f"And the simulated material comes to rest about 0.1 s after the rods do (Video {n_v1}): when the rods stopped, at "
      "0.61 s, a surface layer was still sliding down the simulated deposit and a thin film was spreading along the floor, "
      "so the simulated runout at that moment is 5 cm too long, while the thick front finally stops 1.3–2.3 cm beyond "
      "the measured one. An isolated layer launched along the same floor stops exactly as Coulomb friction predicts; the "
      "slow end of the flow belongs to a material with one constant friction, which approaches its angle of repose "
      f"gradually, where real grains jam. How far the film gets depends on the discretization (Figure {n_diag}b, c), so "
      "the runout at rest is not a usable observable for this model.</p>\n")
    S(figure("column-collapse", "column-collapse", w5, h5,
             "Three free-surface profiles of a collapsing granular column and a plot of runout against time, measured and "
             "simulated.",
             "Column collapse of aluminium rods: (a) measured free surfaces at three times (circles; digitized from Xie et "
             "al., 2023) and the prediction from the measured friction, with the default discretization (dashed) and with "
             "overpacking recovery (solid); the cross is the implicit MPM of Xie et al. at the early front. (b) Runout "
             "against time; the last simulated point is still moving."))
    S(video("collapse", "collapse-runout", 1200, 768,
            "Two simulations of a collapsing granular column coloured by particle speed, above a plot of runout against "
            "time.",
            "The column collapse with the default discretization (top) and with overpacking recovery (bottom), coloured by "
            "particle speed, pausing at the three measured times with the measured free surface. Below: the runout (edge "
            "of the deposit at least one rod thick) and the farthest particle against time, with the measured runout. The "
            "default loses volume; both keep sliding after the rods have come to rest at 0.61 s."))
    S(figure("collapse-diagnostics", "collapse-diagnostics", w6, h6,
             "Three panels: change of the simulated material's area against time, the farthest particle against time, "
             "and the deposit objective against the final runout for numerical variants.",
             "Column collapse at the measured friction under 19 numerical variants: (a) change of the material's area, "
             "for the default discretization, half the voxel size, overpacking recovery at both voxel sizes, the P1d "
             "strain basis and GIMP integration; the circle is the measured deposit. (b) Farthest particle against time; "
             "the dashed line marks when the rods came to rest. (c) Deposit objective against the runout at 0.61 s for "
             "every variant; dashed: acceptance limit."))
    n_rod = fig("fig", "packing-law-rods")
    S('<h3 id="packing-effect"><span class="n">5.3</span>Packing</h3>\n'
      "<p>Rod resistance rises 5- to 16-fold between the loosest and the densest beds of each medium of Ruck et al. "
      f"(Figure {n_rod}), while the replica with a constant friction follows only the 12–16 % rise of the bulk density "
      "and rises 1.1- to 1.2-fold: it is too strong at the loosest packings and three to five times too weak at the "
      "densest. The same mismatch explains the closely packed media of the plate intrusion. Section 7 adds packing to the "
      "model.</p>\n"
      '<h3 id="moist"><span class="n">5.4</span>Moist natural sand</h3>\n'
      "<p>With the friction of the drained triaxial tests at each preparation's density, which already makes the "
      "friction depend on packing, and the measured cohesion of zero, the replica reaches about a tenth of the plate "
      "pressure measured at 80 mm sinkage in moist Cullinan sand, and it barely distinguishes the preparations, whose "
      "measured pressures differ far more than their densities (supplement). Calibrating the cohesion, or the solver's "
      "compaction hardening, did not reproduce how the pressure grows with sinkage either (Section 6). Packing alone "
      "therefore does not explain this case; the suction of a sand with 6.5 % water and the structure each preparation "
      "leaves are the likely missing pieces, and neither is in the model.</p>\n</section>\n\n")

    # ---------------------------------------------------------------- 6 calibration
    t3 = fig("table", "outcomes")
    S('<section id="calibration"><h2><span class="n">6</span>What calibration adds</h2>\n'
      "<p>Across the nine experiments of the supplement, newton-calibration ran 44 calibrations with about 1,600 "
      "simulated candidates and 540 GPU-hours. Four were accepted. The others stopped with an outcome that tells the user "
      f"what to do next (Table {t3}).</p>\n"
      f'<div class="table-scroll"><table class="text" id="table-outcomes"><caption><strong>Table {t3}.</strong> What MPM '
      "predicts and what calibration added, per experiment.</caption><thead><tr><th>Experiment</th><th>Prediction from "
      "measured parameters</th><th>Calibration</th><th>Outcome</th></tr></thead><tbody>"
      "<tr><th>Plate intrusion</th><td>7–12 % for loose and coarse media; close packings twice too stiff</td><td>two "
      "parameters fitted on five motions predict 73 held-out motions (loose poppy seeds: stress error 0.018 and 0.016 "
      "against 0.036 and 0.027 N/cm³ without fitting)</td><td>accepted for 3 of 5 media; the close packings rejected in "
      "validation</td></tr>"
      "<tr><th>Rod intrusion</th><td>misses the 5–16-fold rise with packing</td><td>packing laws fit the training "
      "packings and most held-out ones (Section 7)</td><td>rejected in validation at the densest packing</td></tr>"
      "<tr><th>Column collapse</th><td>deposit within the scatter once volume is conserved</td><td>friction 22.3° "
      "against 21.9° measured; 30 of 31 held-out values within 1.2 scales</td><td>rejected in validation for the early "
      "front alone</td></tr>"
      "<tr><th>Plate sinkage</th><td>about a tenth of the measured pressure</td><td>neither friction and cohesion nor "
      "compaction hardening reproduces how the pressure grows with sinkage</td><td>no feasible parameters</td></tr>"
      "<tr><th>Robot raking</th><td>8.1 N error with a generic guess</td><td>friction recovered; all five strokes within "
      "1.0–2.0 N, two of them held out</td><td>accepted on synthetic logs</td></tr></tbody></table></div>\n"
      "<p><strong>Delivered.</strong> Where the model can represent the material, calibration improves on the prediction "
      "and the improvement holds on held-out data: for three granular media of the plate intrusion, and for the robot "
      "workflow, where calibrating on three strokes of synthetic force logs recovered the friction that generated them. "
      f"The same lifecycle applies unchanged to a robot that logs its own tool forces (Video {fig('video', 'rake')}).</p>\n"
      + video("rake", "franka-rake", 400, 370,
              "A robot arm dragging a rake through a soil bin, above a plot of drag force against time.",
              "The robot raking workflow: a Franka arm replays logged joint positions and drags a rake through the "
              "simulated bin; below, the drag force of the synthetic log, of the generic guess and of the calibrated "
              "soil.", narrow=True) +
      "<p><strong>Refused, with a reason.</strong> The refusals were as informative as the acceptances. Validation caught "
      "parameters that only compensate: in the subsoiler of the supplement, a fit at one working depth needed a "
      "soil–tool friction of 0.10, far below that of steel, and missed the vertical force at the other depths by up to a "
      "factor of two. The limit of three scales per held-out value caught local misses that an average hides: the "
      "recalibrated collapse was rejected for its early front alone. <code>no_feasible_candidate</code> marked a model "
      "that cannot represent the data, as for moist sand, and once a search that stopped early: the subsoiler's first "
      "search never reached the region where a larger search later found a fit. The time-step check stopped 22 runs "
      "before they could fit numerical error into the parameters; those cases are open items (Section 10).</p>\n"
      "<p><strong>Missed.</strong> Two problems passed every guard. The first collapse calibration moved the friction by "
      "3° to make up for the numerical loss of volume, which the time-step check does not see because the loss grows "
      "with resolution and with the number of steps alike; a check of volume or density belongs in the qualification. "
      "And validation returns one verdict per run, so the user learns only from the raw record that a run failed at a "
      "single point; it should report per observable.</p>\n</section>\n\n")

    # ---------------------------------------------------------------- 7 packing law
    w7, h7 = size(report, "packing-law-rods")
    n_v2 = fig("video", "rod-law")
    S('<section id="packing"><h2><span class="n">7</span>Extending the model: a packing law</h2>\n'
      "<p>Since most prediction failures trace to packing, we added the simplest critical-state mechanism to Newton's "
      "solver. Each particle's packing fraction <i>φ</i> = <i>φ</i><sub>0</sub>/<i>J</i><sub>p</sub> follows its plastic "
      "volume change <i>J</i><sub>p</sub>, and its friction and dilatancy follow <i>φ</i>: <i>μ</i> = <i>μ</i><sub>c</sub> "
      "+ <i>k</i>(<i>φ</i> − <i>φ</i><sub>c</sub>) and tan <i>ψ</i> = <i>k</i> max(<i>φ</i> − <i>φ</i><sub>c</sub>, 0), "
      f"after the dilatancy law of {cite('roux1998', 'Roux and Radjai (1998)')} in the form of "
      f"{cite('pailha2009', 'Pailha and Pouliquen (2009)')}. Dense material starts with a friction peak and dilates as it "
      "is sheared, which brings it to the critical packing <i>φ</i><sub>c</sub> and the critical friction "
      f"<i>μ</i><sub>c</sub>; loose material starts weaker (Video {n_v2}). The law sets the friction and the dilatancy of "
      "the solver's existing yield surface and flow rule, which already track <i>J</i><sub>p</sub> for compaction "
      "hardening. With <i>k</i> = 0, the default, the solver is unchanged. We have proposed the law to Newton as an "
      f"experimental feature (draft pull request {PR}). There its attributes are named after the solid fraction "
      "(<code>mpm:solid_fraction</code>, <code>mpm:solid_fraction_critical</code>, "
      "<code>mpm:solid_fraction_slope</code>), because the solver already uses “packing” for the space its "
      "particles fill, and all 321 implicit-MPM tests of current Newton pass.</p>\n"
      "<p><strong>Rod intrusion.</strong> Without fitting, with the tabulated angle as the critical friction, the critical "
      "packing reported by Ruck et al. and <i>k</i> = 4, the law reproduces how strongly rod resistance rises with "
      "packing: 6.6-fold in sand against 6.4-fold measured and 8.7-fold in the lunar simulant against 8.1-fold, where a "
      f"constant friction gives 1.1–1.2-fold (Figure {n_rod}). Calibrated on every third packing of sand, its two "
      "parameters (<i>μ</i><sub>c</sub> = 0.61, <i>k</i> = 3.9) fit the training packings and predict seven of the nine "
      "held-out packings within 1.2 scales. The run was rejected for the densest packing, where the measured slope "
      "nearly doubles between <i>φ</i> = 0.610 and 0.615; a law of the initial friction with three parameters missed it "
      "the same way. In the lunar simulant the best fit follows the twelvefold rise above the critical packing but not "
      "the loosest bed, which is measured stronger than the next three, so no candidate was feasible. For the glass beads "
      "the time-step check stopped the calibration (Section 10).</p>\n"
      "<p><strong>Plate intrusion.</strong> With <i>k</i> = 1, the law predicts the close packings of the poppy seeds and "
      "the fine glass beads from their loose packing's friction within 9 % of the largest measured stress, as well as "
      "frictions calibrated on the close packings themselves and four times better than their tabulated angles. With "
      "<i>k</i> = 4 they come out twice too stiff, at either time step. The slope that fits is therefore not the same in "
      "both experiments, and loose material in this law cannot contract back towards the critical state; a compaction cap "
      "that depends on the packing would add that.</p>\n"
      "<p><strong>Rod pull-out.</strong> With a constant friction the simulated peak force of the 15 rods of "
      f"{cite('douglas2026', 'Douglas et al. (2026)')} is 20–54 % of the measured one, and no friction fits both "
      "short and long rods (supplement Section 3.4). Without fitting, with the tilt-table friction as the critical "
      "friction, <i>φ</i><sub>0</sub> from the bulk density and an assumed grain density, and four settings declared "
      "together (<i>k</i> = 3 or 4, <i>φ</i><sub>c</sub> = 0.57 or 0.59), the law raises the four 5 cm rods buried 5–20 cm "
      "deep from 42–54 % of the measured force to 55–72 % at the weakest setting and 72–101 % at the strongest. The "
      "eleven rods that reach the surface stay at 17–38 %: the dilation the law adds raises the resistance of the "
      "confined, buried rods but not of those at the surface, whose deficit remains unexplained.</p>\n")
    S(figure("packing-law-rods", "packing-law-rods", w7, h7,
             "Three panels of rod-intrusion force slope against packing fraction for sand, glass beads and a lunar "
             "simulant, measured and simulated with a constant friction and with the packing law.",
             "Rod intrusion against packing: slope of the force against depth for (a) silica sand, (b) glass beads and (c) "
             "LHS-1 lunar simulant, measured (band: one observation scale) and simulated with a constant friction "
             "(dashed), with the packing law at <i>k</i> = 4 without fitting (solid; thin lines in a: <i>k</i> = 1, 2, 8, "
             "16), calibrated on sand (circles: training filled, held out open) and the best fit for LHS-1 (crosses). "
             "Dotted: the critical packing of Ruck et al. (2025)."))
    S(video("rod-law", "rod-packing-law", 1200, 624,
            "Two cross-sections of sand beds around a rod coloured by packing fraction, beside force against depth.",
            "Rod intrusion into the loosest (left) and densest (middle) sand with the calibrated packing law, coloured by "
            "the particles' packing fraction; white is the critical packing. The dense bed dilates around and below the "
            "rod. Right: force against depth, simulated and measured. The densest bed is the held-out packing the law "
            "misses (58 % of the measured slope)."))
    S("</section>\n\n")

    # ---------------------------------------------------------------- 8 discussion
    S('<section id="discussion"><h2><span class="n">8</span>Discussion and limitations</h2>\n'
      "<p>Implicit MPM in Newton predicts dry granular forces and flow from a measured friction angle when the material "
      "is near its critical state, and calibration can then be trusted on held-out conditions. Where the soil's state "
      "sets the strength, calibrating one constant friction cannot fix the model: the fits compensate at the training "
      "conditions and fail elsewhere, and newton-calibration says so instead of releasing them. For packing in dry "
      "granular media this was the missing physics: friction and dilatancy that follow the packing reproduced the "
      "packing effect in rod intrusion, predicted close packings from loose ones and recovered most of the pull-out "
      "force of buried rods (Section 7). For moist sand it was "
      "not: friction from the triaxial tests at each preparation's density and the solver's compaction hardening were "
      "both tried, and neither reproduced how the pressure grows with sinkage, which leaves suction and structure, not "
      "yet in the model; the packing law of Section 7 was not run on this case. Numerical choices matter as much as material parameters in two places: "
      "the default discretization loses volume in dense granular flow, and the end of a granular flow depends on the "
      "transfer and integration schemes.</p>\n<ul>"
      "<li>The five experiments of this paper were chosen from nine; the column collapse was added after the first "
      "results, to test a case inside the model's expected range.</li>"
      "<li>Several datasets are single tests (moist sand, collapse) or digitized from a figure (collapse); the robot logs "
      "are synthetic.</li>"
      "<li>The packing law was tested on three experiments with few settings and is proposed to Newton as an "
      "experimental feature; the overpacking recovery is experimental in Newton.</li>"
      "<li>Results hold for the resolutions, time steps and solver settings tested, on the stated Newton and Warp "
      "revisions.</li></ul>\n</section>\n\n")

    # ---------------------------------------------------------------- 9 open items
    S('<section id="conclusion"><h2><span class="n">9</span>Conclusion</h2>\n'
      "<p>Implicit MPM in Newton predicts soil–tool forces from measured friction for dry granular media near their "
      "critical state and, once its volume is conserved, the deposit of a granular flow; calibration recovers the "
      "measured friction from that deposit and was accepted wherever the model could represent the material. With one "
      "constant friction it misses strength that depends on the soil's state, and calibration cannot make up for that: "
      "newton-calibration refused such fits with a reason rather than releasing them. Friction and dilatancy that follow "
      "the packing recover most of that strength in dry granular media, reproducing the packing effect in rod intrusion, "
      "predicting close packings from loose ones and most of the pull-out force of buried rods, though not yet with one "
      "slope for every experiment or for rods at the surface. In moist sand, "
      "friction from the triaxial tests at each preparation's density and the solver's compaction hardening did not "
      "reproduce the measurements, which leaves suction as the next candidate. For robots on real soils, state-dependent strength in the solver matters more than further tuning of "
      "a constant friction.</p>\n</section>\n\n")
    S('<section id="open"><h2><span class="n">10</span>Open items: what to revisit</h2>\n'
      "<p>These runs ended without a conclusion about the model and should be repeated before they are used; the "
      "supplement documents each.</p>\n<ul>"
      f"<li><strong>Probe penetration into dry loam</strong> {cite('mishra2018', '(Mishra et al., 2018)')}: the "
      "time-step check stopped the calibration at 0.5 and 0.25 ms, where the forces at the stiff corner of the box still "
      "changed by 7–16 %.</li>"
      f"<li><strong>Strip plates on clay at 100 g</strong> {cite('zwanenburg2024', '(Zwanenburg et al., 2024)')}: the wide "
      "smooth plate was predicted within 9.6 kPa, but the pressures change with the time step, and the calibration was "
      "not completed.</li>"
      "<li><strong>Glass-bead rods</strong>: the time-step check stopped the calibrations of both the initial-friction "
      "law and the packing law, because the weakest loose beds do not converge with the step.</li>"
      "<li><strong>Compute budget</strong>: the first sand calibration of the rod intrusion ran out of its time budget; "
      "its repetitions are reported.</li>"
      "<li><strong>Column collapse</strong>: why the experiment's early front is steeper, and a rheology that lets a "
      "granular surface stop as abruptly as real grains do.</li>"
      "<li><strong>Packing law</strong>: compaction of loose material, one slope for different experiments, "
      "time-step convergence at large slopes, and the pull-out resistance of rods at the surface.</li>"
      "<li><strong>newton-calibration</strong>: a conservation check in the qualification, validation reported per "
      "observable, and probe points that stay within the measured force range.</li></ul>\n</section>\n\n")

    # ---------------------------------------------------------------- 10 conclusion and availability
    S('<section id="availability"><h2>Data and code</h2>\n'
      "<p>The simulations are the <code>examples/mpm_soil</code> case of newton-calibration, prepared on commit "
      "<code>c52a6ce</code> and not yet merged; the packing law ran as a local change to Newton <code>9deb629</code> "
      f"and is proposed to Newton in {PR} with renamed attributes and the same law. The "
      "<a href=\"supplement.html\">supplement</a> (<a href=\"supplement.pdf\">PDF</a>) holds the full record of all nine "
      "experiments, every calibration run, the numerical study and the details of each replica. Data, figures, videos "
      "and scripts are in this report's folder: <a href=\"data/\">data</a>, <a href=\"figures/figures.json\">figures</a>, "
      "<a href=\"scripts/\">scripts</a>, <a href=\"data/provenance.json\">provenance</a>, <a href=\"SHA256SUMS\">"
      "checksums</a>, <a href=\"CITATIONS.bib\">citation</a>. Text and figures are CC BY 4.0, code Apache-2.0.</p>\n"
      "</section>\n\n")

    # ---------------------------------------------------------------- references
    html_body = "".join(body)
    cited = sorted(set(re.findall(r'href="#ref-([a-z0-9]+)"', html_body)))
    missing = [c for c in cited if f"ref-{c}" not in refs]
    if missing:
        raise SystemExit(f"missing references: {missing}")
    items = sorted(((refs[f"ref-{c}"], c) for c in cited), key=lambda r: re.sub(r"<[^>]+>", "", r[0]).lower())
    reference_list = "".join(f'<li id="ref-{c}">{text}</li>\n' for text, c in items)
    S(f'<section id="references"><h2>References</h2>\n<ol class="references">\n{reference_list}</ol>\n</section>\n')
    S("<footer><p>Maximilian Krause · Newton MPM soil validation · <a href=\"supplement.html\">Supplement</a> · "
      "<a href=\"../../\">All reports</a></p></footer>\n</main>\n")
    page = head + "".join(body) + tail
    (report / "index.html").write_text(page)
    print(f"wrote {report / 'index.html'}: {len(cited)} references, figures {FIGURES}, videos {VIDEOS}, tables {TABLES}")


if __name__ == "__main__":
    build(Path(sys.argv[1]))
