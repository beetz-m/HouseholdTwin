# Simulation framework for avocado preparation: plan

Agreed 2026-12-08 (author + Claude, P1 / SDT-adequacy session). Builds on `docs/LAW_INVENTORY.md` (what the twin's laws
are) and `docs/SDT_CORE_PLAN.md` (one belief, core first, phases with exit tests). Phase A runs on the GPU PC.

## Question and goal

Can an avocado SDT simulate and render avocados realistically enough to support their preparation? "Realistic enough"
is decision adequacy, in the spirit of PAC: a model M is (ε, δ)-adequate for a task over a fruit family F if, for fruit
drawn from F, with probability ≥ 1 − δ, what the robot would observe and the outcomes of its actions are predicted
within ε, and decisions made from M lose at most ε against decisions made with the true world.

Emulation cannot show that the real fruit behaves like the model. It can show recoverability (the robot recovers the
fruit's latents and the laws from what it observes), robustness over a set W of plausible worlds, and sensitivity
(which parameters move decisions). The claim before bench data is conditional: *if the real avocado lies in W, the twin
is adequate*, plus the measurements that would establish that.

## Conclusion of the inventory

- The architecture is right: anatomy, belief, process laws, renderer, physics template, emulation.
- The laws that decide whether a step is *possible* (forces, torques, bruise limits) are mechanistic. The laws that
  decide whether it goes *well* (clean or torn, peels or breaks, slices or mashes) are logistic curves in ripeness
  with illustrative centres.
- At the key decision the laws contradict each other: the coded seed–flesh interface is 6–14 times weaker than the
  flesh at every stage, and relatively stronger when ripe, so a strength competition would predict clean release
  always. The logistic P(clean) alone carries the right behaviour.
- Remedy: a small mechanistic core whose parameters are physical quantities (bounded by literature, measurable on a
  bench), not a bigger simulator. A fracture core also carries over to other stone fruit; logistic curves do not.

## Layers

| Layer | Content | Status |
|---|---|---|
| 1 Anatomy and geometry | parametric Hass fruit, layers, seed, seed coat | exists |
| 2 Materials over ripeness | one module: E, G_flesh, σ_c, interface strength/toughness seed–flesh and skin–flesh, σ_skin, per-fruit factors; ripening and browning kinetics; later dry matter | to build (phase A) |
| 3 Process laws | Hertz contact and bruising; cutting (Atkins + blade friction); crack path by interface-vs-flesh competition (twist, quarters, spoon); Kendall peel; mash by compressive strength | partly exists; seven logistic curves to replace (A, B) |
| 4 Verification fidelity | FEM / cohesive-zone spot checks of layer 3 on decision-relevant outcomes | later, optional |
| 5 Observation and rendering | renders of outcome states (cut face, tear, coat, peel patches, bruises, browning) | partly exists (D) |
| 6 Plausible worlds W | literature ranges with provenance; per-fruit variation; the belief uses the same model | to build (C) |
| 7 Adequacy harness | emulation over W, sensitivity, misspecified-twin scoring (`tools/p1_sim_tests.py`) | started |

## Phases

| Phase | Work | Exit test |
|---|---|---|
| A | Materials module; seed release as a crack-path competition replacing `p_clean_twist`; quarter and spoon follow | see below |
| B | Peeling (Kendall + crack path at the skin interface) and slice-or-mash (σ_c) on the same core; the seven logistic curves of LAW_INVENTORY are deleted | unripe skin does not peel, ripe skin peels, overripe flesh comes away with the skin, very soft flesh mashes: all from the ordering of material values; per-length invariance of the peel kept |
| C | W from literature (fruit-tissue fracture energies, peel tests, interface strengths of stone fruit), each range with its source; sensitivity of every decision point to every parameter | per process an adequacy verdict in emulation and a ranked measurement list |
| D | Rendering of the new outcome states; perception atoms rerun | atoms' false-alarm and detection rates reported on the new renders |
| E | Bench tests (lab): torsion on halves, 90° peel on skin strips, skin tensile, flesh compression, knife force; ~20 fruit across ripeness each | W shrinks to measured ranges; adequacy rerun |
|   | Minimal form proposed 2026-12-13: `docs/REAL_FRUIT_CHECK.md` (40 fruit, hand tools, predictions frozen before cutting, criteria C1–C6) | revisits the 2026-12-10 decision; not yet agreed |
| F | Tracy (two UR10e): P1's "predict, then halve" | P1's pre-registered criteria |

## Phase A in detail (GPU PC)

1. **`food/avocado_materials.py`**: one place for the material functions of ripeness stage s (and per-fruit log
   factors U): E(s) (existing, SOURCED), G_flesh(s), τ_f(s) (flesh shear strength), τ_si(s) and/or G_si(s) (seed–flesh
   interface), with every constant read from the register and its status kept. The process laws
   (`avocado_process.py`, `avocado_vignette.py`), the causal model (`avocado_scm.py`) and the core belief import from
   it instead of keeping their own copies.
2. **Interface softening by its own process.** Kitchen experience (unripe flesh clings, ripe flesh releases) requires
   the interface to weaken *faster* than the flesh during ripening. Model it as the causal model's hypothesis B
   already does: τ_si(s) = τ_lo + (τ_hi − τ_lo) / (1 + exp((s − s_τ)/w)), an enzymatic loss of the interface, with
   τ_hi, τ_lo, s_τ, w ILLUSTRATIVE and stated as the assumption it is. Record the assumption in the abstraction ledger.
3. **Crack path from the competition.** Replace the independent draw `rng.random() < p_clean_twist(stage)` in
   `twist_apart`, `pull_quarter` and the spoon gouge rule by: the crack runs along the interface when
   τ_si · U_si < κ · τ_f · U_f (strength form; κ ≈ 1 for the twist, the quarter's peel-front loading as a stated
   factor), else into the flesh. p_clean then *follows* from the spread of the per-fruit factors. Keep
   `p_clean_twist` as a derived quantity (the probability over U) for the belief, not as a law.
4. **Squeeze noise.** Make the stiffness reading multiplicative (lognormal) in `end_effector.squeeze_rel_sd` users and
   `cram/avocado_pr2_demo.TrueAvocado.squeeze`, so a reading can never be ≤ 0 (found 2026-12-08: a 1 N hand press can
   read k ≤ 0).
5. **Exit test, fixed before running.**
   - Qualitative: P(clean twist) < 0.1 at stage 1.5 and > 0.9 at stage 4, emerging from the material functions (no
     logistic in stage in the process laws); P(torn quarter) ≤ P(torn twist) at every stage.
   - Consistency: `tests/` pass; the L3 action table and template checks (`tools/lineage_eval.py`) unchanged;
     `krr.abstraction_ledger` has the new assumption row.
   - Comparison: decision-mode benchmark (seeds 1000–1029, hybrid and hands, `AVOCADO_NO_MOTION=1`) rerun as arm
     `matA`; S3 and route counts reported beside krr3vr / krr3vn, and every changed decision explained.
   - Adequacy harness: `tools/p1_sim_tests.py misspec` rerun with a world on hypothesis A (the old logistic) as one of
     the misspecified worlds.
6. Update `docs/LAW_INVENTORY.md` (classes of the changed laws) and the research-desk stream.

## Decisions

- Dry matter as the eating-quality variable comes after the fracture core (phases A-B), not in phase A
  (author, 2026-12-09).

## Contact as measurement (agreed 2026-12-09, after phase A)

Inspiration (author): learned stiffness estimation from grasping (e.g. StiffNet: stiffness from grasp force and
estimated deformation). Transferred: every contact the robot makes is a measurement of the fruit's material state,
read against the twin's prediction. Before each step the robot predicts what it will feel, with a band; afterwards the
difference between predicted and felt updates the fruit's latents and, across fruit, the laws.

| contact | force signal | deformation signal | informs |
|---|---|---|---|
| squeeze / hold | grip force | finger travel, visible dent | E (ripeness) |
| knife entry | force before the skin gives | blade travel | skin stiffness, puncture strength, E by indentation |
| cut round the seed | force along the cut | depth to the seed, stop depths | G_flesh, skin resistance, seed size |
| twist | torque | twist angle to separation | interface vs flesh (strength or toughness), crack path |
| spoon lever | force | travel | interface at a peel front |
| slice / peel (phase B) | force per stroke / strip | thickness, strip angle | sigma_c, G_skin-flesh |

Two inversions, complementary:
- **Bayesian through the twin's laws** (first): the core belief gets the per-fruit factors (U_si, U_f, skin) as particle
  dimensions and likelihoods for the cut-force profile, the twist torque on both paths and "stuck" as a censored reading
  (the torque exceeded the limit); across fruit the causal model learns the population constants from the residuals.
  Decision value: the cut precedes the twist, so a tough-flesh reading predicts a harder twist for this fruit.
- **Learned inverse model** (later, StiffNet's move): a network trained on simulated contacts maps rich signals (force
  curves, depth images of the dent) to a posterior over the material state. Only when signals exceed what written
  likelihoods use, and only judged on misspecified worlds and bench fruit: trained on the twin alone it inherits the
  twin's errors.

Tests: calibration over the whole episode (squeeze, cut, twist); recovery of the right law in misspecified worlds
(energy form, tau_f x3 / /3, the former logistic); whether cut-informed twist prediction reduces stuck twists (criteria
fixed before the run). In the twin alone the loop is self-consistent by construction: wiring, not validation.

Hybrid mechanism (author decision 2026-12-09): strength and energy are two views of one quantity, the effective strength
along the crack path. The strength view (size-independent, from firmness) is the intuitive manipulation-level prior;
the energy view (sqrt(2 mu G / h)) the mechanistic refinement. Which governs is a latent of each fruit hypothesis
(particles carry the form and their own factors), moved by the fruit's contacts and, across fruit, accumulated
(tools/hybrid_identify.py: ~20-40 fruit decide). The world runs one form (AVOCADO_RELEASE_FORM).

Order: (1) fracture-energy form as a competing law + literature bound on flesh strength and toughness; (2) the loop in
the core belief + a "predicted vs felt" card per step in the SDT tab; (3) the tests; (4) population learning.

### First results (2026-12-09, SIMULATION, self-consistent worlds)

- Hybrid mechanism across fruit (tools/hybrid_identify.py --sequential, 10 sequences x 40 fruit per world): the robot's
  own twists decide the release form by 40 fruit in 10/10 (strength world) and 9/10 (energy world), never wrongly.
- The cut as a measurement (food/avocado_tasks: the force-depth slope = cutting toughness x the fruit's flesh factor):
  it halves the flesh-factor error (0.20 -> 0.11 log) but does **not** improve the twist prediction. Brier of P(stuck)
  at 1 N m, form known, 400 fruit: +0.007 with the cut (95 % CI -0.001 .. +0.015; tools/cut_informs_twist.py,
  data/matA/cut_informs_twist*.json). The twist near the transition turns on the stage and the interface factor; the
  cut confounds stage and flesh factor (toughness rises as the fruit is less ripe), and that ambiguity lies where the
  prediction is steepest. The cut's information is about the flesh: it should pay for slicing and mashing (phase B)
  and for the flesh path's torque, not for which path the crack takes.
- What would inform the twist: the stage near the transition (colour with the board, more squeezes) and the interface,
  which only the twist or the spoon reveal. Candidate: a probe twist (torque ramped to a fraction of the limit, the
  rotation-torque curve read, abort before separation) as a contact measurement of the interface - to be modelled.

- Overconfidence and robustness (2026-12-10, tools/form_robustness.py; contact model error now a register entry,
  `contact_model_log_sd` 0.30, was 0.15 / 0.10): with perturbed interface constants (ripe strength and toughness x1.5,
  peel-front bonus 1.5, quarter front 0.35) the form is still learned (0 wrong of 64 sequences at 0.15 and 0.30;
  single-fruit |log-LR| p95 5-12 at 0.30). **But the form is confounded with the flesh strength:** in a strength world
  with flesh_shear_ratio 0.05 (robot: 0.12) the robot concludes "energy" in 5 of 8 sequences, at 0.07 in 1 of 8.
  Lower torques look like the energy view. Remedy: uncertainty over the flesh strength in the belief (it is the
  register's least supported constant, docs/FLESH_MECHANICS_SOURCES.md), or the bench torsion test.

## Open (author)

- The surprise rule (KRR_AB_RESULTS): one surprise commits a whole stage band; with better laws it fires differently.
