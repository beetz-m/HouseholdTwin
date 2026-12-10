# Avocado preparation at the SDT level

What the twin knows about one Hass avocado and its preparation, as one semantic digital twin (SDT) that serves
rendering, simulation, emulation, perception and reasoning. Written 2026-12-10 from the code at main 87f9446; every
module named here is the place to check a statement. SIMULATION throughout: nothing below has been validated on real
fruit.

## 1. The idea in one paragraph

One fruit is one SDT node. Its hidden truth is a draw from a sourced parameter register; its anatomy is generated from
that draw as a partonomy of tissues; every part is a USD prim with SDT identity, so the same object is rendered,
simulated, queried and reasoned about. The robot never reads the truth: it holds a belief (a particle filter of
candidate fruit) updated only by what it senses, and it decides by imagining the preparation on fruit drawn from that
belief. Process laws over material functions of ripeness say what each action does; a scene-graph template turns any
preparation state into something a simulator can run; rendered expectations turn images into evidence.

## 2. Representation

**Parameter register** (`food/params.py` AVOCADO, 63 entries). Each entry: unit, value or distribution, status, source
note. Status mix: SOURCED 18, SOURCED-VERIFY 5, STANDARD 2, DERIVED 3, ANALOGUE 3, TYPICAL 1, ILLUSTRATIVE 31. Random
entries (size, neck, skin, seed, ripeness stage, ripening rate, friction, stem button, the per-fruit strength factors)
are drawn per fruit by `sample("avocado", seed)`; later entries come from their own stream (EXT_DRAW) so earlier draws
never change.

**Anatomy and partonomy** (`food/avocado.py`, docs/ANATOMY.md; sources Cummings & Schroeder 1942, Ashton 2006, USPTO
PP14239). Frame: +z from the blossom end to the stem end, origin at mid-length. Outline: an egg curve with a neck,
y(x) = D/2 sqrt((L^2 - 4x^2) / (L^2 + 8wx + 4w^2)), w = 0.13 L, plus neck taper and pebbled skin. A tissue label field
(1 mm voxels) assigns 14 tissues with densities and colours. The part tree:
- Exocarp: Cuticle, Epidermis, Hypodermis, SkinParenchyma, StoneCellLayer; Lenticels (points); StemButton
- Mesocarp: OuterDarkGreenBand, MiddlePaleGreenBand, InnerYellowBand; VascularStrands/Strand_1..6
- Endocarp (may stay on the seed coat)
- Seed: SeedCoat/{OuterTesta, InnerTesta}, Cotyledon_1/2, EmbryonicAxis/{Plumule, Hypocotyl, Radicle}
Each part carries its class (`food:*`), observability (visible / visible after cutting / hidden), density and
material.

**USD part graph** (`food/partgraph.py`, `food/usd_partgraph.py`). Every part is a prim under /Food/Parts with
`sdt:represents`, `sdt:class`, `sdt:partOf`, semantics labels and its mesh; cut faces are GeomSubsets; the root is a
rigid body with mass, centre of mass and inertia summed over the parts. Layers: the asset, `sdt.usda` (the robot's
belief: per variable mean, sd, quantiles, histogram) and `truth.usda` (hidden parameters). Instances are built by
`scripts/build_food_assets.py` (whole fruit plus cut states: halves, pitted half, seed).

**Discrete schema** (`food/schema.py` AVOCADO): the symbolic layer plans and queries use. Attributes ripeness_stage,
integrity, seed_coat, seed, skin, flesh_condition, cut_face_browning, each with a domain, an observability class and a
link to its continuous model; states Free, Grasped, Squeezed, Held, Halved; actions SqueezeTest, Grasp, Halve,
CutRoundSeed, TwistApart, RemoveSeed, Scoop. The full preparation (quarters, slices, peel) is axiomatised in the L3
action table (ResearchSpace `okf/cram/L3-logical-axiomatization`).

**Entities and lineage** (`food/avocado_lineage.py`): pieces are connected components of the bond graph; designators
are derived at every division, and designator lineage equals material lineage (checked: 438/438 reachable states agree
with the L3 existence rule, mass conserved in every transition).

## 3. Mathematical models

**Ripeness to mechanics** (register, SOURCED unless noted): penetrometer force per stage (Avocados Australia chart);
flesh modulus E = 2.29 (F_pen / 118 N)^0.837 MPa (Farinas 2021; the 118 N anchor is an assumption); squeeze
stiffness k(stage) from a FEM table (DERIVED): 7.0, 5.4, 3.3, 2.4, 2.1, 1.8 N/mm at stages 1, 2, 3, 4, 4.5, 5.

**Material functions** (`food/avocado_materials.py`, one place for all consumers):
- flesh shear strength tau_f = 0.12 E (DERIVED; analogue range 0.09-0.17 E, docs/FLESH_MECHANICS_SOURCES.md);
- flesh fracture energy G = 120 J/m2 sqrt(E / E_unripe) (ANALOGUE);
- seed-flesh interface: its own softening process (hypothesis B, ILLUSTRATIVE), strength 600 -> 4 kPa and
  toughness 150 -> 1.5 J/m2, logistic in stage (midpoint 2.2, width 0.3);
- per-fruit log factors U_si (sd 0.30), U_f (sd 0.20); one flesh factor scales strength, toughness and cutting.

**Process laws** (`food/avocado_process.py`, `food/avocado_vignette.py`; quasi-static, each returns what a robot can
sense and the hidden truth):
- cut round the seed: F(psi) = R_skin t_skin + G_flesh(s) U_f depth(psi) (Atkins form), stop depths on the seed, a stall
  above the knife's force limit, 5 % force-sensor noise;
- seed release (twist, quarter lift, spoon): the crack runs along the interface iff it is the weaker path. Strength
  view: tau_si U_si < kappa tau_f U_f; energy view: G_si < 0.25 kappa_load G_f (He-Hutchinson), effective strength
  sqrt(2 mu G / h) over the flesh layer h. Torque T = T_bridge + tau_path A r (A, r from the seed); a quarter loads a
  peel front (bonus x2, front factor 0.5); spoon force 0.3 tau_path A; outcome clean / torn / stuck at the limit;
- bruising: Hertz contact pressure against a critical pressure anchored at the penetrometer force (per end effector);
- grasp: Coulomb capacity n mu F_grip, torque F r;
- slicing and mashing, peeling (strip breaks, flesh comes away, Kendall-motivated angle term), seed squeeze-out, coat
  scraping: still logistic in stage (phase B replaces them);
- paring depth against local skin thickness.
**Lifetime** (`food/avocado_lifetime.py`): stage += rate x Q10^((T-20)/10) x days; ripe window, decline, spoilage;
browning of a cut face dE = k sqrt(t) with treatment factors.

**End effectors** (`food/end_effector.py`): thumb, hand, probe, Fin Ray, pads; their bruise limits, grasp capacities
and stiffness-reading noise; GARMI designs (hybrid, toolchanger, hands) choose which does what.

## 4. The robot's belief

**Particle filter** (`food/avocado_belief.py`, 4000 particles): one particle is a complete candidate fruit (the register's
random parameters, the two strength factors, which release view governs, bruise flag); derived quantities (mass,
aspect, penetrometer, modulus, squeeze stiffness, seed mass) per particle. Prediction: ripening at each particle's own
rate. Observation models (likelihood per particle): length, diameter, mass, photo shape, skin colour (chart and, with
the board, the fitted reference model), squeeze (lognormal, the instrument's noise at each particle's stiffness,
normalised), stem button, seed length, blade stop depths, cut force slope, twist (outcome, torque, stuck as a censored
reading), quarter lift, spoon force, knife-twist torque, seed coat seen, bruise seen. Systematic resampling with jitter.
Contact readings carry a model error of 0.30 (log).

**Hybrid release mechanism**: which view governs is a latent of each particle (prior 0.5); evidence about it is
accumulated only from form-informative contacts and carried across fruit in the robot's self model.

**Causal model** (`food/avocado_scm.py`): the laws as competing hypotheses with population parameters, learned across
fruit by sequential Monte Carlo; the twin's own laws are its hypothesis B at the prior medians. **Core belief**
(`food/avocado_core.py`): one belief joining the geometry filter and the causal model as a mixture over geometry draws.

**SDT node in CRAM** (`cram/avocado_sdt.py`): created at detection; answers competence questions (how ripe, where is
the seed, should I squeeze first, halve or quarter, guacamole now or later) by consulting the belief, the task models
and mental simulation (`imagine`: the preparation run on fruit drawn from the belief, ripened by a planned wait);
monitors every step (expected band vs measured, belief before and after). Route decisions are three-valued atoms with
Clopper-Pearson certification (`krr/`), resolved through KnowRob designators (`cram/avocado_designators.py`).

## 5. Simulation

**Scene-graph template** (`food/avocado_sgt.py`): one fruit in any preparation state as a hybrid automaton.
Modes are configurations of pieces and breakable bonds (a function of the L3 fluent set). Flows are contact dynamics
computed by the simulator from masses, inertias and convex collision compounds integrated over the anatomical label
field. Guards: contact tokens break a bond when its load reaches the capacity the process laws give (twist, quarter
lift, seed lever); event tokens (cuts, peeling, scraping) let the law decide the outcome. Resets are the L3 axiom
branches. 438 reachable states, 198 built configurations checked at rest in MuJoCo; bonds break at 0.89-1.01 x
capacity. Writers for MuJoCo and PhysX.

**Isaac Sim** (`scripts/sim_avocado_squeeze.py`): FEM squeeze of the fruit at each stage, the source of the stiffness
table; renders of process states.

## 6. Emulation

**Emulator** (`food/avocado_emulator.py`): actions in, new USD states plus measurements and events out
(whole -> scored -> halves -> pitted half + seed), the state machine of the schema, outcomes from the process laws.
**Emulation mode** (`food/avocado_emulation.py`): a hidden fruit with population constants and the robot's belief over
the template's states; every action token's branch probabilities predicted with controllable uncertainty; used for
calibration tests (predicted branch probabilities equal the world's frequencies within 0.03). Benchmarks run the full
scenario in decision mode (`cram/vignette_bench.py`, motions not planned).

## 7. Rendering

Production renders of the anatomy and the cut states in Isaac Sim (`scripts/render_food.py`, `render_anatomy.py`,
`render_process_states.py`, `render_sgt_configs.py`). Expected images for perception by analysis by synthesis on CPU
path tracers: Mitsuba 3 (calibration) and Blender Cycles (the second renderer), with randomised lights, the cutting
board as reflectance reference and an RGB-D position pass (`scripts/*_abs_render.py`, `scripts/cycles_backend.py`).
The skin colour follows the twin's colour model (ashton2006 L*/C* path, hue path ILLUSTRATIVE).

## 8. Perception

- **Photo to node** (`food/avocado_vision.py`): segmentation, silhouette aspect and neck, stem button, colour; each
  estimate labelled OBSERVED / ESTIMATED / PRIOR.
- **Ripeness from colour** (`food/avocado_colour.py`): albedo against the board, model fitted on renders; Mitsuba test
  coverage 0.938; on Cycles 0.833, below the pre-registered 0.85 (failed).
- **Seed coat left in the cavity** and **torn cavity wall**: three-valued observational atoms against expected images,
  thresholds calibrated on held-out renders; with two looks both certified on Mitsuba and Cycles (false alarms 0/60,
  upper bound 0.049; detection 60/60, lower bound 0.951). The tear atom reads geometry only.
- **Cut faces from a photo** (`food/avocado_cut_face.py`): halves, seed in or out, seed coat, rough rim, browning.
- **Contacts as measurements**: squeeze, cut force slope, twist and quarter torques and outcomes update the belief.

## 9. Interfaces

The CRAMERA avocado lab (`cram/avocado_lab.py`, tab SDT: node and layers, belief vs truth, material laws, crack path,
torque vs limit, what the robot can expect, route atoms, predicted vs felt, what-if sliders); the avocado explorer
(KnowRob queries over the generated OWL module, and its SDT tab: the levels, the hybrid automaton with its 24 modes
drawn in 3D, the laws in both release views with what-ifs; `avocado_explorer/sdt_api.py`); the lab hub; the abstraction ledger (`krr/abstraction_ledger.py`) that
names every assumption the levels above rest on.

## 10. What this level does not yet give

- No real-fruit validation: every perception result is on renders, every process outcome from the laws.
- The decisive constants are unmeasured: flesh strength (sets the stuck threshold), the interface's softening, peel and
  mash laws (still logistic). Learning the release form is confounded with the flesh strength.
- Colour ripeness failed its second-renderer test; the tear atom's renderer independence is weak.
- Flesh fracture is not simulated: the template uses breakable bonds and laws, not fracture physics.
