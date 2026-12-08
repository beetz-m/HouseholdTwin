# Law inventory of the avocado twin: mechanistic or phenomenological

Written 2026-12-08 (P1 / SDT-adequacy session) from the code at main ded89a8. Question: for each law the
twin computes, is the *form* an equation from physics or chemistry (so its parameters are physical quantities that can
be bounded and measured), or a curve chosen to give plausible numbers? Parameter status from the register
(`food/params.py` AVOCADO, `food/avocado_vignette.py` VIGNETTE_PARAMS, END_EFFECTOR).

Classes:
- **M** mechanistic: the form follows from mechanics (contact, friction, fracture, geometry); parameters are material
  or device properties.
- **M~** mechanistic form, but a scaling or factor in it is chosen, not derived.
- **E** empirical correlation from a source (a fitted relation between measured quantities).
- **K** kinetics: a rate law of a standard form (first order, sqrt-time, Q10).
- **P** phenomenological: a logistic or linear curve in the ripeness stage (or a fixed probability) with an
  ILLUSTRATIVE centre and width; no mechanism.
- **R** rule or judgement: a definition over the state (edible, served, quality), not physics.

## 1 Ripeness test by squeezing (and grasping)

| Law | Where | Form | Class | Parameters (status) |
|---|---|---|---|---|
| Penetrometer force over stage | `food/avocado.py:47` | interpolation of a stage table | E | STAGE_PEN, penetrometer_force (SOURCED) |
| Flesh modulus | `food/avocado.py:52` | E = 2.29 (F_pen / 118)^0.837 | E | flesh_E (SOURCED) |
| Squeeze stiffness at 4 N | `avocado_scm.py:54`, register | FEM table k(stage) | M | squeeze_stiffness_model (DERIVED); flesh_poisson 0.45 (ILLUSTRATIVE) |
| Bruise force per instrument | `end_effector.py:154` | Hertz mean pressure F/(πa²), a³ = 3FR/4E\*, reaching a critical pressure anchored at bruise_force_ratio × penetrometer force over a thumb's contact area; pads, Fin Ray, fingertip variants | M | bruise_force_ratio (SOURCED); finger area law (sourced E01–E03); finray_pressure_reduction, pad areas (device register) |
| Stiffness reading error | `end_effector.py` squeeze_reading | relative sd = √((σ_F/F)² + (σ_d/d)²) at the true stiffness; since 2026-12-08 multiplicative: k = k_true · exp(N(0, √ln(1 + rel²))), never ≤ 0 (was k_true (1 + N(0, rel)), which read k ≤ 0 for a 1 N hand press) | M | sensor σ_F, σ_d per device |
| Belief's squeeze likelihood | `avocado_belief.py` squeeze | lognormal, the instrument's log sd at each particle's predicted stiffness ⊕ 0.2 model sd, normalised by 1/sd (2026-12-08; the unnormalised form leaned unripe by 0.17 stage, the former Gaussian by 0.39, in simulation-based calibration) | M~ | the 0.2 absorbs model error (ABSTRACTION_LEDGER A-squeeze-20: partly; A-squeeze-lognormal) |
| Ripeness from skin colour | `avocado_colour.py` | observation model fitted by analysis by synthesis to renders | E (on renders) | skin_colour_Lab (SOURCED); skin_hue path over stage (ILLUSTRATIVE) |

**Reading.** The most mechanistic part of the twin. Missing mechanisms: viscoelastic relaxation (also carries ripeness
information), the skin as a stiffer shell over the flesh, rate dependence of bruising.

## 2 Holding and twisting with a friction grip

| Law | Where | Form | Class | Parameters |
|---|---|---|---|---|
| Grasp capacity | `end_effector.py:198` | F = n μ F_grip, T = F r (Coulomb) | M | μ skin–rubber / silicone (ANALOGUE); grip ranges (device data) |
| Grip at the safe force | `end_effector.py:191` | clip(belief's bruise-safe force, device min, device max) | R | — |
| Tool on a handle | `end_effector.py:212` | n μ F_grip | M | mu_handle_pad |

## 3 Cutting

| Law | Where | Form | Class | Parameters |
|---|---|---|---|---|
| Cutting force round the seed | `avocado_process.py:107` | F(ψ) = R_skin t_skin + G_flesh(s) · depth(ψ) (fracture-energy cutting, Atkins form) | M | skin_cut_resistance (ANALOGUE), skin_thickness (SOURCED), flesh_cut_toughness_unripe (ANALOGUE) |
| Flesh toughness over ripeness | `avocado_process.py:55` | G_flesh = G0 √(E/E0) | M~ | exponent ½ chosen |
| Puncture | `avocado_process.py:116` | constant 10 N, no stage dependence | P | skin_puncture_force (ILLUSTRATIVE) |
| Stop depths on the seed | `avocado_process.py:126` | geometry + 0.5 mm noise | M | noise (ILLUSTRATIVE) |
| Quarter cut | `avocado_vignette.py:150` | the same law on the plane turned by 90° | M | as above |
| Slicing force | `avocado_vignette.py` slice_piece | the same law per stroke | M | as above |
| Slice or mash | `avocado_vignette.py:264` | logistic in stage, centre 4.7 + 0.3 per 10 mm of thickness | P | mash_stage, mash_width, mash_thickness_slope, mash_loss_fraction (ILLUSTRATIVE) |

**Reading.** The force law has the right form, but lacks blade friction (μ × normal force on the blade faces),
edge sharpness and speed. Whether a slice holds or mashes is a phenomenological curve. Mechanistically it is a
competition between cutting (crack ahead of the edge) and crushing (flesh compressive strength under the blade).

## 4 Seed release: twisting the halves, lifting quarters, removing the seed

Since 2026-12-08 (phase A, docs/SIM_FRAMEWORK_PLAN.md) the material functions live in one module,
`food/avocado_materials.py`, and the outcome is a crack-path competition. The table below is the state **before**
phase A (main ded89a8); the replacement follows it ("After phase A").

| Law | Where | Form | Class | Parameters |
|---|---|---|---|---|
| Interface strength | `avocado_process.py:60` | τ_i = τ0 (E/E0)^0.7 | M~ | seed_adhesion_unripe 20 kPa (ILLUSTRATIVE, GAP in literature); exponent 0.7 chosen |
| Flesh shear strength | `avocado_process.py:65` | τ_f = c · E | M~ | flesh_shear_ratio 0.12 (DERIVED from punch pressure; no avocado strength held) |
| **Clean or torn** | `avocado_process.py:70` | p_clean = logistic((s − 2.8) / 0.25), drawn independently of τ_i and τ_f | **P** | clean_twist_stage (ILLUSTRATIVE) |
| Torn strength | `avocado_process.py:164` | τ = min(τ_f, 1.5 τ_i) | P | factor 1.5 |
| Twist torque needed | `avocado_process.py:165` | T = T_bridge + τ A r; bridge T = τ_f J of the uncut annulus | M | lever arm 0.6 b (chosen) |
| Quarter lift | `avocado_vignette.py:191` | T = T_bridge + τ (A/2) r × 0.5 (peel front) | M~ | quarter_peel_front_factor (ILLUSTRATIVE) |
| Quarter clean or torn | `avocado_vignette.py:187` | p_clean_twist(s + 0.3) | P | quarter_clean_shift (ILLUSTRATIVE) |
| Torn chunks | `avocado_process.py:178` | 1–3 ellipsoids, uniform radii | P | sizes (ILLUSTRATIVE) |
| Spoon force | `avocado_process.py:204` | F = 0.3 τ A | M~ | factor 0.3 |
| Spoon gouges | `avocado_process.py:208` | P = 0.15 + 0.6 (1 − p_clean) | P | — |
| Squeeze the seed out | `avocado_process.py:228` | logistic, centre stage 4.0 | P | — |
| Seed coat left | `avocado_process.py:197` | side from the register; remnant uniform | E / P | testa_adheres_to (SOURCED-VERIFY); testa_remnant_fraction (ILLUSTRATIVE) |
| Scraping the coat | `avocado_process.py:241` | success probability per pass | P | peel_coat_success (ILLUSTRATIVE) |
| Causal model, hypothesis B | `avocado_scm.py:114` | p_clean = Φ((ln(κ τ_f) − ln τ_i) / 0.15): a strength competition; τ_i with a logistic drop at s_tau ≈ 3 | M~ | κ, s_tau, τ_hi, τ_lo (priors, ILLUSTRATIVE) |

**Finding: the coded laws contradict each other.** With the coded constants the interface is always much weaker than
the flesh, and the gap *narrows* as the fruit ripens:

| stage | 1 | 2 | 2.5 | 2.8 | 3 | 3.5 | 4 | 5 |
|---|---|---|---|---|---|---|---|---|
| τ_i (kPa) | 20.0 | 11.5 | 8.3 | 6.8 | 5.9 | 5.0 | 4.2 | 3.1 |
| τ_f (kPa) | 275 | 125 | 78 | 59 | 49 | 38 | 30 | 19 |
| τ_i / τ_f | 0.073 | 0.092 | 0.106 | 0.116 | 0.122 | 0.132 | 0.142 | 0.163 |
| coded p_clean | 0.00 | 0.04 | 0.23 | 0.50 | 0.69 | 0.94 | 0.99 | 1.00 |

A crack follows the weaker path. By the twin's own strengths it would release cleanly at every stage, and if anything
less cleanly when ripe (exponent 0.7 < 1: the interface softens more slowly than the flesh). The coded p_clean says the
opposite, and it matches kitchen experience: unripe flesh clings to the seed. So the strength laws are wrong in the
direction that matters, and p_clean is carrying the behaviour on its own. Hypothesis B of the causal model already has
the mechanistic alternative: the interface degrades by its own ripening process (a drop around stage 3) faster than
the flesh softens. The bench and the process laws use hypothesis A.

### After phase A (2026-12-08)

| Law | Where | Form | Class | Parameters |
|---|---|---|---|---|
| Material functions | `avocado_materials.py` | E(s), G_flesh(s) = G0 √(E/E0), τ_f(s) = c E, τ_si(s); read by the process laws, the causal model (`avocado_scm`), the register belief (`avocado_belief`) and the template (`avocado_sgt`) | as below | one copy, register statuses kept |
| Interface strength | `avocado_materials.interface_strength` | τ_si = τ_lo + (τ_hi − τ_lo) / (1 + exp((s − s_τ)/w)): the interface softens by a process of its own (hypothesis B) | **P on a material property** (a logistic in stage, but of a measurable strength, not of an outcome) | interface_strength_unripe 600 kPa, _ripe 4 kPa, interface_softening_stage 2.2, _width 0.3 (ILLUSTRATIVE; ledger A-interface-softening) |
| Per-fruit factors | register, EXT_DRAW stream | U_si, U_f lognormal, median 1, log sd 0.30 / 0.20; one draw per fruit, shared by its twist, quarters and spoon | P (variation model) | interface_strength_factor, flesh_strength_factor (ILLUSTRATIVE) |
| **Clean or torn** | `avocado_materials.crack`, used by `twist_apart` | the crack runs along the interface iff τ_si U_si < κ τ_f U_f, else into the flesh | **M~** (strength form; κ chosen) | crack_kappa_twist 1 (ILLUSTRATIVE; ledger A-strength-form) |
| P(clean) | `avocado_materials.p_clean`, `avocado_process.p_clean_twist` | Φ(ln(κ τ_f / τ_si) / √(σ_si² + σ_f²)): the probability over the factors, for beliefs that do not track them | DERIVED | — |
| Strength along the path (torque, spoon force) | `avocado_materials.crack` | τ = min(τ_si U_si, κ τ_f U_f) | M~ | replaces the torn strength min(τ_f, 1.5 τ_i) (P) |
| Quarter clean or torn | `avocado_vignette.pull_quarter` | the same competition at a peel front, κ × crack_kappa_peel_front | M~ | crack_kappa_peel_front 2 (ILLUSTRATIVE); replaces quarter_clean_shift (P) |
| Spoon gouges | `avocado_materials.spoon_release`, used by `remove_seed`, `pit_quarter` | gouge iff the lever's crack (peel front) runs into the flesh, or a rim accident | M~ with a P floor | spoon_rim_gouge 0.15 (ILLUSTRATIVE); replaces 0.15 + 0.6 (1 − p_clean) (P) |
| Former laws | `avocado_materials.interface_strength_A`, `p_clean_A`, RELEASE_LAW "logistic_A" | the power-law interface, the independent logistic draw, min(τ_f, 1.5 τ_i) | P | kept only as a misspecified world (`tools/p1_sim_tests.py`) and the causal model's hypothesis A |

**Phase A exit, qualitative part** (`tools/matA_checks.py` -> `data/matA/qualitative.json`, 300 register fruit
per stage, limits lifted so that the crack path decides; SIMULATION):

| stage | P(clean twist), process laws | derived Φ(·) | P(torn quarter, any of 3 lifts) | P(spoon gouge) |
|---|---|---|---|---|
| 1.0 | 0.013 | 0.017 | 0.580 | 0.643 |
| 1.5 | 0.003 | 0.001 | 0.883 | 0.900 |
| 2.0 | 0.003 | 0.001 | 0.900 | 0.913 |
| 2.5 | 0.013 | 0.019 | 0.570 | 0.613 |
| 2.8 | 0.247 | 0.248 | 0.130 | 0.210 |
| 3.0 | 0.620 | 0.640 | 0.010 | 0.140 |
| 3.5 | 1.000 | 0.999 | 0.000 | 0.153 |
| 4.0 | 1.000 | 1.000 | 0.000 | 0.153 |
| 4.5 | 1.000 | 1.000 | 0.000 | 0.180 |
| 5.0 | 1.000 | 1.000 | 0.000 | 0.123 |

- Q1 P(clean twist) < 0.1 at 1.5 and > 0.9 at 4: 0.003 and 1.000, **met**.
- Q2 no logistic in stage in the process laws: with the derived p_clean replaced by a constant, 180
  outcomes (twist, quarter, spoon, pit quarter at stages 1.5 / 2.8 / 4) are identical, **met**.
- Q3 P(torn quarter) <= P(torn twist) at every stage: **met** (no stage violated).
- Not a criterion, but visible: below stage ~2 the quarter's tearing falls again (0.58 at stage 1), and the twist's
  clean share rises to 0.013 at stage 1: the flesh's strength (0.12 E) keeps rising steeply while the interface
  saturates at tau_hi. An artefact of a saturating interface law against a modulus-proportional flesh strength.
- Consequence for decisions (not part of Q1-Q3): the torque a fruit needs is the strength along its crack path. Near
  the transition that is the flesh's strength, ~1.5 N m at stage 2.8 for a typical seed, above the hybrid's ~1 N m
  twist limit. A fruit whose crack would run into the flesh is therefore usually **stuck**, not torn, at the robot's
  limits: in `tools/p1_sim_tests.py misspec` (nominal world) torn halvings are 4 % (hybrid) and 0 % (hands), torn
  quarters 0 %. The torn outcome (tear look, surprise rule) nearly leaves the robot's reachable set. This hangs on
  tau_f = 0.12 E (DERIVED, punch pressure; no avocado strength held) and the strength form; both are bench questions
  (LAW_INVENTORY, mechanistic core: torsion on halves).

## 5 Peeling the skin

| Law | Where | Form | Class | Parameters |
|---|---|---|---|---|
| Strip breaks | `avocado_vignette.py:345`, `avocado_peel_control.py` | logit p = logit p(s; centre 3.0, width 0.25) + κ ln[(1 − cos θ0)/(1 − cos θ)] | P with an M~ angle term (Kendall's peel force G w /(1 − cos θ) motivates the angle term) | peel_release_stage, width, KAPPA_BREAK (ILLUSTRATIVE) |
| Flesh comes away | `avocado_vignette.py:350` | floor 0.03 + logistic(s; centre 4.7, width 0.15), + linear θ term | P | peel_flesh_stage, width, floor, KAPPA_FLESH (ILLUSTRATIVE) |
| Per length | `avocado_peel_control.py` | p_seg = 1 − (1 − p)^(l / (L/10)) | M (independent pieces of length) | — |
| A torn crack persists | `avocado_vignette.py` | next segment ≥ 0.6 | P | tear_persist |
| Paring with the knife | `avocado_peel_control.py` | skin left where d < local thickness; flesh lost (d − t) × area | M | skin_thickness (SOURCED), local sd and knife sd (ILLUSTRATIVE) |
| Patch and gouge geometry | `avocado_peel.py`, `avocado_vignette.py` | uniform patch fraction, tear depth 1–3 mm | P | ILLUSTRATIVE |

**Reading.** The weakest part. The skin–flesh interface has no strength or toughness of its own anywhere in the twin;
both transitions are logistic curves in stage. Mechanistically, peeling is the same competition as at the seed, with
Kendall's equation for the force.

## 6 Ripening, browning, what is good to eat, what must be removed

| Law | Where | Form | Class | Parameters |
|---|---|---|---|---|
| Ripening | `avocado_lifetime.py:66`, `avocado_belief.py:157` | stage += rate × Q10^((T − 20)/10) × days, capped at 5 | K (linear on an ordinal stage scale) | ripening_rate (SOURCED-VERIFY), ripening_q10 (ILLUSTRATIVE) |
| Browning of a cut face | `avocado_lifetime.py:77` | ΔE = k √t, treatment factors | K | browning_rate_cut, browning_visible_dE, treatment factors (ILLUSTRATIVE) |
| Ripe window, decline, spoilage | `avocado_lifetime.py` | hours at stage 5 against a window; exponential decline; spoiled after n days | K / R | ripe_window_counter (SOURCED-VERIFY), decline, spoil days (ILLUSTRATIVE) |
| Mashable | `avocado_lifetime.py:94` | clip((s − 2.5)/1.5, 0, 1) | R | ILLUSTRATIVE |
| Eating quality | `avocado_lifetime.py:99` | mashable × exp(−decline × days past window), 0 if spoiled | R | — |
| Edible parts | ontology `EdiblePart`, `food/avocado.py` anatomy | mesocarp bands edible; skin, seed, seed coat not | R | anatomy (SOURCED) |
| Must be removed / withheld | scorer, `avocado_vignette.py`, ontology `WithheldPiece` | skin, seed, seed coat > 5 %, (bruise named) | R | thresholds (ILLUSTRATIVE) |
| Bruise becomes visible | register | delay | E | bruise_visible_after (SOURCED) |

**Reading.** Kinetics have standard forms with unmeasured constants. "Good to eat" is a rule built on ripeness alone.
Dry matter (oil content), the industry's maturity measure, is absent, and so are flesh disorders (vascular browning,
stringiness) and the person's preference.

## Summary

About 45 laws. By class:
- M: about 13 — contact and bruising, friction, cutting force, torque bookkeeping, geometry, paring;
- M~: about 9 — forms right, a scaling or factor chosen;
- E: 4 — modulus, penetrometer, colour on renders, bruise delay;
- K: 3–4 — ripening, browning, decline;
- P: about 13;
- R: about 5.

**Update 2026-12-08 (phase A).** Seed release no longer uses P laws: clean or torn (twist), the torn strength, the
quarter's shift and the spoon's gouge rule are replaced by one crack-path competition (M~) over the material module;
P remains in the interface's softening curve itself (a measurable material property) and in the per-fruit variation.
Still P: squeeze-out, slice or mash, the peel laws (phase B), coat scraping, chunk sizes.

**Where the decisions hinge, the laws are phenomenological.** Every decision-relevant transition is a logistic curve in
stage with an illustrative centre: clean vs torn (twist and quarters), spoon gouges, squeeze-out, slice vs mash, strip
breaks, flesh comes away, coat scraping. The mechanistic parts (forces, torques, bruise limits) decide whether a step
is *possible* with a given body. The phenomenological parts decide whether it goes *well*.

## What a mechanistic core would need

One fracture core over ripeness, from which the transitions follow instead of being set:

| Quantity | Replaces | Bench test (about 20 fruit across ripeness each) |
|---|---|---|
| G_flesh(s), flesh fracture toughness | toughness scaling; mash transition with σ_c | knife on a force sensor (the robot's own cut gives this); wedge test |
| σ_c(s), flesh compressive strength | mash_stage | uniaxial compression of flesh cylinders |
| G_si(s) or τ_si(s), seed–flesh interface | seed_adhesion, p_clean_twist, quarter shift, spoon factors | torsion test on halves held at the seed; pull-off of the seed |
| G_sk(s), skin–flesh interface | peel_release_stage, peel_flesh_stage | 90° peel test on skin strips (force per width) |
| σ_skin(s), skin tensile strength and thickness | strip-break probability | tensile test on skin strips |
| per-fruit variation of each (log sd) | the U factors of the causal model | the same tests, spread across fruit |

Then:
- the crack at the seed runs along the interface when G_si / G_flesh is below a deflection threshold (He–Hutchinson:
  about ¼ for similar elastic properties), else into the flesh;
- the peel force per width is G_sk / (1 − cos θ) (Kendall); the strip breaks if that over the skin's cross-section
  exceeds σ_skin; flesh comes away when G_flesh < G_sk by the same deflection rule;
- a slice mashes when the blade pressure needed to cut exceeds σ_c.

Done for the seed (phase A, 2026-12-08): the interface by its own softening (strength form, not yet G and the
He-Hutchinson threshold), the flesh by tau_f = c E, per-fruit factors; peeling and slice-or-mash remain (phase B).

One mechanism (where does the crack run, and what breaks first) replaces seven phenomenological curves, and its
parameters can be measured on a bench before any robot trial. The contradiction in section 4 is the first thing it
would have to resolve: τ_si must fall faster than the flesh's strength during ripening, by a process of its own.
