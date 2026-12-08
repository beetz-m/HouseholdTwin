# SDT core plan: build the canonical model on what exists, then extend it incrementally

Agreed with the author 2026-12-07: start with the semantic digital twin and the simulation and rendering
infrastructure, build on what exists, make a core, extend it in phases. Every phase ends with a test that can fail,
and each experiment starts as soon as the phase it needs is done. Ontology side: ResearchSpace
`foundation/okf/cram/avocado-krr/` and `L2-conceptual-framework/ontology/avocado-krr-dl.md`; axioms the core must
satisfy: `L3-logical-axiomatization/axioms/avocado-episode-chronicles-axioms.md` (EC28–EC33).

## Method (author decision 2026-12-07)

Views disagree because of abstractions, idealizations and discretizations. For a correctness proof task, find the
abstraction that removes the disagreement relevant to the task (its cone of influence), prove under the assertions
it needs, then check that the assertions are reasonable: (1) they hold in a finer model, (2) the robot's belief
certifies them (P_B ≥ 1 − b, the proof becomes b-sound), (3) they are monitored at run time (a violation is a
surprise blaming the view's validity range); and report the **scope** — the share of fruit or belief mass that
satisfies them, so assertions cannot be strengthened until the proof is vacuous. Assertions are declared before the
proof. A disagreement no refinement relation explains is a **model conflict**: kept as competing hypotheses, decided
by evidence, never axiomatized away. Record: `docs/ABSTRACTION_LEDGER.md` (generated from `krr/abstraction_ledger.py`).

## Requirements: which hypothesis needs which capability

| Hypothesis | Needs from the SDT | Exists | Missing | Phase |
| --- | --- | --- | --- | --- |
| Certification (H-cert) | projection under one belief, three-valued with reasons, a fruit family with risks near the bounds | Monte Carlo projection, route atoms (`krr/`) | reasons (budget/belief), one belief, near-bound family | 1, 2 |
| Necessity (H1) | lineage and structural facts at query time, request variants | change KB (explorer), decision KB | lineage logged by the emulator, designators with equate, variants | 1 |
| Coherence | views derived from one model; a disconnected baseline | two beliefs (A, B) | **baseline measured (below)**; the merged core | 0, 1 |
| Repair | diagnosable model components, fault injection | surprise rule, peel re-planning | component-level diagnosis, injection harness | 2 |
| Adequacy | class probabilities comparable with real fruit | register, size-from-board | real fruit (author's decision) | — |
| Embodiment (O2) | decisions executed by the motion stack | designators via KnowRob | motion lab (broken since 2026-11-29), perception in the loop | 2, 3 |

## Phases

**0. Baseline and requirements (done 2026-12-07).** Git tag `baseline-disconnected-2026-12-07` on HouseholdTwin;
coherence baseline `tools/coherence_baseline.py` → `data/coherence/baseline.json`; this table.

**1. The SDT core.**
- One belief: grounding hypotheses (entity designator → executable SDT node w = (θ, ξ, x₀)), weighted, versioned
  (`avocado-krr-dl.md`: GroundingHypothesis, GroundingBelief). Built from belief B's causal model (it carries the laws
  and the latents) with belief A's register measurement models (size, mass, colour, photo) as additional evidence
  channels — one set of laws for every channel.
- Entity designators with equate; pieces' designators derived at every division.
- The emulator logs lineage and masses at every division; read/write sets declared per update rule.
- Exit: the coherence questions on the merged core give 0 contradictions by construction **and** the merged belief's
  Brier/coverage are no worse than the better of A and B on the baseline set; EC28–EC31 hold on simulated runs (not
  only the action table); mass conservation holds on `PieceDerivation`.

**2. Simulation as a query service.**
- Projection on demand with reasons (`krr/verdict.py`), cost-ordered, cached by belief version, for all 13 decision
  points; an extractor that turns every simulated run into a chronicle (satisfaction semantics); validity ranges per
  view; fault-injection harness.
- In parallel: repair the motion lab (GARMI squeeze progress, cut approach clearance).
- Exit: 13/13 decision points on demand; a seeded fault in one rule is detected by the chronicle checks; a full
  episode runs with motion.

**3. Rendering as reasoning.**
- Observational atoms against expected images (accept/reject thresholds, validity range); perception in the loop
  instead of truth reads; analysis-by-synthesis for one hidden quantity (seed-coat side or ripeness from colour).
- Exit: thresholds calibrated on held-out runs; evaluation with a different renderer or real photos.

**4. Experiments** (start as their phase completes): H-cert on a near-bound family (after 2), necessity on request
variants (after 1), coherence re-run (after 1), repair by fault injection (after 2), adequacy (real fruit).

## Phase 1, step 1: one belief (done 2026-12-07)

`food/avocado_core.py` `CoreBelief`: one append-only evidence log; geometry from the register particle filter fed only
the geometry channels; mechanics from the causal model as a **mixture over 64 geometry draws**, each replayed on the
mechanical evidence and weighted by it; version = hash of the log (geometry evidence commutes, mechanics is a
sequence); `merge` = union of logs; `nodes()` = explicit grounding hypotheses w = (θ, ξ, x₀) with geometry.
`krr/designator.py`: entity designators with `equate` (shared, merged belief), `derive` (pieces inherit the evidence;
lineage on the designators), `grounding`. Tests `tests/test_avocado_core.py`.

Exit test `tools/core_eval.py` → `data/coherence/core_v2.json` (SIMULATION, same 200 fruit as the baseline; the core
gets calliper length, diameter and scale mass before the squeeze and the seed length after halving):

| | A | B, true geometry | B, prior geometry | **core** |
| --- | --- | --- | --- | --- |
| 90 % ripeness coverage after the squeeze | 0.97 | 0.955 | 0.955 | 0.955 |
| 90 % ripeness coverage after pitting | 0.93 | 0.93 | 0.85 | **0.93** |
| Brier P(clean) before the twist | 0.073 | 0.064 | 0.064 | 0.064 |
| Brier P(coat in flesh) after pitting | 0.031 | 0.032 | 0.032 | 0.032 |

Exit criteria met: one belief answers every cross-view question (no contradiction possible); coverage and Brier no
worse than the better honest arm; structural checks pass (version reproducible, merge = full log, equate shares the
belief, derive records lineage, grounding hypotheses drawn). The core with **estimated** geometry is as calibrated as
belief B reading the **true** geometry.

Two defects found on the way:
1. **Belief B read the fruit's true geometry** (`FruitBelief(pop, world.geom)`, also in `scripts/avocado_emulate.py`).
   Its calibration after pitting rested on it: on prior geometry its coverage drops to 0.85 (0.69 with the default
   below). The core replaces that read by estimation.
2. **`avocado_scm.geometry_of` defaults `skin_cut_resistance` to 2.25 N/mm**, while the register gives a random
   parameter with median 0.45 (ANALOGUE). Whoever builds a geometry without it (every belief) overstates the skin's
   share of the cut force about 5x and misreads ripeness from the cut: the first core version (posterior-mean geometry,
   the default) covered only 0.71 after pitting (`data/coherence/core_v1.json`). The core draws the parameter per
   mixture component from its register prior. **Not yet fixed in `geometry_of` itself** (the emulation world uses the
   true value; the default only bites beliefs): a decision for the causal-model code, flagged.

Next in phase 1: keep the abstraction ledger current with every proof task (author decision 2026-12-07); lineage, masses, read/write sets and designators: done in step 2 below.

## Phase 1, step 2: entities, lineage, mass and designators (done 2026-12-07)

`food/avocado_lineage.py`: on the scene-graph template, an **entity is a connected component of the bond graph** over
the rigid bodies (abstraction A-entity-component); its material is the union of its bodies' voxels in the 1 mm label
grid; a transition reports created / ended entities, lineage (the earlier entity sharing most voxels), masses and
removed material, and checks EC28–EC31; the update rules declare read and write sets (`RULES`), checked on every
simulated step. `tools/lineage_eval.py` → `data/lineage/report.json`; tests `tests/test_avocado_lineage.py`.

| Check | Result |
| --- | --- |
| bond-graph entities vs the L3 existence rule EC3b, all reachable states | 438 / 438 agree (after both fixes below) |
| EC28–EC31 over all reachable transitions | 2649 / 2649 hold (before the slice fix: 1887 / 1903) |
| 60 episodes with the template's laws (1800 steps): EC28–EC31 on the divisions | 390 / 390 (before: 403 / 404) |
| designators: 488 derived at divisions, 200 persisted through change of matter (E7) | lineage = material lineage, no cycles, every entity has one |
| frame contract (declared write sets) | 0 violations in 1800 steps |

Found by comparing with the finer model (the method):
1. **EC3b revised a second time** (L3 evaluator): the third quarter's lift divides the remainder into the third and
   the fourth quarter (the fourth carries the seed); before, the fruit was said to exist until the last lift, which
   moves material without dividing anything. The L3 theorems and classes are unchanged (one more physics state).
2. **The generic slice was a false abstraction** (A-generic-slice): one slice name for both halves let one half's
   peel mark the other half's slices peeled, and their skin belonged to no piece. **Fixed** (A-slice-by-half): slices
   are named by their half in the L3 action table, the chronicle evaluator and the template, each slice carries its
   own peel. The same fix found that the episode reconstruction served the torn-twist episodes' slices as
   `Serve(HalfA, HalfB)`; served as slices, the four episodes classify as **repaired** again (they had briefly been
   called incoherent, and I had wrongly blamed the runner).

**Mass check, and why the explorer's shares are not one.** The explorer's `PieceDerivation` shares
(`scripts/build_avocado_sgt.py structural_changes`) use the same `region_mask` over the same label grid as
`avocado_lineage`: comparing them would test one code path against itself. The independent mass check that exists is
the label field against the part graph's meshes: 195.3 g vs 197.5 g for the whole fruit (1.1 %, 2026-12-04). The
build's own partition check counted the generic slice's vanished skin as "discarded peel", which is how the defect
stayed hidden.

**Package rebuilt (2026-12-07).** `scripts/build_avocado_sgt.py`: 438 states, 198 configurations (was 76), 6729
transitions, 0 problems; MJCF 198/198 compile; MuJoCo stepping 0 problems (rest 198/198, deepest penetration 0.64 mm;
twist 1.01, spoon 0.89, pit 0.97 x capacity). Explorer: 198 configurations, 1147 structural changes, 50/50 = gold,
26 tests; new `avocado_explorer_data.tar.gz` on branch `lab-data` (sha256 becd8f1e2dbd85c5) for the laptop.

**Phase 1 is complete**: one belief (CoreBelief), entity designators with equate and derive, entities, lineage and mass
from the template with EC28–EC31 holding everywhere, declared read/write sets, the abstraction ledger. Next: **phase 2**
— the projection service with reasons over all 13 decision points (krr/verdict.py: budget vs belief reasons and the
refine/measure rule), the chronicle extractor (simulated runs → chronicles → the L3 theorems on simulations, not only
on the action table), validity ranges per view, and in parallel the motion lab.

## Phase 2 (started 2026-12-07)

**Step 1, reasons for undetermined atoms.** `krr/verdict.py`: the refinement pools its looks (the union bound needs no
independence; far fewer draws), and an atom still undetermined after the planned looks gets a reason: **belief** (the
estimate within ε = 0.01 of the bound: more draws cannot settle it, a measurement, waiting or a question can) or
**budget** (continue up to 3 more looks within 10 000 draws). The route decision records the reason, the robot says it,
the decision KB stores it (`undeterminedReason`). Smoke run, hands, fruit 1000: the quartering stuck atom ends as
**belief** after 1200 pooled draws (estimate ≈ 0.043 against 0.05) — the case that declined most hands fruit in the
A/B is "at the bound". The hands design has no bruise-safe squeeze, so measuring is not available to it; waiting two
days is, and the policy does it. Full held-out arms (hands, hybrid; tag `krr3vr`) running.

**Step 2, S2 on demand.** `avocado_designators.register_squeeze`: the squeeze forces are asserted without verdicts;
the knowledge base computes each force's bruise atom when the squeeze designator's query asks for
`AdmissibleSqueeze`, at the current belief version. Smoke run (hybrid, fruit 1001): first squeeze 3 N, belief updated,
re-evaluated, second squeeze 4 N. Decision points on demand: 2 of 13 (route, squeeze), 3 from state.

**Step 3, S4 and S10 three-valued (author decision: cautious rule, hedges scored on borderline truth).** Novelty is a
weighted atom on P(stage past the softest handled) against 0.5; undetermined → treated as novel, said "may be softer".
The grip bruise is a weighted atom on P(grip > bruise threshold) against 2 % per grasp; undetermined → named as "may".
The benchmark records hedges; a hedge scores correct when the truth is borderline (S4 within 0.25 stage of the limit,
S10 grip within 15 % of the true bruise force), otherwise as the claim it leans to. Decision points: on demand 2,
three-valued pre-asserted 2, two-valued 4, state 3, outside the KB 2. Found on the way: `weighted_atom` drew k from
n_eff and n from int(n_eff), so p = 1 gave k > n and an "undetermined" verdict (fixed, tested).

**Step 4, commitments, S6 and the peel corridor.** Commitments: a weighted atom on P(stage outside the range) against
0.5, undetermined applied (cautious). S1's "value of information" is a deterministic comparison of plans (two-valued is
right; it had been listed as a probability). S6: the strongest bruise-safe grip comes from the knowledge base
(`AdmissibleGrip`, on demand, 0.5 N grid, certified within 2 %). **Corrected the same day:** the grip query used one
variable for the grip and its force and returned nothing for every instrument; the check on hybrid fruit 1002 passed
only because the device's 30 N minimum grip sets its limit anyway, and the hands design got twist limit 0 (every route
stuck). Fixed (`grip_designator`, regression test `tests/test_decision_kb_queries.py`): hands fruit 1007 now 0.074
N·m (belief quantile: 0.091). S9: the peel corridor is certified (Clopper–Pearson on the 160 rollouts per
candidate); peel evaluation: identical outcomes in every stage × piece cell, the corridor is non-empty less often
(stage 3.5–4: about 0.6 → 0.2) — certification changes what the robot can claim, not what it does. Decision points:
on demand 3, three-valued pre-asserted 3, two-valued 2 (the seed-coat look, S8 — phase 3), state 4, outside 1 (the
peel, three-valued in Python).

**Step 5, fault injection (the phase-2 exit criterion).** `tools/fault_injection.py` seeds one fault at a time in
the action table, the simulator's cell writes, the geometry or a law, and reruns the structural checks of
`tools/lineage_eval.py` unchanged (`data/lineage/fault_injection.json`). First run: 6 of 10 detected — the checks
were weaker than they looked. What the misses taught:
- **EC7 was checked only for steps that name a piece.** A twist that left `Whole(Avocado)` behind re-enabled
  `CutRoundSeed` on two separated halves and nothing noticed (cutting them changes no piece and no mass). With
  implicit patients (the fruit, the remainder, Q4 at the fourth lift, the cavity's host for the seed-coat peel) and
  EC7 as a theorem over the L3 physics graph, the **unfaulted** table failed: `SlicePiece` re-applicable to a sliced
  half (504 edges) and `SqueezeTest`/`Waiting` enabled after the third lift had divided the fruit. Three
  preconditions now include the patient's existence (L3 `avocado_axioms_eval.py`, prose in both axiom files); no
  recorded episode changes class; graph edges 4177 → 3166 (conforming), 8355 → 6336 (physics).
- **Effect locality** (the frame contract at the fluent level): a step asserts facts only about its patient, the
  pieces derived from it and the fruit's parts. Catches a peel that marks another piece.
- **The seed's holder exists** (a state invariant). Catches a twist that forgets `Apart` — and fails in 64 unfaulted
  states: between the third and the fourth lift the table keeps `SeedIn(Avocado)` though the fruit is divided. Inert
  now (no enabled action reads it); the fix (move the seed to Q4 at the third lift) touches the template's bond kinds
  and the run reconstruction — open.
Result: 8 of 10 detected, 1 inert (a dead write: the robot's options are the same in every situation), 1 out of
reach by construction (a law that returns a wrong but well-formed outcome; it needs the statistical coherence
checks). Detection is relative to the unfaulted template, because of the open seed-holder defect.

**Step 6, validity ranges (started with the core).** `CoreBelief.validity()` reports the effective sample sizes of
the core's approximations (geometry mixture, geometry particles, the weakest weighted component); one range was
declared before evaluating it: mixture ESS ≥ 8. Result (`data/coherence/core_v3.json`, 200 fruit): 24/198 fruit leave
it after pitting, without worse answers (ripeness coverage 0.958 outside vs 0.925 inside; P(coat) Brier difference
not significant). A range is kept only if leaving it predicts error, so this one does not flag answers; the ESS is
recorded at every question. Ranges of the other views (register's calibrated measurement ranges, the template's 198
configurations, the renderer's thresholds in phase 3) follow the same test.

**Motion lab (GARMI hybrid, 2026-12-07).** Probe: detect → squeeze → cut → twist → spoon with motion and collision
avoidance (scratchpad launcher, own ports and data). Four findings, in the order found:
1. **The look lowered the lift and it stayed low.** The full-body look at the board drops the lift from 0.20 to
   0.07 m; `pin_lift()` then froze it there, the shoulders stood 26 cm lower than the stance was laid out for and
   the next drive put them 19 mm into the worktop. Fixed: the working height is restored after the look, before the
   lift is pinned (the drives pass now).
2. **`go()` trusted the remembered pose name.** Fixed: it drives back when the base strayed more than 2 cm.
3. **Arm motions drove the base.** With full-body control the left hand's approach to its hold carried the base
   0.5 m sideways (to (1.887, 1.578), from any start), whatever the base's velocity weight (10× and 1000× within
   2 cm); the cut then started from there. Fixed: arm motions run with the base locked
   (`mobile_base.full_body_controlled = False`, as the reach maps were measured; drives, look and detect keep the full
   body; `GARMI_ARM_BASE_LOCK=0` restores the old behaviour).
4. **Open — no collision-free working height for the flat-knife cut (a design question).** With the base locked, the
   left hold from above works at stances 1.75–1.84 m (fails at 1.88), but the right arm's stroke round the seed
   stalls at all of them, also without collision avoidance. The successful hybrid run of 2026-11-28 (recording
   `garmi_hybrid_halve_pit`: detect → spoon all done) cut with the lift at 0.058 m — the shoulders just above the
   worktop, the flat knife at shoulder level — but it ran without collision avoidance with the counter front at 2.07,
   where (as the 2026-11-29 commit found) GARMI stood 165 mm inside the counter: it is not a valid reference. Today,
   at that working height the parked shoulders are 50–61 mm inside the worktop at the standard stance; at mid height
   (shoulders 1.21 m) the flat knife does not reach the cut plane; a raised counter (1.05 m) still stalls, 1.15 m puts
   the parked shoulders into the worktop at mid height. The reach maps agree: the knife-flat pose at the fruit is
   reached in 0 of 60–84 points under the 2026-11-29 rules, at every lift and counter height mapped. Candidate
   remedies, each a design decision: another cut orientation (blade tilted, or the fruit turned against a fixed
   blade), another knife grip (blade further below the wrist), a raised board on its own riser, or a sideways stance.
   `CutRoundSeedAction` controls from the robot root and moved the base 15 cm during one stroke despite the lock.
The diagnostics stay in the lab: lift and base at every failed step; `GARMI_TRACE_BASE=1` traces every step's base
motion, every `go()` and the cut's targets.

**Phase 3, step 1 — ripeness from colour by analysis by synthesis (docs/COLOUR_ABS.md).** Mitsuba renders of the
twin's colour model under randomised lighting; the robot's own vision; board as a reflectance reference; noise from
leave-one-light-out residuals; the fruit segmented by height above the board (RGB-D). Clean test (24 unseen random
lights): coverage 0.938, mean sd 0.582, error 0.47 stage - both exit criteria met (the colour outline: 0.979 / 0.634,
sharpness missed). Colour in the loop: the robot looks in S2 and after waiting. The robot's current hand-set chart model is overconfident (coverage
0.52–0.77). Four attempts, each judged on a test set rendered after it was defined. GPU driver missing on the running
kernel (7.0.0-44): Isaac renders wait for it.

**Phase 3 exit test with a second renderer (criteria fixed 2026-12-08, before any test render).** Isaac waits for the
GPU driver; the second renderer is Blender Cycles 5.0.1 on the CPU (`scripts/cycles_backend.py`, its own environment
`~/.virtualenvs/household-cycles`): the same scene description (geometry, camera, light draws, depth noise), but
Cycles' own light transport and sampling and a different layered-material model (Principled BSDF for Mitsuba's
roughplastic). Every model and threshold stays frozen as calibrated on Mitsuba; the tear look's expected surfaces stay
Mitsuba renders (expectation from renderer A, observation from renderer B). Test sets, re-rendered in Cycles: colour
`test4` (48), seed coat `testbig` + `testbig_b` (120 cavities, two looks), tear `testbig3` + `testbig3_b` (120 halves,
two looks). Criteria, the same as on Mitsuba: colour coverage of the 90 % interval >= 0.85 and mean sd < 0.6 stage;
seed coat and tear (two-look rule) false alarms one-sided 95 % upper bound <= 0.05 and detection lower bound >= 0.8.
Paired with the Mitsuba results on the same scenes. Whatever the outcome, it is reported; a failure is not followed by a
retuned model judged on the same renders.

**Result (2026-12-08, `tools/cross_renderer_eval.py` -> `data/phase3_exit/eval.json`): two of three atoms pass; colour
fails.** Paired, the same code on both renderers' images of the same scenes:

| atom | Mitsuba (calibration renderer) | Cycles (test renderer) | criterion met on Cycles |
|---|---|---|---|
| colour, test4 (48) | coverage 0.938, sd 0.582, error 0.474 | coverage **0.833** (40/48), sd 0.519, error 0.474 | **no** (coverage < 0.85; sd yes) |
| seed coat, two looks (60 clean, 60 remnant > 0.05) | FA 0/60 (up 0.049), det 60/60 (lo 0.951) | FA 0/60 (up 0.049), det 60/60 (lo 0.951) | yes |
| tear, two looks (60 intact, 60 torn) | FA 0/60, det 60/60, undetermined intact 11 | FA 0/60, det 60/60, undetermined intact 2 | yes |

Reading, critically:
- **Colour.** The posterior means hardly move between renderers (Cycles minus Mitsuba: -0.01 ± 0.14 stage; the same mean
  error 0.474), but Cycles' posteriors are narrower (sd 0.52 vs 0.58), so the same model errors are no longer covered.
  All eight misses are errors Mitsuba also makes (stage ~3 read as ~3.9 in five scenes, three of which Mitsuba covers only
  through its wider interval). The failure is one image short of the line (41/48 = 0.854 would pass), but it is a
  failure by the pre-registered rule, and what it exposes is not renderer-specific: around stage 3 the `ref_depth`
  model is biased (+0.9 stage), and its interval width, not its mean, carried the Mitsuba coverage. No retuned model
  is judged on these renders; a fix needs a new test set.
  A likely cause of the narrower intervals, visible in the paired images
  (GithubStorage `images/household-twin/phase3_exit_mitsuba_vs_cycles_test4_003.png`): at the same 64 spp Cycles'
  images carry far less pixel noise than Mitsuba's, so the colour features scatter less (not verified per feature).
- **Seed coat** is a real cross-renderer pass: the q statistic comes from the RGB image, with a different material model.
- **Tear** is a weak test of renderer independence: the tear residual reads only the position pass (geometry), which
  any correct renderer reproduces up to pixel filtering. The drop of undetermined intact halves (11 -> 2) comes from
  that filtering (Cycles' position pass is crisp at silhouettes, Mitsuba's averages mixed pixels), so the tear
  look's undetermined share depends on the depth sensor's edge behaviour, which the twin does not model from a source.
- Scope: two renderers of one scene description, not real photos (SIMULATION). Phase 3 exit: **not met** (colour).

## Coherence baseline (phase 0, 2026-12-07)

SIMULATION. 200 fruit drawn from the emulation world with the twin's coded laws; both beliefs get the same evidence
(squeeze at 2 N, twist outcome and torque, seed coat seen after pitting); three cross-view questions with criteria
fixed before running (script docstring).

| After | Fruit | Ripeness intervals disjoint | P(clean twist) contradicts | Coat contradicts | Mean |ΔP(clean)| | 90 % coverage A / B |
| --- | --- | --- | --- | --- | --- | --- |
| prior | 200 | 0 | 0 | 0 | 0.007 | 0.90 / 0.96 |
| squeeze | 200 | 0 | 1 | 0 | 0.064 | 0.97 / 0.96 |
| twist | 199 | 1 | 26 | 0 | 0.059 | 0.93 / 0.92 |
| pitting | 198 | 1 | 25 | 0 | 0.059 | 0.93 / 0.93 |

Reading:
- At decision time (after the squeeze, before the cut) the two beliefs nearly agree: they share the squeeze table and
  the clean-twist law under the coded laws.
- After the twist, 26 of 199 fruit contradict on P(clean) (15 by more than 0.2, 12 on opposite sides of 0.8; largest
  difference 0.58). **Correction (2026-12-07, ablations in the ledger):** the first reading — two different
  seed-interface laws — is wrong; A's and B's laws are numerically identical under the coded laws (ratio 1.000).
  The disagreement comes from **measurement idealizations** and one **missing channel**: equalizing the squeeze
  noise, the torque noise and the outcome misperception brings it from 26 to 20; also withholding the cut force from B
  (A has no cut model) brings it to 14. Geometry, the per-fruit interface factor, A's resampling jitter, the particle
  count and the stuck cap change nothing. 14 (7 %) remain, with B's posterior still narrower (candidates: the torque of
  torn twists, the likelihood shape). The contradicting fruit lie at true ripeness 2.3–3.6: P(clean) is a steep function
  of ripeness near stage 2.8, so ripeness
  differences of 0.2 become probability differences of 0.2 there.
- Brier score of P(clean) before the twist: A 0.073, B 0.064; of P(coat stays in flesh) after pitting: A 0.031,
  B 0.032. Neither belief dominates.
- Limits: the world is B's own model family (coded laws), which favours B; A's register-only channels (size, colour,
  photo) are not exercised.
