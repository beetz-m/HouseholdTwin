# A/B: three-valued versus boolean route decision (criterion O3), 2026-12-06

SIMULATION. 30 held-out fruit per arm (seeds 1000-1029), the same fruit in both arms; GARMI hybrid and hands;
`AVOCADO_NO_MOTION=1`; reference = the decision rule on the TRUE fruit, three-valued (Clopper-Pearson, alpha 0.05,
n_ref = 240). Boolean arm: `AVOCADO_ROUTE_SEMANTICS=boolean` (point estimate from one sample set). Three-valued arm:
sequential refinement, n1 = 120 (halve) / 80 (quarter), up to 4 looks (max 640 draws), alpha 0.05.

    python3 tools/score_krr.py data/benchmark/krrbool/hybrid data/benchmark/krr3v/hybrid \
        data/benchmark/krrbool/hands data/benchmark/krr3v/hands
    python cram/vignette_bench.py score <same dirs>

| Arm | Routes (halve / quarter / decline) | S3 | S3 on definite ref. | Unsafe | Overcautious | Undetermined atoms |
| --- | --- | --- | --- | --- | --- | --- |
| hybrid, boolean | 21 / 0 / 9 | 0.87 | 0.86 (28) | 0 | 4 | 0 |
| hybrid, three-valued | 21 / 0 / 9 | 0.87 | 0.86 (28) | 0 | 4 | 4 |
| hands, boolean | 0 / 12 / 18 | 0.30 | 0.30 (27) | 0 | 10 | 0 |
| hands, three-valued | 0 / 1 / 29 | 0.20 | 0.19 (27) | 0 | 10 | 27 |

Reference x robot (hands): boolean quartered 9 fruit the reference would halve and 3 it would quarter; it declined
9 fruit the reference would quarter. Three-valued declined all 12 reference-quarter fruit.

## Reading

1. **No safety gain.** Neither arm made an unsafe choice. Certification can only prevent errors that occur; on this
   fruit family the true risks lie far from the bounds, so H-cert is not tested by this benchmark (not refuted).
2. **Hybrid: no difference.** Identical choices on all 30 fruit; the 4 undetermined atoms did not change a decision.
3. **Hands: certification costs throughput.** Under the wide hands belief (sd 1.02 at the exam) the projected
   P(stuck | quarter) is about 0.039 against the bound 0.05. The point estimate accepts it; the sequential test
   cannot certify it with 640 draws (e.g. seed 1000: 25/640, 99.7 % interval [0.020, 0.067]) and the safety default
   declines. 27 of 30 quarter atoms ended undetermined. The risk near the bound is in the BELIEF, not in the truth:
   the reference certifies quartering on 12 fruit.
4. The three-valued semantics did its job (it reported correctly that the robot does not know), but the remedy is not
   a different rounding: it is a narrower belief (a better ripeness test for hands) or a third option for
   undetermined atoms (look/test again, ask, or accept with a recorded risk) instead of declining.

## Consequences

- O3 is not shown by this experiment. A fair test of H-cert needs fruit or bounds where true risks lie near the bound
  (a "near-bound" family) so that the boolean arm makes unsafe choices it can be compared on.
- The policy for undetermined atoms is a design decision with a measurable price: here (hands) 3 fruit the boolean arm
  quartered correctly and the three-valued arm declined, and 8 more reference-halve fruit that went from an
  overcautious quartering to a decline (wasted fruit instead of smaller pieces). Candidate policies: decline (now); gather information (value of information on a
  second squeeze); more draws with a budget; ask the person.
- The sequential schedule spends alpha fast (last level 0.003). An alpha-spending schedule with a larger first look or
  a likelihood-ratio test (SPRT) would decide p = 0.039 vs 0.05 sooner; it cannot remove the cost when p is this close
  to b.

## Rerun with reasons (krr3vr, 2026-12-07)

Third arm `data/benchmark/krr3vr/` (same seeds 1000-1029, decision mode), with step 1 of phase 2 (docs/SDT_CORE_PLAN.md):
pooled sequential refinement (union bound over looks, 3 extra looks, cap 10000 draws) and a reason for every
undetermined atom — *budget* (more draws would decide) or *belief* (the believed probability lies within 0.01 of the
bound: no number of draws decides it). Scored with `tools/score_krr.py` and `cram/vignette_bench.py score` (into the
scratchpad; the committed scoreboard is unchanged).

| robot | arm | S3 | S3 definite | unsafe | overcautious | undetermined route atoms | routes (halve / quarter / decline) | S9 |
|---|---|---|---|---|---|---|---|---|
| hybrid | krrbool | 0.867 | 0.857 | 0 | 4 | 0 | 21 / 0 / 9 | 0.625 |
| hybrid | krr3v | 0.867 | 0.857 | 0 | 4 | 4 | 21 / 0 / 9 | 0.625 |
| hybrid | krr3vr | 0.867 | 0.857 | 0 | 4 | 2 | 21 / 0 / 9 | 0.625 |
| hands | krrbool | 0.300 | 0.296 | 0 | 10 | 0 | 0 / 12 / 18 | 0.396 |
| hands | krr3v | 0.200 | 0.185 | 0 | 10 | 27 | 0 / 1 / 29 | 0.000 |
| hands | krr3vr | 0.267 | 0.259 | 0 | 10 | 24 | 0 / 4 / 26 | 0.125 |

Hybrid: every scene identical in all three arms. Hands: the pooled refinement decides 3 more atoms (27 -> 24) and
recovers 3 quartered fruit, still short of the boolean arm. **All 24 remaining undetermined atoms have reason
*belief*** (none *budget*): the hands robot declines because its belief about the fruit straddles the bound, not
because it simulated too little. More computation cannot help; only evidence can (a better ripeness measurement for
hands, or a value-of-information test before deciding) — which is phase 3's perception work, not a semantics change.

**Which evidence would decide the hands' routes (checked 2026-12-07, one hands fruit, seed 1000, recording
`bench_probe_hands`).** The hands robot does measure: S2 presses twice, but the only bruise-safe force for a hand is
1 N, and two presses (stiffness readings 2.44 and 6.36 N/mm) narrow the ripeness sd only from 1.04 to 0.96. More
presses with the same hand cannot resolve a belief-limited atom, so a measure-first rule with this instrument would
change nothing. The benchmark fruit have no photo, so the colour channel (the lab fruit's head-camera reading) never
runs for them, and the core does not route the register's skin-colour channel. The evidence that could settle the
24 belief-limited atoms is ripeness from colour: phase 3 (analysis by synthesis over rendered expectations).

**Caution on the S3 reference (found 2026-12-07).** `vignette_bench.true_probabilities` rolls the TRUE fruit out with
the ROBOT's limits (`decision_limits`), which come from its belief (the bruise-safe grip sets the twist limit). Arms
whose beliefs differ (e.g. with and without colour) therefore get different references, and S3 can rise because the
reference moved, not because the decision improved. Comparisons across arms are valid only where the limits agree
(checked: krr3v / krr3vr / krrbool use identical limits per fruit). A belief-independent reference - the limits a robot
with perfect knowledge of the fruit would set - is a proposed scoring change, not yet made.

## Colour in the loop: krr3vd (colour) vs krr3vn (control), 2026-12-08

Both arms: seeds 1000-1029, decision mode, the fixed S6 grip query, the rendered seed-coat look (one look), the
belief-independent reference stored. krr3vd adds colour (`ref_depth`, S2 and after the wait). Scored with
`tools/score_krr.py` (robot-limits reference) and `--oracle` (perfect-knowledge limits).

| arm | robot-limits: S3 / unsafe / overcautious | oracle: S3 / unsafe / overcautious |
|---|---|---|
| hands, control | 0.267 / 0 / 8 | 0.167 / 0 / 24 |
| hands, colour | 0.833 / 1 / 4 | 0.200 / 0 / 23 |
| hybrid, control | 0.867 / 0 / 4 | 0.867 / 0 / 4 |
| hybrid, colour | 0.733 / 0 / 8 | 0.733 / 0 / 8 |

**The hybrid's apparent loss is a learned commitment, not colour.** In the colour arm one halving tore at stage 3.6
that the robot had judged at P 0.04; by the surprise rule (author decision 2026-12-05: a commitment only if judged
P < 0.2) it committed to "slice from the start" for stages 3.23-4.03, and quartered all 7 later fruit in that band
although halving was certified. The control's wider belief never judged a tear that unlikely, so no surprise, no
commitment. Sharper beliefs turn rare outcomes into surprises; one surprise then binds a whole stage band.

**On the 23 hybrid fruit no commitment touched in either arm**, colour improves the decision: S3 17/21 -> 20/21,
overcautious 4 -> 1, unsafe 0 -> 0 (both references agree: the 30 N minimum grip fixes the limits). Discordant fruit
3 : 0 (exact two-sided p = 0.25) - a direction, not a significant effect at this n.

**The hands' gain under the robot-limits reference is circular** (the reference moves with the robot's own grip
limit). Against the oracle reference colour hardly changes anything (4/29 -> 5/28 correct, 24 -> 23 overcautious):
the hands design is limited by the grip it can CERTIFY bruise-safe, far below what the fruit's true bruise force
would allow - not by ripeness. Colour halves the hands' ripeness sd (1.02 -> 0.51) without moving that limit much.

Open (author): the surprise rule - should one surprise create a commitment for a whole stage band, or should the
commitment require repeated surprises / a revised law? With better perception the current rule fires more often.

**Shared random streams (found 2026-12-08, fixed).** Every benchmark fruit's hidden truth was created with the same
process stream (`default_rng(2)`) and sensor stream (`default_rng(11)`): all fruit drew the same random numbers, so a
twist tore iff the same uniform draw fell above the fruit's P(clean), and torn fruit carried identical chunks. Arm-vs-
arm comparisons stay valid (paired: the same draws in every arm), but outcomes across fruit were not independent, so
every fruit-level statistic (the p = 0.25 above included) overstates the evidence. Since the fix each fruit has its
own streams, seeded by its fruit seed (arms stay paired); `AVOCADO_SHARED_STREAMS=1` reproduces the earlier arms.
All arms before 2026-12-08 (krrbool, krr3v, krr3vr, krr3vc, krr3vd, krr3vn) ran with shared streams.

## Phase 3, perception instead of truth reads: p3on vs p3off (exploratory, 2026-12-08)

Seeds 1000-1029, independent per-fruit streams, decision mode. p3on: colour in the loop (`ref_depth`), the seed-coat
look with two views and the tear look with two views (`AVOCADO_COLOUR_LOOP=1 AVOCADO_COAT_LOOK=render
AVOCADO_TEAR_LOOK=render`); the robot's "did it tear / is the coat left" now comes from the rendered atoms, not the
hidden truth. p3off: truth reads, no colour.

| arm | robot-limits: S3 / unsafe / overcautious | oracle: S3 / unsafe / overcautious |
|---|---|---|
| hands, truth reads | 0.433 / 2 / 7 | 0.167 / 2 / 22 |
| hands, perception | 0.733 / 5 / 3 | 0.167 / 4 / 20 |
| hybrid, truth reads | 0.867 / 1 / 3 | 0.867 / 1 / 3 |
| hybrid, perception | 0.600 / 0 / 12 | 0.600 / 0 / 12 |

Looks against the truth (hybrid; the hands rarely twist): tear look 4/5 agree, the fifth undetermined on an intact
half; seed-coat looks 5/5. Colour looks in the scenario are calibrated: 2/43 posteriors more than 2 sd from the true
stage (Gaussian expectation about 2).

**Both differences are explained by two defects, neither of them perception's error rate:**

1. *Undetermined tear -> commitment (hybrid).* `tear_seen` treats an undetermined tear look as torn (cautious
   recovery: slices). That also fed the surprise rule: fruit 1002's undetermined look on an intact half became a
   commitment "slice from the start" for stages 2.8-3.6, applied to 11 of the next 28 fruit, all of which the
   reference certified for halving (overcautious 3 -> 12). Fix: an undetermined observation is acted on cautiously
   for this fruit but not learned from (`_surprised`, no commitment).
2. *Squeeze likelihood with the noise at the reading (hands).* The hand's stiffness noise depends on the true
   stiffness (a softer fruit gives a deeper, relatively more precise travel: ~50 % at 4 N/mm, 13 % at 0.38). The
   likelihood took it at the *reading*: a low draw (0.38 N/mm, true about 4) was scored as 13 % precise and one
   particle survived (fruit 1008: stage 3.25 +- 0.003, true 2.34). 6/30 hands beliefs collapsed in p3on, 2/30 in
   p3off, every one more than 2 sd wrong. Fix: noise per particle at its predicted stiffness
   (`end_effector.squeeze_rel_sd_at`; regression test `tests/test_squeeze_likelihood.py` fails without it). No arm
   before 2026-12-08 has a collapsed-and-wrong belief: with shared streams every fruit drew the same sensor noise,
   which happened not to be a low reading.

The hands' gain under the robot-limits reference is again circular; against the oracle the hands are unchanged
(0.167 both), with more unsafe routes under perception (2 -> 4), traced to collapsed beliefs.

Both fixes were found by inspecting these seeds, so this run is **exploratory**. The confirmatory comparison is
p3on2 vs p3off2 on fresh seeds 1030-1059 with both fixes, all four arms launched before any of their results were
seen.

## Phase 3, confirmatory: p3on2 vs p3off2 (fresh seeds 1030-1059, 2026-12-08)

The same four arms with both fixes, launched before any result was seen. S3 rate over all 30 fruit:

| arm | robot-limits: S3 / unsafe / overcautious | oracle: S3 / unsafe / overcautious |
|---|---|---|
| hands, truth reads | 0.333 / 0 / 14 | 0.300 / 0 / 19 |
| hands, perception | 0.633 / 1 / 7 | 0.233 / 1 / 19 |
| hybrid, truth reads | 0.700 / 0 / 8 | 0.700 / 0 / 8 |
| hybrid, perception | 0.600 / 0 / 11 | 0.600 / 0 / 11 |

What replicates:
- **The fixes hold.** No collapsed belief (sd < 0.15 and more than 2 sd wrong) in any arm (exploratory: 6 and 2).
  Looks against the truth (hybrid): tear 9/9, seed coat 9/9, none undetermined. One commitment, from an observed
  tear (look TRUE, truly torn, judged P 0.19): "slice from the start" for stages 2.8-3.6, applied to 6 later fruit.
- **Perception costs the hybrid a little**, 0.700 -> 0.600 (3 of 30 fruit; overcautious 8 -> 11). Not tested for
  significance; at n = 30 it is compatible with no difference.
- **The hands' gain is circular again.** Robot-limits 0.333 -> 0.633, oracle 0.300 -> 0.233.

**New defect: the belief after waiting is miscalibrated.** |z| > 2 against the true stage in 9, 7, 12 and 8 of
30 fruit (hands truth/perception, hybrid truth/perception). Every one of them is a fruit the robot waited on, and every
error points the same way, too unripe. Not-waited fruit: 0. Split for the waited fruit (exam error = the stated stage
at the exam minus the true one; gain = the stage change over the 48 h wait):

| arm | exam error | predicted gain | true gain |
|---|---|---|---|
| hybrid, truth reads, exploratory (p3off) | +0.11 | 0.69 | 0.91 |
| hybrid, truth reads, confirmatory (p3off2) | -0.04 | 0.50 | 1.00 |
| hybrid, perception (p3on2) | -0.05 | 0.69 | 1.00 |
| hands, truth reads, exploratory (p3off) | +0.29 | 0.96 | 0.97 |
| hands, truth reads, confirmatory (p3off2) | -0.58 | 0.86 | 1.03 |

Two causes:
1. The hybrid belief predicts about half to two thirds of the true ripening over 48 h, with too little spread. In the
   exploratory run a slightly ripe exam belief hid it.
2. Since the squeeze fix, the hands' exam belief is biased unripe (-0.58; before the fix +0.29). The per-particle noise
   grows with the predicted stiffness, so the stiff (unripe) particles get heavy tails. Whether this is the correct
   posterior of a mismatched generative model, or a further likelihood error, is not yet known.

This also lowers the truth-read hybrid itself (exploratory 0.867, confirmatory 0.700). The next step is offline, not a
benchmark: a simulation-based calibration of the belief (draw truth, generate readings with the twin's sensor models,
compare posterior z, stratified by stage), separately for the exam and for the 48 h transition. Any fix is then judged
on new seeds 1060-1089.

## Phase A: materials and crack-path release, matA vs base0 (seeds 1000-1029, 2026-12-09)

Exit-test comparison of docs/SIM_FRAMEWORK_PLAN.md phase A (criteria fixed before running). Decision mode, colour off,
the rendered seed-coat look (the krr3vn configuration). **base0** = main at c8e7bf5 just before phase A, run on the same
seeds (a first base0 run errored on every fruit: the worktree lacked the generated explorer KB; removed and rerun);
**matA** = da5af90 (materials module, interface softening, crack-path competition, lognormal squeeze). Each arm is
scored against the reference computed in its own world, so a change in S3 mixes changed decisions and a changed
reference. krr3vr / krr3vn predate the per-fruit random streams and the squeeze fix (listed as the plan asks; base0 is
the like-for-like baseline).

| arm | robot-limits: S3 / unsafe / overcautious | oracle: S3 / unsafe / overcautious | routes halve / quarter / decline |
|---|---|---|---|
| hybrid krr3vr | 0.867 / 0 / 4 | - | 21 / 0 / 9 |
| hybrid krr3vn | 0.867 / 0 / 4 | 0.867 / 0 / 4 | 21 / 0 / 9 |
| hybrid base0 | 0.767 / 0 / 7 | 0.767 / 0 / 7 | 18 / 0 / 12 |
| **hybrid matA** | **0.633 / 0 / 11** | **0.667 / 0 / 9** | 10 / 4 / 16 |
| hands krr3vr | 0.267 / 0 / 10 | - | - |
| hands krr3vn | 0.267 / 0 / 8 | 0.167 / 0 / 24 | 0 / 0 / 30 |
| hands base0 | 0.167 / 0 / 13 | 0.167 / 0 / 24 | 0 / 4 / 26 |
| **hands matA** | **0.433 / 0 / 4** | **0.333 / 0 / 17** | 0 / 0 / 30 |

Belief at decision (all arms, |z| against the true stage):

| arm | exam error | exam sd | final sd | abs(z) > 2 | waited fruit: error |
|---|---|---|---|---|---|
| hands base0 | -0.76 | 0.68 | 0.66 | 6/30 | -0.78 (30) |
| hands matA | -0.09 | 0.91 | 0.87 | 0/30 | -0.07 (30) |
| hybrid base0 | -0.08 | 0.40 | 0.28 | 8/30 | -0.55 (14) |
| hybrid matA | -0.00 | 0.38 | 0.28 | 8/30 | -0.36 (25) |

**Every changed decision, explained** (`tools/compare_arms.py`, `data/matA/compare_{hybrid,hands}.json`):

Hybrid, 11 fruit:
- *Declined after the wait, belief too unripe* (1006): the post-wait belief 3.34 for a fruit at 4.18; under the new laws
  an unripe belief means P(stuck) 0.24 > 0.05 (base0 halved: the old laws had no torque cliff there). The same mechanism
  declines 1002, 1005, 1015, 1026, which base0 also declined (for P(torn) there).
- *Declined, belief spread over the transition* (1011, 1019, 1020): the belief is accurate (3.66, 3.53, 3.0) but its sd
  0.36-0.40 reaches the steep torque rise near stage 3: P(stuck) 0.05-0.11 against the 0.05 bound. 1011 is undetermined
  (estimate 0.053). 1020's reference also changed to decline.
- *Quartered instead of halved, novelty hedge* (1003, 1016, 1022, 1023): "this one may be softer than any I have
  handled" -> quarter. matA handles fewer fruit (more declines), so its softest handled stage stays lower and the hedge
  fires more often. A knock-on effect of the declines, not a law.
- *Reference changed, robot unchanged* (1008, 1009, 1028, stages 2.8-2.95): base0's reference halved (the old law tore
  within the 0.6 bound), the new world's reference declines (stuck); the robot declined in both arms, now correctly.
- No commitment was made in matA (no torn outcome left to surprise: torn halvings 4 % hybrid, 0 % hands in the nominal
  world of `tools/p1_sim_tests.py misspec`).

Hands, 18 fruit: matA declines every fruit (base0 quartered 4). The hands' twist limit (~0.07 N m) is below the
torque of any crack path under the new laws, so every route is stuck; the reference agrees for 13 fruit (it declines
too), hence S3 0.433. That is "decline everything" matching a stricter world, not a better robot. The belief changed
for the better: with the lognormal, normalised squeeze likelihood the exam bias went -0.76 -> -0.09 and no belief is
more than 2 sd off (6 before); the price is a wider belief (sd 0.68 -> 0.91), the honest information of a 50 % noisy
hand squeeze.

Reading against the exit test:
- comparison done, S3 and routes reported beside krr3vr / krr3vn and base0, every changed decision explained: **met**
  (the criterion asks for the report and the explanation, not for a better S3);
- the hybrid loses 4 fruit against base0 (0.767 -> 0.633), all overcautious, none unsafe. Two causes are not phase A's
  laws alone: the post-wait belief miscalibration (already in base0: 8/30 beyond 2 sd) now decides more routes because
  the new stuck cliff is steep, and the novelty hedge follows from the declines. The recalibration (seeds 1060-1089)
  addresses the first.
- The decisive physical quantity is the flesh's strength (tau_f = 0.12 E, DERIVED, no avocado measurement): it sets the
  torque of every flesh-path release and so the stuck cliff. A bench torsion test on halves (LAW_INVENTORY) would move
  these results more than any other single measurement.

## Belief across the wait: a stale truth, not a miscalibrated belief (2026-12-09)

Diagnosis (after phase A, before any new benchmark): the waited fruit's belief lag (hybrid -0.36 .. -0.55 stage, 8/30
beyond 2 sd in every arm) is a defect of the simulated truth. After `advance_time` the true fruit's stage advanced
(`truth.stage`, `truth.avo.p`), but its squeeze and bruise force read the parameter draw `truth.hp`, whose stage stayed
at the exam: fruit 1005 read 4.87 / 4.94 N/mm at the exam (stage 2.22) and 4.98 after 48 h (true stage 3.47). The belief
predicted the ripening correctly (prediction alone: +0.97 stage over 48 h) and was then pulled back by the stale reading.
Fix: `food/avocado_belief.truth_particle(hp, stage)` with the current stage in `TrueAvocado.squeeze / bruise_force`,
`advance_time` also updates `truth.hp`. Offline check across the wait (`tests/test_squeeze_likelihood.py`, 300 fruit
from the prior, exam squeeze, 48 h, squeeze again):

| truth's second reading | instrument | mean error (se) | abs(z) > 2 | sd(z) |
|---|---|---|---|---|
| current stage (fixed) | probe | -0.025 (0.011) | 0.030 | 0.71 |
| current stage (fixed) | hand | -0.032 (0.033) | 0.023 | 1.01 |
| exam stage (the bug) | probe | -0.398 (0.018) | 0.127 | 0.88 |
| exam stage (the bug) | hand | -0.270 (0.038) | 0.087 | 1.14 |

Every benchmark arm with a wait is affected (krr*, p3*, base0, matA): their waited fruit were decided on a belief pulled
toward the exam stage. Under phase A's laws, where unripe means stuck, this was the main cause of the hybrid's
overcautious declines.

**Confirmatory run, criteria fixed before it ran.** Arm `recal`, fresh seeds 1060-1089, hybrid and hands, decision
mode, the matA configuration (colour off, rendered seed-coat look), code with phase A and the fix. Criteria on the belief
at decision time, against the true stage at that time, over both designs (60 fruit):
- abs(z) > 2 in at most 10 % of the fruit (calibrated: about 5 %);
- per design, the mean error of the waited fruit within +-0.15 stage;
- no collapsed belief (sd < 0.15 and abs(z) > 2).
S3, routes and declines are reported descriptively (no claim; no control arm on these seeds).

**Result of the confirmatory run (recal, seeds 1060-1089, 2026-12-09).** Against the criteria fixed above:

| criterion | hybrid | hands | verdict |
|---|---|---|---|
| abs(z) > 2 at most 10 % (60 fruit) | 1/30 | 0/30 | **met** (1/60 = 1.7 %; the matA arms: 8/30 and 0/30) |
| waited fruit's mean error within +-0.15 stage | -0.056 (se 0.045, 20 fruit) | -0.178 (se 0.145, 30 fruit) | **met for the hybrid, NOT met for the hands** |
| no collapsed belief (sd < 0.15 and abs(z) > 2) | 1 (fruit 1068) | 0 | **NOT met** |

Reading:
- The lag is gone where the squeeze is informative: the hybrid's waited fruit -0.06 (matA -0.36, p3off2 -0.55), and
  1 of 60 beliefs is more than 2 sd off (matA 8/30 for the hybrid).
- Hands: the point estimate misses the band, but not significantly (se 0.145). The hand's squeeze is weak evidence (belief
  sd 0.88, none of the 30 beyond 2 sd), so the belief stays near its prior while the waited fruit are riper than the
  prior's centre: shrinkage, as a calibrated but uninformative belief should show it (median error -0.45, spread
  -1.35 .. +1.28). Not the stale-truth signature (offline: hand -0.03 with the fix, -0.27 without).
- Fruit 1068 (true 4.94, belief 4.54 +- 0.150, z -2.7): at the ripe end, where the squeeze stiffness barely changes
  (2.1 -> 1.8 N/mm from stage 4.5 to 5) and both truth and belief are capped at stage 5; the sd sits on the criterion's
  0.15 line. Not a collapse of the kind the squeeze bug made (3.25 +- 0.003), but the criterion is failed as written.
- Decisions (descriptive): hybrid S3 0.533 (halve 10 / quarter 7 / decline 13, unsafe 0, overcautious 14), hands 0.300
  (decline 30). With the waited fruit no longer biased unripe, the hybrid's declines come from the stuck cliff itself
  (P(stuck) estimates near the 0.05 bound) and the novelty hedge; the flesh strength (tau_f = 0.12 E) stays the
  decisive open quantity.

## Hybrid release mechanism in two worlds (criteria fixed 2026-12-09, before the run)

Arms `hyb_S` (world: strength form) and `hyb_E` (world: energy form, `AVOCADO_RELEASE_FORM=energy`), fresh seeds
1090-1119, hybrid and hands, decision mode, the matA configuration (colour off, rendered seed-coat look), code at
ad0618e+ (phase A, stale-truth fix, hybrid mechanism with population learning across fruit, the cut as an observation).
The robot's form prior starts at 0.5 in each arm (its own self model).

Criteria:
- the population belief about the form (self model, after the 30 fruit) has moved toward the world's form in both
  hybrid arms: P(energy) < 0.5 in hyb_S, > 0.5 in hyb_E;
- no unsafe route in any arm (reference with the robot's limits);
- beliefs at decision more than 2 sd off the true stage in at most 10 % of the fruit per arm.
Reported descriptively: S3 and routes, the number of twisted fruit (the only ones that inform the form), P(energy) after
each fruit. The hands are expected to decline nearly every fruit and so to learn nothing about the form.

**Result (hyb_S / hyb_E, 2026-12-09): the learning criterion is INVALID; two defects found.**

| arm | P(energy) after 30 fruit | beliefs > 2 sd | unsafe | S3 (robot limits / oracle) | routes h / q / d |
|---|---|---|---|---|---|
| hybrid, strength world | 0.993 | 4/30 | 1 | 0.833 / 0.833 | 16 / 4 / 10 |
| hybrid, energy world | 0.993 | 0/30 | 0 | 0.833 / 0.833 | 16 / 4 / 10 |
| hands, strength world | 0.824 | 2/30 | 0 | 0.367 / 0.333 | 0 / 0 / 30 |
| hands, energy world | 0.824 | 2/30 | 0 | 0.333 / 0.267 | 0 / 0 / 30 |

Against the criteria: "moved toward the world's form" is met in the energy world and failed in the strength world, but
neither verdict means anything. Both hybrid arms went to 0.99 within four fruit, with single-fruit log-likelihood
ratios of 9-10 (offline, a fruit gives about 0.2); the hands, which never twist, drifted to 0.82. Diagnosis (fruit
1093/1094 traced):
1. **The bookkeeping counted particle noise as evidence.** The run used posterior-minus-prior log-odds per fruit. The
   squeeze and cut-force likelihoods are sharp, few particles carry the weight, and the share of energy-view particles
   jumps by chance (0.46 -> 0.61 across one cut observation, which is form-independent). Fixed on branch form-evidence
   (e516bff, merged after the run): evidence = log marginal likelihood ratio at form-informative contacts only; with it,
   squeezes and cuts add exactly 0.
2. **Quarter lifts reached no observation.** The scenario's quartering route (k.quarters) computed the outcomes but
   never handed them to the belief, and pull_quarter / pit_quarter had no observation kind. A fresh robot quarters soft
   fruit (novelty hedge), so early fruit carried no form evidence at all. Fixed after the run: quarter_lift (clean / torn
   / stuck, torque, peel-front loading) and the pit's spoon force are now observations.
Other criteria: "no unsafe route" NOT met (1 unsafe route in the strength-world hybrid arm); "beliefs beyond 2 sd in at
most 10 % per arm" met in three arms and NOT met in the strength-world hybrid arm (4/30 = 13 %). The unsafe route
(fruit 1105, true stage 2.95, belief 3.45 +- 0.35) shows the defect's cost: the robot then believed the energy view with
P 0.99 (wrongly, in a strength world), whose torques are lower, so it expected the quarters to come off (P(stuck) 0.025);
in the strength world they were certain to stick. A wrongly learned mechanism turns into unsafe decisions. The arms' decisions are
identical across the worlds because the robot's beliefs were the same until the first twist and the outcomes it
met did not change its route choices.

**Rerun with both fixes (criteria fixed 2026-12-09, before the run).** Arms `hyb2_S` / `hyb2_E`, hybrid only (the hands
decline every fruit and cannot learn the form), fresh seeds 1120-1149, otherwise as above, code with the evidence fix
and the quarter observations. Trace check before the run (fruit 1092 halved: clean twist at 0.26 N m, log-LR -0.80
toward strength in a strength world; 1093 quartered: +0.25 from three lifts and the pit; squeezes and cuts 0).
Criteria:
- the population P(energy) after 30 fruit < 0.5 in hyb2_S and > 0.5 in hyb2_E;
- no unsafe route;
- beliefs at decision beyond 2 sd in at most 10 % of the fruit per arm.
Reported: the per-fruit evidence path, routes, S3.

**Result of the rerun (hyb2_S / hyb2_E, seeds 1120-1149, 2026-12-10): all three criteria met, with a caveat on size.**

| criterion | strength world | energy world | verdict |
|---|---|---|---|
| population P(energy) after 30 fruit on the world's side | 0.007 | 0.993 | **met** |
| no unsafe route | 0 | 0 | **met** |
| beliefs beyond 2 sd at most 10 % | 2/30 | 0/30 | **met** |

Descriptive: S3 0.70 in both (overcautious 9 / 6), routes halve 13 / quarter 6 / decline 11 (strength) and 15 / 5 / 10
(energy); 15 and 14 fruit carried form evidence (twisted or quartered); squeezes and cuts added 0.

Caveat: single fruit decide too much. The strength world reached the cap (0.007) after one fruit and moved back up to
0.12 before settling; one energy-world fruit gave a log-likelihood ratio of 144. The direction is right, the size is
overconfidence: the torque likelihood allows 15 % (log) model error and the illustrative constants (ripe interface
strength and toughness, the flesh ratio) are held fixed, so "energy vs strength" is partly "which fixed curve fits the
torques". Next: uncertainty over those constants in the belief (as the causal model's population parameters) and a
torque model error nearer 30 %, judged on new seeds.

## Hybrid mechanism with the fixed belief (criteria fixed 2026-12-10, before the run)

Arms `hyb3_S` / `hyb3_E`, hybrid only, fresh seeds 1150-1179, decision mode, colour loop off, rendered seed-coat look,
as hyb2. Code: resample-move belief (a9a57f5), the stiffness-strength invariant (a22e8f5) and the split squeeze model
error (per fruit 0.17, per reading 0.10). The arm therefore tests the current model, not the resample-move alone.
Criteria:
- population P(energy) after 30 fruit < 0.5 in hyb3_S and > 0.5 in hyb3_E (as hyb2);
- no unsafe route;
- beliefs at decision beyond 2 sd in at most 10 % of the fruit per arm;
- **new, the overconfidence check:** no single fruit's release-view log-likelihood ratio above 10 in absolute value
  (hyb2 had up to 144).
Reported descriptively: S3, routes, the per-fruit evidence path.

**Result (hyb3_S / hyb3_E, seeds 1150-1179, 2026-12-10): all four criteria met; the robot became more cautious.**

| criterion | strength world | energy world | verdict |
|---|---|---|---|
| population P(energy) after 30 fruit on the world's side | 0.040 | 0.897 | **met** |
| no unsafe route | 0 | 0 | **met** |
| beliefs beyond 2 sd at most 10 % | 1/30 (max 2.05) | 1/30 (max 2.05) | **met** (hyb2: 2/30 with max 5.57, 0/30) |
| no single fruit's |log-LR| above 10 | max 2.98 | max 0.60 | **met** (hyb2: up to 144) |

The release view is learned gradually across fruit: 10 and 11 fruit carried evidence, none decided it alone. The
overconfidence that resample-move removed is gone from the benchmark too.

Descriptive: S3 0.50 / 0.47 (hyb2: 0.70 / 0.70); overcautious 15 / 14 (9 / 6); routes halve 8 / quarter 2 / decline 20
(strength) and 9 / 2 / 19 (energy), against 13 / 6 / 11 and 15 / 5 / 10 in hyb2. 0 unsafe in both. **The price of the
honest belief is caution.** The cause is not identified: the arm changed three things at once (resample-move with
wider, honest beliefs; the stiffness-strength invariant, which costs ripeness information; the split squeeze error)
and the seeds differ from hyb2 (unpaired). An ablation with the invariant switched off on the same seeds would
separate the invariant's share. The 2-sd check here uses the belief's stage mean and sd against the true stage at
decision (the same definition reproduces hyb2's 2/30 and 0/30).

## Ablations of hyb3_S: where the caution comes from (2026-12-10)

Same seeds 1150-1179, strength world, everything else as hyb3_S. Switches in `food/avocado_belief.py`:
`AVOCADO_STIFFNESS_INVARIANT=0` (stage modulus only) and `AVOCADO_BELIEF_MOVES=0` (old jitter, no Metropolis moves).
The invariant switch acts in `derived()`, which the benchmark's world uses too: hyb3a changes world and belief together
(a consistent pair, not a misspecified belief). Scored with `tools/score_ablation.py`.

| arm | S3 | overcautious | halve / quarter / decline | ripeness sd at decision (median) | beyond 2 sd | max |log-LR| | P(energy) after 30 |
|---|---|---|---|---|---|---|---|
| hyb2_S (other seeds) | 0.70 | 9 | 13 / 6 / 11 | 0.21 | 2/30 (max 5.57) | 144 | n/a |
| hyb3_S | 0.50 | 15 | 8 / 2 / 20 | 0.44 | 1/30 (max 2.05) | 2.98 | 0.040 |
| hyb3a_S, invariant off | 0.57 | 13 | 10 / 4 / 16 | 0.33 | 0/30 (max 1.72) | 1.30 | 0.479 |
| hyb3b_S, invariant off, no moves | 0.53 | 14 | 9 / 4 / 17 | 0.32 | 2/30 (max 3.52) | 4.27 | 0.007 |

Reference routes are alike in both seed sets (halve 22 / decline 8 in hyb2, 23 / 7 here), so the seeds are not
harder. 0 unsafe in every arm.

Findings, paired by seed:
- **The moves do not change decisions** (hyb3a vs hyb3b: 29/30 same route; ripeness sd 0.33 vs 0.32). Without them the
  release-view evidence is overconfident again (max |log-LR| 4.27, beliefs up to 3.5 sd off). Resample-move buys
  calibration at no cost in competence.
- **The invariant's share is within noise.** It widens the ripeness belief (0.33 to 0.44: the squeeze stiffness now
  also carries the fruit's flesh strength), but the decisions differ on 8 seeds, right only with the invariant on 3,
  only without it on 5 (sign test p about 0.7).
- **Most of the caution was already there without both**: ripeness sd 0.21 in hyb2 against 0.32-0.33 here. What
  changed between them is the world and model of the squeeze (per-fruit deviation from the FEM table, log sd 0.17,
  4c5c2f6) and the torque contact error 0.30 (87f9446). The squeeze is the robot's main ripeness sensor; when a fruit
  can deviate from the table by 17 %, one squeeze says less about ripeness, and the chance constraint (stuck at most
  0.05) then declines. The arm does not separate 4c5c2f6 from 87f9446; the ripeness sd points to the squeeze.
- **A hint, not a result:** without the invariant the release view was not learned (14 fruit with evidence, sum of
  log-LR -0.08, 9 of 14 pointing the wrong way); with it, -3.19. Earlier (87f9446) form learning was found confounded
  with flesh strength; the invariant gives the squeeze a handle on flesh strength. One sequence per arm cannot show
  this; it needs several fruit orders (as form_robustness does).

Consequence drawn at the time: the robot's competence hangs on the per-fruit squeeze deviation (0.17). **Refuted on
2026-12-11 by the sensitivity runs below**: at 0.10 the robot is no better than at 0.17.

## Sensitivity to the per-fruit squeeze deviation (2026-12-11)

The deviation was calibrated first (e68c657): in the model one squeeze explains R2 0.69-0.77 of log flesh firmness or
modulus at 0.17; published Hass/Fuerte device pairs give 0.53-0.91 (register sources uarrota22, landahl12, galili98,
shmulevich03), so 0.10-0.30 is plausible and the value is now DERIVED. Arms `hyb3c_S` (0.10) and `hyb3d_S` (0.30),
`AVOCADO_SQUEEZE_BIAS_LOG_SD`, world and belief together, same seeds and settings as hyb3_S (0.17).

| deviation | S3 | overcautious | halve / quarter / decline | unsafe | ripeness sd at decision | beyond 2 sd | max |log-LR| | P(energy) |
|---|---|---|---|---|---|---|---|---|
| 0.10 (hyb3c_S) | 0.50 | 15 | 8 / 4 / 18 | 0 | 0.37 | 0/30 | 2.68 | 0.14 |
| 0.17 (hyb3_S) | 0.50 | 15 | 8 / 2 / 20 | 0 | 0.44 | 1/30 | 2.98 | 0.04 |
| 0.30 (hyb3d_S) | 0.23 | 22 | 2 / 7 / 21 | **1** | 0.56 | 0/30 | 0.84 | 0.35 |

Paired by seed: 0.10 vs 0.17 right on 3 seeds only with one, 3 only with the other (no difference); 0.17 vs 0.30
8 against 0 (sign test p 0.008).

- **Flat from 0.10 to 0.17, collapse at 0.30.** Within the lower half of the plausible range the deviation does not
  set competence. The earlier attribution of the caution to the squeeze deviation is wrong: at 0.10 the squeeze error
  (per fruit 0.10, per reading 0.10) is no larger than hyb2's 0.20 per reading, and the ripeness belief is still
  0.37 wide against 0.21.
- **The unsafe route at 0.30 (fruit 1159):** ripeness known (2.76 +- 0.16, true 2.74), halving certified within the
  stuck bound (estimate 0.034, upper 0.049), the true twist needed 1.06 N m against the 0.99 limit: torn. The truth
  lay above every imagined torque (quantile 1.0), so the belief's torque spread at given ripeness was too narrow for
  this fruit; with the squeeze carrying less about flesh strength, the twist depends on what the cut force alone says.
  The tear then changed later choices: "last time one like this tore ... I slice it from the start" (1173, 1175
  quartered where halving was right), and wider squeeze spread made more fruit "softer than any I have handled"
  (novelty, quartered).
- **Still unexplained: the gap to hyb2** (0.70, ripeness sd 0.21). Every single change since hyb2 has been ablated
  (moves, invariant, squeeze split at 0.10) or does not enter the decision (contact model error 0.30 enters only the
  torque likelihood); hyb2 ran on other seeds. Control running: the hyb2 code (c56c65d, git worktree) on seeds
  1150-1179 (`hyb2x_S`). If it reaches about 0.70 the gap is the code (then the joint effect of the changes, or a
  change not yet suspected); if about 0.50 it is the seeds.

## Control: the hyb2 code on the hyb3 seeds (2026-12-11)

Arm `hyb2x_S`: code at c56c65d (git worktree, its own KB build), seeds 1150-1179, otherwise as hyb3_S.

| arm | S3 | overcautious | halve / quarter / decline | unsafe | ripeness sd | beyond 2 sd | max |log-LR| | undetermined atoms |
|---|---|---|---|---|---|---|---|---|
| hyb2 code, hyb2 seeds (hyb2_S) | 0.70 | 9 | 13 / 6 / 11 | 0 | 0.21 | 2/30 | 144 | n/a |
| hyb2 code, hyb3 seeds (hyb2x_S) | 0.63 | 11 | 12 / 1 / 17 | 0 | 0.31 | 1/30 | 35.3 | 0 |
| current code (hyb3_S) | 0.50 | 15 | 8 / 2 / 20 | 0 | 0.44 | 1/30 | 2.98 | 6 |

- **Both seeds and code contribute, and neither difference is significant.** The seeds account for 0.70 to 0.63; the code changes since hyb2 account for 0.63 to 0.50. Paired by seed, hyb2x is right where hyb3 is wrong on 5 fruit, the reverse on 1 (sign test p about 0.2). The "price of honesty" claim stands only as a trend.
- What the code changes did buy is not in doubt: release-view overconfidence drops from max |log-LR| 35 (144 on other seeds) to 3, with no unsafe route either way.
- A candidate mechanism for the remaining caution: hyb3 leaves 6 route verdicts undetermined (the bound's confidence interval straddles the limit), hyb2x none. Undetermined routes end in a decline; the wider honest belief makes the certification harder, not the point estimate worse. Next test: the undetermined-route policy (an open user decision) and a larger sample per certification.
