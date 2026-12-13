# Minimal real-fruit check: plan

Proposed 2026-12-13 (P1 / SDT-adequacy session), revisiting the decision of 2026-12-10 ("no real-fruit bench test:
constants stay illustrative, argued by sensitivity, analogues and independent simulators"). **Status: AGREED
2026-12-13** (author: the earlier decision was about time, not principle). It replaces phase E of `docs/SIM_FRAMEWORK_PLAN.md` by its smallest useful form.

## Why revisit

- **Simulation cannot catch a wrong mechanism.** In the misspecified-twin test (`tools/p1_sim_tests.py`,
  2026-12-09), a structurally wrong release law made the model fail, and no calibration layer repaired it. A learned
  predictor with 50 labels won. Sensitivity, analogues and independent simulators all share the twin's assumptions
  about *which* mechanism decides the outcome.
- **The decisive constants have no source at all.** The register has no seed–flesh adhesion, seed-removal force or
  twist torque from papers or patents (searched 2026-12-04). The interface softening that phase A introduced is
  "chosen to encode kitchen experience, not derived".
- **The decisions sit on a knife edge.** By the twin's current laws, the torque needed to twist the halves apart
  falls about 40-fold between stages 2 and 4 (fruit 3000: about 2.8 Nm at stage 2, 1.0 Nm at 3, 0.12 Nm at 4). The
  hybrid's twist limit (about 1 Nm) sits right at the transition, and the hands' and the PR2's limits (0.05–0.2 Nm)
  sit below it. A factor of 3 in one constant changes which robot can halve which fruit.
- **P1 needs it.** Without real data, the adequacy claim can only be conditional ("if the real avocado lies in W"),
  and P1's kill criterion can never fire.

## What the check is

A bench check on about 40 Hass avocados, done by a person with hand tools. No robot, no knife handling by a robot, no
lab approval beyond ordinary kitchen work. It measures what the robot would observe before cutting, records the
twin's predictions **before** each fruit is cut, then measures the outcome and a destructive reference.

The robot is left out on purpose. The torque a fruit *needs* to come apart does not depend on the body; whether a body
*can* deliver it is already modelled (grasp capacity). One bench measurement therefore serves every body, the change
of body test included.

## Per fruit (about 10–12 minutes)

Non-destructive, before cutting (what the robot sees):
1. ID, purchase batch, days since purchase, storage temperature.
2. Mass (kitchen scale), length and diameter (calliper): the twin's geometry channels.
3. Photo on the twin's cutting board under kitchen light: the colour channel (`food/avocado_colour.py`
   reads the board as its reference).
4. Squeeze stiffness: force gauge on a stand with a flat probe, force at a fixed indentation (or indentation at
   4 N), two points on the equator. Use a 30 mm flat disc with a thin silicone pad: the twin's probe
   (end-effector register `probe_pad_diameter_mm`), so the reading is the observation the twin's law describes. This is the robot's squeeze (register `squeeze_stiffness_model`, read at 4 N).
   Stay at or below 4 N; the register's bruise anchor is 10 N on a firm-ripe fruit.

**Prediction, frozen before cutting:** run the twin's belief on these observations (geometry, photo, squeeze) and
record its predictions for the twist: P(clean), P(torn), P(stuck at limits 0.1 / 0.5 / 1.0 / 1.5 Nm), and the
predicted separation torque with its interval. The twin commit is fixed before the first fruit.

Destructive, after the prediction (what happens):
5. Cut round the seed by hand (the twin's protocol: lengthwise, from the stem end, all the way round).
6. Twist the halves apart with each half seated in a printed cup (silicone-lined): the lower cup on a turntable with a
   100 mm lever pulled by the force gauge (option A), or on a torque tester (option B; see the shopping list).
   Record the peak torque and the outcome: clean (the seed stays in one half, cavity clean), torn (flesh on the seed),
   or not separated by 5 Nm. Photograph both halves (this doubles as real images for the tear look).
7. Remove the seed with a spoon; record which side the seed coat stays on (register `testa_adheres_to`, 0.85 seed /
   0.15 flesh, SOURCED-VERIFY), photograph the cavity.
8. Reference ripeness: penetrometer on the cut face away from the seed, two readings. The register's note gives two
   tip sizes (11.1 mm and 8 mm); check in the source (avo_au_stages) which band uses which tip before buying, and record
   the tip per fruit. This is the
   instrument that *defines* the twin's stage scale (register `penetrometer_force`: hard > 10, rubbery 2.2–10,
   breaking 1.1–2.1, firm-ripe 0.7–1.0, ripe 0.4–0.6 kgf), so each fruit gets a measured stage.

Optional, only if time allows: dry matter by the microwave method on a flesh sample (after the fracture core, per the
decision of 2026-12-09; record now, model later).

## Sample

- **40 fruit**, Hass, from two shops over three or four purchase days, ripened on the counter to spread the stages.
- **Stratified by stage, weighted towards the transition:** 8 hard (stage < 2), 20 between stages 2.5 and 3.5,
  12 ripe (> 3.5). Stage is only known after the penetrometer, so buy about 50 and aim the strata by touch.
- Order randomised within each day; one person does the twist and the outcome judgement, a second person classifies
  the photos of the halves blind to the predictions (agreement reported).

## Criteria, fixed before the first fruit

| | Question | Measure | The twin's laws are refuted (or must change) if |
|---|---|---|---|
| C1 | Does clean vs torn follow ripeness the way the twin says? | logistic fit of outcome on measured stage | the slope's 95 % interval includes 0, or the 50 % point lies outside stages 2.4–3.4 (the twin: about 2.9) |
| C2 | Is the separation torque of the right size? | median of measured ÷ predicted torque, at the measured stage | the median ratio lies outside 1/3 to 3 |
| C3 | Does the interface soften faster than the flesh? | torque of clean fruit vs stage, against torque of torn fruit vs stage | clean-fruit torque does not fall faster with stage than torn-fruit torque |
| C4 | Is the squeeze law right? | log stiffness against measured stage; per-fruit spread | stiffness misses the FEM table by more than a factor 1.5 at stages ≥ 3 (the table is known to be too soft at stages 1–2), or the per-fruit log spread is outside 0.08–0.35 (register 0.17) |
| C5 | Are the frozen predictions any good? | Brier score of the frozen P(clean) and P(stuck at 1 Nm), with bootstrap interval, against the base rate | the upper end of the skill interval is below 0 |
| C6 | Seed-coat side | share of fruit whose coat stays in the flesh | outside the 95 % interval around 0.15 (n = 40: about 0.05–0.30) |

What 40 fruit can and cannot do: they can refute a wrong mechanism, a constant off by more than a factor of 3, and a
prediction that does worse than the base rate. They cannot certify calibration, and they do not test the robot.

## What happens with the results

- Every constant a criterion touches gets a new register status `MEASURED-LOCAL (n = 40, 2027-..)`, its raw data in
  `data/realfruit/`, photos in `~/GithubStorage/images/avocado-realfruit/`.
- C1–C3 decide between the twin's release laws (crack-path competition with interface softening, the energy form,
  the old logistic). If all fail, the misspecified-twin test has told us what to expect: fall back to a learned
  predictor until the mechanism is fixed.
- The plausible-world set W of phase C shrinks to ranges consistent with the measurements; the adequacy verdicts are
  rerun.
- P1's section 8 reports the frozen-prediction score (C5) as the first real-fruit evidence, whatever it shows.
- Only if C1–C5 pass: a small "predict, then halve" pilot on Tracy (P1 section 6).

## Equipment and cost

Shopping list with specifications, example products and the checks before ordering: `docs/REAL_FRUIT_SHOPPING.md`.
In short (option A): one 50 N force gauge (0.01 N) on a manual stand with 0.01 mm length readout serves as squeeze
probe, soft-range penetrometer and, pulling a 100 mm lever, torque gauge (0.001–5 Nm); a hand penetrometer for hard
fruit; printed cups, probe disc and lever. Two findings: no single torque gauge covers 0.1–5 Nm, and no hand
penetrometer covers 0.4–12 kgf. The first estimate (€500–1,200 for all instruments) was too low for lab-grade gauges;
get quotes (one force-gauge listing alone was about €600–800).

Time: about 8 hours of bench work for 40 fruit, plus a day for building the cups, writing the prediction script
(`tools/realfruit_predict.py`, reading a fruit's bench observations into the belief) and the analysis.

## Prepared (2026-12-13)

- `data/realfruit/README.md`: the data sheets (`fruit.csv` before cutting, `outcomes.csv` after), column by column.
- `tools/realfruit_check.py predict <id>`: freezes the twin's predictions for one fruit before it is cut (commit,
  row hash; never overwritten). `analyze`: C1–C6 exactly as above. `dryrun --world W`: the whole pipeline on 40
  simulated fruit, to check that the criteria can pass and fail (SIMULATION).
- `assets/realfruit/half_cup.scad`: parametric cups (S/M/L, hex side for the gauge, flange side for a vise); check the
  hex size against the bought gauge.

## Open (author)

- Who does the bench work, and when (about two days for two people, plus ordering).
- Whether C1–C6 and their thresholds are the right ones before freezing them.
