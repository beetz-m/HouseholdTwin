# The breakfast scenario in the avocado lab

The report *A robot agent that understands what it is doing* (`~/ResearchSpace/writing/AvocadoUnderstandingReport`,
`sections/01-vignette.tex`) tells one running example in ten scenes. This lab runs all ten as one scripted scenario on
the kitchen's own steps, beliefs and process models, and records each scene in the CRAMERA recording.

```bash
AVOCADO_ROBOT=pr2|hybrid|toolchanger|hands AVOCADO_FRUIT=lab|firm|soft cram/avocado_lab.sh --do vignette --name NAME
```

The person's answers are scripted (`AVOCADO_PERSON="format=halves,offer=wait"`). The robot's experience and its
commitments carry over between runs in `cram/cramera_data_lab/self_model_<robot>.json` (delete it to start fresh).

## Where it lives

| Part | File |
|---|---|
| Scenario runner: scenes, dialogue, decisions, verdicts | `cram/avocado_vignette_run.py` |
| Quartering, lifting quarters, slicing, peeling the skin with feedback (process laws, ILLUSTRATIVE) | `food/avocado_vignette.py`, tests `tests/test_avocado_vignette.py` |
| Pieces for those states (quarters, peeled quarters, slices of each half) | `cram/export_vignette_meshes.py` -> `cram/meshes/avocado_4/manifest.json` |
| End-effector terms: squeeze noise, bruise by contact pressure, grasp-limited torque (TW-05) | `food/end_effector.py`; candidates in `knowledge/mined/end_effector_candidates.json` |
| Scenario pane in CRAMERA (scenes, lines, facts, Go to the scene's frame) | `cram/avocado_knowrob/.../web/scenario-pane.js`, route `vignette` in `plugin.py` |
| Task cards per scene (hub Scenario group) | `tasks.json` entries `scene_1`..`scene_10` |

## What each scene does

| Scene | Behaviour | Driven by | Simplification |
|---|---|---|---|
| 1 Request | asks "Halves or slices?" before the first cut, only that | scripted list of questions and whether each changes the plan | not derived by the planner; no language understanding |
| 2 Examining | look, then one or two bruise-safe squeezes until the ripeness sd < 0.35 | belief, end-effector bruise force and sensor noise | the photo exists only for the lab fruit |
| 3 Whether to start | imagines halving and quartering with the robot's own force and torque caps; declines and offers to wait when no plan clears the margin (P(stuck) <= 0.05, P(torn) <= 0.6) | mental simulation over the belief, end-effector caps | two days pass in simulation |
| 4 Judging itself | "probably softer than any I have handled" when P(stage beyond the softest handled) > 0.5; applies a stored commitment | belief mass vs the self model | experience is a ripeness range only |
| 5 Halving | hold, cut round the pit, twist (planned motions) | process model, kinematic execution | no force-controlled pause at the pit |
| 6 Tear | the twist tears; torque quantile above the imagined median -> "held to the pit more firmly than I estimated" | monitor over the imagined twist outcomes; belief update | no torque trace: not stopped mid-motion |
| 7 Recovery | torn halves -> slices; stuck halves -> quarters | process models | slicing has no planned knife strokes |
| 8 Pit and seed coat | spoon, look, scrape up to twice, set aside what stays coated | process model, seed-coat passes | the look is read from the process model |
| 9 Skin | peel in segments; flesh on the skin -> lower angle, again -> finish with the spoon | `peel_skin` with feedback | ILLUSTRATIVE laws; no peeling motion |
| 10 Account | serve, explain the deviation from the run's events, name a bruise and its cause, store a commitment | the run's own record | templates, not generated language |

Every scene ends with a verdict: SHOWN (runs, driven by the twin's models), PARTLY (runs with the simplification
named), NOT / NOT REACHED.

## Findings the scenario made visible

- With gentle, bruise-safe grips, a two-pad gripper often cannot transmit the torque that twists halves apart: the
  PR2 and the hands quarter the fruit instead (end-effector terms, TW-05).
- The Franka Hand's 30 N minimum grasp force (manual R50010) bruises a ripe half on GARMI's gripper module.
- Squeeze stiffness hardly separates stage 4.5 from 5: the very soft fruit is believed at about 4.2, so a "safe"
  2 N squeeze bruises it, and the account says so.
- The 8 mm probe tip of the tool-changer designs cannot press bruise-safely under the Hertz contact model (which
  ignores the skin's load spreading): a design defect of the twin's probe.
- The PR2's cut motion stalls on some runs (MotionMadeNoProgress); the runner reports it and continues on the process
  model.

## Designators, KnowRob reasoning, execution (2026-11-29)

Every decision and every executed step of the scenario goes through a designator resolved by KnowRob:

1. **Facts.** The robot's services compute facts and assert them into the knowledge base
   (`cram/avocado_decision_kb.py`): route options with their imagined P(torn), P(stuck) and the comparison with each
   bound; squeeze forces with their bruise risk under the belief; the belief mass beyond the robot's experience;
   which commitment's stage range covers the believed stage; the kitchen's pieces with what holds the seed, what the
   RoboKudo look saw in the cavity and how many scraping passes are left; which request variables change the plan.
2. **Inference.** krrood (KnowRob 3), in the lab process over the avocado module and the live A-box (reloaded in
   about 0.6 s), classifies them by DL definitions: `AdmissibleRoute`, `AdmissibleSqueeze`, `NovelFruit`,
   `ApplicableCommitment`, `PieceToScrape`, `PieceToWithhold`, `AskWorthyVariable`, `BruisedPiece`,
   `SeedHoldingPiece`.
3. **Resolution.** Action designators (`cram/avocado_designators.py`) get their object and tool roles from entity
   designators (KnowRob entity queries) and their open parameters (route, force, which piece) from queries over the
   defined classes.
4. **Execution.** The grounded designator is performed as CRAM action designators (coraplex actions, Giskard
   motions) through the kitchen's steps; its effects reach the knowledge base at the next refresh.

Each scene's facts list the designators and every KnowRob query with its answers (Scenario pane: "what the twin
computed"). The numeric comparisons happen in the services, because the knowledge layer has no numeric facets; the
decisions are the DL definitions over their results. Not yet through designators: the quartering, slicing and peeling
motions (process model, piece swaps), the scenario's ordering of scenes (the runner), and the dialogue.
