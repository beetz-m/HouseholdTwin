# Avocado explorer

The avocado counterpart of the nacelle explorer (`~/WORK/cramera-wind-transport/nacelle_explorer`). It explains what a
Hass avocado is made of and how a robot prepares it: halving and pitting, and the scenario's other ways (quartering
round the seed, lifting the quarters off, slicing, peeling with feedback), the pieces each step leaves, the end
effectors that do it, and how far the breakfast scenario and its benchmark show it. Every fact on the page is the
answer to a KnowRob entity query over an OWL knowledge base, and a query's visualization goals light up the parts or
the pieces in 3D.

The 3D part graph is the twin instance `avocado_4`. The geometry and masses come from `food/avocado.py`.

The knowledge base is the avocado OWL module. It is generated from the twin's sources:
- the part graph;
- the parameter register (`food/params.py`);
- the preparation steps and their mechanics (`food/schema.py`, `food/avocado_process.py`);
- the scenario's extra steps and their laws (`food/avocado_vignette.py`), its routes and pieces
  (`cram/avocado_vignette_run.py`, the kitchen's piece meshes `cram/meshes/avocado_4/manifest.json`);
- the end effectors (`food/end_effector.py`, with the mined sources `knowledge/mined/end_effector_candidates.json` and
  their review `knowledge/mined/reviews.json`);
- the scenario's verdicts (`data/vignette_verdicts.json`) and the held-out benchmark (`data/benchmark/scoreboard.json`
  and the records under `data/benchmark/heldout/`).

krrood (the assist stack) reasons over it in two worlds:
- **open:** a missing fact proves nothing;
- **declared closure:** the part graph and the steps' relations are declared complete.

> Research twin from public sources. Many parameters are ILLUSTRATIVE (the register says which). The preparation
> steps and their outcomes are the twin's simulation, not measurements on real fruit. The laws of quartering, slicing
> and peeling are ILLUSTRATIVE (none of their constants is SOURCED); the scenario's verdicts and the benchmark are
> SIMULATION (decision mode: motions not planned); the end-effector values marked SOURCED rest on sources accepted in
> bulk, not individually reviewed.

## Run

```bash
cd ~/WORK/HouseholdTwin
avocado_explorer/run.sh          # http://127.0.0.1:8774/ (AVOCADO_EXPLORER_PORT, AVOCADO_VENV, NO_OPEN=1)
```

`run.sh` does four things:
1. rebuilds the knowledge base (about 2 s);
2. answers and checks the competency questions (about 5 s);
3. exports the 3D parts if they are missing;
4. starts `server.py` and opens the page.

It needs the assist stack's environment (`~/.virtualenvs/cramera-assist`, with krrood's KnowRob queries), set up as
in `docs/AVOCADO_LAB_LAPTOP.md` step 2. The mesh export also needs `manifold3d` and `shapely`. On the laptop, unpack
the meshes from the `lab-data` package instead (`avocado_explorer/build/web/`).

**Static copy:** `python3 avocado_explorer/export_static.py` writes `build/static/`, about 20 MB. It holds the page,
the meshes and the recorded answers, with no server. It can be opened from any file server or published as a private
Artifact. Free queries need the live explorer.

## The page

- **3D view.** The views are:
  - **Whole**;
  - **Quarter cut:** the botanical section, made with the twin's own exact plane split (`PartGraph.cut`, capped);
  - **Twisted apart:** the flesh cut lengthwise; the seed, with its coat and embryo, stays whole in one half;
  - **Prepared pieces:** the kitchen's 23 pieces on one board, each tissue its own mesh (skin, three flesh bands,
    endocarp, seed coat). Front row: the whole fruit, the halves (the one with the seed, the torn one, the clean one),
    the pitted halves (with and without seed-coat sheets) and the seed, cut faces to the viewer. Middle row: the four
    quarters and the four peeled quarters, each set drawn apart round its axis. Back row: the four slices of the pitted
    half and of the torn half. The board only moves and turns the kitchen's pieces (a test checks it). A query whose
    answer shows mostly pieces turns the view to the board by itself.

  **Peel** removes the tissue layers from the outside in. You can also turn on a see-through skin. Hover a part to
  see its name; click it to select it.
- **Explain.** Thirteen chapters:
  1. what it is made of;
  2. the skin;
  3. flesh and seed;
  4. ripening and browning;
  5. how the robot halves and pits it;
  6. quartering, slicing and peeling (A23–A27);
  7. the pieces on the board (A28–A30);
  8. in the kitchen (tools and grippers);
  9. hands, grippers and tools: the end effectors (A31–A35);
  10. what can go wrong;
  11. what the numbers rest on;
  12. the breakfast scenario: what is shown (A36–A38);
  13. how well the designs decide: the held-out benchmark (A39–A41).

  Each chapter opens with the part graph's own descriptions. The chapter's competency questions follow, each with
  the answer in words, both worlds' status, the check against its SPARQL gold, the KnowRob query and **Show in 3D**.
- **Parts.** The part graph as a tree with masses. A selected part shows its class, USD prim and visibility, plus five
  ready queries about it.
- **KnowRob.** A query console. It shows both worlds with their rows and the undetermined rows; click a row to show
  only that row. The competency questions are listed by chapter. The visualization goals are:
  - `show(X)`: each target in its own colour, named in the legend;
  - `show(X, red|amber|green|blue|grey)`;
  - `focus(X)`;
  - `label(X, Text)`;
  - `cut(none|quarter|halves)`.

  X can be a part, a piece, or something linked to them. A step shows the parts it acts on, an outcome the parts it
  damages or leaves tissue on, a hidden property its part, a register entry the part it describes. A group without
  its own mesh shows its parts' meshes. A piece shows its tissues; a route or a state its final pieces; a scene finding
  the pieces the scene puts on the board; a benchmark row its scene or route; a decision miss the route the robot
  chose; a bruise limit the flesh; an end effector (or its parameter) the parts its steps work on
  (`explorer_kb.py`).

  **How actions change the structure** (chapter 11, `change_kb.py`): the scene-graph template's 198 piece
  configurations and the 1147 structural changes between them (76 and 401 before 2026-12-07) (scripts/build_avocado_sgt.py → `changes.json` in the
  template package). Each change names its step and outcome branch, the configuration before and after, the pieces
  it creates, removes, keeps and reshapes, the bonds it breaks and forms, the peel it discards, and per new piece the
  old piece it takes material from (shared mass over the anatomical label field). Further visualization goals:
  - `state(C)`: draw configuration C, its pieces drawn apart from the fruit's centre (a free seed lies below);
  - `animate(T)`: play change T: the new pieces move out of the old ones, removed pieces fade;
  - `highlight(X, Role)`: colour X by its role (created, kept, reshaped, removed, broken, remnant, food).

  In a configuration view only the commands of the configuration on screen are drawn; click a result row to switch
  to that row's configuration or replay its change. The questions A42–A50 ask what the cut, the twist, pitting a
  quarter, peeling and slicing do to the structure, what holds the scored fruit together and how strong each bond is,
  and which pieces may be served before and after the last quarter is pitted.

  Deep links: `?ch=skin`, `?ch=prepare&q=A13`, `?ch=quartering&q=A23`, `?tab=knowrob&q=A18`.

## In CRAMERA

The same knowledge base and questions are a KnowRob pane in CRAMERA's scene page for the live lab run and its
recordings, with the answers shown on the kitchen's bodies: `cram/avocado_knowrob/` (README there).

## Files

| File | What |
|---|---|
| `build_kb.py` | writes `build/avocado-tbox.ttl`, `avocado-abox.ttl` and `avocado-closure.ttl` (details below) |
| `sdt_api.py`, `web/sdt.js` | the **SDT tab**: the twin's levels (register status mix, which module holds each level); the scene-graph template as a hybrid automaton (198 configurations collapsed into 24 preparation modes, 45 transitions with their kind, guard = bond capacities, resets = L3 branches; click a mode to draw a configuration with `state(C)`, a transition to play a change with `animate(T)`); the material laws and seed release in the strength and the energy view, with what-if sliders computed live by `food/avocado_materials.py` (`GET /api/sdt/{layers,automaton,laws}`, `POST /api/sdt/laws {consts, limit}`; recorded copies `build/web/sdt_*.json`, written with `changes.json` by `build_kb.py`). Open directly: `?tab=sdt&sdt=automaton` |
| `change_kb.py` | the structural changes: configurations, configured pieces, bonds, changes, derivations (from the scene-graph template's `changes.json`), their closure, and `build/web/changes.json` for the page |
| `prep_kb.py` | the preparation's part of the module (classes, properties, individuals, closure), added by `build_kb.py`; new names only |
| `queries.json` | 41 competency questions in 13 chapters: KnowRob query with visualization goals, independent SPARQL gold, answer phrasing (`say`), units |
| `run_queries.py` | answers every question with krrood; the decided world must equal the gold; a negation decided by the closure must stay undetermined in the open world, one marked `disjointness` must be decided there; writes `build/answers.json` (exit 1 on a difference) |
| `avokb.py` | the engine wrapper: krrood `OntologyKnowledgeBase` + `KnowRobQueryEngine` with the declared closure, the visualization goals, the meshes that show an individual (shared with the CRAMERA plugin) |
| `explorer_kb.py` | `ExplorerKB`: `avokb.AvocadoKB` with views that also show the pieces (what avokb shows stays as it is: a test checks it); used by `run_queries.py`, `server.py` and the tests |
| `export_meshes.py` | the 3D parts from `Avocado(seed=4)` at browser resolution in three states, and `parts.json`; `--pieces` only the board of pieces from `cram/meshes/avocado_4` (PC-only source; about 7.6 MB, decimated to half with `fast_simplification`) |
| `server.py` | the page, the meshes, `GET api/status`, `api/questions`, `api/answers`, `POST api/ask {query}` |
| `web/` | `explorer.html/.css/.js`; three.js r128 vendored (MIT, from the nacelle explorer) |
| `export_static.py` | the static copy (all chapters, the board when exported; about 28 MB) |
| `tests/test_explorer.py` | 13 tests, listed below |
| `layout_kb.py` | the scene-arrangement knowledge base: `data/layout_facts.json` (and the capability maps in `data/capability/`) as an A-box over the CRAM L2 module `scene-arrangement` (exported under `avo:`), the module's defined classes in krrood's form, the declared closure; writes `build/layout-*.ttl` |
| `layout_queries.json` | 27 competency questions about the layouts (KnowRob query, independent SPARQL gold) and 8 pending ones (what they wait for) |
| `run_layout_queries.py` | rebuilds the layout KB, answers every layout question with krrood, checks it against the gold (negations: `closure` undetermined in the open world, `witness` decided there); writes `build/layout_answers.json` |
| `tests/test_layout_kb.py` | 8 tests: golds; the A-box reproduces the facts; unmeasured reach is never unreachable; the closure declares what the A-box holds; vocabulary and definitions equal the module's export; P1–P16 parsed; approach observability (26 / 88 / 64 deg); capability voxels equal the maps |

What `build_kb.py` puts into the knowledge base:

| Part | What | Source |
|---|---|---|
| T-box | 57 classes (incl. 5 instrument classes), 7 defined classes, 37 object properties (with their inverses) | under the DUL upper classes |
| Defined classes | EdiblePart, SeedTissue, SkinTissue, RevealedByHalving, WorkedTissue, DamagedTissue, RecoverableFailure | |
| A-box | the 30 part nodes with masses, visibility and USD paths; the nesting of the tissue shells | `Avocado.parts()` and `instance.json`; the nesting is read from the shell construction |
| A-box | 6 preparation steps: what each acts on and stops on, what it measures, and the hidden property each measurement informs | |
| A-box | 15 outcomes: what each damages or leaves tissue on, what makes it likely, what repairs it | |
| A-box | ripening and browning | |
| A-box | 5 instruments (knife, spoon, board, both grippers) and each step's instruments; each part's and instrument's body in the CRAMERA kitchen (`sceneBody`) | `cram/avocado_kitchen.py`, `cram/avocado_world.py` |
| A-box | 48 register entries with status and source, and the instance's 22 drawn values | |

What `prep_kb.py` adds (all names new; `ScenarioScene`, `Utterance`, `RouteDecision`, `Commitment`, `ExperienceRecord`
are left to the live A-box, `live_kb.py`, so its scenes and these findings never mix):

| Part | What | Source |
|---|---|---|
| T-box | 37 classes: the steps `QuarterCut`, `LiftQuarter`, `SliceInSkin`, `PeelSkin`; `PreparationRoute`, `RouteStep`, `PreparationState`, `StepReplacement`; `Piece` (`WholePiece`, `Half`, `Quarter`, `PeeledQuarter`, `Slice`, `LooseSeed`), `PieceTissue`; `EndEffector` (`ForceProbe`, `ParallelGripperModule`, `FinRayGripper`, `DexterousHand`, `ToolChanger`, `PR2Gripper`, `ThumbAnchor`), `RobotDesign`; `EndEffectorParameter`, `ProcessLawParameter` (both register entries), `SourceCandidate`; `RipenessStage`, `BruiseLimit`; `Verdict`, `SceneFinding`, `Simplification`; `DesignBenchmark`, `SceneScore`, `RouteTally`, `DecisionMiss`. 48 object properties (19 with an inverse), 37 data properties | under DUL; `Piece`, `PieceTissue`, `AnatomicalEntity`, `Instrument` disjoint |
| A-box | 4 new steps with what they act on, measure and use; 16 outcomes (what they damage or leave, what favours them, the law constants that decide them, the pieces they leave) | `food/avocado_vignette.py` |
| A-box | 5 routes (halve, quarter, recover by slicing, recover by quartering, decline) as numbered route steps with the outcome taken and the state left; 12 states with their pieces; 4 step replacements with their reason | `cram/avocado_vignette_run.py` |
| A-box | 23 pieces with 109 tissue bodies (mesh key, kitchen body name), what each was cut from, what each still contains | `cram/meshes/avocado_4/manifest.json` |
| A-box | 23 law constants (`VIGNETTE_PARAMS`: value, unit, DERIVED / ILLUSTRATIVE, the part and step) | `food/avocado_vignette.py` |
| A-box | 8 end effectors, 4 designs with their roles (squeeze, hold, twist, knife, spoon), 31 parameters (`END_EFFECTOR`: value, unit, status, source key), 41 mined sources with citation and review | `food/end_effector.py`, `knowledge/mined/` |
| A-box | 28 bruise limits: each instrument's bruise force at stages 2–5, computed at build time with `bruise_force` (DERIVED) | `food/end_effector.py` |
| A-box | 10 scene findings (best verdict over the 12 GARMI runs, runs at best) with 11 simplifications (a run's note split from the ones it repeats; "declined" and "not needed" are not simplifications) | `data/vignette_verdicts.json` |
| A-box | 3 design benchmarks (SIMULATION): scene pass rates, route tallies, bruised fruits, belief width; and their misses, grouped by what went wrong, each with the model constants it depends on (DERIVED from the records with `cram/vignette_bench.py score_fruit`) | `data/benchmark/` |
| Closure | each step's routes; the new steps' parts, outcomes and instruments; the new outcomes' repairs; each piece's tissues; each scene's best verdict | |

The tests:
- the golds;
- the knowledge base's parts equal the twin's part graph and masses;
- meshes and parts map both ways (with the pieces' meshes);
- the stated nesting holds in the geometry (convex-hull containment);
- the visualization goals;
- the kitchen body patterns exist in the recordings (the pieces' peeled quarters in the vignette recordings);
- the canonical (kql) form of every question answers the same;
- the pieces' meshes and the knowledge base's piece tissues map both ways;
- the board only moves and turns the pieces (rotation about the vertical, standing on the board);
- the bruise limits equal `food/end_effector.py` `bruise_force` at their stage;
- the scoreboard's pass rates follow from the held-out records, and the misses count exactly the failed fruits;
- the preparation's names reuse none of `build_kb.py`'s;
- the explorer's views leave every old question's view unchanged.

```bash
~/.virtualenvs/cramera-assist/bin/python -m pytest -q -p no:launch_testing -p no:launch_ros avocado_explorer/tests
```

## Results (2026-11-29, the preparation)

- 41/41 answers equal their SPARQL gold. New negations: A25 (steps of the halving route the quartering route leaves
  out), A28 (what peeling takes off a quarter) and A37 (simplifications of the scenes not fully shown) are undetermined
  in the open world and decided by the closure; A30 (pieces besides the loose seed that carry seed coat) is decided in
  the open world by the disjointness of the piece classes. A33 and A39–A40 compare variables or constants.
- The new steps change four old answers, by addition only: A13 (8 more measurements), A16 (4 more failures that harm
  the flesh), A17 (partly_quartered and peel_torn can be repaired), A21 (the spoon also finishes the peel).
- The knowledge base: 124 classes, about 5150 A-box triples, 283 closure axioms; it loads in about 4 s.
- Found on the way: the slices were first typed `Half` (a name pattern matched `half_a_slice_1`); the free query
  "slices cut from half_b" found nothing, and the class order is fixed. Labels were placed with the camera's previous
  matrices when the controls' change event came before the frame's render (off-screen in headless runs, one frame
  stale in a browser); `placeLabels` now updates the camera first.
- What the knowledge base says about the hands (A41, DERIVED): over 30 held-out fruits their belief's mean after the
  squeeze stayed within 3.70–3.95 while the true stage at the exam ran 1.15–4.15. They quartered all 30: 12 fruits the
  decision rule on the true fruit would halve and 4 it would decline (1 of the 16 within 0.1 of the margin), and missed
  "softer than any handled" on 9. These decisions depend on the hand's squeeze error model: `hand_force_sd_N`
  (ILLUSTRATIVE: no force sensor) and `hand_position_sd_mm` (SOURCED). That the narrow belief causes the misses is our
  reading of the records, not a tested claim; a run with a sensing hand would test it.

## Results (2026-11-28)

- 22/22 answers equal their SPARQL gold (A20–A22, the kitchen's instruments, added with the CRAMERA pane). A18 (parts no step touches) is undetermined in the open world and decided
  under the closure: 17 parts. A8 is a negation decided in the open world by disjointness.
- The knowledge base loads in about 3 s: 64 classes, 1152 A-box triples, 189 closure axioms.
- The geometry test found two errors in the first hand-written nesting, both fixed:
  - the vascular strands are not inside the inner flesh band: they run from the stem end through every band;
  - the embryonic axis lies between the cotyledons, not inside one of them.

## krrood issues found here (assist stack, CRAM `assist-labs` 0c462e6b73)

1. **Inverses of properties without asserted values are not inferred** (`owl:inverseOf` listed as unmapped: "the
   inverse property has no field on this property's range class"). The generator asserts both directions.
2. **A union domain or range types an individual as every member (soundness).** With `hasPart` domain
   `Avocado ⊔ FruitPart`, the fruit became a `FruitPart`. The entailment is only membership in the union. The module
   now uses a common superclass `AnatomicalEntity`, with Fruit and FruitPart disjoint.
3. **Only intersections become defined-class rules.** `≡ ∃revealedBy.TwistApart` alone, or a top-level union, gets
   no rule and no members. The definitions are written as `FruitPart ⊓ …`.
4. **An anonymous variable as a property value drops the condition (soundness).**
   `entity(P, [a, 'FruitPart', ['viewKey', _K]])` returns every FruitPart, including parts without a viewKey. With a
   named `K` it is correct. Inside `not(...)` the anonymous variable works. A18 uses a named variable.

## Scene arrangement (2026-11-29)

The layouts of the avocado preparation and the principles for designing them, as knowledge the robot and we can query.
The ontology is the CRAM L2 module `scene-arrangement`
(`~/ResearchSpace/foundation/okf/cram/L2-conceptual-framework/ontology/scene-arrangement-dl.md`, `make scene-arrangement`
there: HermiT, definitions, example A-box, theorems, its own competency questions). `layout_kb.py` turns the stage-1
facts (`cram/layout_facts.py` → `data/layout_facts.json`: 3 variants × 3 GARMI designs) into an A-box over it; the KB
never recomputes geometry the facts give (approach observability is DERIVED from the facts' positions; the capability
maps' voxels are looked up).

```bash
~/.virtualenvs/cramera-assist/bin/python avocado_explorer/run_layout_queries.py      # 27/27 agree with the gold
```

- **Measured quantities carry their result and evidence status;** "not measured" is a result of its own, so the left
  arm's reach is *unknown*, never *unreachable* (module theorem T1; L06, L07).
- **The heuristics P1–P16 are hypotheses** (`PlacementHeuristic ⊑ Hypothesis`, disjoint from `HardConstraint`), each
  with the objectives it serves, the hard constraints it secures and the measures that assess it (our reading,
  `HEURISTIC_MAP`); an ablation tests one (L09, L19, L20).
- **Admissibility** follows from the four hard constraints, assessed per layout (violated: a witness; undecided: an
  unmeasured witness). Today no layout is admissible (L03): every layout has the plate out of the right arm's reach,
  the left arm is unmeasured and no episode has been run (L04, L05).

What the questions found:
- the plate is out of reach in all 9 layouts and is a hand-crossing placement (right hand, left staging zone) in all 9
  (L02, L17): the template itself breaks P6 where reach fails;
- CT1-noP11 differs from CT1 in no stage-1 hard constraint: only `UndersizedBoard` holds (L12); P11's effect can only
  show in episodes. CT1-noP12 changes nothing for the hands design (no stations);
- CT1-noP12 adds occlusion (the gripper slot hides the knife and its holder, L08, L10), interpenetration at rest (the
  slots overlap the knife holder by 3 cm, L13), height-order violations (L18) and puts the probe slot out of reach (L11);
- the start posture at 0.90 m / lift MID violates the counter margin (REPORTED, workbench P13), so every right-arm
  reach reading is suspect (L22, L23);
- from above, the only measured approach, is poorly observable for most items (the avocado: 26° off the line of sight,
  the hand hides it; L25);
- the perceivability map (lift MID) puts the board's centre, the knife, its holder and the seed corner where no head
  pose sees them (self-occlusion; L26), although the facts' sight lines, which test occlusion by items only, call them
  visible; by the right arm's capability map the plate's place is poorly reachable (index 0.12, L27).

## Limits

- The questions and their golds are ours, written separately but by the same author.
- The relations of the steps (acts on, stops on, measures, reveals) and of the outcomes are a hand-written table in
  `build_kb.py` and `prep_kb.py`. It is read from the twin's mechanics and schema, not computed from simulation runs.
  So are the routes, the states' pieces, the step replacements and their reasons, and which steps each design role
  does (`ROLE_STEPS`).
- The pieces come from the kitchen's meshes of the lab's instance (stage 2.96, its own cut plane); they are not
  re-cut per route or per fruit. Peeled slices have no meshes: the slicing route's last state shows the slices in
  their skin (its comment says so). The kitchen's whole fruit is coarser than the part graph.
- The board of pieces needs `cram/meshes/avocado_4` (PC-only); without it the knowledge base has no pieces, the
  piece questions answer nothing and the board button is hidden. `run.sh` exports the part meshes only when
  `parts.json` is missing; after that, `export_meshes.py --pieces` adds the board.
- The knowledge base describes one twin instance; a live belief (the robot's posterior during a lab run) is not
  linked yet.
- The skin layers are 15 µm to 1.4 mm thick: true to the model, but too thin to tell apart in the 3D view except in
  the quarter cut close up.
