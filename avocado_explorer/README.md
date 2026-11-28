# Avocado explorer

The avocado counterpart of the nacelle explorer (`~/WORK/cramera-wind-transport/nacelle_explorer`). It explains what a
Hass avocado is made of and how it behaves when a robot prepares it. Every fact on the page is the answer to a
KnowRob entity query over an OWL knowledge base, and a query's visualization goals light up the parts in 3D.

The 3D part graph is the twin instance `avocado_4`. The geometry and masses come from `food/avocado.py`.

The knowledge base is the avocado OWL module. It is generated from three of the twin's sources:
- the part graph;
- the parameter register (`food/params.py`);
- the preparation steps and their mechanics (`food/schema.py`, `food/avocado_process.py`).

krrood (the assist stack) reasons over it in two worlds:
- **open:** a missing fact proves nothing;
- **declared closure:** the part graph and the steps' relations are declared complete.

> Research twin from public sources. Many parameters are ILLUSTRATIVE (the register says which). The preparation
> steps and their outcomes are the twin's simulation, not measurements on real fruit.

## Run

```bash
cd ~/Documents/HouseholdTwin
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
  - **Twisted apart:** the flesh cut lengthwise; the seed, with its coat and embryo, stays whole in one half.

  **Peel** removes the tissue layers from the outside in. You can also turn on a see-through skin. Hover a part to
  see its name; click it to select it.
- **Explain.** Eight chapters:
  1. what it is made of;
  2. the skin;
  3. flesh and seed;
  4. ripening and browning;
  5. how the robot halves and pits it;
  6. in the kitchen (tools and grippers);
  7. what can go wrong;
  8. what the numbers rest on.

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

  X can be a part, or something linked to parts. A step shows the parts it acts on, an outcome the parts it damages
  or leaves tissue on, a hidden property its part, a register entry the part it describes. A group without its own
  mesh shows its parts' meshes.

  Deep links: `?ch=skin`, `?ch=prepare&q=A13`, `?tab=knowrob&q=A18`.

## In CRAMERA

The same knowledge base and questions are a KnowRob pane in CRAMERA's scene page for the live lab run and its
recordings, with the answers shown on the kitchen's bodies: `cram/avocado_knowrob/` (README there).

## Files

| File | What |
|---|---|
| `build_kb.py` | writes `build/avocado-tbox.ttl`, `avocado-abox.ttl` and `avocado-closure.ttl` (details below) |
| `queries.json` | 22 competency questions in 8 chapters: KnowRob query with visualization goals, independent SPARQL gold, answer phrasing (`say`), units |
| `run_queries.py` | answers every question with krrood; the decided world must equal the gold; a negation decided by the closure must stay undetermined in the open world; writes `build/answers.json` (exit 1 on a difference) |
| `avokb.py` | the engine wrapper: krrood `OntologyKnowledgeBase` + `KnowRobQueryEngine` with the declared closure, the visualization goals, the meshes that show an individual |
| `export_meshes.py` | the 3D parts from `Avocado(seed=4)` at browser resolution in three states, and `parts.json` |
| `server.py` | the page, the meshes, `GET api/status`, `api/questions`, `api/answers`, `POST api/ask {query}` |
| `web/` | `explorer.html/.css/.js`; three.js r128 vendored (MIT, from the nacelle explorer) |
| `export_static.py` | the static copy |
| `tests/test_explorer.py` | 5 tests, listed below |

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

The tests:
- the golds;
- the knowledge base's parts equal the twin's part graph and masses;
- meshes and parts map both ways;
- the stated nesting holds in the geometry (convex-hull containment);
- the visualization goals.

```bash
~/.virtualenvs/cramera-assist/bin/python -m pytest -q -p no:launch_testing -p no:launch_ros avocado_explorer/tests
```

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

## Limits

- The questions and their golds are ours, written separately but by the same author.
- The relations of the steps (acts on, stops on, measures, reveals) and of the outcomes are a hand-written table in
  `build_kb.py`. It is read from the twin's mechanics and schema, not computed from simulation runs.
- The knowledge base describes one twin instance; a live belief (the robot's posterior during a lab run) is not
  linked yet.
- The skin layers are 15 µm to 1.4 mm thick: true to the model, but too thin to tell apart in the 3D view except in
  the quarter cut close up.
