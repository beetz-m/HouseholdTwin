# avocado-knowrob: the KnowRob pane of the avocado lab's CRAMERA scenes

A cramera plugin. It adds an **Avocado KnowRob** tab to the CRAMERA scene page, the default tab on scenes with
avocado bodies (the live lab run and its recordings). In that tab:

- **Queries:** a KnowRob 3 entity query (euROBIN D6.2 syntax with the sugars) is answered over the avocado knowledge
  base of `avocado_explorer/` by krrood, in two worlds:
  - **open:** a missing fact proves nothing;
  - **declared closure:** the part graph and the steps' parts, instruments and outcomes are declared complete.
- **Competency questions:** the 22 questions of `avocado_explorer/queries.json`, by chapter, each with its recorded
  check against the SPARQL gold.
- **Visualization goals:** they act on the kitchen scene's own bodies, for every decided row:
  - `show(X)`: each target in its own colour, named under the query;
  - `show(X, red|amber|green|blue|grey)`;
  - `focus(X)`: the camera moves onto X;
  - `label(X, Text)`: a screen-sized label; labels on one body are joined.

  X maps to bodies through `avo:sceneBody` in the knowledge base (glob patterns over free-object and link names):
  - a part shows as its tissue body (`avocado_*skin`, `avocado_*flesh_outer`, …, `avocado_seed_*`);
  - a step as the parts it acts on plus the instruments it uses (`big-knife.stl`, `spoon.stl`, `cutting_board`,
    `pr2/l_gripper_*`, `pr2/r_gripper_*`);
  - an outcome as the parts it damages.

  Only bodies present in the shown frame are used; the recorder parks absent pieces at z = -50.

The plugin also moves CRAMERA's **Layers** menu out of the 3D view, at the user's request of 2026-11-28. The overlay
at the top left is hidden, and a "☰ Layers" button in the playback footer (next to Play / Record video / Save this run)
opens it as a pop-up. It closes with Escape or a click elsewhere. Because this is done in the plugin, the cramera
checkout stays unchanged, but it applies to every scene of a viewer that has the plugin installed.

## Install and run

`cram/avocado_lab.sh` installs the plugin into the lab's environment once
(`pip install -e cram/avocado_knowrob --no-deps`) and prints the address:

```
http://127.0.0.1:8714/?live=http://127.0.0.1:8772      the live lab run
http://127.0.0.1:8714/?scene=avocado_halve_pit         the recorded run
```

A viewer that was already running when the plugin was installed must be restarted.

The knowledge base loads in under a second. When its Turtle is missing, the plugin first builds it with
`avocado_explorer/build_kb.py`. Set `AVOCADO_EXPLORER_DIR` if `avocado_explorer/` is not at `../../` of this package.

## Routes (below `/api/plugins/avocado-knowrob/`)

| Route | What |
|---|---|
| `GET status` | the knowledge base: loading, ready or failed |
| `GET questions` | the competency questions by chapter, with their recorded checks |
| `POST ask {query}` | both worlds, and the view commands with each target's body patterns (`avokb.AvocadoKB.ask(scene=True)`) |

Tests: `avocado_explorer/tests` (`test_scene_bodies_exist_in_the_kitchen`: every body pattern matches a body of the
recorded kitchen). The pane itself was checked in headless Chrome on the recording and on the live run.

## Limits

- The kitchen's avocado is coarser than the part graph: one body per tissue group and piece. All five skin layers
  show as the skin, and the seed's inner parts as the seed body.
- The knowledge base is the twin instance's static knowledge. It does not yet read the run's state, such as which
  piece holds the seed now, or the robot's belief.
