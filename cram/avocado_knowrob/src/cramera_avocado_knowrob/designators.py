"""
The action designators of the avocado lab, for the designator pane: one per command the lab performs, written in the
entity syntax of the KnowRob pane (an action is an entity: [an, action, [type, ...], [role, filler] ...]), with
- the task model of food/avocado_tasks.py (goal, parameters with ranges and sources, motion phases, preconditions,
  effects, failures with cue and recovery) where one exists, else the lab's own description;
- the roles and their fillers: the knowledge base's instruments of the step (avo:usesInstrument) and the lab's arm
  assignment (cram/avocado_kitchen.py), each with the body patterns that show it in the kitchen scene;
- the knowledge base's step individual, so that the pane can ask KnowRob about it;
- the live lab's state (availability with the reason, running step, the run's log and execution monitoring), read
  through the lab page's API (cram/avocado_lab.py ControlPage on AVOCADO_PANEL_PORT), and Perform sent to it.
"""
from __future__ import annotations

import json
import os
import urllib.request

# lab command -> (designator type, knowledge-base step, task model name, roles)
# roles: (role, filler text, KB individual or None, body patterns when no KB individual)
ROBOT = os.environ.get("AVOCADO_ROBOT", "pr2")
_GARMI = ROBOT != "pr2"
ROBOT_FILLER = (f"GARMI ({ROBOT})" if _GARMI else "the PR2",
                ["garmi*/base_link", "garmi*/lift*"] if _GARMI else ["pr2/torso_lift_link", "pr2/base_link"])
HEAD = ["garmi*/head*"] if _GARMI else ["pr2/head_*"]
DESIGNATORS = [
    ("detect", "DetectingAvocado", None, None,
     [("robot", ROBOT_FILLER[0], None, ROBOT_FILLER[1]),
      ("object", "an avocado", "fruit", None),
      ("sensor", "the head camera", None, HEAD),
      ("location", "the cutting board", "cutting_board", None)]),
    ("squeeze", "SqueezeTest", "squeeze_test", None,
     [("object", "the avocado", "fruit", None),
      ("arm", "left", "left_gripper", None),
      ("measures", "stiffness", None, [])]),
    ("wait", "Waiting", None, None,
     [("object", "the avocado", "fruit", None),
      ("location", "the counter", None, ["cutting_board"]),
      ("duration", "48 h", None, [])]),
    ("cut", "CutRoundSeed", "cut_round_seed", "CutRoundSeed",
     [("object", "the avocado", "fruit", None),
      ("tool", "the knife", "knife", None),
      ("arm", "right (knife)", "right_gripper", None),
      ("holding-arm", "left", "left_gripper", None),
      ("location", "the cutting board", "cutting_board", None)]),
    ("twist", "TwistApart", "twist_apart", "TwistApart",
     [("object", "the scored avocado", "fruit", None),
      ("arm", "right (upper half)", "right_gripper", None),
      ("holding-arm", "left (lower half)", "left_gripper", None)]),
    ("spoon", "RemoveSeed", "remove_seed", "RemoveSeed",
     [("object", "the half with the seed", "seed", None),
      ("tool", "the spoon", "spoon", None),
      ("arm", "right", "right_gripper", None),
      ("location", "the cutting board", "cutting_board", None)]),
    # the scenario's steps (cram/avocado_vignette_run.py; process laws food/avocado_vignette.py, ILLUSTRATIVE): performed
    # inside the scenario, not from the pane (no lab command of their own yet; plan W2)
    ("quarter", "QuarterRoundSeed", None, None,
     [("object", "the scored avocado", "fruit", None),
      ("tool", "the knife", "knife", None),
      ("arm", "right (knife)", "right_gripper", None),
      ("holding-arm", "left", "left_gripper", None)]),
    ("lift_quarter", "LiftQuarter", None, None,
     [("object", "a quarter", "fruit", None),
      ("arm", "right", "right_gripper", None),
      ("holding-arm", "left (the rest on the seed)", "left_gripper", None)]),
    ("slice", "SlicePiece", None, None,
     [("object", "a (torn) half", "fruit", None),
      ("tool", "the knife", "knife", None),
      ("arm", "right (knife)", "right_gripper", None),
      ("count", "4 slices", None, [])]),
    ("peel", "PeelSkin", None, None,
     [("object", "a quarter or a slice", "fruit", None),
      ("tool", "the spoon (when flesh comes away)", "spoon", None),
      ("arm", "right", "right_gripper", None),
      ("monitors", "flesh on the skin, per segment", None, [])]),
]
QUARTER = {"goal": "the fruit cut into quarters round the seed: a second cut perpendicular to the first",
           "steps": ["hold the fruit", "turn it a quarter", "cut round the seed to the stone", "lay the knife down"],
           "pre": ["the fruit is scored once (CutRoundSeed)"], "effects": ["quartered: four pieces, the seed inside"],
           "failures": {"partly_quartered": ("the blade stalls (force limit)", "cut again")},
           "model": "food/avocado_vignette.py quarter_cut (cut_round_seed on the turned plane)", "sources": []}
LIFT = {"goal": "a quarter lifted off the seed with a quarter of the twist's torque",
        "steps": ["grip the quarter", "roll it off the seed from its free edge", "put it on the board"],
        "pre": ["the fruit is quartered"], "effects": ["one quarter free; the seed stays on the last quarters"],
        "failures": {"torn": ("flesh stays on the seed", "carry on; less flesh"),
                     "stuck": ("the grip slips (torque cap)", "cut the bridge again")},
        "model": "food/avocado_vignette.py pull_quarter (ILLUSTRATIVE peel-front factor 0.5)", "sources": []}
SLICE = {"goal": "a half cut into four lengthwise slices, skin on",
         "steps": ["hold the half", "stroke the knife through", "repeat per slice"],
         "pre": ["the halves are apart (clean or torn)"], "effects": ["slices"],
         "failures": {"mashed": ("too soft for clean slices", "serve as mash")},
         "model": "food/avocado_vignette.py slice_piece (ILLUSTRATIVE mash law)", "sources": []}
PEEL = {"goal": "the skin off a piece from the stem end without taking flesh",
        "steps": ["lift the skin at the stem end", "peel segment by segment", "on flesh coming away: lower the angle",
                  "again: finish with the spoon"],
        "pre": ["the piece is a quarter or a slice"], "effects": ["peeled piece"],
        "failures": {"torn": ("flesh on the skin", "lower the angle, then the spoon (feedback)"),
                     "skin_left": ("the strip breaks (unripe)", "peel the patch")},
        "model": "food/avocado_vignette.py peel_skin (ILLUSTRATIVE laws)", "sources": []}
SQUEEZE = {"goal": "a stiffness reading under a bruise-safe force: the belief over the ripeness stage narrows",
           "params": {"F_N": (3, None, "the strongest force that will not bruise it under the belief (0.6 x bruise force)")},
           "steps": ["open the left gripper beside the fruit", "close to contact", "press to the force", "read the "
                     "displacement", "release"],
           "pre": ["the avocado is detected", "the fruit lies on the board"], "effects": ["belief: ripeness narrowed"],
           "failures": {"bruised": ("too much force (visible after ~24 h)", "none: prevented by the force bound")},
           "model": "Isaac FEM squeeze table (test_reports/avocado_squeeze.json)", "sources": ["avo_au_stages", "hia2018"]}
DETECT = {"goal": "the avocado is detected: its SDT node is attached (belief from a photo and a weighing)",
          "steps": ["park the arms", "raise the torso", "drive to the counter", "look at the board", "detect"],
          "pre": ["the robot is in the kitchen"], "effects": ["the avocado's SDT node exists (belief over its hidden state)"]}
WAIT = {"goal": "the avocado ripens for 48 h; the belief predicts it at each particle's own rate",
        "steps": ["leave the fruit on the counter", "predict the belief forward"], "pre": ["the avocado is detected"],
        "effects": ["belief: ripeness advanced"], "model": "food/avocado_lifetime.py", "sources": ["ashton2006"]}


def entity_text(dtype: str, roles) -> str:
    """the designator in the KnowRob entity syntax, one role per line"""
    lines = [f"[an, action, [type, '{dtype}']"]
    for role, filler, iri, _ in roles:
        if iri:
            lines.append(f"  ['{role}', 'inst:{iri}']")
        else:
            lines.append(f"  ['{role}', '{filler}']")
    return ",\n".join(lines) + "]"


class Designators:
    def __init__(self, views, prefixes):
        self.views, self.inst = views, prefixes["inst"]
        self.lab = f"http://127.0.0.1:{os.environ.get('AVOCADO_PANEL_PORT', '8773')}"

    def library(self) -> list[dict]:
        try:
            from food.avocado_tasks import TASKS
        except Exception:  # noqa: BLE001 - no twin on the path: the lab's own descriptions only
            TASKS = {}
        out = []
        for name, dtype, step, task, roles in DESIGNATORS:
            model = TASKS.get(task) if task else {"squeeze": SQUEEZE, "detect": DETECT, "wait": WAIT, "quarter": QUARTER,
                                                  "lift_quarter": LIFT, "slice": SLICE, "peel": PEEL}.get(name, {})
            rr = []
            for role, filler, iri, pats in roles:
                bodies = self.views.scene_bodies(self.inst + iri) if iri else (pats or [])
                rr.append(dict(role=role, filler=filler, iri=iri, bodies=bodies))
            params = [dict(name=k, value=v[0] if v[1] is None else f"{v[0]} .. {v[1]}", note=v[2])
                      for k, v in (model.get("params") or {}).items()]
            failures = [dict(name=k, cue=v[0], recovery=v[1]) for k, v in (model.get("failures") or {}).items()]
            queries = []
            if step:
                s = f"'inst:{step}'"
                queries = [
                    ("Which parts does it act on?", f"entity(P, [['isActedOnBy', {s}]]), show(P)"),
                    ("Which tools and grippers?", f"entity({s}, [['usesInstrument', T]]), show(T), label(T, T)"),
                    ("What does it measure, about which part?",
                     f"entity({s}, [['measures', M]]), entity(M, [['informsAbout', H]]), entity(H, [['isPropertyOf', P]]), show(P), label(P, H)"),
                    ("What can go wrong, and what makes it likely?",
                     f"entity(O, [a, 'FailureOutcome', ['isOutcomeOf', {s}], ['isFavouredBy', H]]), entity(H, [['isPropertyOf', P]]), show(P, red), label(P, O)"),
                    ("Which tissue can it harm?",
                     f"entity(O, [a, 'FailureOutcome', ['isOutcomeOf', {s}], ['damages', P]]), show(P, red), label(P, O)"),
                    ("Which failures can be repaired?",
                     f"entity(O, [a, 'RecoverableFailure', ['isOutcomeOf', {s}], ['isRecoveredBy', R]])"),
                ]
            import avokb
            text = avokb.formatted(f"entity(A, {entity_text(dtype, roles)})")
            queries = [(t, avokb.formatted(q)) for t, q in queries]
            out.append(dict(name=name, type=dtype, step=step, text=text, roles=rr,
                            goal=model.get("goal", ""), pre=model.get("pre", []), effects=model.get("effects", []),
                            phases=model.get("steps", []), params=params, failures=failures,
                            model=model.get("model", ""), sources=model.get("sources", []),
                            queries=[dict(text=t, query=q) for t, q in queries]))
        return out

    def state(self) -> dict:
        """the live lab's state (availability, running step, log, monitoring); live: False when no lab answers"""
        try:
            with urllib.request.urlopen(self.lab + "/api/state", timeout=2) as r:
                s = json.loads(r.read())
        except Exception as e:  # noqa: BLE001 - no live lab (a recording is shown)
            return dict(live=False, reason=str(e), lab=self.lab)
        avail = {c["name"]: c["available"] for c in s.get("commands", [])}
        return dict(live=True, lab=self.lab, available=avail, busy=s.get("busy"), queued=s.get("queued"),
                    log=s.get("log", [])[:30], monitoring=s.get("monitoring", []))

    def perform(self, name: str) -> dict:
        if name not in {d[0] for d in DESIGNATORS}:
            return dict(ok=False, message=f"unknown designator {name!r}")
        req = urllib.request.Request(self.lab + "/api/do", data=json.dumps({"name": name}).encode(),
                                     headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=5) as r:
                return json.loads(r.read())
        except Exception as e:  # noqa: BLE001 - reported in the pane
            return dict(ok=False, message=f"the lab does not answer ({self.lab}): {e}")
