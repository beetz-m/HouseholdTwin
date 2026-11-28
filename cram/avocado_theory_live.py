"""The avocado microtheory's axioms, audited live on the lab's executed steps (the Theory tab in CRAMERA).

The axioms are theory/axioms.py AXIOMS (interval logic: precondition, guarded branches with added and removed
relations, the frame rule that nothing else changes). The abstraction alpha maps the kitchen's simulated state to the
axioms' relations, the same vocabulary as theory/avocado_bws.Plant.facts. Every executed action step (squeeze, wait or
storage time, cut, twist, seed removal, seed-coat peeling, also the steps a mission runs) is wrapped: alpha before,
alpha after, then the refinement premises are checked as in theory.axioms.audit_trace:
  (i)   the precondition held before;
  (ii)  the observed change is one of the axiom's branches (exactly its added and removed relations);
  (iii) where the guard is deterministic in the hidden parameters (the squeeze's bruise guard), the branch taken is the
        one the guard selects;
  (iv)  nothing outside the branch changed (frame): implied by (ii), since alpha covers every relation.
The audit reads the simulated truth (the kitchen's hidden avocado), not the robot's belief: it checks that the
process model the robot acts in is a model of the axioms, step by step. The stored audit (theory/results/
axiom_audit.json: 1350 episodes) is served next to it, with its counterexamples: pairs of steps with the same
relations and action but different outcomes, where the hidden attributes decide.
"""
from __future__ import annotations

import functools
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from theory.axioms import AXIOMS  # noqa: E402
from theory.avocado_bws import READY_STAGE  # noqa: E402

PRE_TEXT = {
    "Squeeze": "holds(Whole(Avocado), i)",
    "Wait": "true",
    "CutRoundSeed": "holds(Whole(Avocado), i)",
    "TwistApart": "holds(Scored(Avocado), i) or holds(PartlyScored(Avocado), i)",
    "RemoveSeed": "holds(Apart(HalfA,HalfB), i) and holds(SeedIn(HalfA), i)",
    "PeelSeedCoat": "holds(TestaIn(Cavity), i)",
}
GUARD_TEXT = {
    "Squeeze": "bruise iff F > F_bruise(stage) = bruise_force_ratio x penetrometer_N(stage)",
    "TwistApart": "clean w.p. p_clean(stage); stuck if seed bridges + adhesion exceed the torque limit; Bruised iff a grip force > the instrument's bruise force (end-effector term)",
    "RemoveSeed": "TestaIn(Cavity) iff the seed coat adheres to the flesh; UnsafeToolUse iff method = knife strike",
    "CutRoundSeed": "Scored iff the blade's force suffices all round",
}
DESIGNATOR = {"Squeeze": "SqueezeTest", "Wait": "Waiting", "CutRoundSeed": "CutRoundSeed", "TwistApart": "TwistApart",
              "RemoveSeed": "RemoveSeed", "PeelSeedCoat": "PeelSeedCoat"}
WRAPPED = {"do_squeeze": "Squeeze", "advance_time": "Wait", "do_cut": "CutRoundSeed", "do_twist": "TwistApart",
           "do_spoon": "RemoveSeed", "do_peel_coat": "PeelSeedCoat"}
STORED = ROOT / "theory/results/axiom_audit.json"


def facts(k):
    """alpha: the kitchen's simulated state as the axioms' relations."""
    S = {"OnBoard(Avocado)"}
    integ = k.integrity()
    if integ in ("whole", "scored", "partly_scored"):
        S |= {"Whole(Avocado)", "SeedIn(Avocado)"}
        if integ == "scored":
            S.add("Scored(Avocado)")
        if integ == "partly_scored":
            S.add("PartlyScored(Avocado)")
    else:                                              # halved, halved_torn
        S.add("Apart(HalfA,HalfB)")
        if integ == "halved_torn":
            S |= {"TornFlesh(HalfB)", "FleshOnSeed(Seed)"}
        seed = k.node.seed if k.node is not None else "in"
        S.add("SeedOut(HalfA)" if seed == "out" else "SeedIn(HalfA)")
        if seed == "out" and k.remnant > 0.05:
            S.add("TestaIn(Cavity)")
        if getattr(k, "gouged", False):
            S.add("Gouge(Cavity)")
    S.add("Bruised(Mesocarp)" if k.bruised else "Intact(Mesocarp)")
    c = k.truth_clock
    if c.stage >= READY_STAGE:
        S.add("Ripe(Avocado)")
    if c.days_past_window > 0:
        S.add("Overripe(Avocado)")
    if c.spoiled:
        S.add("Spoiled(Avocado)")
    return S


def bruise_threshold(k):
    """F_bruise of the hidden avocado under the squeezing instrument (as TrueAvocado.squeeze decides it)."""
    node = getattr(k, "node", None)
    return k.truth.bruise_force(getattr(node, "squeeze_instrument", "thumb"))


def check(event, S0, S1, attrs):
    """The refinement premises for one step (as theory.axioms.audit_trace)."""
    ax = AXIOMS[event]
    add, rem = S1 - S0, S0 - S1
    pre_ok = bool(ax["pre"](S0))
    match = [b for b, (A, R) in ax["branches"].items() if add == (A - S0) and rem == (R & S0)]
    guard = None
    if event == "Squeeze" and attrs.get("F") is not None:
        guard = ax["guard"](dict(F=attrs["F"]), dict(bruise_threshold=attrs["F_bruise"]))
    if event == "TwistApart" and "grip_bruise" in attrs:   # the guard decides only the bruise part of the branch
        guard = "grip bruise" if attrs["grip_bruise"] else "no grip bruise"
        guard_ok = any(("+grip bruise" in b) == attrs["grip_bruise"] for b in match)
        match = [b for b in match if ("+grip bruise" in b) == attrs["grip_bruise"]] or match
        return dict(pre_ok=pre_ok, branches=match, guard=guard, guard_ok=guard_ok, frame_ok=bool(match),
                    added=sorted(add), removed=sorted(rem),
                    verdict=("precondition violated" if not pre_ok else "no branch explains the change" if not match
                             else f"the guard selects '{guard}', another branch was taken" if not guard_ok
                             else "holds"))
    guard_ok = guard is None or guard in match
    if not pre_ok:
        verdict = "precondition violated"
    elif not match:
        verdict = "no branch explains the change"
    elif not guard_ok:
        verdict = f"the guard selects '{guard}', another branch was taken"
    else:
        verdict = "holds"
    return dict(pre_ok=pre_ok, branches=match, guard=guard, guard_ok=guard_ok, frame_ok=bool(match),
                added=sorted(add), removed=sorted(rem), verdict=verdict)


class TheoryAudit:
    """Wraps the kitchen's action steps; ``steps`` is the live audit since the last reset."""

    def __init__(self, k):
        self.k, self.steps, self.depth = k, [], 0
        for name, event in WRAPPED.items():
            setattr(k, name, self._wrap(getattr(k, name), event))
        reset = k.do_reset

        @functools.wraps(reset)
        def do_reset(*a, **kw):
            out = reset(*a, **kw)
            self.steps = []
            return out
        k.do_reset = do_reset

    def _wrap(self, fn, event):
        @functools.wraps(fn)
        def step(*a, **kw):
            k = self.k
            if self.depth or k.node is None and event != "Wait":
                return fn(*a, **kw)
            attrs = {}
            if event == "Squeeze":
                F = k.node.squeeze_force()[0]
                attrs = dict(F=F, F_bruise=round(bruise_threshold(k), 2) if F is not None else None)
            if event == "Wait":
                attrs = dict(hours=a[0] if a else kw.get("hours"), storage=(a[1] if len(a) > 1 else
                                                                           kw.get("storage", "counter")))
            S0 = facts(k)
            self.depth += 1
            error = None
            try:
                out = fn(*a, **kw)
            except Exception as e:                          # a failed motion: audit the process change, then re-raise
                error, out = e, f"failed: {type(e).__name__}: {e}"
            finally:
                self.depth -= 1
            S1 = facts(k)
            if event == "TwistApart":                     # the grips' forces against the instruments' bruise forces
                tw = (getattr(k, "ee_terms", {}) or {}).get("twist") or {}
                grips = {r: t for r, t in tw.items() if isinstance(t, dict) and "grip_N" in t}
                attrs = dict(grips={r: (t["instrument"], t["grip_N"]) for r, t in grips.items()},
                             grip_bruise=any(t.get("bruised") for t in grips.values()))
            if event == "Squeeze" and attrs.get("F") is None:
                return out                                  # not squeezed (every force risked a bruise)
            row = dict(n=len(self.steps) + 1, event=event, designator=DESIGNATOR[event], clock_h=round(k.clock_h, 1),
                       attrs=attrs, before=sorted(S0), after=sorted(S1), detail=str(out)[:160], **check(event, S0, S1, attrs))
            if error is not None:
                row["motion_failed"] = True
            self.steps.append(row)
            if error is not None:
                raise error
            return out
        return step

    def theory(self):
        k = self.k
        axioms = [dict(name=n, designator=DESIGNATOR.get(n), pre=PRE_TEXT.get(n, "true"), text=a["text"],
                       guard=GUARD_TEXT.get(n), branches=[dict(name=b, add=sorted(A), rem=sorted(R))
                                                          for b, (A, R) in a["branches"].items()])
                  for n, a in AXIOMS.items() if n != "Photo"]
        stored = None
        if STORED.is_file():
            s = json.loads(STORED.read_text())
            stored = {x: s[x] for x in ("episodes", "steps", "pre_violations", "branch_mismatches", "guard_mismatches",
                                        "frame_violations", "counterexamples", "by_action", "examples")}
        return dict(facts=sorted(facts(k)) if k is not None else [], steps=self.steps, axioms=axioms, stored=stored,
                    held=sum(s["verdict"] == "holds" for s in self.steps), audited=len(self.steps))
