"""SDT core phase 2 exit criterion (docs/SDT_CORE_PLAN.md): a fault seeded in one rule is detected by the checks.

Each fault changes exactly one thing in the template's laws, its action table or its geometry, then the checks of
tools/lineage_eval.py run unchanged:
    A   every reachable state: entities agree with the L3 existence rule (an independent oracle: the chronicle
        evaluator's existing(), not the action table); EC28-EC31 on every transition of the closure
    BC  N simulated episodes with the real laws: EC28-EC31 per division, designator lineage, frame contract
A fault is DETECTED when some check fails more often than on the unfaulted template (the null fault); INERT when
the faulted closure lets the robot do exactly what the baseline does (same pieces, same enabled actions in every
state: a dead write); MISSED otherwise. Faults the structural checks cannot see (a law that returns a wrong but well-formed outcome) are listed as such: they need
the statistical checks (coherence against the belief), not the chronicle checks.

    ~/.virtualenvs/cramera-assist/bin/python tools/fault_injection.py [--episodes 20] [--only F3]
        -> data/lineage/fault_injection.json
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from food import avocado_lineage as LN  # noqa: E402
from food import avocado_sgt as T  # noqa: E402
import lineage_eval as LE  # noqa: E402


@contextlib.contextmanager
def branch_fault(token, branch, add=None, remove=None):
    """Replace one branch's add and/or remove set in the action table."""
    AX = T.l3().AXIOMS
    saved = copy.deepcopy(AX[token]["branches"])
    Ad, Rm = AX[token]["branches"][branch]
    AX[token]["branches"][branch] = (set(Ad) if add is None else set(add), set(Rm) if remove is None else set(remove))
    try:
        yield
    finally:
        AX[token]["branches"] = saved


@contextlib.contextmanager
def apply_fault(token, mutate):
    """Wrap the simulator's apply: after `token`, mutate the new TemplateState (a write the rule does not declare)."""
    orig = T.apply

    def faulty(inst, ts, tok, args=None, rng=None):
        new, out, br = orig(inst, ts, tok, args, rng)
        if tok == token:
            mutate(new)
        return new, out, br
    T.apply = faulty
    try:
        yield
    finally:
        T.apply = orig


@contextlib.contextmanager
def configuration_fault(mutate):
    """Wrap the geometry: the pieces of a state are built wrongly."""
    orig = T.configuration

    def faulty(S, inst=None, n_slices=4):
        pieces, bonds = orig(S, inst, n_slices)
        return mutate(S, pieces, bonds)
    T.configuration = faulty
    try:
        yield
    finally:
        T.configuration = orig


@contextlib.contextmanager
def law_fault(fn_owner, name, replacement):
    orig = getattr(fn_owner, name)
    setattr(fn_owner, name, replacement(orig))
    try:
        yield
    finally:
        setattr(fn_owner, name, orig)


def _drop_last_slice(S, pieces, bonds):
    return [p for p in pieces if p.name != "HalfB_Slice4"], bonds


def _seed_unbonded(S, pieces, bonds):
    return pieces, [b for b in bonds if not (b[0] == "Seed" and b[1] == "HalfA")]


def _twist_always_clean(orig):
    def f(avo, plane, rng, st, covered, T_max):
        out = orig(avo, plane, rng, st, covered, T_max)
        if out.outcome in ("halved_torn", "stuck"):
            out.outcome, out.ok, out.truth = "halved", True, {**out.truth, "torn_chunks": []}
        return out
    return f


def faults():
    from food import avocado_process as PRC
    tw = T.l3().AXIOMS["TwistApart"]["branches"]["clean"]
    lq = T.l3().AXIOMS["LiftQuarter"]["branches"]["seed in quarter"]
    return {
        "F0 none": ("null fault (baseline)", "-", contextlib.nullcontext),
        "F1 twist keeps whole": ("table: TwistApart·clean does not remove Whole(Avocado)", "table",
                                 lambda: branch_fault("TwistApart", "clean", remove=tw[1] - {"Whole(Avocado)"})),
        "F2 twist not apart": ("table: TwistApart·clean does not add Apart(HalfA,HalfB)", "table",
                               lambda: branch_fault("TwistApart", "clean", add=tw[0] - {"Apart(HalfA,HalfB)"})),
        "F3 last lift no division": ("table: LiftQuarter·seed in quarter does not remove Whole(Avocado)", "table",
                                     lambda: branch_fault("LiftQuarter", "seed in quarter",
                                                          remove=lq[1] - {"Whole(Avocado)"})),
        "F4 peel names wrong piece": ("table: PeelSkin·peeled marks Q1 peeled whatever piece was peeled", "table",
                                      lambda: branch_fault("PeelSkin", "peeled", add={"Peeled(Q1)"})),
        "F5 slice marks other half": ("table: SlicePiece·sliced marks HalfA sliced whatever piece was sliced",
                                      "table", lambda: branch_fault("SlicePiece", "sliced", add={"Sliced(HalfA)"})),
        "F6 peel writes coverage": ("cell: PeelSkin also resets covered_deg (undeclared write)", "cell",
                                    lambda: apply_fault("PeelSkin", lambda n: setattr(n, "covered_deg", 0.0))),
        "F7 twist writes testa": ("cell: TwistApart also sets testa_remnant (undeclared write)", "cell",
                                  lambda: apply_fault("TwistApart", lambda n: setattr(n, "testa_remnant", 0.3))),
        "F8 slice 4 lost": ("geometry: slicing HalfB builds only three slices", "geometry",
                            lambda: configuration_fault(_drop_last_slice)),
        "F9 seed not bonded": ("geometry: the seed is not bonded to HalfA after the twist", "geometry",
                               lambda: configuration_fault(_seed_unbonded)),
        "F10 twist always clean": ("law: the twist law reports every torn or stuck twist as clean", "law",
                                   lambda: law_fault(PRC, "twist_apart", _twist_always_clean)),
    }


def summary(a, bc):
    st = bc["stats"]
    return dict(l3_disagree=a["l3_disagree"], transitions=a["transitions"], A_fails=a["fails"],
                BC_fails={k: v for k, v in st.items() if k.endswith("_fail")},
                frame_violations=bc["n_frame_violations"], lineage_problems=bc["n_lineage_problems"],
                divisions=st.get("designators_derived", 0), steps=st.get("steps", 0),
                A_causes=dict(list(a["causes"].items())[:4]),
                examples=(a["disagree_examples"][:1] + bc["frame_violations"][:1] + bc["lineage_problems"][:1]))


def detected_by(s, base):
    by = []
    if s["l3_disagree"] > base["l3_disagree"]:
        by.append(f"L3 existence ({s['l3_disagree']} states)")
    for k, v in s["A_fails"].items():
        if v > base["A_fails"].get(k, 0):
            by.append(f"{k} on the closure ({v})")
    for k, v in s["BC_fails"].items():
        if v > base["BC_fails"].get(k, 0):
            by.append(f"{k.removesuffix('_fail')} in episodes ({v})")
    if s["frame_violations"] > base["frame_violations"]:
        by.append(f"frame contract ({s['frame_violations']})")
    if s["lineage_problems"] > base["lineage_problems"]:
        by.append(f"designator lineage ({s['lineage_problems']})")
    return by


@contextlib.contextmanager
def memo_entities():
    """Entities depend only on the fluent state (instance and grid fixed): memoize within one fault's run."""
    orig, cache = LN.entities, {}

    def f(inst, G, S):
        k = frozenset(S)
        if k not in cache:
            cache[k] = orig(inst, G, S)
        return cache[k]
    LN.entities = f
    try:
        yield
    finally:
        LN.entities = orig


def behaviour():
    """What the closure lets the robot do: the set of situations (pieces that exist, actions enabled) it can reach;
    states that differ only in a fluent no precondition reads collapse into one situation. A fault whose behaviour
    equals the baseline's is INERT (a dead write no check can, or needs to, see)."""
    existing = LE.l3_existing()
    return sorted({(tuple(sorted(existing(S))), tuple(sorted(f"{a}{sorted((k, str(v)) for k, v in at.items())}"
                                                             for a, at in T.enabled_tokens(S))))
                   for S in T.reachable_states()})


def run_one(ctx, inst, G, episodes, seed):
    with ctx(), memo_entities():                        # the fault is installed first, so the memo sees it
        try:
            a = LE.part_a(inst, G)
            bc = LE.part_bc(inst, G, episodes, seed)
            s = summary(a, bc)
            s["behaviour"] = behaviour()
            return s, None
        except Exception as e:                          # a fault that crashes the checks is detected loudly
            return None, f"{type(e).__name__}: {e}"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--only", default=None)
    ap.add_argument("--out", default=str(ROOT / "data" / "lineage" / "fault_injection.json"))
    a = ap.parse_args(argv)
    inst, G = T.load_instance(), T.label_grid()
    F = faults()
    base, _ = run_one(F["F0 none"][2], inst, G, a.episodes, a.seed)
    rows = []
    for name, (what, layer, ctx) in F.items():
        if a.only and not name.startswith(a.only + " ") and name != "F0 none":
            continue
        t0 = time.time()
        s, err = (base, None) if name == "F0 none" else run_one(ctx, inst, G, a.episodes, a.seed)
        by = [f"crash: {err}"] if err else detected_by(s, base)
        inert = (not by and name != "F0 none" and layer != "law" and s["behaviour"] == base["behaviour"])
        verdict = "DETECTED" if by else "inert" if inert else "-" if name == "F0 none" else "MISSED"
        rows.append(dict(fault=name, what=what, layer=layer, verdict=verdict, by=by,
                         summary={k: v for k, v in s.items() if k != "behaviour"}, seconds=round(time.time() - t0, 1)))
        print(f"{name:28s} {verdict:9s} {'; '.join(by)[:150]}", flush=True)
    res = dict(about="Fault injection for the SDT core's structural checks (tools/fault_injection.py). SIMULATION, "
                     "instance avocado_4.",
               commit=subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True,
                                     text=True).stdout.strip(),
               episodes=a.episodes, seed=a.seed, faults=rows)
    if not a.only:
        Path(a.out).write_text(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
