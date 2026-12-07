"""SDT core phase 1, step 2 (docs/SDT_CORE_PLAN.md): entities, lineage and mass on the scene-graph template, and
entity designators created at every division. SIMULATION (instance avocado_4, its hidden register draw).

    A  every reachable template state (L3 closure, food/avocado_sgt.reachable_states): the entities of the bond-graph
       abstraction agree with the L3 existence rule EC3b; the seed's holder exists; every transition satisfies
       EC7 (its patient exists), effect locality (it adds facts only about its patient, the patient's derived pieces
       or the fruit's parts), EC28 (material owned), EC29 (an
       entity ends only by division), EC30 (parent existed), EC31 (mass conserved up to the token's declared removal);
       failures are attributed
    B  N episodes executed with the template's laws (food/avocado_sgt.apply, a random policy over the enabled tokens):
       designators are created by krr.designator.derive at every division, kept for persisting entities; checked:
       each existing entity has one designator, designator lineage = material lineage, acyclic
    C  the frame contract: every simulated step writes only the TemplateState cells its rule declares
       (food/avocado_lineage.RULES)

    ~/.virtualenvs/cramera-assist/bin/python tools/lineage_eval.py [--episodes 60] [--out data/lineage/report.json]
"""
from __future__ import annotations

import argparse
import collections
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from food import avocado_lineage as LN  # noqa: E402
from food import avocado_sgt as T  # noqa: E402
from krr import designator as D  # noqa: E402

L3 = Path.home() / "ResearchSpace/foundation/okf/cram/L3-logical-axiomatization/scripts/avocado_chronicle_eval.py"


def l3_module():
    spec = importlib.util.spec_from_file_location("avocado_chronicle_eval", L3)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def l3_existing():
    return l3_module().existing


PARTS = {"Mesocarp", "Cavity", "Seed"}                  # parts of the fruit, whichever piece holds them


def fluent_args(f):
    return [x for x in f[f.index("(") + 1:-1].split(",")] if "(" in f else []


def lineage_of(p, parent):
    up, x = [], p
    while x in parent:
        x = parent[x]
        up.append(x)
    return up


def effect_local(a, at, S, S2, parent):
    """Effect locality (the frame contract at the fluent level): a step ADDS facts only about its patients, pieces
    derived from them, or the fruit's parts; it may REMOVE also the facts of the patients' ancestors (cleaning up
    after a division). Returns the offending fluents."""
    pats = set(LN.patients(a, at, S))
    down = {q for q in parent if pats & set(lineage_of(q, parent))}
    up = {u for p in pats for u in lineage_of(p, parent)}
    ok_add, ok_rm = pats | down | PARTS, pats | down | up | PARTS
    bad = [f"+{f}" for f in S2 - S if not set(fluent_args(f)) <= ok_add]
    bad += [f"-{f}" for f in S - S2 if not set(fluent_args(f)) <= ok_rm]
    return bad


def seed_holder_ok(S, ex):
    """State invariant: the seed is in a piece that exists (or out)."""
    return all(h in ex for f in S if f.startswith("SeedIn(") for h in fluent_args(f))


def successors(S, unchanged=False):
    AX, inst_rel = T.l3().AXIOMS, T.l3().inst
    for a, at in T.enabled_tokens(S):
        for br, (Ad, Rm) in AX[a]["branches"].items():
            if a == "LiftQuarter" and (("seed in quarter" in br) != (at["k"] == 4)):
                continue
            S2 = frozenset(x for x in (set(S) | {inst_rel(x, at) for x in Ad}) - {inst_rel(x, at) for x in Rm}
                           if not x.startswith(T.GEOMETRY_IRRELEVANT))
            if S2 != S or unchanged:
                yield a, at, br, S2


def part_a(inst, G):
    L3m = l3_module()
    existing, parent = L3m.existing, L3m.PARENT
    states = T.reachable_states()
    disagree = [dict(S=sorted(S), template=sorted(LN.l3_names(LN.entities(inst, G, S))), l3=sorted(existing(S)))
                for S in states if LN.l3_names(LN.entities(inst, G, S)) != existing(S)]
    fails, cause, n = collections.Counter(), collections.Counter(), 0
    for S in states:
        ex = existing(S)
        if not seed_holder_ok(S, ex):
            fails["seed_holder_exists"] += 1
            cause[f"seed holder: {sorted(f for f in S if f.startswith('SeedIn('))} with {sorted(ex)}"] += 1
        for a, at, br, S2 in successors(S, unchanged=True):
            pat_ok = all(p in ex for p in LN.patients(a, at, S))
            loc = effect_local(a, at, S, S2, parent)
            if S2 == S:                                  # a step that changes nothing: only EC7 applies
                if not pat_ok:
                    fails["EC7_patient_exists"] += 1
                    cause[f"{a}·{br} (no change)"] += 1
                continue
            r = LN.transition(inst, G, S, S2, a)
            r["EC7_patient_exists"] = pat_ok
            r["effect_local"] = not loc
            n += 1
            bad = [k for k in ("EC7_patient_exists", "effect_local", "EC28_owned", "EC29_division",
                               "EC30_parent_existed", "EC31_mass") if not r[k]]
            for k in bad:
                fails[k] += 1
            if bad:
                why = "generic slice: Peeled(Slice1) marks the other half's new slices peeled" \
                    if a == "SlicePiece" and "Peeled(Slice1)" in S else f"{a}·{br}" + (f" {loc[:2]}" if loc else "")
                cause[why] += 1
    return dict(states=len(states), l3_disagree=len(disagree), disagree_examples=disagree[:5], transitions=n,
                fails=dict(fails), causes=dict(cause))


def part_bc(inst, G, n_episodes, seed):
    existing = l3_existing()
    rng = np.random.default_rng(seed)
    stats = collections.Counter()
    frame_viol, lineage_bad, examples = [], [], []
    for ep in range(n_episodes):
        ts = T.TemplateState(T.INIT)
        root = D.EntityDesignator(dict(entity="Avocado", episode=ep))
        des = {("Avocado", ("Avocado",)): root}
        chain = []
        for step in range(30):
            opts = T.enabled_tokens(ts.S)
            if not opts:
                break
            a, at = opts[rng.integers(len(opts))]
            S_pre = frozenset(x for x in ts.S if not x.startswith(T.GEOMETRY_IRRELEVANT))
            stats[f"EC7_patient_exists_{'ok' if all(p in existing(S_pre) for p in LN.patients(a, at, S_pre)) else 'fail'}"] += 1
            new, out, br = T.apply(inst, ts, a, at, rng)
            changed, viol = LN.frame_check(ts, new, a)
            stats["steps"] += 1
            if viol:
                frame_viol.append(dict(episode=ep, step=step, token=a, outside=sorted(viol)))
            S0 = frozenset(x for x in ts.S if not x.startswith(T.GEOMETRY_IRRELEVANT))
            S1 = frozenset(x for x in new.S if not x.startswith(T.GEOMETRY_IRRELEVANT))
            if S0 != S1:
                r = LN.transition(inst, G, S0, S1, a)
                for k in ("EC28_owned", "EC29_division", "EC30_parent_existed", "EC31_mass"):
                    stats[f"{k}_{'ok' if r[k] else 'fail'}"] += 1
                after = {(e["name"], tuple(e["bodies"])) for e in LN.entities(inst, G, S1)}
                new_des = {k: d for k, d in des.items() if k in after}
                # E7: an entity persists through change of matter - same name, unique before and after: same designator
                names_b = collections.Counter(k[0] for k in des)
                names_a = collections.Counter(k[0] for k in after)
                for k in after - set(new_des):
                    old = [kk for kk in des if kk[0] == k[0]]
                    if names_b[k[0]] == 1 and names_a[k[0]] == 1 and old:
                        new_des[k] = des[old[0]]
                        stats["designators_persisted_through_matter_change"] += 1
                for bodies_key, lin in r["lineage"].items():
                    k = (lin["entity"], tuple(bodies_key.split("/")))
                    if k in new_des:
                        continue
                    parent = next((d for (pn, pb), d in des.items() if pn == lin["derived_from"]
                                   and list(pb) == lin["parent_bodies"]), None)
                    if parent is None:
                        lineage_bad.append(dict(episode=ep, step=step, entity=k[0], why="no parent designator"))
                        continue
                    new_des[k] = D.derive(parent, dict(entity=k[0], bodies=list(k[1])), lambda e: None)
                    stats["designators_derived"] += 1
                    chain.append((k[0], parent.description["entity"]))
                missing = after - set(new_des)
                if missing:
                    lineage_bad.append(dict(episode=ep, step=step, why="entity without designator",
                                            entities=sorted(m[0] for m in missing)))
                des = new_des
            ts = new
        for d in des.values():
            try:
                D.lineage(d)
                stats["lineages_ok"] += 1
            except ValueError:
                lineage_bad.append(dict(episode=ep, why="cyclic lineage"))
        if ep < 3:
            examples.append(dict(episode=ep, derivations=chain,
                                 final={k[0]: D.lineage(d) for k, d in des.items()}))
    return dict(episodes=n_episodes, stats=dict(stats), frame_violations=frame_viol[:10],
                n_frame_violations=len(frame_viol), lineage_problems=lineage_bad[:10],
                n_lineage_problems=len(lineage_bad), examples=examples)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(ROOT / "data" / "lineage" / "report.json"))
    a = ap.parse_args(argv)
    inst, G = T.load_instance(), T.label_grid()
    res = dict(about="SDT core phase 1 step 2: entities, lineage, mass and designators on the template (tools/lineage_eval.py). "
                     "SIMULATION, instance avocado_4.",
               commit=subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True,
                                     text=True).stdout.strip(),
               A=part_a(inst, G), BC=part_bc(inst, G, a.episodes, a.seed))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps(dict(A={k: v for k, v in res["A"].items() if k != "disagree_examples"},
                          BC={k: v for k, v in res["BC"].items() if k not in ("examples",)}), indent=1, default=str))


if __name__ == "__main__":
    main()
