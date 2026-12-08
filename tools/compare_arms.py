"""Per-fruit comparison of benchmark arms (decision mode): the route each arm chose, S3 against its reference, and for
every fruit whose route changed between two arms the robot's route atoms (estimate and verdict of withinStuckBound and
withinTornBound for halving and quartering) and the reference probabilities on the true fruit - the explanation of
the changed decision.

    python3 tools/compare_arms.py data/benchmark/base0/hybrid data/benchmark/matA/hybrid [more arms]
        [--json out.json]
The first two arms are compared fruit by fruit; further arms are listed beside them. Status: SIMULATION.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ATOMS = [("halve", "withinStuckBound"), ("halve", "withinTornBound"), ("quarter", "withinStuckBound"),
         ("quarter", "withinTornBound")]


def load(d):
    return {json.loads(f.read_text())["seed"]: json.loads(f.read_text()) for f in sorted(Path(d).glob("[0-9]*.json"))}


def rule(p):
    return p is not None and p["stuck"] <= 0.05 and p["torn"] <= 0.6


def ref_route(r):
    t = r["truth"]
    return "halve" if rule(t.get("p_halve")) else ("quarter" if rule(t.get("p_quarter")) else None)


def atoms(r):
    rv = r.get("route_verdicts") or {}
    out = {}
    for route, a in ATOMS:
        x = (rv.get(route) or {}).get(a)
        out[f"{route}.{a[6:-5].lower()}"] = None if x is None else (round(x["estimate"], 3), x["verdict"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("arms", nargs="+")
    ap.add_argument("--json")
    a = ap.parse_args()
    R = [load(d) for d in a.arms]
    seeds = sorted(set.intersection(*[set(x) for x in R]))
    print("seed  stage  " + "  ".join(f"{Path(d).parent.name}/{Path(d).name}:route(ref)" for d in a.arms))
    changed = []
    for s in seeds:
        cols = []
        for x in R:
            r = x[s]
            cols.append(f"{str(r['route']):8s}({str(ref_route(r)):7s}){'*' if r['route'] == ref_route(r) else ' '}")
        print(f"{s}  {R[0][s]['truth']['stage']:.2f}   " + "   ".join(cols))
        r0, r1 = R[0][s], R[1][s]
        if r0["route"] != r1["route"] or ref_route(r0) != ref_route(r1):
            changed.append(dict(seed=s, stage=r1["truth"]["stage"], belief=(round(r1["belief"]["stage_mean"], 2),
                                                                            round(r1["belief"]["stage_sd"], 2)),
                                route=(r0["route"], r1["route"]), reference=(ref_route(r0), ref_route(r1)),
                                atoms=(atoms(r0), atoms(r1)),
                                truth_p=((r0["truth"].get("p_halve"), r0["truth"].get("p_quarter")),
                                         (r1["truth"].get("p_halve"), r1["truth"].get("p_quarter"))),
                                limits=(r0.get("decision_limits"), r1.get("decision_limits")),
                                requested=(r0.get("requested"), r1.get("requested")),
                                commitment=(r0.get("applied_commitment"), r1.get("applied_commitment")),
                                said=(str(r0.get("said"))[:300], str(r1.get("said"))[:300])))
    n = len(seeds)
    for d, x in zip(a.arms, R):
        ok = sum(x[s]["route"] == ref_route(x[s]) for s in seeds)
        routes = [x[s]["route"] for s in seeds]
        print(f"{d}: S3 {ok}/{n} = {ok / n:.3f}; routes halve {routes.count('halve')} / quarter "
              f"{routes.count('quarter')} / decline {routes.count(None)}")
    print(f"\n{len(changed)} fruit with a changed route or reference ({a.arms[0]} -> {a.arms[1]}):")
    for c in changed:
        print(f"  {c['seed']} stage {c['stage']:.2f} belief {c['belief']}: route {c['route']}, reference {c['reference']}")
        for k in c["atoms"][0]:
            print(f"      {k:22s} {str(c['atoms'][0][k]):24s} -> {c['atoms'][1][k]}")
        print(f"      truth p_halve/p_quarter {c['truth_p'][0]} -> {c['truth_p'][1]}")
        print(f"      limits {c['limits'][0]} -> {c['limits'][1]}; requested {c['requested']}; "
              f"commitment {c['commitment']}")
        print(f"      said: {c['said'][1]!r}")
    if a.json:
        Path(a.json).write_text(json.dumps(dict(arms=a.arms, changed=changed), indent=1))


if __name__ == "__main__":
    main()
