"""Criterion O3 (docs/KRR_SEMANTICS.md §11): does the three-valued route decision make the robot more competent?

The benchmark's S3 reference applies the decision rule to the TRUE fruit's probabilities estimated from 60 simulated
runs and rounded to booleans. Here the reference is classified three-valued as well (Clopper-Pearson, alpha 0.05, on
the 60 runs): per route certified within bounds (T), certified out of bounds (F) or undetermined (?).

Reported per benchmark directory:
  s3_old          S3 as the benchmark scores it (boolean reference)
  s3_definite     S3 on the fruits whose reference route is definite
  unsafe          the robot took a route the reference certifies OUT of bounds (the error that costs fruit)
  overcautious    the reference certifies halving within bounds, the robot quartered or declined
  ref_undetermined fruits whose reference cannot say which route the rule picks

    python tools/score_krr.py data/benchmark/heldout/hybrid data/benchmark/krr3v/hybrid [--json OUT]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from krr import Verdict, bound_verdict  # noqa: E402

N_REF, STUCK, TORN = 60, 0.05, 0.6


def route_verdict(p: dict, n: int = N_REF) -> Verdict:
    s = bound_verdict(round(p["stuck"] * n), n, STUCK)
    t = bound_verdict(round(p["torn"] * n), n, TORN)
    return s & t


ORACLE = False                                       # --oracle: the reference under perfect-knowledge limits


def reference(truth: dict):
    """the rule's route on the true fruit, three-valued: 'halve' | 'quarter' | None (decline) | '?'. With --oracle the
    true fruit is rolled out under the limits a robot with perfect knowledge of it would set (vignette_bench.
    oracle_limits), not the robot's own belief-dependent limits."""
    n = truth.get("n_ref", N_REF)                    # 60 in records before 2026-12-06
    ph, pq = (truth["p_halve_oracle"], truth["p_quarter_oracle"]) if ORACLE else (truth["p_halve"], truth["p_quarter"])
    h, q = route_verdict(ph, n), route_verdict(pq, n)
    if h is Verdict.TRUE:
        return "halve", h, q
    if h is Verdict.FALSE:
        if q is Verdict.TRUE:
            return "quarter", h, q
        if q is Verdict.FALSE:
            return None, h, q
    return "?", h, q


def score(d: Path) -> dict:
    rows = [json.loads(f.read_text()) for f in sorted(d.glob("1*.json"))]
    rows = [r for r in rows if "error" not in r]
    out = dict(dir=str(d.relative_to(ROOT)), fruits=len(rows), s3_old=0, s3_definite=0, definite=0, unsafe=0,
               overcautious=0, ref_undetermined=0, robot_undetermined_atoms=0, unsafe_seeds=[], overcautious_seeds=[])
    for r in rows:
        T = r["truth"]
        ref, h, q = reference(T)
        out["s3_old"] += r["route"] == T["rule_route_oracle" if ORACLE else "rule_route"]
        if ref == "?":
            out["ref_undetermined"] += 1
        else:
            out["definite"] += 1
            out["s3_definite"] += r["route"] == ref
        taken = {"halve": h, "quarter": q}.get(r["route"])
        if taken is Verdict.FALSE:
            out["unsafe"] += 1
            out["unsafe_seeds"].append(r["seed"])
        if h is Verdict.TRUE and r["route"] != "halve":
            out["overcautious"] += 1
            out["overcautious_seeds"].append(r["seed"])
        for v in (r.get("route_verdicts") or {}).values():
            out["robot_undetermined_atoms"] += sum(a["verdict"] == "undetermined" for a in v.values())
    n = max(out["fruits"], 1)
    out["s3_old_rate"] = round(out["s3_old"] / n, 3)
    out["s3_definite_rate"] = round(out["s3_definite"] / max(out["definite"], 1), 3)
    return out


def main(argv):
    global ORACLE
    ORACLE = "--oracle" in argv
    out_json = argv[argv.index("--json") + 1] if "--json" in argv else None
    dirs = [Path(a).resolve() for a in argv if not a.startswith("--") and a != out_json]
    res = [score(d) for d in dirs]
    keys = ["fruits", "s3_old_rate", "definite", "s3_definite_rate", "unsafe", "overcautious", "ref_undetermined",
            "robot_undetermined_atoms"]
    print("| dir | " + " | ".join(keys) + " |")
    print("|---|" + "---|" * len(keys))
    for r in res:
        print(f"| {r['dir']} | " + " | ".join(str(r[k]) for k in keys) + " |")
    if out_json:
        Path(out_json).write_text(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    main(sys.argv[1:])
