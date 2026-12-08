"""Phase A exit test, qualitative part (docs/SIM_FRAMEWORK_PLAN.md, criteria fixed before running):

  Q1  P(clean twist) < 0.1 at stage 1.5 and > 0.9 at stage 4, emerging from the material functions;
  Q2  no logistic in stage in the process laws: the outcomes of twist_apart, pull_quarter, remove_seed (spoon) and
      pit_quarter are unchanged when the DERIVED p_clean functions are replaced by a constant;
  Q3  P(torn quarter) <= P(torn twist) at every stage.

Measured on the process laws themselves (food/avocado_process, food/avocado_vignette) over register fruit (each its
own per-fruit factors), with the torque and force limits lifted so that the crack path, not a stall, decides
(a stuck twist is neither clean nor torn). Q3 counts a quarter as torn when any of its three lifts tears.

    ~/.virtualenvs/cramera-assist/bin/python tools/matA_checks.py [--n 300]   -> data/matA/qualitative.json
Status: SIMULATION (the twin's laws; the interface constants are ILLUSTRATIVE).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from food import avocado_materials as MAT  # noqa: E402
from food import avocado_process as PRC  # noqa: E402
from food import avocado_vignette as V  # noqa: E402
from food.avocado import Avocado  # noqa: E402
from food.params import sample  # noqa: E402

STAGES = [1.0, 1.5, 2.0, 2.5, 2.8, 3.0, 3.5, 4.0, 4.5, 5.0]


def fruit(seed, stage):
    hp = {k: v for k, v in sample("avocado", seed).items() if not k.startswith("_")}
    hp["ripeness_stage"] = stage
    return Avocado(seed, overrides=hp)


def twist_path(avo, stage, rng):
    o = PRC.twist_apart(avo, PRC.CutPlane(0.0, 360.0), rng, stage, 360.0, T_max=1e9)
    return o.truth["interface"] == "seed-flesh"


def quarter_torn(avo, stage, rng):
    outs = [V.pull_quarter(avo, rng, stage, i, T_max=1e9, F_max=1e9, removed=tuple(range(i))) for i in range(3)]
    return any(o.outcome == "torn" for o in outs)


def spoon_gouge(avo, stage, rng):
    return bool(PRC.remove_seed(avo, rng, stage, "spoon", F_max=1e9).truth["gouges"])


def run(n):
    seeds = range(5000, 5000 + n)
    rows = []
    for st in STAGES:
        rng = np.random.default_rng(int(st * 100))
        fr = [fruit(s, st) for s in seeds]
        clean = np.mean([twist_path(a, st, rng) for a in fr])
        qtorn = np.mean([quarter_torn(a, st, rng) for a in fr])
        gouge = np.mean([spoon_gouge(a, st, rng) for a in fr])
        rows.append(dict(stage=st, p_clean_twist=float(clean), p_torn_twist=float(1 - clean), p_torn_quarter=float(qtorn),
                         p_gouge_spoon=float(gouge), p_clean_twist_derived=float(MAT.p_clean(st, "twist")),
                         p_clean_quarter_derived=float(MAT.p_clean(st, "peel_front"))))
    # Q2: replace the derived probabilities by a constant; the outcomes must not move
    def outcomes():
        out = []
        for st in (1.5, 2.8, 4.0):
            rng = np.random.default_rng(3)
            for s in list(seeds)[:60]:
                a = fruit(s, st)
                out.append((twist_path(a, st, rng), quarter_torn(a, st, rng), spoon_gouge(a, st, rng),
                            V.pit_quarter(a, rng, st, F_max=1e9).outcome))
        return out
    ref = outcomes()
    saved = (MAT.p_clean, MAT.p_clean_A)
    MAT.p_clean = lambda *a, **k: 0.5           # noqa: E731
    MAT.p_clean_A = lambda *a, **k: 0.5         # noqa: E731
    try:
        const = outcomes()
    finally:
        MAT.p_clean, MAT.p_clean_A = saved
    by = {r["stage"]: r for r in rows}
    se = lambda p: (p * (1 - p) / n) ** 0.5     # noqa: E731
    q1 = dict(at_1_5=by[1.5]["p_clean_twist"], at_4=by[4.0]["p_clean_twist"],
              met=by[1.5]["p_clean_twist"] < 0.1 and by[4.0]["p_clean_twist"] > 0.9)
    q3_viol = [r["stage"] for r in rows if r["p_torn_quarter"] > r["p_torn_twist"]]
    q3_sig = [r["stage"] for r in rows if r["p_torn_quarter"] - r["p_torn_twist"] >
              2 * (se(r["p_torn_quarter"]) ** 2 + se(r["p_torn_twist"]) ** 2) ** 0.5]
    res = dict(about=__doc__.split("\n\n")[0], n_fruit_per_stage=n, label="SIMULATION", rows=rows,
               Q1=q1, Q2=dict(outcomes_compared=len(ref), identical=ref == const, met=ref == const),
               Q3=dict(stages_violated=q3_viol, stages_violated_beyond_2se=q3_sig, met=not q3_viol),
               constants=[dict(key=k, value=str(v), status=st) for k, v, st in MAT.register_rows()])
    out = ROOT / "data" / "matA"
    out.mkdir(parents=True, exist_ok=True)
    (out / "qualitative.json").write_text(json.dumps(res, indent=1))
    print(f"{'stage':>5s} {'clean twist':>11s} {'(derived)':>9s} {'torn twist':>10s} {'torn quarter':>12s} {'gouge':>6s}")
    for r in rows:
        print(f"{r['stage']:5.1f} {r['p_clean_twist']:11.3f} {r['p_clean_twist_derived']:9.3f} {r['p_torn_twist']:10.3f} "
              f"{r['p_torn_quarter']:12.3f} {r['p_gouge_spoon']:6.3f}")
    print("Q1", q1, "\nQ2", res["Q2"], "\nQ3", res["Q3"])
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    run(ap.parse_args().n)
