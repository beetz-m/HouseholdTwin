"""Contact as measurement (docs/SIM_FRAMEWORK_PLAN.md): does the cut make the twist prediction better? For register
fruit in a strength world and an energy world: the robot squeezes (probe); with or without the cut's force-depth slope
(flesh cutting toughness x the fruit's flesh factor, as food/avocado_tasks.observations fits it) it predicts the twist
torque (median over its hybrid belief) and P(stuck) at its limit; scored against the true torque and the true outcome
(log error of the torque, Brier score of P(stuck)).

    ~/.virtualenvs/cramera-assist/bin/python tools/cut_informs_twist.py [--n 150 --limit 1.0]
        -> data/matA/cut_informs_twist.json
Status: SIMULATION (self-consistent worlds: checks that the information flows, not that the laws are right).
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from food import avocado_belief as AB  # noqa: E402
from food import avocado_materials as MAT  # noqa: E402
from food.end_effector import squeeze_reading  # noqa: E402


def predict(b, limit):
    P, w = b.particles, b.weights / b.weights.sum()
    A, r = AB.seed_half_interface(P)
    _, tau = MAT.crack_vec(P["ripeness_stage"], P["interface_strength_factor"], P["flesh_strength_factor"],
                           P["energy_form"], "twist", AB.layer_thickness(P))
    T = tau * A * r
    o = np.argsort(T)
    med = float(np.interp(0.5, np.cumsum(w[o]), T[o]))
    return med, float((w * (T > limit)).sum())


def one(seed, world, limit, rng, p_energy=None):
    out = {}
    for with_cut in (False, True):
        b = AB.AvocadoBelief.prior(n=2000, seed=seed, p_energy=p_energy)
        r2 = np.random.default_rng([seed, 3])
        j = int(r2.integers(b.n))
        hp = {k: float(v[j]) for k, v in b.particles.items() if k in AB.RANDOM + AB.MECH}
        hp["testa_adheres_to"] = "seed"
        tp = AB.truth_particle(hp)
        for k in AB.MECH:
            tp[k] = np.array([hp[k]])
        k0 = float(AB.derived(tp)["squeeze_k_N_per_mm"][0])
        b.observe(AB.Observation("squeeze", dict(k=squeeze_reading("probe", 4.0, k0, r2), force_N=4.0,
                                                 instrument="probe"), 0.0, "exam"), r2)
        if with_cut:
            g = float(MAT.flesh_toughness(hp["ripeness_stage"]) * hp["flesh_strength_factor"])
            b.observe(AB.Observation("cut_force", dict(slope_N_per_m=g * math.exp(r2.normal(0, 0.02)), se=0.015 * g),
                                     0.0, "cut"), r2)
        A, r = AB.seed_half_interface(tp)
        _, tau = MAT.crack_vec(tp["ripeness_stage"], tp["interface_strength_factor"], tp["flesh_strength_factor"],
                               np.array([world == "energy"]), "twist", AB.layer_thickness(tp))
        T_true = float(tau[0] * A[0] * r[0])
        with MAT.release_form(world):
            med, p_stuck = predict(b, limit)
        out["cut" if with_cut else "squeeze"] = dict(T_pred=med, p_stuck=p_stuck)
        out["T_true"], out["stuck"], out["stage"] = T_true, T_true > limit, hp["ripeness_stage"]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--limit", type=float, default=1.0)
    ap.add_argument("--form-known", action="store_true", help="the robot's form prior is the world's (learned)")
    a = ap.parse_args()
    res, rows = {}, {}
    for world in ("strength", "energy"):
        pe = (0.993 if world == "energy" else 0.007) if a.form_known else None     # the capped population belief
        R = [one(9000 + i, world, a.limit, None, pe) for i in range(a.n)]
        rows[world] = R
        res[world] = {}
        for arm in ("squeeze", "cut"):
            le = np.array([math.log(x[arm]["T_pred"] / x["T_true"]) for x in R])
            br = np.array([(x[arm]["p_stuck"] - x["stuck"]) ** 2 for x in R])
            res[world][arm] = dict(torque_log_err_rms=float(np.sqrt(np.mean(le ** 2))), torque_log_err_mean=float(le.mean()),
                                   brier_stuck=float(br.mean()))
        base = np.mean([x["stuck"] for x in R])
        res[world]["base_rate_stuck"] = float(base)
        res[world]["brier_base_rate"] = float(base * (1 - base))
        print(world, json.dumps({k: ({kk: round(vv, 3) for kk, vv in v.items()} if isinstance(v, dict) else round(v, 3))
                                 for k, v in res[world].items()}))
    (ROOT / "data" / "matA").mkdir(parents=True, exist_ok=True)
    (ROOT / "data" / "matA" / ("cut_informs_twist" + ("_form_known" if a.form_known else "") + ".json")).write_text(json.dumps(
        dict(about=__doc__.split("\n\n")[0], form_known=a.form_known, n=a.n, limit_Nm=a.limit, label="SIMULATION", result=res, rows=rows),
        indent=1, default=float))


if __name__ == "__main__":
    main()
