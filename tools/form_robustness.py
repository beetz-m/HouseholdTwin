"""Hybrid release mechanism: is the robot's learning of the release form robust when the world's constants are not its
own? Sequences of fruit (population belief carried across fruit, as cram/avocado_vignette_run does); each fruit is
either halved (one twist) or quartered (three lifts), at the robot's limit; worlds: strength or energy form, with the
robot's constants or perturbed ones (the ripe interface strength and toughness x1.5, the peel-front bonus 1.5 instead
of 2, the quarter's peel-front factor 0.35 instead of 0.5). The robot's contact model error is the register's
contact_model_log_sd, or --model-sd. Reports per world: the per-fruit evidence spread and how often the sequence ends
decided right / decided wrong (|P - 0.5| beyond 0.45).

    ~/.virtualenvs/cramera-assist/bin/python tools/form_robustness.py [--reps 8 --fruit 30 --model-sd 0.30]
Status: SIMULATION.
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
from food import params as PR  # noqa: E402
from food.avocado_vignette import P as VP  # noqa: E402
from food.end_effector import squeeze_reading  # noqa: E402

PERTURB = {"interface_strength_ripe": 6.0, "interface_toughness_ripe": 2.25, "crack_kappa_peel_front": 1.5}
QUARTER_FRONT_PERTURBED = 0.35


def fruit(seed, form, perturbed, limit, p_energy, rng):
    b = AB.AvocadoBelief.prior(n=2000, seed=seed, p_energy=p_energy)
    j = int(rng.integers(b.n))
    hp = {k: float(v[j]) for k, v in b.particles.items() if k in AB.RANDOM + AB.MECH}
    hp["testa_adheres_to"] = "seed"
    tp = AB.truth_particle(hp)
    for k in AB.MECH:
        tp[k] = np.array([hp[k]])
    k0 = float(AB.derived(tp)["squeeze_k_N_per_mm"][0])
    b.observe(AB.Observation("squeeze", dict(k=squeeze_reading("probe", 4.0, k0, rng), force_N=4.0, instrument="probe"),
                             0.0, "exam"), rng)
    consts = PERTURB if perturbed else None
    A, r = AB.seed_half_interface(tp)
    h = AB.layer_thickness(tp)
    en = np.array([form == "energy"])
    if rng.random() < 0.5:                                   # halve: one twist
        along, tau = MAT.crack_vec(tp["ripeness_stage"], tp["interface_strength_factor"], tp["flesh_strength_factor"],
                                   en, "twist", h, consts)
        T = float(tau[0] * A[0] * r[0])
        obs = [dict(stuck=True, T_max=limit) if T > limit else
               dict(clean=bool(along[0]) if rng.random() > 0.05 else not bool(along[0]),
                    T_Nm=T * math.exp(rng.normal(0, 0.05)), full_cut=True)]
        kind = "twist"
    else:                                                    # quarter: three lifts (the same fruit, the same path)
        along, tau = MAT.crack_vec(tp["ripeness_stage"], tp["interface_strength_factor"], tp["flesh_strength_factor"],
                                   en, "peel_front", h, consts)
        front = QUARTER_FRONT_PERTURBED if perturbed else VP("quarter_peel_front_factor")
        T = float(tau[0] * A[0] * VP("quarter_interface_fraction") * r[0] * front)
        obs = [dict(stuck=True, T_max=limit) if T > limit else
               dict(clean=bool(along[0]) if rng.random() > 0.05 else not bool(along[0]),
                    T_Nm=T * math.exp(rng.normal(0, 0.05))) for _ in range(3)]
        kind = "quarter_lift"
    for o in obs:
        b.observe(AB.Observation(kind, o, 0.0, kind), rng)
    return b.form_llr


def sequence(form, perturbed, n, rep, limit, clip=5.0):
    rng = np.random.default_rng([rep, 41, int(perturbed), form == "energy"])
    lo, llrs = 0.0, []
    for i in range(n):
        llr = fruit(50000 + 100 * rep + i, form, perturbed, limit, 1 / (1 + math.exp(-lo)), rng)
        llrs.append(llr)
        lo = float(np.clip(lo + llr, -clip, clip))
    return 1 / (1 + math.exp(-lo)), llrs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=8)
    ap.add_argument("--fruit", type=int, default=30)
    ap.add_argument("--limit", type=float, default=1.0)
    ap.add_argument("--model-sd", type=float, default=None)
    a = ap.parse_args()
    if a.model_sd is not None:
        e = PR.AVOCADO["contact_model_log_sd"]
        PR.AVOCADO["contact_model_log_sd"] = (e[0], a.model_sd) + tuple(e[2:])
    sd = PR.AVOCADO["contact_model_log_sd"][1]
    res = {}
    for form in ("strength", "energy"):
        for perturbed in (False, True):
            runs = [sequence(form, perturbed, a.fruit, r, a.limit) for r in range(a.reps)]
            P = np.array([x[0] for x in runs])
            L = np.concatenate([x[1] for x in runs])
            right = P < 0.05 if form == "strength" else P > 0.95
            wrong = P > 0.95 if form == "strength" else P < 0.05
            key = f"{form}/{'perturbed' if perturbed else 'nominal'}"
            res[key] = dict(final_P_median=float(np.median(P)), decided_right=float(right.mean()),
                            decided_wrong=float(wrong.mean()), llr_abs_p95=float(np.percentile(np.abs(L), 95)),
                            llr_abs_max=float(np.abs(L).max()))
            print(f"sd {sd:.2f} {key:20s} P end median {np.median(P):.3f}  right {right.mean():.2f}  wrong "
                  f"{wrong.mean():.2f}  |llr| p95 {np.percentile(np.abs(L), 95):.1f} max {np.abs(L).max():.1f}", flush=True)
    out = ROOT / "data" / "matA" / f"form_robustness_sd{sd:.2f}.json"
    out.write_text(json.dumps(dict(about=__doc__.split("\n\n")[0], model_sd=sd, reps=a.reps, fruit=a.fruit,
                                   limit_Nm=a.limit, perturb=PERTURB, quarter_front_perturbed=QUARTER_FRONT_PERTURBED,
                                   label="SIMULATION", result=res), indent=1))


if __name__ == "__main__":
    main()
