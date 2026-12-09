"""Hybrid mechanism (strength and energy views of the seed release, docs/SIM_FRAMEWORK_PLAN.md): can the robot tell from
one fruit's contacts which form governs? For fruit drawn from the register, in a world running the strength form and
in one running the energy form: the robot squeezes (probe), twists at its limit; the world decides the outcome (clean /
torn / stuck) and the torque reading; the robot's belief (hybrid: each particle its factors and form, prior 0.5) is
updated. Reports the mean posterior P(energy form) per world and per outcome, and how often it moves the right way.

    ~/.virtualenvs/cramera-assist/bin/python tools/hybrid_identify.py [--n 200 --limit 1.0]
        -> data/matA/hybrid_identify.json
Status: SIMULATION (self-consistent: the world's laws are the robot's; this checks identifiability, not adequacy).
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


def one(seed, world, limit, rng):
    b = AB.AvocadoBelief.prior(n=2000, seed=seed)
    j = int(rng.integers(b.n))
    hp = {k: float(v[j]) for k, v in b.particles.items() if k in AB.RANDOM + AB.MECH}
    hp["testa_adheres_to"] = "seed"
    tp = AB.truth_particle(hp)
    for k in AB.MECH:
        tp[k] = np.array([hp[k]])
    k0 = float(AB.derived(tp)["squeeze_k_N_per_mm"][0])
    b.observe(AB.Observation("squeeze", dict(k=squeeze_reading("probe", 4.0, k0, rng), force_N=4.0, instrument="probe"),
                             0.0, "exam"), rng)
    A, r = AB.seed_half_interface(tp)
    along, tau = MAT.crack_vec(tp["ripeness_stage"], tp["interface_strength_factor"], tp["flesh_strength_factor"],
                               np.array([world == "energy"]), "twist", AB.layer_thickness(tp))
    T = float(tau[0] * A[0] * r[0])
    if T > limit:
        obs, outcome = dict(stuck=True, T_max=limit), "stuck"
    else:
        clean = bool(along[0]) if rng.random() > 0.05 else not bool(along[0])
        obs, outcome = dict(clean=clean, T_Nm=T * math.exp(rng.normal(0, 0.05)), full_cut=True), \
            ("clean" if along[0] else "torn")
    w0 = b.weights / b.weights.sum()
    prior_en = float((w0 * b.particles["energy_form"]).sum())
    b.observe(AB.Observation("twist", obs, 0.0, "twist"), rng)
    w = b.weights / b.weights.sum()
    return dict(seed=seed, world=world, stage=hp["ripeness_stage"], outcome=outcome, T_Nm=T,
                p_energy_before=prior_en, p_energy_after=float((w * b.particles["energy_form"]).sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--limit", type=float, default=1.0)
    a = ap.parse_args()
    rows = []
    for world in ("strength", "energy"):
        rng = np.random.default_rng(5)
        rows += [one(7000 + i, world, a.limit, rng) for i in range(a.n)]
    summ = {}
    for world in ("strength", "energy"):
        R = [x for x in rows if x["world"] == world]
        right = [(x["p_energy_after"] - x["p_energy_before"]) * (1 if world == "energy" else -1) for x in R]
        summ[world] = dict(n=len(R), p_energy_after_mean=float(np.mean([x["p_energy_after"] for x in R])),
                           moved_right=float(np.mean([d > 0.01 for d in right])),
                           moved_wrong=float(np.mean([d < -0.01 for d in right])),
                           by_outcome={o: dict(n=sum(x["outcome"] == o for x in R),
                                               p_energy_after=float(np.mean([x["p_energy_after"] for x in R
                                                                              if x["outcome"] == o] or [np.nan])))
                                       for o in ("clean", "torn", "stuck")})
    out = dict(about=__doc__.split("\n\n")[0], limit_Nm=a.limit, label="SIMULATION", summary=summ, rows=rows)
    (ROOT / "data" / "matA").mkdir(parents=True, exist_ok=True)
    (ROOT / "data" / "matA" / "hybrid_identify.json").write_text(json.dumps(out, indent=1))
    for w, s in summ.items():
        print(w, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in s.items() if k != "by_outcome"})
        for o, x in s["by_outcome"].items():
            print(f"   {o:6s} n {x['n']:3d}  P(energy) after {x['p_energy_after']:.3f}")


if __name__ == "__main__":
    main()
