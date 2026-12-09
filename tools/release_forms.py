"""Strength vs fracture-energy form of the seed release (docs/SIM_FRAMEWORK_PLAN.md; ledger A-strength-form): for register
fruit (their seed geometry, flesh layer and own strength factors) the torque to twist the halves apart and the outcome
at a twist limit, per ripeness stage, under both forms. The interface constants of the energy form were chosen so
that the clean-release transition lies where the strength form has it, so the forms differ in torque, not in where
the transition is.

    ~/.virtualenvs/cramera-assist/bin/python tools/release_forms.py [--limit 1.0] -> data/matA/release_forms.json
Status: SIMULATION (flesh toughness ANALOGUE, interface constants ILLUSTRATIVE).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from food import avocado_belief as AB  # noqa: E402
from food import avocado_materials as MAT  # noqa: E402

STAGES = [2.0, 2.5, 2.8, 3.0, 3.2, 3.5, 4.0]


def run(limit, n=1000):
    P = AB.AvocadoBelief.prior(n=n, seed=3).particles
    A, r = AB.seed_half_interface(P)
    rng = np.random.default_rng(0)
    U_si, U_f = np.exp(MAT.SIGMA_SI * rng.normal(size=n)), np.exp(MAT.SIGMA_F * rng.normal(size=n))
    h = np.maximum((P["diameter_D"] - P["seed_length"] * P["seed_width_ratio"]) / 2 - P["skin_thickness"], 2) * 1e-3
    out = dict(about=__doc__.split("\n\n")[0], twist_limit_Nm=limit, n_fruit=n, label="SIMULATION",
               layer_mm_median=float(np.median(h * 1e3)), forms={})
    for form in ("strength", "energy"):
        rows = []
        with MAT.release_form(form):
            for st in STAGES:
                c = [MAT.crack(st, U_si[i], U_f[i], "twist", h_m=h[i]) for i in range(n)]
                T = np.array([x["tau"] for x in c]) * A * r
                clean = np.array([x["path"] == "interface" for x in c])
                rows.append(dict(stage=st, T_median_Nm=float(np.median(T)), p_stuck=float(np.mean(T > limit)),
                                 p_clean=float(np.mean(clean & (T <= limit))),
                                 p_torn=float(np.mean(~clean & (T <= limit)))))
        out["forms"][form] = rows
    (ROOT / "data" / "matA").mkdir(parents=True, exist_ok=True)
    (ROOT / "data" / "matA" / "release_forms.json").write_text(json.dumps(out, indent=1))
    for form, rows in out["forms"].items():
        print(form)
        for x in rows:
            print(f"  stage {x['stage']}: T median {x['T_median_Nm']:.2f} N m, clean {x['p_clean']:.2f}, torn "
                  f"{x['p_torn']:.2f}, stuck {x['p_stuck']:.2f}")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=float, default=1.0)
    run(ap.parse_args().limit)
