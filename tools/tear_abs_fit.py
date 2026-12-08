"""The tear (flesh torn out of half B with the seed) as an observational atom (SDT core plan, phase 3; replaces the
truth read flesh_on_seed_visible = bool(chunks) of the twist law).

Detector v1 food/avocado_colour.tear_fraction (smoothed height map, grey closing, pits >= 1.5 mm): false alarms
certified on testbig, detection 0.817 not (it misses chunks wider than its disc). Detector v2 tear_residual (analysis
by synthesis: the observed surface against the intact half's expected surface, pits >= 1 mm) - certified on testbig2,
rendered after v2 was defined. Atom HalfTorn,
three-valued, thresholds calibrated on renders/tear_abs/train (the same rule as the seed-coat atom):
    FALSE at t <= t_reject = max(largest t of a clean half in training, 0.001); TRUE at t >= t_accept =
    max(1.5 x t_reject, 0.003); UNDETERMINED between.
Criteria fixed before the tests (2026-12-08): false alarms <= 0.05, detection >= 0.8; certification on testbig with
one-sided 95 % Clopper-Pearson bounds. Geometry: one fruit instance (avocado_4); tears vary (the twist law's chunks).

    ~/.virtualenvs/household-render/bin/python tools/tear_abs_fit.py -> data/tear_abs/{model,eval}.json
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.stats import beta

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from food import avocado_colour as COL  # noqa: E402

R = ROOT / "renders" / "tear_abs"
OUT = ROOT / "data" / "tear_abs"


DETECTOR = "residual"                             # 'closing' (v1, tear_fraction) | 'residual' (v2, tear_residual)


def expected_surface():
    """Mean height map of the first 20 clean training halves (the other 20 calibrate the thresholds)."""
    J = [j for j in json.loads((R / "train" / "jobs.json").read_text()) if not j["torn"]][:20]
    E = np.mean([np.nan_to_num(np.load(R / "train" / f"{j['id']}_height.npy").astype(np.float32), nan=0.0)
                 for j in J], axis=0)
    OUT.mkdir(parents=True, exist_ok=True)
    np.save(COL.TEAR_EXPECTED, E.astype(np.float16))
    return {j["id"] for j in J}


def load(which, skip=frozenset()):
    J = [j for j in json.loads((R / which / "jobs.json").read_text()) if j["id"] not in skip]
    f = COL.tear_residual if DETECTOR == "residual" else COL.tear_fraction
    return [dict(id=j["id"], torn=j["torn"], n_chunks=len(j["chunks"]), removed=j.get("removed_voxels", 0),
                 light=j.get("light"), **f(R / which / f"{j['id']}_height.npy")) for j in J]


def calibrate(rows):
    tmax = float(max(x["t"] for x in rows if not x["torn"]))
    t_reject = max(tmax, 0.001)
    return dict(t_reject=t_reject, t_accept=max(1.5 * t_reject, 0.003), clean_max=tmax)


def verdict(t, m):
    return "true" if t >= m["t_accept"] else "false" if t <= m["t_reject"] else "undetermined"


def rates(rows, m):
    cl, to = [x for x in rows if not x["torn"]], [x for x in rows if x["torn"]]
    fa = sum(verdict(x["t"], m) == "true" for x in cl)
    de = sum(verdict(x["t"], m) == "true" for x in to)
    up = 1.0 if fa == len(cl) else float(beta.ppf(0.95, fa + 1, len(cl) - fa))
    lo = 0.0 if de == 0 else float(beta.ppf(0.05, de, len(to) - de + 1))
    return dict(n_clean=len(cl), n_torn=len(to), false_alarm=round(fa / max(len(cl), 1), 3),
                detection=round(de / max(len(to), 1), 3),
                undetermined=round(float(np.mean([verdict(x["t"], m) == "undetermined" for x in rows])), 3),
                false_alarm_upper95=round(up, 4), detection_lower95=round(lo, 4),
                missed=[dict(id=x["id"], chunks=x["n_chunks"], removed=x["removed"], t=round(x["t"], 4))
                        for x in to if verdict(x["t"], m) != "true"][:10])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    used = expected_surface() if DETECTOR == "residual" else set()
    tr = load("train", skip=used)                 # the halves that built the expected surface do not calibrate
    m = dict(calibrate(tr), detector=DETECTOR)
    res = dict(about="Tear as a three-valued observational atom (tools/tear_abs_fit.py). SIMULATION: Mitsuba renders of "
                     "half B with the twist law's chunks carved from the label grid; one fruit instance.",
               commit=subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True,
                                     text=True).stdout.strip(),
               model=m, criteria=dict(false_alarm_max=0.05, detection_min=0.8), train=rates(tr, m))
    for w in ("test", "testbig", "testbig2"):
        if (R / w / "jobs.json").exists():
            res[w] = rates(load(w), m)
    cert = "testbig2" if DETECTOR == "residual" else "testbig"   # each detector certified on a set unseen by it
    if cert in res:
        t = res[cert]
        res["certified"] = dict(on=cert, false_alarm=t["false_alarm_upper95"] <= 0.05,
                                detection=t["detection_lower95"] >= 0.8)
    (OUT / "model.json").write_text(json.dumps(m, indent=1))
    (OUT / "eval.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k not in ("about",)}, indent=1))


if __name__ == "__main__":
    main()
