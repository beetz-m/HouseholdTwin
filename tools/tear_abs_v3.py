"""Tear atom v3 (docs/TEAR_ABS.md): the expected-surface detector (v2, tear_residual) with N averaged depth frames
and/or a second look with the half turned round, certified on testbig3 (rendered after these variants were defined,
2026-12-08). Frames: N independent depth-noise draws (2 mm along the view, x sin 45 in height, as
colour_abs_render.heights) on the noise-free height map, averaged. Expected surface: the noise-free mean of 20 clean
training halves (what the twin renders); thresholds from the other 20 clean training halves under the same N
(the seed-coat rule). Criteria unchanged: false alarms <= 0.05, detection >= 0.8, one-sided 95 % bounds.

    ~/.virtualenvs/household-render/bin/python tools/tear_abs_v3.py -> data/tear_abs/eval_v3.json
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.stats import beta

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from food import avocado_colour as COL  # noqa: E402

R = ROOT / "renders" / "tear_abs"
SD = 0.002 * math.sin(math.radians(45))


def h0(which, i):
    return np.load(R / which / f"{i}_height0.npy").astype(np.float64)


def frames(h, n, seed):
    rng = np.random.default_rng(seed)
    return np.mean([h + rng.normal(0, SD, h.shape) for _ in range(n)], axis=0)


def score(which, i, E, n, seed):
    return COL.tear_residual(frames(h0(which, i), n, seed), expected=E)["t"]


def main():
    tr = json.loads((R / "train" / "jobs.json").read_text())
    clean = [j for j in tr if not j["torn"]]
    E = np.nan_to_num(np.mean([h0("train", j["id"]) for j in clean[:20]], axis=0), nan=0.0).astype(np.float32)
    te = json.loads((R / "testbig3" / "jobs.json").read_text())
    out = {}
    for n in (1, 4):
        cal = [score("train", j["id"], E, n, 7 + k) for k, j in enumerate(clean[20:])]
        t_rej = max(max(cal), 0.001)
        m = dict(t_reject=t_rej, t_accept=max(1.5 * t_rej, 0.003))
        v = lambda t: "true" if t >= m["t_accept"] else "false" if t <= m["t_reject"] else "undetermined"  # noqa: E731
        rows = []
        for k, j in enumerate(te):
            va = v(score("testbig3", j["id"], E, n, 1000 + k))
            vb = v(score("testbig3_b", j["id"], E_b, n, 5000 + k)) if (E_b := EXP_B.get(n)) is not None else None
            rows.append((j["torn"], va, vb, len(j["chunks"]), j.get("removed_voxels", 0)))
        for looks in (1, 2):
            pos = (lambda r: r[1] == "true") if looks == 1 else (lambda r: r[1] == "true" or r[2] == "true")
            cl, to = [r for r in rows if not r[0]], [r for r in rows if r[0]]
            fa, de = sum(map(pos, cl)), sum(map(pos, to))
            up = 1.0 if fa == len(cl) else float(beta.ppf(0.95, fa + 1, len(cl) - fa))
            lo = 0.0 if de == 0 else float(beta.ppf(0.05, de, len(to) - de + 1))
            key = f"{n}_frames_{looks}_looks"
            out[key] = dict(model=m, false_alarm=f"{fa}/{len(cl)}", false_alarm_upper95=round(up, 4),
                            detection=f"{de}/{len(to)}", detection_rate=round(de / len(to), 3),
                            detection_lower95=round(lo, 4), certified=dict(false_alarm=up <= 0.05, detection=lo >= 0.8),
                            missed=[dict(chunks=r[3], removed=r[4]) for r in to if not pos(r)])
            print(key, out[key]["false_alarm"], round(up, 3), out[key]["detection"], round(lo, 3), out[key]["certified"])
    (ROOT / "data" / "tear_abs" / "eval_v3.json").write_text(json.dumps(out, indent=1))


EXP_B = {}
_tb = ROOT / "data" / "tear_abs" / "expected_halfb_turned.npy"   # the intact half seen turned round (one render)
if _tb.exists():
    EXP_B = {1: np.nan_to_num(np.load(_tb).astype(np.float32), nan=0.0), 4: None}
    EXP_B[4] = EXP_B[1]

if __name__ == "__main__":
    main()
