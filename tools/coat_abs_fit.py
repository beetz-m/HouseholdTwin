"""The seed-coat look as an observational atom (SDT core plan, phase 3; replaces the truth read k.remnant > 0.05 in S8).

The robot's detector (food/avocado_colour.coat_fraction): the pitted half segmented by height above the board (RGB-D),
every pixel's colour normalised against the board (known reflectance), a pixel counted as seed coat when it is
clearly red over green (r/g >= 1.8 in linear RGB: coat ~3.5, skin ~0.6, endocarp ~1.05) and darker than the flesh;
q = coat pixels / half pixels.

Atom CoatVisible(half), three-valued, thresholds calibrated on renders/coat_abs/train:
    TRUE          q >= q_accept   q_accept = max(1.5 x q_reject, 0.003)
    FALSE         q <= q_reject   q_reject = max(the largest q of a clean cavity in training, 0.001 ~ 15 px)
    UNDETERMINED  in between      (the robot looks again or scrapes once more)
The atom is about what is VISIBLE: coat on the cavity's steep walls can be hidden from the head camera; misses with a
remnant > 0.05 are reported, not hidden.

Criteria fixed before the test set was evaluated (2026-12-07):
    false alarms  P(TRUE | clean cavity) <= 0.05
    detection     P(TRUE | remnant > 0.05) >= 0.8

    ~/.virtualenvs/household-render/bin/python tools/coat_abs_fit.py  -> data/coat_abs/{model,eval}.json
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from food import avocado_colour as COL  # noqa: E402

R = ROOT / "renders" / "coat_abs"
OUT = ROOT / "data" / "coat_abs"


def load(which):
    idx = json.loads((R / which / "index.json").read_text())["items"]
    rows = []
    for it in idx:
        q = COL.coat_fraction(R / which / f"{it['id']}.png", R / which / f"{it['id']}_height.npy")
        rows.append(dict(id=it["id"], r=it["r"], light=it["light"], kelvin=it["kelvin"], **q))
    return rows


def calibrate(rows):
    clean = [x["q"] for x in rows if x["r"] == 0]
    qmax = float(max(clean))
    q_reject = max(qmax, 0.001)                     # floors: a clean training set may score exactly 0
    return dict(q_reject=q_reject, q_accept=max(1.5 * q_reject, 0.003), clean_max=qmax, n_clean=len(clean),
                rule="see tools/coat_abs_fit.py")


def verdict(q, m):
    return "true" if q >= m["q_accept"] else "false" if q <= m["q_reject"] else "undetermined"


def rates(rows, m):
    clean = [x for x in rows if x["r"] == 0]
    coated = [x for x in rows if x["r"] > 0.05]
    small = [x for x in rows if 0 < x["r"] <= 0.05]

    def share(xs, v):
        return round(float(np.mean([verdict(x["q"], m) == v for x in xs])), 3) if xs else None
    return dict(n_clean=len(clean), n_coated=len(coated), n_small=len(small),
                false_alarm=share(clean, "true"), clean_undetermined=share(clean, "undetermined"),
                detection=share(coated, "true"), coated_undetermined=share(coated, "undetermined"),
                miss=share(coated, "false"), small_true=share(small, "true"))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tr, te = load("train"), load("test")
    big = load("testbig") if (R / "testbig" / "index.json").exists() else None
    m = calibrate(tr)
    res = dict(about="Seed-coat look as a three-valued observational atom (tools/coat_abs_fit.py). SIMULATION: Mitsuba "
                     "renders of the pitted half; train and test lights disjoint.",
               commit=subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True,
                                     text=True).stdout.strip(),
               model=m, criteria=dict(false_alarm_max=0.05, detection_min=0.8),
               train=rates(tr, m), test=rates(te, m),
               q_by_r={w: {str(round(r, 3)): [round(x["q"], 4) for x in rows if round(x["r"], 3) == round(r, 3)]
                           for r in sorted({x["r"] for x in rows})} for w, rows in (("train", tr), ("test", te))},
               per_image_test=[dict(x, verdict=verdict(x["q"], m)) for x in te])
    if big is not None:                              # certification with the frozen model (Clopper-Pearson, 95 %)
        from scipy.stats import beta

        def cp(k, n):
            return [0.0 if k == 0 else round(float(beta.ppf(0.025, k, n - k + 1)), 3),
                    1.0 if k == n else round(float(beta.ppf(0.975, k + 1, n - k)), 3)]
        cl = [x for x in big if x["r"] == 0]
        co = [x for x in big if x["r"] > 0.05]
        fa = sum(verdict(x["q"], m) == "true" for x in cl)
        de = sum(verdict(x["q"], m) == "true" for x in co)
        def upper1(k, n):                            # one-sided 95 % bounds: a certification is a one-sided claim
            return 1.0 if k == n else float(beta.ppf(0.95, k + 1, n - k))

        def lower1(k, n):
            return 0.0 if k == 0 else float(beta.ppf(0.05, k, n - k + 1))
        res["testbig"] = dict(rates(big, m), false_alarm_ci=cp(fa, len(cl)), detection_ci=cp(de, len(co)),
                              false_alarm_upper95=round(upper1(fa, len(cl)), 4),
                              detection_lower95=round(lower1(de, len(co)), 4),
                              certified=dict(false_alarm=upper1(fa, len(cl)) <= 0.05,
                                             detection=lower1(de, len(co)) >= 0.8))
    t = res["test"]
    res["exit"] = dict(false_alarm=t["false_alarm"] <= 0.05, detection=t["detection"] >= 0.8)
    (OUT / "model.json").write_text(json.dumps(m, indent=1))
    (OUT / "eval.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res.get(k) for k in ("model", "train", "test", "testbig", "exit")}, indent=1))


if __name__ == "__main__":
    main()
