"""Phase-3 exit test: the observational atoms, calibrated on Mitsuba renders, evaluated on Blender Cycles renders of
the same scenes (docs/SDT_CORE_PLAN.md, criteria fixed 2026-12-08 before any test render). Every model and threshold
is read frozen from data/; nothing is fitted here. Paired: each atom is scored on both renderers' images of the same
scenes, with the same code.

- colour (`ref_depth`, data/colour_abs/model.json) on test4: coverage of the 90 % interval >= 0.85, mean sd < 0.6;
- seed coat (data/coat_abs/model.json) on testbig + testbig_b, two-look rule (TRUE if either look is TRUE);
- tear (data/tear_abs/model_v3.json, Mitsuba expected surfaces) on testbig3 + testbig3_b, the same rule;
  both: false alarms one-sided 95 % upper bound <= 0.05, detection lower bound >= 0.8.

    ~/.virtualenvs/household-render/bin/python tools/cross_renderer_eval.py -> data/phase3_exit/eval.json
Status: SIMULATION (two renderers of one scene description; not real photos).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import beta

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from food import avocado_colour as COL  # noqa: E402
import colour_abs_fit as CF  # noqa: E402

RD = ROOT / "renders"
OUT = ROOT / "data" / "phase3_exit"


def cp(k, n):
    up = 1.0 if k == n else float(beta.ppf(0.95, k + 1, n - k))
    lo = 0.0 if k == 0 else float(beta.ppf(0.05, k, n - k + 1))
    return up, lo


def colour(which):
    model = json.loads((ROOT / "data" / "colour_abs" / "model.json").read_text())["ref_depth"]
    idx = json.loads((RD / "colour_abs" / which / "index.json").read_text())["items"]
    rows = []
    for it in idx:
        f = COL.reference_features(RD / "colour_abs" / which / f"{it['id']}.png",
                                   RD / "colour_abs" / which / f"{it['id']}_height.npy")
        m, sd, lo, hi = CF.summarise(CF.posterior(model, f))
        rows.append(dict(id=it["id"], stage=it["stage"], mean=m, sd=sd, cover=lo <= it["stage"] <= hi))
    cov, sd = float(np.mean([r["cover"] for r in rows])), float(np.mean([r["sd"] for r in rows]))
    err = float(np.mean([abs(r["mean"] - r["stage"]) for r in rows]))
    return dict(n=len(rows), coverage_90=round(cov, 3), mean_sd=round(sd, 3), mean_abs_err=round(err, 3),
                met=dict(coverage=cov >= 0.85, sd=sd < 0.6), rows=rows)


def two_looks(va, vb):
    if "true" in (va, vb):
        return "true"
    return "false" if (va, vb) == ("false", "false") else "undetermined"


def certify(rows):
    cl, po = [r for r in rows if not r["positive"]], [r for r in rows if r["positive"]]
    out = {}
    for key in ("front", "two_looks"):
        fa, de = sum(r[key] == "true" for r in cl), sum(r[key] == "true" for r in po)
        up, _ = cp(fa, len(cl))
        _, lo = cp(de, len(po))
        out[key] = dict(false_alarm=f"{fa}/{len(cl)}", false_alarm_upper95=round(up, 4), detection=f"{de}/{len(po)}",
                        detection_lower95=round(lo, 4),
                        undetermined=dict(clean=sum(r[key] == "undetermined" for r in cl),
                                          positive=sum(r[key] == "undetermined" for r in po)),
                        certified=dict(false_alarm=up <= 0.05, detection=lo >= 0.8))
    return out


def coat(suffix):
    m = json.loads((ROOT / "data" / "coat_abs" / "model.json").read_text())
    v = lambda q: "true" if q >= m["q_accept"] else "false" if q <= m["q_reject"] else "undetermined"  # noqa: E731
    a, b = RD / "coat_abs" / f"testbig{suffix}", RD / "coat_abs" / f"testbig_b{suffix}"
    ia = json.loads((a / "index.json").read_text())["items"]
    ib = {x["id"].replace("testbig_b_", ""): x for x in json.loads((b / "index.json").read_text())["items"]}
    rows = []
    for it in ia:
        k = it["id"].replace("testbig_", "")
        qa = COL.coat_fraction(a / f"{it['id']}.png", a / f"{it['id']}_height.npy")["q"]
        qb = COL.coat_fraction(b / f"testbig_b_{k}.png", b / f"testbig_b_{k}_height.npy")["q"]
        if not (it["r"] == 0 or it["r"] > 0.05):
            continue                                       # the criteria's classes: clean, remnant > 0.05
        rows.append(dict(id=k, positive=it["r"] > 0.05, r=it["r"], qa=qa, qb=qb, front=v(qa),
                         two_looks=two_looks(v(qa), v(qb)), b_ref=ib.get(k, {}).get("r")))
    return dict(certify(rows), n=len(rows), rows=rows)


def tear(suffix):
    m = json.loads((ROOT / "data" / "tear_abs" / "model_v3.json").read_text())
    v = lambda t: "true" if t >= m["t_accept"] else "false" if t <= m["t_reject"] else "undetermined"  # noqa: E731
    Ea = np.nan_to_num(np.load(ROOT / m["expected_front"]).astype(np.float32), nan=0.0)
    Eb = np.nan_to_num(np.load(ROOT / m["expected_turned"]).astype(np.float32), nan=0.0)
    a, b = RD / "tear_abs" / f"testbig3{suffix}", RD / "tear_abs" / f"testbig3_b{suffix}"
    jobs = json.loads((a / "jobs.json").read_text())
    rows = []
    for j in jobs:
        ta = COL.tear_residual(str(a / f"{j['id']}_height.npy"), expected=Ea)["t"]
        tb = COL.tear_residual(str(b / f"{j['id']}_height.npy"), expected=Eb)["t"]
        rows.append(dict(id=j["id"], positive=bool(j["torn"]), chunks=len(j["chunks"]), ta=ta, tb=tb, front=v(ta),
                         two_looks=two_looks(v(ta), v(tb))))
    return dict(certify(rows), n=len(rows), rows=rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    res = dict(about=__doc__.split("\n\n")[0], criteria="docs/SDT_CORE_PLAN.md, phase 3 exit test (2026-12-08)")
    for name, sfx in (("mitsuba", ""), ("cycles", "_cycles")):
        res[name] = dict(colour=colour("test4" + sfx), coat=coat(sfx), tear=tear(sfx))
    c = res["cycles"]
    res["exit_met"] = dict(colour=all(c["colour"]["met"].values()),
                           coat=all(c["coat"]["two_looks"]["certified"].values()),
                           tear=all(c["tear"]["two_looks"]["certified"].values()))
    (OUT / "eval.json").write_text(json.dumps(res, indent=1))
    for name in ("mitsuba", "cycles"):
        r = res[name]
        print(name, "colour", {k: r["colour"][k] for k in ("coverage_90", "mean_sd", "mean_abs_err")})
        for at in ("coat", "tear"):
            for key in ("front", "two_looks"):
                x = r[at][key]
                print(f"  {at:4s} {key:9s} FA {x['false_alarm']} (up {x['false_alarm_upper95']}) det {x['detection']} "
                      f"(lo {x['detection_lower95']}) und {x['undetermined']} {x['certified']}")
    print("exit met (cycles):", res["exit_met"])


if __name__ == "__main__":
    main()
