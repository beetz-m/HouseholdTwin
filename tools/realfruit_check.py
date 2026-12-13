"""The minimal real-fruit check (docs/REAL_FRUIT_CHECK.md): freeze the twin's predictions per fruit before it is cut,
then score the outcomes against the pre-registered criteria C1-C6.

    python tools/realfruit_check.py predict FRUIT_ID       freeze the predictions for one fruit (data/realfruit/fruit.csv)
    python tools/realfruit_check.py analyze                C1-C6 over data/realfruit/outcomes.csv -> report
    python tools/realfruit_check.py dryrun [--world W]     the whole pipeline on 40 simulated fruit (SIMULATION)

Data (data/realfruit/README.md has the column definitions):
    fruit.csv        what the robot would observe, filled in before cutting
    predictions/     one frozen JSON per fruit: the twin's commit, the input row's sha256, the predictions
    outcomes.csv     what happened: outcome, peak torque, coat side, penetrometer readings, second rater

Predictions (from the twin's own belief, geometry and squeeze; colour only with --colour, since the colour model is
fitted to renders): P(clean | twist), P(torn | twist), P(needs more than L Nm) for L in LIMITS, the torque needed
(5/50/95 %), the belief's ripeness stage, P(seed coat stays in the flesh). Human twist: no torque limit up to 5 Nm.

Criteria (fixed 2026-12-13 in docs/REAL_FRUIT_CHECK.md; do not change after the first fruit):
    C1  logistic clean-vs-torn on measured stage: slope interval excludes 0 and 50 % point within 2.4-3.4
    C2  median measured / predicted torque at the measured stage within 1/3 .. 3
    C3  clean-fruit torque falls faster with stage than torn-fruit torque
    C4  squeeze stiffness vs the FEM table within a factor 1.5 at stages >= 3; per-fruit log spread within 0.08-0.35
    C5  skill of the frozen P(clean) and P(needs > 1 Nm): upper end of the bootstrap interval >= 0
    C6  share of seed coats staying in the flesh: its 95 % interval contains 0.15
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "cram"), str(ROOT / "tools")]
DATA = ROOT / "data" / "realfruit"
LIMITS = (0.1, 0.5, 1.0, 1.5)
HUMAN_MAX_NM = 5.0
N_PART = 300
KGF = 9.80665
FRUIT_COLS = ["id", "batch", "shop", "purchase_date", "days_since_purchase", "storage_temp_C", "mass_g", "length_mm",
              "diameter_mm", "diameter_stem20_mm", "photo", "squeeze1_force_N", "squeeze1_indent_mm", "squeeze2_force_N", "squeeze2_indent_mm"]
OUTCOME_COLS = ["id", "outcome", "torque_peak_Nm", "outcome_rater2", "coat_side", "pen1_kgf", "pen2_kgf", "tip_mm",
                "notes"]


# %% helpers ----------------------------------------------------------------------------------------------------------
def git_commit():
    try:
        c = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "--", "food", "cram", "tools"],
                               capture_output=True, text=True).stdout.strip()
        return c, bool(dirty)
    except OSError:
        return "unknown", True


def read_csv(path):
    with open(path, newline="") as f:
        return [{k: (v.strip() if isinstance(v, str) else v) for k, v in r.items()} for r in csv.DictReader(f)]


def fnum(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def stage_from_pen(force_N):
    """Invert the register's stage scale (penetrometer_force: 118, 46, 15, 8.3, 4.9 N at stages 1..5, log-linear)."""
    from food.avocado import STAGE_PEN
    pen = np.log(np.asarray(STAGE_PEN, float))
    return float(np.interp(-math.log(max(force_N, 1e-6)), -pen, [1, 2, 3, 4, 5]))


def stiffness(row):
    ks = []
    for i in (1, 2):
        F, d = fnum(row.get(f"squeeze{i}_force_N")), fnum(row.get(f"squeeze{i}_indent_mm"))
        if F and d and d > 0:
            ks.append((F / d, F))
    return ks


# %% the twin's predictions -------------------------------------------------------------------------------------------
def belief_for(row, colour=False, seed=0):
    import avocado_sdt as SDT
    from food import avocado_belief as AB
    node = SDT.AvocadoSDT.on_detection(f"fruit_{row['id']}", seed=seed)
    node.squeeze_instrument = "probe"                       # the bench probe: a 30 mm silicone disc, as the twin's probe
    obs = []
    for kind, col in (("length_mm", "length_mm"), ("diameter_mm", "diameter_mm"), ("mass_g", "mass_g")):
        v = fnum(row.get(col))
        if v is not None:
            obs.append(AB.Observation(kind, dict(value=v), 0.0, "bench"))
    node.perceive(obs)
    if colour and row.get("photo"):
        from food import avocado_colour as COL
        f = COL.reference_features(DATA / row["photo"])
        node.perceive([AB.Observation("skin_colour_ref", f, 0.0, f"bench photo {row['photo']}")])
    for k, F in stiffness(row):
        node.monitor_squeeze(k, F)
    return node


def twist_samples(node, rng, n=N_PART, stage=None):
    """Outcome and torque needed for a full cut and a twist without a limit, over the belief (stage fixed if given)."""
    import avocado_sdt as SDT
    from food import avocado_process as PRC
    import p1_sim_tests as T
    T._cached_profiles()
    w = node.belief.weights
    clean, T_need = [], []
    for i in rng.choice(node.belief.n, n, p=w / w.sum()):
        avo = SDT.particle_avocado(node.belief, i, 0.0)
        s = avo.p["ripeness_stage"] if stage is None else float(stage)
        if stage is not None:
            avo.p["ripeness_stage"] = s
        plane = PRC.CutPlane(0.0, 360.0)
        c = PRC.cut_round_seed(avo, plane, rng, s, 1e6)
        tw = PRC.twist_apart(avo, plane, rng, s, c.truth["coverage_deg"], 1e9)
        clean.append(tw.outcome == "halved")
        T_need.append(tw.truth["T_needed_Nm"])
    return np.array(clean), np.array(T_need)


def predict_row(row, colour=False):
    node = belief_for(row, colour, seed=int(hashlib.sha256(row["id"].encode()).hexdigest()[:6], 16))
    rng = np.random.default_rng(7)
    clean, Tn = twist_samples(node, rng)
    sep = Tn <= HUMAN_MAX_NM
    S = node.belief.summary()
    w = node.belief.weights
    return dict(
        p_clean=float(np.mean(clean & sep)), p_torn=float(np.mean(~clean & sep)),
        p_not_separated_5Nm=float(np.mean(~sep)),
        p_needs_more_than={str(L): float(np.mean(Tn > L)) for L in LIMITS},
        torque_needed_Nm=dict(p05=float(np.percentile(Tn, 5)), p50=float(np.median(Tn)), p95=float(np.percentile(Tn, 95))),
        stage=dict(mean=S["ripeness_stage"]["mean"], sd=S["ripeness_stage"]["sd"]),
        p_coat_in_flesh=float(np.sum(w * node.belief.particles["testa_flesh"]) / np.sum(w)),
        squeeze_k=[k for k, _ in stiffness(row)], colour=bool(colour), n_particles=N_PART)


def freeze(fruit_id, colour=False, force=False, fruit_csv=None, out_dir=None):
    fruit_csv = fruit_csv or DATA / "fruit.csv"
    out_dir = out_dir or DATA / "predictions"
    rows = {r["id"]: r for r in read_csv(fruit_csv)}
    row = rows[fruit_id]
    out = Path(out_dir) / f"{fruit_id}.json"
    if out.exists() and not force:
        raise SystemExit(f"{out} exists: predictions are frozen (use --force only with a written reason)")
    commit, dirty = git_commit()
    rec = dict(id=fruit_id, frozen_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"), twin_commit=commit, twin_dirty=dirty,
               input_sha256=hashlib.sha256(json.dumps(row, sort_keys=True).encode()).hexdigest(), input=row,
               prediction=predict_row(row, colour))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, indent=1))
    return rec


# %% analysis: C1-C6 --------------------------------------------------------------------------------------------------
def _logit_fit(x, y):
    from sklearn.linear_model import LogisticRegression
    m = LogisticRegression(C=1e4, max_iter=5000).fit(x[:, None], y)
    b, a = float(m.coef_[0, 0]), float(m.intercept_[0])
    return b, (-a / b if b != 0 else float("nan"))


def _boot(fn, n, B=2000, seed=0):
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(B):
        idx = rng.integers(0, n, n)
        try:
            vals.append(fn(idx))
        except Exception:  # noqa: BLE001 - a resample with one class has no fit
            continue
    v = np.array(vals, float)
    v = v[np.isfinite(v)] if v.ndim == 1 else v
    return np.percentile(v, [2.5, 97.5], axis=0) if len(v) else (np.nan, np.nan)


def model_torque_at_stage(row, stage, rng):
    node = belief_for(row)
    _, Tn = twist_samples(node, rng, n=150, stage=stage)
    return float(np.median(Tn))


def analyze(fruit_csv=None, outcomes_csv=None, pred_dir=None, out=None):
    fruit = {r["id"]: r for r in read_csv(fruit_csv or DATA / "fruit.csv")}
    outs = read_csv(outcomes_csv or DATA / "outcomes.csv")
    pred_dir = Path(pred_dir or DATA / "predictions")
    R = []
    for o in outs:
        p = pred_dir / f"{o['id']}.json"
        if not p.exists():
            raise SystemExit(f"fruit {o['id']} has an outcome but no frozen prediction")
        pr = json.loads(p.read_text())
        if pr["input_sha256"] != hashlib.sha256(json.dumps(fruit[o["id"]], sort_keys=True).encode()).hexdigest():
            raise SystemExit(f"fruit {o['id']}: the observation row changed after its prediction was frozen")
        pens = [fnum(o.get("pen1_kgf")), fnum(o.get("pen2_kgf"))]
        pens = [x for x in pens if x]
        R.append(dict(id=o["id"], outcome=o["outcome"], T=fnum(o.get("torque_peak_Nm")), coat=o.get("coat_side"),
                      rater2=o.get("outcome_rater2"), stage=stage_from_pen(np.mean(pens) * KGF) if pens else None,
                      pred=pr["prediction"], row=fruit[o["id"]]))
    rep = dict(n_fruit=len(R), criteria={})
    # C1
    sel = [r for r in R if r["outcome"] in ("clean", "torn") and r["stage"] is not None]
    x = np.array([r["stage"] for r in sel])
    y = np.array([r["outcome"] == "clean" for r in sel], float)
    c1 = dict(n=len(sel))
    if len(sel) >= 6 and 0 < y.sum() < len(y):
        b, mid = _logit_fit(x, y)
        ci = _boot(lambda i: np.array(_logit_fit(x[i], y[i])), len(x))
        c1.update(slope=b, midpoint=mid, slope_ci=[float(ci[0][0]), float(ci[1][0])],
                  midpoint_ci=[float(ci[0][1]), float(ci[1][1])])
        c1["pass"] = bool(ci[0][0] > 0 and 2.4 <= mid <= 3.4)
    else:
        c1["pass"] = None
    rep["criteria"]["C1"] = c1
    # C2
    rng = np.random.default_rng(3)
    ratios = []
    for r in R:
        if r["T"] and r["stage"] is not None and r["outcome"] in ("clean", "torn"):
            ratios.append(r["T"] / max(model_torque_at_stage(r["row"], r["stage"], rng), 1e-6))
    med = float(np.median(ratios)) if ratios else None
    rep["criteria"]["C2"] = dict(n=len(ratios), median_ratio=med, pass_=None if med is None else bool(1 / 3 <= med <= 3))
    # C3
    def slope(rs):
        xs = np.array([r["stage"] for r in rs])
        ys = np.log([r["T"] for r in rs])
        return float(np.polyfit(xs, ys, 1)[0]) if len(rs) >= 4 and np.ptp(xs) > 0 else None
    cl = [r for r in R if r["outcome"] == "clean" and r["T"] and r["stage"] is not None]
    tn = [r for r in R if r["outcome"] == "torn" and r["T"] and r["stage"] is not None]
    sc, st = slope(cl), slope(tn)
    rep["criteria"]["C3"] = dict(n_clean=len(cl), n_torn=len(tn), slope_log_torque_clean=sc, slope_log_torque_torn=st,
                                 pass_=None if sc is None or st is None else bool(sc < st))
    # C4
    from food.avocado_scm import K_TABLE
    logres, perfruit = [], []
    for r in R:
        ks = [k for k, _ in stiffness(r["row"])]
        if ks and r["stage"] is not None:
            tab = float(np.interp(r["stage"], *K_TABLE))
            lr = [math.log(k / tab) for k in ks]
            perfruit.append((r["stage"], float(np.mean(lr)), lr))
    hi = [m for s, m, _ in perfruit if s >= 3]
    within = [np.var(l, ddof=1) for _, _, l in perfruit if len(l) == 2]
    spread = None
    if len(perfruit) >= 5:
        tot = float(np.var([m for _, m, _ in perfruit], ddof=1))
        spread = math.sqrt(max(tot - (np.mean(within) / 2 if within else 0.0), 0.0))
    gm = float(math.exp(np.mean(hi))) if hi else None
    rep["criteria"]["C4"] = dict(n=len(perfruit), table_ratio_stage_ge3=gm, per_fruit_log_spread=spread,
                                 pass_=None if gm is None or spread is None else bool(1 / 1.5 <= gm <= 1.5 and 0.08 <= spread <= 0.35))
    # C5
    def skill(p, yv):
        ref = np.mean((yv.mean() - yv) ** 2)
        return 1 - np.mean((p - yv) ** 2) / ref if ref > 0 else np.nan
    c5 = {}
    pc = np.array([r["pred"]["p_clean"] / max(r["pred"]["p_clean"] + r["pred"]["p_torn"], 1e-9) for r in sel])
    if len(sel) >= 6 and 0 < y.sum() < len(y):
        lo, hi_ = _boot(lambda i: skill(pc[i], y[i]), len(y))
        c5["clean"] = dict(n=len(y), skill=float(skill(pc, y)), ci=[float(lo), float(hi_)])
    sel2 = [r for r in R if r["T"] is not None or r["outcome"] == "none"]
    y2 = np.array([(r["outcome"] == "none") or (r["T"] > 1.0) for r in sel2], float)
    p2 = np.array([r["pred"]["p_needs_more_than"]["1.0"] for r in sel2])
    if len(sel2) >= 6 and 0 < y2.sum() < len(y2):
        lo, hi_ = _boot(lambda i: skill(p2[i], y2[i]), len(y2))
        c5["needs_more_than_1Nm"] = dict(n=len(y2), skill=float(skill(p2, y2)), ci=[float(lo), float(hi_)])
    c5["pass_"] = None if not c5 else all(v["ci"][1] >= 0 for k, v in c5.items() if isinstance(v, dict))
    rep["criteria"]["C5"] = c5
    # C6
    coats = [r["coat"] for r in R if r["coat"] in ("seed", "flesh")]
    if coats:
        n, k = len(coats), sum(c == "flesh" for c in coats)
        p, z = k / n, 1.96
        den = 1 + z * z / n
        c0 = (p + z * z / (2 * n)) / den
        h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
        rep["criteria"]["C6"] = dict(n=n, share_flesh=p, ci=[c0 - h, c0 + h], pass_=bool(c0 - h <= 0.15 <= c0 + h))
    # rater agreement
    pairs = [(r["outcome"], r["rater2"]) for r in R if r["rater2"]]
    rep["rater_agreement"] = (sum(a == b for a, b in pairs) / len(pairs)) if pairs else None
    if out:
        Path(out).write_text(json.dumps(rep, indent=1, default=float))
    return rep


def print_report(rep):
    print(f"fruit: {rep['n_fruit']}   rater agreement: {rep.get('rater_agreement')}")
    for c, v in rep["criteria"].items():
        ok = v.get("pass", v.get("pass_"))
        mark = "PASS" if ok else ("n/a" if ok is None else "FAIL")
        body = {k: (round(x, 3) if isinstance(x, float) else x) for k, x in v.items() if k not in ("pass", "pass_")}
        print(f"  {c}: {mark:4s} {body}")


# %% dry run on simulated fruit ---------------------------------------------------------------------------------------
def dryrun(world="nominal", n=40, seed0=5000):
    """The whole pipeline on n simulated fruit: bench observations drawn from the twin's truth (geometry, squeeze with
    the probe's noise and the fruit's own bias), predictions frozen, outcomes and penetrometer readings from the
    world's laws. SIMULATION: it checks the pipeline and that the criteria can pass and fail, nothing about avocados."""
    import p1_sim_tests as T
    from food import avocado_process as PRC
    from food.avocado import Avocado as AvocadoModel, penetrometer_force
    from food.params import sample
    T._cached_profiles()
    d = DATA / f"dryrun_{world}"
    (d / "predictions").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed0)
    fruit, outs = [], []
    targets = np.concatenate([rng.uniform(1.2, 2.0, 8), rng.uniform(2.5, 3.5, 20), rng.uniform(3.5, 4.6, 12)])[:n]
    for j, st in enumerate(targets):
        s = seed0 + j
        hp = {k: v for k, v in sample("avocado", s).items() if not k.startswith("_")}
        hp["ripeness_stage"] = float(st)
        avo = AvocadoModel(s, overrides=hp)
        P = {k: np.array([float(hp[k])]) for k in __import__("food.avocado_belief", fromlist=["RANDOM"]).RANDOM}
        P["bruised"], P["testa_flesh"] = np.array([False]), np.array([hp["testa_adheres_to"] == "flesh"])
        from food import avocado_belief as AB
        k0 = float(AB.derived(P)["squeeze_k_N_per_mm"][0]) * float(hp.get("squeeze_fruit_bias", 1.0))
        row = dict(id=f"sim{j:02d}", batch=str(j // 10), shop="sim", purchase_date="", days_since_purchase="",
                   storage_temp_C="20", mass_g=f"{float(AB.derived(P)['mass_g'][0]) + rng.normal(0, 2):.1f}",
                   length_mm=f"{hp['length_L'] + rng.normal(0, 0.5):.1f}",
                   diameter_mm=f"{hp['diameter_D'] + rng.normal(0, 0.5):.1f}", photo="")
        for i in (1, 2):
            k = k0 * math.exp(rng.normal(0, 0.10))
            row[f"squeeze{i}_force_N"], row[f"squeeze{i}_indent_mm"] = "4.0", f"{4.0 / k:.3f}"
        fruit.append(row)
        with T.world_laws(dict(T.WORLDS[world])):
            plane = PRC.CutPlane(0.0, 360.0)
            c = PRC.cut_round_seed(avo, plane, rng, st, 1e6)
            tw = PRC.twist_apart(avo, plane, rng, st, c.truth["coverage_deg"], 1e9)
        Tn = tw.truth["T_needed_Nm"]
        oc = "none" if Tn > HUMAN_MAX_NM else ("clean" if tw.outcome == "halved" else "torn")
        pen = float(penetrometer_force(st)) * math.exp(rng.normal(0, 0.15)) / KGF
        outs.append(dict(id=row["id"], outcome=oc, torque_peak_Nm="" if oc == "none" else f"{Tn * (1 + rng.normal(0, 0.05)):.3f}",
                         outcome_rater2=oc, coat_side=hp["testa_adheres_to"], pen1_kgf=f"{pen:.3f}",
                         pen2_kgf=f"{pen * math.exp(rng.normal(0, 0.05)):.3f}", tip_mm="8", notes="SIMULATION"))
    for name, rows, cols in (("fruit.csv", fruit, FRUIT_COLS), ("outcomes.csv", outs, OUTCOME_COLS)):
        with open(d / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)
    for r in fruit:
        p = d / "predictions" / f"{r['id']}.json"
        if p.exists():
            p.unlink()
        freeze(r["id"], fruit_csv=d / "fruit.csv", out_dir=d / "predictions")
    rep = analyze(d / "fruit.csv", d / "outcomes.csv", d / "predictions", d / "report.json")
    rep["label"] = f"SIMULATION (dry run, world {world})"
    (d / "report.json").write_text(json.dumps(rep, indent=1, default=float))
    return rep


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("which", choices=["predict", "analyze", "dryrun"])
    ap.add_argument("fruit_id", nargs="?")
    ap.add_argument("--colour", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--world", default="nominal")
    a = ap.parse_args()
    if a.which == "predict":
        rec = freeze(a.fruit_id, a.colour, a.force)
        print(json.dumps(rec["prediction"], indent=1))
    elif a.which == "analyze":
        rep = analyze(out=DATA / "report.json")
        print_report(rep)
    else:
        rep = dryrun(a.world)
        print(rep["label"])
        print_report(rep)
