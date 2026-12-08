"""Two simulation tests for paper P1 (ResearchSpace writing/avocado-P1/problem-statement.md, section 6).

Warranted self-prediction: before the cut, the robot states P(stuck) and P(torn) for halving and for quartering. The
statements are scored by the expected Brier score against the true probabilities of the fruit (simulation knows them,
so every route's outcome is observable, also for fruit the robot would decline), as a skill score against the base
rate of the test fruit.

Test M (misspecified twin). The robot's model (food/avocado_process laws over food/avocado_materials, register values)
is fixed. The world draws fruit from the same register but runs the halving and quartering laws with perturbed
constants of the ILLUSTRATIVE interface entries (late / early release: the interface softens 0.6 stage later / earlier
and its ripe strength is x1.5 / /1.5), or with a different law: 'logistic_A' runs the twin's former laws (hypothesis A:
power-law interface, an independent logistic draw of clean/torn at clean_twist_stage, torn strength min(tau_f,
1.5 tau_i); phase A of docs/SIM_FRAMEWORK_PLAN.md, 2026-12-08). Arms on the same 200 test fruit:
    model       the robot's imagined probabilities over its belief (as cram/avocado_vignette_run p_halving /
                p_quartering, same sample sizes)
    model+cal   the model's probabilities recalibrated (Platt: logistic regression on logit p) on N labelled fruit
    learned     logistic regression from the robot's own observations (mean log squeeze stiffness, number of presses,
                its twist limit) to the outcome, trained on N and on 3N labelled fruit
    base rate   the test fruit's mean true probability (skill 0 by definition)
A labelled fruit gives one Bernoulli outcome per event and route (more than a real trial gives: one route per fruit;
generous to the learned arms and to the calibration layer alike). Label draws are repeated R times.

Test D (declined fruit). Over the recorded benchmark runs (data/benchmark/<arm>/<design>/<seed>.json): for each fruit
the robot declined, the true probabilities of each route on that fruit with the robot's limits (truth.p_halve,
p_quarter, n_ref 240, computed at the stage of the final decision), whether the decision rule on the truth would have
accepted a route (an unnecessary decline) and the expected stuck / torn events the decline avoided.

Simplifications (stated): the squeeze force is the belief's own choice (node.squeeze_force), not the knowledge base's
AdmissibleSqueeze; the twist limit uses the belief's safe grip (node.safe_grip), not the AdmissibleGrip query; no
colour look; no waiting. Event definitions are identical for robot and world (those of vignette_bench.true_probabilities).

    ~/.virtualenvs/cramera-assist/bin/python tools/p1_sim_tests.py misspec [--train 150 --test 200 --designs hybrid,hands]
    ~/.virtualenvs/cramera-assist/bin/python tools/p1_sim_tests.py declined
Writes data/p1/*.json and prints tables.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "cram"))
OUT = ROOT / "data" / "p1"

WORLDS = {
    "nominal": {},
    "late_release": {"interface_softening_stage": 2.8, "interface_strength_ripe": 6.0},    # releases later, clings harder
    "early_release": {"interface_softening_stage": 1.6, "interface_strength_ripe": 2.67},  # earlier, clings less
    "logistic_A": {"_release_law": "logistic_A"},     # the former laws (hypothesis A) at their register values
}
EVENTS = ["halve_stuck", "halve_torn", "quarter_stuck", "quarter_torn"]
N_HALVE, N_QUARTER, N_TRUTH = 120, 80, 240


@contextlib.contextmanager
def world_laws(patch):
    from food import avocado_materials as MAT
    from food import params as PR
    patch = dict(patch)
    law = patch.pop("_release_law", "competition")
    old = {k: PR.AVOCADO[k] for k in patch}
    try:
        for k, v in patch.items():
            PR.AVOCADO[k] = (old[k][0], v) + tuple(old[k][2:])
        with MAT.release_law(law):
            yield
    finally:
        PR.AVOCADO.update(old)


_PROFILES = {}


def _cached_profiles():
    """plane_profile is deterministic in (fruit, plane azimuth, n) and takes ~99 % of a halving's time: memoize it
    per fruit object (the object is kept in the cache, so its id is not reused)."""
    from food import avocado_process as PRC
    from food import avocado_vignette as V
    if getattr(PRC.plane_profile, "_cached", False):
        return
    raw = PRC.plane_profile

    def plane_profile(avo, plane, n=360):
        key = (id(avo), round(float(plane.azimuth_deg), 9), n)
        hit = _PROFILES.get(key)
        if hit is None:
            if len(_PROFILES) > 20000:
                _PROFILES.clear()
            hit = _PROFILES[key] = (avo, raw(avo, plane, n))
        return tuple(np.array(x, copy=True) for x in hit[1])
    plane_profile._cached = True
    PRC.plane_profile = V.plane_profile = plane_profile


def outcomes(avo, stage, limits, rng, n_h, n_q):
    """Fractions of the four events over n_h halvings and n_q quarterings of ``avo`` (vignette_bench definitions)."""
    from food import avocado_process as PRC
    from food import avocado_vignette as V
    _cached_profiles()
    hs = ht = 0
    for _ in range(n_h):
        plane = PRC.CutPlane(0.0, 360.0)
        c = PRC.cut_round_seed(avo, plane, rng, stage, limits.get("cut", 40.0))
        tw = PRC.twist_apart(avo, plane, rng, stage, plane.coverage_deg, limits.get("twist", 1.5)) if c.ok else None
        hs += (not c.ok) or (tw is not None and not tw.ok)
        ht += tw is not None and tw.outcome == "halved_torn"
    qs = qt = 0
    for _ in range(n_q):
        plane = PRC.CutPlane(0.0, 360.0)
        c = PRC.cut_round_seed(avo, plane, rng, stage, limits.get("cut", 40.0))
        c2 = V.quarter_cut(avo, plane, rng, stage, limits.get("cut", 40.0)) if c.ok else None
        if c2 is None or not c2.ok:
            qs += 1
            continue
        outs = [V.pull_quarter(avo, rng, stage, i, T_max=limits.get("twist", 1.0), plane=plane,
                               removed=tuple(range(i))) for i in range(3)]
        qs += any(o.outcome == "stuck" for o in outs)
        qt += any(o.outcome == "torn" for o in outs)
    return dict(halve_stuck=hs / max(n_h, 1), halve_torn=ht / max(n_h, 1),
                quarter_stuck=qs / max(n_q, 1), quarter_torn=qt / max(n_q, 1))


def true_squeeze(hp, force, inst, rng):
    """The fruit's response to a press (as cram/avocado_pr2_demo.TrueAvocado.squeeze)."""
    from food import avocado_belief as AB
    from food.end_effector import bruise_force, squeeze_reading
    P = {k: np.array([float(hp[k])]) for k in AB.RANDOM}
    P["bruised"] = np.array([False])
    P["testa_flesh"] = np.array([hp["testa_adheres_to"] == "flesh"])
    D = AB.derived(P)
    k0 = float(D["squeeze_k_N_per_mm"][0])
    bf = float(bruise_force(D["penetrometer_N"], D["flesh_E_MPa"], P["diameter_D"], inst)[0])
    return squeeze_reading(inst, force, k0, rng), force > bf


def limits_of(node, design):
    """The robot's caps under its belief (cram/avocado_kitchen.ee_limits, with the belief's safe grip)."""
    from food import end_effector as EE
    D = EE.DESIGNS[design]
    r = node.belief.summary()["diameter_D"]["mean"] * 0.5e-3
    twist = min([1.5] + [EE.grasp_capacity(D[role], bruise_N=node.safe_grip(D[role]), r_m=r)[1]
                         for role in ("hold", "twist")])
    return dict(cut=min(40.0, EE.tool_capacity(D["knife"])), twist=twist, spoon=min(25.0, EE.tool_capacity(D["spoon"])))


def one_fruit(args):
    """Robot examines fruit ``seed`` with ``design``, predicts; each world's true probabilities with its limits."""
    seed, design = args
    import avocado_sdt as SDT
    from food import end_effector as EE
    from food.avocado import Avocado as AvocadoModel
    from food.params import sample
    hp = {k: v for k, v in sample("avocado", seed).items() if not k.startswith("_")}
    stage = float(hp["ripeness_stage"])
    node = SDT.AvocadoSDT.on_detection("avocado", seed=seed)
    inst = EE.DESIGNS[design]["squeeze"]
    node.squeeze_instrument = inst
    node.ee_limits = limits_of(node, design)
    srng = np.random.default_rng(seed + 11)
    ks, bruised = [], False
    for _ in range(2):
        force, _p = node.squeeze_force()
        if force is None:
            break
        k, b = true_squeeze(hp, force, inst, srng)
        bruised |= b
        node.monitor_squeeze(k, force)
        ks.append(k)
        node.ee_limits = limits_of(node, design)
        if node.belief.summary()["ripeness_stage"]["sd"] < 0.35:
            break
    L = node.ee_limits
    S = node.belief.summary()["ripeness_stage"]
    # the robot's predictions: the same events over its belief (avocado_vignette_run sample sizes)
    rng = np.random.default_rng(seed)
    w = node.belief.weights
    idx_h = rng.choice(node.belief.n, N_HALVE, p=w / w.sum())
    idx_q = rng.choice(node.belief.n, N_QUARTER, p=w / w.sum())
    acc = dict.fromkeys(EVENTS, 0.0)
    avos = {}
    part = lambda i: avos.setdefault(int(i), SDT.particle_avocado(node.belief, i, 0.0))  # noqa: E731
    for i in idx_h:
        avo = part(i)
        o = outcomes(avo, avo.p["ripeness_stage"], L, rng, 1, 0)
        acc["halve_stuck"] += o["halve_stuck"]
        acc["halve_torn"] += o["halve_torn"]
    for i in idx_q:
        avo = part(i)
        o = outcomes(avo, avo.p["ripeness_stage"], L, rng, 0, 1)
        acc["quarter_stuck"] += o["quarter_stuck"]
        acc["quarter_torn"] += o["quarter_torn"]
    pred = dict(halve_stuck=acc["halve_stuck"] / N_HALVE, halve_torn=acc["halve_torn"] / N_HALVE,
                quarter_stuck=acc["quarter_stuck"] / N_QUARTER, quarter_torn=acc["quarter_torn"] / N_QUARTER)
    truth = {}
    true_avo = AvocadoModel(seed, overrides=hp)
    for wname, patch in WORLDS.items():
        with world_laws(patch):
            truth[wname] = outcomes(true_avo, stage, L, np.random.default_rng(seed + 99), N_TRUTH, N_TRUTH)
    feats = [float(np.mean(np.log(ks))) if ks else 0.0, float(len(ks)), float(L["twist"])]
    return dict(seed=seed, design=design, stage=stage, belief_mean=float(S["mean"]), belief_sd=float(S["sd"]),
                presses=len(ks), squeeze_bruised=bool(bruised), limits=L, features=feats, pred=pred, truth=truth)


# %% scoring -------------------------------------------------------------------------------------------------------
def exp_brier(p, q):
    """Expected Brier score of forecasts p for outcomes Y ~ Bernoulli(q)."""
    return float(np.mean((p - q) ** 2 + q * (1 - q)))


def logit(p, eps=1e-3):
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))


def fit_predict(Xtr, ytr, Xte):
    """Logistic regression (sklearn, mild L2); constant base rate when the labels have one class."""
    from sklearn.linear_model import LogisticRegression
    if ytr.min() == ytr.max():
        return np.full(len(Xte), (ytr.mean() * len(ytr) + 0.5) / (len(ytr) + 1))
    m = LogisticRegression(C=10.0, max_iter=2000)
    m.fit(Xtr, ytr)
    return m.predict_proba(Xte)[:, 1]


def _clean_features(rows):
    """A stiffness reading can come out <= 0 (Gaussian relative noise above ~30 % for a 1 N hand press), so its log
    is NaN. A learned predictor sees that reading too: NaN -> the column's minimum - 1, plus an indicator column."""
    F = np.array([r["features"] for r in rows], float)
    bad = ~np.isfinite(F[:, 0])
    F[bad, 0] = np.nanmin(F[:, 0]) - 1.0 if (~bad).any() else 0.0
    F = np.column_stack([F, bad.astype(float)])
    for r, f in zip(rows, F):
        r["features"] = f.tolist()
    return int(bad.sum())


def score_misspec(rows, n_train, n_test, reps=20):
    out = {"_invalid_readings": _clean_features(rows)}
    designs = sorted({r["design"] for r in rows})
    for d in designs:
        R = sorted([r for r in rows if r["design"] == d], key=lambda r: r["seed"])
        tr_all = [r for r in R if r["seed"] < 3000]
        te = [r for r in R if r["seed"] >= 3000][:n_test]
        Fte = np.array([r["features"] for r in te])
        for wname in WORLDS:
            for ev in EVENTS:
                q = np.array([r["truth"][wname][ev] for r in te])
                p_model = np.array([r["pred"][ev] for r in te])
                ref = exp_brier(np.full(len(q), q.mean()), q)
                res = dict(n_test=len(te), base_rate=float(q.mean()), brier_ref=ref,
                           model=dict(brier=exp_brier(p_model, q)))
                for name, n in (("model+cal", n_train // 3), ("learned_N", n_train // 3), ("learned_3N", n_train)):
                    vals = []
                    for rep in range(reps):
                        rng = np.random.default_rng(1000 * rep + 7)
                        tr = [tr_all[i] for i in rng.choice(len(tr_all), n, replace=False)]
                        y = np.array([rng.random() < r["truth"][wname][ev] for r in tr], dtype=float)
                        if name == "model+cal":
                            Xtr = logit(np.array([r["pred"][ev] for r in tr]))[:, None]
                            p = fit_predict(Xtr, y, logit(p_model)[:, None])
                        else:
                            p = fit_predict(np.array([r["features"] for r in tr]), y, Fte)
                        vals.append(exp_brier(p, q))
                    res[name] = dict(brier=float(np.mean(vals)), brier_sd=float(np.std(vals)), n_labelled=n)
                for k in ("model", "model+cal", "learned_N", "learned_3N"):
                    res[k]["skill"] = (1 - res[k]["brier"] / ref) if ref > 1e-9 else None
                out[f"{d}/{wname}/{ev}"] = res
    return out


def run_misspec(a):
    seeds = list(range(2000, 2000 + a.train)) + list(range(3000, 3000 + a.test))
    jobs = [(s, d) for d in a.designs.split(",") for s in seeds]
    OUT.mkdir(parents=True, exist_ok=True)
    raw = OUT / "misspec_rows.json"
    t0 = time.time()
    rows = []
    with ProcessPoolExecutor(a.workers) as ex:
        for i, r in enumerate(ex.map(one_fruit, jobs, chunksize=4)):
            rows.append(r)
            if (i + 1) % 50 == 0:
                print(f"  {i + 1}/{len(jobs)} fruit ({time.time() - t0:.0f} s)", flush=True)
    raw.write_text(json.dumps(rows))
    sc = score_misspec(rows, a.train, a.test)
    meta = dict(worlds=WORLDS, events=EVENTS, n_halve=N_HALVE, n_quarter=N_QUARTER, n_truth=N_TRUTH,
                train_seeds=[2000, 2000 + a.train - 1], test_seeds=[3000, 3000 + a.test - 1], seconds=time.time() - t0,
                label="SIMULATED")
    (OUT / "misspec_scores.json").write_text(json.dumps(dict(meta=meta, scores=sc), indent=1))
    print_misspec(sc)


def print_misspec(sc):
    print(f"\n{'design/world/event':42s} {'rate':>5s} {'model':>7s} {'m+cal':>7s} {'lrnN':>7s} {'lrn3N':>7s}   (Brier skill)")
    for key, r in sc.items():
        if key.startswith("_"):
            print(f"{key}: {r}")
            continue
        f = lambda k: "   n/a" if r[k]["skill"] is None else f"{r[k]['skill']:7.2f}"  # noqa: E731
        print(f"{key:42s} {r['base_rate']:5.2f} {f('model')} {f('model+cal')} {f('learned_N')} {f('learned_3N')}")


# %% test D ------------------------------------------------------------------------------------------------------------
def rule_ok(p):
    return p["stuck"] <= 0.05 and p["torn"] <= 0.6


def run_declined(a):
    base = ROOT / "data" / "benchmark"
    out = {}
    for arm in ("krrbool", "krr3v", "krr3vr", "krr3vn", "krr3vd"):
        for design in ("hybrid", "hands"):
            d = base / arm / design
            if not d.is_dir():
                continue
            recs = [json.loads(f.read_text()) for f in sorted(d.glob("[0-9]*.json"))]
            dec = [r for r in recs if r.get("route") is None]
            rows = []
            for r in dec:
                t = r["truth"]
                ph, pq = t["p_halve"], t["p_quarter"]
                would = "halve" if rule_ok(ph) else ("quarter" if rule_ok(pq) else None)
                ref_route = "halve" if would == "halve" else "quarter"   # what acting would most plausibly have been
                p = ph if ref_route == "halve" else pq
                oph, opq = t.get("p_halve_oracle"), t.get("p_quarter_oracle")
                would_oracle = (("halve" if rule_ok(oph) else ("quarter" if rule_ok(opq) else None))
                                if oph else "n/a")
                rows.append(dict(seed=r["seed"], rule_on_truth=would, rule_on_truth_oracle=would_oracle,
                                 p_halve=ph, p_quarter=pq,
                                 avoided_stuck=p["stuck"], avoided_torn=p["torn"],
                                 robot_estimates={rt: {k: v.get("estimate") for k, v in (r.get("route_verdicts") or {}).get(rt, {}).items()}
                                                  for rt in ("halve", "quarter")}))
            n_unnec = sum(x["rule_on_truth"] is not None for x in rows)
            n_unnec_or = sum(x["rule_on_truth_oracle"] not in (None, "n/a") for x in rows)
            has_or = any(x["rule_on_truth_oracle"] != "n/a" for x in rows)
            out[f"{arm}/{design}"] = dict(
                fruit=len(recs), declined=len(dec), unnecessary=n_unnec, justified=len(dec) - n_unnec,
                unnecessary_oracle_limits=n_unnec_or if has_or else None,
                expected_stuck_avoided=round(sum(x["avoided_stuck"] for x in rows), 2),
                expected_torn_avoided=round(sum(x["avoided_torn"] for x in rows), 2),
                expected_stuck_avoided_justified=round(sum(x["avoided_stuck"] for x in rows if x["rule_on_truth"] is None), 2),
                rows=rows)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "declined.json").write_text(json.dumps(dict(label="SIMULATED", source="data/benchmark", arms=out), indent=1))
    print(f"{'arm/design':18s} {'fruit':>5s} {'decl':>5s} {'unnec':>6s} {'just':>5s} {'E[stuck] avoided':>17s} {'E[torn] avoided':>16s} {'unnec(oracle lim)':>18s}")
    for k, v in out.items():
        print(f"{k:18s} {v['fruit']:5d} {v['declined']:5d} {v['unnecessary']:6d} {v['justified']:5d} "
              f"{v['expected_stuck_avoided']:17.2f} {v['expected_torn_avoided']:16.2f} {str(v['unnecessary_oracle_limits']):>18s}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("which", choices=["misspec", "declined", "score"])
    ap.add_argument("--train", type=int, default=150)
    ap.add_argument("--test", type=int, default=200)
    ap.add_argument("--designs", default="hybrid,hands")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    if a.which == "misspec":
        run_misspec(a)
    elif a.which == "declined":
        run_declined(a)
    else:
        rows = json.loads((OUT / "misspec_rows.json").read_text())
        print_misspec(score_misspec(rows, a.train, a.test))
