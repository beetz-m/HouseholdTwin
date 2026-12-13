"""Change-of-body test for paper P1 (writing/avocado-P1, section 5: "stays calibrated ... on a body it has not been
trained on"). Builds on tools/p1_sim_tests.py (same fruit, robot examination, predictions, worlds and event
definitions).

Question. A robot's outcome predictions were made good on one body (the GARMI hybrid). It gets a new body. The
explicit model recomputes its predictions from the new body's limits without any new labelled fruit; a learned
predictor knows the new body only through its features (the twist limit is one of them) and through the labelled
fruit it gets on the new body. How many labelled fruit on the new body does the learned predictor need to match the
model, and does that hold when the model's laws are wrong (the misspecified worlds)?

Bodies (all squeeze with the hybrid's probe, so the observations have the same distribution; they differ in what they
can twist):
    hybrid     source body: Fin Ray hold, Franka gripper module twist (limits from the belief's safe grip)
    rigid      counterfactual: hold and twist through a tool-changer coupling, twist capped at 1.5 Nm (the cap the
               twin's limits already use); no friction limit
    softpad    counterfactual: the hybrid with half the friction capacity in its twist grasp (twist limit x 0.5)
    pr2, hands the twin's own designs (control: their twist limits make nearly every halving stuck)
The two counterfactual bodies are simulation constructs, named as such; they are not hardware we have.

Arms on the target body's 200 test fruit (seeds 3000-3199), per world and event, label draws repeated R times:
    model            the robot's own prediction with the target body's limits (no labels)
    model+cal k      Platt recalibration on k labelled target fruit
    learned_src      logistic regression on 150 labelled hybrid fruit, applied to the target body
    learned_src+k    the same plus k labelled target fruit, with a body indicator
    learned_tgt k    k labelled target fruit only
Scores: expected Brier against the true probabilities (simulation knows every route's outcome), and the skill
against the target's base rate. Events whose target base rate is below 0.05 or above 0.95 are flagged degenerate.

    ~/.virtualenvs/cramera-assist/bin/python tools/p1_body_transfer.py rows [--workers 14]
    ~/.virtualenvs/cramera-assist/bin/python tools/p1_body_transfer.py score
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT), str(ROOT / "cram")]
OUT = ROOT / "data" / "p1"
BODIES = {"hybrid": ("hybrid", None), "rigid": ("hybrid", "rigid"), "softpad": ("hybrid", "softpad"),
          "pr2": ("pr2", None), "hands": ("hands", None)}
TRAIN = list(range(2000, 2150))
TEST = list(range(3000, 3200))
KS = (10, 25, 50)


def one_body(args):
    """p1_sim_tests.one_fruit for a body: the counterfactual bodies change only the twist limit."""
    seed, body = args
    import p1_sim_tests as T
    design, kind = BODIES[body]
    raw = getattr(T.limits_of, "_raw", T.limits_of)
    T.limits_of = raw
    if kind is not None:
        def limits_of(node, d):
            L = raw(node, d)
            if kind == "rigid":
                L["twist"] = 1.5
            elif kind == "softpad":
                L["twist"] = 0.5 * L["twist"]
            return L
        limits_of._raw = raw
        T.limits_of = limits_of
    r = T.one_fruit((seed, design))
    r["body"] = body
    return r


def run_rows(a):
    OUT.mkdir(parents=True, exist_ok=True)
    rows, t0 = [], time.time()
    for body in a.bodies.split(","):
        jobs = [(s, body) for s in TRAIN + TEST]
        # one pool per body: the limits patch is per process
        with ProcessPoolExecutor(a.workers) as ex:
            for i, r in enumerate(ex.map(one_body, jobs, chunksize=4)):
                rows.append(r)
                if (i + 1) % 50 == 0:
                    print(f"  {body}: {i + 1}/{len(jobs)} ({time.time() - t0:.0f} s)", flush=True)
        (OUT / "body_rows.json").write_text(json.dumps(rows))
    print(f"rows: {len(rows)} in {time.time() - t0:.0f} s")


def score(reps=20):
    import p1_sim_tests as T
    rows = json.loads((OUT / "body_rows.json").read_text())
    T._clean_features(rows)
    by = {b: {"train": [r for r in rows if r["body"] == b and r["seed"] < 3000],
              "test": [r for r in rows if r["body"] == b and r["seed"] >= 3000]} for b in {r["body"] for r in rows}}
    src = by["hybrid"]["train"]
    worlds = list(rows[0]["truth"])
    out = {}
    for b in sorted(by):
        te, tr_t = by[b]["test"], by[b]["train"]
        Fte = np.array([r["features"] for r in te])
        for w in worlds:
            for ev in T.EVENTS:
                q = np.array([r["truth"][w][ev] for r in te])
                ref = T.exp_brier(np.full(len(q), q.mean()), q)
                pm = np.array([r["pred"][ev] for r in te])
                res = dict(base_rate=float(q.mean()), brier_ref=ref, degenerate=bool(q.mean() < 0.05 or q.mean() > 0.95),
                           model=T.exp_brier(pm, q))
                acc = {}
                for rep in range(reps):
                    rng = np.random.default_rng(1000 * rep + 11)
                    y_src = np.array([rng.random() < r["truth"][w][ev] for r in src], float)
                    X_src = np.array([r["features"] for r in src])
                    p = T.fit_predict(X_src, y_src, Fte)
                    acc.setdefault("learned_src", []).append(T.exp_brier(p, q))
                    for k in KS:
                        idx = rng.choice(len(tr_t), k, replace=False)
                        tk = [tr_t[i] for i in idx]
                        y_t = np.array([rng.random() < r["truth"][w][ev] for r in tk], float)
                        X_t = np.array([r["features"] for r in tk])
                        Xc = T.logit(np.array([r["pred"][ev] for r in tk]))[:, None]
                        acc.setdefault(f"model+cal {k}", []).append(
                            T.exp_brier(T.fit_predict(Xc, y_t, T.logit(pm)[:, None]), q))
                        acc.setdefault(f"learned_tgt {k}", []).append(T.exp_brier(T.fit_predict(X_t, y_t, Fte), q))
                        Xa = np.vstack([np.column_stack([X_src, np.zeros(len(X_src))]), np.column_stack([X_t, np.ones(k)])])
                        ya = np.concatenate([y_src, y_t])
                        acc.setdefault(f"learned_src+{k}", []).append(
                            T.exp_brier(T.fit_predict(Xa, ya, np.column_stack([Fte, np.ones(len(Fte))])), q))
                for name, v in acc.items():
                    res[name] = float(np.mean(v))
                res["skill"] = {name: (1 - res[name] / ref) if ref > 1e-9 else None
                                for name in ["model"] + list(acc)}
                out[f"{b}/{w}/{ev}"] = res
    meta = dict(label="SIMULATED", bodies={k: v[1] or v[0] for k, v in BODIES.items()}, train=[TRAIN[0], TRAIN[-1]],
                test=[TEST[0], TEST[-1]], ks=KS, reps=reps, events=T.EVENTS, worlds=worlds)
    (OUT / "body_scores.json").write_text(json.dumps(dict(meta=meta, scores=out), indent=1))
    cols = ["model", "model+cal 10", "learned_src", "learned_src+10", "learned_src+25", "learned_tgt 25", "learned_tgt 50"]
    print(f"{'body/world/event':36s} {'rate':>5s} " + " ".join(f"{c:>15s}" for c in cols) + "   (Brier; lower is better)")
    for key, r in out.items():
        flag = " deg" if r["degenerate"] else ""
        print(f"{key:36s} {r['base_rate']:5.2f} " + " ".join(f"{r[c]:15.3f}" for c in cols) + flag)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("which", choices=["rows", "score"])
    ap.add_argument("--bodies", default="hybrid,rigid,softpad,pr2,hands")
    ap.add_argument("--workers", type=int, default=14)
    a = ap.parse_args()
    if a.which == "rows":
        run_rows(a)
    else:
        score()
