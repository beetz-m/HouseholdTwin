"""Coherence baseline (SDT core plan, phase 0): the disconnected stack, before the beliefs are merged.

The twin has two beliefs about one fruit: A = food/avocado_belief.AvocadoBelief (particle filter over the register)
and B = food/avocado_emulation.FruitBelief (causal-model latents x population laws). Hypothesis "coherence" (paper
draft §1, avocado-krr/02): one canonical model removes contradictions between views. This script measures the
contradictions of today's disconnected stack, so the merged core can be compared against it.

World: HiddenFruit with the twin's coded laws (food/avocado_scm.CODE_LAWS), one fruit per seed. Both beliefs get the
SAME evidence, mapped into each one's observation format:
    E1 squeeze at 2 N (probe): stiffness k            -> A: squeeze{k, force_N}; B: SqueezeTest{k}
    E2 twist (T_max 1.5 N*m) if not stuck: clean/torn  -> A: twist{clean}; B: TwistApart{outcome, T_peak}
    E3 spoon pitting if not stuck: seed coat seen     -> A: testa_seen{seen}; B: RemoveSeed{..., testa_visible}
(the twist torque goes to both; A's twist model uses it only for clean twists. The seed-adhesion and torque laws are
 numerically identical in A and B under the coded laws; the views differ in their measurement idealizations, see the
 ablation flags and docs/ABSTRACTION_LEDGER.md. B also sees the cut and pitting forces, which A has no model for.)

Cross-view questions, asked of both after each evidence step, and the contradiction criteria (fixed before running):
    Q1 ripeness now          contradiction if the two 90 % intervals are disjoint
    Q2 P(clean | twist)      contradiction if |P_A - P_B| > 0.2, or the two sit on opposite sides of 0.8
                             (the route rule's 'clean enough to halve' threshold, ILLUSTRATIVE)
    Q3 P(coat stays in flesh) contradiction if |P_A - P_B| > 0.2
Also scored against the hidden truth: coverage of Q1's 90 % interval, Brier scores of Q2 (on fruit that were twisted)
and Q3.

    ~/.virtualenvs/cramera-assist/bin/python tools/coherence_baseline.py [--fruit 60] [--out data/coherence/baseline.json]
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from food import avocado_belief as AB  # noqa: E402
from food import avocado_emulation as EM  # noqa: E402
from food import avocado_process as PRC  # noqa: E402
from food import avocado_scm as M  # noqa: E402

T_MAX = 1.5
PMEAN = None


def wq(x, w, q):
    o = np.argsort(x)
    c = np.cumsum(w[o])
    return float(x[o][min(np.searchsorted(c, q), len(c) - 1)])


def ask_A(a: AB.AvocadoBelief):
    st, w = a.particles["ripeness_stage"], a.weights
    pc = np.array([PRC.p_clean_twist(x) for x in st])
    return dict(ripe=dict(mean=float(np.sum(w * st)), lo=wq(st, w, 0.05), hi=wq(st, w, 0.95)),
                p_clean=float(np.sum(w * pc)), p_coat_flesh=float(np.sum(w * a.particles["testa_flesh"])))


def ask_B(b: EM.FruitBelief):
    lat = b.latents()
    m, sd = lat["ripeness"]["mean"], lat["ripeness"]["sd"]
    pr = b.predict("TwistApart", dict(T_max_Nm=T_MAX))
    pcl, ptn = pr.get("clean", dict(p=0.0))["p"], pr.get("torn", dict(p=0.0))["p"]
    return dict(ripe=dict(mean=m, lo=m - 1.645 * sd, hi=m + 1.645 * sd),
                p_clean=pcl / max(pcl + ptn, 1e-12), p_coat_flesh=lat["p_coat_stays_in_flesh"])


def compare(qa, qb):
    ra, rb = qa["ripe"], qb["ripe"]
    return dict(q1=ra["hi"] < rb["lo"] or rb["hi"] < ra["lo"],
                q2=abs(qa["p_clean"] - qb["p_clean"]) > 0.2 or ((qa["p_clean"] >= 0.8) != (qb["p_clean"] >= 0.8)),
                q3=abs(qa["p_coat_flesh"] - qb["p_coat_flesh"]) > 0.2,
                d_ripe=abs(ra["mean"] - rb["mean"]), d_clean=abs(qa["p_clean"] - qb["p_clean"]),
                d_coat=abs(qa["p_coat_flesh"] - qb["p_coat_flesh"]))


ABL = dict(b_geom="truth", b_cut=True, a_geom_truth=False, no_torque=False)


def run_fruit(i, th, pop, nA):
    world = EM.HiddenFruit.draw(th, i, register_seed=10000 + i)
    A = AB.AvocadoBelief.prior(n=nA, seed=1000 + i)
    if ABL["a_geom_truth"]:                                  # ablation: A knows the true geometry, as B does
        from food import params as PR
        p = PR.sample("avocado", 10000 + i)
        for k in ("seed_length", "seed_width_ratio", "diameter_D", "skin_thickness", "length_L", "neck"):
            A.particles[k][:] = p[k]
    B = EM.FruitBelief(pop, world.geom if ABL["b_geom"] == "truth" else EM.geometry(PMEAN))
    rng = np.random.default_rng(i)
    rec = dict(fruit=i, truth=dict(s0=world.s0, coat=world.coat), steps=[])

    def snap(label, extra=None):
        qa, qb = ask_A(A), ask_B(B)
        truth_s = world.s
        rec["steps"].append(dict(after=label, A=qa, B=qb, cmp=compare(qa, qb), truth_s=truth_s,
                                 cover_A=qa["ripe"]["lo"] <= truth_s <= qa["ripe"]["hi"],
                                 cover_B=qb["ripe"]["lo"] <= truth_s <= qb["ripe"]["hi"], **(extra or {})))

    snap("prior")
    br, obs = world.step("SqueezeTest", dict(F_max_N=2.0, instrument="probe"))
    B.observe("SqueezeTest", dict(F_max_N=2.0, instrument="probe"), obs)
    A.observe(AB.Observation("squeeze", dict(k=obs["k"], force_N=2.0, instrument="probe"), 0.0, "sim"), rng)
    snap("squeeze")
    br, obs = world.step("CutRoundSeed", dict(F_max_N=40.0))
    if ABL["b_cut"]:
        B.observe("CutRoundSeed", dict(F_max_N=40.0), obs)   # A has no cut model without blade depths
    if br != "scored":
        rec["stopped"] = f"cut {br}"
        return rec
    br, obs = world.step("TwistApart", dict(T_max_Nm=T_MAX))
    if ABL["no_torque"] and obs.get("T_peak") is not None:   # ablation: neither belief uses the torque value
        obs = dict(obs, T_peak=1.0)
    B.observe("TwistApart", dict(T_max_Nm=T_MAX), obs)
    if br == "stuck":
        rec["stopped"] = "twist stuck"
        return rec
    clean = obs["outcome"] == "clean"
    T_A = None if ABL["no_torque"] else (obs.get("T_peak") if clean else None)
    A.observe(AB.Observation("twist", dict(clean=clean, T_Nm=T_A), 0.0, "sim"), rng)
    snap("twist", dict(twist=br))
    br, obs = world.step("RemoveSeed", dict(method="spoon", F_max_N=25.0))
    B.observe("RemoveSeed", dict(method="spoon", F_max_N=25.0), obs)
    if br == "stuck":
        rec["stopped"] = "pit stuck"
        return rec
    A.observe(AB.Observation("testa_seen", dict(seen=bool(obs["testa_visible"])), 0.0, "sim"), rng)
    snap("pit", dict(pit=br))
    return rec


def summarise(recs):
    out = {}
    for label in ("prior", "squeeze", "twist", "pit"):
        S = [s for r in recs for s in r["steps"] if s["after"] == label]
        if not S:
            continue
        out[label] = dict(n=len(S), contradictions=dict(
            q1_ripeness=sum(s["cmp"]["q1"] for s in S), q2_clean=sum(s["cmp"]["q2"] for s in S),
            q3_coat=sum(s["cmp"]["q3"] for s in S), any=sum(any(s["cmp"][k] for k in ("q1", "q2", "q3")) for s in S)),
            mean_abs_diff=dict(ripeness=round(float(np.mean([s["cmp"]["d_ripe"] for s in S])), 3),
                               p_clean=round(float(np.mean([s["cmp"]["d_clean"] for s in S])), 3),
                               p_coat=round(float(np.mean([s["cmp"]["d_coat"] for s in S])), 3)),
            coverage_90=dict(A=round(float(np.mean([s["cover_A"] for s in S])), 3),
                             B=round(float(np.mean([s["cover_B"] for s in S])), 3)))
    tw = [(r, s) for r in recs for s in r["steps"] if s["after"] == "squeeze"]
    tw = [(r, s) for r, s in tw if any(t.get("twist") for t in r["steps"])]
    if tw:
        y = np.array([[t for t in r["steps"] if t.get("twist")][0]["twist"] == "clean" for r, _ in tw], float)
        out["brier_clean_before_twist"] = dict(n=len(tw), A=round(float(np.mean((np.array([s["A"]["p_clean"] for _, s in tw]) - y) ** 2)), 4),
                                               B=round(float(np.mean((np.array([s["B"]["p_clean"] for _, s in tw]) - y) ** 2)), 4))
    pit = [(r, s) for r in recs for s in r["steps"] if s["after"] == "pit"]
    if pit:
        y = np.array([r["truth"]["coat"] == "flesh" for r, _ in pit], float)
        out["brier_coat_after_pit"] = dict(n=len(pit), A=round(float(np.mean((np.array([s["A"]["p_coat_flesh"] for _, s in pit]) - y) ** 2)), 4),
                                           B=round(float(np.mean((np.array([s["B"]["p_coat_flesh"] for _, s in pit]) - y) ** 2)), 4))
    out["stopped"] = {k: sum(r.get("stopped") == k for r in recs) for k in sorted({r.get("stopped") for r in recs if r.get("stopped")})}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--fruit", type=int, default=60)
    ap.add_argument("--nA", type=int, default=3000)
    ap.add_argument("--out", default=str(ROOT / "data" / "coherence" / "baseline.json"))
    ap.add_argument("--b-geom", choices=("truth", "prior"), default="truth",
                    help="ablation: B on the true geometry (as the code was) or on the register's prior-mean geometry")
    ap.add_argument("--no-b-cut", action="store_true", help="ablation: B does not see the cut force (A has no cut model)")
    ap.add_argument("--torque-sd", type=float, default=None,
                    help="ablation: log-sd of the twist-torque reading in world and B (A assumes 0.3, B 0.05)")
    ap.add_argument("--squeeze-sd", type=float, default=None,
                    help="ablation: log-sd of the squeeze stiffness reading in world and B (B 0.10; A ~0.2 relative)")
    ap.add_argument("--perc", type=float, default=None,
                    help="ablation: outcome misperception rate in world and B (B 0.05; A assumes 0)")
    ap.add_argument("--a-geom-truth", action="store_true", help="ablation: A's particles get the true geometry")
    ap.add_argument("--no-torque", action="store_true",
                    help="ablation: neither belief uses the twist-torque value (B's torque sd set to 50, A gets none)")
    ap.add_argument("--no-jitter", action="store_true", help="ablation: A resamples without regularising jitter")
    ap.add_argument("--tmax", type=float, default=None, help="ablation: twist torque cap (1.5; 50 = never stuck)")
    ap.add_argument("--sigU", type=float, default=None,
                    help="override the fruit's own seed-interface factor sd (world and B), e.g. 0.01 = A's idealization")
    a = ap.parse_args(argv)
    th = dict(M.CODE_LAWS)
    ABL.update(b_geom=a.b_geom, b_cut=not a.no_b_cut)
    global PMEAN
    from food import params as PR
    PMEAN = {k: float(np.mean([PR.sample("avocado", 900000 + j)[k] for j in range(2000)]))
             for k in ("seed_length", "seed_width_ratio", "diameter_D", "skin_thickness", "length_L")}
    PMEAN["skin_cut_resistance"] = float(PR.AVOCADO["skin_cut_resistance"][1][1])
    ABL.update(a_geom_truth=a.a_geom_truth, no_torque=a.no_torque)
    if a.no_torque:
        M.SIG["torque"] = 50.0
    if a.no_jitter:
        _rs = AB.AvocadoBelief.resample
        AB.AvocadoBelief.resample = lambda self, rng, jitter=0.05: _rs(self, rng, jitter=0.0)
    if a.tmax is not None:
        global T_MAX
        T_MAX = a.tmax
    if a.perc is not None:
        M.SIG["perc"] = a.perc
    if a.squeeze_sd is not None:
        M.SIG["squeeze_k"] = a.squeeze_sd
    if a.torque_sd is not None:
        M.SIG["torque"] = a.torque_sd
    if a.sigU is not None:
        th["lnsigU"] = float(np.log(a.sigU))
    pop = M.Population(4, fixed=th)
    recs = [run_fruit(i, th, pop, a.nA) for i in range(a.fruit)]
    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    res = dict(about="Coherence baseline of the disconnected stack (beliefs A and B), tools/coherence_baseline.py. SIMULATION, "
                     "world = HiddenFruit with the coded laws.", commit=commit, fruit=a.fruit, nA=a.nA,
               summary=summarise(recs), fruits=recs)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    print(json.dumps(res["summary"], indent=1))


if __name__ == "__main__":
    main()
