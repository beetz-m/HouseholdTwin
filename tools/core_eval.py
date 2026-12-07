"""Exit test of SDT core phase 1, step 1 (docs/SDT_CORE_PLAN.md): the one-belief core against the disconnected stack.

Same 200 fruit, world and evidence as tools/coherence_baseline.py, four arms:
    A        the register particle filter (unchanged)
    B_truth  the causal-model belief on the fruit's TRUE geometry (as in the baseline and scripts/avocado_emulate.py:
             it reads the truth; an advantage no real robot has)
    B_prior  the same belief on the register's prior-mean geometry and median skin cut resistance (honest, no geometry
             evidence)
    core     food/avocado_core.CoreBelief: geometry estimated from calliper length, diameter, scale mass (before the
             squeeze) and seed length (after halving); mechanics from the causal model on that estimate; one log
Exit criteria (fixed before running): the core answers every cross-view question from one belief (no contradiction
possible), and its 90 % ripeness coverage and Brier scores of P(clean) and P(coat in flesh) are no worse than the
better of the honest arms (A, B_prior) by more than 0.005 (Brier) / 0.02 (coverage). B_truth is reported, not a bar.
Also: the interface-area error of the geometry estimate, and three structural checks (version reproducible, merge of
two half logs = full log, equate/derive on designators).

    ~/.virtualenvs/cramera-assist/bin/python tools/core_eval.py [--fruit 200]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from food import avocado_belief as AB  # noqa: E402
from food import avocado_core as C  # noqa: E402
from food import avocado_emulation as EM  # noqa: E402
from food import avocado_process as PRC  # noqa: E402
from food import avocado_scm as M  # noqa: E402
from food import params as PR  # noqa: E402
from krr import designator as D  # noqa: E402

T_MAX = 1.5


def truth_measurements(register_seed, rng):
    p = PR.sample("avocado", register_seed)
    P = {k: np.array([p[k]], float) for k in AB.RANDOM}
    P["bruised"] = np.zeros(1, bool)
    mass = float(AB.derived(P)["mass_g"][0])
    return p, dict(length=p["length_L"] + rng.normal(0, 1.0), diameter=p["diameter_D"] + rng.normal(0, 2.0),
                   mass=mass + rng.normal(0, 2.0), seed_length=p["seed_length"] + rng.normal(0, 1.5))


def run(i, th, pop, nA):
    world = EM.HiddenFruit.draw(th, i, register_seed=10000 + i)
    rng = np.random.default_rng(50000 + i)
    p_true, meas = truth_measurements(10000 + i, rng)
    pass
    A = AB.AvocadoBelief.prior(n=nA, seed=1000 + i)
    Bt = EM.FruitBelief(pop, world.geom)
    Bp = EM.FruitBelief(pop, EM.geometry(PMEAN))
    core = C.CoreBelief(pop, nA=nA, seed=1000 + i)
    arng = np.random.default_rng(i)
    for k, kind in (("length", "length_mm"), ("diameter", "diameter_mm"), ("mass", "mass_g")):
        core.add(C.geometry_event(f"g-{k}", kind, dict(value=meas[k])))
    rec = dict(fruit=i, truth_s=None, steps={})

    def ask(label):
        s = world.s
        out = dict(truth_s=s)
        for name, b in (("B_truth", Bt), ("B_prior", Bp)):
            lat = b.latents()["ripeness"]
            pr = b.predict("TwistApart", dict(T_max_Nm=T_MAX))
            c, t = pr.get("clean", dict(p=0.0))["p"], pr.get("torn", dict(p=0.0))["p"]
            out[name] = dict(cover=abs(lat["mean"] - s) <= 1.645 * lat["sd"], p_clean=c / max(c + t, 1e-12),
                             p_coat=b.latents()["p_coat_stays_in_flesh"])
        st, w = A.particles["ripeness_stage"], A.weights
        lo, hi = C._wq(st, w, 0.05), C._wq(st, w, 0.95)
        out["A"] = dict(cover=lo <= s <= hi, p_clean=float(np.sum(w * np.array([PRC.p_clean_twist(x) for x in st]))),
                        p_coat=float(np.sum(w * A.particles["testa_flesh"])))
        r = core.ripeness()
        out["core"] = dict(cover=r["lo"] <= s <= r["hi"], p_clean=core.p_clean(T_MAX), p_coat=core.p_coat_in_flesh(),
                           validity=core.validity())
        rec["steps"][label] = out

    def mech(eid, token, args, obs):
        for b in (Bt, Bp):
            b.observe(token, args, obs)
        core.add(C.mechanics_event(eid, token, args, obs))

    br, obs = world.step("SqueezeTest", dict(F_max_N=2.0, instrument="probe"))
    mech("m-squeeze", "SqueezeTest", dict(F_max_N=2.0, instrument="probe"), obs)
    A.observe(AB.Observation("squeeze", dict(k=obs["k"], force_N=2.0, instrument="probe"), 0.0, "sim"), arng)
    ask("squeeze")
    g_true = world.geom
    rec["area_rel_err"] = dict(prior=abs(EM.geometry(PMEAN).A - g_true.A) / g_true.A,
                               core=abs(core.geometry_estimate().A - g_true.A) / g_true.A)
    br, obs = world.step("CutRoundSeed", dict(F_max_N=40.0))
    mech("m-cut", "CutRoundSeed", dict(F_max_N=40.0), obs)
    if br != "scored":
        return rec
    br, obs = world.step("TwistApart", dict(T_max_Nm=T_MAX))
    mech("m-twist", "TwistApart", dict(T_max_Nm=T_MAX), obs)
    if br == "stuck":
        return rec
    rec["twist"] = br
    clean = obs["outcome"] == "clean"
    A.observe(AB.Observation("twist", dict(clean=clean, T_Nm=obs.get("T_peak") if clean else None), 0.0, "sim"), arng)
    core.add(C.geometry_event("g-seed", "seed_length_mm", dict(value=meas["seed_length"])))
    rec["area_rel_err"]["core_after_halving"] = abs(core.geometry_estimate().A - g_true.A) / g_true.A
    br, obs = world.step("RemoveSeed", dict(method="spoon", F_max_N=25.0))
    mech("m-pit", "RemoveSeed", dict(method="spoon", F_max_N=25.0), obs)
    if br == "stuck":
        return rec
    A.observe(AB.Observation("testa_seen", dict(seen=bool(obs["testa_visible"])), 0.0, "sim"), arng)
    rec["coat_flesh"] = world.coat == "flesh"
    ask("pit")
    return rec


def structural(pop):
    w = EM.HiddenFruit.draw(dict(M.CODE_LAWS), 7, register_seed=10007)
    evs = [C.geometry_event("g1", "length_mm", dict(value=102.0)), C.geometry_event("g2", "mass_g", dict(value=205.0))]
    _, o = w.step("SqueezeTest", dict(F_max_N=2.0, instrument="probe"))
    evs.append(C.mechanics_event("m1", "SqueezeTest", dict(F_max_N=2.0, instrument="probe"), o))
    full = C.CoreBelief(pop, nA=1500, seed=3, events=list(evs))
    again = C.CoreBelief(pop, nA=1500, seed=3, events=list(evs))
    left = C.CoreBelief(pop, nA=1500, seed=3, events=[evs[0], evs[2]])
    right = C.CoreBelief(pop, nA=1500, seed=3, events=[evs[1]])
    merged = C.merge(left, right)
    d_lang = D.EntityDesignator(dict(said="the ripe avocado"), left)
    d_seen = D.EntityDesignator(dict(seen="avocado on board"), right)
    D.equate(d_lang, d_seen, C.merge)
    half = D.derive(d_lang, dict(piece="half with the seed"), lambda ev: C.CoreBelief(pop, nA=1500, seed=3, events=ev))
    return dict(version_reproducible=full.version == again.version,
                merge_equals_full=abs(merged.ripeness()["mean"] - full.ripeness()["mean"]) < 1e-9
                and abs(merged.size()["mass_g"]["mean"] - full.size()["mass_g"]["mean"]) < 1e-9,
                equate_shares_belief=d_lang.belief is d_seen.belief and d_lang.belief.version == full.version,
                derive_lineage=D.lineage(half) == [d_lang.id] and half.belief.version == full.version,
                grounding_hypotheses=len(d_lang.grounding(n=8)["hypotheses"]) == 8)


PMEAN = None


def main(argv=None):
    global PMEAN
    ap = argparse.ArgumentParser()
    ap.add_argument("--fruit", type=int, default=200)
    ap.add_argument("--nA", type=int, default=3000)
    ap.add_argument("--out", default=str(ROOT / "data" / "coherence" / "core_v1.json"))
    a = ap.parse_args(argv)
    PMEAN = {k: float(np.mean([PR.sample("avocado", 900000 + j)[k] for j in range(2000)])) for k in C.GEOM_KEYS}
    PMEAN["skin_cut_resistance"] = float(C.SKIN_CUT[1])      # register median, not geometry_of's 2.25 default
    th = dict(M.CODE_LAWS)
    pop = M.Population(4, fixed=th)
    recs = [run(i, th, pop, a.nA) for i in range(a.fruit)]
    arms = ("A", "B_prior", "B_truth", "core")
    summ = {}
    sq = [r for r in recs if "squeeze" in r["steps"]]
    summ["coverage_90_after_squeeze"] = {k: round(float(np.mean([r["steps"]["squeeze"][k]["cover"] for r in sq])), 3) for k in arms}
    tw = [r for r in recs if "twist" in r]
    y = np.array([r["twist"] == "clean" for r in tw], float)
    summ["brier_clean_before_twist"] = {k: round(float(np.mean((np.array([r["steps"]["squeeze"][k]["p_clean"] for r in tw]) - y) ** 2)), 4) for k in arms}
    pt = [r for r in recs if "pit" in r["steps"]]
    yc = np.array([r["coat_flesh"] for r in pt], float)
    summ["brier_coat_after_pit"] = {k: round(float(np.mean((np.array([r["steps"]["pit"][k]["p_coat"] for r in pt]) - yc) ** 2)), 4) for k in arms}
    summ["coverage_90_after_pit"] = {k: round(float(np.mean([r["steps"]["pit"][k]["cover"] for r in pt])), 3) for k in arms}
    summ["interface_area_rel_err_median"] = {k: round(float(np.median([r["area_rel_err"][k] for r in recs if k in r["area_rel_err"]])), 3)
                                             for k in ("prior", "core", "core_after_halving")}
    summ["n"] = dict(fruit=len(recs), twisted=len(tw), pitted=len(pt))
    honest = ("A", "B_prior")
    ok_b = all(summ[k]["core"] <= min(summ[k][h] for h in honest) + 0.005 for k in ("brier_clean_before_twist", "brier_coat_after_pit"))
    ok_c = all(summ[k]["core"] >= max(summ[k][h] for h in honest) - 0.02 for k in ("coverage_90_after_squeeze", "coverage_90_after_pit"))
    summ["structural"] = structural(pop)
    summ["exit_test"] = dict(brier_no_worse=ok_b, coverage_no_worse=ok_c, structural=all(summ["structural"].values()))
    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(about="SDT core phase 1 step 1 exit test (tools/core_eval.py). SIMULATION, coded laws.",
                                   commit=commit, summary=summ, fruits=recs), indent=1,
                              default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
