"""Tests of the avocado SCM (food/avocado_scm.py) on emulated episodes, where the truth is known.

  consistency   H_tau = A, H_clean = A at the prior medians equals the twin's coded laws (avocado_process).
  recovery      worlds drawn from the model's own prior (true hypotheses A/A): after 60 fruit, do the 90 %
                intervals cover the true law constants (calibration), how far do they contract (identifiability),
                and does the hypothesis posterior pick the true laws?
  wrong law     worlds whose laws are hypothesis B (the coat loosens on ripening; the weaker interface fails),
                fitted by the model that holds both: does it move to B, and do the coded laws (A, fixed) lose?
  value         held-out fruit: log score of everything observed after photo + squeeze, under (a) the coded laws,
                (b) the prior (all hypotheses, no learning), (c) the learned posterior.
  uncertainty   the epistemic 5-95 % interval of P(torn) for a reference fruit as the episodes accumulate.
  dark matter   the share of the seed interface's variance that ripeness can explain, and what is left after
                photo + squeeze.
Design of the emulated episodes: the robot varies its limits (log-uniform T_max 0.05-0.6 N m, spoon force 1-25 N,
cut force 5-40 N), so thresholds are informative. Result: test_reports/avocado_scm.json.

    ~/Documents/LabAutomationTwin/env_cad/bin/python -I scripts/avocado_scm_eval.py [--worlds 3] [--train 60]
"""
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from food import avocado_scm as M  # noqa: E402
from food import params as PR  # noqa: E402

CHECKPOINTS = (0, 5, 10, 20, 40, 60, 100)


def design(rng):
    lu = lambda lo, hi: float(math.exp(rng.uniform(math.log(lo), math.log(hi))))  # noqa: E731
    return dict(T_max=lu(0.05, 0.6), F_spoon=lu(1.0, 25.0), F_cut=lu(5.0, 40.0))


def world(kind, seed):
    rng = np.random.default_rng(seed)
    th = {k: float(v[0]) for k, v in M.sample_prior(rng, 1).items() if k in M.PRIORS}
    th["H_tau"], th["H_clean"] = (0, 0) if kind == "A" else (1, 1)
    return th


def fruits(th, n, seed):
    """Earlier fruit as event lists from the emulation world (food/avocado_emulation.protocol_fruit): learning and
    the in-loop belief use one likelihood (full ripeness grid, every token)."""
    from food import avocado_emulation as EM
    rng = np.random.default_rng(seed)
    return [EM.protocol_fruit(th, seed * 1000 + i, seed * 1000 + i, design(rng)) for i in range(n)]


def score(pop, eps):
    out = []
    for e in eps:
        ll = M.Population._ll(pop.th, e)
        out.append(float(ll.max() + math.log(max(float(np.sum(pop.w * np.exp(ll - ll.max()))), 1e-300))))
    return float(np.mean(out))


def coverage(pop, th_true):
    """Within the particles of the true hypothesis combination: is the true value inside the 90 % interval?"""
    m = (pop.th["H_tau"] == th_true["H_tau"]) & (pop.th["H_clean"] == th_true["H_clean"])
    if pop.w[m].sum() < 1e-6:
        return {}, 0.0
    w = pop.w * m
    w = w / w.sum()
    used = ["lnG0", "bG", "lnsigG", "lnsigU", "lncsh", "lnksp", "logit_coat", "s_rel", "s_fl"]
    used += ["lntau0", "a"] if th_true["H_tau"] == 0 else ["lntau_hi", "lntau_lo", "s_tau"]
    used += ["s0"] if th_true["H_clean"] == 0 else ["lnkappa"]
    out = {}
    for k in used:
        o = np.argsort(pop.th[k])
        c = np.cumsum(w[o])
        lo = pop.th[k][o][np.searchsorted(c, 0.05)]
        hi = pop.th[k][o][min(np.searchsorted(c, 0.95), len(c) - 1)]
        mu = float(np.sum(w * pop.th[k]))
        sd = float(np.sqrt(np.sum(w * (pop.th[k] - mu) ** 2)))
        out[k] = dict(true=th_true[k], q05=float(lo), q95=float(hi), covered=bool(lo <= th_true[k] <= hi),
                      contraction=sd / M.PRIORS[k][2])
    return out, float(pop.w[m].sum())


def reference_fruit():
    """A fruit at ripeness 3 after look, squeeze and cut (the twist is what is predicted)."""
    from food import avocado_emulation as EM
    e = EM.protocol_fruit(dict(M.CODE_LAWS), 7, 4, dict(T_max=0.3, F_spoon=25, F_cut=40))
    e.events = [x for x in e.events if x["token"] in ("Look", "SqueezeTest", "CutRoundSeed")]
    return e


def run(n_worlds=3, n_train=60, n_test=30, M_part=int(os.environ.get("SCM_M", 1500))):
    t0 = time.time()
    ref = reference_fruit()
    res = dict(git=_git(), particles=M_part, train=n_train, test=n_test, worlds=[])
    stg = (1.5, 2.5, 3.0, 3.5, 4.5)
    res["consistency"] = {str(s): M.code_law_consistency(None, s) for s in stg}
    res["consistency_ok"] = all(abs(a - b) <= 1e-9 * max(1.0, abs(b)) for s in stg
                                for k, (a, b) in M.code_law_consistency(None, s).items() if k != "peel") and \
        all(abs(x - y) < 1e-9 for s in stg for x, y in zip(*M.code_law_consistency(None, s)["peel"]))
    th_med = {k: np.float64(v) for k, v in M.CODE_LAWS.items()}
    th_AB = dict(th_med, H_clean=np.int64(1))
    th_BB = dict(th_med, H_tau=np.int64(1), H_clean=np.int64(1))
    res["mechanistic_check"] = {f"{s:.1f}": dict(
        p_clean_coded=float(M.p_clean(th_med, s, M.tau_base(th_med, s))),
        p_clean_mechanism_with_power_adhesion=float(M.p_clean(th_AB, s, M.tau_base(th_AB, s))),
        p_clean_mechanism_with_loosening_coat=float(M.p_clean(th_BB, s, M.tau_base(th_BB, s))),
        tau_over_shear_power=float(M.tau_base(th_med, s) / M.shear(th_med, s)))
        for s in (1.5, 2.5, 3.5, 4.5)}
    for kind in ("A", "B"):
        for wi in range(n_worlds):
            seed = (1 if kind == "A" else 101) + wi
            th = world(kind, seed)
            train, test = fruits(th, n_train, seed), fruits(th, n_test, seed + 5000)
            pop = M.Population(M_part, seed=seed)
            prior = M.Population(M_part, seed=seed + 1)
            code = M.Population(64, seed=0, fixed=M.CODE_LAWS)
            curve = []
            for i, ep in enumerate(train + [None]):
                if i in CHECKPOINTS:
                    from food import avocado_emulation as EM
                    b = EM.FruitBelief(pop, ref.geom)
                    for x in ref.events:
                        b.observe(x["token"], x["args"], x["obs"])
                    pt = b.predict("TwistApart", dict(T_max_Nm=0.3))["torn"]
                    curve.append(dict(n=i, hyp=pop.hypothesis_posterior(), p_torn_ref=pt["p"],
                                      epistemic_width=pt["hi"] - pt["lo"], ess=float(pop.ess())))
                if ep is not None:
                    pop.update(ep)
            cov, mass_true = coverage(pop, th)
            row = dict(kind=kind, seed=seed, truth=th, hyp_posterior=pop.hypothesis_posterior(),
                       posterior_mass_on_true_laws=mass_true, coverage=cov, curve=curve,
                       score=dict(coded_laws=score(code, test), prior=score(prior, test), learned=score(pop, test)),
                       dark_matter=M.dark_matter(pop), n_stuck=sum(1 for e in train for x in e.events if x["token"] == "TwistApart" and x["branch"] == "stuck"))
            res["worlds"].append(row)
            print(f"world {kind}{wi}: P(true laws) {mass_true:.2f}, coverage "
                  f"{sum(c['covered'] for c in cov.values())}/{len(cov)}, score coded {row['score']['coded_laws']:.1f} "
                  f"prior {row['score']['prior']:.1f} learned {row['score']['learned']:.1f}, "
                  f"epistemic width P(torn) {curve[0]['epistemic_width']:.2f} -> {curve[-1]['epistemic_width']:.2f} "
                  f"({time.time() - t0:.0f} s)", flush=True)
    cv = [c["covered"] for w in res["worlds"] for c in w["coverage"].values()]
    res["coverage_rate"] = float(np.mean(cv)) if cv else None
    con = {}
    for w in res["worlds"]:
        for k, c in w["coverage"].items():
            con.setdefault(k, []).append(c["contraction"])
    res["contraction_mean"] = {k: float(np.mean(v)) for k, v in con.items()}
    res["seconds"] = round(time.time() - t0)
    (ROOT / os.environ.get("SCM_REPORT", "test_reports/avocado_scm.json")).write_text(json.dumps(res, indent=1, default=float))
    print(f"coverage {res['coverage_rate']:.2f} (nominal 0.90); consistency {res['consistency_ok']}")
    return 0 if res["consistency_ok"] else 1


def _git():
    try:
        return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:  # noqa: BLE001
        return None


if __name__ == "__main__":
    a = sys.argv
    nw = int(a[a.index("--worlds") + 1]) if "--worlds" in a else 3
    nt = int(a[a.index("--train") + 1]) if "--train" in a else 60
    sys.exit(run(nw, nt))
