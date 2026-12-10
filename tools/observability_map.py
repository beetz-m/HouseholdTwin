"""Observability map (docs/OBSERVABILITY_MAP.md): which hidden quantities of the avocado each observation reaches,
through which laws, and how much the robot's belief narrows - per channel alone and along the preparation episode.

For N register fruit in a strength world and an energy world (the release view that governs), the robot starts from
its prior (4000 candidate fruit, P(energy view) 0.5) and observes; readings are generated from the hidden true fruit
by the same laws and noise the belief assumes (self-consistent: this measures the information the model lets flow,
not whether the laws are right). Per hidden quantity:

Two modes. ``exact`` (the map): pure importance weights on one large prior sample, never resampled, so a quantity
narrows only by evidence (effective sample size reported). ``filter``: the operational belief (resampling with
jitter), to measure how much spread the filter itself loses; the ripening rate, which no channel here informs, is the
control.

    contraction = posterior sd / prior sd   (log sd for the strength factors and the twist torque; 1 = nothing learned)
    for the release view: remaining entropy in bits (1 = nothing learned); for the twist decision: Brier score of
    P(stuck at the limit) and of P(clean | released), against the true outcome.

The population coefficients (flesh constant, interface softening curve, kappa) are fixed in the robot's model: the
map lists them as unreachable.

    ~/.virtualenvs/cramera-assist/bin/python tools/observability_map.py [--n 60 --limit 1.0]
        [--mode exact|filter]  -> data/observability/map_<mode>.json
Status: SIMULATION.
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from scipy.special import ndtr  # noqa: F401  (used through the belief)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from food import avocado_belief as AB  # noqa: E402
from food import avocado_materials as MAT  # noqa: E402
from food import params as PR  # noqa: E402
from food.avocado_vignette import P as VP  # noqa: E402
from food.end_effector import squeeze_reading  # noqa: E402

REG = PR.AVOCADO
TARGETS = [  # (key, log scale)
    ("ripeness_stage", False), ("ripening_rate", False), ("seed_length", False), ("seed_width_ratio", False),
    ("diameter_D", False), ("skin_thickness", False),
    ("interface_strength_factor", True), ("flesh_strength_factor", True), ("flesh_modulus_residual", True)]

# which laws (register keys) each channel passes through to the hidden quantities, for the map's law column
LAWS = {
    "length": ["length_L"], "diameter": ["diameter_D"],
    "mass": ["flesh_density", "seed_density"],
    "photo_shape": ["neck"],
    "skin_colour": ["skin_colour_model"],
    "squeeze": ["squeeze_stiffness_model"],
    "stem_button": ["stem_button_length"],
    "seed_depths": ["seed_length", "seed_width_ratio"],
    "cut_force": ["flesh_cut_toughness_unripe", "flesh_strength_factor"],
    "seed_length": ["seed_length"],
    "twist": ["interface_strength_unripe", "interface_strength_ripe", "interface_softening_stage",
              "interface_softening_width", "flesh_shear_ratio", "crack_kappa_twist", "interface_toughness_unripe",
              "interface_toughness_ripe", "crack_deflection_ratio", "contact_model_log_sd"],
    "quarter_lift": ["crack_kappa_peel_front", "quarter_interface_fraction", "quarter_peel_front_factor",
                     "contact_model_log_sd"],
    "seed_lift_force": ["crack_kappa_peel_front"],
    "testa_seen": ["testa_adheres_to"],
}
POPULATION = ["flesh_shear_ratio", "interface_strength_unripe", "interface_strength_ripe", "interface_softening_stage",
              "interface_softening_width", "crack_kappa_twist", "crack_kappa_peel_front", "crack_deflection_ratio",
              "interface_toughness_unripe", "interface_toughness_ripe"]


def status(key):
    if key in REG:
        return REG[key][2]
    try:
        return VP_status(key)
    except Exception:  # noqa: BLE001
        return "?"


def VP_status(key):
    from food import avocado_vignette as V
    return V.PARAMS[key][2] if hasattr(V, "PARAMS") and key in V.PARAMS else "?"


# ------------------------------------------------------------------------------------------------- the true fruit
def truth(seed, world):
    """One register fruit (an independent draw) with the world's release view."""
    b = AB.AvocadoBelief.prior(n=1, seed=10_000 + seed)
    t = {k: v.copy() for k, v in b.particles.items()}
    t["energy_form"] = np.array([world == "energy"])
    return t


def twist_truth(t, loading="twist"):
    A, r = AB.seed_half_interface(t)
    along, tau = MAT.crack_vec(t["ripeness_stage"], t["interface_strength_factor"], t["flesh_strength_factor"],
                               t["energy_form"], loading, AB.layer_thickness(t))
    return bool(along[0]), float(tau[0]), float(A[0]), float(r[0])


def reading(ch, t, rng, limit):
    """The observation the robot gets from the true fruit on channel ch (an AB.Observation)."""
    D = AB.derived(t)
    s = float(t["ripeness_stage"][0])
    O = lambda kind, v: AB.Observation(kind, v, 0.0, "obsmap")  # noqa: E731
    if ch == "length":
        return O("length_mm", dict(value=float(t["length_L"][0] + rng.normal(0, 1.0))))
    if ch == "diameter":
        return O("diameter_mm", dict(value=float(t["diameter_D"][0] + rng.normal(0, 2.0))))
    if ch == "mass":
        m = float(D["mass_g"][0])
        return O("mass_g", dict(value=m * (1 + rng.normal(0, 0.03)) + rng.normal(0, 2.0)))
    if ch == "photo_shape":
        return O("photo_shape", dict(aspect=float(D["aspect_L_over_D"][0] + rng.normal(0, 0.05)),
                                     neck=float(t["neck"][0] + rng.normal(0, 0.05))))
    if ch == "skin_colour":
        tt = (s - 1) / 4
        green = min(max((3.0 - s) / 2.0, 0), 1)
        is_green = rng.random() < green * 0.9 + (1 - green) * 0.1
        return O("skin_colour", dict(L=40 - 13 * tt + rng.normal(0, 9.0), C=max(0.5, 15 - 12 * tt + rng.normal(0, 4.0)),
                                     h=120.0 if is_green else 40.0))
    if ch == "squeeze":
        return O("squeeze", dict(k=squeeze_reading("probe", 4.0, float(D["squeeze_k_N_per_mm"][0]), rng),
                                 force_N=4.0, instrument="probe"))
    if ch == "stem_button":
        p = 0.9 if t["stem_button_length"][0] > 1.0 else 0.3
        return O("stem_button", dict(present=bool(rng.random() < p)))
    if ch == "seed_depths":
        d = AB.seed_depths_mm(t)
        return O("seed_depths", {k: float(d[k][0] + rng.normal(0, 1.5)) for k in ("side", "top", "bottom")})
    if ch == "cut_force":
        g = float(MAT.flesh_toughness(t["ripeness_stage"])[0] * t["flesh_strength_factor"][0]) \
            if np.ndim(MAT.flesh_toughness(t["ripeness_stage"])) else \
            float(MAT.flesh_toughness(t["ripeness_stage"]) * t["flesh_strength_factor"][0])
        return O("cut_force", dict(slope_N_per_m=g * math.exp(rng.normal(0, 0.02)), se=0.015 * g))
    if ch == "seed_length":
        return O("seed_length_mm", dict(value=float(t["seed_length"][0] + rng.normal(0, 1.5))))
    if ch == "twist":
        along, tau, A, r = twist_truth(t)
        T = tau * A * r
        if T > limit:
            return O("twist", dict(stuck=True, T_max=limit))
        clean = along if rng.random() > 0.05 else not along
        return O("twist", dict(clean=clean, T_Nm=T * math.exp(rng.normal(0, 0.15)), stuck=False))
    if ch == "quarter_lift":
        along, tau, A, r = twist_truth(t, "peel_front")
        T = tau * A * VP("quarter_interface_fraction") * r * VP("quarter_peel_front_factor")
        if T > limit:
            return O("quarter_lift", dict(stuck=True, T_max=limit))
        clean = along if rng.random() > 0.05 else not along
        return O("quarter_lift", dict(clean=clean, T_Nm=T * math.exp(rng.normal(0, 0.15)), stuck=False))
    if ch == "seed_lift_force":
        _, tau, A, _ = twist_truth(t, "peel_front")
        return O("seed_lift_force", dict(F_N=0.3 * tau * A * 0.5 * math.exp(rng.normal(0, 0.10)), area_fraction=0.5))
    if ch == "testa_seen":
        p = 0.95 if t["testa_flesh"][0] else 0.03
        return O("testa_seen", dict(seen=bool(rng.random() < p)))
    raise ValueError(ch)


# ------------------------------------------------------------------------------------------------- what the robot knows
def wstats(x, w):
    m = float((w * x).sum())
    return m, math.sqrt(max(float((w * (x - m) ** 2).sum()), 0.0))


def state(b, t, limit):
    """Spread of every target, the release view's entropy, and the twist decision's scores."""
    P, w = b.particles, b.weights / b.weights.sum()
    out = {}
    for k, lg in TARGETS:
        x = np.log(P[k]) if lg else P[k]
        m, sd = wstats(x, w)
        tv = float(np.log(t[k][0]) if lg else t[k][0])
        out[k] = dict(sd=sd, err=m - tv)
    pe = float((w * P["energy_form"]).sum())
    pe_c = min(max(pe, 1e-9), 1 - 1e-9)
    out["ess"] = float(1.0 / np.sum(w ** 2))
    out["release_view"] = dict(p_energy=pe, bits=float(-(pe_c * math.log2(pe_c) + (1 - pe_c) * math.log2(1 - pe_c))))
    A, r = AB.seed_half_interface(P)
    along, tau = MAT.crack_vec(P["ripeness_stage"], P["interface_strength_factor"], P["flesh_strength_factor"],
                               P["energy_form"], "twist", AB.layer_thickness(P))
    T = tau * A * r
    m, sd = wstats(np.log(T), w)
    t_along, t_tau, tA, tr = twist_truth(t)
    T_true = t_tau * tA * tr
    p_stuck = float((w * (T > limit)).sum())
    rel = T <= limit
    p_clean = float((w * (rel & along)).sum() / max((w * rel).sum(), 1e-12))
    out["twist_torque"] = dict(sd=sd, err=m - math.log(T_true))
    out["decision"] = dict(p_stuck=p_stuck, stuck=T_true > limit, brier_stuck=(p_stuck - (T_true > limit)) ** 2,
                           p_clean=p_clean, clean=t_along,
                           brier_clean=None if T_true > limit else (p_clean - t_along) ** 2)
    return out


def relevance(b, limit, bins=10):
    """At a decision point: the share of the remaining uncertainty about 'stuck at the limit' (Bernoulli variance) that
    would vanish if the robot knew each hidden quantity exactly (weighted-quantile bins). The decision-relevant dark
    matter has a large share."""
    P, w = b.particles, b.weights / b.weights.sum()
    A, r = AB.seed_half_interface(P)
    along, tau = MAT.crack_vec(P["ripeness_stage"], P["interface_strength_factor"], P["flesh_strength_factor"],
                               P["energy_form"], "twist", AB.layer_thickness(P))
    y = (tau * A * r > limit).astype(float)
    out = share(P, w, y)
    rel = y < 0.5                                          # released twists: clean (along the interface) or torn
    if (w * rel).sum() > 1e-6:
        out["clean"] = share(P, w * rel / (w * rel).sum(), along.astype(float))
    return out


def share(P, w, y, bins=10):
    """Share of the Bernoulli variance of y (weights w) explained by knowing each hidden quantity exactly."""
    p = float((w * y).sum())
    V = p * (1 - p)
    out = dict(p=p, variance=V)
    keys = [k for k, _ in TARGETS] + ["energy_form"]
    for k in keys:
        x = P[k].astype(float)
        if k == "energy_form":
            groups = [x > 0.5, x <= 0.5]
        else:
            o = np.argsort(x)
            cw = np.cumsum(w[o])
            idx = np.minimum((cw * bins).astype(int), bins - 1)
            lab = np.empty(len(x), int)
            lab[o] = idx
            groups = [lab == g for g in range(bins)]
        ev = 0.0
        for g in groups:
            wg = w[g].sum()
            if wg > 0:
                pg = (w[g] * y[g]).sum() / wg
                ev += wg * pg * (1 - pg)
        out[k] = None if V < 1e-9 else float(1 - ev / V)
    return out


EPISODE = [("look", ["length", "diameter", "mass", "photo_shape", "skin_colour", "stem_button"]),
           ("squeeze", ["squeeze"]),
           ("cut", ["seed_depths", "cut_force"]),
           ("twist", ["twist"]),
           ("after_twist", ["seed_length", "testa_seen"])]
CHANNELS = ["length", "diameter", "mass", "photo_shape", "skin_colour", "squeeze", "stem_button", "seed_depths",
            "cut_force", "seed_length", "twist", "quarter_lift", "seed_lift_force", "testa_seen"]


class Exact(AB.AvocadoBelief):
    """The belief's own likelihoods, applied as pure importance weights (no resampling)."""
    def _apply(self, lik, obs, rng):
        lik = np.clip(lik, 1e-300, None)
        w = self.weights * lik
        self.weights = w / w.sum()


_PRIOR = {}


def fresh(i, n, mode):
    if mode == "filter":
        return AB.AvocadoBelief.prior(n=n, seed=i, p_energy=0.5)
    if n not in _PRIOR:                                   # one shared large sample of the population
        _PRIOR[n] = AB.AvocadoBelief.prior(n=n, seed=424242, p_energy=0.5)
    b0 = _PRIOR[n]
    b = Exact(b0.n, {k: v.copy() for k, v in b0.particles.items()}, b0.weights.copy())
    return b


def set_constants(pairs):
    """--set key=value: override register constants for a sensitivity run (the modulus residual's spread is re-derived
    from the stiffness spread and the exponent, as food/params.py states it)."""
    for kv in pairs:
        k, v = kv.split("=")
        u, _, st, note = REG[k]
        REG[k] = (u, float(v), st, note + " [overridden in this run]")
    s_e, beta = REG["flesh_stiffness_log_sd"][1], REG["strength_stiffness_exponent"][1]
    c = beta * s_e ** 2 / MAT.SIGMA_F ** 2
    s_res = math.sqrt(max(s_e ** 2 - c ** 2 * MAT.SIGMA_F ** 2, 1e-12))
    u, spec, st, note = REG["flesh_modulus_residual"]
    REG["flesh_modulus_residual"] = (u, ("lognormal", 1.0, math.exp(s_res)), st, note)


def ripen(t, hours, rng):
    """The true fruit ripens as the belief's predict assumes (its own rate, process noise 0.05 stage per sqrt day)."""
    d = hours / 24.0
    t["ripeness_stage"] = np.clip(t["ripeness_stage"] + t["ripening_rate"] * d + rng.normal(0, 0.05 * math.sqrt(d)), 1, 5)


def run_fruit(i, world, limit, n, mode, n_episode=None, episode_only=False):
    t = truth(i, world)
    rows = {}
    rows["prior"] = state(fresh(i, n, mode), t, limit)
    for ch in ([] if episode_only else CHANNELS):                                   # each channel alone, from the prior
        rng = np.random.default_rng([i, CHANNELS.index(ch), world == "energy"])
        b = fresh(i, n, mode)
        b.observe(reading(ch, t, rng, limit), rng)
        rows["only:" + ch] = state(b, t, limit)
    rng = np.random.default_rng([i, 99, world == "energy"])
    b = fresh(i, n_episode or n, mode)                    # the episode needs more samples (look alone: ESS ~1/1000)
    rows["prior_episode"] = state(b, t, limit)
    for step, chs in EPISODE:                             # the episode, cumulative
        for ch in chs:
            if ch == "wait48":                            # the robot waits two days: belief and fruit ripen
                b.predict(48, rng)
                ripen(t, 48, rng)
                continue
            b.observe(reading(ch, t, rng, limit), rng)
        rows["episode:" + step] = state(b, t, limit)
        if step in ("look", "squeeze", "cut"):              # decision points before the twist
            rows["episode:" + step]["relevance"] = relevance(b, limit)
    return dict(stage=float(t["ripeness_stage"][0]), rows=rows)


def summarise(R):
    keys = list(R[0]["rows"])
    S = {}
    for key in keys:
        row = {}
        for k, _ in TARGETS + [("twist_torque", True)]:
            ref = "prior_episode" if key.startswith("episode:") else "prior"
            prior_sd = np.array([r["rows"][ref][k]["sd"] for r in R])
            sd = np.array([r["rows"][key][k]["sd"] for r in R])
            err = np.array([r["rows"][key][k]["err"] for r in R])
            row[k] = dict(contraction=float(np.median(sd / np.maximum(prior_sd, 1e-12))),
                          err_rms=float(np.sqrt(np.mean(err ** 2))),
                          z_rms=float(np.sqrt(np.mean((err / np.maximum(sd, 1e-12)) ** 2))))
        row["ess_median"] = float(np.median([r["rows"][key]["ess"] for r in R]))
        row["release_view_bits"] = float(np.mean([r["rows"][key]["release_view"]["bits"] for r in R]))
        row["p_energy_mean"] = float(np.mean([r["rows"][key]["release_view"]["p_energy"] for r in R]))
        row["brier_stuck"] = float(np.mean([r["rows"][key]["decision"]["brier_stuck"] for r in R]))
        bc = [r["rows"][key]["decision"]["brier_clean"] for r in R if r["rows"][key]["decision"]["brier_clean"] is not None]
        row["brier_clean"] = float(np.mean(bc)) if bc else None
        rel = [r["rows"][key].get("relevance") for r in R]
        names = [kk for kk, _ in TARGETS] + ["energy_form"]
        st = [x for x in rel if x and x["variance"] > 0.01]       # fruit whose twist outcome is still uncertain
        if st:
            row["relevance"] = {k: float(np.mean([x[k] for x in st if x[k] is not None])) for k in names}
            row["relevance_n_uncertain"] = len(st)
        cl = [x["clean"] for x in rel if x and x.get("clean") and x["clean"]["variance"] > 0.01]
        if cl:
            row["relevance_clean"] = {k: float(np.mean([x[k] for x in cl if x[k] is not None])) for k in names}
            row["relevance_clean_n_uncertain"] = len(cl)
        S[key] = row
    base = np.mean([r["rows"]["prior"]["decision"]["stuck"] for r in R])
    return S, float(base)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=60, help="fruit per world")
    ap.add_argument("--particles", type=int, default=None, help="default: 40000 exact, 4000 filter")
    ap.add_argument("--mode", choices=["exact", "filter"], default="exact")
    ap.add_argument("--episode-only", action="store_true", help="only the episode (with the decision relevance)")
    ap.add_argument("--set", nargs="*", default=[], help="register overrides key=value (sensitivity runs)")
    ap.add_argument("--worlds", nargs="*", default=["strength", "energy"])
    ap.add_argument("--two-squeezes", action="store_true", help="squeeze, wait 48 h, squeeze again before the cut")
    ap.add_argument("--tag", default="", help="suffix of the output file")
    ap.add_argument("--wait-then-squeeze", action="store_true", help="control for --two-squeezes: wait 48 h, squeeze once")
    ap.add_argument("--episode-particles", type=int, default=None, help="default: 400000 exact, as --particles filter")
    ap.add_argument("--limit", type=float, default=1.0, help="the robot's twist torque limit, N m")
    a = ap.parse_args()
    a.particles = a.particles or (40000 if a.mode == "exact" else 4000)
    set_constants(a.set)
    if a.two_squeezes:
        EPISODE[1] = ("squeeze", ["squeeze", "wait48", "squeeze"])
    if a.wait_then_squeeze:
        EPISODE[1] = ("squeeze", ["wait48", "squeeze"])
    a.episode_particles = a.episode_particles or (400000 if a.mode == "exact" else a.particles)
    t0 = time.time()
    res = {}
    for world in a.worlds:
        R = [run_fruit(i, world, a.limit, a.particles, a.mode, a.episode_particles, a.episode_only) for i in range(a.n)]
        S, base = summarise(R)
        res[world] = dict(summary=S, base_rate_stuck=base, stages=[r["stage"] for r in R])
        print(f"{world}: base rate stuck {base:.2f}  ({time.time() - t0:.0f} s)", flush=True)
        for key in [k for k in ["only:" + c for c in CHANNELS] + ["episode:" + s for s, _ in EPISODE] if k in S]:
            r = S[key]
            print(f"  {key:22s} " + " ".join(f"{k[:10]}={r[k]['contraction']:.2f}" for k, _ in TARGETS + [("twist_torque", 1)])
                  + f" view_bits={r['release_view_bits']:.2f} brier_stuck={r['brier_stuck']:.3f} ess={r['ess_median']:.0f}", flush=True)
    laws = {ch: [dict(key=k, status=status(k)) for k in ks] for ch, ks in LAWS.items()}
    population = [dict(key=k, value=REG[k][1], status=REG[k][2], in_belief=False) for k in POPULATION]
    git = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    out = ROOT / "data" / "observability"
    out.mkdir(parents=True, exist_ok=True)
    fname = f"map_{a.mode}{'_episode' if a.episode_only else ''}{'' if a.particles in (4000, 40000) else f'_n{a.particles}'}{a.tag}.json"
    (out / fname).write_text(json.dumps(dict(mode=a.mode, overrides=a.set, two_squeezes=a.two_squeezes, wait_then_squeeze=a.wait_then_squeeze,
        about=__doc__.split("\n\n")[0], label="SIMULATION (self-consistent worlds)", git=git, n_fruit=a.n,
        particles=a.particles, episode_particles=a.episode_particles, limit_Nm=a.limit, targets=[k for k, _ in TARGETS], log_targets=[k for k, lg in TARGETS if lg],
        channels=CHANNELS, episode=EPISODE, laws=laws, population=population, result=res,
        seconds=round(time.time() - t0, 1)), indent=1, default=float))
    print(f"-> {out / fname} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
