"""Emulation mode of the avocado preparation infrastructure: a hidden fruit (the world) and the robot's belief about it,
over the scene-graph template's states, with every action token's outcome predicted with controllable uncertainty.

    world   HiddenFruit: law constants Theta (a population draw, or the coded laws) and the fruit's latents (ripeness
            s0, the mechanism factors U_G and U_tau, the coat side, the puncture force). step(state, token, args)
            samples the outcome from the causal model (food/avocado_scm.py laws), returns the L3 branch and what the
            robot senses, and the next template state (L3 fluents -> food/avocado_sgt.py configuration).
    belief  FruitBelief: population particles (Theta and the law hypotheses, learned over earlier fruit,
            food/avocado_scm.Population) x a grid over s0 x quadrature over U_G and U_tau x the coat side.
            observe(event) adds the event's likelihood; predict(state, token, args) gives every L3 branch of the token
            with its total probability and the epistemic 5-95 % interval (spread over Theta); latents() gives the
            fruit's posterior (ripeness, seed-interface strength and how much of it is still the fruit's own).
    escalate  physics_samples(): bond capacities and contact parameters drawn from the belief, for the template's
            MuJoCo / PhysX models (fidelity level L2), so the uncertainty reaches the simulator.

Events are dicts {token, args, obs, t_h}. The likelihood of a fruit's events factorises given s0: events that
load the flesh in cutting share U_G (cuts, quarter cut, slice strokes), events that load the seed interface share
U_tau (twist, spoon, lifting quarters), the coat side is shared by pitting and scraping, the rest depend on s only.
Laws: tau_base, toughness, shear, p_clean, p_peel of food/avocado_scm (hypotheses A/B); the per-token loads are the
twin's process laws (avocado_process, avocado_vignette) written over the latents. Observation noise: avocado_scm.SIG.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.special import ndtr

from food import avocado_scm as M
from food import avocado_vignette as V
from food import end_effector as EE
from food import params as PR
from food.avocado import penetrometer_force

S0 = np.linspace(1.0, 4.6, 73)                            # ripeness at t = 0 (register prior U(1, 4.6), STANDARD)
Z = M.Z
WZ = M.WZ
NZ = len(Z)
RATE = PR.AVOCADO["ripening_rate"][1][1]                  # stage / day at 20 C (SOURCED-VERIFY mean)
EXTRA = {                                                 # law constants of the tokens beyond avocado_scm's protocol
    "quarter_peel_front": (V.P("quarter_peel_front_factor"), "ILLUSTRATIVE", "avocado_vignette.pull_quarter"),
    "quarter_clean_shift": (V.P("quarter_clean_shift"), "ILLUSTRATIVE", "avocado_vignette.p_clean_quarter"),
    "mash_stage": (V.P("mash_stage"), "ILLUSTRATIVE", "avocado_vignette.p_mash"),
    "mash_slope": (V.P("mash_thickness_slope"), "ILLUSTRATIVE", "avocado_vignette.p_mash"),
    "mash_width": (V.P("mash_width"), "ILLUSTRATIVE", "avocado_vignette.p_mash"),
    "peel_coat_success": (PR.AVOCADO["peel_coat_success"][1], "ILLUSTRATIVE", "avocado_process.peel_seed_coat"),
    "gouge_base": (0.15, "ILLUSTRATIVE", "avocado_process.remove_seed: 0.15 + 0.6 (1 - p_clean)"),
    "gouge_slope": (0.6, "ILLUSTRATIVE", "avocado_process.remove_seed"),
    "puncture_N": (PR.AVOCADO["skin_puncture_force"][1][1:], "ILLUSTRATIVE", "uniform per fruit; GAP"),
}
SEGMENTS = int(V.P("peel_segments"))


def _E(k):
    return EXTRA[k][0]


# =============================================================================================== loads per token
def cut_force(th, s, uG, g):
    return g.F_skin + M.toughness(th, s) * np.exp(np.exp(th["lnsigG"]) * uG) * g.d_max


def tau_of(th, s, uT):
    return M.tau_base(th, s) * np.exp(np.exp(th["lnsigU"]) * uT)


def bridge_torque(th, s, g, covered_deg):
    """Uncut flesh arc torn by the twist: flesh shear strength x polar moment of the uncut annulus sector
    (avocado_process.bridge_torque_capacity over the latents; annulus between the seed coat and the skin)."""
    unc = np.radians(max(0.0, 360.0 - covered_deg))
    rs, rd = g.d_max + g.b, g.b
    return M.shear(th, s) * (rs ** 3 - rd ** 3) / 3.0 * unc


def twist_torque(th, s, tau, g, branch, covered_deg=360.0, quarter=False):
    t_eff = tau if branch == "clean" else M.torn_strength(th, s, tau, quarter)
    if quarter:
        return t_eff * (g.A / 2) * g.r * _E("quarter_peel_front")
    return t_eff * g.A * g.r + bridge_torque(th, s, g, covered_deg)


def p_mash(th, s, thickness_mm):
    s0 = _E("mash_stage") + _E("mash_slope") * (thickness_mm - 10.0) / 10.0
    return 1 / (1 + np.exp(-(s - s0) / _E("mash_width")))


FULL_CUT_DEG = 355.0           # a cut closes on itself at or above this coverage (avocado_process twist_apart, full_cut)


def soft_over(load, limit):
    return ndtr((np.log(load) - math.log(limit)) / M.SIG["th"])


# ================================================================================================= the world
@dataclass
class Geometry2(M.Geometry):
    b: float = 0.015          # m, seed half-width + coat + endocarp
    D: float = 0.066          # m


def geometry(p):
    g = M.geometry_of(p)
    b = p["seed_width_ratio"] * p["seed_length"] * 1e-3 / 2 + (PR.AVOCADO["seed_coat_thickness"][1] +
                                                              PR.AVOCADO["endocarp_thickness"][1]) * 1e-3
    return Geometry2(g.A, g.r, g.d_max, g.F_skin, b, p["diameter_D"] * 1e-3)


@dataclass
class HiddenFruit:
    th: dict                  # scalar law constants and hypotheses
    geom: Geometry2
    s0: float
    zG: float
    zU: float
    coat: str                 # "flesh" | "seed": where the seed coat stays
    F_punct: float
    rng: np.random.Generator
    t_h: float = 0.0
    testa_left: bool = False
    covered_deg: float = 360.0     # how far the last cut went round the seed: world state, set by the cut, read by the twist

    @classmethod
    def draw(cls, th, seed, s0=None, register_seed=None):
        rng = np.random.default_rng(seed)
        p = PR.sample("avocado", register_seed if register_seed is not None else seed)
        th = {k: np.float64(v) for k, v in th.items()}
        pi = 1 / (1 + math.exp(-float(th["logit_coat"])))
        lo, hi = _E("puncture_N")
        return cls(th, geometry(p), float(s0 if s0 is not None else rng.uniform(1.0, 4.6)), float(rng.normal()),
                   float(rng.normal()), "flesh" if rng.random() < pi else "seed", float(rng.uniform(lo, hi)), rng)

    @property
    def s(self):
        return min(5.5, self.s0 + RATE * self.t_h / 24.0)

    def _lognoise(self, x, sd):
        return float(x * math.exp(self.rng.normal(0, sd)))

    def _seen(self, truth):
        return truth if self.rng.random() > M.SIG["perc"] else (not truth)

    def step(self, token, args, S=None):
        """Sample the outcome of one action token. Returns (L3 branch, observation dict)."""
        th, s, g, r = self.th, self.s, self.geom, self.rng
        a = dict(args or {})
        if token == "Look":
            return None, dict(photo_s=float(s + r.normal(0, M.SIG["photo_s"])))
        if token == "Waiting":
            self.t_h += a.get("hours", 24.0)
            return "ripening", {}
        if token == "SqueezeTest":
            F = a.get("F_max_N", 4.0)
            Fb = float(EE.bruise_force(float(penetrometer_force(s)), float(M.E_of(s)), g.D * 1e3,
                                       a.get("instrument", "probe")))
            return ("bruise" if F > Fb else "no bruise"), dict(k=self._lognoise(float(M.k_of(s)), M.SIG["squeeze_k"]))
        if token in ("CutRoundSeed", "QuarterRoundSeed"):
            Fm = a.get("F_max_N", 40.0)
            if self.F_punct > Fm:
                return "no entry", dict(no_entry=True)
            F = float(cut_force(th, s, self.zG, g))
            stalled = r.random() < float(soft_over(F, Fm))
            # the executive turns the fruit `coverage_deg` round under the blade (default: all the way); below
            # FULL_CUT_DEG a flesh bridge stays (avocado_process: measured full_cut = covered_deg >= 355)
            cov = 300.0 if stalled else float(a.get("coverage_deg", 360.0)) if token == "CutRoundSeed" else 360.0
            partly = stalled or cov < FULL_CUT_DEG
            br = ("partly scored" if partly else "scored") if token == "CutRoundSeed" else \
                ("partly quartered" if partly else "quartered")
            if token == "CutRoundSeed":
                self.covered_deg = cov
            return br, dict(no_entry=False, stalled=bool(stalled), F_peak=None if stalled else self._lognoise(F, M.SIG["force"]),
                            covered_deg=cov)
        tau = float(tau_of(th, s, self.zU))
        if token in ("TwistApart", "LiftQuarter"):
            q = token == "LiftQuarter"
            if q and a.get("k", 1) == 4:
                return "seed in quarter", dict(seed_in_quarter=True)
            pc = float(M.p_clean(th, s, tau, quarter=q))
            clean = r.random() < pc
            T = float(twist_torque(th, s, tau, g, "clean" if clean else "torn", 360.0 if q else self.covered_deg, q))
            Tm = a.get("T_max_Nm", 1.0 if q else 1.5)
            if r.random() < float(soft_over(T, Tm)):
                return "stuck", dict(outcome="stuck", T_peak=None)
            seen = "clean" if self._seen(clean) else "torn"
            return ("clean" if clean else "torn"), dict(outcome=seen, T_peak=self._lognoise(T, M.SIG["torque"]))
        if token == "RemoveSeed":
            method = a.get("method", "spoon")
            if method == "spoon":
                Fs = float(np.exp(th["lnksp"]) * M.spoon_tau(th, s, tau) * g.A)
                if r.random() < float(soft_over(Fs, a.get("F_max_N", 25.0))):
                    return "stuck", dict(stuck=True)
                obs = dict(stuck=False, F_peak=self._lognoise(Fs, M.SIG["force"]))
            else:                                          # knife strike and twist: prohibited on a hand-held half
                Tn = tau * g.A * g.r
                if r.random() < float(soft_over(Tn, a.get("T_max_Nm", 1.0))):
                    return "stuck", dict(stuck=True)
                obs = dict(stuck=False, T_peak=self._lognoise(Tn, M.SIG["torque"]), strike=True)
            pg = float(M.p_gouge(th, s, tau, _E("gouge_base"), _E("gouge_slope")))
            gouge = r.random() < pg
            testa = self.coat == "flesh"
            self.testa_left = testa
            obs.update(testa_visible=self._seen(testa), gouge_visible=self._seen(gouge))
            return "out" + ("+testa" if testa else "") + ("+gouge" if gouge else ""), obs
        if token == "PitQuarter":
            Fs = float(np.exp(th["lnksp"]) * M.spoon_tau(th, s, tau) * g.A / 2)
            if r.random() < float(soft_over(Fs, a.get("F_max_N", 25.0))):
                return "stuck", dict(stuck=True)
            pg = float(M.p_gouge(th, s, tau, _E("gouge_base"), _E("gouge_slope")))
            gouge = r.random() < pg
            return ("out+gouge" if gouge else "out"), dict(stuck=False, F_peak=self._lognoise(Fs, M.SIG["force"]),
                                                           gouge_visible=self._seen(gouge))
        if token == "PeelSeedCoat":
            if self.testa_left and r.random() < _E("peel_coat_success"):
                self.testa_left = False
            return ("left" if self.testa_left else "clean"), dict(testa_visible=self._seen(self.testa_left))
        if token == "SlicePiece":
            n = int(a.get("n_slices", 4))
            th_mm = g.D * 1e3 / n
            F = float(g.F_skin + M.toughness(th, s) * math.exp(math.exp(float(th["lnsigG"])) * self.zG) * (g.D / 2))
            if r.random() < float(soft_over(F, a.get("F_max_N", 40.0))):
                return "stalled", dict(stalled=True)
            k = int(r.binomial(n, float(p_mash(th, s, th_mm))))
            br = "sliced" if k == 0 else ("mashed" if k >= n / 2 else "sliced partly mashed")
            return br, dict(stalled=False, n_mashed=k, n=n)
        if token == "PeelSkin":
            pb, pf = (float(x) for x in M.p_peel(th, s))
            nb, nf = int(r.binomial(SEGMENTS, pb)), int(r.binomial(SEGMENTS, pf))
            return _peel_branch(nb, nf, a.get("feedback", True)), dict(n=SEGMENTS, n_break=nb, n_flesh=nf)
        if token == "Serve":
            return "served", {}
        raise ValueError(token)


def _peel_branch(nb, nf, feedback):
    if nb:
        return "skin left"
    if nf:
        return "scooped" if feedback and nf >= 2 else ("peeled" if feedback else "torn")
    return "peeled"


# ================================================================================================= the belief
class FruitBelief:
    """The robot's belief about one fruit: population particles x s0 grid x (U_G, U_tau) nodes x coat side."""

    def __init__(self, pop: M.Population, geom: Geometry2, prior_s=None):
        self.pop, self.g = pop, geom
        n = pop.M
        self.T = {k: v[:, None, None] for k, v in pop.th.items()}
        self.T2 = {k: v[:, None] for k, v in pop.th.items()}         # for laws of s only: (M, S)
        self.f = np.ones((n, len(S0))) if prior_s is None else np.tile(prior_s, (n, 1))   # s-only factors
        self.gG = np.ones((n, len(S0), NZ))                # U_G group
        self.hT = np.ones((n, len(S0), NZ))                # U_tau group
        self.cf = np.ones((n, 2))                          # coat side: [flesh, seed]
        self.t_h = 0.0
        self.events = []
        self.logscale = 0.0                                # factors are rescaled; this keeps their absolute size

    # -- helpers
    def s_at(self):
        return np.minimum(5.5, S0 + RATE * self.t_h / 24.0)[None, :, None]

    def weights(self):
        """Per particle: the fruit's evidence; and the posterior over particles."""
        pi = 1 / (1 + np.exp(-self.pop.th["logit_coat"]))
        Lc = pi * self.cf[:, 0] + (1 - pi) * self.cf[:, 1]
        L = (self.f * (self.gG * WZ).sum(2) * (self.hT * WZ).sum(2)).mean(1) * Lc
        w = self.pop.w * L
        return w / max(w.sum(), 1e-300), L

    def _norm(self):                                       # keep the factors in range (same constant for all j)
        for a in (self.gG, self.hT, self.f, self.cf):
            m = max(float(a.max()), 1e-300)
            a /= m
            self.logscale += math.log(m)

    def loglik(self):
        """log p(events | Theta_j) for every particle j (absolute: comparable across calls)."""
        _, L = self.weights()
        return np.log(np.maximum(L, 1e-300)) + self.logscale

    # -- observe
    def observe(self, token, args, obs):
        args = dict(args or {})
        self.events.append(dict(token=token, args=args, obs=obs, t_h=self.t_h))
        s, T, g, sig = self.s_at(), self.T, self.g, M.SIG
        uz = Z[None, None, :]
        if token == "Look":
            self.f *= np.exp(-0.5 * ((obs["photo_s"] - s[..., 0]) / sig["photo_s"]) ** 2)
        elif token == "Waiting":
            self.t_h += args.get("hours", 24.0)
        elif token == "SqueezeTest":
            self.f *= np.exp(-0.5 * ((np.log(obs["k"]) - np.log(M.k_of(s[..., 0]))) / sig["squeeze_k"]) ** 2)
        elif token in ("CutRoundSeed", "QuarterRoundSeed"):
            if obs.get("no_entry"):
                pass                                       # the puncture force is the fruit's own, not learned
            else:
                F = cut_force(T, s, uz, g)
                p = soft_over(F, args.get("F_max_N", 40.0))
                self.gG *= p if obs["stalled"] else (1 - p) * M.lognorm_pdf(obs["F_peak"], np.log(F), sig["force"])
        elif token in ("TwistApart", "LiftQuarter"):
            q = token == "LiftQuarter"
            if not obs.get("seed_in_quarter"):
                tau = tau_of(T, s, uz)
                pc = M.p_clean(T, s, tau, quarter=q)
                Tm = args.get("T_max_Nm", 1.0 if q else 1.5)
                tot = 0.0
                for br, pb in (("clean", pc), ("torn", 1 - pc)):
                    Tn = twist_torque(T, s, tau, g, br, args.get("covered_deg", 360.0), q)
                    pst = soft_over(Tn, Tm)
                    if obs["outcome"] == "stuck":
                        tot = tot + pb * pst
                    else:
                        seen = (1 - sig["perc"]) if obs["outcome"] == br else sig["perc"]
                        tot = tot + pb * (1 - pst) * seen * M.lognorm_pdf(obs["T_peak"], np.log(Tn), sig["torque"])
                self.hT *= tot
        elif token == "RemoveSeed":
            tau = tau_of(T, s, uz)
            if args.get("method", "spoon") == "spoon":
                load, lim, key, sd = np.exp(T["lnksp"]) * M.spoon_tau(T, s, tau) * g.A, args.get("F_max_N", 25.0), "F_peak", sig["force"]
            else:
                load, lim, key, sd = tau * g.A * g.r, args.get("T_max_Nm", 1.0), "T_peak", sig["torque"]
            p = soft_over(load, lim)
            if obs["stuck"]:
                self.hT *= p
            else:
                pg = M.p_gouge(T, s, tau, _E("gouge_base"), _E("gouge_slope"))
                gv = obs["gouge_visible"]
                pgs = pg * ((1 - sig["perc"]) if gv else sig["perc"]) + (1 - pg) * (sig["perc"] if gv else 1 - sig["perc"])
                self.hT *= (1 - p) * M.lognorm_pdf(obs[key], np.log(load), sd) * pgs
                tv = obs["testa_visible"]
                self.cf *= np.array([(1 - sig["perc"]) if tv else sig["perc"], sig["perc"] if tv else 1 - sig["perc"]])
        elif token == "PitQuarter":
            tau = tau_of(T, s, uz)
            load = np.exp(T["lnksp"]) * M.spoon_tau(T, s, tau) * g.A / 2
            p = soft_over(load, args.get("F_max_N", 25.0))
            if obs["stuck"]:
                self.hT *= p
            else:
                pg = M.p_gouge(T, s, tau, _E("gouge_base"), _E("gouge_slope"))
                gv = obs["gouge_visible"]
                pgs = pg * ((1 - sig["perc"]) if gv else sig["perc"]) + (1 - pg) * (sig["perc"] if gv else 1 - sig["perc"])
                self.hT *= (1 - p) * M.lognorm_pdf(obs["F_peak"], np.log(load), sig["force"]) * pgs
        elif token == "PeelSeedCoat":
            ps, e = _E("peel_coat_success"), sig["perc"]
            pv_flesh = (1 - ps) * (1 - e) + ps * e             # sheets still there (flesh side) and seen
            self.cf *= np.array([pv_flesh if obs["testa_visible"] else 1 - pv_flesh,
                                 e if obs["testa_visible"] else 1 - e])
        elif token == "SlicePiece":
            n = obs.get("n", args.get("n_slices", 4))
            Fs = g.F_skin + M.toughness(T, s) * np.exp(np.exp(T["lnsigG"]) * uz) * (g.D / 2)
            p = soft_over(Fs, args.get("F_max_N", 40.0))
            if obs["stalled"]:
                self.gG *= p
            else:
                self.gG *= 1 - p
                pm = p_mash(T, s[..., 0], g.D * 1e3 / n)
                k = obs["n_mashed"]
                self.f *= pm ** k * (1 - pm) ** (n - k)
        elif token == "PeelSkin":
            pb, pf = M.p_peel(self.T2, s[..., 0])
            n, kb, kf = obs["n"], obs["n_break"], obs["n_flesh"]
            self.f *= pb ** kb * (1 - pb) ** (n - kb) * pf ** kf * (1 - pf) ** (n - kf)
        self._norm()

    # -- predict
    def predict(self, token, args=None):
        """{branch: (p, lo, hi)}: total probability and the epistemic 5-95 % interval over Theta."""
        a = dict(args or {})
        s, T, g = self.s_at(), self.T, self.g
        uz = Z[None, None, :]
        w, _ = self.weights()
        # posterior over (s, u) per particle, by group
        fs = self.f * (self.gG * WZ).sum(2) * (self.hT * WZ).sum(2)
        fs = fs / np.maximum(fs.sum(1, keepdims=True), 1e-300)
        qT = self.hT * WZ / np.maximum((self.hT * WZ).sum(2, keepdims=True), 1e-300)        # p(u_tau | s)
        qG = self.gG * WZ / np.maximum((self.gG * WZ).sum(2, keepdims=True), 1e-300)
        Es = lambda x: (fs * x).sum(1)                                          # noqa: E731 - over s
        EuT = lambda x: (qT * x).sum(2)                                          # noqa: E731
        EuG = lambda x: (qG * x).sum(2)                                          # noqa: E731
        pi = 1 / (1 + np.exp(-self.pop.th["logit_coat"]))
        pfl = pi * self.cf[:, 0] / np.maximum(pi * self.cf[:, 0] + (1 - pi) * self.cf[:, 1], 1e-300)
        P = {}
        if token == "SqueezeTest":
            F = a.get("F_max_N", 4.0)
            Fb = EE.bruise_force(penetrometer_force(s[0, :, 0]), M.E_of(s[0, :, 0]), g.D * 1e3, a.get("instrument", "probe"))
            pb = Es(np.broadcast_to((F > Fb).astype(float), fs.shape))
            P = {"bruise": pb, "no bruise": 1 - pb}
        elif token in ("CutRoundSeed", "QuarterRoundSeed"):
            lo, hi = _E("puncture_N")
            p_ne = float(np.clip((hi - a.get("F_max_N", 40.0)) / (hi - lo), 0, 1))
            pst = Es(EuG(soft_over(cut_force(T, s, uz, g), a.get("F_max_N", 40.0))))
            full, part = ("scored", "partly scored") if token == "CutRoundSeed" else ("quartered", "partly quartered")
            P = {full: (1 - p_ne) * (1 - pst), part: (1 - p_ne) * pst, "no entry": np.full_like(pst, p_ne)}
        elif token in ("TwistApart", "LiftQuarter"):
            q = token == "LiftQuarter"
            if q and a.get("k", 1) == 4:
                P = {"seed in quarter": np.ones(len(w))}
            else:
                tau = tau_of(T, s, uz)
                pc = M.p_clean(T, s, tau, quarter=q)
                Tm = a.get("T_max_Nm", 1.0 if q else 1.5)
                stc = soft_over(twist_torque(T, s, tau, g, "clean", a.get("covered_deg", 360.0), q), Tm)
                stt = soft_over(twist_torque(T, s, tau, g, "torn", a.get("covered_deg", 360.0), q), Tm)
                P = {"clean": Es(EuT(pc * (1 - stc))), "torn": Es(EuT((1 - pc) * (1 - stt))),
                     "stuck": Es(EuT(pc * stc + (1 - pc) * stt))}
        elif token == "RemoveSeed":
            tau = tau_of(T, s, uz)
            load = np.exp(T["lnksp"]) * M.spoon_tau(T, s, tau) * g.A if a.get("method", "spoon") == "spoon" else tau * g.A * g.r
            lim = a.get("F_max_N", 25.0) if a.get("method", "spoon") == "spoon" else a.get("T_max_Nm", 1.0)
            pst = soft_over(load, lim)
            pg = M.p_gouge(T, s, tau, _E("gouge_base"), _E("gouge_slope"))
            out_g, out_ng, stuck = Es(EuT((1 - pst) * pg)), Es(EuT((1 - pst) * (1 - pg))), Es(EuT(pst))
            P = {"out": out_ng * (1 - pfl), "out+gouge": out_g * (1 - pfl), "out+testa": out_ng * pfl,
                 "out+testa+gouge": out_g * pfl, "stuck": stuck}
        elif token == "PitQuarter":
            tau = tau_of(T, s, uz)
            pst = soft_over(np.exp(T["lnksp"]) * M.spoon_tau(T, s, tau) * g.A / 2, a.get("F_max_N", 25.0))
            pg = M.p_gouge(T, s, tau, _E("gouge_base"), _E("gouge_slope"))
            P = {"out": Es(EuT((1 - pst) * (1 - pg))), "out+gouge": Es(EuT((1 - pst) * pg)), "stuck": Es(EuT(pst))}
        elif token == "PeelSeedCoat":
            ps = _E("peel_coat_success")
            P = {"clean": np.full(len(w), ps), "left": np.full(len(w), 1 - ps)}
        elif token == "SlicePiece":
            n = int(a.get("n_slices", 4))
            Fs = g.F_skin + M.toughness(T, s) * np.exp(np.exp(T["lnsigG"]) * uz) * (g.D / 2)
            st = EuG(soft_over(Fs, a.get("F_max_N", 40.0)))          # (M, S): stall and mash share s
            pm = np.broadcast_to(p_mash(T, s[..., 0], g.D * 1e3 / n), st.shape)
            from scipy.stats import binom
            p0 = (1 - pm) ** n
            ph = np.sum([binom.pmf(k, n, pm) for k in range(int(math.ceil(n / 2)), n + 1)], axis=0)
            P = {"sliced": Es((1 - st) * p0), "sliced partly mashed": Es((1 - st) * (1 - p0 - ph)),
                 "mashed": Es((1 - st) * ph), "stalled": Es(st)}
        elif token == "PeelSkin":
            pb, pf = M.p_peel(self.T2, s[..., 0])
            no_b = (1 - pb) ** SEGMENTS
            no_f = (1 - pf) ** SEGMENTS
            one_f = SEGMENTS * pf * (1 - pf) ** (SEGMENTS - 1)
            if a.get("feedback", True):                    # one flesh segment: the switch saves it; two: spoon
                P = {"skin left": Es(1 - no_b), "peeled": Es(no_b * (no_f + one_f)),
                     "scooped": Es(no_b * (1 - no_f - one_f)), "torn": np.zeros(len(w))}
            else:
                P = {"skin left": Es(1 - no_b), "peeled": Es(no_b * no_f), "torn": Es(no_b * (1 - no_f)),
                     "scooped": np.zeros(len(w))}
        elif token in ("Serve", "Waiting"):
            P = {"served" if token == "Serve" else "ripening": np.ones(len(w))}
        else:
            raise ValueError(token)
        return {b: _interval(np.asarray(p, float), w) for b, p in P.items()}

    def latents(self):
        """Posterior of the fruit's ripeness (now) and of ln tau (seed interface), with the share of ln tau's variance
        that is still the fruit's own factor U_tau (the dark matter left)."""
        w, _ = self.weights()
        fs = self.f * (self.gG * WZ).sum(2) * (self.hT * WZ).sum(2)
        fs = fs / np.maximum(fs.sum(1, keepdims=True), 1e-300)
        s_now = self.s_at()[0, :, 0]
        ps = (w[:, None] * fs).sum(0)
        ms = float((ps * s_now).sum())
        sds = float(math.sqrt(max((ps * (s_now - ms) ** 2).sum(), 0)))
        qT = self.hT * WZ / np.maximum((self.hT * WZ).sum(2, keepdims=True), 1e-300)
        lt = np.log(tau_of(self.T, self.s_at(), Z[None, None, :]))
        m = (w[:, None, None] * fs[:, :, None] * qT * lt).sum()
        v = (w[:, None, None] * fs[:, :, None] * qT * (lt - m) ** 2).sum()
        mu_U = (qT * Z[None, None, :]).sum(2)
        var_U = (w[:, None] * fs * ((qT * Z[None, None, :] ** 2).sum(2) - mu_U ** 2)).sum()
        own = float(var_U * np.sum(w * np.exp(self.pop.th["lnsigU"]) ** 2) / max(v, 1e-12))
        pi = 1 / (1 + np.exp(-self.pop.th["logit_coat"]))
        pfl = float(np.sum(w * pi * self.cf[:, 0] / np.maximum(pi * self.cf[:, 0] + (1 - pi) * self.cf[:, 1], 1e-300)))
        return dict(ripeness=dict(mean=ms, sd=sds), ln_tau=dict(mean=float(m), sd=float(math.sqrt(max(v, 0))),
                                                                tau_kPa=float(math.exp(m) / 1e3)),
                    own_share_of_ln_tau_variance=min(own, 1.0), p_coat_stays_in_flesh=pfl,
                    hypotheses={h: {lab: float(w[self.pop.th[h] == i].sum()) for i, lab in enumerate(M.HYP[h])}
                                for h in M.HYP})

    # -- escalation to the simulator (L2)
    def physics_samples(self, n=8, seed=0):
        """n draws of (Theta, s, U) from the belief, turned into the template's physics parameters: the bond
        capacities of the seed interface (twist: half_b side; spoon: half_a side; quarters) and the flesh modulus."""
        rng = np.random.default_rng(seed)
        w, _ = self.weights()
        fs = self.f * (self.gG * WZ).sum(2) * (self.hT * WZ).sum(2)
        out = []
        for j in rng.choice(len(w), n, p=w):
            ps = fs[j] / fs[j].sum()
            i = rng.choice(len(S0), p=ps)
            qT = self.hT[j, i] * WZ / (self.hT[j, i] * WZ).sum()
            u = Z[rng.choice(NZ, p=qT)]
            th = {k: v[j] for k, v in self.pop.th.items()}
            s = float(self.s_at()[0, i, 0])
            tau = float(tau_of(th, s, u))
            clean = rng.random() < float(M.p_clean(th, s, tau))
            out.append(dict(s=s, tau_kPa=tau / 1e3, branch="clean" if clean else "torn", E_MPa=float(M.E_of(s)),
                            hypotheses=dict(H_tau=M.HYP["H_tau"][int(th["H_tau"])], H_clean=M.HYP["H_clean"][int(th["H_clean"])]),
                            caps_Nm={"SeedFleshBond:b": float(twist_torque(th, s, tau, self.g, "clean" if clean else "torn")),
                                     "SeedFleshBond:a": float(tau * self.g.A * self.g.r * 1.5),
                                     "QuarterSeedBond": float(twist_torque(th, s, tau, self.g, "clean", quarter=True))},
                            spoon_force_cap_N=float(np.exp(th["lnksp"]) * M.spoon_tau(th, s, tau) * self.g.A)))
        return out


class _Particles:
    """A bare particle set (Theta arrays, equal weights) for likelihood evaluations."""

    def __init__(self, th):
        self.th = th
        self.M = len(next(iter(th.values())))
        self.w = np.full(self.M, 1.0 / self.M)


@dataclass
class FruitEvents:
    """One earlier fruit as the robot recorded it: its geometry and its events (for learning over fruit)."""
    geom: Geometry2
    events: list
    truth: dict = field(default_factory=dict)

    def loglik(self, th):
        b = FruitBelief(_Particles(th), self.geom)
        for e in self.events:
            b.observe(e["token"], e["args"], e["obs"])
        return b.loglik()


def protocol_fruit(th_world, seed, register_seed, design):
    """An earlier fruit under a fixed protocol: look, squeeze, cut, twist, pit with a spoon, peel (no feedback)."""
    w = HiddenFruit.draw(th_world, seed, register_seed=register_seed)
    ev = []

    def do(token, args):
        b, obs = w.step(token, args)
        ev.append(dict(token=token, args=args, obs=obs, branch=b))
        return b
    do("Look", {})
    do("SqueezeTest", dict(F_max_N=2.0))
    if do("CutRoundSeed", dict(F_max_N=design["F_cut"])) == "scored":
        if do("TwistApart", dict(T_max_Nm=design["T_max"])) != "stuck":
            if do("RemoveSeed", dict(method="spoon", F_max_N=design["F_spoon"])) != "stuck":
                do("PeelSkin", dict(feedback=False))
    return FruitEvents(w.geom, ev, dict(s0=w.s0, coat=w.coat, zU=w.zU, zG=w.zG))


def _interval(p, w):
    o = np.argsort(p)
    c = np.cumsum(w[o])
    lo = float(p[o][min(np.searchsorted(c, 0.05), len(c) - 1)])
    hi = float(p[o][min(np.searchsorted(c, 0.95), len(c) - 1)])
    return dict(p=float(np.sum(w * p)), lo=lo, hi=hi)
