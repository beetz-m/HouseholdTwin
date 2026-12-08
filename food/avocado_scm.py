"""Structural causal model (SCM) of avocado preparation: the process laws as hypotheses, fitted to what the robot
observes through a mechanism noisifier, with controllable uncertainty, in emulation mode (no physics stepping).

The causal graph (latent nodes per fruit; laws = edges with population parameters Theta shared by Hass fruit):

    ripeness s ──► flesh modulus E(s) ──┬─► cutting toughness  G = G0 (E/Eu)^bG · U_G
     (photo, squeeze observe s)         ├─► seed adhesion      tau = tau_b(s; H_tau) · U_tau
                                        ├─► flesh shear        sh = c_sh · E
                                        ├─► clean release      H_clean: A logistic in s | B tau < kappa · sh
                                        └─► peel               strip break, flesh away (logistics in s)
    coat side (seed | flesh): a root with a population share pi_coat (no known cause; cs42 leaves it open)

Mechanism noisifier. Each fruit has its own exogenous factors U_G, U_tau (log-normal, sd sigma_G, sigma_U learned):
the "dark matter" of the fruit. They sit on the mechanism, not on the outputs, so a fruit with a strong seed-flesh
interface twists hard AND pits hard (twist torque and spoon force share U_tau). Threshold outcomes (stall, stuck) are
soft: P = Phi((ln load - ln limit) / sigma_th).

Hypotheses (competing law forms; the posterior over them is part of the result):
  H_tau   A: tau = tau0 (E/Eu)^a                     (the twin's former law, avocado_materials.interface_strength_A)
          B: tau = tau_lo + (tau_hi - tau_lo) / (1 + exp((s - s_tau) / w))   (the interface's own softening,
             avocado_materials.interface_strength: the twin's law since 2026-12-08)
  H_clean A: P(clean) = logistic((s - s0) / 0.25)    (the former imposed draw, avocado_materials.p_clean_A)
          B: clean iff tau < kappa · sh · U_f, P = Phi((ln(kappa sh) - ln tau) / sigma_f)   (crack-path competition,
             avocado_materials.crack; a quarter or the spoon multiplies kappa by crack_kappa_peel_front)
H_tau = B, H_clean = B at the prior medians reproduces the twin's process laws (tested; until 2026-12-08 it was A).
Material functions (E, toughness, shear, the B form) are read from food/avocado_materials.py.

Inference.
  - per fruit (in the loop): a grid over s from photo + squeeze; quadrature over U_G, U_tau; for every population
    particle j the predictive outcome probabilities p_j. The total probability is sum_j w_j p_j (aleatoric +
    epistemic); the spread of p_j over j is the epistemic (law) uncertainty: the controllable part, it shrinks with
    episodes and with the number of particles.
  - across fruit: sequential Monte Carlo over Theta and the hypotheses, one episode at a time, with Liu-West kernel
    shrinkage (approximate) and resampling when the effective sample size drops below half.
Everything is CPU numpy; nothing is stepped.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.special import ndtr

from food import avocado_materials as MAT
from food import avocado_vignette as V
from food import params as PR

A_REG = PR.AVOCADO
EU = MAT.E_UNRIPE                                          # MPa, unripe modulus (farinas2021 endpoint)
S_GRID = np.linspace(1.0, 5.0, 161)
NU = 81                                                    # quadrature nodes per exogenous factor: a torque reading
Z = np.linspace(-4.0, 4.0, NU)                             # pins U to ~0.05 / sigma_U, so nodes must be dense and
WZ = np.exp(-0.5 * Z ** 2)                                 # reach the tails (24 equal-probability nodes reached only
WZ = WZ / WZ.sum()                                         # +-2.04 sd and biased sigma_U upward; 2026-12-04)
K_TABLE = ([1, 2, 3, 4, 4.5, 5], [7.0, 5.4, 3.3, 2.4, 2.1, 1.8])   # squeeze k at 4 N, N/mm (register, DERIVED)
SIG = dict(photo_s=0.7, squeeze_k=0.10, force=0.08, torque=0.05, th=0.05, perc=0.05, clean_B=MAT.SIGMA_F)
"""observation noise: photo ripeness sd (avocado_vision chart), squeeze k (log), force and torque readings (log,
as the process laws' own noise), soft threshold width (log), perception error of a seen outcome, width of the
mechanistic clean-release threshold (log: the flesh's per-fruit factor, register flesh_strength_factor). All
ILLUSTRATIVE."""


# ============================================================================================ population parameters
# name: (prior kind, a, b, status of the law constant it stands for)
PRIORS = {
    "lnG0": ("normal", math.log(A_REG["flesh_cut_toughness_unripe"][1]), 0.7, "ANALOGUE (jamdagni2019)"),
    "bG": ("normal", 0.5, 0.2, "ILLUSTRATIVE"),
    "lnsigG": ("normal", math.log(0.2), 0.4, "noisifier"),
    "lntau0": ("normal", math.log(A_REG["seed_adhesion_unripe"][1] * 1e3), 0.7, "ILLUSTRATIVE"),
    "a": ("normal", 0.7, 0.25, "ILLUSTRATIVE"),
    "lntau_hi": ("normal", math.log(MAT.value("interface_strength_unripe") * 1e3), 0.7, "hypothesis B (ILLUSTRATIVE)"),
    "lntau_lo": ("normal", math.log(MAT.value("interface_strength_ripe") * 1e3), 0.7, "hypothesis B (ILLUSTRATIVE)"),
    "s_tau": ("normal", MAT.value("interface_softening_stage"), 0.6, "hypothesis B (ILLUSTRATIVE)"),
    "lnsigU": ("normal", math.log(0.3), 0.4, "noisifier"),
    "s0": ("normal", A_REG["clean_twist_stage"][1], 0.5, "ILLUSTRATIVE"),
    "lnkappa": ("normal", math.log(MAT.value("crack_kappa_twist")), 0.7, "hypothesis B (ILLUSTRATIVE)"),
    "lncsh": ("normal", math.log(A_REG["flesh_shear_ratio"][1]), 0.7, "DERIVED (no avocado strength held)"),
    "lnksp": ("normal", math.log(0.3), 0.4, "ILLUSTRATIVE"),
    "logit_coat": ("normal", math.log(0.15 / 0.85), 1.0, "SOURCED-VERIFY (pp139: the coat adheres to the seed)"),
    "s_rel": ("normal", V.P("peel_release_stage"), 0.7, "ILLUSTRATIVE (GAP: no peel force held)"),
    "s_fl": ("normal", V.P("peel_flesh_stage"), 0.5, "ILLUSTRATIVE"),
}
HYP = {"H_tau": ("A", "B"), "H_clean": ("A", "B")}
CODE_LAWS = dict({k: v[1] for k, v in PRIORS.items()}, H_tau=1, H_clean=1)   # the twin's laws as they are coded
FORMER_LAWS = dict({k: v[1] for k, v in PRIORS.items()}, H_tau=0, H_clean=0)  # the laws before 2026-12-08


def sample_prior(rng, M):
    th = {k: rng.normal(a, b, M) for k, (_, a, b, _) in PRIORS.items()}
    for h in HYP:
        th[h] = rng.integers(0, 2, M)
    return th


# ============================================================================================ the mechanism (laws)
def E_of(s):
    return np.asarray(MAT.E(np.clip(s, 1, 5)), float)


def tau_base(th, s):
    """Seed-flesh interface strength (Pa) before the fruit's own factor U_tau; th arrays broadcast against s."""
    E = E_of(s)
    A_ = np.exp(th["lntau0"]) * (E / EU) ** th["a"]
    lo, hi = np.exp(th["lntau_lo"]), np.exp(th["lntau_hi"])
    B_ = MAT.interface_softening(s, hi, lo, th["s_tau"], MAT.value("interface_softening_width"))
    return np.where(th["H_tau"] == 0, A_, B_)


def shear(th, s):
    return np.exp(th["lncsh"]) * E_of(s) * 1e6


def toughness(th, s):
    return np.exp(th["lnG0"]) * (E_of(s) / EU) ** th["bG"]


def _kappa(th, quarter):
    return np.exp(th["lnkappa"]) * (MAT.value("crack_kappa_peel_front") if quarter else 1.0)


def p_clean(th, s, tau, quarter=False):
    """P(clean) given the fruit's interface strength tau. A: the former logistic (a quarter: shifted by
    quarter_clean_shift); B: the crack-path competition over the flesh's per-fruit factor (a quarter: peel front)."""
    A_ = 1 / (1 + np.exp(-(s + (V.P("quarter_clean_shift") if quarter else 0.0) - th["s0"]) / 0.25))
    B_ = ndtr((np.log(_kappa(th, quarter) * shear(th, s)) - np.log(tau)) / SIG["clean_B"])
    return np.where(th["H_clean"] == 0, A_, B_)


def torn_strength(th, s, tau, quarter=False):
    """Strength along a torn path. A: min(shear, 1.5 tau) (the former law); B: the flesh under the loading, kappa sh
    (the median flesh factor)."""
    return np.where(th["H_clean"] == 0, np.minimum(shear(th, s), 1.5 * tau), _kappa(th, quarter) * shear(th, s))


def spoon_tau(th, s, tau):
    """Strength the spoon's lever works against. A: the interface; B: the weaker of interface and flesh under a
    peel front (avocado_materials.spoon_release)."""
    return np.where(th["H_clean"] == 0, tau, np.minimum(tau, _kappa(th, True) * shear(th, s)))


def p_gouge(th, s, tau, base, slope, quarter=False):
    """The spoon takes flesh. A: base + slope (1 - p_clean) (the former rule); B: the crack runs into the flesh under
    the peel front, or a rim accident (register spoon_rim_gouge)."""
    A_ = base + slope * (1 - p_clean(dict(th, H_clean=np.zeros_like(th["H_clean"])), s, tau))
    f = MAT.value("spoon_rim_gouge")
    B_ = f + (1 - f) * (1 - p_clean(dict(th, H_clean=np.ones_like(th["H_clean"])), s, tau, quarter=True))
    return np.where(th["H_clean"] == 0, A_, B_)


def p_peel(th, s):
    pb = 1 / (1 + np.exp((s - th["s_rel"]) / V.P("peel_release_width")))
    f = V.P("peel_flesh_floor")
    pf = f + (1 - f) * 1 / (1 + np.exp(-(s - th["s_fl"]) / V.P("peel_flesh_width")))
    return pb, pf


def k_of(s):
    return np.interp(s, *K_TABLE)


def lognorm_pdf(x, mu_ln, sd):
    return np.exp(-0.5 * ((np.log(x) - mu_ln) / sd) ** 2) / (x * sd * math.sqrt(2 * math.pi))


# ================================================================================================= one fruit
@dataclass
class Geometry:
    """What the robot knows of the fruit's geometry (measured or from the photo; treated as known here)."""
    A: float          # m2, half the seed surface (the interface a half releases)
    r: float          # m, its mean lever arm
    d_max: float      # m, deepest flesh the blade crosses (skin to seed coat)
    F_skin: float     # N, skin cutting share of the blade force


def geometry_of(p):
    L = p["seed_length"] * 1e-3
    W = p["seed_width_ratio"] * L
    a, b = L / 2, W / 2
    q = 1.6075
    area = 4 * math.pi * (((a * b) ** q + (a * b) ** q + (b * b) ** q) / 3) ** (1 / q)
    gap = (A_REG["seed_coat_thickness"][1] + A_REG["endocarp_thickness"][1]) * 1e-3
    d = p["diameter_D"] * 1e-3 / 2 - p["skin_thickness"] * 1e-3 - b - gap
    if "skin_cut_resistance" not in p:
        # no default: the register makes it a random parameter (ANALOGUE, lognormal median 0.45 N/mm); the former
        # default 2.25 overstated the skin's share of the cut force about 5x and biased every belief built without it
        # (docs/ABSTRACTION_LEDGER.md, A-skin-cut). Pass a register sample, a belief's draw, or the register median.
        raise KeyError("geometry_of needs skin_cut_resistance (N/mm); see params.AVOCADO['skin_cut_resistance']")
    return Geometry(area / 2, 0.6 * b, d, p["skin_cut_resistance"] * p["skin_thickness"])


@dataclass
class Episode:
    """One fruit's observations, in the order the robot makes them (None = not made)."""
    geom: Geometry
    photo_s: float = None
    squeeze_k: float = None
    cut: dict = None          # F_max, stalled, F_peak
    twist: dict = None        # T_max, outcome (stuck | clean | torn), T_peak
    spoon: dict = None        # F_max, stuck, F_peak
    coat_visible: bool = None
    peel: dict = None         # n, n_break, n_flesh
    truth: dict = field(default_factory=dict)


def simulate(th, rng, geom, s, design):
    """The world (emulation): one episode from a single Theta (scalars) and the fruit's latents."""
    zG, zU = rng.normal(size=2)
    coat_flesh = rng.random() < 1 / (1 + math.exp(-th["logit_coat"]))
    ep = Episode(geom, truth=dict(s=s, zG=zG, zU=zU, coat="flesh" if coat_flesh else "seed"))
    ep.photo_s = float(s + rng.normal(0, SIG["photo_s"]))
    ep.squeeze_k = float(k_of(s) * math.exp(rng.normal(0, SIG["squeeze_k"])))
    G = float(toughness(th, s)) * math.exp(math.exp(th["lnsigG"]) * zG)
    F = geom.F_skin + G * geom.d_max
    stalled = rng.random() < ndtr((math.log(F) - math.log(design["F_cut"])) / SIG["th"])
    ep.cut = dict(F_max=design["F_cut"], stalled=bool(stalled),
                  F_peak=None if stalled else float(F * math.exp(rng.normal(0, SIG["force"]))))
    if stalled:
        return ep
    tau = float(tau_base(th, s)) * math.exp(math.exp(th["lnsigU"]) * zU)
    clean = rng.random() < float(p_clean(th, s, tau))
    t_eff = tau if clean else float(torn_strength(th, s, tau))
    T = t_eff * geom.A * geom.r
    stuck = rng.random() < ndtr((math.log(T) - math.log(design["T_max"])) / SIG["th"])
    seen = ("clean" if clean else "torn") if rng.random() > SIG["perc"] else ("torn" if clean else "clean")
    ep.twist = dict(T_max=design["T_max"], outcome="stuck" if stuck else seen,
                    T_peak=None if stuck else float(T * math.exp(rng.normal(0, SIG["torque"]))))
    ep.truth.update(tau=tau, clean=bool(clean), T_need=T)
    if stuck:
        return ep
    Fs = math.exp(th["lnksp"]) * float(spoon_tau(th, s, tau)) * geom.A
    sstuck = rng.random() < ndtr((math.log(Fs) - math.log(design["F_spoon"])) / SIG["th"])
    ep.spoon = dict(F_max=design["F_spoon"], stuck=bool(sstuck),
                    F_peak=None if sstuck else float(Fs * math.exp(rng.normal(0, SIG["force"]))))
    if sstuck:
        return ep
    ep.coat_visible = bool(coat_flesh) if rng.random() > SIG["perc"] else (not coat_flesh)
    pb, pf = p_peel({k: np.float64(v) for k, v in th.items()}, s)
    n = int(V.P("peel_segments"))
    ep.peel = dict(n=n, n_break=int(rng.binomial(n, float(pb))), n_flesh=int(rng.binomial(n, float(pf))))
    return ep


# ======================================================================================== likelihood per particle
def s_nodes(ep, n=16):
    """Ripeness nodes from photo + squeeze (Theta-independent): equal-weight quantiles of the grid posterior over the
    register's prior U(1, 4.6) widened to 5 (fruit past the window)."""
    w = np.ones_like(S_GRID)
    if ep.photo_s is not None:
        w *= np.exp(-0.5 * ((ep.photo_s - S_GRID) / SIG["photo_s"]) ** 2)
    if ep.squeeze_k is not None:
        w *= np.exp(-0.5 * ((np.log(ep.squeeze_k) - np.log(k_of(S_GRID))) / SIG["squeeze_k"]) ** 2)
    c = np.cumsum(w)
    c /= c[-1]
    return np.interp((np.arange(n) + 0.5) / n, c, S_GRID)


def _P(th, sl=None):
    return {k: (v[:, None, None] if sl is None else v[sl][:, None, None]) for k, v in th.items()}


def episode_likelihood(th, ep, upto=None):
    """p(observations after photo + squeeze | Theta_j) for every particle j (vector over j). `upto` limits the
    observations used: 'cut', 'twist', 'spoon', 'coat', 'peel' (inclusive)."""
    order = ["cut", "twist", "spoon", "coat", "peel"]
    use = set(order[: order.index(upto) + 1]) if upto else set(order)
    s = s_nodes(ep)[None, :, None]                         # (1, Ns, 1)
    T = _P(th)
    g = ep.geom
    L = np.ones((len(th["a"]), s.shape[1], 1))
    if "cut" in use and ep.cut is not None:
        G = toughness(T, s) * np.exp(np.exp(T["lnsigG"]) * Z[None, None, :])
        F = g.F_skin + G * g.d_max
        p_st = ndtr((np.log(F) - math.log(ep.cut["F_max"])) / SIG["th"])
        Lc = p_st if ep.cut["stalled"] else (1 - p_st) * lognorm_pdf(ep.cut["F_peak"], np.log(F), SIG["force"])
        L = L * (Lc * WZ).sum(2, keepdims=True)
    if ep.twist is not None and "twist" in use:
        tau = tau_base(T, s) * np.exp(np.exp(T["lnsigU"]) * Z[None, None, :])
        pc = p_clean(T, s, tau)
        sh = shear(T, s)
        Lu = np.zeros_like(tau)
        for branch, pb in (("clean", pc), ("torn", 1 - pc)):
            t_eff = tau if branch == "clean" else torn_strength(T, s, tau)
            Tn = t_eff * g.A * g.r
            p_stuck = ndtr((np.log(Tn) - math.log(ep.twist["T_max"])) / SIG["th"])
            o = ep.twist["outcome"]
            if o == "stuck":
                term = p_stuck
            else:
                seen = (1 - SIG["perc"]) if o == branch else SIG["perc"]
                term = (1 - p_stuck) * seen * lognorm_pdf(ep.twist["T_peak"], np.log(Tn), SIG["torque"])
            if ep.spoon is not None and "spoon" in use:
                Fs = np.exp(T["lnksp"]) * spoon_tau(T, s, tau) * g.A
                ps = ndtr((np.log(Fs) - math.log(ep.spoon["F_max"])) / SIG["th"])
                term = term * (ps if ep.spoon["stuck"] else
                               (1 - ps) * lognorm_pdf(ep.spoon["F_peak"], np.log(Fs), SIG["force"]))
            Lu = Lu + pb * term
        L = L * (Lu * WZ).sum(2, keepdims=True)
    if ep.peel is not None and "peel" in use:
        pb, pf = p_peel(T, s)
        n, kb, kf = ep.peel["n"], ep.peel["n_break"], ep.peel["n_flesh"]
        L = L * (pb ** kb * (1 - pb) ** (n - kb) * pf ** kf * (1 - pf) ** (n - kf))
    out = L.mean((1, 2))
    if ep.coat_visible is not None and "coat" in use:
        pi = 1 / (1 + np.exp(-th["logit_coat"]))
        pv = pi * (1 - SIG["perc"]) + (1 - pi) * SIG["perc"]
        out = out * (pv if ep.coat_visible else 1 - pv)
    return out


# ================================================================================================ learning (SMC)
class Population:
    """Particles over the population parameters Theta and the law hypotheses."""

    def __init__(self, M=3000, seed=0, fixed=None):
        self.rng = np.random.default_rng(seed)
        self.th = sample_prior(self.rng, M)
        if fixed:                                          # e.g. CODE_LAWS: the twin's laws, no uncertainty
            for k, v in fixed.items():
                self.th[k] = np.full(M, v, type(v) if isinstance(v, int) else float)
        self.logw = np.zeros(M)
        self.M, self.n_episodes, self.log_evidence = M, 0, 0.0
        self.history, self.accept, self.switches = [], [], []

    @property
    def w(self):
        w = np.exp(self.logw - self.logw.max())
        return w / w.sum()

    def ess(self):
        return 1 / np.sum(self.w ** 2)

    @staticmethod
    def _ll(th, ep):
        if hasattr(ep, "loglik"):                          # an event list (food/avocado_emulation.FruitEvents)
            return ep.loglik(th)
        return np.log(np.maximum(episode_likelihood(th, ep), 1e-300))

    def update(self, ep, learn=True):
        ll = self._ll(self.th, ep)
        lik = np.exp(ll - ll.max())
        self.log_evidence += float(ll.max()) + math.log(max(float(np.sum(self.w * lik)), 1e-300))
        self.log_evidence += math.log(max(float(np.sum(self.w * lik)), 1e-300))
        if learn:
            self.logw += ll
            self.history.append(ep)
            self.n_episodes += 1
            if self.ess() < self.M / 2:
                self._resample_move()

    def _loglik_all(self, th):
        return sum(self._ll(th, e) for e in self.history)

    def _logprior(self, th):
        return sum(-0.5 * ((th[k] - a) / b) ** 2 for k, (_, a, b, _) in PRIORS.items())

    def _resample_move(self, sweeps=5):
        """Systematic resampling, then Metropolis random-walk moves of the continuous parameters (hypotheses kept)
        that leave the current posterior (prior x all past episodes) invariant; the step follows the particles'
        spread within each hypothesis combination."""
        w = self.w
        u = (self.rng.random() + np.arange(self.M)) / self.M
        idx = np.minimum(np.searchsorted(np.cumsum(w), u), self.M - 1)
        th = {k: v[idx].copy() for k, v in self.th.items()}
        combo = th["H_tau"] * 2 + th["H_clean"]
        step = {}
        for k in PRIORS:
            sd = np.zeros(self.M)
            for c in np.unique(combo):
                m = combo == c
                sd[m] = max(th[k][m].std(), 0.10 * PRIORS[k][2])   # floor: collapsed clouds re-expand
            step[k] = 2.38 / math.sqrt(len(PRIORS)) * sd
        lp = self._logprior(th) + self._loglik_all(th)
        acc = 0
        for _ in range(sweeps):
            prop = dict(th)
            for k in PRIORS:
                prop[k] = th[k] + step[k] * self.rng.normal(size=self.M)
            lq = self._logprior(prop) + self._loglik_all(prop)
            ok = np.log(self.rng.random(self.M)) < lq - lp
            for k in PRIORS:
                th[k] = np.where(ok, prop[k], th[k])
            lp = np.where(ok, lq, lp)
            acc += ok.mean()
            for h in HYP:                                  # switch a law hypothesis (Carlin-Chib: the inactive
                prop = dict(th)                            # form's constants follow their prior, so a switch is
                prop[h] = 1 - th[h]                        # a plain Metropolis step on the likelihood)
                lq = self._logprior(prop) + self._loglik_all(prop)
                ok = np.log(self.rng.random(self.M)) < lq - lp
                th[h] = np.where(ok, prop[h], th[h])
                lp = np.where(ok, lq, lp)
                self.switches.append(float(ok.mean()))
        self.accept.append(float(acc / sweeps))
        self.th, self.logw = th, np.zeros(self.M)

    def hypothesis_posterior(self):
        w = self.w
        return {h: {lab: float(w[self.th[h] == i].sum()) for i, lab in enumerate(HYP[h])} for h in HYP}

    def summary(self, keys=None):
        w = self.w
        out = {}
        for k in keys or PRIORS:
            o = np.argsort(self.th[k])
            c = np.cumsum(w[o])
            q = lambda p: float(self.th[k][o][min(np.searchsorted(c, p), self.M - 1)])  # noqa: E731
            out[k] = dict(mean=float(np.sum(w * self.th[k])), q05=q(0.05), q50=q(0.5), q95=q(0.95),
                          sd=float(np.sqrt(np.sum(w * (self.th[k] - np.sum(w * self.th[k])) ** 2))),
                          prior_sd=PRIORS[k][2])
        return out


# =============================================================================== prediction in the loop (one fruit)
def predict_twist(pop, ep, T_max):
    """Outcome probabilities of TwistApart(T_max) for this fruit after its photo, squeeze and cut, per population
    particle: returns total probabilities and the epistemic 5-95 % interval of each (spread over Theta)."""
    probe = Episode(ep.geom, ep.photo_s, ep.squeeze_k, ep.cut)
    base = episode_likelihood(pop.th, probe, upto="cut")   # this fruit's evidence about Theta and s so far
    s = s_nodes(probe)[None, :, None]
    T = _P(pop.th)
    tau = tau_base(T, s) * np.exp(np.exp(T["lnsigU"]) * Z[None, None, :])
    pc = p_clean(T, s, tau)
    Tc = tau * ep.geom.A * ep.geom.r
    Tt = torn_strength(T, s, tau) * ep.geom.A * ep.geom.r
    st_c = ndtr((np.log(Tc) - math.log(T_max)) / SIG["th"])
    st_t = ndtr((np.log(Tt) - math.log(T_max)) / SIG["th"])
    E = lambda x: (x * WZ).sum(2).mean(1)                 # noqa: E731 - over U (weighted nodes), then s
    p = {"clean": E(pc * (1 - st_c)), "torn": E((1 - pc) * (1 - st_t)), "stuck": E(pc * st_c + (1 - pc) * st_t)}
    w = pop.w * base
    w = w / w.sum()
    out = {}
    for k, pj in p.items():
        o = np.argsort(pj)
        c = np.cumsum(w[o])
        out[k] = dict(p=float(np.sum(w * pj)), lo=float(pj[o][np.searchsorted(c, 0.05)]),
                      hi=float(pj[o][min(np.searchsorted(c, 0.95), len(c) - 1)]))
    return out


def dark_matter(pop, s_sd_after=0.35):
    """Share of the variance of ln tau (the seed interface) that the fruit's ripeness can explain at all, and the
    share left after photo + squeeze (s known to +-s_sd_after): the rest is the fruit's own U_tau, observable only by
    loading the interface (twist, spoon)."""
    rng = np.random.default_rng(1)
    w = pop.w
    j = rng.choice(pop.M, 400, p=w)
    s = rng.uniform(1, 4.6, 400)
    th = {k: v[j] for k, v in pop.th.items()}
    v_s = np.var(np.log(tau_base(th, s)))
    sig2 = float(np.mean(np.exp(th["lnsigU"]) ** 2))
    ds = 0.01
    slope = (np.log(tau_base(th, s + ds)) - np.log(tau_base(th, s))) / ds
    v_left_s = float(np.mean(slope ** 2)) * s_sd_after ** 2
    return dict(var_ln_tau_from_ripeness=float(v_s), var_ln_tau_own=sig2,
                explainable_by_ripeness=float(v_s / (v_s + sig2)),
                unexplained_after_photo_squeeze=float((v_left_s + sig2) / (v_s + sig2)))


def code_law_consistency(avo, stage):
    """H_tau = B, H_clean = B at the prior medians against the twin's laws (avocado_materials): interface strength,
    toughness, shear, P(clean | the median interface factor) for the twist and the quarter's peel front."""
    th = {k: np.float64(v) for k, v in CODE_LAWS.items()}
    t = tau_base(th, stage)
    return dict(
        tau=(float(t), float(MAT.interface_strength(stage))),
        toughness=(float(toughness(th, stage)), float(MAT.flesh_toughness(stage))),
        shear=(float(shear(th, stage)), float(MAT.flesh_shear_strength(stage))),
        p_clean=(float(p_clean(th, stage, t)), float(MAT.p_clean(stage, "twist", U_si=1.0))),
        p_clean_quarter=(float(p_clean(th, stage, t, quarter=True)), float(MAT.p_clean(stage, "peel_front", U_si=1.0))),
        peel=(tuple(float(x) for x in p_peel(th, stage)), (V.p_strip_break(stage), V.p_flesh_away(stage))))
