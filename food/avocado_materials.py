"""Material functions of the avocado over ripeness: the one place the twin's process laws, its causal model and its
beliefs read them from (docs/SIM_FRAMEWORK_PLAN.md, phase A; docs/LAW_INVENTORY.md section 4).

Every constant is read from the register (food/params.py AVOCADO) with its status; nothing is typed here twice.

    E(s)                     flesh modulus, MPa                       E (farinas2021 / penetrometer correlation, SOURCED)
    flesh_toughness(s)       cutting fracture energy G_flesh, J/m2    G0 sqrt(E/E_unripe): ANALOGUE G0, exponent chosen
    flesh_shear_strength(s)  flesh shear strength tau_f, Pa           flesh_shear_ratio x E: DERIVED
    interface_strength(s)    seed-flesh interface strength tau_si, Pa hypothesis B, ILLUSTRATIVE (below)
    factors(avo)             the fruit's own log factors U_si, U_f    register lognormal draws, ILLUSTRATIVE

Interface softening as a process of its own (ILLUSTRATIVE assumption, krr/abstraction_ledger.py A-interface-softening).
Kitchen experience says unripe flesh clings to the seed and ripe flesh releases it; the crack runs along the weaker
path, so the seed-flesh interface must weaken FASTER than the flesh during ripening. With the interface as a power law
in the modulus (the former law, exponent 0.7 < 1) it was 6-14 times weaker than the flesh at every stage and released
cleanly always (LAW_INVENTORY section 4). Here the interface loses its strength by its own (enzymatic) process,
the causal model's hypothesis B:

    tau_si(s) = tau_lo + (tau_hi - tau_lo) / (1 + exp((s - s_tau) / w))

with tau_hi, tau_lo, s_tau, w ILLUSTRATIVE (register interface_strength_unripe / _ripe, interface_softening_stage /
_width). They were chosen so that the transition lies near the former clean_twist_stage: they encode kitchen
experience, they do not derive it. What is new is that the clean/torn outcome now FOLLOWS from strengths: the same
interface and flesh values set the torque, the spoon force and the outcome, and one fruit with a strong interface
tears at the twist, at the quarters and under the spoon alike.

Crack path (strength competition). Under a loading with factor kappa the crack runs along the interface when
    tau_si(s) U_si < kappa tau_f(s) U_f,
else into the flesh; the load needed is set by the strength along the path it takes, min(tau_si U_si, kappa tau_f U_f).
kappa_twist (register crack_kappa_twist, ~1: torsion shears interface and flesh beside it alike); the quarter's lift
and the spoon's lever load the interface at a peel front (closer to mode I at the interface), which favours the
interface by crack_kappa_peel_front. p_clean is then a DERIVED probability over the per-fruit factors (for beliefs that
do not track U), not a law.

Hypothesis A (the former laws: power-law interface, an independent logistic draw of clean/torn, torn strength
min(tau_f, 1.5 tau_i)) is kept as interface_strength_A / p_clean_A and as RELEASE_LAW = "logistic_A", only for the
misspecified worlds of tools/p1_sim_tests.py and the causal model's H_tau / H_clean A. The twin does not use it.
"""
from __future__ import annotations

import contextlib
import math
import os

import numpy as np
from scipy.special import ndtr

from . import params as PR
from .avocado import flesh_E_MPa

REG = PR.AVOCADO


def value(key, consts=None):
    """A register constant, or its override from ``consts`` (what-if views; the twin itself never passes one)."""
    if consts and key in consts:
        return consts[key]
    return REG[key][1]


def status(key):
    return REG[key][2]


def _log_sd(key):
    """log sd of a register entry ('lognormal', median, geometric sd)."""
    spec = REG[key][1]
    assert spec[0] == "lognormal", key
    return math.log(spec[2])


E_UNRIPE = float(flesh_E_MPa(1.0))                          # MPa
SIGMA_SI = _log_sd("interface_strength_factor")             # per-fruit log sd of the interface strength
SIGMA_F = _log_sd("flesh_strength_factor")                  # per-fruit log sd of the flesh strength
RELEASE_LAW = "competition"                                 # or "logistic_A" (hypothesis A, misspecified worlds only)
RELEASE_FORM = os.environ.get("AVOCADO_RELEASE_FORM", "strength")   # the WORLD's form: "strength" or "energy"
# The hybrid mechanism (author decision 2026-12-09): both forms predict the same quantity, the effective strength along
# the crack path. The strength view (intuitive, size-independent) is the manipulation-level prior; the energy view
# (sqrt(2 mu G / h), size-dependent) the mechanistic refinement. Which governs is a latent of each fruit hypothesis: a
# fruit's parameters may carry "release_form" (the robot's imagined fruit carry their particle's form); otherwise the
# world's RELEASE_FORM applies.


@contextlib.contextmanager
def release_law(name):
    global RELEASE_LAW
    old = RELEASE_LAW
    RELEASE_LAW = name
    try:
        yield
    finally:
        RELEASE_LAW = old


# %% material functions of ripeness (scalars or arrays)
def E(stage):
    """Flesh modulus, MPa."""
    return flesh_E_MPa(stage)


def flesh_toughness(stage, U_f=1.0):
    """Cutting fracture energy of the flesh, J/m2 (G0 sqrt(E / E_unripe))."""
    return value("flesh_cut_toughness_unripe") * np.sqrt(np.asarray(E(stage), float) / E_UNRIPE) * U_f


def flesh_shear_strength(stage, U_f=1.0, consts=None):
    """Shear strength of the flesh, Pa (register flesh_shear_ratio x modulus)."""
    return value("flesh_shear_ratio", consts) * np.asarray(E(stage), float) * 1e6 * U_f


@contextlib.contextmanager
def release_form(name):
    """Run the competition in the 'strength' form (the twin's default) or the 'energy' form (a competing hypothesis,
    docs/SIM_FRAMEWORK_PLAN.md: strength vs fracture energy, ledger A-strength-form)."""
    global RELEASE_FORM
    old = RELEASE_FORM
    RELEASE_FORM = name
    try:
        yield
    finally:
        RELEASE_FORM = old


def interface_softening(stage, hi_Pa, lo_Pa, s_tau, width):
    """The hypothesis-B form: a logistic loss of interface strength with ripening (also the causal model's H_tau B)."""
    return lo_Pa + (hi_Pa - lo_Pa) / (1.0 + np.exp((np.asarray(stage, float) - s_tau) / width))


def interface_strength(stage, U_si=1.0, consts=None):
    """Seed-flesh interface shear strength, Pa (hypothesis B with the register's ILLUSTRATIVE constants)."""
    return interface_softening(stage, value("interface_strength_unripe", consts) * 1e3,
                               value("interface_strength_ripe", consts) * 1e3,
                               value("interface_softening_stage", consts),
                               value("interface_softening_width", consts)) * U_si


def kappa(loading, consts=None):
    k = value("crack_kappa_twist", consts)
    if loading == "twist":
        return k
    if loading == "peel_front":
        return k * value("crack_kappa_peel_front", consts)
    raise ValueError(loading)


# %% the energy form (competing hypothesis)
def interface_toughness(stage, U_si=1.0, consts=None):
    """Fracture energy of the seed-flesh interface, J/m2: the same softening process (stage, width) as its strength."""
    return interface_softening(stage, value("interface_toughness_unripe", consts), value("interface_toughness_ripe", consts),
                               value("interface_softening_stage", consts),
                               value("interface_softening_width", consts)) * U_si


def shear_modulus(stage):
    """Flesh shear modulus, Pa: E / (2 (1 + nu))."""
    return np.asarray(E(stage), float) * 1e6 / (2.0 * (1.0 + value("flesh_poisson")))


def layer_thickness(avo):
    """The flesh layer between seed and skin across which a twist shears, m (equator: (D - seed width) / 2 - skin)."""
    p = avo.p if hasattr(avo, "p") else avo
    W = p["seed_length"] * p["seed_width_ratio"]
    return max((p["diameter_D"] - W) / 2.0 - p["skin_thickness"], 2.0) * 1e-3


def energy_strength(stage, G, h_m):
    """Effective strength of a crack driven through an elastic layer, Pa: sqrt(2 mu G / h) (the critical load of a
    bonded layer in shear per unit area, Griffith energy balance with the layer's compliance; lap-joint form)."""
    return np.sqrt(2.0 * shear_modulus(stage) * np.asarray(G, float) / h_m)


def compete(t_si, t_fl):
    """The crack-path rule: along the interface iff it is the weaker path; the strength along the path (arrays)."""
    t_si, t_fl = np.asarray(t_si, float), np.asarray(t_fl, float)
    return t_si < t_fl, np.minimum(t_si, t_fl)


def factors(avo):
    """The fruit's own strength factors (U_si, U_f): register draws (lognormal, median 1), fixed per fruit."""
    p = avo.p if hasattr(avo, "p") else avo
    return float(p.get("interface_strength_factor", 1.0)), float(p.get("flesh_strength_factor", 1.0))


def form_of(avo):
    p = avo.p if hasattr(avo, "p") else avo
    return p.get("release_form") or RELEASE_FORM


def crack(stage, U_si=1.0, U_f=1.0, loading="twist", consts=None, h_m=0.015, form=None):
    """Where the crack runs and the strength along it (Pa): 'interface' or 'flesh'. Strength form (default): the weaker
    strength. Energy form: along the interface iff G_si < ratio kappa_load G_flesh, and the effective strength of the
    path's fracture energy, sqrt(2 mu G / h) (h: the flesh layer, ``h_m``)."""
    if (form or RELEASE_FORM) == "energy":
        k_load = kappa(loading, consts) / value("crack_kappa_twist", consts)   # the peel front's extra factor only
        g_si = float(interface_toughness(stage, U_si, consts))
        g_fl = float(flesh_toughness(stage, U_f))
        along = g_si < value("crack_deflection_ratio", consts) * k_load * g_fl
        g = g_si if along else g_fl
        tau = float(energy_strength(stage, g, h_m))
        return dict(path="interface" if along else "flesh", tau=tau, tau_si=float(energy_strength(stage, g_si, h_m)),
                    tau_f_eff=float(energy_strength(stage, g_fl, h_m)), G_si=g_si, G_flesh=g_fl, form="energy")
    t_si = float(interface_strength(stage, U_si, consts))
    t_fl = float(kappa(loading, consts) * flesh_shear_strength(stage, U_f, consts))
    along, tau = compete(t_si, t_fl)
    return dict(path="interface" if bool(along) else "flesh", tau=float(tau), tau_si=t_si, tau_f_eff=t_fl)


def p_clean(stage, loading="twist", U_si=None):
    """DERIVED probability of a clean release (crack along the interface) over the per-fruit factors: over both
    (U_si None) or given the interface factor. Not a law: the outcome of a fruit follows from crack()."""
    s = np.asarray(stage, float)
    if RELEASE_FORM == "energy":
        k_load = kappa(loading) / value("crack_kappa_twist")
        ln_ratio = np.log(value("crack_deflection_ratio") * k_load * flesh_toughness(s)) - np.log(interface_toughness(s))
        if U_si is None:
            return ndtr(ln_ratio / math.hypot(SIGMA_SI, SIGMA_F))
        return ndtr((ln_ratio - np.log(U_si)) / SIGMA_F)
    ln_ratio = np.log(kappa(loading) * flesh_shear_strength(s)) - np.log(interface_strength(s))
    if U_si is None:
        return ndtr(ln_ratio / math.hypot(SIGMA_SI, SIGMA_F))
    return ndtr((ln_ratio - np.log(U_si)) / SIGMA_F)


# %% hypothesis A (the former laws), for misspecified worlds and the causal model's alternative only
def interface_strength_A(stage):
    """Former interface law: tau0 (E / E_unripe)^0.7 (seed_adhesion_unripe ILLUSTRATIVE, exponent chosen)."""
    return value("seed_adhesion_unripe") * 1e3 * (np.asarray(E(stage), float) / E_UNRIPE) ** 0.7


def p_clean_A(stage):
    """Former imposed logistic, centre clean_twist_stage, width 0.25."""
    return 1.0 / (1.0 + np.exp(-(np.asarray(stage, float) - value("clean_twist_stage")) / 0.25))


def release(avo, stage, rng, loading="twist", quarter_shift=0.0):
    """The release of flesh from the seed under a loading: dict(clean, tau (Pa) along the path, tau_si (Pa), law).
    Competition: deterministic for the fruit (its factors). logistic_A: the former independent draw."""
    if RELEASE_LAW == "logistic_A":
        clean = rng.random() < float(p_clean_A(stage + quarter_shift))
        t_i = float(interface_strength_A(stage))
        tau = t_i if clean else min(float(flesh_shear_strength(stage)), 1.5 * t_i)
        return dict(clean=bool(clean), tau=tau, tau_si=t_i, p_clean=float(p_clean_A(stage + quarter_shift)),
                    law="logistic_A")
    U_si, U_f = factors(avo)
    form = form_of(avo)
    c = crack(stage, U_si, U_f, loading, h_m=layer_thickness(avo), form=form)
    with release_form(form):
        pc = float(p_clean(stage, loading))
    return dict(clean=c["path"] == "interface", tau=c["tau"], tau_si=c["tau_si"], p_clean=pc,
                law="competition/" + form)


def spoon_release(avo, stage, rng):
    """The spoon levering the seed out: dict(tau (Pa) for the force law F = 0.3 tau A, gouge (bool)).
    Competition: the lever loads a peel front; the spoon takes flesh when the crack runs into the flesh, and by
    handling at the rim with spoon_rim_gouge (ILLUSTRATIVE floor, the former 0.15). logistic_A: the former rule
    P(gouge) = 0.15 + 0.6 (1 - p_clean_A)."""
    floor = value("spoon_rim_gouge")
    if RELEASE_LAW == "logistic_A":
        return dict(tau=float(interface_strength_A(stage)),
                    gouge=bool(rng.random() < floor + 0.6 * (1 - float(p_clean_A(stage)))))
    U_si, U_f = factors(avo)
    c = crack(stage, U_si, U_f, "peel_front", h_m=layer_thickness(avo), form=form_of(avo))
    accident = rng.random() < floor
    return dict(tau=c["tau"], gouge=bool(c["path"] == "flesh" or accident), path=c["path"])


def crack_vec(stage, U_si, U_f, energy, loading="twist", h_m=0.015, consts=None):
    """crack() over arrays (belief particles): each element its own stage, factors, form (``energy``: bool array) and
    flesh layer. Returns (along the interface: bool array, strength along the path: Pa array)."""
    s = np.asarray(stage, float)
    U_si, U_f, energy = np.asarray(U_si, float), np.asarray(U_f, float), np.asarray(energy, bool)
    a_st, t_st = compete(interface_strength(s, U_si, consts), kappa(loading, consts) * flesh_shear_strength(s, U_f, consts))
    k_load = kappa(loading, consts) / value("crack_kappa_twist", consts)
    g_si, g_fl = interface_toughness(s, U_si, consts), flesh_toughness(s, U_f)
    a_en = g_si < value("crack_deflection_ratio", consts) * k_load * g_fl
    t_en = energy_strength(s, np.where(a_en, g_si, g_fl), h_m)
    return np.where(energy, a_en, a_st), np.where(energy, t_en, t_st)


def modulus_factor(U_f, R, consts=None):
    """The fruit's flesh modulus factor U_E = U_f^c R (the stiffness-strength invariant): c = beta s_E^2 / s_f^2, so
    log U_E has the register's spread and correlates with the flesh strength factor as strength ~ modulus^beta."""
    s_e, beta = value("flesh_stiffness_log_sd", consts), value("strength_stiffness_exponent", consts)
    c = beta * s_e ** 2 / SIGMA_F ** 2
    return np.asarray(U_f, float) ** c * np.asarray(R, float)


def register_rows():
    """(key, value, status) of every constant this module reads (for reports and the ledger)."""
    keys = ["flesh_E", "flesh_cut_toughness_unripe", "flesh_shear_ratio", "interface_strength_unripe",
            "interface_strength_ripe", "interface_softening_stage", "interface_softening_width",
            "interface_strength_factor", "flesh_strength_factor", "flesh_stiffness_log_sd",
            "strength_stiffness_exponent", "flesh_modulus_residual", "crack_kappa_twist", "crack_kappa_peel_front",
            "spoon_rim_gouge"]
    return [(k, REG[k][1], REG[k][2]) for k in keys if k in REG]
