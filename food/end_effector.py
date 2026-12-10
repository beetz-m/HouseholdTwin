"""End-effector terms of the avocado process model (TW-05: the process model was blind to the end effector).

What an end effector changes in the avocado meal, and how it enters the model (one mechanism per term; the parameters are
in END_EFFECTOR below, each with a status and a source key; candidates come from the review gate
knowledge/mined/end_effector_candidates.json):

  squeeze reading   stiffness k = F / d from a force reading F and an indentation d. Its relative error is
                    hypot(sigma_F / F, sigma_d / d) with the instrument's force-sensing noise sigma_F and the
                    position noise sigma_d of what measures d (gripper encoder, arm kinematics).
  bruise            bruising follows contact pressure, not force. The register's anchor is a thumb press
                    (bruise_force_ratio x penetrometer force, hia2018). The critical mean pressure at a stage is the
                    thumb's force there over the thumb's contact area at that force; an instrument bruises at the
                    force where its own mean contact pressure reaches that pressure:
                      rigid round contact (probe tip, rigid pad on the curved fruit): Hertz, a^3 = 3 F R / (4 E*),
                        capped by the pad: once the contact fills the pad, p = F / A_pad;
                      Fin Ray: the rigid-pad pressure divided by the Fin Ray's pressure reduction;
                      fingertip-like pads: contact area as a function of force, like the thumb's.
                    'thumb' reproduces the register's threshold exactly (the PR2 microtheory's default).
  grasp capacity    what a friction grasp transmits before the held thing slips: force 2 mu F_grip along the
                    pads, torque 2 mu F_grip r about an axis through the fruit with the contacts at radius r.
                    On the fruit the grip force is capped by the bruise force (the robot grips at the strongest
                    force its belief says will not bruise), so a conforming pad also transmits more torque.
                    A tool-changer coupling is rigid: no slip term (the process limits stand).

Designs (cram/garmi_tools.py): which instrument does what.
"""
from __future__ import annotations

import math

import numpy as np

# instrument parameters: key -> (value, unit, status, source key, note). Filled from the review gate; values marked
# ILLUSTRATIVE stand in until a source is accepted.
SV, IL, DE, ST = "SOURCED", "ILLUSTRATIVE", "DERIVED", "DESIGN"
# SV rows: candidates of knowledge/mined/end_effector_candidates.json accepted at the review gate (in bulk by the user,
# 2026-11-28; knowledge/mined/reviews.json) - SOURCED, not individually re-checked
END_EFFECTOR: dict = {
    # human fingertip (the thumb anchor): apparent contact area A = c F^b up to a plateau
    "finger_area_c_mm2": (134.0, "mm2", SV, "E01", "apparent fingerpad area 134 mm2 at 1 N (97 / 134 / 171 at 0.5 / 1 / "
                                                    "2 N, 4 volunteers, flat glass)"),
    "finger_area_b": (0.41, "1", DE, "E01", "log(171/97)/log(4): power-law fit of E01's three points"),
    "finger_area_max_mm2": (220.0, "mm2", SV, "E02,E03", "214-230 mm2 at 6 N, plateau near 200 mm2 (flat surface; "
                                                         "E04 reports the maximum already at 1 N)"),
    # PR2 gripper
    "pr2_pad_area_mm2": (851.0, "mm2", SV, "E09", "fingertip pad 2.3 x 3.7 cm (Romano 2011)"),
    "pr2_grip_force_N": (60.0, "N", IL, "-", "maximum grip force not found (gap); grip is capped by the bruise force"),
    "pr2_grip_min_N": (0.0, "N", IL, "-", "effort control reaches low forces"),
    "pr2_force_sd_N": (0.1, "N", IL, "E09,E10,E12,E13", "fingertip pressure arrays (22 cells, 6.25 mN nominal) "
                                                        "re-zeroed before the squeeze (E12: per-cell offsets); motor "
                                                        "effort is poor (E13). The former model's 0.4 N (10 % at 4 N) "
                                                        "made a 1 N squeeze nearly uninformative"),
    "pr2_position_sd_mm": (0.05, "mm", IL, "-", "folded into pr2_force_sd_N's 10 %"),
    # probe on the tool changer (FR3 kinematics measure the indentation)
    "probe_tip_radius_mm": (4.0, "mm", ST, "garmi_tools", "the first probe: hemispherical 8 mm tip (kept as 'probe_tip'; "
                                                         "it cannot press bruise-safely under the Hertz model)"),
    "probe_pad_diameter_mm": (30.0, "mm", ST, "garmi_tools", "the redesigned probe (user decision 2026-11-28): a 30 mm disc "
                                                            "with a silicone pad on the same load cell"),
    "probe_pad_area_ratio": (1.0, "1", IL, "-", "the silicone pad conforms like a human fingerpad (contact area vs force "
                                                "as E01-E03) up to its own area; to be measured (W6)"),
    "probe_force_sd_N": (0.013, "N", SV, "E27", "Bota MiniONE Pro Fz 21-80 mN noise-free resolution = 6 sigma "
                                               "-> sigma 3.5-13 mN; the upper value"),
    "fr3_position_sd_mm": (0.05, "mm", IL, "-", "indentation from FR3 joint encoders over ~1 mm (no source held)"),
    # Franka Hand and the modules on it (parallel gripper module, Fin Ray fingers)
    "franka_grip_force_N": (70.0, "N", SV, "E06", "Franka Hand manual R50010 1.2: continuous grasp force 30-70 N "
                                                 "(the older Panda datasheet: 70 continuous, 140 max, E07)"),
    "franka_grip_min_N": (30.0, "N", SV, "E06", "the manual's lower limit of the adjustable continuous force"),
    "franka_pad_area_mm2": (400.0, "mm2", IL, "E08", "finger 54 mm long (design length, E08); pad face ~20 x 20 mm "
                                                     "assumed (the drawing was not readable)"),
    "franka_position_sd_mm": (0.05, "mm", IL, "-", ""),
    "fr3_force_sd_N": (0.7, "N", IL, "E28,E29", "no published Cartesian accuracy; E28's 0.45 Nm joint-torque error "
                                                "(labelled 'External Sensor' in its table) suggests 0.5-1 N"),
    "finray_pad_area_mm2": (400.0, "mm2", IL, "-", "Fin Ray finger on the Franka Hand: the same pad face"),
    "finray_grip_force_N": (70.0, "N", IL, "E06", "Fin Ray fingers driven by the Franka Hand (assumption)"),
    "finray_grip_min_N": (30.0, "N", IL, "E06", "as the Franka Hand"),
    "finray_pressure_reduction": (1.4, "1", SV, "E19", "contact area up to +40 % (inflated pads on a Fin Ray, E19); E17 "
                                                       "reports ~70 % lower peak stress (factor 3.3) against an unclear "
                                                       "baseline; E18: plain Fin Ray fingers show pressure peaks"),
    # Fourier 6-DoF dexterous hand
    "hand_grip_force_N": (6.0, "N", SV, "E22", "average fingertip force 6 N (Fourier Dexhand page)"),
    "hand_grip_min_N": (0.0, "N", IL, "-", ""),
    "hand_tip_area_ratio": (0.5, "1", IL, "-", "fingertip contact area relative to a human fingertip at the same "
                                               "force (harder pads)"),
    "hand_force_sd_N": (0.5, "N", IL, "E24", "no force sensor (position and speed control only, E24): force from "
                                             "motor current"),
    "hand_position_sd_mm": (0.5, "mm", SV, "E23", "fingertip repeated positioning accuracy 0.5 mm"),
    "hand_tool_contacts": (5, "1", IL, "-", "a power grasp on a handle: five fingers carry the handle"),
    # friction
    "mu_skin_rubber": (0.75, "1", IL, "register", "register friction_skin_rubber uniform 0.6-0.9 (ILLUSTRATIVE)"),
    "mu_skin_silicone": (0.5, "1", SV, "E30", "assumed 0.5 for silicone on fruit (a safety factor; 'closer to 1')"),
    "mu_handle_pad": (0.5, "1", IL, "-", "knife / spoon handle vs pads: no measured value (gap)"),
}

THUMB = "thumb"


def _p(key):
    return END_EFFECTOR[key][0]


INSTRUMENTS = {
    # name: kind (thumb | hertz | pad | finray | fingertip), contacts that carry the force, the sensing used for k
    "thumb": dict(kind="thumb", contacts=1),
    "pr2_gripper": dict(kind="pad", contacts=2, pad="pr2_pad_area_mm2", grip="pr2_grip_force_N", grip_min="pr2_grip_min_N",
                        sigma_F="pr2_force_sd_N", sigma_d="pr2_position_sd_mm", mu="mu_skin_rubber"),
    "probe": dict(kind="fingertip", contacts=1, area_ratio="probe_pad_area_ratio", pad_diameter="probe_pad_diameter_mm",
                  sigma_F="probe_force_sd_N", sigma_d="fr3_position_sd_mm"),
    "probe_tip": dict(kind="hertz", contacts=1, radius_mm="probe_tip_radius_mm", sigma_F="probe_force_sd_N",
                      sigma_d="fr3_position_sd_mm"),
    "gripper_module": dict(kind="pad", contacts=2, pad="franka_pad_area_mm2", grip="franka_grip_force_N",
                           grip_min="franka_grip_min_N",
                           sigma_F="fr3_force_sd_N", sigma_d="franka_position_sd_mm", mu="mu_skin_rubber"),
    "finray": dict(kind="finray", contacts=2, pad="finray_pad_area_mm2", grip="finray_grip_force_N",
                   grip_min="finray_grip_min_N",
                   sigma_F="fr3_force_sd_N", sigma_d="franka_position_sd_mm", mu="mu_skin_silicone"),
    "hand": dict(kind="fingertip", contacts=3, area_ratio="hand_tip_area_ratio", grip="hand_grip_force_N",
                 grip_min="hand_grip_min_N",
                 sigma_F="hand_force_sd_N", sigma_d="hand_position_sd_mm", mu="mu_skin_rubber"),
}

# which instrument does what, per robot design
DESIGNS = {
    "pr2":         dict(squeeze="pr2_gripper", hold="pr2_gripper", twist="pr2_gripper", knife="pr2_gripper",
                        spoon="pr2_gripper"),
    "hybrid":      dict(squeeze="probe", hold="finray", twist="gripper_module", knife="changer", spoon="changer"),
    "toolchanger": dict(squeeze="probe", hold="finray", twist="gripper_module", knife="changer", spoon="changer"),
    "hands":       dict(squeeze="hand", hold="hand", twist="hand", knife="hand", spoon="hand"),
}


def e_star(E_MPa):
    nu = 0.45                                              # register flesh_poisson (ILLUSTRATIVE)
    return np.asarray(E_MPa) * 1e6 / (1 - nu ** 2)


def thumb_area_mm2(F):
    """Fingertip (thumb) contact area at force F: A = min(c F^b, A_max) (E01-E03)."""
    return np.minimum(_p("finger_area_c_mm2") * np.power(np.maximum(F, 1e-3), _p("finger_area_b")),
                      _p("finger_area_max_mm2"))


def critical_pressure_Pa(pen_N):
    """Mean contact pressure at which a thumb press bruises (anchor: bruise_force_ratio x penetrometer force)."""
    from food.params import AVOCADO
    Ft = AVOCADO["bruise_force_ratio"][1] * np.asarray(pen_N)
    return Ft / (thumb_area_mm2(Ft) * 1e-6), Ft


def _hertz_force_at(p_crit, R_m, Es):
    """Force at which the Hertz mean pressure F / (pi a^2), a^3 = 3 F R / (4 E*), reaches p_crit."""
    return (math.pi * p_crit) ** 3 * (3 * R_m / (4 * Es)) ** 2


def bruise_force(pen_N, E_MPa, D_mm, instrument=THUMB):
    """Force per contact at which ``instrument`` bruises the fruit (vectorised over particles)."""
    inst = INSTRUMENTS[instrument]
    p_crit, Ft = critical_pressure_Pa(pen_N)
    if inst["kind"] == "thumb":
        return Ft
    Es = e_star(E_MPa)
    R_fruit = np.asarray(D_mm) * 0.5e-3
    if inst["kind"] == "hertz":                            # rigid sphere tip on the fruit
        r = _p(inst["radius_mm"]) * 1e-3
        return _hertz_force_at(p_crit, 1.0 / (1.0 / r + 1.0 / R_fruit), Es)
    if inst["kind"] == "fingertip":                        # fingertip pads: area grows with force like a finger's
        k = _p(inst["area_ratio"])                         # area relative to a human fingertip at the same force
        b = _p("finger_area_b")
        F = np.power(p_crit * k * _p("finger_area_c_mm2") * 1e-6, 1.0 / (1.0 - b))   # p = F / (k c F^b)
        A_max = (math.pi / 4 * _p(inst["pad_diameter"]) ** 2 if "pad_diameter" in inst
                 else k * _p("finger_area_max_mm2"))      # the pad's own area, or a fingertip's plateau
        return np.where(k * _p("finger_area_c_mm2") * np.power(F, b) > A_max, p_crit * A_max * 1e-6, F)
    # rigid flat pad on the curved fruit: Hertz with the fruit's radius until the contact fills the pad
    A_pad = _p(inst["pad"]) * 1e-6
    F_h = _hertz_force_at(p_crit, R_fruit, Es)
    a_h = np.cbrt(3 * F_h * R_fruit / (4 * Es))
    F = np.where(math.pi * a_h ** 2 <= A_pad, F_h, p_crit * A_pad)
    if inst["kind"] == "finray":
        F = F * _p("finray_pressure_reduction")
    return F


def squeeze_rel_sd(instrument, F_N, k_N_per_mm):
    """Relative error of a stiffness reading k = F / d by ``instrument`` at force F."""
    inst = INSTRUMENTS[instrument]
    if instrument == THUMB:
        return 0.1 * 4.0 / F_N                             # the register's measurement model (sd 10 % at 4 N)
    d_mm = F_N / k_N_per_mm
    return math.hypot(_p(inst["sigma_F"]) / F_N, _p(inst["sigma_d"]) / d_mm)


def squeeze_rel_sd_at(instrument, F_N, k_pred):
    """squeeze_rel_sd per particle, evaluated at each particle's PREDICTED stiffness (vectorised). The noise depends on
    the true stiffness (a softer fruit gives a deeper, relatively more precise travel), so a likelihood must take it
    from the hypothesis, not from the reading: evaluated at a low reading it claimed 13 % where the hand's error at the
    true stiffness was 86 %, and one particle survived (hands benchmark p3on, fruit 1008, 2026-12-08)."""
    inst = INSTRUMENTS[instrument]
    k = np.asarray(k_pred, float)
    if instrument == THUMB:
        return np.full_like(k, 0.1 * 4.0 / F_N)
    return np.hypot(_p(inst["sigma_F"]) / F_N, _p(inst["sigma_d"]) * k / F_N)


def squeeze_log_sd(instrument, F_N, k_N_per_mm):
    """Log sd of a stiffness reading (multiplicative noise): sqrt(ln(1 + rel^2)) with rel = squeeze_rel_sd at the
    true stiffness, so the reading's coefficient of variation is the instrument's relative error (vectorised)."""
    k = np.asarray(k_N_per_mm, float)
    rel = squeeze_rel_sd_at(instrument, F_N, k)
    return np.sqrt(np.log1p(rel ** 2))


def squeeze_reading(instrument, F_N, k_true, rng):
    """A stiffness reading k = F / d: lognormal around the true stiffness (median k_true), never <= 0. Replaced the
    Gaussian relative error k (1 + N(0, rel)) on 2026-12-08, which read k <= 0 for a 1 N hand press (rel > ~0.3).
    Since 2026-12-10 the reading also varies with where and how the fruit is held (register squeeze_reading_log_sd);
    the fruit's own deviation from the FEM table is in its true stiffness (squeeze_fruit_bias, avocado_belief.derived)."""
    from .params import AVOCADO
    sd = math.hypot(float(squeeze_log_sd(instrument, F_N, k_true)), AVOCADO["squeeze_reading_log_sd"][1])
    return float(k_true) * math.exp(rng.normal(0.0, sd))


def grip_force(instrument, safe_N):
    """The grip force per contact the robot applies to a fruit: the strongest its belief says will not bruise, within
    the device's range (a device that cannot grip that gently grips at its minimum, and may bruise)."""
    inst = INSTRUMENTS[instrument]
    return float(np.clip(safe_N, _p(inst["grip_min"]), _p(inst["grip"])))


def grasp_capacity(instrument, bruise_N=None, r_m=None):
    """(force along the pads, torque about an axis through the held body) a friction grasp transmits. With
    ``bruise_N`` (a fruit), the grip force is capped by the bruise force; ``r_m``: radius of the contacts about the
    twist axis. A tool-changer coupling returns (inf, inf)."""
    if instrument == "changer":
        return math.inf, math.inf
    inst = INSTRUMENTS[instrument]
    grip = _p(inst["grip"]) if bruise_N is None else grip_force(instrument, bruise_N)
    mu = _p(inst["mu"])
    n = inst["contacts"]
    F = n * mu * grip
    return F, (F * r_m if r_m is not None else None)


def tool_capacity(instrument, mu_key="mu_handle_pad"):
    """Force a friction grasp on a tool handle transmits along the handle (knife thrust, spoon lift)."""
    if instrument == "changer":
        return math.inf
    inst = INSTRUMENTS[instrument]
    n = _p("hand_tool_contacts") if instrument == "hand" else inst["contacts"]
    return n * _p(mu_key) * _p(inst["grip"])


def table():
    """The parameter rows (for reports and the workbench)."""
    return [dict(key=k, value=v[0], unit=v[1], status=v[2], source=v[3], note=v[4]) for k, v in END_EFFECTOR.items()]
