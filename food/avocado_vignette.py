"""Process laws for the avocado vignette's extra preparation steps: quartering round the seed, lifting quarters off
the seed, slicing a half / torn half / quarter in its skin, and peeling the skin off with feedback. Same style as
food/avocado_process.py (quasi-static reduced-order laws, ProcessOutcome with what a robot can sense in `measured`
and the hidden ground truth in `truth`); deterministic given the rng.

Uses of these steps in the report's scenario:
  - very soft fruit, the chef's method: cut round the seed twice (quarter_cut), lift the quarters off the seed
    (pull_quarter), peel the quarters (peel_skin) -- instead of twisting halves that would smear;
  - "slice instead of halving" / recovering torn halves: slice the halves in their skin (slice_piece);
  - peeling with feedback (scene 9): watch each segment of the peel for flesh coming away with the skin, change the
    peel angle, and finish with a spoon if it happens again (peel_skin(feedback=True)).

Every new constant is in VIGNETTE_PARAMS = {key: (value, unit, status, note)}. Statuses: DERIVED (follows from the
register's laws or the twin's geometry) or ILLUSTRATIVE (an assumption chosen to give the qualitative behaviour; no
measurement held). Nothing here is SOURCED. The register's laws used (food/avocado_process.py): flesh_toughness,
flesh_shear_strength, seed_interface, plane_profile, cut_round_seed; the material functions and the seed-release
crack-path competition come from food/avocado_materials.py. They are ILLUSTRATIVE scalings of the SOURCED flesh
modulus (farinas2021) over the SOURCED stage chart, and an ILLUSTRATIVE interface-softening process.

Stage convention: the Avocados Australia 1..5 scale. "Overripe" here means the top of stage 5 and beyond
(stage >= ~4.7; values above 5 are accepted as "past the ripe window" and only the logistic laws below keep
responding to them -- the flesh modulus law saturates at stage 5).
"""

import math

import numpy as np

from . import avocado_materials as MAT
from .avocado_process import (CutPlane, ProcessOutcome, cut_round_seed, flesh_shear_strength, flesh_toughness,
                              plane_profile, seed_interface)

VIGNETTE_PARAMS = {
    # ---- quartering / lifting quarters off the seed
    "quarter_interface_fraction": (0.5, "1", "DERIVED",
                                   "a quarter's seed contact = half of the half-surface that a twisted half releases "
                                   "(the two lengthwise cuts are perpendicular planes through the long axis)"),
    "quarter_peel_front_factor": (0.5, "1", "ILLUSTRATIVE",
                                  "a quarter is rolled off the seed from its free cut edge: the interface fails "
                                  "progressively at a peel front, taken as half of the quarter's contact loaded at "
                                  "the peak; with the area fraction the quarter needs ~1/4 of the twist's interface "
                                  "torque"),
    "quarter_clean_shift": (0.3, "stage", "ILLUSTRATIVE",
                            "HYPOTHESIS A ONLY (the twin uses the crack-path competition with crack_kappa_peel_front "
                            "since 2026-12-08): a quarter releases cleanly at a slightly lower stage than a twisted half: "
                            "p_clean_quarter(s) = p_clean_twist(s + shift); 0 = no difference (see pull_quarter)"),
    "quarter_chunks_max": (2, "1", "ILLUSTRATIVE",
                           "torn quarter: 1..2 flesh chunks stay on the seed (twist_apart: 1..3 over half the seed)"),
    "chunk_embedded_fraction": (0.5, "1", "ILLUSTRATIVE",
                                "volume of a torn chunk = this x its ellipsoid (it sits on the seed surface)"),
    # ---- slicing in the skin
    "mash_stage": (4.7, "stage", "ILLUSTRATIVE",
                   "centre of the slice -> mash transition for a 10 mm slice: very soft flesh is pushed aside by the "
                   "blade instead of cut"),
    "mash_width": (0.15, "stage", "ILLUSTRATIVE", "logistic width of the mash transition"),
    "mash_thickness_slope": (0.3, "stage per 10 mm", "ILLUSTRATIVE",
                             "thicker slices hold together longer: the transition moves up by this per 10 mm"),
    "mash_loss_fraction": (0.3, "1", "ILLUSTRATIVE", "share of a mashed slice's flesh lost as a slice (smeared)"),
    "slice_thickness_sd": (0.08, "1", "ILLUSTRATIVE", "relative scatter of the slice thickness (knife placement)"),
    # ---- peeling the skin
    "peel_release_stage": (3.0, "stage", "ILLUSTRATIVE",
                           "centre of the skin-release transition: below it the skin strip breaks before it lets go "
                           "of the flesh (unripe Hass skin does not peel)"),
    "peel_release_width": (0.25, "stage", "ILLUSTRATIVE", "logistic width of the skin-release transition"),
    "peel_patch_fraction": ((0.3, 1.0), "1", "ILLUSTRATIVE",
                            "share of a segment's skin left on the flesh when the strip breaks (uniform range)"),
    "peel_flesh_stage": (4.7, "stage", "ILLUSTRATIVE",
                         "centre of the flesh-comes-away transition: overripe flesh is weaker than its bond to the "
                         "skin, the peel crack runs in the flesh"),
    "peel_flesh_width": (0.15, "stage", "ILLUSTRATIVE", "logistic width of the flesh-comes-away transition"),
    "peel_flesh_floor": (0.03, "1", "ILLUSTRATIVE", "per-segment chance of flesh on the skin at any stage"),
    "tear_persist": (0.6, "1", "ILLUSTRATIVE",
                     "on a fixed peel path a crack that went into the flesh stays there: the next segment's chance "
                     "is at least this"),
    "low_angle_factor": (0.35, "1", "ILLUSTRATIVE",
                         "peeling the skin back flat along the surface (low angle) re-starts the crack at the "
                         "skin-flesh interface: factor on the per-segment chance; no persistence after the switch"),
    "tear_depth_mm": ((1.0, 3.0), "mm", "ILLUSTRATIVE", "flesh thickness torn off with the skin in a torn segment"),
    "spoon_loss_mm": (0.5, "mm", "ILLUSTRATIVE",
                      "flesh layer left on the skin when the flesh is scooped out with a spoon"),
    "peel_ok_loss_fraction": (0.05, "1", "ILLUSTRATIVE",
                              "a peel counts as ok when no skin is left and at most this share of the flesh is lost"),
    "peel_segments": (10, "1", "ILLUSTRATIVE", "segments of the peel from the stem end (observation steps)"),
    "piece_skin_fraction": ({"whole": 1.0, "half": 0.5, "quarter": 0.25, "slice": 0.125}, "1", "DERIVED",
                            "share of the fruit's skin on a piece (slice = a quarter of a half's 4 slices: 1/8)"),
}


def P(key):
    return VIGNETTE_PARAMS[key][0]


def _logistic(x):
    return 1.0 / (1.0 + math.exp(-x))


def _rotated(plane, deg=90.0):
    return CutPlane(plane.azimuth_deg + deg, plane.coverage_deg)


# %% geometry of the pieces (voxel integration on the twin's anatomy, cached on the model)
def _voxels(avo, h=1.0e-3):
    """Flesh voxel centres (inside the skin's inner face, outside the seed + testa + endocarp) and the skin area."""
    cache = getattr(avo, "_vignette_vox", None)
    if cache is not None:
        return cache
    lo, hi = avo.bbox()
    ax = [np.arange(lo[i] + h / 2, hi[i], h) for i in range(3)]
    X, Y, Z = np.meshgrid(*ax, indexing="ij")
    Pts = np.stack([X, Y, Z], -1).reshape(-1, 3)
    g = avo.t_testa_o + avo.t_testa_i + avo.t_endo
    inner = avo._inside_mer(Pts, avo.m_skin)
    flesh = inner & ~(avo.seed_e(Pts, g) < 1)
    a, b = avo.L / 2, avo.D / 2                       # skin area: Thomsen's formula on the fruit's ellipsoid
    p = 1.6075
    area = 4 * math.pi * (((a * b) ** p + (a * b) ** p + (b * b) ** p) / 3) ** (1 / p)
    cache = dict(P=Pts[flesh], dv=h ** 3, skin_area_m2=area)
    avo._vignette_vox = cache
    return cache


def quarter_signs(k):
    """Quarter k (0..3) as the signs of (n1 . x, n2 . x): n1 = first plane's normal (half_a on +n1), n2 = the second
    plane's normal. 0: (+,+), 1: (+,-), 2: (-,+), 3: (-,-). Quarters 0, 1 make half_a; 2, 3 half_b."""
    return ((1, 1), (1, -1), (-1, 1), (-1, -1))[int(k)]


def piece_flesh_ml(avo, plane, piece="quarter", k=0):
    """Flesh volume of a piece, mL: 'whole', 'half_a' / 'half_b' (or 'half' = half_a), 'quarter' (index k)."""
    vx = _voxels(avo)
    n1 = plane.basis()[2]
    n2 = _rotated(plane).basis()[2]
    s1, s2 = n1 @ vx["P"].T, n2 @ vx["P"].T
    if piece == "whole":
        m = np.ones(len(s1), bool)
    elif piece in ("half", "half_a"):
        m = s1 > 0
    elif piece == "half_b":
        m = s1 < 0
    elif piece == "quarter":
        a, b = quarter_signs(k)
        m = (a * s1 > 0) & (b * s2 > 0)
    else:
        raise ValueError(piece)
    return float(m.sum() * vx["dv"] * 1e6)


def _chunk_ml(chunks):
    return float(sum(4 / 3 * math.pi * np.prod(c["radii_mm"]) * 1e-3 for c in chunks) * P("chunk_embedded_fraction"))


# %% a) the second cut round the seed
def quarter_cut(avo, plane, rng, stage, F_max=40.0):
    """Second lengthwise cut round the seed, perpendicular to the first plane (cut_round_seed on the plane rotated by
    90 deg about the long axis). Same force and stop-depth laws as the first cut: force = skin cut resistance x skin
    thickness + flesh_toughness(stage) x depth to the seed; the blade stalls where that exceeds F_max. The puncture
    check is kept although the stem-end entry lies on the first cut (conservative).
    Outcome 'quartered' (>= 355 deg covered) / 'partly_quartered' / 'no_entry'. measured / truth as cut_round_seed,
    plus plane_azimuth_deg."""
    p2 = _rotated(plane)
    out = cut_round_seed(avo, p2, rng, stage, F_max)
    out.action = "quarter_cut"
    out.outcome = {"scored": "quartered", "partly_scored": "partly_quartered"}.get(out.outcome, out.outcome)
    out.measured["plane_azimuth_deg"] = p2.azimuth_deg
    out.truth["plane_azimuth_deg"] = p2.azimuth_deg
    return out


def quarter_bridge_torque(avo, plane, stage, covered_deg=(360.0, 360.0), k=0):
    """Torque the uncut flesh bridges bordering quarter k carry (bridge_torque_capacity's polar-moment law, restricted
    to the two half-planes that bound the quarter). covered_deg: coverage of the first and the second cut."""
    T = 0.0
    planes = (plane, _rotated(plane))
    signs = quarter_signs(k)
    for j, (pl, cov) in enumerate(zip(planes, covered_deg)):
        other_n = planes[1 - j].basis()[2]
        other_s = signs[1 - j]
        psi, rs, rd, _ = plane_profile(avo, pl)
        e1, ez, _ = pl.basis()
        D = np.cos(psi)[:, None] * e1 + np.sin(psi)[:, None] * ez
        border = other_s * (D @ other_n) > 0                   # the half of this cut plane that bounds quarter k
        rel = (psi - math.radians(90.0)) % (2 * np.pi)
        uncut = (rel > math.radians(cov)) & border
        J = np.sum((rs[uncut] ** 3 - rd[uncut] ** 3) / 3.0) * (2 * np.pi / len(psi))
        T += flesh_shear_strength(stage) * J
    return float(T) * (1.0 if MAT.RELEASE_LAW == "logistic_A" else MAT.factors(avo)[1])


# %% b) lift a quarter off the seed
def p_clean_quarter(stage):
    """DERIVED probability of a clean quarter over the per-fruit factors (peel-front loading); not a law."""
    if MAT.RELEASE_LAW == "logistic_A":
        return float(MAT.p_clean_A(stage + P("quarter_clean_shift")))
    return float(MAT.p_clean(stage, "peel_front"))


def pull_quarter(avo, rng, stage, k, T_max=1.0, F_max=20.0, removed=(), plane=None, covered_deg=(360.0, 360.0)):
    """Lift quarter k (0..3) off the seed after quarter_cut.

    Mechanics. A twisted half releases half the seed surface A (seed_interface) at the mean arm r with
    T_twist = T_bridge + tau A r, tau = the strength along the crack path (avocado_materials.crack), as twist_apart. A quarter's contact is half of that half-surface (DERIVED: the second cut is a
    perpendicular plane through the long axis), and it is rolled off the seed from its free cut edge, so the
    interface fails at a peel front: quarter_peel_front_factor (ILLUSTRATIVE, 0.5) of the contact carries the peak.
    T_needed = T_bridge_q + tau (A/2) r x 0.5 ~ T_twist_interface / 4; F_needed = T_needed / r (the lifting force at
    the interface arm). Uncut bridges bordering the quarter (if a cut was partial) add their torque
    (quarter_bridge_torque; plane needed).

    Should a quarter tear less than a twisted half? Where the interface fails is a strength competition between the
    seed-flesh bond and the flesh (both material properties), so to first order the locus is the same and p_clean
    would equal p_clean_twist. Two second-order effects favour the quarter: the two cuts already reach the seed coat
    on both edges of the quarter, so the crack starts at the interface instead of being initiated in the flesh by
    torsion; and the peel-front loading is closer to mode I at the interface than the twist's combined shear in the
    flesh beside the seed. Against it: a quarter's flesh is less supported at its edges (thin wedge), which matters
    for very soft flesh, where p_clean is ~1 anyway. Since 2026-12-08 the outcome follows from the competition
    (avocado_materials.release, loading 'peel_front': the interface is favoured by crack_kappa_peel_front, ILLUSTRATIVE
    2), with the same per-fruit factors as the fruit's twist; quarter_clean_shift is used only by the hypothesis-A
    world.

    The seed stays on the quarters not yet lifted: when k is the last quarter (removed holds the other three), it
    comes off with the seed in it (outcome 'seed_in_quarter'; remove the seed with remove_seed afterwards).
    Outcomes: 'clean' / 'torn' (flesh chunks stay on the seed) / 'stuck' (limits) / 'seed_in_quarter'.
    measured: T_max_applied_Nm, F_max_applied_N, T_peak_Nm, F_peak_N, flesh_on_seed_visible, seed_held_by.
    truth: T_needed_Nm, F_needed_N, T_bridge_Nm, T_twist_interface_Nm (the twist's term, for comparison), p_clean,
    interface, seed_adhesion_kPa, torn_chunks, flesh_lost_ml."""
    k = int(k)
    removed = tuple(int(i) for i in removed)
    if k in removed:
        raise ValueError(f"quarter {k} already removed")
    remaining = [i for i in range(4) if i not in removed and i != k]
    A, r = seed_interface(avo)
    measured = dict(T_max_applied_Nm=T_max, F_max_applied_N=F_max)
    if not remaining:                                          # last quarter: the seed comes along
        measured.update(T_peak_Nm=0.0, F_peak_N=0.0, flesh_on_seed_visible=False, seed_held_by=[k])
        return ProcessOutcome("pull_quarter", True, "seed_in_quarter", measured,
                              dict(quarter=k, flesh_lost_ml=0.0, torn_chunks=[]),
                              [f"quarter {k} is the last: it holds the seed"])
    T_bridge = quarter_bridge_torque(avo, plane, stage, covered_deg, k) if plane is not None else 0.0
    rel = MAT.release(avo, stage, rng, "peel_front", quarter_shift=P("quarter_clean_shift"))
    clean, tau, pc = rel["clean"], rel["tau"], rel["p_clean"]
    A_q = A * P("quarter_interface_fraction")
    T_if = tau * A_q * r * P("quarter_peel_front_factor")
    T_need = T_bridge + T_if
    F_need = T_need / r
    noise = rng.normal(0, 0.05)
    truth = dict(quarter=k, T_needed_Nm=T_need, F_needed_N=F_need, T_bridge_Nm=T_bridge,
                 T_twist_interface_Nm=tau * A * r, p_clean=pc, interface="seed-flesh" if clean else "flesh",
                 seed_adhesion_kPa=rel["tau_si"] / 1e3, path_strength_kPa=tau / 1e3, release_law=rel["law"])
    if T_need > T_max or F_need > F_max:
        measured.update(T_peak_Nm=float(min(T_need, T_max)), F_peak_N=float(min(F_need, F_max)),
                        flesh_on_seed_visible=False, seed_held_by=remaining + [k])
        return ProcessOutcome("pull_quarter", False, "stuck", measured, dict(truth, torn_chunks=[], flesh_lost_ml=0.0),
                              ["quarter does not come off within the limits" +
                               (" (uncut bridge)" if T_bridge > 0.3 * T_need else "")])
    chunks = []
    if not clean:                                              # flesh torn out of the quarter, stuck to the seed
        for _ in range(int(rng.integers(1, P("quarter_chunks_max") + 1))):
            chunks.append(dict(psi_deg=float(rng.uniform(0, 360)), lat_deg=float(rng.uniform(-50, 50)),
                               radii_mm=[float(rng.uniform(4, 10)), float(rng.uniform(4, 10)),
                                         float(rng.uniform(2, 5))]))
    truth.update(torn_chunks=chunks, flesh_lost_ml=_chunk_ml(chunks))
    measured.update(T_peak_Nm=float(T_need * (1 + noise)), F_peak_N=float(F_need * (1 + noise)),
                    flesh_on_seed_visible=bool(chunks), seed_held_by=remaining)
    ev = [] if clean else ["flesh tears and stays on the seed"]
    if T_bridge > 0:
        ev.append("uncut bridge torn through the flesh")
    return ProcessOutcome("pull_quarter", True, "clean" if clean and T_bridge == 0 else "torn", measured, truth, ev)


# %% c) slice a half / torn half / quarter in its skin
def p_mash(stage, thickness_mm):
    s0 = P("mash_stage") + P("mash_thickness_slope") * (thickness_mm - 10.0) / 10.0
    return _logistic((stage - s0) / P("mash_width"))


def slice_piece(avo, rng, stage, piece="half", n_slices=4, F_max=40.0, torn_chunks=(), plane=None, k=0,
                pitted=True):
    """Cut a seed-free piece into n lengthwise slices with the knife, skin on (the piece lies on its cut face; the
    blade is drawn along the long axis, down through skin and flesh to the board).

    piece: 'half' (half_a pitted or a clean half_b), 'torn_half' (half_b after a torn twist; torn_chunks = the twist's
    truth['torn_chunks']) or 'quarter' (a lifted quarter). Section model (DERIVED, approximate): the widest cross
    section is a disc of radius R = D/2 with the seed cavity (radius seed_W/2 + testa + endocarp) at its centre; a
    half spans 2R across, a quarter R. Stroke j (n - 1 interior strokes) at lateral offset x_j engages the flesh
    height h(x) = sqrt(R^2 - x^2) - skin - cavity chord; force = skin_cut_resistance x skin thickness +
    flesh_toughness(stage) x h (as cut_round_seed). A stroke over F_max stalls (the slices on either side stay joined).

    Mashing (ILLUSTRATIVE law): very soft flesh is pushed aside by the blade instead of being cut; per slice
    p_mash = logistic((stage - s0(t)) / mash_width), s0(t) = mash_stage + mash_thickness_slope (t - 10 mm) / 10 mm
    (thin slices mash first). A mashed slice loses mash_loss_fraction of its flesh as a slice.
    Flesh loss: a clean half or quarter loses only what mashes; a torn half has already lost its torn chunks (counted
    in flesh_lost_prior_ml; the slices through the torn cavity wall are ragged, not lost).
    Outcomes: 'sliced' / 'sliced_partly_mashed' (some mashed) / 'mashed' (half or more) / 'stalled' (a stroke over
    the limit; ok False) / 'seed_in_piece' (pitted=False: the blade meets the seed).
    measured: F_stroke_N (per stroke), slice_thickness_mm (per slice, observed), slices_visible (intact count),
    mashed_visible (per slice), mean_thickness_mm. truth: n_slices, slice_flesh_ml, mashed (per slice), p_mash,
    flesh_lost_ml (slicing), flesh_lost_prior_ml, piece_flesh_ml, F_needed_N."""
    p = avo.p
    if not pitted:
        return ProcessOutcome("slice_piece", False, "seed_in_piece", {}, {},
                              ["the blade meets the seed: pit the piece first"])
    n = int(n_slices)
    R = avo.D / 2
    t_skin = p["skin_thickness"] * 1e-3
    b = avo.seed_W / 2 + avo.t_testa_o + avo.t_testa_i + avo.t_endo
    W = R if piece == "quarter" else 2 * R
    x0 = 0.0 if piece == "quarter" else -R
    x = x0 + W * np.arange(1, n) / n                          # interior strokes
    h = np.sqrt(np.clip(R ** 2 - x ** 2, 0, None)) - t_skin - np.sqrt(np.clip(b ** 2 - x ** 2, 0, None))
    h = np.clip(h, 0, None)
    F_skin = p["skin_cut_resistance"] * p["skin_thickness"]           # register parameter, no default
    F = F_skin + flesh_toughness(stage) * h
    if plane is None:
        plane = CutPlane(0.0)
    if piece == "quarter":
        vol = piece_flesh_ml(avo, plane, "quarter", k)
    else:
        vol = piece_flesh_ml(avo, plane, "half_b" if piece == "torn_half" else "half_a")
    prior = _chunk_ml(torn_chunks) if piece == "torn_half" else 0.0
    vol_now = max(vol - prior, 0.0)
    t_nom = W / n * 1e3
    thick = t_nom * (1 + rng.normal(0, P("slice_thickness_sd"), n))
    u = rng.random(n)
    measured = dict(F_stroke_N=F.round(2).tolist(), slice_thickness_mm=thick.round(1).tolist())
    truth = dict(piece=piece, n_slices=n, F_needed_N=F.round(2).tolist(), piece_flesh_ml=vol,
                 flesh_lost_prior_ml=prior, flesh_toughness_J_m2=flesh_toughness(stage))
    if (F > F_max).any():
        j = int(np.argmax(F > F_max))
        measured.update(F_stroke_N=np.minimum(F, F_max).round(2).tolist(), slices_visible=int(j + 1),
                        mashed_visible=[False] * n, mean_thickness_mm=float(np.mean(thick)))
        return ProcessOutcome("slice_piece", False, "stalled", measured,
                              dict(truth, mashed=[False] * n, flesh_lost_ml=0.0, slice_flesh_ml=[]),
                              [f"stroke {j + 1} stalls at the force limit"])
    pm = np.array([p_mash(stage, t) for t in thick])
    mashed = u < pm
    w = np.sqrt(np.clip(R ** 2 - (x0 + W * (np.arange(n) + 0.5) / n) ** 2, 0, None))   # slice volume ~ section height
    sl = vol_now * w / w.sum()
    lost = float(np.sum(sl[mashed]) * P("mash_loss_fraction"))
    truth.update(mashed=mashed.tolist(), p_mash=pm.round(3).tolist(), flesh_lost_ml=lost,
                 slice_flesh_ml=sl.round(2).tolist())
    measured.update(slices_visible=int((~mashed).sum()), mashed_visible=mashed.tolist(),
                    mean_thickness_mm=float(np.mean(thick)))
    nm = int(mashed.sum())
    out = "sliced" if nm == 0 else ("mashed" if nm >= n / 2 else "sliced_partly_mashed")
    ev = [f"{nm} of {n} slices mashed (flesh too soft)"] if nm else []
    if piece == "torn_half" and prior > 0:
        ev.append(f"slices through the torn cavity wall are ragged ({prior:.1f} mL already lost at the twist)")
    return ProcessOutcome("slice_piece", nm < n / 2, out, measured, truth, ev)


# %% d) peel the skin, with feedback
def p_strip_break(stage):
    """Unripe: the skin-flesh bond is stronger than the skin strip -> the strip breaks (decreasing in stage)."""
    return _logistic(-(stage - P("peel_release_stage")) / P("peel_release_width"))


def p_flesh_away(stage):
    """Overripe: the flesh is weaker than its bond to the skin -> flesh comes away with the skin (increasing)."""
    f = P("peel_flesh_floor")
    return f + (1 - f) * _logistic((stage - P("peel_flesh_stage")) / P("peel_flesh_width"))


def pit_quarter(avo, rng, stage, F_max=25.0):
    """Lever the seed out of the last quarter, which came off the seed with the seed in it (pull_quarter: the last
    quarter carries the seed). Law: avocado_process.remove_seed's spoon law on the quarter's share of the seed
    surface (DERIVED: the quarter holds a quarter of the seed's surface, A/2 of the half-surface A that a half
    holds): F_needed = 0.3 tau A/2; a gouge with remove_seed's chance. Outcomes 'pitted' / 'pitted_gouged' /
    'stuck'. Added 2026-12-04 with the L3 action PitQuarter (user decision: the quartering route must remove the
    seed before the quarters are served). Seed-coat sheets on the quarter's cavity wall are not modelled."""
    A, r = seed_interface(avo)
    sp = MAT.spoon_release(avo, stage, rng)                 # crack path under the lever and gouge (remove_seed's law)
    tau = sp["tau"]
    F_need = 0.3 * tau * A / 2
    measured = dict(F_peak_N=float(min(F_need, F_max) * (1 + rng.normal(0, 0.08))))
    truth = dict(F_needed_N=F_need, seed_adhesion_kPa=tau / 1e3)
    if F_need > F_max:
        return ProcessOutcome("pit_quarter", False, "stuck", measured, truth, ["seed does not lift within the force limit"])
    gouge = sp["gouge"]
    truth["gouges"] = ([dict(radii_mm=[float(rng.uniform(4, 8)), float(rng.uniform(3, 6)), float(rng.uniform(2, 3))])]
                       if gouge else [])
    return ProcessOutcome("pit_quarter", True, "pitted_gouged" if gouge else "pitted", measured, truth,
                          ["the spoon took flesh from the quarter's cavity"] if gouge else [])


def peel_skin(avo, rng, stage, piece="quarter", feedback=True, n_segments=None, plane=None, k=0):
    """Peel the skin off a piece ('quarter', 'half', 'slice', 'whole') from the stem end, in segments along its length.

    Adhesion law (ILLUSTRATIVE; three monotone pieces in stage, the peel crack takes the weakest path):
      - unripe (stage << peel_release_stage): the skin-flesh bond is stronger than the skin strip, so the strip breaks
        and leaves a skin patch: p_strip_break(stage), decreasing;
      - ripe (between the transitions, ~3.5..4.4): the bond is the weakest path, the skin comes off cleanly; only
        peel_flesh_floor of the segments take a little flesh;
      - overripe (stage >~ peel_flesh_stage): the flesh is weaker than the bond, the crack dives into the flesh and
        flesh comes away with the skin: p_flesh_away(stage), increasing.
    Per segment (same rng draws whatever the policy, so paired runs compare like with like):
      fixed path: chance p_flesh_away; after a torn segment the crack stays in the flesh (chance >= tear_persist);
      feedback=True: the robot sees flesh on the skin after the segment (flesh_on_skin) -> switches to a low peel
      angle (chance x low_angle_factor, no persistence); if it sees flesh again -> finishes the remaining segments with
      a spoon (scoops the flesh out of the skin: no skin left, spoon_loss_mm of flesh stays on the skin).
    Torn segment: segment skin area x tear_depth_mm lost. Strip break (not with the spoon): a skin patch of
    peel_patch_fraction x segment area stays on the flesh.
    Outcome: 'scooped' (spoon used) / 'skin_left' / 'torn' (flesh lost in any segment) / 'peeled'; ok = no skin left and
    flesh lost <= peel_ok_loss_fraction of the piece.
    measured: flesh_on_skin (per segment), strip_broke (per segment), tool (per segment: standard / low_angle /
    spoon), switches ([{segment, to}]), n_switches. truth: flesh_lost_ml, flesh_lost_per_segment_ml, skin_patches
    ([{segment, area_mm2}]), skin_left_mm2, p_flesh_away, p_strip_break, piece_flesh_ml, piece_skin_mm2."""
    n = int(n_segments or P("peel_segments"))
    vx = _voxels(avo)
    skin_m2 = vx["skin_area_m2"] * P("piece_skin_fraction")[piece]
    seg_m2 = skin_m2 / n
    if plane is None:
        plane = CutPlane(0.0)
    if piece == "quarter":
        vol = piece_flesh_ml(avo, plane, "quarter", k)
    elif piece == "half":
        vol = piece_flesh_ml(avo, plane, "half_a")
    else:
        vol = piece_flesh_ml(avo, plane, "whole") * P("piece_skin_fraction")[piece]
    pf, pb = p_flesh_away(stage), p_strip_break(stage)
    tool, prev_torn = "standard", False
    obs, broke, tools, switches, loss, patches = [], [], [], [], [], []
    lo_d, hi_d = P("tear_depth_mm")
    lo_p, hi_p = P("peel_patch_fraction")
    for i in range(n):
        u_f, u_b, u_d, u_p = rng.random(4)                    # fixed draw count per segment
        tools.append(tool)
        if tool == "spoon":
            obs.append(False)
            broke.append(False)
            loss.append(seg_m2 * P("spoon_loss_mm") * 1e-3 * 1e6)
            continue
        q = pf * (P("low_angle_factor") if tool == "low_angle" else 1.0)
        if tool == "standard" and prev_torn:
            q = max(q, P("tear_persist"))
        torn = u_f < q
        brk = u_b < pb
        obs.append(bool(torn))
        broke.append(bool(brk))
        loss.append(seg_m2 * (lo_d + (hi_d - lo_d) * u_d) * 1e-3 * 1e6 if torn else 0.0)
        if brk:
            patches.append(dict(segment=i, area_mm2=float(seg_m2 * (lo_p + (hi_p - lo_p) * u_p) * 1e6)))
        prev_torn = torn
        if feedback and torn:
            new = "low_angle" if tool == "standard" else "spoon"
            switches.append(dict(segment=i, to=new))
            tool = new
    lost = float(sum(loss))
    skin_left = float(sum(pt["area_mm2"] for pt in patches))
    used_spoon = "spoon" in tools
    out = "scooped" if used_spoon else ("skin_left" if patches else ("torn" if any(obs) else "peeled"))
    ok = not patches and lost <= P("peel_ok_loss_fraction") * vol
    measured = dict(flesh_on_skin=obs, strip_broke=broke, tool=tools, switches=switches, n_switches=len(switches))
    truth = dict(piece=piece, feedback=feedback, flesh_lost_ml=lost, flesh_lost_per_segment_ml=np.round(loss, 3).tolist(),
                 skin_patches=patches, skin_left_mm2=skin_left, p_flesh_away=pf, p_strip_break=pb,
                 piece_flesh_ml=vol, piece_skin_mm2=float(skin_m2 * 1e6))
    ev = []
    if switches:
        ev += [f"segment {s['segment'] + 1}: flesh on the skin -> {s['to'].replace('_', ' ')}" for s in switches]
    if patches:
        ev.append(f"skin strip broke in {len(patches)} segment(s): {skin_left:.0f} mm2 of skin left")
    return ProcessOutcome("peel_skin", ok, out, measured, truth, ev)
