"""Peeling as a regulation problem (user's framing, 2026-12-05): from the belief, infer the corridor of peel parameters
that keep the expected outcome within bounds, choose the best parameters in it, project the piece's expected state,
then monitor every segment, detect failures (observations the projection judged unlikely), update the belief and
re-plan (receding horizon), and recover what is left (skin patches pared off with the knife).

Controlled parameters u (per segment):
  strip(theta)  pull the skin strip off at peel angle theta (deg)
  spoon         run a spoon between skin and flesh (no skin left, spoon_loss_mm of flesh stays on the skin)
  pare(d)       cut the skin off with the knife at depth d (mm below the outer surface)
and, after the strip, pare_patch(d) on each skin patch the robot sees.

Laws (ILLUSTRATIVE; they extend food/avocado_vignette.peel_skin, which is the case theta = THETA0, so the old
'standard' and 'low_angle' tools are two points of this family):
  strip break   logit p_b = logit p_strip_break(stage) + KAPPA_BREAK ln[(1 - cos THETA0) / (1 - cos theta)]
                (Kendall's peel: the strip carries the force G w / (1 - cos theta), so a low angle loads it more)
  flesh away    logit p_f = logit p_flesh_away(stage) + KAPPA_FLESH (theta - THETA0) / THETA0
                (KAPPA_FLESH = 1.6 reproduces low_angle_factor 0.35 at 30 deg; a steep pull opens the crack
                into the flesh)
  per length    the probabilities are per reference length L/10 (L = fruit length); a segment of length l has
                p_seg = 1 - (1 - p)^(l / (L/10)), so a piece's outcome no longer depends on how many observation
                segments the peel is cut into (the defect found in peel_skin on 2026-12-05)
  paring        skin left where d < local skin thickness t_loc = t + N(0, SKIN_LOCAL_SD); flesh lost
                (d - t_loc) x area; the knife reaches d + N(0, PARE_SD)
  skin thickness from the belief (particles 'skin_thickness', SOURCED register 1.5 +- 0.22 mm)

Corridor: candidates u whose projected P(skin left on the piece) <= DELTA_SKIN and P(flesh lost > 5 %) <= DELTA_FLESH,
under the current belief, for the remaining segments followed by patch paring. Chosen: the candidate with the
highest projected P(clean) in the corridor (if the corridor is empty: the best candidate, reported as such).
Monitoring: per segment the robot sees whether the strip broke (a patch) and whether flesh came with the skin; the
belief's weights are multiplied by each particle's likelihood of what was seen; an observation whose predictive
probability is below SURPRISE_P is a detected failure (said, then re-planned).
The belief carries over from piece to piece, so the first piece is also an experiment for the rest (order).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

THETA0 = 90.0            # deg; the angle peel_skin's 'standard' tool stands for (ILLUSTRATIVE)
KAPPA_BREAK = 2.0        # logit per ln force ratio (ILLUSTRATIVE)
KAPPA_FLESH = 1.6        # logit per relative angle change (ILLUSTRATIVE; from low_angle_factor 0.35 at 30 deg)
SKIN_LOCAL_SD = 0.12     # mm, skin thickness variation within a piece (ILLUSTRATIVE)
PARE_SD = 0.20           # mm, knife depth error of the robot (ILLUSTRATIVE)
DELTA_SKIN = 0.10        # corridor bound: P(skin left on the piece) (DESIGN)
DELTA_FLESH = 0.10       # corridor bound: P(flesh lost > peel_ok_loss_fraction) (DESIGN)
SURPRISE_P = 0.2         # an observation less probable than this under the projection is a detected failure
THETAS = (30.0, 60.0, 90.0, 120.0, 150.0, 180.0)
N_PROJ = 160             # Monte Carlo samples per candidate


def _V():
    import food.avocado_vignette as V
    return V


def _logit(p):
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return np.log(p / (1 - p))


def _sig(x):
    return 1 / (1 + np.exp(-x))


def seg_probs(stage, theta, n_seg):
    """p_b, p_f per segment (arrays over stage) for a strip at angle theta, a piece peeled in n_seg segments."""
    V = _V()
    stage = np.asarray(stage, float)
    pb0 = np.vectorize(V.p_strip_break)(stage)
    pf0 = np.vectorize(V.p_flesh_away)(stage)
    pb = _sig(_logit(pb0) +
              KAPPA_BREAK * math.log((1 - math.cos(math.radians(THETA0))) / (1 - math.cos(math.radians(theta)))))
    pf = _sig(_logit(pf0) + KAPPA_FLESH * (theta - THETA0) / THETA0)
    e = 10.0 / n_seg                                    # segment length over the reference length L/10
    return 1 - (1 - pb) ** e, 1 - (1 - pf) ** e


@dataclass
class Piece:
    kind: str
    vol_ml: float           # flesh volume
    skin_mm2: float         # skin area
    n_seg: int


@dataclass
class Plan:
    u: tuple                # ("strip", theta) / ("spoon",) / ("pare", d)
    p_clean: float
    p_skin: float
    p_flesh: float
    loss_ml: float
    in_corridor: bool
    corridor: list = field(default_factory=list)


def _pare_depth(t_mean, t_sd):
    """The paring depth for patches: t + 2 sd of what the robot does not know about the skin there."""
    return float(t_mean + 2 * math.sqrt(t_sd ** 2 + SKIN_LOCAL_SD ** 2 + PARE_SD ** 2))


def project(u, piece, stages, skins, weights, n_left, rng, lost0=0.0, patches0=0, tears_prev=False):
    """Projected outcome of finishing the piece with u (then paring the patches): P(clean), P(skin), P(flesh), E loss."""
    V = _V()
    idx = rng.choice(len(stages), N_PROJ, p=weights / weights.sum())
    st, t = stages[idx], skins[idx]
    seg = piece.skin_mm2 / piece.n_seg
    budget = V.P("peel_ok_loss_fraction") * piece.vol_ml
    lo_d, hi_d = V.P("tear_depth_mm")
    lo_p, hi_p = V.P("peel_patch_fraction")
    t_mu = float(np.sum(weights * skins) / weights.sum())
    t_sd = float(math.sqrt(np.sum(weights * (skins - t_mu) ** 2) / weights.sum()))
    d_patch = _pare_depth(t_mu, t_sd)
    lost = np.full(N_PROJ, lost0)
    skin_left = np.zeros(N_PROJ, bool)
    n_patch = np.full(N_PROJ, patches0)
    if u[0] == "spoon":
        lost += n_left * seg * V.P("spoon_loss_mm") * 1e-3
    elif u[0] == "pare":
        tl = t[:, None] + rng.normal(0, SKIN_LOCAL_SD, (N_PROJ, n_left))
        da = u[1] + rng.normal(0, PARE_SD, (N_PROJ, n_left))
        skin_left |= (da < tl).any(1)
        lost += (np.clip(da - tl, 0, None) * seg * 1e-3).sum(1)
    else:
        pb, pf = seg_probs(st, u[1], piece.n_seg)
        brk = rng.random((N_PROJ, n_left)) < pb[:, None]
        tor = rng.random((N_PROJ, n_left)) < pf[:, None]
        lost += (tor * seg * rng.uniform(lo_d, hi_d, (N_PROJ, n_left)) * 1e-3).sum(1)
        n_patch = n_patch + brk.sum(1)
    if u[0] == "strip" or patches0:                     # recovery: pare each patch at d_patch
        m = int(max(n_patch.max(), 0))
        if m:
            area = seg * rng.uniform(lo_p, hi_p, (N_PROJ, m))
            live = np.arange(m)[None, :] < n_patch[:, None]
            tl = t[:, None] + rng.normal(0, SKIN_LOCAL_SD, (N_PROJ, m))
            da = d_patch + rng.normal(0, PARE_SD, (N_PROJ, m))
            skin_left |= (live & (da < tl)).any(1)
            lost += (live * np.clip(da - tl, 0, None) * area * 1e-3).sum(1)
    flesh_over = lost > budget
    clean = ~skin_left & ~flesh_over
    return float(clean.mean()), float(skin_left.mean()), float(flesh_over.mean()), float(lost.mean())


def plan(piece, stages, skins, weights, n_left, rng, **state):
    t_mu = float(np.sum(weights * skins) / weights.sum())
    cands = [("strip", th) for th in THETAS] + [("spoon",)] + [("pare", round(t_mu + dd, 2)) for dd in
                                                                (0.2, 0.4, 0.6, 0.8, 1.0)]
    rows = []
    for u in cands:
        pc, ps, pfl, loss = project(u, piece, stages, skins, weights, n_left, rng, **state)
        rows.append(dict(u=u, p_clean=pc, p_skin=ps, p_flesh=pfl, loss_ml=loss,
                         ok=ps <= DELTA_SKIN and pfl <= DELTA_FLESH))
    corr = [r for r in rows if r["ok"]]
    best = max(corr or rows, key=lambda r: (r["p_clean"], -r["loss_ml"]))
    return Plan(best["u"], best["p_clean"], best["p_skin"], best["p_flesh"], best["loss_ml"], bool(corr),
                [r["u"] for r in corr]), rows


def peel_regulated(avo, rng, belief_stage, belief_skin, belief_w, stage, piece="slice", plane=None, k=0, say=None,
                   n_segments=None):
    """Peel one piece under regulation. belief_*: particle arrays and weights (updated in place by the monitoring).
    Returns a dict like ProcessOutcome's (ok, outcome, measured, truth) plus the plans and the detected failures."""
    V = _V()
    say = say or (lambda s: None)
    n = int(n_segments or V.P("peel_segments"))
    vx = V._voxels(avo)
    skin_mm2 = vx["skin_area_m2"] * V.P("piece_skin_fraction")[piece] * 1e6
    if plane is None:
        plane = V.CutPlane(0.0)
    vol = (V.piece_flesh_ml(avo, plane, "quarter", k) if piece == "quarter" else
           V.piece_flesh_ml(avo, plane, "whole") * V.P("piece_skin_fraction")[piece])
    pc = Piece(piece, vol, skin_mm2, n)
    seg = skin_mm2 / n
    t_true = float(avo.p.get("skin_thickness", 1.5))
    lo_d, hi_d = V.P("tear_depth_mm")
    lo_p, hi_p = V.P("peel_patch_fraction")
    lost, patches, plans, failures, tools = 0.0, [], [], [], []
    first, rows0 = plan(pc, belief_stage, belief_skin, belief_w, n, rng)
    plans.append(dict(segment=0, u=first.u, p_clean=round(first.p_clean, 3), in_corridor=first.in_corridor,
                      corridor=first.corridor))
    cur = first
    for i in range(n):
        u = cur.u
        tools.append(u)
        if u[0] == "spoon":
            lost += seg * V.P("spoon_loss_mm") * 1e-3
            continue
        if u[0] == "pare":
            tl = t_true + rng.normal(0, SKIN_LOCAL_SD)
            da = u[1] + rng.normal(0, PARE_SD)
            if da < tl:
                patches.append(dict(segment=i, area_mm2=seg * 0.5, pared=False))
            lost += max(da - tl, 0) * seg * 1e-3
            continue
        pb_t, pf_t = seg_probs(np.array([stage]), u[1], n)
        brk, tor = rng.random() < pb_t[0], rng.random() < pf_t[0]
        if tor:
            lost += seg * rng.uniform(lo_d, hi_d) * 1e-3
        if brk:
            patches.append(dict(segment=i, area_mm2=float(seg * rng.uniform(lo_p, hi_p)), pared=False))
        # monitoring: predictive probability of what was seen, then the belief update
        pb, pf = seg_probs(belief_stage, u[1], n)
        w = belief_w / belief_w.sum()
        lik = (pb if brk else 1 - pb) * (pf if tor else 1 - pf)
        pred = float(np.sum(w * lik))
        belief_w *= lik
        belief_w /= belief_w.sum()
        if pred < SURPRISE_P and (brk or tor):
            what = "the skin strip broke" if brk else "flesh came away with the skin"
            failures.append(dict(segment=i, what=what, p_pred=round(pred, 3)))
            say(f"Segment {i + 1}: {what}, which I judged unlikely (P {pred:.2f}); re-planning the rest.")
        if i < n - 1 and (brk or tor):                 # re-plan the remaining segments (receding horizon)
            cur, _ = plan(pc, belief_stage, belief_skin, belief_w, n - i - 1, rng, lost0=lost,
                          patches0=len(patches))
            plans.append(dict(segment=i + 1, u=cur.u, p_clean=round(cur.p_clean, 3), in_corridor=cur.in_corridor))
    # recovery: pare the patches the robot sees
    w = belief_w / belief_w.sum()
    t_mu = float(np.sum(w * belief_skin))
    t_sd = float(math.sqrt(np.sum(w * (belief_skin - t_mu) ** 2)))
    d_patch = _pare_depth(t_mu, t_sd)
    left = 0.0
    for p in patches:
        tl = t_true + rng.normal(0, SKIN_LOCAL_SD)
        da = d_patch + rng.normal(0, PARE_SD)
        if da < tl:
            left += p["area_mm2"]
        else:
            p["pared"] = True
        lost += max(da - tl, 0) * p["area_mm2"] * 1e-3
    ok = left == 0 and lost <= V.P("peel_ok_loss_fraction") * vol
    out = "peeled" if ok else ("skin_left" if left else "torn")
    return dict(ok=ok, outcome=out, plans=plans, failures=failures, tools=[list(t) for t in tools],
                truth=dict(flesh_lost_ml=lost, piece_flesh_ml=vol, skin_left_mm2=left,
                           skin_patches=[p for p in patches if not p["pared"]], patches_pared=sum(p["pared"] for p in patches),
                           d_patch_mm=d_patch, projected_p_clean=first.p_clean),
                corridor_rows=rows0)
