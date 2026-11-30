"""Spreading butter on a bread slice: a coverage model over the slice's top face (sandwich scenario, step 2).

State: a grid over the slice's top face (2 mm cells) with the butter layer per cell (mm), and the butter the knife
carries (g). A stroke is a straight path of the knife's contact strip (the flat of the blade near the tip, CONTACT_M
long, perpendicular to the path) over the slice: it deposits on each cell it passes, up to TARGET_MM, while the
knife carries butter; butter already on a cell is smoothed, not removed. The tear guard is the loaf model's
(food/loaf_models.LoafTruth.spread): drag through butter of the given temperature against the slice's tensile limit.

Status: butter density STANDARD (~0.91 g/cm3); layer 0.068 g/cm2 (loaf model, ~0.75 mm) ILLUSTRATIVE; contact length,
pickup per dip ILLUSTRATIVE; yield stress by temperature ILLUSTRATIVE (GAP, loaf model). Coverage counts a cell as
buttered from MIN_MM. The knife's motion is kinematic; the deposit is this model, not contact mechanics.
"""
from __future__ import annotations

import numpy as np

DENSITY = 0.91            # g/cm3 (STANDARD)
TARGET_MM = 0.068 / DENSITY * 10   # 0.75 mm: the loaf model's 0.068 g/cm2 (ILLUSTRATIVE)
MIN_MM = 0.3              # a cell counts as buttered from 0.3 mm
CONTACT_M = 0.06          # the blade's flat in contact (ILLUSTRATIVE)
PICKUP_G = 6.0            # butter taken per dip (ILLUSTRATIVE; a teaspoon of soft butter is ~5 g)
CELL = 0.002
GAP_MAX = 0.0015          # m: the blade transfers butter only this close to the crumb (the layer on the blade, ILLUSTRATIVE)


class Slice:
    def __init__(self, size_xy=(0.11, 0.11), centre=(0.0, 0.0)):
        self.size, self.c = np.asarray(size_xy, float), np.asarray(centre, float)
        n = np.round(self.size / CELL).astype(int)
        self.layer = np.zeros(n)                  # mm per cell
        xs = self.c[0] - self.size[0] / 2 + CELL * (np.arange(n[0]) + 0.5)
        ys = self.c[1] - self.size[1] / 2 + CELL * (np.arange(n[1]) + 0.5)
        self.X, self.Y = np.meshgrid(xs, ys, indexing="ij")

    def coverage(self):
        return float((self.layer >= MIN_MM).mean())

    def butter_g(self):
        return float(self.layer.sum() * 0.1 * (CELL * 100) ** 2 * DENSITY)   # mm -> cm x cell area cm2 x density


class Knife:
    def __init__(self):
        self.carried_g = 0.0

    def dip(self, available_g=float("inf")):
        take = min(PICKUP_G, available_g)
        self.carried_g += take
        return take


def stroke(sl: Slice, knife: Knife, p0, p1, butter_C=18.0, contact=CONTACT_M, gap_m=0.0):
    """one stroke of the contact strip from p0 to p1 (xy, world) with the blade gap_m above the crumb (measured);
    no transfer above GAP_MAX; returns what happened"""
    g0, g1 = (gap_m, gap_m) if np.isscalar(gap_m) else gap_m   # measured at both ends, linear in between
    if min(g0, g1) > GAP_MAX:
        return dict(torn=False, deposited_g=0.0, carried_g=round(knife.carried_g, 2), coverage=round(sl.coverage(), 3),
                    no_contact=True)
    from food.loaf_models import LoafTruth
    guard = LoafTruth.spread(None, butter_C)                 # drag and tear (the loaf model; self unused)
    if guard["torn"]:
        return dict(torn=True, drag_N=guard["drag_N"], deposited_g=0.0, coverage=sl.coverage())
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    d = p1 - p0
    L = float(np.linalg.norm(d))
    if L < 1e-6:
        return dict(torn=False, deposited_g=0.0, carried_g=round(knife.carried_g, 2), coverage=round(sl.coverage(), 3))
    u = d / L
    nrm = np.array([-u[1], u[0]])
    rel = np.stack([sl.X - p0[0], sl.Y - p0[1]], -1)
    along, across = rel @ u, rel @ nrm
    swept = (along >= 0) & (along <= L) & (np.abs(across) <= contact / 2)
    swept &= (g0 + np.clip(along / max(L, 1e-9), 0, 1) * (g1 - g0)) <= GAP_MAX   # only where the blade is close
    need = np.clip(TARGET_MM - sl.layer, 0, None) * swept
    g_per_mm = 0.1 * (CELL * 100) ** 2 * DENSITY
    need_g = float(need.sum() * g_per_mm)
    frac = 1.0 if need_g <= knife.carried_g else knife.carried_g / need_g
    # cells along the path receive butter in order while it lasts
    if frac < 1.0:
        order = np.argsort(np.where(swept, along, np.inf), axis=None)
        flat = need.ravel()
        cum = np.cumsum(flat[order]) * g_per_mm
        keep = np.zeros_like(flat)
        keep[order[cum <= knife.carried_g]] = 1
        need = (flat * keep).reshape(need.shape)
    dep = float(need.sum() * g_per_mm)
    sl.layer += need
    # smoothing: cells under the strip move towards the strip's mean (the blade levels the layer)
    if swept.any():
        m = sl.layer[swept].mean()
        sl.layer[swept] = 0.5 * sl.layer[swept] + 0.5 * m
    knife.carried_g -= dep
    return dict(torn=False, drag_N=round(guard["drag_N"], 2), deposited_g=round(dep, 2),
                carried_g=round(knife.carried_g, 2), coverage=round(sl.coverage(), 3))
