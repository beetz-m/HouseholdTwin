"""Avocado halves from a photo: which objects are halves (cut face up), seeds or whole fruit, and per cut face whether
the seed is still in, whether seed-coat sheets are left in the cavity, whether the cavity rim is rough (torn or gouged
flesh) and whether the cut face browns.

Two ways to look (food perception layer, beside food/avocado_vision.py for the whole fruit):
- generic (``analyse(bgr)``): colour classes from fixed CIELAB ranges for flesh, seed and seed coat, the cavity as
  the hole in the flesh region; no task knowledge.
- guided (``analyse(bgr, expect=Expectation(...))``): the SDT template and the belief predict where the cavity is
  (an ellipse in the half's own frame: seed length over fruit length, seed width ratio, seed offset towards the wide
  end) and how flesh, cavity wall and seed coat look at the believed ripeness (prototype colours from the twin's
  colour models); pixels are classified by the nearest prototype, only inside the fruit and the predicted cavity.

All thresholds and prototype colours are ILLUSTRATIVE (tuned on the twin's renders and one photo); they must be
calibrated on real images before any quantitative claim. Every result names what it rests on.
"""

from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class Expectation:
    """What the SDT template and the belief predict about a cut face (fractions of the half's length / width)."""
    cavity_len_frac: float = 0.42          # seed length / fruit length (register: 40 / 95 mm)
    cavity_wid_frac: float = 0.52          # seed width / fruit diameter
    cavity_offset_frac: float = -0.10      # seed centre from mid-length towards the wide (blossom) end, / fruit length
    flesh_rgb: tuple = ((0.50, 0.62, 0.20), (0.78, 0.80, 0.40), (0.88, 0.84, 0.46))   # outer, middle, inner bands
    coat_rgb: tuple = (0.45, 0.27, 0.15)
    seed_rgb: tuple = (0.36, 0.20, 0.10)
    wall_rgb: tuple = (0.92, 0.90, 0.70)   # the cavity wall: inner flesh / endocarp, pale
    skin_rgb: tuple = (0.12, 0.14, 0.08)
    source: str = ""


@dataclass
class FaceReport:
    kind: str                     # half_cut_face_up | seed | whole_or_skin_up
    bbox: tuple
    area_px: int
    seed_in: bool | None = None
    brown_in_cavity: float | None = None      # fraction of the cavity covered by seed / seed coat colour
    coat_left: bool | None = None
    coat_fraction: float | None = None
    rim_roughness: float | None = None        # residual of the cavity outline from its ellipse, / ellipse size
    rough_rim: bool | None = None
    browning_dE: float | None = None          # mean colour difference of the flesh from the expected flesh colour
    browned: bool | None = None
    notes: list = field(default_factory=list)


def _lab(bgr):
    lab = cv2.cvtColor(bgr.astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    return lab, L, np.hypot(a, b), np.degrees(np.arctan2(b, a)) % 360


def _rgb_lab(rgb):
    px = np.uint8([[np.clip(np.asarray(rgb)[::-1], 0, 1) * 255]])          # BGR pixel
    return cv2.cvtColor(px.astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)[0, 0]


def classes(bgr):
    """Generic colour classes: flesh (green-yellow, bright, chromatic), brown (seed, seed coat), dark (skin)."""
    _, L, C, h = _lab(bgr)
    flesh = (h > 85) & (h < 125) & (C > 14) & (L > 45)
    brown = (h > 30) & (h < 80) & (C > 12) & (L > 12) & (L < 60)
    dark = (L < 32) & ~brown
    return flesh, brown, dark


def objects(bgr):
    """Connected fruit-like objects (flesh, seed or skin colours), largest first."""
    flesh, brown, dark = classes(bgr)
    fg = (flesh | brown | dark).astype(np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(fg)
    h, w = fg.shape
    keep = [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] > 0.004 * h * w]
    keep.sort(key=lambda i: -st[i, cv2.CC_STAT_AREA])
    return [(lab == i, tuple(int(v) for v in st[i, :4])) for i in keep[:4]], (flesh, brown, dark)


def _filled(mask):
    m = mask.astype(np.uint8)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    out = np.zeros_like(m)
    cv2.drawContours(out, cnts, -1, 1, -1)
    return out.astype(bool)


def _axis(mask):
    ys, xs = np.nonzero(mask)
    P = np.c_[xs, ys].astype(float)
    c = P.mean(0)
    _, _, Vt = np.linalg.svd(P - c, full_matrices=False)
    u = Vt[0]
    t = (P - c) @ u
    # the wide (blossom) end: the end with more width
    v = np.array([-u[1], u[0]])
    s = (P - c) @ v
    lo, hi = t < np.percentile(t, 30), t > np.percentile(t, 70)
    if np.ptp(s[lo]) > np.ptp(s[hi]):          # u points to the wide (blossom) end
        u, t = -u, -t
    return c, u, np.ptp(t), np.ptp((P - c) @ np.array([-u[1], u[0]]))


def predicted_cavity(mask, ex: Expectation):
    """The cavity the template predicts for this half: an ellipse in the half's frame (major axis along the fruit)."""
    c, u, Lpx, Wpx = _axis(mask)
    centre = c + u * abs(ex.cavity_offset_frac) * Lpx               # towards the wide end (u points to it)
    ang = float(np.degrees(np.arctan2(u[1], u[0])))
    axes = (max(2, int(ex.cavity_len_frac * Lpx / 2)), max(2, int(ex.cavity_wid_frac * Wpx / 2)))
    roi = np.zeros(mask.shape, np.uint8)
    cv2.ellipse(roi, (int(centre[0]), int(centre[1])), axes, ang, 0, 360, 1, -1)
    return roi.astype(bool), (tuple(int(v) for v in centre), axes, ang)


def _proto_classify(bgr, mask, protos: dict):
    lab, *_ = _lab(bgr)
    names = list(protos)
    P = np.stack([_rgb_lab(protos[n]) for n in names])
    X = lab[mask]
    d = np.linalg.norm(X[:, None, :] - P[None, :, :], axis=2)
    out = np.full(mask.shape, -1, int)
    out[mask] = d.argmin(1)
    return out, names


def analyse(bgr, expect: Expectation | None = None):
    """Objects in the image and, per half lying cut face up, the cavity findings. Returns (reports, overlay BGR)."""
    obs, (flesh, brown, dark) = objects(bgr)
    over = bgr.copy()
    reports = []
    for m, bbox in obs:
        area = int(m.sum())
        fl = float((m & flesh).sum()) / area
        br = float((m & brown).sum()) / area
        if fl < 0.2:
            kind = "seed" if br > 0.5 else "whole_or_skin_up"
            reports.append(FaceReport(kind, bbox, area))
            cv2.rectangle(over, bbox[:2], (bbox[0] + bbox[2], bbox[1] + bbox[3]), (40, 120, 220) if kind == "seed" else (160, 160, 160), 2)
            continue
        rep = FaceReport("half_cut_face_up", bbox, area)
        # the half: its flesh region filled, widened by the skin rim (the object mask also holds the shadow)
        F0 = _filled(m & flesh)
        rim = max(3, int(0.04 * np.sqrt(F0.sum())))
        F = cv2.dilate(F0.astype(np.uint8), np.ones((rim, rim), np.uint8)).astype(bool) & m
        if expect is None:                                   # generic: the cavity is the non-flesh hole in the flesh
            fl_f = _filled(m & flesh) & m
            cav = fl_f & ~(m & flesh)
            cav = cv2.morphologyEx(cav.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)).astype(bool)
            # a pale cavity wall (seed out) is flesh-coloured: then the hole is empty; find it as the brightest blob
            if cav.sum() < 0.03 * area:
                _, L, C, _ = _lab(bgr)
                pale = F & (L > np.percentile(L[F], 85)) & (C < np.percentile(C[F], 40))
                pale = cv2.morphologyEx(pale.astype(np.uint8), cv2.MORPH_OPEN, np.ones((7, 7), np.uint8)).astype(bool)
                cav = pale
            in_cav = brown & cav
            rep.notes.append("generic colour ranges; cavity = hole in the flesh region (or its palest blob)")
        else:                                                # guided: the template's cavity, prototype colours
            roi, ell = predicted_cavity(F, expect)
            roi &= F
            lab_cls, names = _proto_classify(bgr, roi, dict(seed=expect.seed_rgb, coat=expect.coat_rgb,
                                                            wall=expect.wall_rgb, flesh=expect.flesh_rgb[2]))
            in_cav = (lab_cls == names.index("seed")) | (lab_cls == names.index("coat"))
            cav = roi
            cv2.ellipse(over, ell[0], ell[1], ell[2], 0, 360, (255, 200, 0), 2)
            rep.notes.append(f"cavity predicted by the SDT template and the belief ({expect.source}); "
                             "nearest-prototype colours inside it")
        ca = max(int(cav.sum()), 1)
        rep.brown_in_cavity = round(float(in_cav.sum()) / ca, 3)
        # a seed fills its cavity with one smooth brown; seed-coat sheets left behind are brown patches on the pale wall
        rep.seed_in = rep.brown_in_cavity > (0.85 if expect is None else 0.7)
        rep.coat_left = (not rep.seed_in) and rep.brown_in_cavity > 0.04
        rep.coat_fraction = None if rep.seed_in else rep.brown_in_cavity
        # rim roughness: the cavity outline against its ellipse
        cm = cav.astype(np.uint8)
        cnts, _ = cv2.findContours(cm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if cnts:
            cnt = max(cnts, key=cv2.contourArea)
            if len(cnt) >= 5:
                (cx, cy), (ma, mi), ang = cv2.fitEllipse(cnt)
                fit = np.zeros_like(cm)
                cv2.ellipse(fit, ((cx, cy), (ma, mi), ang), 1, -1)
                rep.rim_roughness = round(float((fit ^ (cm > 0)).sum()) / max(float(fit.sum()), 1.0), 3)
                rep.rough_rim = rep.rim_roughness > 0.18
                cv2.drawContours(over, [cnt], -1, (0, 0, 255) if rep.rough_rim else (0, 200, 0), 2)
        # browning: flesh outside the cavity against the expected (or the image's own) flesh colour
        lab, L, C, h = _lab(bgr)
        fz = F & ~cav & flesh
        if fz.any():
            ref = _rgb_lab(expect.flesh_rgb[1]) if expect else np.median(lab[fz], axis=0)
            dE = np.linalg.norm(lab[fz] - ref, axis=1)
            rep.browning_dE = round(float(np.median(dE)), 1)
            brownish = fz & (h < 92) & (L < np.percentile(L[fz], 50))
            rep.browned = bool((brownish.sum() / fz.sum()) > 0.15) if not expect else rep.browning_dE > 25
        cv2.drawContours(over, cv2.findContours(F.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], -1,
                         (60, 220, 60), 1)
        over[in_cav] = (0.5 * over[in_cav] + 0.5 * np.array([0, 140, 255])).astype(np.uint8)
        reports.append(rep)
    return reports, over
