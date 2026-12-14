"""Ripeness from colour (SDT core plan, phase 3; docs/COLOUR_ABS.md): the robot's colour features and the observation
model fitted by analysis by synthesis.

    reference_features(path)   the skin's albedo in CIELAB, estimated against the cutting board (known reflectance)
                               on the robot's own segmentation (food/avocado_vision.segment); also the mask's area
    loglik(stages, f)          log-likelihood of the features under the fitted model f['model'] (data/colour_abs/
                               model.json: cubic means in the stage, noise from leave-one-light-out residuals over 36
                               randomised training lights; 'ref_depth' with the RGB-D outline, 'ref_rand' with the
                               colour outline), for an array of stages (clipped to the fitted 1..5)
    render_photo(stage, seed, out)   a rendered photo of a fruit at ``stage`` under a random light (Mitsuba, venv
                               household-render; the light drawn from the training distribution with a seed no
                               training or test set uses)
Status: SIMULATION (renders of the twin's colour model).
"""
from __future__ import annotations

import json
import math
import os
import subprocess
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "data" / "colour_abs" / "model.json"
RENDER_PY = Path(os.environ.get("AVOCADO_RENDER_PY", str(Path.home() / ".virtualenvs" / "household-render" / "bin" / "python")))
BOARD_ALBEDO = np.array([0.42, 0.28, 0.16])   # linear RGB of the robot's cutting board: KNOWN (measured once; here the
                                              # render's value - ILLUSTRATIVE)


def _lin(x):
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def _srgb(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)


def reference_lab(bgr, mask):
    """Skin albedo estimated against the board: per-channel gains = board albedo / the board's median linear colour
    around the fruit (cast shadow and highlights excluded by luminance percentiles); the skin's median linear colour
    (highlights and deep shadow out) times the gains, as CIELAB."""
    rgb = _lin(bgr[..., ::-1].astype(np.float64) / 255.0)
    ys, xs = np.nonzero(mask)
    H, W = mask.shape
    y0, y1 = max(0, ys.min() - 80), min(H, ys.max() + 80)
    x0, x1 = max(0, xs.min() - 80), min(W, xs.max() + 80)
    near = np.zeros_like(mask)
    near[y0:y1, x0:x1] = True
    board = near & ~cv2.dilate(mask.astype(np.uint8), np.ones((41, 41), np.uint8)).astype(bool)
    lum = rgb[board] @ [0.2126, 0.7152, 0.0722]
    keep = (lum > np.percentile(lum, 40)) & (lum < np.percentile(lum, 90))
    gains = BOARD_ALBEDO / np.maximum(np.median(rgb[board][keep], axis=0), 1e-6)
    m = cv2.erode(mask.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    sk = rgb[m]
    sl = sk @ [0.2126, 0.7152, 0.0722]
    keep = (sl > np.percentile(sl, 5)) & (sl < np.percentile(sl, 90))
    alb = np.median(sk[keep], axis=0) * gains
    lab = cv2.cvtColor(_srgb(alb).reshape(1, 1, 3).astype(np.float32), cv2.COLOR_RGB2Lab)[0, 0]
    return float(lab[0]), float(lab[1]), float(lab[2]), gains


def depth_mask(height_m, min_height=0.008):
    """The fruit from the RGB-D camera: the connected region more than ``min_height`` above the board around the
    image centre, holes filled. A colour rule (shadow = the board's chromaticity, darker) failed: under warm light the
    dark skin has the board's chromaticity too (2026-12-07); the shadow lies on the board, the fruit rises above it."""
    m = (np.nan_to_num(height_m, nan=0.0) > min_height).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, stats, cent = cv2.connectedComponentsWithStats(m)
    if n <= 1:
        return m.astype(bool)
    H, W = m.shape
    d = [np.hypot(cent[k][0] - W / 2, cent[k][1] - H / 2) if stats[k, cv2.CC_STAT_AREA] > 500 else 1e9
         for k in range(1, n)]
    keep = (lab == 1 + int(np.argmin(d))).astype(np.uint8)
    cnts, _ = cv2.findContours(keep, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(keep, cnts, -1, 1, thickness=-1)
    return keep.astype(bool)


def reference_features(path, height_path=None):
    """Colour features of the photo at ``path``; with the camera's height map (RGB-D) the fruit is segmented by
    height above the board, otherwise by colour (food/avocado_vision.segment)."""
    from food import avocado_vision as AV
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(path)
    if height_path is not None:
        mask = depth_mask(np.load(height_path).astype(np.float32))
    else:
        mask, _, _ = AV.segment(bgr, None)
    rL, ra, rb, gains = reference_lab(bgr, mask)
    out = dict(rL=rL, ra=ra, rb=rb, mask_px=int(mask.sum()), gains=[round(float(g), 3) for g in gains],
               model="ref_rand")
    if height_path is not None:                    # the depth outline: features of the model ref_depth
        out.update(dL=rL, da=ra, db=rb, model="ref_depth")
    return out


@lru_cache(maxsize=2)
def model(name="ref_rand"):
    return json.loads(MODEL.read_text())[name]


def loglik(stages, f, name=None):
    m = model(name or f.get("model", "ref_rand"))
    s = np.clip(np.asarray(stages, float), *m["stage_range"])
    mu = np.column_stack([np.polyval(np.array(c), s) for c in m["coef"]])
    d = np.array([f[k] for k in m["features"]])[None, :] - mu
    Si = np.linalg.inv(np.array(m["cov"]))
    return -0.5 * np.einsum("ij,jk,ik->i", d, Si, d)


def render_photo(stage, seed, out):
    """Render the photo (a subprocess in the render venv: Mitsuba is not in the robot's environment)."""
    cmd = [str(RENDER_PY), str(ROOT / "scripts" / "colour_abs_render.py"), "--one", f"{float(stage):.4f}",
           "--light-seed", str(int(seed)), "--out", str(out)]
    # AVOCADO_RENDER_TIMEOUT: seconds; a loaded machine (several benchmark arms at once) can need far more than 300
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=float(os.environ.get("AVOCADO_RENDER_TIMEOUT", "300")))
    if r.returncode != 0:
        raise RuntimeError(f"render failed: {r.stderr[-400:]}")
    return json.loads(r.stdout.strip().splitlines()[-1])


def coat_fraction(path, height_path):
    """Seed-coat pixels on the pitted half (S8 by analysis by synthesis, tools/coat_abs_fit.py): the half segmented by
    height above the board, every pixel normalised against the board (known reflectance), a pixel counted as coat
    when clearly red over green (r/g >= 1.8, linear) and darker than the flesh (luminance below half the 90th
    percentile on the half). Returns q = coat pixels / half pixels and the counts."""
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(path)
    half = depth_mask(np.load(height_path).astype(np.float32))
    rgb = _lin(bgr[..., ::-1].astype(np.float64) / 255.0)
    ys, xs = np.nonzero(half)
    H, W = half.shape
    near = np.zeros_like(half)
    near[max(0, ys.min() - 80):min(H, ys.max() + 80), max(0, xs.min() - 80):min(W, xs.max() + 80)] = True
    board = near & ~cv2.dilate(half.astype(np.uint8), np.ones((41, 41), np.uint8)).astype(bool)
    lum_b = rgb[board] @ [0.2126, 0.7152, 0.0722]
    keep = (lum_b > np.percentile(lum_b, 40)) & (lum_b < np.percentile(lum_b, 90))
    gains = BOARD_ALBEDO / np.maximum(np.median(rgb[board][keep], axis=0), 1e-6)
    alb = rgb * gains
    lum = alb @ [0.2126, 0.7152, 0.0722]
    rg = alb[..., 0] / np.maximum(alb[..., 1], 1e-4)
    bright = np.percentile(lum[half], 90)
    coat = half & (rg >= 1.8) & (lum < 0.5 * bright) & (lum > 0.02 * bright)
    return dict(q=float(coat.sum() / max(half.sum(), 1)), coat_px=int(coat.sum()), half_px=int(half.sum()))


COAT_MODEL = ROOT / "data" / "coat_abs" / "model.json"


def coat_verdict(q):
    """CoatVisible as a three-valued observational atom (thresholds calibrated on renders, tools/coat_abs_fit.py)."""
    m = json.loads(COAT_MODEL.read_text())
    return "true" if q >= m["q_accept"] else "false" if q <= m["q_reject"] else "undetermined"


def render_cavity(remnant, seed, out, view_az=0.0):
    """A rendered look into the pitted half's cavity with the given seed-coat remnant (subprocess, render venv);
    view_az = 180: the half turned round (the second look). The same seed gives the same remnant patches."""
    cmd = [str(RENDER_PY), str(ROOT / "scripts" / "coat_abs_render.py"), "--one", f"{float(remnant):.4f}",
           "--light-seed", str(int(seed)), "--out", str(out), "--view-az", f"{float(view_az):g}"]
    # AVOCADO_RENDER_TIMEOUT: seconds; a loaded machine (several benchmark arms at once) can need far more than 300
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=float(os.environ.get("AVOCADO_RENDER_TIMEOUT", "300")))
    if r.returncode != 0:
        raise RuntimeError(f"render failed: {r.stderr[-400:]}")
    return json.loads(r.stdout.strip().splitlines()[-1])


TEAR_MODEL = ROOT / "data" / "tear_abs" / "model.json"
TEAR_EXPECTED = ROOT / "data" / "tear_abs" / "expected_halfb.npy"   # the intact half's height map (analysis by synthesis)


def tear_fraction(height_path, sigma_px=2.0, se_px=8, depth_m=0.0015):
    """Pits in half B's cavity wall (flesh torn out with the seed) from the RGB-D height map (tools/tear_abs_fit.py):
    the height map smoothed (sigma 2 px: the depth noise otherwise makes pits of its own), then a grey closing with a
    disc of 8 px (~4 mm) fills holes narrower than it while leaving the broad cavity; pit pixels lie 1.5 mm below the
    closed surface. The three settings were chosen on one clean/torn smoke pair before any calibration (2026-12-08).
    Returns the pit share of the (eroded) half."""
    h = np.nan_to_num(np.load(height_path).astype(np.float32), nan=0.0)
    half = depth_mask(h, min_height=0.004)
    hs = cv2.GaussianBlur(np.where(half, h, 0.0).astype(np.float32), (0, 0), sigma_px)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * se_px + 1, 2 * se_px + 1))
    closed = cv2.morphologyEx(hs, cv2.MORPH_CLOSE, k)
    inner = cv2.erode(half.astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool)
    pits = inner & ((closed - hs) > depth_m)
    return dict(t=float(pits.sum() / max(inner.sum(), 1)), pit_px=int(pits.sum()), half_px=int(inner.sum()))


def tear_residual(height_path, expected=None, depth_m=0.001, sigma_px=1.5):
    """Analysis by synthesis: where the observed surface (smoothed against depth noise) lies deeper than the EXPECTED
    surface of the intact half (the twin's rendering at the same pose; here the mean height map of 20 clean training
    halves) by more than 1 mm, inside the expected outline. Catches pits of any size, unlike a closing (the first
    detector, tear_fraction, missed chunks wider than its disc). Returns the pit share."""
    E = np.load(TEAR_EXPECTED).astype(np.float32) if expected is None else expected
    h = np.nan_to_num((height_path if isinstance(height_path, np.ndarray) else np.load(height_path)).astype(np.float32),
                      nan=0.0)
    inner = cv2.erode(depth_mask(E, min_height=0.004).astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    pits = inner & ((E - cv2.GaussianBlur(h, (0, 0), sigma_px)) > depth_m)
    return dict(t=float(pits.sum() / max(inner.sum(), 1)), pit_px=int(pits.sum()), half_px=int(inner.sum()))


def tear_verdict(t):
    m = json.loads(TEAR_MODEL.read_text())
    return "true" if t >= m["t_accept"] else "false" if t <= m["t_reject"] else "undetermined"


def look_at_half_b(chunks, seed, out_dir):
    """The tear look (docs/TEAR_ABS.md, v3): half B with this twist's chunks carved (scripts/tear_abs_mesh.py),
    rendered from the front and, unless the front look is TRUE, with the half turned round; each look against the
    intact half's expected surface; HalfTorn TRUE if either look is TRUE, FALSE only if both are FALSE."""
    import sys as _s
    _s.path.insert(0, str(ROOT / "scripts"))
    import tear_abs_mesh as TM
    from food import avocado_sgt as T
    m = json.loads((ROOT / "data" / "tear_abs" / "model_v3.json").read_text())
    inst, G = T.load_instance(), T.label_grid()
    mask, removed = TM.carve(G, inst, chunks)
    verts, faces, vc = TM.mesh_of(G, inst, mask)
    out_dir = Path(out_dir)
    ply = out_dir / f"halfb_{seed}.ply"
    TM.write_ply(ply, verts, faces, vc)
    looks = []
    for az, exp in ((0.0, m["expected_front"]), (180.0, m["expected_turned"])):
        png = out_dir / f"halfb_{seed}_{int(az)}.png"
        cmd = [str(RENDER_PY), str(ROOT / "scripts" / "tear_abs_render.py"), "--one", str(ply), "--light-seed",
               str(int(seed)), "--out", str(png), "--view-az", f"{az:g}"]
        # AVOCADO_RENDER_TIMEOUT: seconds; a loaded machine (several benchmark arms at once) can need far more than 300
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=float(os.environ.get("AVOCADO_RENDER_TIMEOUT", "300")))
        if r.returncode != 0:
            raise RuntimeError(f"render failed: {r.stderr[-400:]}")
        E = np.nan_to_num(np.load(ROOT / exp).astype(np.float32), nan=0.0)
        t = tear_residual(str(png).replace(".png", "_height.npy"), expected=E)["t"]
        v = "true" if t >= m["t_accept"] else "false" if t <= m["t_reject"] else "undetermined"
        looks.append(dict(view=int(az), t=round(t, 4), verdict=v))
        if v == "true":
            break
    vs = [x["verdict"] for x in looks]
    verdict = "true" if "true" in vs else ("false" if all(x == "false" for x in vs) and len(vs) == 2 else "undetermined")
    ply.unlink(missing_ok=True)
    return dict(verdict=verdict, looks=looks, removed_voxels=removed)
