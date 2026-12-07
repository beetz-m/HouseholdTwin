"""Ripeness from colour (SDT core plan, phase 3; docs/COLOUR_ABS.md): the robot's colour features and the observation
model fitted by analysis by synthesis.

    reference_features(path)   the skin's albedo in CIELAB, estimated against the cutting board (known reflectance)
                               on the robot's own segmentation (food/avocado_vision.segment); also the mask's area
    loglik(stages, f)          log-likelihood of the features under the fitted model 'ref_rand' (data/colour_abs/
                               model.json: cubic means in the stage, noise from leave-one-light-out residuals over 36
                               randomised training lights), for an array of stages (clipped to the fitted 1..5)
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


def reference_features(path):
    from food import avocado_vision as AV
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(path)
    mask, _, _ = AV.segment(bgr, None)
    rL, ra, rb, gains = reference_lab(bgr, mask)
    return dict(rL=rL, ra=ra, rb=rb, mask_px=int(mask.sum()), gains=[round(float(g), 3) for g in gains])


@lru_cache(maxsize=2)
def model(name="ref_rand"):
    return json.loads(MODEL.read_text())[name]


def loglik(stages, f, name="ref_rand"):
    m = model(name)
    s = np.clip(np.asarray(stages, float), *m["stage_range"])
    mu = np.column_stack([np.polyval(np.array(c), s) for c in m["coef"]])
    d = np.array([f[k] for k in m["features"]])[None, :] - mu
    Si = np.linalg.inv(np.array(m["cov"]))
    return -0.5 * np.einsum("ij,jk,ik->i", d, Si, d)


def render_photo(stage, seed, out):
    """Render the photo (a subprocess in the render venv: Mitsuba is not in the robot's environment)."""
    cmd = [str(RENDER_PY), str(ROOT / "scripts" / "colour_abs_render.py"), "--one", f"{float(stage):.4f}",
           "--light-seed", str(int(seed)), "--out", str(out)]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if r.returncode != 0:
        raise RuntimeError(f"render failed: {r.stderr[-400:]}")
    return json.loads(r.stdout.strip().splitlines()[-1])
