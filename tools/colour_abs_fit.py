"""Ripeness from colour by analysis by synthesis (SDT core plan, phase 3, step 1): fit the observation model on rendered
expectations, test it on renders under held-out lighting.

Features are what the robot's own vision computes (food/avocado_vision.py): the skin's median L*, a*, b* after its
white balance on specular highlights, on the robot's own segmentation (the true mask is used only to report the
segmentation's agreement). a*/b* instead of hue: the hue of near-black skin is meaningless.

Models (fitted on renders/colour_abs/train): mean of each feature a cubic in the stage; residual covariance pooled over
all training stages and lights - the lighting variation IS the noise model. Likelihood N(f; mu(s), Sigma).
    wb   features after the robot's white balance on the fruit's own highlights
    ref  the skin's albedo estimated against the cutting board (known reflectance) - added after test 1 failed, so
         judged on test2 (new lights, new stages, rendered after the decision)

Exit criteria, fixed before the test set was evaluated (2026-12-07):
    coverage  90 % intervals contain the true stage in >= 85 % of the held-out renders
    sharpness mean posterior sd (colour alone, flat prior over 1-5) < 0.6 stage (the flat prior: 1.15)
and reported beside the hand-set chart model the robot uses today (avocado_vision.ripeness_posterior).

    ~/.virtualenvs/household-render/bin/python tools/colour_abs_fit.py  -> data/colour_abs/{model,eval}.json
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from food import avocado_vision as AV  # noqa: E402

R = ROOT / "renders" / "colour_abs"
OUT = ROOT / "data" / "colour_abs"
GRID = np.linspace(1.0, 5.0, 401)


BOARD_ALBEDO = np.array([0.42, 0.28, 0.16])   # linear RGB of the cutting board: KNOWN to the robot (its own board,
                                              # measured once; here the render's value - ILLUSTRATIVE)


def _lin(x):
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def _srgb(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)


def reference_lab(bgr, mask):
    """Skin albedo estimated against the board (known reflectance): per-channel gains = board albedo / the board's
    median linear colour around the fruit (cast shadow and highlights excluded by luminance percentiles); the skin's
    median linear colour (highlights and deep shadow out) times the gains, as CIELAB."""
    rgb = _lin(bgr[..., ::-1].astype(np.float64) / 255.0)
    ys, xs = np.nonzero(mask)
    H, W = mask.shape
    y0, y1 = max(0, ys.min() - 80), min(H, ys.max() + 80)
    x0, x1 = max(0, xs.min() - 80), min(W, xs.max() + 80)
    near = np.zeros_like(mask)
    near[y0:y1, x0:x1] = True
    k = 41
    board = near & ~cv2.dilate(mask.astype(np.uint8), np.ones((k, k), np.uint8)).astype(bool)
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


def features(png, true_mask_path=None):
    bgr = cv2.imread(str(png), cv2.IMREAD_COLOR)
    mask, _, _ = AV.segment(bgr, None)
    L, C, h, _, gains, n_hi = AV.skin_lch(bgr, mask)
    out = dict(L=L, a=C * math.cos(math.radians(h)), b=C * math.sin(math.radians(h)), C=C, h=h, n_hi=int(n_hi))
    rL, ra, rb, _ = reference_lab(bgr, mask)
    out.update(rL=rL, ra=ra, rb=rb)
    if true_mask_path is not None and Path(true_mask_path).exists():
        tm = np.load(true_mask_path)
        if tm.shape != mask.shape:
            tm = cv2.resize(tm.astype(np.uint8), (mask.shape[1], mask.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
        out["iou"] = float((mask & tm).sum() / max((mask | tm).sum(), 1))
    return out


def load(which):
    idx = json.loads((R / which / "index.json").read_text())["items"]
    rows = []
    for it in idx:
        f = features(R / which / f"{it['id']}.png", R / which / f"{it['id']}_mask.npy")
        rows.append({**it, **f})
    return rows


def fit(rows, keys=("L", "a", "b")):
    s = np.array([r["stage"] for r in rows])
    F = np.array([[r[k] for k in keys] for r in rows])
    coef = [np.polyfit(s, F[:, j], 3) for j in range(3)]
    res = F - np.column_stack([np.polyval(c, s) for c in coef])
    return dict(coef=[c.tolist() for c in coef], cov=np.cov(res.T).tolist(), n=len(rows),
                features=list(keys), stage_range=[float(s.min()), float(s.max())])


def fit_lolo(rows, keys):
    """Fit on all lights; the noise covariance from leave-one-light-out residuals (each light's residuals under the
    model fitted without it): the error under a light the model has not seen, estimated from training data alone."""
    model = fit(rows, keys)
    res = []
    for L in sorted({r["light"] for r in rows}):
        m = fit([r for r in rows if r["light"] != L], keys)
        for r in rows:
            if r["light"] == L:
                res.append([r[k] - np.polyval(np.array(c), r["stage"]) for k, c in zip(keys, m["coef"])])
    model["cov"] = np.cov(np.array(res).T).tolist()
    model["cov_from"] = "leave-one-light-out residuals"
    return model


def posterior(model, f):
    mu = np.column_stack([np.polyval(np.array(c), GRID) for c in model["coef"]])
    Si = np.linalg.inv(np.array(model["cov"]))
    d = np.array([f[k] for k in model["features"]]) - mu
    ll = -0.5 * np.einsum("ij,jk,ik->i", d, Si, d)
    p = np.exp(ll - ll.max())
    return p / p.sum()


def summarise(p):
    m = float((GRID * p).sum())
    sd = float(math.sqrt(max((GRID ** 2 * p).sum() - m ** 2, 0.0)))
    c = np.cumsum(p)
    return m, sd, float(np.interp(0.05, c, GRID)), float(np.interp(0.95, c, GRID))


def evaluate(models, rows):
    out = []
    for r in rows:
        e = dict(id=r["id"], light=r["light"], stage=r["stage"], iou=r.get("iou"))
        for name, model in models.items():
            m, sd, lo, hi = summarise(posterior(model, r))
            e[name] = dict(mean=m, sd=sd, lo=lo, hi=hi, cover=lo <= r["stage"] <= hi)
        _, _, _, pc = AV.ripeness_posterior(r["L"], r["C"], r["h"])          # the hand-set chart model
        pc = np.interp(GRID, np.linspace(1, 5, len(pc)), pc)
        mc, sdc, loc, hic = summarise(pc / pc.sum())
        e["chart"] = dict(mean=mc, sd=sdc, lo=loc, hi=hic, cover=loc <= r["stage"] <= hic)
        out.append(e)
    return out


def agg(ev, key):
    cov = float(np.mean([e[key]["cover"] for e in ev]))
    sd = float(np.mean([e[key]["sd"] for e in ev]))
    err = float(np.mean([abs(e[key]["mean"] - e["stage"]) for e in ev]))
    return dict(coverage_90=round(cov, 3), mean_sd=round(sd, 3), mean_abs_err=round(err, 3))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    sets = {w: load(w) for w in ("train", "trainrand", "test", "test2", "test3") if (R / w / "index.json").exists()}
    models = {"wb": fit(sets["train"], ("L", "a", "b")),          # the robot's highlight white balance
              "ref": fit(sets["train"], ("rL", "ra", "rb")),      # against the board (added after test 1)
              "ref_rand": fit_lolo(sets["trainrand"], ("rL", "ra", "rb"))}   # + random lights, LOLO noise (after test2)
    sets_eval = {w: r for w, r in sets.items() if w != "trainrand"}
    ev = {w: evaluate(models, rows) for w, rows in sets_eval.items()}
    names = ("wb", "ref", "ref_rand", "chart")
    res = dict(
        about="Ripeness from colour by analysis by synthesis (tools/colour_abs_fit.py). SIMULATION: Mitsuba 3 renders "
              "of the twin's colour model; train, test and test2 lights disjoint. 'ref' was introduced after test "
              "was evaluated; test2 (new lights, new stages) is its clean test. ref_rand (36 random training lights, noise from "
              "leave-one-light-out residuals) was introduced after test2 was evaluated; test3 (24 fresh random lights) "
              "is its clean test. Every attempt is reported.",
        commit=subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True).stdout.strip(),
        criteria=dict(coverage_min=0.85, mean_sd_max=0.6),
        results={w: {n: agg(e, n) for n in names} for w, e in ev.items()},
        by_light={w: {L: {n: agg([x for x in e if x["light"] == L], n) for n in names}
                      for L in sorted({x["light"] for x in e})} for w, e in ev.items() if w != "train"},
        segmentation_iou={w: dict(median=round(float(np.median([r["iou"] for r in rows])), 3),
                                  min=round(float(np.min([r["iou"] for r in rows])), 3)) for w, rows in sets.items()},
        features={w: [{k: r[k] for k in ("id", "stage", "light", "L", "a", "b", "rL", "ra", "rb", "n_hi")} for r in rows]
                  for w, rows in sets.items()},
        per_image={w: e for w, e in ev.items() if w != "train"})
    res["exit"] = {w: {n: dict(coverage=res["results"][w][n]["coverage_90"] >= 0.85,
                               sharpness=res["results"][w][n]["mean_sd"] < 0.6) for n in names}
                   for w in ("test", "test2", "test3") if w in res["results"]}
    (OUT / "model.json").write_text(json.dumps(models, indent=1))
    (OUT / "eval.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("results", "segmentation_iou", "exit")}, indent=1))


if __name__ == "__main__":
    main()
