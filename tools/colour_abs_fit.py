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


from food.avocado_colour import reference_lab  # noqa: E402  (shared with the robot)


def features(png, true_mask_path=None):
    bgr = cv2.imread(str(png), cv2.IMREAD_COLOR)
    mask, _, _ = AV.segment(bgr, None)
    L, C, h, _, gains, n_hi = AV.skin_lch(bgr, mask)
    out = dict(L=L, a=C * math.cos(math.radians(h)), b=C * math.sin(math.radians(h)), C=C, h=h, n_hi=int(n_hi))
    rL, ra, rb, _ = reference_lab(bgr, mask)
    out.update(rL=rL, ra=ra, rb=rb, mask_px=int(mask.sum()))
    hp = Path(str(png).replace(".png", "_height.npy"))
    if hp.exists():                               # RGB-D: the fruit segmented by height above the board
        from food.avocado_colour import depth_mask
        dm = depth_mask(np.load(hp).astype(np.float32))
        dL, da, db, _ = reference_lab(bgr, dm)
        out.update(dL=dL, da=da, db=db, dmask_px=int(dm.sum()))
        if true_mask_path is not None and Path(true_mask_path).exists():
            tm = np.load(true_mask_path)
            out["diou"] = float((dm & tm).sum() / max((dm | tm).sum(), 1))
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


GUARD_TOL = 0.30                               # the mask's area within +-30 % of the training median


def guarded(e, rows, model):
    g = model["guard"]
    area = {r["id"]: r["mask_px"] for r in rows}
    return [x for x in e if abs(area[x["id"]] / g["area_ref"] - 1) <= g["tol"]]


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
            if any(k not in r for k in model["features"]):
                continue
            m, sd, lo, hi = summarise(posterior(model, r))
            e[name] = dict(mean=m, sd=sd, lo=lo, hi=hi, cover=lo <= r["stage"] <= hi)
        _, _, _, pc = AV.ripeness_posterior(r["L"], r["C"], r["h"])          # the hand-set chart model
        pc = np.interp(GRID, np.linspace(1, 5, len(pc)), pc)
        mc, sdc, loc, hic = summarise(pc / pc.sum())
        e["chart"] = dict(mean=mc, sd=sdc, lo=loc, hi=hic, cover=loc <= r["stage"] <= hic)
        out.append(e)
    return out


def agg(ev, key):
    ev = [e for e in ev if key in e]
    if not ev:
        return None
    cov = float(np.mean([e[key]["cover"] for e in ev]))
    sd = float(np.mean([e[key]["sd"] for e in ev]))
    err = float(np.mean([abs(e[key]["mean"] - e["stage"]) for e in ev]))
    return dict(coverage_90=round(cov, 3), mean_sd=round(sd, 3), mean_abs_err=round(err, 3))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    sets = {w: load(w) for w in ("train", "trainrand", "test", "test2", "test3", "test4") if (R / w / "index.json").exists()}
    models = {"wb": fit(sets["train"], ("L", "a", "b")),          # the robot's highlight white balance
              "ref": fit(sets["train"], ("rL", "ra", "rb")),      # against the board (added after test 1)
              "ref_rand": fit_lolo(sets["trainrand"], ("rL", "ra", "rb"))}   # + random lights, LOLO noise (after test2)
    if all("dL" in r for r in sets["trainrand"]):     # + depth segmentation (after test3; clean test: test4)
        models["ref_depth"] = fit_lolo(sets["trainrand"], ("dL", "da", "db"))
    # segmentation guard, fixed on the TRAINING renders only (2026-12-07, before the guard was evaluated): the mask's
    # area must lie within GUARD_TOL of the median area of the robot's own segmentations of the training images
    areas = np.array([r["mask_px"] for r in sets["trainrand"]])
    models["ref_rand"]["guard"] = dict(area_ref=float(np.median(areas)), tol=GUARD_TOL,
                                       train_rejected=float(np.mean(np.abs(areas / np.median(areas) - 1) > GUARD_TOL)))
    sets_eval = {w: r for w, r in sets.items() if w != "trainrand"}
    ev = {w: evaluate(models, rows) for w, rows in sets_eval.items()}
    names = ("wb", "ref", "ref_rand", "chart") + (("ref_depth",) if "ref_depth" in models else ())
    res = dict(
        about="Ripeness from colour by analysis by synthesis (tools/colour_abs_fit.py). SIMULATION: Mitsuba 3 renders "
              "of the twin's colour model; train, test and test2 lights disjoint. 'ref' was introduced after test "
              "was evaluated; test2 (new lights, new stages) is its clean test. ref_rand (36 random training lights, noise from "
              "leave-one-light-out residuals) was introduced after test2 was evaluated; test3 (24 fresh random lights) "
              "is its clean test. ref_depth (the fruit segmented by height above the board from the RGB-D camera, with 2 mm "
              "depth noise) was introduced after test3; test4 (24 fresh random lights) is its clean test. Every attempt "
              "is reported.",
        commit=subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True).stdout.strip(),
        criteria=dict(coverage_min=0.85, mean_sd_max=0.6),
        results={w: {n: agg(e, n) for n in names} for w, e in ev.items()},
        by_light={w: {L: {n: agg([x for x in e if x["light"] == L], n) for n in names}
                      for L in sorted({x["light"] for x in e})} for w, e in ev.items() if w != "train"},
        segmentation_iou={w: dict(median=round(float(np.median([r["iou"] for r in rows])), 3),
                                  min=round(float(np.min([r["iou"] for r in rows])), 3),
                                  depth_median=(round(float(np.median([r["diou"] for r in rows])), 3)
                                                if all("diou" in r for r in rows) else None),
                                  depth_min=(round(float(np.min([r["diou"] for r in rows])), 3)
                                             if all("diou" in r for r in rows) else None))
                          for w, rows in sets.items()},
        features={w: [{k: r.get(k) for k in ("id", "stage", "light", "L", "a", "b", "rL", "ra", "rb", "dL", "da", "db",
                                              "n_hi", "mask_px", "dmask_px")} for r in rows]
                  for w, rows in sets.items()},
        per_image={w: e for w, e in ev.items() if w != "train"})
    res["guard"] = dict(models["ref_rand"]["guard"], **{
        w: dict(kept=len(guarded(ev[w], sets_eval[w], models["ref_rand"])), of=len(ev[w]),
                ref_rand=agg(guarded(ev[w], sets_eval[w], models["ref_rand"]), "ref_rand"),
                rejected_iou=[round(x["iou"], 2) for x in ev[w]
                              if x not in guarded(ev[w], sets_eval[w], models["ref_rand"])])
        for w in ("test", "test2", "test3", "test4") if w in ev})
    res["exit"] = {w: {n: dict(coverage=res["results"][w][n]["coverage_90"] >= 0.85,
                               sharpness=res["results"][w][n]["mean_sd"] < 0.6) for n in names
                       if res["results"][w][n] is not None}
                   for w in ("test", "test2", "test3", "test4") if w in res["results"]}
    (OUT / "model.json").write_text(json.dumps(models, indent=1))
    (OUT / "eval.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("results", "segmentation_iou", "guard", "exit")}, indent=1))


if __name__ == "__main__":
    main()
