"""Evaluate food/scale_reference.py on synthetic views where the truth is known: register-drawn fruits (food/avocado.py)
lying on their side on the counter scene's board, seen by random cameras; the image is an exact pinhole projection of
the fruit's surface mesh (a silhouette mask) and of the board's corners. The fruit's width and centroid are measured by
the twin's own silhouette code (food/avocado_vision.py shape), so the test covers the measurement path, not just the
geometry; segmentation errors of real images are NOT covered (they come on top: the Isaac render check).

Per case (A intrinsics + depth, B intrinsics + board, C board only, D reference length only): bias, RMSE, the share of
90 % intervals that contain the truth (calibration of the stated uncertainty), and the posterior after combining with
the register's prior on D (normal 66 +- 3.5 mm, TYPICAL): does the image tell the robot more than the prior?
Writes test_reports/scale_reference.json.

    ~/Documents/LabAutomationTwin/env_cad/bin/python -I scripts/eval_scale_reference.py [N]
"""
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from food import params as PR  # noqa: E402
from food import scale_reference as SR  # noqa: E402
from food.avocado import Avocado  # noqa: E402
from food.avocado_vision import shape  # noqa: E402

W, H = 1280, 720
PRIOR = PR.AVOCADO["diameter_D"][1]                      # ("normal", mean, sd, lo, hi)


def look_at(C, target):
    z = target - C
    z /= np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return np.stack([x, y, z])                             # rows: camera axes in the world (x right, y down, z fwd)


def project(P, R, C, K):
    Xc = (P - C) @ R.T
    uv = Xc[:, :2] / Xc[:, 2:3] * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]]
    return uv, Xc[:, 2]


def scene(i, rng):
    avo = Avocado(seed=2000 + i)
    m = avo.surf(avo.mer)
    V, F = np.asarray(m.vertices, float), np.asarray(m.faces)
    # truth: the equatorial diameter of the mesh (mean of the widest extents across the long axis, 18 directions)
    zc = V[:, 2]
    band = np.abs(zc - zc[np.argmax(np.hypot(V[:, 0], V[:, 1]))]) < 0.004
    ang = np.linspace(0, np.pi, 18, endpoint=False)
    D_true = float(np.mean([np.ptp(V[band, 0] * math.cos(a) + V[band, 1] * math.sin(a)) for a in ang]))
    # lie on the side: long axis (z) -> horizontal at yaw psi, lowest point on the board, somewhere in its cutting area
    psi = rng.uniform(0, 2 * np.pi)
    Rl = np.array([[0, 0, 1.0], [0, 1, 0], [-1, 0, 0]])     # z -> x
    Ry = np.array([[math.cos(psi), -math.sin(psi), 0], [math.sin(psi), math.cos(psi), 0], [0, 0, 1]])
    P = V @ Rl.T @ Ry.T
    P += [rng.uniform(-0.08, 0.08), rng.uniform(-0.10, 0.10), -P[:, 2].min()]
    # camera in front of the board, looking at it from above
    d, el, az = rng.uniform(0.6, 1.2), math.radians(rng.uniform(35, 70)), math.radians(rng.uniform(-25, 25))
    C = np.array([-d * math.cos(el) * math.cos(az), -d * math.cos(el) * math.sin(az), d * math.sin(el)])
    R = look_at(C, np.array([0.0, 0.0, 0.0]) + rng.normal(0, 0.02, 3))
    hfov = math.radians(rng.uniform(60, 90))
    f = (W / 2) / math.tan(hfov / 2)
    K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1.0]])
    uv, z = project(P, R, C, K)
    mask = np.zeros((H, W), np.uint8)
    cv2.fillPoly(mask, [np.round(uv[t]).astype(np.int32) for t in np.asarray(F)], 1)
    if mask.sum() < 200 or mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any():
        return None
    sh = shape(mask.astype(bool))
    ys, xs = np.nonzero(mask)
    centroid = (float(xs.mean()), float(ys.mean()))
    # depth sensor: the fruit's visible surface = the vertices nearest the camera along each pixel (approx: the
    # front half by the normal's sign); median depth of those
    # depth sensor: the surface depth on the ray through the silhouette's centroid (the nearest mesh vertex that
    # projects within 3 px of it)
    near = np.linalg.norm(uv - centroid, axis=1) < 3.0
    depth = float(z[near].min()) if near.any() else float(np.median(z))
    b = SR.board_corners(SR.REFERENCES["cutting_board"][1])
    cuv, _ = project(np.column_stack([b, np.zeros(4)]), R, C, K)
    # the board's edges across the view: corners 0-3 and 1-2 lie along y (the 0.48 m side)
    edge = [float(np.linalg.norm(cuv[3] - cuv[0])), float(np.linalg.norm(cuv[2] - cuv[1]))]
    return dict(D_true=D_true, width_px=SR.min_caliper_width(mask), width_major_px=float(sh["max_width_px"]), centroid=centroid, K=K, depth=depth,
                corners=cuv, edge=edge, d=d, el=math.degrees(el), f=f)


def main(N=300):
    rng = np.random.default_rng(7)
    res = {c: dict(err=[], z=[], post_err=[], post_in=[], sd=[]) for c in "ABCD"}
    prior_err, n = [], 0
    for i in range(N):
        sc = scene(i, rng)
        if sc is None:
            continue
        n += 1
        Dt = sc["D_true"] * 1e3
        prior_err.append(PRIOR[1] - Dt)
        for c in "ABCD":
            try:
                e = SR.estimate(c, width_px=sc["width_px"], centroid_uv=sc["centroid"], corners_uv=sc["corners"],
                                K=sc["K"], image_size=(W, H), depth_m=sc["depth"], edge_px=sc["edge"],
                                rng=np.random.default_rng(i), n=120)
            except ValueError:
                continue
            r = res[c]
            r["err"].append(e.D_mm - Dt)
            r["sd"].append(e.sd_mm)
            r["z"].append((e.D_mm - Dt) / max(e.sd_mm, 1e-6))
            # combine with the register prior (both normal)
            w1, w2 = 1 / PRIOR[2] ** 2, 1 / e.sd_mm ** 2
            m = (PRIOR[1] * w1 + e.D_mm * w2) / (w1 + w2)
            s = math.sqrt(1 / (w1 + w2))
            r["post_err"].append(m - Dt)
            r["post_in"].append(abs(m - Dt) <= 1.645 * s)
    out = dict(views=n, truth="mesh equatorial diameter (food/avocado.py surface, register draws seeds 2000+)",
               prior=dict(mean_mm=PRIOR[1], sd_mm=PRIOR[2], rmse_mm=float(np.sqrt(np.mean(np.square(prior_err))))),
               noise=dict(corner_px=SR.CORNER_SD, width_px=SR.WIDTH_SD, depth_m=SR.DEPTH_SD,
                          depth_ratio=SR.DEPTH_RATIO_SD), cases={})
    for c, r in res.items():
        e = np.asarray(r["err"])
        out["cases"][c] = dict(n=len(e), bias_mm=float(e.mean()), rmse_mm=float(np.sqrt(np.mean(e ** 2))),
                               stated_sd_mm=float(np.mean(r["sd"])),
                               coverage90=float(np.mean(np.abs(np.asarray(r["z"])) <= 1.645)),
                               posterior_rmse_mm=float(np.sqrt(np.mean(np.square(r["post_err"])))),
                               posterior_coverage90=float(np.mean(r["post_in"])))
    (ROOT / "test_reports/scale_reference.json").write_text(json.dumps(out, indent=1))
    print(f"{n} views; prior RMSE {out['prior']['rmse_mm']:.2f} mm (sd {PRIOR[2]} mm)")
    for c, r in out["cases"].items():
        print(f"  {c}: n {r['n']}  bias {r['bias_mm']:+.2f} mm  RMSE {r['rmse_mm']:.2f}  stated sd {r['stated_sd_mm']:.2f}"
              f"  90% coverage {r['coverage90']:.2f}  | with prior: RMSE {r['posterior_rmse_mm']:.2f}, "
              f"coverage {r['posterior_coverage90']:.2f}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 300)
