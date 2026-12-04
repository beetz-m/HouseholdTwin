"""Size from a known reference on path-traced images (Isaac Sim): the fruit (avocado_4's production asset, scaled by
a random factor 0.8-1.2 so the true diameter varies and is known) lies on its side on the counter scene's board
(0.32 x 0.48 m, cram/scene_templates.py CT1) and is seen by random cameras (0.6-1.2 m, elevation 35-70 deg, field of
view 60-90 deg). The fruit is segmented from the RGB image by the twin's photo code (food/avocado_vision.py segment,
seeded with the fruit's projected bounding box), its diameter estimated by food/scale_reference.py:
  B  intrinsics known (from the render camera), board corners (projected, plus CORNER_SD noise: corner detection is
     not part of the test)
  C  no intrinsics: the focal length from the board's homography
  A  intrinsics + depth (the render's depth at the fruit's centroid)
and compared with the truth; the same with the renderer's exact instance mask isolates the segmentation error.
Writes test_reports/scale_reference_render.json and renders/scale_eval/view_<i>.png.

  OMNI_KIT_ACCEPT_EULA=YES ~/Documents/LabAutomationTwin/env_isaacsim/bin/python scripts/render_scale_eval.py [N]
"""
import json
import math
import os
import sys

import numpy as np

os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
N = int(next((a for a in sys.argv[1:] if a.isdigit()), "30"))
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
W, H = 1280, 720
OUT = os.path.join(ROOT, "renders/scale_eval")
LAB_TEX = os.path.expanduser("~/Documents/LabAutomationTwin/assets/materials/textures")

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": True, "renderer": "PathTracing", "width": W, "height": H})
import carb  # noqa: E402
import omni.replicator.core as rep  # noqa: E402
import omni.usd  # noqa: E402
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade  # noqa: E402

from food import scale_reference as SR  # noqa: E402
from food.avocado_vision import segment  # noqa: E402

s = carb.settings.get_settings()
s.set("/rtx/rendermode", "PathTracing")
s.set("/rtx/pathtracing/spp", 8)
s.set("/rtx/pathtracing/totalSpp", 8 * 16)
s.set("/rtx/pathtracing/optixDenoiser/enabled", True)
omni.usd.get_context().new_stage()
app.update()
stage = omni.usd.get_context().get_stage()
UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
UsdGeom.SetStageMetersPerUnit(stage, 1.0)


def mat(path, **kw):
    m = UsdShade.Material.Define(stage, path)
    sh = UsdShade.Shader.Define(stage, path + "/Shader")
    sh.SetSourceAsset(Sdf.AssetPath("OmniSurface.mdl"), "mdl")
    sh.SetSourceAssetSubIdentifier("OmniSurface", "mdl")
    m.CreateSurfaceOutput("mdl").ConnectToSource(sh.CreateOutput("out", Sdf.ValueTypeNames.Token))
    for k, v in kw.items():
        if isinstance(v, tuple):
            sh.CreateInput(k, Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*v))
        else:
            sh.CreateInput(k, Sdf.ValueTypeNames.Float).Set(float(v))
    return m


def box(path, size, pos, material):
    c = UsdGeom.Cube.Define(stage, path)
    c.CreateSizeAttr(1.0)
    x = UsdGeom.Xformable(c)
    x.AddTranslateOp().Set(Gf.Vec3d(*pos))
    x.AddScaleOp().Set(Gf.Vec3f(*size))
    UsdShade.MaterialBindingAPI.Apply(c.GetPrim()).Bind(material)


BOARD = SR.REFERENCES["cutting_board"][1]                 # (0.32, 0.48): x across the view's depth, y across
box("/World/Set/Worktop", (1.6, 1.2, 0.04), (0, 0, -0.02 - 0.02), mat("/World/Looks/Q", diffuse_reflection_color=(0.78, 0.78, 0.76),
                                                                    specular_reflection_roughness=0.2))
box("/World/Set/Board", (BOARD[0], BOARD[1], 0.02), (0, 0, -0.01), mat("/World/Looks/Oak", diffuse_reflection_color=(0.62, 0.45, 0.28),
                                                                       specular_reflection_roughness=0.45))
dome = UsdLux.DomeLight.Define(stage, "/World/Light/Dome")
dome.CreateIntensityAttr(500)
key = UsdLux.RectLight.Define(stage, "/World/Light/Key")
key.CreateWidthAttr(0.9)
key.CreateHeightAttr(0.7)
key.CreateIntensityAttr(8000)
kx = UsdGeom.Xformable(key)
kx.AddTranslateOp().Set(Gf.Vec3d(-0.8, -0.4, 0.9))
kx.AddRotateXYZOp().Set(Gf.Vec3f(50, 0, -60))

fruit = UsdGeom.Xform.Define(stage, "/World/Fruit")
fruit.GetPrim().GetReferences().AddReference(os.path.join(ROOT, "assets/food/avocado_4/whole.usdc"))
fop = fruit.AddTransformOp()
inst = json.load(open(os.path.join(ROOT, "assets/food/avocado_4/instance.json")))
D4 = float(inst["hidden_params"]["diameter_D"]) * 1e-3

cam = UsdGeom.Camera.Define(stage, "/World/Cam")
cam.CreateHorizontalApertureAttr(36.0)
cam.CreateVerticalApertureAttr(36.0 * H / W)
cam.CreateClippingRangeAttr(Gf.Vec2f(0.01, 20))
cop = UsdGeom.Xformable(cam).AddTransformOp()
rp = rep.create.render_product(str(cam.GetPath()), (W, H))
rgb = rep.AnnotatorRegistry.get_annotator("rgb")
depth = rep.AnnotatorRegistry.get_annotator("distance_to_image_plane")
seg = rep.AnnotatorRegistry.get_annotator("instance_segmentation_fast")
for a in (rgb, depth, seg):
    a.attach(rp)
os.makedirs(OUT, exist_ok=True)
bbc = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])


def world_bound(prim):
    bbc.Clear()
    return bbc.ComputeWorldBound(prim).ComputeAlignedRange()


SEED = int(os.environ.get("SCALE_EVAL_SEED", "11"))
rng = np.random.default_rng(SEED)
rows = []
for i in range(N):
    sc = float(rng.uniform(0.8, 1.2))
    psi = float(rng.uniform(0, 360))
    # lying on the side: the asset's long axis z -> x, yaw psi, scaled, then on the board
    M = Gf.Matrix4d().SetScale(Gf.Vec3d(sc, sc, sc)) * Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(0, 1, 0), 90)) * \
        Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(0, 0, 1), psi))
    fop.Set(M)
    r = world_bound(fruit.GetPrim())
    off = Gf.Vec3d(rng.uniform(-0.06, 0.06) - r.GetMidpoint()[0], rng.uniform(-0.1, 0.1) - r.GetMidpoint()[1], -r.GetMin()[2])
    fop.Set(M * Gf.Matrix4d().SetTranslate(off))
    D_true = D4 * sc
    d, el, az = rng.uniform(0.6, 1.2), math.radians(rng.uniform(35, 70)), math.radians(rng.uniform(-25, 25))
    C = np.array([-d * math.cos(el) * math.cos(az), -d * math.cos(el) * math.sin(az), d * math.sin(el)])
    tgt = rng.normal(0, 0.02, 3)
    cop.Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*C), Gf.Vec3d(*tgt), Gf.Vec3d(0, 0, 1)).GetInverse())
    hfov = math.radians(rng.uniform(60, 90))
    focal_mm = 18.0 / math.tan(hfov / 2)
    cam.GetFocalLengthAttr().Set(focal_mm)
    f_px = focal_mm / 36.0 * W
    K = np.array([[f_px, 0, W / 2], [0, f_px, H / 2], [0, 0, 1.0]])
    for _ in range(4):
        app.update()
    rep.orchestrator.step(rt_subframes=16, delta_time=0.0)
    rep.orchestrator.step(rt_subframes=1, delta_time=0.0)
    img = np.asarray(rgb.get_data())[..., :3].astype(np.uint8)
    dep = np.asarray(depth.get_data())
    sg = seg.get_data()
    ids = np.asarray(sg["data"])
    info = sg.get("info", {}).get("idToLabels", {})
    fid = [int(k) for k, v in info.items() if "/World/Fruit" in str(v)]
    true_mask = np.isin(ids, fid) if fid else None
    from PIL import Image
    Image.fromarray(img).save(os.path.join(OUT, f"view_{i:02d}.png"))
    # projections: board corners (world z = 0 plane) and the fruit's bounding box (to seed the segmentation)
    Rw = np.array(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*C), Gf.Vec3d(*tgt), Gf.Vec3d(0, 0, 1)).ExtractRotationMatrix())
    # USD look-at view matrix (row vectors): camera looks down -z with y up; to OpenCV: x right, y down, z forward
    def proj(Pw):
        V = np.asarray(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*C), Gf.Vec3d(*tgt), Gf.Vec3d(0, 0, 1)))
        X = np.c_[Pw, np.ones(len(Pw))] @ V                 # row vectors: world -> camera (USD: -z forward)
        x, y, z = X[:, 0], -X[:, 1], -X[:, 2]
        return np.c_[f_px * x / z + W / 2, f_px * y / z + H / 2], z
    corners, _ = proj(np.c_[SR.board_corners(BOARD), np.zeros(4)])
    r = world_bound(fruit.GetPrim())
    lo, hi = np.array(r.GetMin()), np.array(r.GetMax())
    bb = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    uvb, _ = proj(bb)
    x0, y0 = np.clip(uvb.min(0) - 6, 0, [W - 1, H - 1]).astype(int)
    x1, y1 = np.clip(uvb.max(0) + 6, 0, [W - 1, H - 1]).astype(int)
    row = dict(view=i, D_true_mm=D_true * 1e3, scale=sc, distance=d, elevation=math.degrees(el), f_px=f_px)
    try:
        bgr = img[..., ::-1].copy()
        mask, _, _ = segment(bgr, (int(x0), int(y0), int(x1 - x0), int(y1 - y0)))
        pad = 40                                          # the board-aware segmentation, in a looser box
        roi = (max(0, int(x0) - pad), max(0, int(y0) - pad), int(min(W, x1 + pad) - max(0, x0 - pad)),
               int(min(H, y1 + pad) - max(0, y0 - pad)))
        masks = {"segmented": mask.astype(bool), "board": SR.segment_on_board(bgr, roi)}
        if true_mask is not None and true_mask.any():
            masks["exact"] = true_mask
        for mname, mk in masks.items():
            w_px = SR.min_caliper_width(mk)
            ys, xs = np.nonzero(mk)
            cen = (float(xs.mean()), float(ys.mean()))
            zc = float(dep[int(round(cen[1])), int(round(cen[0]))])
            edge = [float(np.linalg.norm(corners[3] - corners[0])), float(np.linalg.norm(corners[2] - corners[1]))]
            for case in "ABCD":
                e = SR.estimate(case, width_px=w_px, centroid_uv=cen, corners_uv=corners, K=K, image_size=(W, H),
                                depth_m=zc, edge_px=edge, rng=np.random.default_rng(i), n=150,
                                width_sd=None if mname == "exact" else SR.WIDTH_SD_SEGMENTED)
                row[f"{mname}_{case}"] = dict(D_mm=e.D_mm, sd_mm=e.sd_mm, f_px=e.f_px)
            row[f"{mname}_iou"] = float((mk & true_mask).sum() / max((mk | true_mask).sum(), 1)) if true_mask is not None else None
        if true_mask is not None:
            np.save(os.path.join(OUT, f"truemask_{i:02d}.npy"), true_mask)
    except Exception as ex:  # noqa: BLE001 - a failed view is a result
        row["error"] = f"{type(ex).__name__}: {ex}"
    rows.append(row)
    print(f"[view {i}] D {D_true * 1e3:.1f} mm " + " ".join(
        f"{k}={v['D_mm']:.1f}" for k, v in row.items() if isinstance(v, dict) and k.startswith("segmented")), flush=True)

summary = {}
for mname in ("segmented", "board", "exact"):
    for case in "ABCD":
        k = f"{mname}_{case}"
        ok = [r for r in rows if k in r]
        if not ok:
            continue
        err = np.array([r[k]["D_mm"] - r["D_true_mm"] for r in ok])
        sd = np.array([r[k]["sd_mm"] for r in ok])
        summary[k] = dict(n=len(ok), bias_mm=float(err.mean()), rmse_mm=float(np.sqrt((err ** 2).mean())),
                          stated_sd_mm=float(sd.mean()), coverage90=float(np.mean(np.abs(err) <= 1.645 * sd)))
ious = [r["segmented_iou"] for r in rows if r.get("segmented_iou") is not None]
ious_b = [r["board_iou"] for r in rows if r.get("board_iou") is not None]
out = dict(views=len(rows), failed=sum(1 for r in rows if "error" in r), mean_iou=float(np.mean(ious)) if ious else None,
           mean_iou_board=float(np.mean(ious_b)) if ious_b else None,
           summary=summary, rows=rows)
out["seed"] = SEED
json.dump(out, open(os.path.join(ROOT, f"test_reports/scale_reference_render{'' if SEED == 11 else '_' + str(SEED)}.json"), "w"),
          indent=1, default=float)
for k, v in summary.items():
    print(f"{k}: n {v['n']} bias {v['bias_mm']:+.2f} RMSE {v['rmse_mm']:.2f} stated sd {v['stated_sd_mm']:.2f} "
          f"cov90 {v['coverage90']:.2f}")
print("mean IoU: photo segmentation", out["mean_iou"], "board-aware", out["mean_iou_board"], "failed:", out["failed"])
app.close()
