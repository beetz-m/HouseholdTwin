"""Path-traced stills of the avocado scene-graph template's configurations (food/avocado_sgt.py) on the twin's board
scene: each configuration's USD stage (assets/food/avocado_4/sgt/<key>.usda) is referenced as it is, pieces in their
resting layout turned cut face up for presentation (present_cut_faces_up), with the fidelity variant 'production' (the emulator's high-resolution states with OmniSurface
materials where the template has one: whole, halves, pitted half, seed) and the template's preview materials for the
rest (quarters, slices, peeled pieces). The collision hulls are guide prims and do not render.

Run (one GPU job at a time):
  OMNI_KIT_ACCEPT_EULA=YES ~/Documents/LabAutomationTwin/env_isaacsim/bin/python scripts/render_sgt_configs.py [--quick]
    [--only=name,...]
Writes renders/sgt/<name>.png and renders/sgt/index.json (name -> configuration key, fluents, fidelity per piece).
"""
import json
import math
import os
import sys

import numpy as np

os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
QUICK = "--quick" in sys.argv
ONLY = {x for a in sys.argv if a.startswith("--only=") for x in a.split("=", 1)[1].split(",")}
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SGT = os.path.join(ROOT, "assets/food/avocado_4/sgt")
OUT = os.path.join(ROOT, "renders/sgt")
LAB_TEX = os.path.expanduser("~/Documents/LabAutomationTwin/assets/materials/textures")
RES = (1280, 800) if QUICK else (1920, 1200)

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": True, "renderer": "PathTracing", "width": RES[0], "height": RES[1]})
import carb  # noqa: E402
import omni.replicator.core as rep  # noqa: E402
import omni.usd  # noqa: E402
from PIL import Image  # noqa: E402
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade  # noqa: E402

s = carb.settings.get_settings()
s.set("/rtx/rendermode", "PathTracing")
SPP, SUB = (8, 16) if QUICK else (16, 48)
s.set("/rtx/pathtracing/spp", SPP)
s.set("/rtx/pathtracing/totalSpp", SPP * SUB)
s.set("/rtx/pathtracing/maxBounces", 10)
s.set("/rtx/pathtracing/optixDenoiser/enabled", True)
omni.usd.get_context().new_stage()
app.update()
stage = omni.usd.get_context().get_stage()
UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
UsdGeom.SetStageMetersPerUnit(stage, 1.0)


def mat(path, mdl="OmniSurface", **kw):
    m = UsdShade.Material.Define(stage, path)
    sh = UsdShade.Shader.Define(stage, path + "/Shader")
    sh.SetSourceAsset(Sdf.AssetPath(f"{mdl}.mdl"), "mdl")
    sh.SetSourceAssetSubIdentifier(mdl, "mdl")
    o = sh.CreateOutput("out", Sdf.ValueTypeNames.Token)
    m.CreateSurfaceOutput("mdl").ConnectToSource(o)
    for k, v in kw.items():
        if isinstance(v, str):
            sh.CreateInput(k, Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(v))
        elif isinstance(v, tuple):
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


# the twin's board scene (scripts/render_process_states.py): quartz worktop, oak board, tiled wall, window light
quartz = mat("/World/Looks/Quartz", diffuse_reflection_color=(0.80, 0.80, 0.78), specular_reflection_roughness=0.18,
             specular_reflection_weight=0.6)
oak = mat("/World/Looks/Oak", diffuse_reflection_color_image=os.path.join(LAB_TEX, "oak_albedo.png"),
          specular_reflection_roughness=0.42, specular_reflection_weight=0.4)
wall = mat("/World/Looks/Tile", diffuse_reflection_color=(0.88, 0.88, 0.86), specular_reflection_roughness=0.12,
           specular_reflection_weight=0.7)
box("/World/Set/Worktop", (1.6, 0.9, 0.04), (0, 0.05, -0.02 - 0.022), quartz)
box("/World/Set/Board", (0.62, 0.38, 0.022), (0, 0, -0.011), oak)
box("/World/Set/Wall", (1.6, 0.02, 0.8), (0, 0.48, 0.38), wall)
dome = UsdLux.DomeLight.Define(stage, "/World/Light/Dome")
dome.CreateIntensityAttr(380)
dome.CreateColorAttr(Gf.Vec3f(0.92, 0.95, 1.0))
key = UsdLux.RectLight.Define(stage, "/World/Light/Window")
key.CreateWidthAttr(0.9)
key.CreateHeightAttr(0.7)
key.CreateIntensityAttr(9000)
key.CreateColorAttr(Gf.Vec3f(1.0, 0.96, 0.9))
kx = UsdGeom.Xformable(key)
kx.AddTranslateOp().Set(Gf.Vec3d(-0.9, -0.5, 0.75))
kx.AddRotateXYZOp().Set(Gf.Vec3f(55, 0, -58))
fill = UsdLux.SphereLight.Define(stage, "/World/Light/Fill")
fill.CreateRadiusAttr(0.15)
fill.CreateIntensityAttr(2500)
UsdGeom.Xformable(fill).AddTranslateOp().Set(Gf.Vec3d(0.7, -0.6, 0.5))

cam = UsdGeom.Camera.Define(stage, "/World/Cam")
cam.CreateHorizontalApertureAttr(36.0)
cam.CreateVerticalApertureAttr(36.0 * RES[1] / RES[0])
cam.CreateClippingRangeAttr(Gf.Vec2f(0.005, 50))
op = UsdGeom.Xformable(cam).AddTransformOp()
rp = rep.create.render_product(str(cam.GetPath()), RES)
rgb = rep.AnnotatorRegistry.get_annotator("rgb")
rgb.attach(rp)
bbc = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
os.makedirs(OUT, exist_ok=True)

# the configurations to show: name -> fluents it must hold and must not hold
CH = json.load(open(os.path.join(SGT, "changes.json")))
WANT = {
    "01_whole": (["Whole(Avocado)"], ["Scored(Avocado)", "PartlyScored(Avocado)", "Quartered(Avocado)"]),
    "02_scored": (["Scored(Avocado)"], ["Quartered(Avocado)", "PartlyQuartered(Avocado)"]),
    "03_halves_seed_in": (["Apart(HalfA,HalfB)", "SeedIn(HalfA)"], ["Sliced(HalfA)", "Sliced(HalfB)", "TornFlesh(HalfB)"]),
    "04_pitted_coat_left": (["SeedOut(HalfA)", "TestaIn(Cavity)"], ["Sliced(HalfA)", "Sliced(HalfB)", "TornFlesh(HalfB)"]),
    "05_quartered": (["Quartered(Avocado)"], ["Lifted(Q1)"]),
    "06_quarters_pitted": (["Lifted(Q4)", "SeedOut(Q4)"], ["Peeled(Q1)", "Peeled(Q2)", "Peeled(Q3)", "Peeled(Q4)"]),
    "07_quarters_peeled": (["Peeled(Q1)", "Peeled(Q2)", "Peeled(Q3)", "Peeled(Q4)"], []),
    "08_slices": (["Sliced(HalfA)", "Sliced(HalfB)"], ["Peeled(Slice1)", "TestaIn(Cavity)", "TornFlesh(HalfB)"]),
}


def pick(must, mustnot):
    for key, c in sorted(CH["configurations"].items(), key=lambda kv: len(kv[1]["fluents"])):
        f = set(c["fluents"])
        if all(m in f for m in must) and not any(m in f for m in mustnot):
            return key, c
    return None, None


def shot(name):
    bbc.Clear()
    r = bbc.ComputeWorldBound(stage.GetPrimAtPath("/World/Food")).ComputeAlignedRange()
    c, rad = np.array(r.GetMidpoint()), np.linalg.norm(np.array(r.GetSize())) / 2
    focal = 70.0
    d = 1.25 * rad / math.tan(math.atan(36.0 * RES[1] / RES[0] / 2 / focal))
    el, az = math.radians(48), math.radians(-90)
    eye = c + d * np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
    op.Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*c), Gf.Vec3d(0, 0, 1)).GetInverse())
    cam.GetFocalLengthAttr().Set(focal)
    for _ in range(4):
        app.update()
    rep.orchestrator.step(rt_subframes=SUB, delta_time=0.0)
    rep.orchestrator.step(rt_subframes=1, delta_time=0.0)
    Image.fromarray(np.asarray(rgb.get_data())[..., :3].astype(np.uint8)).save(os.path.join(OUT, name + ".png"))
    print("[render]", name, flush=True)


def rotation_between(a, b):
    """The rotation (column vectors) taking unit vector a onto b; a half-turn about a perpendicular axis when they
    are opposite (Gf.Rotation's axis is ambiguous there)."""
    v, c = np.cross(a, b), float(a @ b)
    if c < -0.999999:
        p = np.cross(a, [1.0, 0, 0]) if abs(a[0]) < 0.9 else np.cross(a, [0, 1.0, 0])
        p /= np.linalg.norm(p)
        return 2 * np.outer(p, p) - np.eye(3)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K / (1 + c)


def present_cut_faces_up(root):
    """Presentation pose (renders only; the template's stages keep the stable resting pose): every bonded group is
    turned about its own centre so that its skin faces down, i.e. its cut faces up and the seed in half_a's cavity
    visible, then set back on the board. The skin's direction is the vector from the group's centre to the centroid of
    its skin meshes. Groups = pieces sharing one transform (the template moves bonded pieces together)."""
    pieces = list(stage.GetPrimAtPath(str(root.GetPath()) + "/Pieces").GetChildren())
    if len(pieces) < 2:
        return
    groups = {}
    for pc in pieces:
        ops = UsdGeom.Xformable(pc).GetOrderedXformOps()
        if ops:
            M = ops[0].Get()
            groups.setdefault(tuple(round(v, 6) for row in M for v in row), []).append((pc, ops[0], M))

    def world_points(prim):
        pts = UsdGeom.Mesh(prim).GetPointsAttr().Get()
        X = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        return np.array([X.Transform(Gf.Vec3d(*p)) for p in pts[::25]])
    for members in groups.values():
        skin, allp = [], []
        for pc, _, _ in members:
            for m in Usd.PrimRange(pc):
                if m.IsA(UsdGeom.Mesh) and "/Visual/" in str(m.GetPath()):
                    P = world_points(m)
                    allp.append(P)
                    if str(m.GetPath()).endswith("_skin"):
                        skin.append(P)
        if not skin:                                     # a peeled piece or the seed: leave it as it lies
            continue
        c = np.vstack(allp).mean(0)
        v = np.vstack(skin).mean(0) - c
        if np.linalg.norm(v) < 1e-5:                     # the whole fruit: skin all round
            continue
        Rm = rotation_between(v / np.linalg.norm(v), np.array([0.0, 0.0, -1.0]))   # column-vector rotation
        cc = Gf.Vec3d(*map(float, c))
        Rt = Rm.T                                          # USD row vectors: p' = p R^T (Gf m[i][j] = x would
        Rg = Gf.Matrix4d(*[float(Rt[i, j]) if i < 3 and j < 3 else float(i == j)   # write into a temporary row)
                           for i in range(4) for j in range(4)])
        F = Gf.Matrix4d().SetTranslate(-cc) * Rg * Gf.Matrix4d().SetTranslate(cc)
        for pc, op_, M in members:
            op_.Set(M * F)
        bbc.Clear()
        rng = Gf.Range3d()
        for pc, _, _ in members:
            rng.UnionWith(bbc.ComputeWorldBound(pc).ComputeAlignedRange())
        lift = Gf.Matrix4d().SetTranslate(Gf.Vec3d(0, 0, -rng.GetMin()[2] + 0.0005))
        for pc, op_, _ in members:
            op_.Set(op_.Get() * lift)
        sk = np.vstack([world_points(m) for pc, _, _ in members for m in Usd.PrimRange(pc)
                        if m.IsA(UsdGeom.Mesh) and str(m.GetPath()).endswith("_skin") and "/Visual/" in str(m.GetPath())])
        al = np.vstack([world_points(m) for pc, _, _ in members for m in Usd.PrimRange(pc)
                        if m.IsA(UsdGeom.Mesh) and "/Visual/" in str(m.GetPath())])
        w = sk.mean(0) - al.mean(0)
        print(f"[pose] {[pc.GetName() for pc, _, _ in members]}: skin direction after {np.round(w / np.linalg.norm(w), 2)}",
              flush=True)


index = {}
for name, (must, mustnot) in WANT.items():
    if ONLY and name not in ONLY:
        continue
    key, c = pick(must, mustnot)
    if key is None:
        print("[skip] no configuration for", name, flush=True)
        continue
    p = UsdGeom.Xform.Define(stage, "/World/Food")
    p.GetPrim().GetReferences().AddReference(os.path.join(SGT, key + ".usda"))
    p.AddTranslateOp().Set(Gf.Vec3d(0, -0.02, 0))
    vs = p.GetPrim().GetVariantSets().GetVariantSet("fidelity")
    if vs and "production" in vs.GetVariantNames():
        vs.SetVariantSelection("production")
    for _ in range(4):
        app.update()
    present_cut_faces_up(p.GetPrim())
    for _ in range(10):
        app.update()
    shot(name)
    prod = [str(x.GetPath()).split("/")[-2] for x in Usd.PrimRange(p.GetPrim()) if x.GetName() == "Production"]
    index[name] = dict(configuration=key, fluents=c["fluents"], pieces=[q["name"] for q in c["pieces"]],
                       production_pieces=prod)
    stage.RemovePrim("/World/Food")
    for _ in range(6):
        app.update()
json.dump(index, open(os.path.join(OUT, "index.json"), "w"), indent=1)
app.close()
