"""Rendered expectations of the avocado's skin colour (SDT core plan, phase 3: analysis by synthesis, ripeness from
colour). CPU path tracing with Mitsuba 3 (llvm_ad_rgb), a renderer independent of Isaac Sim, which is the second
renderer for the held-out test (when the GPU is available).

Scene: the whole fruit (cram/meshes/avocado_4/whole/skin.stl, decimated) lying on its side on a cutting board on the
counter, a back wall, seen by a camera 0.55 m from the fruit looking down at 45 deg (the robot's head camera at the
counter, ILLUSTRATIVE geometry). Skin: rough dielectric-coated diffuse ('roughplastic'): diffuse albedo
food.avocado.skin_colour(stage) (the twin's colour model: ashton2006 L*/C* path, SOURCED; hue path and the 0.6 albedo
factor ILLUSTRATIVE), cuticle roughness 0.25 (ILLUSTRATIVE).

Lighting conditions are the nuisance the observation model must absorb: colour temperature, intensity (fixed camera
exposure), the light's position, and the share of ambient (sky) light; the camera auto-exposes. TRAIN and TEST conditions are disjoint.

    ~/.virtualenvs/household-render/bin/python scripts/colour_abs_render.py --set train|test [--spp 64] [--res 640x480]
        -> renders/colour_abs/<set>/<id>.png (+ <id>_mask.npy, the fruit's true pixels) and <set>/index.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import mitsuba as mi  # noqa: E402

mi.set_variant("llvm_ad_rgb")
from food.avocado import skin_colour  # noqa: E402

MESH = ROOT / "cram" / "meshes" / "avocado_4" / "whole" / "skin.stl"
OUT = ROOT / "renders" / "colour_abs"
BOARD_TOP = 0.92                           # counter 0.90 m + board 0.02 m
R_FRUIT = 0.0333                           # the mesh's half width (m): the fruit rests on its side


def kelvin_rgb(T):
    """Approximate linear-sRGB chromaticity of a black body at T kelvin, normalised to luminance 1 (Planck's law
    integrated against the CIE 1931 2-degree colour matching functions, Wyman et al. 2013 fits)."""
    lam = np.arange(380.0, 781.0, 5.0)

    def g(x, mu, s1, s2):
        return np.exp(-0.5 * ((x - mu) / np.where(x < mu, s1, s2)) ** 2)
    xb = 1.056 * g(lam, 599.8, 37.9, 31.0) + 0.362 * g(lam, 442.0, 16.0, 26.7) - 0.065 * g(lam, 501.1, 20.4, 26.2)
    yb = 0.821 * g(lam, 568.8, 46.9, 40.5) + 0.286 * g(lam, 530.9, 16.3, 31.1)
    zb = 1.217 * g(lam, 437.0, 11.8, 36.0) + 0.681 * g(lam, 459.0, 26.0, 13.8)
    lm = lam * 1e-9
    B = 1.0 / (lm ** 5 * (np.exp(1.4388e-2 / (lm * T)) - 1.0))
    X, Y, Z = (B * xb).sum(), (B * yb).sum(), (B * zb).sum()
    M = np.array([[3.2406, -1.5372, -0.4986], [-0.9689, 1.8758, 0.0415], [0.0557, -0.2040, 1.0570]])
    rgb = np.clip(M @ np.array([X, Y, Z]) / Y, 0, None)
    return rgb / (0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2])


def srgb_to_linear(c):
    c = np.asarray(c, float)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


# lighting conditions: (name, key-light colour temperature K, key intensity, key position (x, y, z), ambient share,
# ambient colour temperature K)
TRAIN = [
    ("warm_ceiling", 2700, 1.0, (0.0, 0.0, 2.2), 0.15, 2700),
    ("warm_ceiling_dim", 2700, 0.55, (0.3, -0.2, 2.2), 0.15, 2700),
    ("neutral_led", 4000, 1.0, (-0.2, 0.3, 2.1), 0.20, 4000),
    ("neutral_led_bright", 4000, 1.7, (0.1, 0.1, 2.3), 0.10, 4000),
    ("window_day", 6500, 1.2, (-1.2, 1.5, 1.6), 0.35, 8000),
    ("window_day_dim", 6500, 0.6, (-1.0, -1.4, 1.5), 0.40, 8000),
]
TEST = [
    ("halogen", 3200, 0.8, (0.5, 0.4, 2.0), 0.12, 3000),
    ("halogen_bright", 3200, 1.9, (-0.4, -0.1, 2.2), 0.12, 3000),
    ("overcast", 5500, 0.7, (-1.4, 0.2, 1.8), 0.50, 7000),
    ("mixed", 5000, 1.1, (0.8, -1.0, 1.7), 0.25, 3500),
]

# a second held-out set, defined after the first test (2026-12-07) to judge models introduced after seeing it
TEST2 = [
    ("evening_lamp", 2900, 0.7, (0.6, -0.6, 1.9), 0.20, 2900),
    ("noon_window", 6000, 1.5, (-1.5, -0.5, 1.7), 0.45, 9000),
    ("led_strip", 4500, 1.3, (0.2, 0.5, 1.6), 0.15, 4500),
    ("dusk", 4000, 0.45, (-0.8, 1.2, 1.6), 0.50, 9500),
]


def random_lights(n, seed):
    """Randomised lighting (domain randomisation, added 2026-12-07 after six fixed training lights proved too narrow):
    key colour temperature 2500-9000 K, intensity 0.4-2.0, key position on a hemisphere 1.5-2.4 m above the board,
    ambient share 0.1-0.5 with its own colour temperature 3000-10000 K."""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        az, r = rng.uniform(0, 2 * math.pi), rng.uniform(0.0, 1.6)
        out.append((f"rand{seed}_{i:02d}", float(rng.uniform(2500, 9000)), float(rng.uniform(0.4, 2.0)),
                    (r * math.cos(az), r * math.sin(az), float(rng.uniform(1.5, 2.4))), float(rng.uniform(0.1, 0.5)),
                    float(rng.uniform(3000, 10000))))
    return out


def scene(stage, light, spp, res):
    name, T, I, pos, amb, Tamb = light
    key = kelvin_rgb(T) * I * 150.0
    ambient = kelvin_rgb(Tamb) * amb * 3.0
    skin = srgb_to_linear(np.asarray(skin_colour(stage), float)).tolist()
    W, H = res
    cam_target = np.array([0.0, 0.0, BOARD_TOP + R_FRUIT])
    d = 0.55
    cam = cam_target + d * np.array([-math.cos(math.radians(45)), 0.0, math.sin(math.radians(45))])
    lp = np.array(pos)
    to = mi.ScalarTransform4f
    return {
        "type": "scene",
        "integrator": {"type": "aov", "aovs": "si:shape_index,pos:position", "img": {"type": "path", "max_depth": 6}},
        "sensor": {"type": "perspective", "fov": 32.0,
                   "to_world": to().look_at(origin=cam.tolist(), target=cam_target.tolist(), up=[0, 0, 1]),
                   "sampler": {"type": "independent", "sample_count": spp},
                   "film": {"type": "hdrfilm", "width": W, "height": H, "rfilter": {"type": "box"}}},
        "fruit": {"type": "ply" if MESH.suffix == ".ply" else "obj", "filename": str(MESH_OBJ),
                  "to_world": to().translate([0.0, 0.0, BOARD_TOP + R_FRUIT]).rotate([0, 0, 1], 15).rotate([1, 0, 0], 90),
                  "face_normals": False,
                  "bsdf": {"type": "twosided", "bsdf": {"type": "roughplastic", "distribution": "ggx", "alpha": 0.25,
                                                        "int_ior": 1.5,
                                                        "diffuse_reflectance": {"type": "rgb", "value": skin}}}},
        "board": {"type": "cube", "to_world": to().translate([0.02, 0.0, BOARD_TOP - 0.01]).scale([0.20, 0.14, 0.01]),
                  "bsdf": {"type": "diffuse", "reflectance": {"type": "rgb", "value": [0.42, 0.28, 0.16]}}},
        "counter": {"type": "rectangle", "to_world": to().translate([0.0, 0.0, BOARD_TOP - 0.02]).scale([1.2, 1.2, 1.0]),
                    "bsdf": {"type": "diffuse", "reflectance": {"type": "rgb", "value": [0.55, 0.53, 0.50]}}},
        "wall": {"type": "rectangle", "to_world": to().translate([0.6, 0.0, BOARD_TOP + 0.5]).rotate([0, 1, 0], -90).scale([1.2, 0.6, 1.0]),
                 "bsdf": {"type": "diffuse", "reflectance": {"type": "rgb", "value": [0.80, 0.80, 0.78]}}},
        "key": {"type": "rectangle",
                "to_world": to().look_at(origin=lp.tolist(), target=cam_target.tolist(), up=[0, 0, 1]).scale([0.25, 0.25, 1.0]),
                "emitter": {"type": "area", "radiance": {"type": "rgb", "value": key.tolist()}}},
        "sky": {"type": "constant", "radiance": {"type": "rgb", "value": ambient.tolist()}},
    }


MESH_OBJ = OUT / "_mesh" / "skin.obj"

# %% the renderer: Mitsuba (calibration) or Blender Cycles (the second renderer of the phase-3 exit test)
RENDERER = os.environ.get("AVOCADO_RENDERER", "mitsuba")
CYCLES_PY = Path.home() / ".virtualenvs" / "household-cycles" / "bin" / "python"


def set_dir(name):
    """Output directory name of a render set: Cycles renders never overwrite the Mitsuba set they mirror."""
    return f"{name}_cycles" if RENDERER == "cycles" else name


def _plain(x):
    if isinstance(x, dict):
        return {k: _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if hasattr(x, "matrix"):                              # mi.ScalarTransform4f -> 4x4 row-major
        return np.array(x.matrix, float).tolist()
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    return x


def render(d, seed=0):
    """(H, W, 7) float array: RGB, shape index, world position - from Mitsuba, or from Cycles with the same scene."""
    if RENDERER != "cycles":
        return np.array(mi.render(mi.load_dict(d)))
    import subprocess
    import tempfile
    with tempfile.TemporaryDirectory(prefix="cycles_") as tmp:
        js, out = Path(tmp) / "scene.json", Path(tmp) / "img.npy"
        js.write_text(json.dumps(dict(_plain(d), _seed=int(seed))))
        subprocess.run([str(CYCLES_PY), str(ROOT / "scripts" / "cycles_backend.py"), str(js), str(out)], check=True,
                       stdout=subprocess.DEVNULL)
        return np.load(out)


def ensure_mesh():
    """Mitsuba reads OBJ/PLY: convert the STL once (smooth normals)."""
    if MESH_OBJ.exists():
        return
    import trimesh
    m = trimesh.load(MESH)
    m.merge_vertices()
    trimesh.repair.fix_winding(m)
    trimesh.repair.fix_normals(m)
    MESH_OBJ.parent.mkdir(parents=True, exist_ok=True)
    m.export(MESH_OBJ)


def to_png(rgb_lin, path, exposure=None):
    """Camera with auto-exposure: the 99.5th percentile of luminance maps to 0.85 (a fixed exposure clipped the bright
    board's red channel and biased every reference-based colour estimate: found on the training set 2026-12-07);
    sRGB transfer, 8 bit."""
    from PIL import Image
    if exposure is None:
        lum = rgb_lin @ np.array([0.2126, 0.7152, 0.0722])
        exposure = 0.85 / max(float(np.percentile(lum, 99.5)), 1e-6)
    x = np.clip(rgb_lin * exposure, 0, 1)
    s = np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)
    Image.fromarray((s * 255 + 0.5).astype(np.uint8)).save(path)


DEPTH_SD = 0.002                           # RGB-D depth noise at 0.55 m (ILLUSTRATIVE, typical structured light)


def heights(img, seed):
    """The camera's height map above the board (from the position AOV; background = NaN) with Gaussian depth noise
    along the viewing direction (45 deg: height noise = depth noise x sin 45)."""
    z = img[..., 6].astype(np.float64)
    h = z - BOARD_TOP
    h[~np.isfinite(h) | (np.abs(img[..., 4:7]).sum(axis=2) == 0)] = np.nan
    rng = np.random.default_rng(seed)
    return h + rng.normal(0.0, DEPTH_SD * math.sin(math.radians(45)), h.shape)


def jobs(which, seed):
    rng = np.random.default_rng(seed)
    if which == "train":                       # a stage grid under every training condition
        return [dict(stage=float(s), light=L) for L in TRAIN for s in np.arange(1.0, 5.01, 0.25)]
    if which == "trainrand":                   # 36 random lights x a stage grid
        return [dict(stage=float(s), light=L) for L in random_lights(36, 11) for s in np.arange(1.0, 5.01, 0.5)]
    if which == "test3":                       # 24 fresh random lights, two random stages each
        return [dict(stage=float(rng.uniform(1.0, 5.0)), light=L) for L in random_lights(24, 23) for _ in range(2)]
    if which == "test4":                       # the clean test of the depth segmentation (defined 2026-12-07)
        return [dict(stage=float(rng.uniform(1.0, 5.0)), light=L) for L in random_lights(24, 47) for _ in range(2)]
    lights = TEST2 if which == "test2" else TEST
    return [dict(stage=float(rng.uniform(1.0, 5.0)), light=L) for L in lights for _ in range(12)]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=("train", "test", "test2", "trainrand", "test3", "test4"))
    ap.add_argument("--spp", type=int, default=64)
    ap.add_argument("--res", default="640x480")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--one", type=float, default=None, help="render one photo at this stage (colour in the loop)")
    ap.add_argument("--light-seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    if a.one is not None:                      # one photo for the robot: a random light from the training distribution
        W, H = map(int, a.res.split("x"))
        ensure_mesh()
        L = random_lights(1, 100000 + a.light_seed)[0]
        img = render(scene(a.one, L, a.spp, (W, H)), a.light_seed)
        to_png(img[..., :3], a.out)
        np.save(str(a.out).replace(".png", "_height.npy"), heights(img, a.light_seed).astype(np.float16))
        print(json.dumps(dict(out=a.out, stage=a.one, light=L[0], kelvin=round(L[1]), intensity=round(L[2], 2))))
        return
    W, H = map(int, a.res.split("x"))
    ensure_mesh()
    out = OUT / set_dir(a.set)
    out.mkdir(parents=True, exist_ok=True)
    J = jobs(a.set, a.seed + {"test2": 100, "test3": 300, "test4": 500}.get(a.set, 0))[: a.limit or None]
    index = []
    for i, j in enumerate(J):
        name = f"{a.set}_{i:03d}"
        img = render(scene(j["stage"], j["light"], a.spp, (W, H)), a.seed + i)
        rgb, si = img[..., :3], img[..., 3]
        np.save(out / f"{name}_height.npy", heights(img, a.seed + i).astype(np.float16))
        si = np.rint(si).astype(int)
        mask = si == si[H // 2, W // 2]           # the fruit sits at the image centre (the camera's target)
        to_png(rgb, out / f"{name}.png")
        np.save(out / f"{name}_mask.npy", mask)
        index.append(dict(id=name, stage=round(j["stage"], 3), light=j["light"][0], kelvin=j["light"][1],
                          intensity=j["light"][2], mask_px=int(mask.sum())))
        print(name, index[-1], flush=True)
    (out / "index.json").write_text(json.dumps(dict(about=__doc__.split("\n\n")[0], spp=a.spp, res=[W, H], items=index),
                                               indent=1))


if __name__ == "__main__":
    main()
