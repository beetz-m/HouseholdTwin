"""Rendered expectations of the seed-coat look (SDT core plan, phase 3: S8 by analysis by synthesis instead of the
truth read k.remnant > 0.05). Mitsuba 3, CPU (llvm_ad_rgb), venv household-render.

Scene: the pitted half A (cram/meshes/avocado_4/half_a_pitted: skin, three flesh bands, endocarp, seed coat) lying cut
face up on the cutting board, seen by the same head camera as the colour renders (0.55 m, 45 deg down), aimed at the
cavity. Seed-coat remnant: random patches of the coat sheet covering a fraction r of its area (r = 0: the clean cavity,
the endocarp shows). Colours from the mesh manifest (coat: the fixed mean testa colour; flesh, endocarp: the USD
materials' diffuse colours; skin: skin_colour at the export stage), lighting randomised as in colour_abs_render.py.

    ~/.virtualenvs/household-render/bin/python scripts/coat_abs_render.py --set train|test [--spp 64]
        -> renders/coat_abs/<set>/<id>.png, <id>_height.npy, <id>_truth.npy (shape index), index.json
    ~/.virtualenvs/household-render/bin/python scripts/coat_abs_render.py --one R --light-seed N --out PNG
Status: SIMULATION.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import colour_abs_render as CR  # noqa: E402  (lights, camera conventions, auto-exposure)

mi = CR.mi
PIECE = ROOT / "cram" / "meshes" / "avocado_4"
OUT = ROOT / "renders" / "coat_abs"
PARTS = ("skin", "flesh_outer", "flesh_middle", "flesh_inner", "endocarp", "seed_coat")
TMP = OUT / "_mesh"


def manifest():
    m = json.loads((PIECE / "manifest.json").read_text())
    return {p["part"]: p for p in m["pieces"]["half_a_pitted"]["parts"]}, np.array(m["cut_normal"], float)


def up_transform(n):
    """Rotation taking the cut face's outward normal (-n: half A lies on +n) to +z."""
    a = -n / np.linalg.norm(n)
    z = np.array([0.0, 0.0, 1.0])
    v, c = np.cross(a, z), float(a @ z)
    if np.linalg.norm(v) < 1e-9:
        return np.eye(3)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx * (1 / (1 + c))


def prepare(r, seed):
    """OBJ files of the parts in the presentation pose (cut face up, resting on the board, cavity at the origin's x/y);
    the coat reduced to random patches covering a fraction r of its area."""
    import trimesh
    parts, n = manifest()
    R = up_transform(n)
    meshes = {}
    for p in PARTS:
        m = trimesh.load(PIECE / parts[p]["file"])
        m.vertices = m.vertices @ R.T
        meshes[p] = m
    zmin = min(m.vertices[:, 2].min() for m in meshes.values())
    cav = meshes["endocarp"].vertices.mean(axis=0)
    for m in meshes.values():
        m.vertices -= [cav[0], cav[1], zmin - CR.BOARD_TOP]
    coat = meshes["seed_coat"]
    rng = np.random.default_rng(seed)
    keep = np.zeros(len(coat.faces), bool)
    if r > 0:
        cen, area = coat.triangles_center, coat.area_faces
        total = area.sum()
        while area[keep].sum() < r * total:
            c = cen[rng.integers(len(cen))]
            rad = rng.uniform(0.003, 0.008)              # sheets 6-16 mm across
            keep |= np.linalg.norm(cen - c, axis=1) < rad
    TMP.mkdir(parents=True, exist_ok=True)
    files = {}
    for p, m in meshes.items():
        if p == "seed_coat":
            if not keep.any():
                continue
            m = m.submesh([np.nonzero(keep)[0]], append=True)
        f = TMP / f"{p}_{seed}.obj"
        m.export(f)
        files[p] = f
    true_r = float(coat.area_faces[keep].sum() / coat.area_faces.sum()) if r > 0 else 0.0
    return files, {p: parts[p]["rgb"] for p in PARTS}, true_r


VIEW_AZ = 0.0                                  # the camera's azimuth about the cavity (180: the half turned round)


def scene(files, rgb, light, spp, res):
    name, T, I, pos, amb, Tamb = light
    W, H = res
    target = np.array([0.0, 0.0, CR.BOARD_TOP + 0.03])
    az = math.radians(VIEW_AZ)
    cam = target + 0.55 * np.array([-math.cos(math.radians(45)) * math.cos(az), -math.cos(math.radians(45)) * math.sin(az),
                                    math.sin(math.radians(45))])
    to = mi.ScalarTransform4f
    d = {"type": "scene",
         "integrator": {"type": "aov", "aovs": "si:shape_index,pos:position", "img": {"type": "path", "max_depth": 6}},
         "sensor": {"type": "perspective", "fov": 32.0, "to_world": to().look_at(origin=cam.tolist(),
                                                                               target=target.tolist(), up=[0, 0, 1]),
                    "sampler": {"type": "independent", "sample_count": spp},
                    "film": {"type": "hdrfilm", "width": W, "height": H, "rfilter": {"type": "box"}}},
         "board": {"type": "cube", "to_world": to().translate([0.02, 0.0, CR.BOARD_TOP - 0.01]).scale([0.20, 0.14, 0.01]),
                   "bsdf": {"type": "diffuse", "reflectance": {"type": "rgb", "value": [0.42, 0.28, 0.16]}}},
         "counter": {"type": "rectangle",
                     "to_world": to().translate([0.0, 0.0, CR.BOARD_TOP - 0.02]).scale([1.2, 1.2, 1.0]),
                     "bsdf": {"type": "diffuse", "reflectance": {"type": "rgb", "value": [0.55, 0.53, 0.50]}}},
         "wall": {"type": "rectangle",
                  "to_world": to().translate([0.6, 0.0, CR.BOARD_TOP + 0.5]).rotate([0, 1, 0], -90).scale([1.2, 0.6, 1.0]),
                  "bsdf": {"type": "diffuse", "reflectance": {"type": "rgb", "value": [0.80, 0.80, 0.78]}}},
         "key": {"type": "rectangle", "to_world": to().look_at(origin=list(pos), target=target.tolist(),
                                                              up=[0, 0, 1]).scale([0.25, 0.25, 1.0]),
                 "emitter": {"type": "area", "radiance": {"type": "rgb", "value": (CR.kelvin_rgb(T) * I * 150.0).tolist()}}},
         "sky": {"type": "constant", "radiance": {"type": "rgb", "value": (CR.kelvin_rgb(Tamb) * amb * 3.0).tolist()}}}
    for p, f in files.items():
        col = CR.srgb_to_linear(np.asarray(rgb[p], float)).tolist()
        if p == "skin":
            b = {"type": "twosided", "bsdf": {"type": "roughplastic", "alpha": 0.25, "int_ior": 1.5,
                                              "diffuse_reflectance": {"type": "rgb", "value": col}}}
        elif p == "seed_coat":                                   # a thin papery sheet, slightly glossy
            b = {"type": "twosided", "bsdf": {"type": "roughplastic", "alpha": 0.4, "int_ior": 1.45,
                                              "diffuse_reflectance": {"type": "rgb", "value": col}}}
        else:                                                    # wet flesh: diffuse with a weak sheen
            b = {"type": "twosided", "bsdf": {"type": "roughplastic", "alpha": 0.15, "int_ior": 1.33,
                                              "diffuse_reflectance": {"type": "rgb", "value": col}}}
        d[f"z_{p}"] = {"type": "obj", "filename": str(f), "face_normals": False, "bsdf": b}
    return d


def render(r, light, seed, spp, res, out_png):
    files, rgb, true_r = prepare(r, seed)
    d = scene(files, rgb, light, spp, res)
    img = CR.render(d, seed)
    CR.to_png(img[..., :3], out_png)
    np.save(str(out_png).replace(".png", "_height.npy"), CR.heights(img, seed).astype(np.float16))
    names = [s.id() for s in mi.load_dict(d).shapes()] if CR.RENDERER != "cycles" else []
    si = np.rint(img[..., 3]).astype(int)
    for f in files.values():
        f.unlink()
    return true_r, si, names


def jobs(which):
    if which == "train":
        L = CR.random_lights(30, 61)
        rs = (0.0, 0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.4)
        return [dict(r=r, light=l) for l in L for r in rs]
    if which in ("testbig", "testbig_b"):        # the certification set; _b: the same cavities seen from the other side
        rng = np.random.default_rng(97)
        L = CR.random_lights(30, 89)
        return [dict(r=r, light=l) for l in L
                for r in (0.0, 0.0, float(rng.uniform(0.06, 0.4)), float(rng.uniform(0.06, 0.4)))]
    rng = np.random.default_rng(83)
    L = CR.random_lights(24, 79)
    return [dict(r=float(rng.choice([0.0, 0.0, 0.0, 0.01, 0.03, 0.05, 0.08, 0.15, 0.3])), light=l) for l in L for _ in range(2)]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=("train", "test", "testbig", "testbig_b"))
    ap.add_argument("--spp", type=int, default=64)
    ap.add_argument("--res", default="640x480")
    ap.add_argument("--one", type=float, default=None)
    ap.add_argument("--light-seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--view-az", type=float, default=0.0, help="--one: the camera's azimuth (180: the half turned)")
    a = ap.parse_args(argv)
    W, H = map(int, a.res.split("x"))
    if a.one is not None:
        global VIEW_AZ
        VIEW_AZ = a.view_az
        L = CR.random_lights(1, 200000 + a.light_seed)[0]
        true_r, _, _ = render(a.one, L, 200000 + a.light_seed, a.spp, (W, H), a.out)
        print(json.dumps(dict(out=a.out, r=a.one, true_r=true_r, light=L[0], kelvin=round(L[1]))))
        return
    if a.set == "testbig_b":
        VIEW_AZ = 180.0
    out = OUT / CR.set_dir(a.set)
    out.mkdir(parents=True, exist_ok=True)
    index = []
    for i, j in enumerate(jobs(a.set)[: a.limit or None]):
        name = f"{a.set}_{i:03d}"
        seed = {"train": 1, "test": 2, "testbig": 3, "testbig_b": 3}[a.set] * 100000 + i   # _b: the same patches
        true_r, si, names = render(j["r"], j["light"], seed, a.spp, (W, H), out / f"{name}.png")
        np.save(out / f"{name}_truth.npy", si.astype(np.int16))
        index.append(dict(id=name, r=true_r, light=j["light"][0], kelvin=round(j["light"][1]), shapes=names))
        print(name, index[-1]["r"], index[-1]["light"], flush=True)
    (out / "index.json").write_text(json.dumps(dict(about=__doc__.split("\n\n")[0], spp=a.spp, items=index), indent=1))


if __name__ == "__main__":
    main()
