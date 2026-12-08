"""Render half B (cut face up, scripts/tear_abs_mesh.py) on the board under randomised light (Mitsuba, render venv);
the same camera and conventions as colour_abs_render.py / coat_abs_render.py. Writes <id>.png and <id>_height.npy.

    ~/.virtualenvs/household-render/bin/python scripts/tear_abs_render.py --set train|test|testbig [--spp 64]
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
import colour_abs_render as CR  # noqa: E402

mi = CR.mi
OUT = ROOT / "renders" / "tear_abs"


def scene(ply, light, spp, res):
    name, T, I, pos, amb, Tamb = light
    W, H = res
    target = np.array([0.0, 0.0, CR.BOARD_TOP + 0.03])
    cam = target + 0.55 * np.array([-math.cos(math.radians(45)), 0.0, math.sin(math.radians(45))])
    to = mi.ScalarTransform4f
    return {"type": "scene",
            "integrator": {"type": "aov", "aovs": "si:shape_index,pos:position", "img": {"type": "path", "max_depth": 6}},
            "sensor": {"type": "perspective", "fov": 32.0,
                       "to_world": to().look_at(origin=cam.tolist(), target=target.tolist(), up=[0, 0, 1]),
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
            "sky": {"type": "constant", "radiance": {"type": "rgb", "value": (CR.kelvin_rgb(Tamb) * amb * 3.0).tolist()}},
            "half": {"type": "ply", "filename": str(ply), "face_normals": False,
                     "to_world": to().translate([0.0, 0.0, CR.BOARD_TOP]),
                     # diffuse: per-vertex colours cannot drive roughplastic (it needs the texture's mean)
                     "bsdf": {"type": "twosided", "bsdf": {"type": "diffuse",
                                                           "reflectance": {"type": "mesh_attribute",
                                                                           "name": "vertex_color"}}}}}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=("train", "test", "testbig", "testbig2"))
    ap.add_argument("--spp", type=int, default=64)
    ap.add_argument("--res", default="640x480")
    ap.add_argument("--one", default=None, help="render one PLY (with --light-seed, --out)")
    ap.add_argument("--light-seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    W, H = map(int, a.res.split("x"))
    if a.one:
        L = CR.random_lights(1, 300000 + a.light_seed)[0]
        img = np.array(mi.render(mi.load_dict(scene(a.one, L, a.spp, (W, H)))))
        CR.to_png(img[..., :3], a.out)
        np.save(str(a.out).replace(".png", "_height.npy"), CR.heights(img, a.light_seed).astype(np.float16))
        print(json.dumps(dict(out=a.out, light=L[0], kelvin=round(L[1]))))
        return
    J = json.loads((OUT / a.set / "jobs.json").read_text())
    seed_l = {"train": 71, "test": 73, "testbig": 79, "testbig2": 97}[a.set]
    L = CR.random_lights(len(J), seed_l)
    for j, light in zip(J, L):
        out = OUT / a.set / f"{j['id']}.png"
        img = np.array(mi.render(mi.load_dict(scene(j["mesh"], light, a.spp, (W, H)))))
        CR.to_png(img[..., :3], out)
        np.save(str(out).replace(".png", "_height.npy"), CR.heights(img, hash(j["id"]) % 100000).astype(np.float16))
        j["light"], j["kelvin"] = light[0], round(light[1])
        print(j["id"], j["torn"], light[0], flush=True)
    (OUT / a.set / "jobs.json").write_text(json.dumps(J, indent=1))


if __name__ == "__main__":
    main()
