"""Half B with the twist law's torn chunks carved out, as a vertex-coloured mesh (SDT core plan, phase 3: the tear as an
observational atom instead of the truth read flesh_on_seed_visible = bool(chunks)).

The twist law (food/avocado_process.twist_apart) draws 1-3 chunks per tear, each an ellipsoid (radii 4-10, 4-10,
2-5 mm) at (psi, lat) on the seed: flesh torn out of half B that stays on the seed. Here (ILLUSTRATIVE mapping): psi
spans half B's hemisphere around the fruit's long axis (z), lat is the elevation from the equator; the chunk sits on
the seed surface along that direction, its short radius radial; half B's flesh and endocarp voxels inside it are
removed. Clean halves go through the same voxel pipeline (no detector may learn 'voxel mesh vs STL mesh').

Mesh: marching cubes over half B's 1 mm label grid (food/avocado_sgt.label_grid), vertex colours from the nearest
voxel's tissue (the export manifest's colours), turned cut face up (+n1 -> +z) and resting on the origin plane.

    ~/.virtualenvs/cramera-assist/bin/python scripts/tear_abs_mesh.py --set train|test|testbig
        -> renders/tear_abs/_mesh/<set>_<i>.ply and renders/tear_abs/<set>/jobs.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "renders" / "tear_abs"


def chunks_from_law(rng):
    n = int(rng.integers(1, 4))
    return [dict(psi_deg=float(rng.uniform(0, 360)), lat_deg=float(rng.uniform(-50, 50)),
                 radii_mm=[float(rng.uniform(4, 10)), float(rng.uniform(4, 10)), float(rng.uniform(2, 5))])
            for _ in range(n)]


def carve(G, inst, chunks):
    from food import avocado_sgt as T
    half = T.region_mask(G, inst, dict(side="b"))
    P = G["P"]
    seed = (G["group"] == "seed_core") | (G["group"] == "testa")
    c = P[seed].mean(axis=0)
    n1 = np.asarray(inst.n1, float)
    b0 = -n1 / np.linalg.norm(n1)                      # half B's side
    z = np.array([0.0, 0.0, 1.0])
    t = np.cross(z, b0)
    removed = np.zeros(len(P), bool)
    for ch in chunks:
        az = math.radians(ch["psi_deg"] / 360.0 * 180.0 - 90.0)   # within half B's hemisphere
        lat = math.radians(ch["lat_deg"])
        horiz = math.cos(az) * b0 + math.sin(az) * t
        u = math.cos(lat) * horiz + math.sin(lat) * z
        d = P[seed] - c
        ang = (d @ u) / np.maximum(np.linalg.norm(d, axis=1), 1e-9)
        cone = ang > math.cos(math.radians(12))
        ps = c + u * float((d[cone] @ u).max()) if cone.any() else c
        r1, r2, r3 = (np.array(ch["radii_mm"]) * 1e-3)
        e1 = np.cross(u, z if abs(u @ z) < 0.9 else b0)
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(u, e1)
        cen = ps + u * r3 * 0.8
        q = P - cen
        inside = (q @ u / r3) ** 2 + (q @ e1 / r1) ** 2 + (q @ e2 / r2) ** 2 <= 1.0
        removed |= inside & half & np.isin(G["group"], ["flesh", "endocarp"])
    return half & ~removed, int(removed.sum())


def mesh_of(G, inst, mask):
    """Marching cubes over the voxel mask; vertex colours by the nearest voxel's tissue; cut face up."""
    from skimage import measure
    from scipy.spatial import cKDTree
    P, h = G["P"], G["h"]
    lo = P.min(axis=0) - 2 * h
    idx = np.rint((P - lo) / h).astype(int)
    shape = idx.max(axis=0) + 3
    vol = np.zeros(shape, np.float32)
    vol[tuple(idx[mask].T)] = 1.0
    from scipy.ndimage import gaussian_filter
    vol = gaussian_filter(vol, 0.7)
    verts, faces, _, _ = measure.marching_cubes(vol, 0.5)
    verts = verts * h + lo
    man = json.loads((ROOT / "cram" / "meshes" / "avocado_4" / "manifest.json").read_text())
    cols = {p["part"]: p["rgb"] for p in man["pieces"]["half_b_clean"]["parts"]}
    names = G["name_of"]
    tree = cKDTree(P[mask])
    _, nn = tree.query(verts)
    labs = G["lab"][mask][nn]

    def colour(l):
        n = str(names.get(int(l), names.get(str(int(l)), "flesh_middle")))
        for part in ("skin", "flesh_outer", "flesh_middle", "flesh_inner", "endocarp"):
            if part in n:
                return cols[part]
        return cols["flesh_middle"]
    lut = {int(l): colour(l) for l in np.unique(labs)}
    vc = np.array([lut[int(l)] for l in labs])
    n1 = np.asarray(inst.n1, float)
    a = n1 / np.linalg.norm(n1)                        # half B's cut face points along +n1
    zz = np.array([0.0, 0.0, 1.0])
    v, cth = np.cross(a, zz), float(a @ zz)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    R = np.eye(3) + vx + vx @ vx * (1 / (1 + cth))
    verts = verts @ R.T
    verts -= [verts[:, 0].mean(), verts[:, 1].mean(), verts[:, 2].min()]
    return verts, faces, vc


def write_ply(path, verts, faces, vc):
    """Binary PLY with float vertex colours named r, g, b (Mitsuba reads them as the attribute 'vertex_color')."""
    v = np.hstack([np.asarray(verts, np.float32), np.clip(np.asarray(vc, np.float32), 0, 1)])
    f = np.asarray(faces, np.int32)
    hdr = (f"ply\nformat binary_little_endian 1.0\nelement vertex {len(v)}\nproperty float x\nproperty float y\n"
           f"property float z\nproperty float r\nproperty float g\nproperty float b\nelement face {len(f)}\n"
           "property list uchar int vertex_indices\nend_header\n")
    fr = np.empty(len(f), dtype=[("n", "u1"), ("i", "<i4", (3,))])
    fr["n"], fr["i"] = 3, f
    with open(path, "wb") as fh:
        fh.write(hdr.encode())
        fh.write(v.astype("<f4").tobytes())
        fh.write(fr.tobytes())


def jobs(which):
    if which == "train":
        rng, n_clean, n_torn = np.random.default_rng(301), 40, 80
    elif which == "test":
        rng, n_clean, n_torn = np.random.default_rng(302), 20, 28
    elif which == "testbig":
        rng, n_clean, n_torn = np.random.default_rng(303), 60, 60
    elif which == "testbig2":                     # the certification set of detector v2
        rng, n_clean, n_torn = np.random.default_rng(304), 60, 60
    else:                                         # testbig3: frame averaging and the second look (2026-12-08)
        rng, n_clean, n_torn = np.random.default_rng(305), 60, 60
    out = [dict(torn=False, chunks=[]) for _ in range(n_clean)]
    out += [dict(torn=True, chunks=chunks_from_law(rng)) for _ in range(n_torn)]
    rng.shuffle(out)
    return out


def main(argv=None):
    from food import avocado_sgt as T
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=("train", "test", "testbig", "testbig2", "testbig3"), required=True)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(argv)
    inst, G = T.load_instance(), T.label_grid()
    (OUT / "_mesh").mkdir(parents=True, exist_ok=True)
    (OUT / a.set).mkdir(parents=True, exist_ok=True)
    J = jobs(a.set)[: a.limit or None]
    for i, j in enumerate(J):
        mask, nrem = carve(G, inst, j["chunks"])
        verts, faces, vc = mesh_of(G, inst, mask)
        f = OUT / "_mesh" / f"{a.set}_{i:03d}.ply"
        write_ply(f, verts, faces, vc)
        j.update(id=f"{a.set}_{i:03d}", mesh=str(f), removed_voxels=nrem, removed_g=round(nrem * 1.0, 1))
        print(j["id"], j["torn"], len(j["chunks"]), nrem, flush=True)
    (OUT / a.set / "jobs.json").write_text(json.dumps(J, indent=1))


if __name__ == "__main__":
    main()
