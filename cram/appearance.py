"""
Realistic appearance of the avocado lab in CRAMERA: physically based materials (colour, normal and roughness/metal maps)
for the kitchen, the tools and the avocado, and the kitchen's lighting.

How it reaches CRAMERA without changing cramera or the ROS workspace:
- each visual shape gets a glTF file (``.gltf`` + ``.bin``) with metric box-projected texture coordinates, referencing
  JPEG texture sets that all files of one folder share. A CRAM ``Mesh`` shape naming such a file is copied into the
  scene bundle with the files it references (cramera_bridge ``BundledAssets.copy_mesh``), and the viewer's
  GLTFLoader draws its physically based material as authored (``dressModel`` keeps standard materials);
- only VISUAL shapes change; collision shapes stay the original meshes (CRAM's Bullet takes obj/stl/dae only);
- free objects need an untransformed shape (else the exporter merges them into an untextured OBJ), so the avocado
  pieces' origins are baked into their glTF geometry;
- the lighting (``lighting.json``: daylight through the north windows as key light, warm ceiling panels over the
  kitchen) and the renderer settings (exposure, ambient occlusion, shadow box) are written into every bundle the
  live publisher writes (``__live__``, ``__recording__``) just before it publishes it (``stage_bundles``).

Textures are procedural (tileable spectral noise, periodic Worley cells), generated once and cached in
``cram/appearance_build/`` (gitignored; about a minute on first use). Colours: avocado skin from the twin's ripeness
colour model (food/avocado.py skin_colour, ashton2006), flesh bands from the piece manifest. The apartment's
materials follow photos of the real EASE apartment (scripts/sample_apartment_colours.py -> data/apartment_colours.json;
since 2026-11-28, user request "the iai apartment still has the wrong textures"): anthracite super-matt kitchen fronts
and island body with stainless bar handles, a natural (knotty) oak worktop, black glass hob and oven, white walls, a
light grey-washed plank floor, rust velvet sofa and armchair, light oak wardrobe, coffee table and bedside table,
aluminium window frames. The model's meshes carry no colours (the Isaac import of the same URDF renders a default grey),
so hue and lightness come from the photos; the photos are not calibrated (mixed daylight and ceiling light, white walls
read 0.43-0.72), so the albedos are ILLUSTRATIVE, photo-derived. Patterns are procedural, not scans.

    AVOCADO_APPEARANCE=plain   switches all of it off (the flat colours as before)
"""
from __future__ import annotations

import hashlib
import json
import os
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
BUILD = HERE / "appearance_build"
VERSION = "2"   # 2: materials of the real EASE apartment (photos)


def enabled() -> bool:
    return os.environ.get("AVOCADO_APPEARANCE", "realistic") != "plain"


# %% tileable noise ------------------------------------------------------------------------------------------------

def spectral(n: int, beta: float, seed: int, stretch=(1.0, 1.0), lowcut: float = 1.0) -> np.ndarray:
    """Tileable noise in [0, 1]: white noise filtered with 1/k^beta; stretch=(sx, sy) elongates features along x
    (sx > 1 suppresses variation along x)."""
    rng = np.random.default_rng(seed)
    w = rng.standard_normal((n, n))
    ky = np.fft.fftfreq(n)[:, None] * n
    kx = np.fft.fftfreq(n)[None, :] * n
    k = np.sqrt((kx * stretch[0]) ** 2 + (ky * stretch[1]) ** 2)
    k[0, 0] = 1.0
    f = np.fft.fft2(w) / np.maximum(k, lowcut) ** beta
    f[0, 0] = 0
    out = np.real(np.fft.ifft2(f))
    out = (out - out.min()) / (np.ptp(out) + 1e-12)
    return out


def worley(n: int, cells: int, seed: int, jitter: float | None = None):
    """Tileable Worley distances F1, F2 (in cell units); jitter: points on a jittered grid (evenly spread cells, as
    tubercles and pores are) instead of uniformly random ones."""
    from scipy.spatial import cKDTree
    rng = np.random.default_rng(seed)
    if jitter is None:
        pts = rng.random((cells, 2))
    else:
        k = int(round(np.sqrt(cells)))
        g = (np.stack(np.meshgrid(np.arange(k), np.arange(k)), -1).reshape(-1, 2) + 0.5) / k
        pts = (g + (rng.random(g.shape) - 0.5) * jitter / k) % 1.0
        cells = len(pts)
    g = (np.stack(np.meshgrid(np.arange(n), np.arange(n), indexing="xy"), -1).reshape(-1, 2) + 0.5) / n
    d, _ = cKDTree(pts, boxsize=1.0).query(g, k=2)
    s = np.sqrt(cells)
    return (d[:, 0] * s).reshape(n, n), (d[:, 1] * s).reshape(n, n)


def normal_map(height: np.ndarray, strength: float) -> np.ndarray:
    """Tangent-space normal map (OpenGL convention, +Y up) from a tileable height field (in texels)."""
    dx = (np.roll(height, -1, 1) - np.roll(height, 1, 1)) / 2
    dy = (np.roll(height, -1, 0) - np.roll(height, 1, 0)) / 2
    n = np.stack([-dx * strength, dy * strength, np.ones_like(height)], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    return n * 0.5 + 0.5


def mix(a, b, t):
    t = np.asarray(t)[..., None] if np.ndim(t) else t
    return np.asarray(a) * (1 - t) + np.asarray(b) * t


def srgb(c):
    return np.asarray(c, float)


# %% materials ------------------------------------------------------------------------------------------------------

@dataclass
class Texture:
    albedo: np.ndarray            # HxWx3 sRGB 0..1
    height: np.ndarray            # HxW, any scale (texels)
    rough: np.ndarray | float
    metal: np.ndarray | float = 0.0
    normal_strength: float = 4.0


def wood(n, seed, base, staves, stave_len, grain=0.18, rough=0.5, dark=0.6, joints=True):
    """Edge-glued staves / planks along x: per-stave tint, long grain, growth-ring figure, end joints."""
    rng = np.random.default_rng(seed)
    y = np.arange(n)[:, None] / n
    x = np.arange(n)[None, :] / n
    stave = np.floor(y * staves).astype(int) % staves
    tint = rng.normal(0, 0.06, staves)[stave]
    shift = rng.random(staves)[stave]
    lines = spectral(n, 1.2, seed + 1, stretch=(14, 1))                 # fibres along x
    warp = spectral(n, 2.2, seed + 2, stretch=(6, 1))
    rings = 0.5 + 0.5 * np.sin(2 * np.pi * (y * staves * 3.0 + 4.0 * warp + shift * 7))
    flecks = spectral(n, 0.6, seed + 3, stretch=(4, 1)) ** 6
    a = np.asarray(base)[None, None, :] * (1 + tint[..., None]) * (1 - grain * lines[..., None]) \
        * (0.92 + 0.08 * rings[..., None]) * (1 - 0.25 * flecks[..., None])
    h = -0.6 * lines - 0.3 * rings
    if joints:
        edge = np.abs(((y * staves) % 1.0) - 0.5) > 0.5 - 0.6 * staves / n
        end = (np.abs((((x + shift) * (1 / stave_len)) % 1.0) - 0.5) > 0.5 - 0.5 / (n * stave_len)) & ~edge
        j = edge | end
        a = np.where(j[..., None], a * dark, a)
        h = np.where(j, h - 3.0, h)
    r = rough + 0.08 * (lines - 0.5)
    return Texture(np.clip(a, 0, 1), h, np.clip(r, 0.05, 1))


def lacquer(n, seed, colour, rough=0.36):
    peel = spectral(n, 1.6, seed)
    mottle = spectral(n, 2.4, seed + 1)
    a = np.asarray(colour)[None, None, :] * (0.985 + 0.03 * mottle[..., None])
    return Texture(np.clip(a, 0, 1), 0.25 * peel, np.clip(rough + 0.05 * (mottle - 0.5), 0, 1), 0.0, 1.0)


def brushed(n, seed, colour=(0.66, 0.67, 0.69), rough=0.3, metal=1.0):
    streak = spectral(n, 0.9, seed, stretch=(40, 1))
    blot = spectral(n, 2.5, seed + 1)
    a = np.asarray(colour)[None, None, :] * (0.94 + 0.08 * streak[..., None] - 0.04 * blot[..., None])
    return Texture(np.clip(a, 0, 1), 0.6 * streak, np.clip(rough + 0.14 * (streak - 0.5) + 0.06 * blot, 0.04, 1),
                   metal, 1.5)


def glass_ceramic(n, seed):
    speck = (spectral(n, 0.2, seed) > 0.985).astype(float)
    smudge = spectral(n, 2.6, seed + 1)
    a = np.full((n, n, 3), 0.028) + 0.05 * speck[..., None]
    # four hob zones drawn as fine grey rings (the cooktop's texture spans the whole cooktop: see fit_uv)
    yy, xx = np.mgrid[0:n, 0:n] / n
    for cx, cy, r in ((0.28, 0.28, 0.17), (0.72, 0.28, 0.13), (0.28, 0.72, 0.13), (0.72, 0.72, 0.17)):
        d = np.abs(np.hypot(xx - cx, yy - cy) - r)
        a = np.where((d < 0.004)[..., None], 0.20, a)
        d2 = np.abs(np.hypot(xx - cx, yy - cy) - r * 0.55)
        a = np.where((d2 < 0.0025)[..., None], 0.12, a)
    return Texture(a, 0.05 * smudge, 0.05 + 0.10 * smudge, 0.0, 0.5)


def plaster(n, seed, colour=(0.88, 0.87, 0.85)):   # neutral white (photos)
    m = spectral(n, 2.0, seed)
    g = spectral(n, 0.9, seed + 1)
    a = np.asarray(colour)[None, None, :] * (0.96 + 0.06 * m[..., None])
    return Texture(np.clip(a, 0, 1), 1.0 * g + 0.5 * m, 0.92, 0.0, 2.0)


def fabric(n, seed, colour=(0.42, 0.45, 0.50)):
    yy, xx = np.mgrid[0:n, 0:n]
    weave = 0.5 + 0.25 * np.sin(2 * np.pi * xx / 8) * np.sign(np.sin(2 * np.pi * yy / 16)) \
        + 0.25 * np.sin(2 * np.pi * yy / 8) * np.sign(np.sin(2 * np.pi * xx / 16))
    m = spectral(n, 1.8, seed)
    a = np.asarray(colour)[None, None, :] * (0.85 + 0.25 * weave[..., None]) * (0.95 + 0.1 * m[..., None])
    return Texture(np.clip(a, 0, 1), weave, 0.95, 0.0, 2.0)


def avocado_skin(n, seed, base):
    """Hass skin: pebbled tubercles (Worley bumps ~1.7 mm on a 3 cm tile), purple-black and green patches of a skin
    turning, pale lenticels, a waxy sheen on the tubercles."""
    f1, f2 = worley(n, 324, seed, jitter=0.9)                           # ~1.7 mm tubercles on a 3 cm tile
    bump = np.exp(-(f1 / 0.42) ** 2)                                      # smooth domes, no creases between cells
    patch = spectral(n, 2.2, seed + 1)
    purple = np.array([0.10, 0.07, 0.09])
    green = np.array([0.20, 0.27, 0.11])
    b = np.asarray(base)
    col = mix(mix(green, b, 0.5), mix(purple, b, 0.4), np.clip((patch - 0.35) * 2.0, 0, 1))
    a = col[None, None, :] if col.ndim == 1 else col
    a = a * (0.75 + 0.45 * bump[..., None])
    rng = np.random.default_rng(seed + 2)
    lent = np.zeros((n, n))
    for _ in range(140):
        cx, cy = rng.integers(0, n, 2)
        lent[cy % n, cx % n] = 1.0
    from scipy.ndimage import gaussian_filter
    lent = np.clip(gaussian_filter(lent, 1.2, mode="wrap") * 12, 0, 1)
    a = mix(a, np.array([0.55, 0.52, 0.38]), lent * 0.6)
    return Texture(np.clip(a, 0, 1), 5.0 * bump + 0.8 * patch, np.clip(0.55 - 0.25 * bump, 0.2, 1), 0.0, 5.0)


def avocado_flesh(n, seed, colour, rough=0.32):
    fib = spectral(n, 1.0, seed, stretch=(1, 8))
    cell = spectral(n, 0.4, seed + 1)
    m = spectral(n, 2.4, seed + 2)
    a = np.asarray(colour)[None, None, :] * (0.93 + 0.10 * fib[..., None] + 0.05 * m[..., None] - 0.04 * cell[..., None])
    return Texture(np.clip(a, 0, 1), 0.5 * fib + 0.4 * cell, np.clip(rough + 0.08 * (cell - 0.5), 0.1, 1), 0.0, 2.0)


def seed_coat(n, seed):
    """papery brown testa: fine fibrous streaks along the seed, soft wrinkles, lighter rubbed spots"""
    fib = spectral(n, 0.9, seed, stretch=(1, 10))
    wr = spectral(n, 1.6, seed + 1, stretch=(1, 3))
    rub = spectral(n, 2.4, seed + 2)
    base = np.array([0.50, 0.31, 0.17])
    a = base[None, None, :] * (0.82 + 0.20 * fib[..., None] + 0.12 * wr[..., None]) * (1 + 0.18 * np.clip(rub - 0.6, 0, 1)[..., None] * 3)
    return Texture(np.clip(a, 0, 1), 0.8 * fib + 2.0 * wr, 0.72 + 0.1 * (fib - 0.5), 0.0, 3.0)


def citrus(n, seed, colour=(0.95, 0.80, 0.16)):
    f1, _ = worley(n, 900, seed)
    pore = np.clip(1 - f1 / 0.35, 0, 1)
    m = spectral(n, 2.2, seed + 1)
    a = np.asarray(colour)[None, None, :] * (0.92 + 0.10 * m[..., None]) * (1 - 0.12 * pore[..., None])
    return Texture(np.clip(a, 0, 1), -2.0 * pore + 0.5 * m, 0.38 + 0.15 * pore, 0.0, 4.0)


def velvet(n, seed, colour):
    """velvet: soft pile shading (large brushed patches lighter or darker with the pile direction), fine fibre noise"""
    pile = spectral(n, 2.6, seed, stretch=(1.0, 1.6))
    fine = spectral(n, 0.5, seed + 1)
    a = np.asarray(colour)[None, None, :] * (0.82 + 0.30 * pile[..., None] + 0.06 * fine[..., None])
    return Texture(np.clip(a, 0, 1), 0.6 * fine + 0.4 * pile, 0.92, 0.0, 1.5)


def paper(n, seed, colour):
    m = spectral(n, 1.3, seed)
    a = np.asarray(colour)[None, None, :] * (0.96 + 0.06 * m[..., None])
    return Texture(np.clip(a, 0, 1), 0.4 * m, 0.7, 0.0, 1.0)


# name -> (recipe, texture size px, tile size m, fit) ; fit: texture spans the shape's bounds instead of metric tiling
MATERIALS = {
    "oak_worktop": (lambda n: wood(n, 11, (0.66, 0.46, 0.27), staves=30, stave_len=0.5, rough=0.48), 1024, 1.2, False),
    "oak_floor": (lambda n: wood(n, 12, (0.66, 0.55, 0.43), staves=16, stave_len=0.5, grain=0.14, rough=0.55), 1024, 2.4, False),
    "walnut": (lambda n: wood(n, 13, (0.36, 0.23, 0.14), staves=8, stave_len=1.0, rough=0.45, joints=False), 1024, 1.0, False),
    "oak_light": (lambda n: wood(n, 15, (0.74, 0.57, 0.38), staves=6, stave_len=1.0, grain=0.16, rough=0.55, joints=False), 1024, 1.0, False),
    "floor_greywash": (lambda n: wood(n, 16, (0.68, 0.65, 0.60), staves=10, stave_len=0.5, grain=0.10, rough=0.6, dark=0.85), 1024, 2.4, False),
    "velvet_rust": (lambda n: velvet(n, 17, (0.50, 0.22, 0.09)), 512, 0.5, False),
    "aluminium": (lambda n: brushed(n, 34, (0.75, 0.76, 0.77), rough=0.4), 256, 0.3, False),
    "metal_black": (lambda n: brushed(n, 35, (0.06, 0.06, 0.065), rough=0.4), 256, 0.2, False),
    "beech_board": (lambda n: wood(n, 14, (0.80, 0.62, 0.42), staves=10, stave_len=1.0, grain=0.12, rough=0.62, joints=False), 512, 0.25, False),
    "lacquer_white": (lambda n: lacquer(n, 21, (0.86, 0.86, 0.84)), 512, 0.6, False),
    "lacquer_anthracite": (lambda n: lacquer(n, 22, (0.21, 0.21, 0.205), rough=0.62), 512, 0.6, False),  # super-matt
    "steel_brushed": (lambda n: brushed(n, 31), 512, 0.3, False),
    "steel_polished": (lambda n: brushed(n, 32, (0.80, 0.80, 0.81), rough=0.12), 512, 0.15, False),
    "chrome": (lambda n: brushed(n, 33, (0.90, 0.90, 0.91), rough=0.06), 256, 0.2, False),
    "black_glass": (lambda n: glass_ceramic(n, 41), 1024, 0.5, True),
    "black_plastic": (lambda n: lacquer(n, 42, (0.035, 0.035, 0.04), rough=0.5), 256, 0.1, False),
    "plaster": (lambda n: plaster(n, 51), 1024, 2.0, False),
    "fabric": (lambda n: fabric(n, 61), 512, 0.25, False),
    "avocado_skin": (None, 1024, 0.03, False),            # colour from the twin (see texture_set)
    "flesh_outer": (None, 512, 0.03, False),
    "flesh_middle": (None, 512, 0.03, False),
    "flesh_inner": (None, 512, 0.03, False),
    "endocarp": (None, 512, 0.03, False),
    "seed_coat": (lambda n: seed_coat(n, 71), 512, 0.04, False),
    "lemon_peel": (lambda n: citrus(n, 81), 1024, 0.04, False),
    "carton_white": (lambda n: paper(n, 91, (0.90, 0.90, 0.88)), 256, 0.2, False),
    "carton_print": (lambda n: paper(n, 92, (0.78, 0.30, 0.12)), 256, 0.2, False),
    "glass": (None, 0, 1.0, False),                       # untextured, transparent (window panes)
}
GLASS = dict(name="glass", doubleSided=True, alphaMode="BLEND",
             pbrMetallicRoughness=dict(baseColorFactor=[0.82, 0.90, 0.95, 0.12], metallicFactor=0.0, roughnessFactor=0.04))
AVOCADO_FLESH = {"flesh_outer": (0.50, 0.62, 0.20), "flesh_middle": (0.78, 0.80, 0.40), "flesh_inner": (0.88, 0.84, 0.46),
                 "endocarp": (0.86, 0.80, 0.52)}
"""flesh band colours a little more saturated than the manifest's flat ones (the twin's ashton2006 bands; a flat colour
loses the texture's darkening, so the base is set slightly lighter and greener)"""


def recipe(name: str):
    fn, size, tile, fit = MATERIALS[name]
    if fn is None and name != "glass":
        if name == "avocado_skin":
            fn = lambda n: avocado_skin(n, 61, skin_base())  # noqa: E731
        else:
            fn = lambda n, c=AVOCADO_FLESH[name]: avocado_flesh(n, 63 + len(name), c)  # noqa: E731
    return fn, size, tile, fit


def skin_base():
    """mean Hass skin colour of the lab's avocado at its ripeness stage (food/avocado.py skin_colour)"""
    import sys
    sys.path.insert(0, str(HERE.parent))
    try:
        from food.avocado import skin_colour
        inst = json.loads((HERE.parent / "assets/food/avocado_4/instance.json").read_text())
        return np.clip(np.asarray(skin_colour(inst["hidden_params"]["ripeness_stage"]), float) * 1.6, 0, 1)
    except Exception:  # noqa: BLE001 - no twin data (a fresh clone without lab-data): a turning Hass
        return np.array([0.16, 0.18, 0.12])


def texture_set(name: str, folder: Path) -> dict:
    """write (once) the material's albedo, normal and ORM (R occlusion=1, G roughness, B metal) JPEGs into folder"""
    from PIL import Image
    files = {k: f"{name}_{k}.jpg" for k in ("albedo", "normal", "orm")}
    if all((folder / f).exists() for f in files.values()):
        return files
    fn, size, _tile, _fit = recipe(name)
    t = fn(size)
    folder.mkdir(parents=True, exist_ok=True)
    to8 = lambda x: (np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8)  # noqa: E731
    Image.fromarray(to8(t.albedo)).save(folder / files["albedo"], quality=90)
    Image.fromarray(to8(normal_map(t.height, t.normal_strength))).save(folder / files["normal"], quality=92)
    r = np.broadcast_to(np.asarray(t.rough, float), (size, size))
    m = np.broadcast_to(np.asarray(t.metal, float), (size, size))
    Image.fromarray(to8(np.stack([np.ones((size, size)), r, m], -1))).save(folder / files["orm"], quality=92)
    return files


# %% geometry: unwelded corners, auto-smooth normals, box-projected metric UVs ---------------------------------------

def surface(mesh, tile: float, fit: bool):
    """positions, normals, uvs per face corner (a mesh without shared corners, as box mapping needs)"""
    f = np.asarray(mesh.faces)
    v = np.asarray(mesh.vertices, float)
    fn = np.asarray(mesh.face_normals, float)
    vn = np.asarray(mesh.vertex_normals, float)
    P = v[f].reshape(-1, 3)
    FN = np.repeat(fn, 3, axis=0)
    VN = vn[f].reshape(-1, 3)
    smooth = (VN * FN).sum(1) > np.cos(np.radians(35))
    N = np.where(smooth[:, None], VN, FN)
    axis = np.repeat(np.abs(fn).argmax(1), 3)
    lo, hi = v.min(0), v.max(0)
    uv = np.zeros((len(P), 2))
    for a, (i, j) in enumerate(((1, 2), (0, 2), (0, 1))):
        s = axis == a
        if fit:
            ext = np.maximum(hi - lo, 1e-6)
            uv[s] = np.c_[(P[s, i] - lo[i]) / ext[i], (P[s, j] - lo[j]) / ext[j]]
        else:
            uv[s] = np.c_[P[s, i], P[s, j]] / tile
    return P.astype(np.float32), N.astype(np.float32), uv.astype(np.float32)


def write_gltf(path: Path, prims: list) -> Path:
    """prims: [(mesh, material name)] -> path.gltf + path.bin, textures (shared, same folder) by uri"""
    folder = path.parent
    folder.mkdir(parents=True, exist_ok=True)
    blob = bytearray()
    views, accessors, meshes_prims, materials, images, textures = [], [], [], [], [], []
    mat_index, img_index = {}, {}

    def view(data: bytes, target=34962):
        while len(blob) % 4:
            blob.append(0)
        views.append(dict(buffer=0, byteOffset=len(blob), byteLength=len(data), target=target))
        blob.extend(data)
        return len(views) - 1

    def tex(uri):
        if uri not in img_index:
            images.append(dict(uri=uri))
            textures.append(dict(source=len(images) - 1, sampler=0))
            img_index[uri] = len(textures) - 1
        return img_index[uri]

    for mesh, mat in prims:
        _fn, _size, tile, fit = recipe(mat)
        P, N, UV = surface(mesh, tile, fit)
        if not len(P):
            continue
        if mat not in mat_index and mat == "glass":
            materials.append(dict(GLASS))
            mat_index[mat] = len(materials) - 1
        if mat not in mat_index:
            files = texture_set(mat, folder)
            materials.append(dict(name=mat, doubleSided=True,
                                  pbrMetallicRoughness=dict(baseColorTexture=dict(index=tex(files["albedo"])),
                                                            metallicRoughnessTexture=dict(index=tex(files["orm"])),
                                                            metallicFactor=1.0, roughnessFactor=1.0),
                                  normalTexture=dict(index=tex(files["normal"]), scale=1.0)))
            mat_index[mat] = len(materials) - 1
        attrs = {}
        for key, arr, typ in (("POSITION", P, "VEC3"), ("NORMAL", N, "VEC3"), ("TEXCOORD_0", UV, "VEC2")):
            acc = dict(bufferView=view(arr.tobytes()), componentType=5126, count=len(arr), type=typ)
            if key == "POSITION":
                acc.update(min=P.min(0).tolist(), max=P.max(0).tolist())
            accessors.append(acc)
            attrs[key] = len(accessors) - 1
        meshes_prims.append(dict(attributes=attrs, material=mat_index[mat]))
    binname = path.with_suffix(".bin").name
    doc = dict(asset=dict(version="2.0", generator="HouseholdTwin cram/appearance.py"), scene=0,
               scenes=[dict(nodes=[0])], nodes=[dict(mesh=0)], meshes=[dict(primitives=meshes_prims)],
               materials=materials, images=images, textures=textures,
               samplers=[dict(magFilter=9729, minFilter=9987, wrapS=10497, wrapT=10497)],
               accessors=accessors, bufferViews=views, buffers=[dict(uri=binname, byteLength=len(blob))])
    (folder / binname).write_bytes(bytes(blob))
    path.write_text(json.dumps(doc))
    return path


def cached(folder: str, key: str, build) -> Path:
    """the glTF for key in BUILD/folder, built by build(path) when missing"""
    digest = hashlib.sha1((VERSION + key).encode()).hexdigest()[:12]
    path = BUILD / folder / f"{digest}.gltf"
    if not path.exists() or not path.with_suffix(".bin").exists():
        build(path)
    return path


# %% the kitchen ---------------------------------------------------------------------------------------------------

KITCHEN_RULES = [  # (link name pattern, material); first match wins; from the photos (see the module docstring)
    (r"countertop|island_waterfall|island_back", "oak_worktop"),
    (r"^cooktop|hotplate|^oven", "black_glass"),
    (r"^sink", "steel_brushed"),
    (r"^tap", "chrome"),
    (r"wardrobe.*handle", "metal_black"),          # black bar handles on the oak wardrobe
    (r"handle", "steel_brushed"),                  # stainless bar handles on the kitchen fronts
    (r"coffe_machine", "black_plastic"),
    (r"useless_underbar", "lacquer_anthracite"),
    (r"coffee_table|bedside_table|wardrobe", "oak_light"),
    (r"table_area", "lacquer_anthracite"),         # not in the photos: the model's own dark top (big_table_1.dae)
    (r"sofa|armchair", "velvet_rust"),
    (r"^walls", "plaster"),
    (r"^windows", "window"),
    (r"cabinet|door|drawer|side_|dishwasher|fridge", "lacquer_anthracite"),
]
KEEP = set()


def kitchen_material(name: str):
    import re
    if name in KEEP:
        return None
    for pat, mat in KITCHEN_RULES:
        if re.search(pat, name):
            return mat
    return None


def dress_kitchen(world, robot_bodies=()) -> dict:
    """give the apartment's bodies textured visual shapes (collision unchanged) and add a floor; returns counts"""
    from semantic_digital_twin.world_description.geometry import Mesh
    from semantic_digital_twin.world_description.shape_collection import ShapeCollection
    if not enabled():
        return dict(enabled=False)
    skip = {id(b) for b in robot_bodies}
    done, kept = 0, []
    for body in list(world.bodies):
        if id(body) in skip:
            continue
        mat = kitchen_material(body.name.name)
        if mat is None or not body.visual.shapes:
            kept.append(body.name.name)
            continue
        shapes = []
        for s in body.visual.shapes:
            src = getattr(s, "filename", "") or type(s).__name__
            scale = getattr(s, "scale", None)
            key = f"kitchen|{src}|{None if scale is None else scale.to_np().round(5).tolist()}|{mat}|" \
                  f"{s.mesh.bounds.round(4).tolist() if not hasattr(s, 'filename') else ''}"
            if body.name.name == "walls":
                path = cached("kitchen", key, lambda p, m=s.mesh: write_gltf(p, walls_prims(m)))
            elif mat == "window":
                path = cached("kitchen", key, lambda p, m=s.mesh: write_gltf(p, window_prims(m)))
            else:
                path = cached("kitchen", key, lambda p, m=s.mesh, mm=mat: write_gltf(p, [(m, mm)]))
            shapes.append(Mesh(origin=s.origin, filename=str(path)))
        with world.modify_world():
            body.update_shapes(visual=ShapeCollection(shapes), collision=body.collision)
        done += 1
    floor = add_floor(world)
    return dict(enabled=True, dressed=done, floor=floor)


def walls_prims(mesh):
    """the wall mesh as plaster, its skirting (below 7 cm) as white lacquer"""
    z = mesh.triangles_center[:, 2]
    low = z < 0.07
    out = []
    for sel, mat in ((~low, "plaster"), (low, "lacquer_white")):
        if sel.any():
            out.append((mesh.submesh([np.nonzero(sel)[0]], append=True), mat))
    return out


def window_prims(mesh):
    """the windows: the large flat panes as clear glass (so the sky shows through), frames and sills aluminium"""
    pane = (mesh.area_faces > 0.3) & (np.abs(mesh.face_normals).max(1) > 0.99)   # 28 triangles, 18.6 m2 of glass
    out = []
    for sel, mat in ((pane, "glass"), (~pane, "aluminium")):
        if sel.any():
            out.append((mesh.submesh([np.nonzero(sel)[0]], append=True), mat))
    return out


def add_floor(world, bounds=((-0.02, -0.13), (18.92, 5.12))):
    """a light grey-washed plank floor under the apartment (visual only: no collision, so planning is unchanged)"""
    import trimesh
    from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
    from semantic_digital_twin.world_description.connections import FixedConnection
    from semantic_digital_twin.world_description.geometry import Mesh
    from semantic_digital_twin.world_description.shape_collection import ShapeCollection
    from semantic_digital_twin.world_description.world_entity import Body
    try:
        world.get_body_by_name("kitchen_floor")
        return False
    except Exception:  # noqa: BLE001 - not there yet
        pass
    (x0, y0), (x1, y1) = bounds
    box = trimesh.creation.box(extents=(x1 - x0, y1 - y0, 0.02))
    box.apply_translation(((x0 + x1) / 2, (y0 + y1) / 2, -0.0105))
    path = cached("kitchen", f"floor|{bounds}", lambda p: write_gltf(p, [(box, "floor_greywash")]))
    body = Body(name=PrefixedName("kitchen_floor"), visual=ShapeCollection([Mesh(filename=str(path))]),
                collision=ShapeCollection([]))
    with world.modify_world():
        world.add_kinematic_structure_entity(body)
        world.add_connection(FixedConnection(parent=world.root, child=body))
    return True


# %% the tools and groceries -----------------------------------------------------------------------------------------

def knife_prims(mesh):
    """blade (polished steel) and handle (black plastic): the handle is the thick first 45 % along the long axis"""
    ax = int(np.argmax(mesh.extents))
    c = mesh.triangles_center[:, ax]
    lo, hi = mesh.bounds[0][ax], mesh.bounds[1][ax]
    handle = c < lo + 0.45 * (hi - lo)
    return [(mesh.submesh([np.nonzero(handle)[0]], append=True), "black_plastic"),
            (mesh.submesh([np.nonzero(~handle)[0]], append=True), "steel_polished")]


TOOLS = {"big-knife.stl": knife_prims, "spoon.stl": "steel_polished", "milk.stl": "carton_white",
         "breakfast_cereal.stl": "carton_print", "cutting_board": "beech_board"}


def dress_tools(world) -> int:
    """textured visuals for the knife, spoon, board, milk and cereal (untransformed shapes only: free objects)"""
    from semantic_digital_twin.world_description.geometry import Mesh
    from semantic_digital_twin.world_description.shape_collection import ShapeCollection
    if not enabled():
        return 0
    n = 0
    for name, how in TOOLS.items():
        try:
            body = world.get_body_by_name(name)
        except Exception:  # noqa: BLE001 - not in this world
            continue
        shapes = []
        for s in body.visual.shapes:
            T = s.origin.to_np()
            m = s.mesh.copy()
            m.apply_transform(T)                          # baked: the object's shape must be untransformed
            prims = how(m) if callable(how) else [(m, how)]
            key = f"tool|{name}|{getattr(s, 'filename', '')}|{np.round(T, 5).tolist()}|{m.bounds.round(4).tolist()}"
            path = cached("objects", key, lambda p, pr=prims: write_gltf(p, pr))
            shapes.append(Mesh(filename=str(path)))
        with world.modify_world():
            body.update_shapes(visual=ShapeCollection(shapes), collision=body.collision)
        n += 1
    return n


# %% the avocado (and lemon) pieces ---------------------------------------------------------------------------------

PART_MATERIAL = {"skin": "avocado_skin", "flesh_outer": "flesh_outer", "flesh_middle": "flesh_middle",
                 "flesh_inner": "flesh_inner", "endocarp": "endocarp", "seed_coat": "seed_coat", "peel": "lemon_peel"}


def piece_visual(path: str, part: str, origin: np.ndarray):
    """the textured visual of one piece part, its origin baked into the geometry; None when switched off or unknown"""
    if not enabled() or part not in PART_MATERIAL:
        return None
    import trimesh
    from semantic_digital_twin.world_description.geometry import Mesh

    def build(p):
        m = trimesh.load(path, force="mesh")
        m.apply_transform(origin)
        write_gltf(p, [(m, PART_MATERIAL[part])])
    key = f"piece|{os.path.relpath(path, HERE)}|{os.path.getsize(path)}|{part}|{np.round(origin, 6).tolist()}"
    return Mesh(filename=str(cached("objects", key, build)))


# %% lighting and renderer settings in the published bundles ----------------------------------------------------------

KITCHEN_BOUNDS = [[-0.1, 0.4, 0.0], [3.6, 5.1, 3.0]]


def lighting() -> dict:
    """daylight through the north windows (y = 5.1) as key light, a soft sky, and six warm panels over the kitchen"""
    panels = []
    for x in (0.9, 2.75):
        for y in (1.5, 2.6, 3.7):
            panels.append(dict(center=[x, y, 2.95], normal=[0, 0, -1], width=0.6, height=0.6, intensity=700.0,
                               color=[1.0, 0.96, 0.90]))
    return dict(sun=dict(direction=[0.25, -0.75, -0.62], intensity=2400.0, color=[1.0, 0.98, 0.95]),
                dome=dict(color=[0.85, 0.91, 1.0], intensity=60.0),
                panels=panels)


RENDERING = dict(exposure=0.62, ambientOcclusion=True, groundPlane=False, shadowBounds=KITCHEN_BOUNDS,
                 environment="lighting.json")


def sky(path: Path, w: int = 2048, h: int = 1024) -> Path:
    """a soft daylight sky behind the scene (seen through the windows): blue overhead to bright haze at the horizon,
    a few soft clouds"""
    from PIL import Image
    if path.exists():
        return path
    y = np.linspace(0, 1, h)[:, None]                                 # 0 top, 1 bottom
    top, horizon = np.array([0.66, 0.80, 0.97]), np.array([0.97, 0.98, 0.99])
    g = np.clip(y * 1.25, 0, 1) ** 1.6
    a = top * (1 - g[..., None]) + horizon * g[..., None]
    a = np.broadcast_to(a, (h, w, 3)).copy()
    c = spectral(1024, 2.4, 7)
    c = np.array(Image.fromarray((c * 255).astype(np.uint8)).resize((w, h))) / 255.0
    cloud = np.clip((c - 0.58) * 3.0, 0, 1) * np.clip(1.0 - y * 1.4, 0, 1)
    a = a * (1 - 0.75 * cloud[..., None]) + 0.97 * 0.75 * cloud[..., None]
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8)).save(path, quality=90)
    return path


def stage_bundle(directory: Path) -> None:
    """write lighting.json and the renderer settings into a staged bundle (scene.json)"""
    if not enabled():
        return
    scene = Path(directory) / "scene.json"
    if not scene.exists():
        return
    doc = json.loads(scene.read_text())
    doc["rendering"] = dict(RENDERING)
    # no camera here: in a live run the viewer follows the robot from the bundle's camera, which would shift it off the
    # kitchen; recordings get theirs from the lab (avocado_lab.RemovedPieces)
    (Path(directory) / "lighting.json").write_text(json.dumps(lighting(), indent=1))
    import shutil
    shutil.copy(sky(BUILD / "sky.jpg"), Path(directory) / "sky.jpg")
    doc["background"] = "sky.jpg"
    scene.write_text(json.dumps(doc))


def stage_bundles() -> None:
    """every bundle the live publisher publishes (__live__, __recording__) gets the lighting and settings first"""
    if not enabled():
        return
    from cramera_bridge.live import bundles
    if getattr(bundles.BundleDirectory.publish, "_avocado_staged", False):
        return
    original = bundles.BundleDirectory.publish

    def publish(self, staging):
        try:
            stage_bundle(staging)
        except Exception as e:  # noqa: BLE001 - a bundle without lighting is still a bundle
            print(f"appearance: lighting not staged: {e}")
        return original(self, staging)
    publish._avocado_staged = True
    bundles.BundleDirectory.publish = publish


def prepare_all() -> None:
    """generate every texture set once (the first lab start otherwise does it on the way)"""
    for name in MATERIALS:
        folder = BUILD / ("objects" if name in PART_MATERIAL.values() or name in ("steel_polished", "black_plastic",
                                                                                      "beech_board", "carton_white",
                                                                                      "carton_print") else "kitchen")
        texture_set(name, folder)


if __name__ == "__main__":
    import time
    t = time.time()
    prepare_all()
    print(f"texture sets in {BUILD} ({time.time() - t:.0f} s)")
