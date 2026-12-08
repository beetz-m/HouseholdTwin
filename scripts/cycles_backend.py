"""Blender Cycles (CPU) as the SECOND renderer for the phase-3 exit test (docs/SDT_CORE_PLAN.md: thresholds calibrated
on Mitsuba renders, evaluated with a different renderer). Runs in its own environment (Blender as a Python module):

    ~/.virtualenvs/household-cycles/bin/python scripts/cycles_backend.py SCENE.json OUT.npy

SCENE.json is the Mitsuba scene dictionary the render scripts already build, with every transform written as a 4x4
matrix (scripts/colour_abs_render.py: export_scene). Translated element by element; what differs from Mitsuba is
deliberate - the test is whether the observation models, calibrated on one renderer, hold on another:

- light transport: Cycles' path tracer, its own sampling (Sobol-Burley), max bounces = Mitsuba's max_depth;
- materials: Mitsuba 'roughplastic' (diffuse base under a GGX dielectric coat, alpha) -> Principled BSDF (base colour,
  roughness sqrt(alpha), IOR int_ior) - a different layered-material model; 'diffuse' -> Diffuse BSDF;
  per-vertex colours ('mesh_attribute' vertex_color) -> a Color Attribute node;
- area light: a one-sided emissive rectangle with the same radiance; 'constant' sky -> world background;
- camera: same pose and horizontal field of view; box pixel filter (as Mitsuba's 'box').

OUT.npy: float32 (H, W, 7) in the Mitsuba AOV layout the scripts read: RGB (linear Rec.709), a zero shape-index
channel, world position (second pass: every surface emits its position, black background).
Status: SIMULATION.
"""
from __future__ import annotations

import json
import math
import sys

import bpy
import numpy as np
from mathutils import Matrix, Vector


def _clear():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def _mesh_from_arrays(name, V, F, colours=None):
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(v) for v in V], [], [tuple(f) for f in F])
    me.update()
    if colours is not None:
        a = me.color_attributes.new("vertex_color", "FLOAT_COLOR", "POINT")
        rgba = np.hstack([np.asarray(colours, np.float32), np.ones((len(colours), 1), np.float32)])
        a.data.foreach_set("color", rgba.ravel())
    for p in me.polygons:
        p.use_smooth = True
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    return ob


def _read_ply(path):
    """The binary PLY the render scripts write (float x y z [r g b], faces as uchar count + int indices)."""
    with open(path, "rb") as fh:
        hdr = b""
        while not hdr.endswith(b"end_header\n"):
            hdr += fh.readline()
        h = hdr.decode().split("\n")
        nv = int(next(l for l in h if l.startswith("element vertex")).split()[-1])
        nf = int(next(l for l in h if l.startswith("element face")).split()[-1])
        props = [l.split()[-1] for l in h if l.startswith("property float")]
        V = np.frombuffer(fh.read(4 * len(props) * nv), "<f4").reshape(nv, len(props))
        F = np.frombuffer(fh.read(13 * nf), dtype=[("n", "u1"), ("i", "<i4", (3,))])["i"]
    cols = V[:, 3:6] if len(props) >= 6 else None
    return V[:, :3], F, cols


def _read_obj(path):
    V, F = [], []
    for line in open(path):
        if line.startswith("v "):
            V.append([float(x) for x in line.split()[1:4]])
        elif line.startswith("f "):
            idx = [int(t.split("/")[0]) - 1 for t in line.split()[1:]]
            F += [[idx[0], idx[k], idx[k + 1]] for k in range(1, len(idx) - 1)]
    return np.array(V), np.array(F)


def _material(name, bsdf):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    if bsdf.get("type") == "twosided":                 # Blender surfaces are two-sided already
        bsdf = bsdf["bsdf"]
    t = bsdf["type"]
    if t == "diffuse":
        s = nt.nodes.new("ShaderNodeBsdfDiffuse")
        col_socket = s.inputs["Color"]
        refl = bsdf["reflectance"]
    elif t == "roughplastic":
        s = nt.nodes.new("ShaderNodeBsdfPrincipled")
        s.inputs["Roughness"].default_value = math.sqrt(float(bsdf.get("alpha", 0.1)))
        s.inputs["IOR"].default_value = float(bsdf.get("int_ior", 1.49))
        col_socket = s.inputs["Base Color"]
        refl = bsdf["diffuse_reflectance"]
    else:
        raise ValueError(f"no Cycles translation for BSDF {t}")
    if refl["type"] == "rgb":
        col_socket.default_value = (*refl["value"], 1.0)
    elif refl["type"] == "mesh_attribute":
        a = nt.nodes.new("ShaderNodeAttribute")
        a.attribute_name = refl["name"]
        nt.links.new(a.outputs["Color"], col_socket)
    else:
        raise ValueError(f"no Cycles translation for texture {refl['type']}")
    nt.links.new(s.outputs[0], out.inputs["Surface"])
    return m


def _emission(name, radiance):
    """One-sided area emitter (Mitsuba's 'area' emits on the rectangle's +z side only)."""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (*radiance, 1.0)
    em.inputs["Strength"].default_value = 1.0
    geo = nt.nodes.new("ShaderNodeNewGeometry")
    tr = nt.nodes.new("ShaderNodeBsdfTransparent")
    mix = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(geo.outputs["Backfacing"], mix.inputs["Fac"])
    nt.links.new(em.outputs[0], mix.inputs[1])
    nt.links.new(tr.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs["Surface"])
    return m


def _place(ob, M):
    ob.matrix_world = Matrix([list(r) for r in M])


def build(d):
    sc = bpy.context.scene
    for key, el in d.items():
        if key in ("type", "integrator", "sensor") or not isinstance(el, dict):
            continue
        t = el["type"]
        if t == "constant":
            w = bpy.data.worlds.new("sky")
            w.use_nodes = True
            bg = w.node_tree.nodes["Background"]
            bg.inputs["Color"].default_value = (*el["radiance"]["value"], 1.0)
            bg.inputs["Strength"].default_value = 1.0
            sc.world = w
            continue
        if t == "cube":
            V = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
            F = [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]]
            ob = _mesh_from_arrays(key, V, F)
            for p in ob.data.polygons:
                p.use_smooth = False
        elif t == "rectangle":
            ob = _mesh_from_arrays(key, np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], float), [[0, 1, 2, 3]])
            ob.data.polygons[0].use_smooth = False
        elif t == "ply":
            V, F, C = _read_ply(el["filename"])
            ob = _mesh_from_arrays(key, V, F, C)
        elif t == "obj":
            V, F = _read_obj(el["filename"])
            ob = _mesh_from_arrays(key, V, F)
        else:
            raise ValueError(f"no Cycles translation for shape {t}")
        if "to_world" in el:
            _place(ob, el["to_world"])
        if "emitter" in el:
            ob["is_emitter"] = True
            ob.data.materials.append(_emission(key + "_em", el["emitter"]["radiance"]["value"]))
        elif "bsdf" in el:
            ob.data.materials.append(_material(key + "_mat", el["bsdf"]))
    s = d["sensor"]
    M = np.array(s["to_world"])
    origin, direction = Vector(M[:3, 3]), Vector(M[:3, 2])
    cam = bpy.data.cameras.new("cam")
    cam.sensor_fit = "HORIZONTAL"
    cam.angle = math.radians(float(s.get("fov", 45.0)))
    cam.clip_start = 0.01
    co = bpy.data.objects.new("cam", cam)
    sc.collection.objects.link(co)
    co.location = origin
    co.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    sc.camera = co
    W, H = int(s["film"]["width"]), int(s["film"]["height"])
    r = sc.render
    r.engine = "CYCLES"
    r.resolution_x, r.resolution_y, r.resolution_percentage = W, H, 100
    sc.cycles.device = "CPU"
    r.threads_mode = "FIXED"                           # leave cores to other jobs (AVOCADO_CYCLES_THREADS, default 8)
    r.threads = int(__import__("os").environ.get("AVOCADO_CYCLES_THREADS", "8"))
    sc.cycles.samples = int(s["sampler"]["sample_count"])
    sc.cycles.use_denoising = False
    sc.cycles.use_adaptive_sampling = False
    depth = int(d.get("integrator", {}).get("img", {}).get("max_depth", 6))
    sc.cycles.max_bounces = depth
    for b in ("diffuse", "glossy", "transmission", "volume"):
        setattr(sc.cycles, f"{b}_bounces", depth)
    sc.cycles.pixel_filter_type = "BOX"
    sc.cycles.filter_width = 1.0
    sc.cycles.seed = int(d.get("_seed", 0))
    sc.view_settings.view_transform = "Standard"
    r.image_settings.file_format = "OPEN_EXR"
    r.image_settings.color_depth = "32"
    return W, H


def _render(path, W, H):
    sc = bpy.context.scene
    sc.render.filepath = path
    bpy.ops.render.render(write_still=True)
    im = bpy.data.images.load(path)
    px = np.empty(W * H * 4, np.float32)
    im.pixels.foreach_get(px)
    bpy.data.images.remove(im)
    return px.reshape(H, W, 4)[::-1, :, :3]


def position_pass():
    """Every surface emits its world position; black background; crisp pixel centres (Mitsuba's position AOV)."""
    m = bpy.data.materials.new("pos")
    m.use_nodes = True
    nt = m.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    geo = nt.nodes.new("ShaderNodeNewGeometry")
    em = nt.nodes.new("ShaderNodeEmission")
    nt.links.new(geo.outputs["Position"], em.inputs["Color"])
    nt.links.new(em.outputs[0], out.inputs["Surface"])
    for ob in bpy.context.scene.objects:
        if ob.type == "MESH":
            if ob.get("is_emitter"):
                ob.hide_render = True
                continue
            ob.data.materials.clear()
            ob.data.materials.append(m)
    sc = bpy.context.scene
    sc.world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.0
    sc.cycles.samples = 4
    sc.cycles.filter_width = 0.01
    sc.cycles.max_bounces = 0
    sc.view_settings.view_transform = "Standard"


def main(scene_json, out_npy):
    d = json.loads(open(scene_json).read())
    _clear()
    W, H = build(d)
    rgb = _render(out_npy.replace(".npy", "_rgb.exr"), W, H)
    position_pass()
    pos = _render(out_npy.replace(".npy", "_pos.exr"), W, H)
    img = np.concatenate([rgb, np.zeros((H, W, 1), np.float32), pos], axis=2)
    np.save(out_npy, img.astype(np.float32))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
