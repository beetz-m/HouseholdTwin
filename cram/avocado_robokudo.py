"""RoboKudo perception in the avocado lab (research workbench plan W4, goal G2): the robot looks at the counter through
its own head camera and a RoboKudo analysis engine answers what the scenario needs to see.

The camera image comes from RoboKudo's ray-tracing camera interface over the lab's semantic digital twin world
(robokudo.io.ray_tracing_camera_interface, RuntimeRobotWorldSource: the robot's default camera). The pipeline is
RoboKudo's tabletop flow (image preprocessor, plane, point-cloud clusters, cluster colour and pose) followed by the
avocado annotator below, which reads the rendered object image (one id per body; the avocado's pieces are one body per
tissue: skin, three flesh bands, endocarp, seed coat) and reports what is VISIBLE from the camera:
  - avocado pieces on the board and the pixels of each tissue;
  - seed coat visible in the cavity of the pitted half (scene 8's look);
  - the fruit's visible skin colour (scene 2's look, mean rendered colour of the skin pixels).

Status (2026-11-28, prototype): SIMULATION. Works: RoboKudo's ray-tracing camera renders through GARMI's head camera
(after moving CRAM's optical frame out of the head shell, place_head_camera), the pipeline ticks in the lab process,
and the segmentation sees the fruit (skin pixels, object hypotheses). Open: the colour image is uniform white (the
body-colour mode reads collision-shape colours; tint_collisions does not reach the piece meshes yet), the view is
nearly edge-on to the counter (head pose not aimed at the board), and a second look after cut/twist/spoon fails in
RoboKudo with int(None). The looks therefore test what is VISIBLE (segmentation), not image-level recognition.
Blocker found: the ray tracer intersects COLLISION geometry, and an avocado piece carries collision geometry on its
first part (the skin) only (avocado_world.spawn_piece), so the flesh bands, endocarp and seed coat are never rendered:
seed coat in the cavity (scene 8) cannot be seen. Fix options: per-part collision geometry for perception, or the
textured rendering mode over the visual meshes (needs an equal-focal pinhole camera model for GARMI's head camera).
The colours are white because the lab's appearance pass gives the textured meshes a white shape colour.

    look(k) -> dict      (inside the lab process; the lab command 'look')
"""
from __future__ import annotations

import time

import numpy as np

TISSUES = {"skin": "skin", "flesh_outer": "flesh", "flesh_middle": "flesh", "flesh_inner": "flesh",
           "endocarp": "endocarp", "seed_coat": "seed coat", "testa": "seed coat"}


def _tissue(name: str):
    n = name.lower()
    for key, t in TISSUES.items():
        if key in n:
            return t
    return None


def _avocado_annotator():
    from py_trees.common import Status
    from robokudo.annotators.core import BaseAnnotator
    from robokudo.cas import CASViews

    class AvocadoLookAnnotator(BaseAnnotator):
        """What of the avocado the camera sees: pixels per piece and tissue (from the rendered object image)."""

        def __init__(self, name="AvocadoLook"):
            super().__init__(name)
            self.result = {}

        def update(self):
            cas = self.get_cas()
            ids = cas.get(CASViews.OBJECT_IMAGE)
            world = cas.ground_truth_world_ref
            rgb = cas.color_image
            ks = world.kinematic_structure          # segmentation value = index into the kinematic structure
            count = {}
            colour = {}
            uniq, n = np.unique(ids, return_counts=True)
            for u, c in zip(uniq, n):
                if u < 0:
                    continue
                b = ks[int(u)]
                nm = str(b.name)
                if "avocado" not in nm and not any(k in nm for k in TISSUES):
                    continue
                t = _tissue(nm) or "other"
                count.setdefault(nm, 0)
                count[nm] += int(c)
                m = ids == u
                colour[nm] = rgb[m].reshape(-1, 3).mean(0).round(1).tolist()
            tissues = {}
            for nm, c in count.items():
                t = _tissue(nm) or "other"
                tissues[t] = tissues.get(t, 0) + c
            self.result = dict(bodies=count, tissues=tissues, colours=colour,
                               seed_coat_visible=tissues.get("seed coat", 0) > 30)
            return Status.SUCCESS

    return AvocadoLookAnnotator()


CAMERA_FORWARD_M = float(__import__("os").environ.get("GARMI_CAMERA_FORWARD", "0.15"))


def place_head_camera(world, forward=CAMERA_FORWARD_M):
    """CRAM's GarmiCamera puts the optical frame at the origin of the 'head' link (semantic_digital_twin/robots/garmi.py
    setup_default_configuration_in_world_below_robot_root: no translation), inside the head shell, so a rendered frame
    shows the shell's inside. Move it forward along the optical axis to the face, once per world (twin-side fix;
    an upstream issue for the fork)."""
    from semantic_digital_twin.robots.robot_parts import Camera
    try:
        from krrood_spatial_math.spatial_types import HomogeneousTransformationMatrix
    except ImportError:
        from semantic_digital_twin.spatial_types.spatial_types import HomogeneousTransformationMatrix
    if getattr(world, "_avocado_camera_placed", False):
        return
    for cam in world.get_semantic_annotations_by_type(Camera):
        from semantic_digital_twin.world_description.connections import FixedConnection
        con = cam.root.parent_connection
        M = con.origin.to_np().copy()
        M[:3, 3] += M[:3, 2] * forward               # along the optical z axis (= the head's forward x)
        parent = con.parent
        with world.modify_world():                   # a fixed connection's origin is immutable: replace the connection
            world.remove_connection(con)
            world.add_connection(FixedConnection(parent=parent, child=cam.root,
                                                 parent_T_connection_expression=HomogeneousTransformationMatrix(
                                                     data=M, reference_frame=parent, child_frame=cam.root)))
    world._avocado_camera_placed = True


def tint_collisions(world):
    """The ray tracer's body-colour mode colours a body by its first collision shape; the twin's collision shapes carry
    no colour, so every body renders white. Give each collision shape its body's first visual colour (render
    preparation only; geometry unchanged)."""
    n = 0
    for b in world.bodies:
        vis, col = getattr(b, "visual", None), getattr(b, "collision", None)
        if not vis or not col or len(vis) == 0 or len(col) == 0:
            continue
        c = getattr(vis[0], "color", None)
        if c is None:
            continue
        for shp in col:
            try:
                shp.color = c
                n += 1
            except Exception:  # noqa: BLE001 - immutable shapes stay white
                pass
    return n


def look(k, min_pixels=30, target=None) -> dict:
    """``target``: a body-name prefix (e.g. avocado_half_a_pitted) whose tissues the look is about; the others (the pit
    lying on the board, the other half) are reported but do not count."""
    """Run the RoboKudo pipeline once on the lab's world through the robot's head camera."""
    import robokudo.world as rkw
    from py_trees.common import Status
    from robokudo.utils.tree import setup_with_descendants_on_behavior
    from robokudo.annotators.cluster_color import ClusterColorAnnotator
    from robokudo.annotators.collection_reader import CollectionReaderAnnotator
    from robokudo.annotators.image_preprocessor import ImagePreprocessorAnnotator
    from robokudo.annotators.plane import PlaneAnnotator
    from robokudo.annotators.pointcloud_cluster_extractor import PointCloudClusterExtractor
    from robokudo.descriptors.camera_configs.config_ray_tracing import (RayTracingCameraConfiguration,
                                                                        RuntimeRobotWorldSource)
    from robokudo.descriptors.factories.cr_descriptor_factory import CollectionReaderDescriptorFactory
    from robokudo.idioms import pipeline_init
    from robokudo.pipeline import Pipeline

    t0 = time.time()
    place_head_camera(k.world)
    # the world's ray tracer (a cached property) adds new bodies to its scene but never removes dropped ones (an
    # avocado piece replaced by its next state): a ray then hits a body without an index (int(None) in
    # raytracer.create_segmentation_and_depth). A fresh ray tracer per look (upstream issue; twin-side workaround)
    k.world.__dict__.pop("ray_tracer", None)
    k._tinted = tint_collisions(k.world)
    rkw.set_world(k.world)
    cfg = CollectionReaderDescriptorFactory.create_descriptor(RayTracingCameraConfiguration.registry_name,
                                                              source=RuntimeRobotWorldSource())
    plane = PlaneAnnotator.Descriptor()
    plane.parameters.distance_threshold = 0.01
    avo = _avocado_annotator()
    seq = Pipeline("AvocadoLook")
    seq.add_children([pipeline_init(), CollectionReaderAnnotator(descriptor=cfg),
                      ImagePreprocessorAnnotator("ImagePreprocessor"), avo, PlaneAnnotator(descriptor=plane),
                      PointCloudClusterExtractor(), ClusterColorAnnotator()])     # the look first: a scene without
                                                                                    # clusters still answers it
    # ticked here (robokudo.utils.tree_execution imports the ROS visualiser, whose cv_bridge needs numpy 1); the
    # blackboard as robokudo.garden.grow_tree sets it up, without the GUI
    from py_trees.blackboard import Blackboard
    from robokudo.annotators.outputs import AnnotatorOutputPerPipelineMap
    bb = Blackboard()
    bb.set("annotator_output_pipeline_map_visualized", AnnotatorOutputPerPipelineMap())
    bb.set("annotator_output_pipeline_map_buffer", AnnotatorOutputPerPipelineMap())
    bb.set("pipeline_trigger", False)
    setup_with_descendants_on_behavior(seq)
    status = Status.RUNNING
    while time.time() - t0 < 60.0:                  # annotators compute in threads: tick until the sequence ends
        seq.tick_once()
        status = seq.status
        if status != Status.RUNNING:
            break
        time.sleep(0.05)
    cas = seq.cas
    from robokudo.types.scene import ObjectHypothesis
    hyps = cas.filter_annotations_by_type(ObjectHypothesis)
    failed = [c.name for c in seq.iterate() if getattr(c, "status", None) == Status.FAILURE]
    out = dict(status=str(status), failed=failed, seconds=round(time.time() - t0, 1), object_hypotheses=len(hyps),
               image=list(cas.color_image.shape[:2]), **avo.result)
    if target and "bodies" in out:
        tt = {}
        for nm, c in out["bodies"].items():
            if nm.startswith(target):
                t = _tissue(nm) or "other"
                tt[t] = tt.get(t, 0) + c
        out["target"], out["target_tissues"] = target, tt
        out["seed_coat_visible"] = tt.get("seed coat", 0) > min_pixels
    k.last_look = out
    k.last_look_rgb = cas.color_image
    k._last_cas = cas
    import os
    if os.environ.get("AVOCADO_LOOK_DIR"):            # the rendered frame, for inspection
        import cv2
        n = len([f for f in os.listdir(os.environ["AVOCADO_LOOK_DIR"]) if f.startswith("look_")])
        cv2.imwrite(os.path.join(os.environ["AVOCADO_LOOK_DIR"], f"look_{n:02d}.png"), cas.color_image)
        out["camera"] = str(cas.camera_observation.camera.name)
    return out


# %% RoboKudo queries: detect / examine an Avocado, answered as robokudo_msgs Query results, fed into the SDT
PIECE_PREFIXES = ("avocado_whole", "avocado_half_a_pitted", "avocado_half_a", "avocado_half_b", "avocado_quarter_",
                  "avocado_seed", "avocado_half_a_slice_", "avocado_half_b_slice_")
MEASURE_SD_MM = 2.0          # partial view of the fruit from the head camera (ILLUSTRATIVE; the ray tracer's depth is exact)


def _piece_of(body_name: str):
    """the piece a body belongs to (body names are '<piece tag>_<part>')"""
    for pre in PIECE_PREFIXES:
        if body_name.startswith(pre):
            rest = body_name[len(pre):]
            if pre.endswith("_"):                   # numbered pieces: avocado_quarter_3_skin -> avocado_quarter_3
                return pre + rest.split("_")[0]
            return pre
    return None


def _points(cas, mask):
    """world points of the masked pixels (depth along the optical axis, pinhole back-projection)"""
    obs = cas.camera_observation
    K = np.asarray(obs.effective_camera_model.intrinsic_matrix)
    depth = np.asarray(cas.depth_image, float) / 1000.0
    v, u = np.nonzero(mask & (depth > 0))
    z = depth[v, u]
    x = (u - K[0, 2]) / K[0, 0] * z
    y = (v - K[1, 2]) / K[1, 1] * z
    P = np.c_[x, y, z, np.ones_like(z)]
    W = obs.world_T_camera.to_np() @ P.T
    return W[:3].T


def measure_pieces(cas, board_z=None):
    """per visible avocado piece: pixels, centre, extent along its main axis on the board (length) and across (width),
    height, from the segmentation and the depth image"""
    from robokudo.cas import CASViews
    ids = np.asarray(cas.get(CASViews.OBJECT_IMAGE))
    ks = cas.ground_truth_world_ref.kinematic_structure
    groups = {}
    for u in np.unique(ids):
        if u < 0:
            continue
        piece = _piece_of(str(ks[int(u)].name))
        if piece:
            groups.setdefault(piece, []).append(int(u))
    out = {}
    for piece, us in groups.items():
        mask = np.isin(ids, us)
        P = _points(cas, mask)
        if len(P) < 20:
            continue
        c = P.mean(0)
        xy = P[:, :2] - c[:2]
        w, V = np.linalg.eigh(np.cov(xy.T))
        major, minor = V[:, 1], V[:, 0]
        pl, pw = xy @ major, xy @ minor
        out[piece] = dict(pixels=int(mask.sum()), centre=c.round(4).tolist(), axis=major.round(3).tolist(),
                          length_mm=round(1e3 * float(np.ptp(pl)), 1), width_mm=round(1e3 * float(np.ptp(pw)), 1),
                          height_mm=round(1e3 * float(np.ptp(P[:, 2])), 1))
        if board_z is not None:                      # a fruit lying on the board: its top is one diameter above it
            out[piece]["top_above_board_mm"] = round(1e3 * (float(P[:, 2].max()) - board_z), 1)
    return out


def _board_z(k, cas):
    """the board's surface height: RoboKudo's plane annotation (support plane in world z) if it found one, else the
    kitchen's known board top"""
    try:
        from robokudo.types.annotation import Plane
        planes = cas.filter_annotations_by_type(Plane)
        if planes:
            obs = cas.camera_observation
            a, b, c, d = planes[0].model                      # camera frame: a x + b y + c z + d = 0
            n = np.array([a, b, c], float)
            p0 = -d * n / (n @ n)                             # a point on the plane, camera frame
            W = obs.world_T_camera.to_np()
            return float((W @ np.r_[p0, 1.0])[2])
    except Exception:  # noqa: BLE001 - no plane: the known board top
        pass
    return float(k.top)


def query(k, goal) -> object:
    """Answer a robokudo_msgs Query goal (query 'detect' or 'examine', obj.type 'Avocado' or an avocado piece type)
    with RoboKudo's pipeline through the robot's head camera; return a Query.Result. 'examine' also updates the
    avocado's SDT node (belief) with the measured size."""
    from geometry_msgs.msg import PoseStamped
    from robokudo_msgs.action import Query
    from robokudo_msgs.msg import ObjectDesignator, ShapeSize
    r = look(k)                                      # RoboKudo pipeline (sets k._last_cas)
    cas = k._last_cas
    # the fruit lies on the cutting board, not on the support plane RoboKudo finds (the counter top, 0.04 m lower):
    # the reference is the board's top surface (the kitchen's model); the plane is reported for comparison
    pieces = measure_pieces(cas, board_z=float(k.top))
    plane_z = _board_z(k, cas)
    want = goal.obj.type or "Avocado"
    kinds = {"Avocado": None, "AvocadoHalf": ("half",), "AvocadoQuarter": ("quarter",), "AvocadoSlice": ("slice",),
             "AvocadoSeed": ("seed",)}.get(want, None)
    res = Query.Result()
    hits = []
    for piece, m in pieces.items():
        kind = ("seed" if piece == "avocado_seed" else "quarter" if "quarter" in piece else
                "slice" if "slice" in piece else "whole" if piece == "avocado_whole" else "half")
        if kinds is not None and kind not in kinds:
            continue
        if want == "Avocado" and kind == "seed":
            continue
        od = ObjectDesignator()
        od.uid, od.type = piece, want if want != "Avocado" else ("Avocado" if kind == "whole" else
                                                                  f"Avocado{kind.capitalize()}")
        od.location = goal.obj.location or "cutting_board"
        ps = PoseStamped()
        ps.header.frame_id = "map"
        ps.pose.position.x, ps.pose.position.y, ps.pose.position.z = map(float, m["centre"])
        ps.pose.orientation.w = 1.0
        od.pose, od.pose_source = [ps], [r.get("camera", "head camera")]
        if goal.query == "examine":
            ss = ShapeSize()
            ss.dimensions.x, ss.dimensions.y, ss.dimensions.z = (m["length_mm"] / 1e3, m["width_mm"] / 1e3,
                                                                 m["height_mm"] / 1e3)
            od.shape, od.shape_size = ["ellipsoid" if kind == "whole" else "segment"], [ss]
            tissues = {}
            for nm, c in r.get("bodies", {}).items():
                if nm.startswith(piece):
                    t = _tissue(nm) or "other"
                    tissues[t] = tissues.get(t, 0) + c
            od.attribute = [f"length_mm={m['length_mm']}", f"width_mm={m['width_mm']}", f"height_mm={m['height_mm']}",
                            f"top_above_board_mm={m.get('top_above_board_mm')}", f"pixels={m['pixels']}"] + [f"visible_{t.replace(' ', '_')}={n}" for t, n in tissues.items()]
            for a in goal.obj.attribute:
                if a == "seed_coat_in_cavity":
                    od.attribute.append(f"seed_coat_in_cavity={tissues.get('seed coat', 0) > 30}")
        hits.append((piece, m, od))
        res.res.append(od)
    res.numbers = [len(hits)]
    res.text_result = (f"{goal.query} {want}: {len(hits)} found by RoboKudo through the head camera "
                       f"({r.get('object_hypotheses')} object hypotheses in the scene; support plane at z "
                       f"{plane_z:.3f} m, board top {float(k.top):.3f} m)")
    k.last_query = dict(query=goal.query, type=want, found=[h[0] for h in hits],
                        measures={h[0]: h[1] for h in hits}, text=res.text_result)
    if goal.query == "examine" and k.node is not None:                 # the SDT: the avocado node's belief
        from food import avocado_belief as AB
        whole = next((m for p, m, _ in hits if p == "avocado_whole"), None)
        if whole is not None:
            obs = [AB.Observation("length_mm", dict(value=whole["length_mm"], sd=MEASURE_SD_MM), k.node.belief.time_h,
                                  "RoboKudo examine (head camera, depth)"),
                   AB.Observation("diameter_mm", dict(value=whole.get("top_above_board_mm") or whole["width_mm"],
                                               sd=MEASURE_SD_MM), k.node.belief.time_h,
                                  "RoboKudo examine (head camera, depth): top above the board")]
            k.node.perceive(obs)
            k.last_query["sdt_update"] = [o.kind for o in obs]
    return res
