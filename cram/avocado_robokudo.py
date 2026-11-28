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
    import os
    if os.environ.get("AVOCADO_LOOK_DIR"):            # the rendered frame, for inspection
        import cv2
        n = len([f for f in os.listdir(os.environ["AVOCADO_LOOK_DIR"]) if f.startswith("look_")])
        cv2.imwrite(os.path.join(os.environ["AVOCADO_LOOK_DIR"], f"look_{n:02d}.png"), cas.color_image)
        out["camera"] = str(cas.camera_observation.camera.name)
    return out
