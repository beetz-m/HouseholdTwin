"""The world of the avocado meal for GARMI: a single countertop and only what the meal needs (user decision
2026-11-28: GARMI's upper body on a compact omnidirectional base; the world is one countertop, not an apartment; only
the items the meal needs, placed so the robot reaches them easily, with the work place in front of it).

The board keeps the apartment lab's coordinates (X, Y of avocado_pr2_demo), so the fruit, cut and seed geometry and
every motion target of the avocado code stay as they are; the counter is built around it. Layout (world frame, x away
from the robot, y to its left; counter front edge at COUNTER_FRONT_X):
  - cutting board, the work place: straight in front of the robot, between its two arms
  - knife: in the right hand (the cutting hand), as in the apartment lab
  - spoon: right of the board, where the right hand lays the knife down and takes the spoon
  - lemon: right front, beside the knife rest
  - plate: left of the board (serving), bowl for the seed: left front
Positions of the side items come from the reach measured with cram/garmi_reach.py (data/garmi_reach.json); see
ITEMS below.

    from counter_world import counter_with_garmi
"""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
URDF = HERE / "robots/garmi_hybrid/garmi_hybrid.urdf"

COUNTER_TOP = float(os.environ.get("GARMI_COUNTER_TOP", "0.90"))                      # standard kitchen worktop height (DIN EN 1116 range 0.85-0.95; here 0.90)
# the BWS layout (2026-11-29, measured with cram/bws_physics.py): the counter's front edge 0.20 m from the board (X 2.4;
# the board's near edge 0.03 m inside the counter) and the base 0.15 m further back than at first, so that GARMI's body
# clears the worktop (29 mm) and the cabinet (52 mm) with the arms parked and the lift at mid height, and the arms still
# reach the board; looking at the board needs a step back (avocado_kitchen WORK_POSE 'look')
COUNTER_FRONT_X = float(os.environ.get("GARMI_COUNTER_FRONT_X", "2.20"))
COUNTER_SIZE = (0.65, 1.40, COUNTER_TOP)  # depth (x), width (y), height (z)
WORKTOP_THICKNESS = 0.04                # oak worktop slab on the cabinet (the apartment's kitchen; ILLUSTRATIVE)
BASE_GAP = 0.04                        # between the base's front face and the counter
BASE_HALF = 0.26                        # half the compact base's size (garmi_compact.BASE_SIZE)


BASE_DX = float(os.environ.get("GARMI_BASE_DX", "-0.15"))   # shift of the base from its default (front edge, centred on the
BASE_DY = float(os.environ.get("GARMI_BASE_DY", "0"))   # board): tuning the work place into the arms' best region


def base_xy(board_y):
    return (COUNTER_FRONT_X - BASE_GAP - BASE_HALF + BASE_DX, board_y + BASE_DY)


def _box_world(name, size, rgb):
    from avocado_world import rgb_color
    from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
    from semantic_digital_twin.world import World
    from semantic_digital_twin.world_description.geometry import Box, Scale
    from semantic_digital_twin.world_description.shape_collection import ShapeCollection
    from semantic_digital_twin.world_description.world_entity import Body
    body = Body(name=PrefixedName(name), visual=ShapeCollection([Box(scale=Scale(*size), color=rgb_color(*rgb))]),
                collision=ShapeCollection([Box(scale=Scale(*size))]))
    w = World()
    with w.modify_world():
        w.add_kinematic_structure_entity(body)
    return w


def counter_with_garmi(board_xy, torso=None):
    """World: a root, the countertop and GARMI (compact base) on an omni drive facing the counter (+x)."""
    from semantic_digital_twin.adapters.urdf import URDFParser
    from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
    from semantic_digital_twin.world import World
    from semantic_digital_twin.world_description.connections import OmniDrive
    from semantic_digital_twin.world_description.world_entity import Body
    try:
        from krrood_spatial_math.spatial_types import HomogeneousTransformationMatrix
    except ImportError:
        from semantic_digital_twin.spatial_types.spatial_types import HomogeneousTransformationMatrix
    if not URDF.is_file():
        raise SystemExit(f"{URDF} missing: run cram/garmi_compact.py (with the ROS workspace sourced)")
    world = World()
    with world.modify_world():
        world.add_kinematic_structure_entity(Body(name=PrefixedName("map")))
    # built like the EASE apartment's kitchen (photos, cram/appearance.py): a 40 mm oak worktop on an anthracite cabinet
    d, w, h = COUNTER_SIZE
    t = WORKTOP_THICKNESS
    cabinet = _box_world("counter_cabinet", (d, w, h - t), (0.21, 0.21, 0.205))
    world.merge_world_at_pose(cabinet, HomogeneousTransformationMatrix.from_xyz_rpy(
        COUNTER_FRONT_X + d / 2, board_xy[1], (h - t) / 2, reference_frame=world.root))
    counter = _box_world("countertop", (d, w, t), (0.66, 0.46, 0.27))
    world.merge_world_at_pose(counter, HomogeneousTransformationMatrix.from_xyz_rpy(
        COUNTER_FRONT_X + d / 2, board_xy[1], h - t / 2, reference_frame=world.root))
    garmi = URDFParser.from_file(str(URDF)).create_world()
    bx, by = base_xy(board_xy[1])
    with world.modify_world():
        drive = OmniDrive.create_with_dofs(parent=world.root, child=garmi.root, world=world)
        world.merge_world(garmi, drive)
        drive.origin = HomogeneousTransformationMatrix.from_xyz_rpy(bx, by, 0, reference_frame=world.root)
    return world


def garmi_arms(g):
    """(left, right) arm annotations of a Garmi (the class has no left_arm/right_arm properties)."""
    from semantic_digital_twin.robots.garmi import GarmiLeftArm, GarmiRightArm
    left = next(a for a in g.all_arms if isinstance(a, GarmiLeftArm))
    right = next(a for a in g.all_arms if isinstance(a, GarmiRightArm))
    return left, right

