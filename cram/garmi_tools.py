"""End effectors and tool exchange for the avocado meal at the countertop (user decision 2026-11-28: compare three
GARMI variants; the PR2 lab is the fourth, unchanged case).

  pr2          PR2 grippers; the knife and the spoon are grasped (as before)
  hands        two dexterous five-finger hands (Fourier 6-DoF); knife and spoon are grasped like by a person
  hybrid       left: Fin Ray soft gripper (fixed); right: tool changer with a rack of tools
  toolchanger  tool changers on both arms; the left arm couples a Fin Ray module before it holds anything

Tools of the changer rack (right arm): squeeze probe (force-sensing plunger with a 30 mm silicone-padded disc; until
2026-11-28 a hemispherical 8 mm tip, which could not press bruise-safely: food/end_effector.py), knife
(the lab's knife on a tool plate), spoon (on a tool plate), gripper module (a parallel gripper on a tool plate, for
twisting the halves apart and squeezing the lemon). Left arm in 'toolchanger': Fin Ray module. A tool lies in its rack
slot; equipping it is the move to the slot and the coupling (a rigid attachment to the arm's tool frame), unequipping
the move back and the release. Coupling, like grasping in this twin, is kinematic: no contact forces.

Rack slots: the knife slot and the spoon slot are the lab's knife rest and spoon home (so the existing lay-down and
pick-up motions serve as unequip and equip); probe and gripper module have their own slots, from the reach map.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

VARIANTS = ("pr2", "hands", "hybrid", "toolchanger")
CHANGER = {"pr2": set(), "hands": set(), "hybrid": {"right"}, "toolchanger": {"left", "right"}}


def tool_world(name, parts):
    """A tool body: a tool plate (63 mm, 15 mm) plus box / cylinder / sphere parts in the tool frame (z along the
    approach, the plate at z = -0.0734, the arm's tool frame at 0). parts: [(kind, size, xyz, rgb)]."""
    from avocado_world import rgb_color
    from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
    from semantic_digital_twin.world import World
    from semantic_digital_twin.world_description.geometry import Box, Cylinder, Scale, Sphere
    from semantic_digital_twin.world_description.shape_collection import ShapeCollection
    from semantic_digital_twin.world_description.world_entity import Body
    try:
        from krrood_spatial_math.spatial_types import HomogeneousTransformationMatrix
    except ImportError:
        from semantic_digital_twin.spatial_types.spatial_types import HomogeneousTransformationMatrix
    shapes, coll = [], []
    parts = [("cyl", (0.0315, 0.015), (0, 0, -0.066), (0.72, 0.73, 0.75))] + list(parts)
    for kind, size, xyz, rgb in parts:
        T = HomogeneousTransformationMatrix.from_xyz_rpy(*xyz)
        if kind == "box":
            s = Box(origin=T, scale=Scale(*size), color=rgb_color(*rgb))
        elif kind == "cyl":
            s = Cylinder(origin=T, width=2 * size[0], height=size[1], color=rgb_color(*rgb))
        else:
            s = Sphere(origin=T, radius=size[0], color=rgb_color(*rgb))
        shapes.append(s)
    body = Body(name=PrefixedName(name), visual=ShapeCollection(shapes),
                collision=ShapeCollection([Box(origin=HomogeneousTransformationMatrix.from_xyz_rpy(0, 0, -0.03),
                                               scale=Scale(0.063, 0.063, 0.08))]))
    w = World()
    with w.modify_world():
        w.add_kinematic_structure_entity(body)
    return w


TOOLS = {
    # redesigned 2026-11-28 (user decision): a 30 mm disc with an 8 mm silicone pad on the load cell; the pad's face lies
    # where the first probe's 8 mm hemispherical tip ended (z = 0.020), so the squeeze motions are unchanged
    "probe": [("cyl", (0.012, 0.06), (0, 0, -0.029), (0.25, 0.26, 0.28)),
              ("cyl", (0.015, 0.006), (0, 0, 0.007), (0.62, 0.63, 0.65)),
              ("cyl", (0.015, 0.008), (0, 0, 0.016), (0.93, 0.55, 0.30))],
    "gripper": [("box", (0.20, 0.055, 0.05), (0, 0, -0.035), (0.92, 0.92, 0.92)),
                ("box", (0.018, 0.012, 0.05), (0, 0.03, 0.012), (0.2, 0.2, 0.22)),
                ("box", (0.018, 0.012, 0.05), (0, -0.03, 0.012), (0.2, 0.2, 0.22))],
    "finray": [("box", (0.20, 0.055, 0.05), (0, 0, -0.035), (0.92, 0.92, 0.92)),
               ("box", (0.022, 0.012, 0.06), (0, 0.03, 0.017), (0.30, 0.55, 0.85)),
               ("box", (0.022, 0.012, 0.06), (0, -0.03, 0.017), (0.30, 0.55, 0.85))],
}


@dataclass
class EndEffectors:
    variant: str
    held: dict = field(default_factory=lambda: {"left": None, "right": None})   # tool name per arm
    bodies: dict = field(default_factory=dict)                                  # tool name -> body
    slots: dict = field(default_factory=dict)                                   # tool name -> world 4x4 in the rack
    log: list = field(default_factory=list)

    @property
    def changer(self):
        return CHANGER[self.variant]

    def spawn(self, world, slots):
        """Put the changer tools into their rack slots (tool frame pose in the slot: approach straight down)."""
        try:
            from krrood_spatial_math.spatial_types import HomogeneousTransformationMatrix
        except ImportError:
            from semantic_digital_twin.spatial_types.spatial_types import HomogeneousTransformationMatrix
        need = []
        if "right" in self.changer:
            need += ["probe", "gripper"]
        if "left" in self.changer:
            need += ["finray"]
        for name in need:
            T = np.asarray(slots[name], float)
            world.merge_world_at_pose(tool_world(f"tool_{name}", TOOLS[name]),
                                      HomogeneousTransformationMatrix(T, reference_frame=world.root))
            self.bodies[name] = world.get_body_by_name(f"tool_{name}")
            self.slots[name] = T
        return need
