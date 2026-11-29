"""Scene templates for meal-preparation episodes at one counter (user decisions 2026-11-29): a small set of
arrangements that realise the best practices of scene arrangement, optimised per robot design, so that the context
and the task are as easy to perceive and to act on as possible.

Best practices (the ontology module states them as placement norms; numbers from the twin's measurements):
  P1  the work place lies in front of the robot, in its region of highest dexterity (both arms reach it in their
      use orientations)
  P2  everything is perceivable from the working stance (one head pose; not occluded by items or the parked arms)
  P3  everything is reachable from the working stance; base motion is allowed but costs more than arm motion
      (full-body control, plan_running.NaturalMotionExecutor)
  P4  objects never obstruct actions: gaps between items larger than the planner's margins, nothing in a swept volume
  P5  tools are placed for use: on raised holders, handle towards the hand that takes them, approach from above
  P6  the arrangement follows the task sequence and the division of the hands: the holding hand (left) holds and
      receives, the tool hand (right) cuts, scoops and peels; staging on the holding side, tools on the tool side
  P7  a tool-changer arm gets one station beside the work place on its side, carrying exactly the design's tools
  P8  everything rests stably at time 0, nothing interpenetrates, the counter's front edge stays free
  P9  one template per kind of episode; a design overlay changes only what the design needs (its stations)
  P10 a template is used only after it passes the checks (clearance at rest, reach of every pick / place pose
      with collision avoidance, visibility)
  P11 the board is sized and oriented for a robot, which is clumsier than a person (bulkier grippers, coarser pose
      estimates, planner margins: 3-5 cm between things where a person needs 1-2 cm): at least 0.45 m across x
      0.30 m deep, the long side ACROSS so the holding hand (left half) and the tool hand (right half) work side by
      side; zones on the board: a cutting area in the centre (~0.25 x 0.20 m), a result strip at the back for quarters
      and pieces with gripper clearance between them, a seed corner front right; slices go straight to the plate
      (they do not fit on any board with regrasp gaps: 8 slices x ~65 mm); the board is fixed against sliding.
      Budget (DERIVED from the twin's models, ILLUSTRATIVE where noted): fruit 94 x 65 mm; holding hand ~70 mm beyond
      the fruit each side (Franka Hand ~0.2 m wide); knife entry 50 mm before the fruit; quarters lifted one by one
      ~175 x 150 mm; seed ~40 x 40 mm; planner margin 15 mm.
  P12 height and bulk grow outwards: low and flat items near the work place and in front, larger and taller items at
      the back and the sides (the tool-changer stations, ~0.17 m with their tools, at the back corners), so they
      neither hide items from the head camera, which looks down over the robot's front, nor stand in the arms'
      approach from above. Check: along every line of sight from the camera to an item, no item in front of it rises
      above that line; item heights do not decrease with distance from the work place.
  P13 working height suits the robot: the work surface relative to the shoulders and the head camera (counter height,
      lift setting) gives a collision-free start posture, reach in the use orientations and a steep enough view;
      chosen in investigation setups, given in a kitchen and compensated by the lift (and the base).
  P14 approach direction is chosen for the lowest expected failure under the robot's belief (Bayesian risk). In
      perception-guided manipulation under uncertainty a grasp from the side lets the robot SEE how close the hand is:
      the closing distance runs across the image instead of along the camera's depth axis (the noisiest direction),
      and the hand does not cover the object (user, 2026-11-29). Measured at CT1's stance: towards the avocado, an
      approach from above is 26 deg off the line of sight (mostly depth), from the right side 88 deg (in the image
      plane), from the front 64 deg. The layout keeps every item's approach side free (lateral clearance) and in view.
      A heuristic: the twin compares approach directions by expected failure over the belief.
  P15 end-state comfort: an item lies and is oriented so that the grasp taken at pick-up ends, at its use, in a
      comfortable posture (away from joint limits, no regrasp): the knife's handle points to the tool hand, its blade
      such that the grasp from the holder is already the cutting grasp.
  P16 dexterity and controllability of tool use: the tool's working point (blade, spoon bowl) lies where the arm has
      high manipulability and can exert and control force in the task direction (down for cutting, along the skin for
      scooping); the work place is placed for the tool hand's best tool-use region, not only for reach.
  Measures for P13-P16: collision-free start, reach per approach (from above, from the side, use pose), joint-limit
  margin and manipulability at pick and use poses, force transmission in the task direction, expected failure
  probability over the belief (mental simulation).

Coordinates: the work frame W is the board's centre on the counter (x away from the robot, y to its left); a place
is (dx, dy) from W and a height above the counter.
"""
from __future__ import annotations

# zones of the counter, relative to W (x from, x to, y from, y to), for documentation, checks and the ontology
ZONES = {
    "work_place": ((-0.16, 0.16), (-0.24, 0.24)),           # the board (across, robot-sized: P11)
    "tool_zone_right": ((-0.08, 0.32), (-0.62, -0.29)),     # behind the front band: the right arm's reach (x >= 2.38)     # the tool hand's tools and its tool-changer station
    "staging_left": ((-0.16, 0.30), (0.29, 0.62)),          # results: the plate, halves put aside; left station
    "supply_back": ((0.20, 0.32), (-0.28, 0.28)),           # ingredients waiting (the lemon)
    "free_front": ((-0.20, -0.16), (-0.70, 0.70)),          # the counter's front strip: nothing
}

TEMPLATES = {
    # CT1: one fruit, dual-arm preparation, right-handed tool use (the avocado meal)
    "CT1_dual_arm_prep": dict(
        description="one counter; a robot-sized board across in front (cutting area, result strip, seed corner); "
                    "knife and spoon on raised holders right of the board; the plate and the half put aside left; the "
                    "lemon in the supply strip behind; tool-changer stations per design",
        board=dict(size=(0.32, 0.48, 0.04),             # depth (x), width across (y), thickness
                   zones={"cutting_area": ((-0.10, 0.10), (-0.13, 0.13)),
                          "result_strip": ((0.10, 0.16), (-0.22, 0.22)),
                          "seed_corner": ((-0.16, -0.08), (-0.24, -0.16))}),
        places={  # item: (zone, dx, dy, height of the placing surface above the counter, hand)
            "board": ("work_place", 0.0, 0.0, 0.0, None),
            "knife_holder": ("tool_zone_right", -0.02, -0.45, 0.0, "right"),
            "knife": ("tool_zone_right", -0.02, -0.45, 0.045, "right"),        # lies on the holder, blade along y
            "spoon_holder": ("tool_zone_right", 0.12, -0.45, 0.0, "right"),
            "spoon": ("tool_zone_right", 0.12, -0.45, 0.045, "right"),
            "seed_drop": ("work_place", -0.12, -0.20, 0.04, "right"),         # the seed corner of the board
            "plate": ("staging_left", 0.0, 0.48, 0.0, "right"),              # slices and halves are served here
            "half_aside": ("staging_left", 0.20, 0.40, 0.0, "left"),   # P6: the holding hand receives
            "lemon": ("supply_back", 0.26, -0.16, 0.0, "right"),
        },
        overlays={  # robot design -> tool-changer stations: tool -> (zone, dx, dy) of its slot
            "hybrid": {"probe": ("tool_zone_right", 0.27, -0.52), "gripper": ("tool_zone_right", 0.27, -0.38)},
            "toolchanger": {"probe": ("tool_zone_right", 0.27, -0.52), "gripper": ("tool_zone_right", 0.27, -0.38),
                            "finray": ("staging_left", 0.22, 0.56)},
            "hands": {},
        },
        holder=dict(size=(0.09, 0.30, 0.045), color=(0.55, 0.40, 0.25)),     # wooden blocks the tools lie on
        station=dict(post=(0.09, 0.09, 0.03), slot_height=0.10),
        plate=dict(radius=0.12),
    ),
}


def layout(template="CT1_dual_arm_prep", design="hybrid", work=(2.40, 2.22)):
    """World positions of a template for a robot design: places (x, y, height above the counter) and slots."""
    t = TEMPLATES[template]
    wx, wy = work
    places = {k: (wx + dx, wy + dy, h) for k, (_, dx, dy, h, _) in t["places"].items()}
    slots = {k: (wx + dx, wy + dy) for k, (_, dx, dy) in t["overlays"].get(design, {}).items()}
    return dict(template=template, design=design, work=work, places=places, slots=slots, holder=t["holder"],
                station=t["station"], board=t["board"], plate=t.get("plate"))
