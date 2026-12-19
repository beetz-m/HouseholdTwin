"""
CRAMERA interface: the apartment kitchen with the PR2 and an avocado on a cutting board, driven from the viewer.

The scene stays live. The query panel offers the operator's controls as ready-made questions (buttons; typed
requests are matched to them):

- commands: detect the avocado, squeeze it, wait two days, cut round the seed, twist the halves apart, spoon out the
  seed, reset the kitchen. A command is checked against the robot's and the avocado's state (refused with the
  reason) and queued; a worker executes the queue with PR2 motions (cram/avocado_motions.py) while the viewer follows
  the robot. Every step is predicted by mental simulation, monitored against the prediction and folded into the
  avocado's SDT node (cram/avocado_sdt.py).
- questions to the robot: what is it, how ripe, where is the seed, what can I do now, what am I doing (answered at
  once); should I squeeze it first, guacamole now or store it, what happens if I halve it now (mental simulation,
  queued).
- views: the robot's answers, its belief, its predictions, the execution monitoring, the command log, the commands
  with their availability.

The commands sit in the query attribute ``issued`` (``an(entity(cmd_x).where(cmd_x.issued == True))``): the viewer
builds every preset to word it, and only evaluating the query reads the attribute, so listing the presets does not
fire anything.

Headless test of a command sequence (CRAM main of 2026-11, cram-env):
    source /opt/ros/jazzy/setup.bash; source ~/ros_ws/install/setup.bash; source ~/.virtualenvs/cram-env/bin/activate
    CORAPLEX_VISUALIZATION=none python ~/WORK/HouseholdTwin/cram/avocado_kitchen.py --do detect,how_ripe,squeeze,cut,twist,spoon
Live CRAMERA is not available since 2026-11-06: CRAM main (cram-env) removed the cramera package and its
cramera-live bridge, and the stand-alone cramera stack (~/.virtualenvs/cramera) runs the CRAM of 2026-10-27, which has
the former plan API this script no longer uses. Without the viewer the query panel (commands, questions, views) is not offered.
"""

import argparse
from pathlib import Path
import logging
import os
import queue
import sys
import threading
import time
import traceback
from dataclasses import dataclass
from typing import ClassVar

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

from coraplex.datastructures.enums import DetectionTechnique  # noqa: E402
from coraplex.robot_plans.actions.core.misc import DetectAction  # noqa: E402
from coraplex.robot_plans.actions.core.navigation import LookAtAction, NavigateAction  # noqa: E402
from coraplex.robot_plans.actions.core.robot_body import (  # noqa: E402
    MoveTorsoAction, ParkArmsAction, SetGripperAction)
from coraplex.testing import attach_tool, setup_world  # noqa: E402
from experiments.tool_based_actions.simple_demo.demo_world import CUT_MOUNT, parse_object  # noqa: E402
try:  # the fork stack (cram-env) has krrood_spatial_math; CRAM main has it in semantic_digital_twin
    from krrood_spatial_math.spatial_types import HomogeneousTransformationMatrix, Pose  # noqa: E402
except ImportError:
    from semantic_digital_twin.spatial_types.spatial_types import HomogeneousTransformationMatrix, Pose  # noqa: E402
from semantic_digital_twin.datastructures.definitions import GripperState, TorsoState  # noqa: E402
from semantic_digital_twin.robots.pr2 import PR2  # noqa: E402
from semantic_digital_twin.semantic_annotations.semantic_annotations import CuttingKnife, Spoon  # noqa: E402

import avocado_motions as M  # noqa: E402
import avocado_agent as AG  # noqa: E402
import avocado_sdt as SDT  # noqa: E402
from plan_running import perform_steps  # noqa: E402
from food import avocado_process as PRC  # noqa: E402
from food.avocado import Avocado as AvocadoModel  # noqa: E402
import food.end_effector as EE  # noqa: E402  (end-effector terms of the process model, TW-05)
from food.avocado_lifetime import FruitClock  # noqa: E402
from avocado_pr2_demo import (BASE_XYZ, CAMERA_IMAGE, HALF_ASIDE, INSTANCE, KNIFE_REST, SEED_DROP, X, Y,  # noqa: E402
                              Live, TrueAvocado)
from avocado_world import (FRUIT_CUT_HORIZONTAL, Avocado, AvocadoMeshes, resting, spawn_board,  # noqa: E402
                           spawn_piece, surface_height_below)

logger = logging.getLogger("avocado_kitchen")

ROBOT = os.environ.get("AVOCADO_ROBOT", "hybrid")        # pr2 (apartment) | hybrid | toolchanger | hands (GARMI, counter)
# GARMI's lift for the work at the counter: the head tilts at most 45 deg (o1_motor_2), so from mid height the board
# lies at the edge of the gaze and a look leans the body forward into the counter; GARMI_LIFT=MID restores the former
GARMI_LIFT = getattr(__import__("semantic_digital_twin.datastructures.definitions", fromlist=["TorsoState"]).TorsoState,
                     os.environ.get("GARMI_LIFT", "MID"))   # LOW puts the parked arms into the counter
GARMI = ROBOT != "pr2"
# GARMI at the countertop (cram/counter_world.py): the rack holds the changer tools right of the work place; slots from
# the reach map (data/garmi_reach.json). The knife rest, spoon home, lemon, seed drop and half-aside places stay as in
# the apartment lab (all within reach of the right arm, resp. the left arm, with the base standing still).
# Work poses of the omni base (offsets from its standard pose at the counter's front edge, centred on the board): the
# base drives between them; during a step it stands still. CUT: the fruit in the right arm's knife-flat region.
WORK_POSE = {"standard": (0.0, 0.0),
             # step back 0.10 m to look at the board: the head tilts at most 45 deg (o1_motor_2); from the work pose
             # the gaze would need ~44 deg + the camera offset, and the look leaned the body into the counter
             "look": (-0.10, 0.0),
             "fruit": tuple(float(v) for v in os.environ.get("GARMI_CUT_OFFSET", "-0.06,-0.20").split(","))}
RACK_Y = 1.62                                          # the tool rack: a strip along the counter's right part
SLOTS = {"probe": (2.30, RACK_Y), "gripper": (2.42, RACK_Y), "finray": (2.25, 2.72)}


def say(text):
    print(text, flush=True)
    logger.info(text)


# %% what the operator sees in the query panel
@dataclass
class Command:
    """A command, question or view the operator can give (one preset each)."""
    name: str
    label: str
    kind: str            # action | question | thought (queued question)
    help: str
    available: str = "-"
    status: str = "ready"
    KITCHEN: ClassVar = None

    @property
    def issued(self):
        """Read only when a query is evaluated (the operator clicked or asked): hands the command to the kitchen."""
        return Command.KITCHEN.request(self)


@dataclass
class CommandRecord:
    """One entry of the command log."""
    name: str
    state: str           # queued | running | done | refused | failed | answered
    detail: str
    clock: str


ACTIONS = [
    ("detect", "Detect the avocado", "park, raise the torso, drive to the counter, look at the board, detect; creates "
     "the avocado's SDT node and analyses the head camera image"),
    ("squeeze", "Squeeze the avocado", "left gripper, the strongest force that will not bruise it (belief); the "
     "stiffness updates the ripeness belief"),
    ("wait", "Wait two days", "the avocado ripens; the belief predicts it at each particle's own rate"),
    ("cut", "Cut round the seed", "hold the neck, knife flat in the cut plane round the believed seed outline, lay "
     "the knife down"),
    ("twist", "Twist the halves apart", "hold the lower half, twist the upper half off about the cut-plane normal, "
     "put it down"),
    ("spoon", "Spoon out the seed", "take the spoon, slide it under the seed, lever it out, put it on the board"),
    ("reset", "Reset the kitchen", "knife back in the hand, spoon back on the counter, a fresh avocado, belief "
     "forgotten"),
    ("vignette", "Breakfast scenario (ten scenes)", "the report's scenario: request, examining, whether to start, "
     "judging itself, halving, tear, recovery, pit and seed coat, skin, serving and the account "
     "(cram/avocado_vignette_run.py; AVOCADO_FRUIT=lab|firm|soft)"),
    ("qcut", "Quartering cut (motion test)", "the second cut round the seed, vertical plane (QuarterRoundSeedAction)"),
    ("slices", "Slicing strokes (motion test)", "lengthwise strokes over the halves (SliceStrokesAction)"),
    ("peelpath", "Peeling path (motion test)", "the spoon along the halves from the stem end"),
    ("rk_detect", "RoboKudo: detect Avocado", "Query(query='detect', obj.type='Avocado', obj.location='cutting_board')"),
    ("rk_examine", "RoboKudo: examine Avocado", "Query(query='examine', obj.type='Avocado'): size, visible tissues; "
     "updates the avocado's SDT node"),
    ("bws_layout", "BWS layout check (scene template)", "clearance between items at rest; reach of every place"),
    ("bws_ca", "BWS collision-avoidance view", "pairs Giskard's collision avoidance sees within their buffer now"),
    ("bws_self", "BWS self distances (physics check)", "robot self-distances below 2 cm (not parent-child)"),
    ("bws_clearance", "BWS clearance (physics check)", "the robot's closest distance to every other body now"),
    ("look", "Look with RoboKudo", "RoboKudo through the head camera: which avocado tissues are visible "
     "(cram/avocado_robokudo.py)"),
    ("bench", "Scenario benchmark (many fruits)", "the scenario on fruits drawn from the register, scored against the "
     "hidden truth (cram/vignette_bench.py; AVOCADO_BENCH_SEEDS, AVOCADO_NO_MOTION=1 for decisions only)"),
    ("mission_now", "Make guacamole now", "the agent: squeeze if worth it, plan (goals to enforce, risks to prevent), "
     "execute with repairs, audit the effects"),
    ("mission_half", "Half now, half for tomorrow's breakfast", "as above; the other half is kept so that it is "
     "still good after 15 h"),
    ("mission_two_days", "Guacamole in two days", "as above; when to cut and where to keep the fruit until then"),
]
QUESTIONS = [
    ("what_is_it", "What is the object?", "belief"),
    ("how_ripe", "How ripe is it?", "belief"),
    ("where_is_the_seed", "Where is the seed?", "belief"),
    ("what_can_i_do", "What can you do now?", "robot state and the task models"),
    ("what_am_i_doing", "What are you doing?", "the current task's designator"),
]
THOUGHTS = [
    ("should_i_squeeze", "Should you squeeze it first?", "value of information (mental simulation, ~20 s)"),
    ("guacamole", "Guacamole now, or store it?", "mental simulation now vs after 48 h (~15 s)"),
    ("what_if", "What happens if you halve it now?", "mental simulation of halving and pitting (~25 s)"),
    ("when_best", "When is it best to eat?", "lifetime analysis over the belief (counter / fridge)"),
]
QUESTIONS += [
    ("risks", "What are the risks?", "the chosen plan's predicted effects that must be prevented"),
    ("why", "Why this plan?", "the agent's decision: goals, bounds, rejected plans"),
]
SAYINGS = {                     # typed requests recognised besides the button labels
    "detect": ["find the avocado", "look at the avocado", "detect it"],
    "squeeze": ["squeeze it", "test the ripeness", "feel the avocado"],
    "wait": ["wait", "let it ripen", "store it"],
    "cut": ["cut it", "halve it", "cut the avocado", "halve the avocado"],
    "twist": ["twist it", "separate the halves", "open the avocado"],
    "spoon": ["remove the seed", "pit it", "take out the stone", "scoop out the seed"],
    "reset": ["start over", "reset"],
    "how_ripe": ["is it ripe", "is it ripe enough"],
    "what_can_i_do": ["what can you do", "what is possible"],
    "mission_now": ["make guacamole", "guacamole now", "prepare the avocado"],
    "mission_half": ["half now half tomorrow", "keep half for tomorrow"],
    "mission_two_days": ["guacamole in two days", "prepare it in two days"],
    "risks": ["what could go wrong", "what are the risks"],
    "why": ["why this plan", "explain your plan"],
    "when_best": ["when should we eat it", "when is it ripe"],
}
LEMON_HOME = (2.47, 1.98)        # the lemon on the counter, right of the board


# %% the kitchen
class AvocadoKitchen:
    def __init__(self):
        if GARMI:
            import counter_world as CW
            from semantic_digital_twin.robots.garmi import Garmi
            CW.URDF = Path(HERE) / f"robots/garmi_{ROBOT}/garmi_{ROBOT}.urdf"
            M.use_tool_convention("franka")
            M.FINGER_WIDTH_CONTROL = ROBOT != "hands"
            self.world = CW.counter_with_garmi((X, Y))
        else:
            self.world = setup_world()
        self.meshes = AvocadoMeshes()
        self.counter = surface_height_below(self.world, (X, Y))
        self.scene = None
        if GARMI:                       # the scene template (cram/scene_templates.py): places per item and design
            import scene_templates as ST
            import counter_world as CW
            self.scene = ST.layout(os.environ.get("AVOCADO_SCENE_TEMPLATE", "CT1_dual_arm_prep"), ROBOT, (X, Y + 0.02))
            self.top = spawn_board(self.world, (X, Y + 0.02), self.counter, size=self.scene["board"]["size"])
            P = self.scene["places"]
            if self.scene.get("plate"):                   # the plate in the staging zone (a flat disc as a thin box)
                d = 2 * self.scene["plate"]["radius"]
                px, py, _ = P["plate"]
                self.world.merge_world_at_pose(CW._box_world("plate", (d, d, 0.015), (0.93, 0.93, 0.92)),
                                               HomogeneousTransformationMatrix.from_xyz_rpy(
                                                   px, py, self.counter + 0.0075, reference_frame=self.world.root))
        else:
            self.top = spawn_board(self.world, (X, Y + 0.02), self.counter)
        if GARMI:
            P = self.scene["places"]
            hs = self.scene["holder"]["size"]
            for name in ("knife_holder", "spoon_holder"):
                x_, y_, _ = P[name]
                self.world.merge_world_at_pose(CW._box_world(name, hs, self.scene["holder"]["color"]),
                                               HomogeneousTransformationMatrix.from_xyz_rpy(
                                                   x_, y_, self.counter + hs[2] / 2, reference_frame=self.world.root))
            sx, sy, sh = P["spoon"]
        else:
            sx, sy, sh = X - 0.02, Y - 0.26, 0.0
        self.world.merge_world_at_pose(parse_object("spoon.stl"), HomogeneousTransformationMatrix.from_xyz_rpy(
            sx, sy, self.counter + sh + 0.006, reference_frame=self.world.root))
        self.spoon = self.world.get_body_by_name("spoon.stl")
        self.spoon_home = self.spoon.global_pose.to_np()
        if GARMI:
            import counter_world as CW
            from garmi_tools import EndEffectors
            self.pr2 = Garmi.from_world(self.world)            # the robot (attribute name kept from the PR2 lab)
            # full-body motion (user decision 2026-11-29): the base moves with the arms, at a higher cost (plan_running
            # NaturalMotionExecutor); GARMI_FULL_BODY=0 locks the base as before
            self.pr2.mobile_base.full_body_controlled = os.environ.get("GARMI_FULL_BODY", "1") == "1"
            self.L, self.R = CW.garmi_arms(self.pr2)
            HANDS_PARK_J6 = float(os.environ.get("GARMI_HANDS_PARK_J6", "2.0"))
            if ROBOT == "hands":    # CRAM's park leaves the dexterous hands hovering over the board (lowest hand mesh
                # 1.036 m, 3-4 cm above the avocado at the lowest lift); the wrist raised (joint 6: 1.57 -> 2.0 rad)
                # gives 1.142 m, 0.24 m above the counter (forward kinematics, 2026-11-28; 2.2 rad, 1.199 m, made two
                # Cartesian moves of the cut and the spoon stall). This instance only; CRAM stays unchanged.
                from semantic_digital_twin.datastructures.definitions import StaticJointState
                for arm in (self.L, self.R):
                    js = arm.get_joint_state_by_type(StaticJointState.PARK)
                    v = list(js.target_values)
                    v[5] = HANDS_PARK_J6
                    js.target_values = v
        else:
            self.pr2 = PR2.from_world(self.world)
            self.L, self.R = self.pr2.left_arm, self.pr2.right_arm
        self.viz = None                  # CRAM main has no CRAMERA bridge (cramera left the monorepo): headless
        self.knife = CuttingKnife(root=self.mount_tool(self.R, parse_object("big-knife.stl"), CUT_MOUNT))
        with self.world.modify_world():
            self.world.add_semantic_annotations([self.knife, Spoon(root=self.spoon)])
        self.ee = None
        if GARMI:
            from garmi_tools import EndEffectors
            self.ee = EndEffectors(ROBOT)
            self.ee.held["right"] = "knife"
            z = self.counter + 0.10                           # tools stand in a raised rack (plate on a 30 mm block)
            Rd = M.TOP_ALONG_Y @ M.TOOL_C                     # tool frame: approach (z) straight down
            import counter_world as CW
            slots_xy = self.scene["slots"] if self.scene is not None else SLOTS
            SLOTS.clear(); SLOTS.update(slots_xy)              # the design's stations (template overlay)
            for name, (sx, sy) in SLOTS.items():
                if name in ("probe", "gripper") or (name == "finray" and "left" in self.ee.changer):
                    self.world.merge_world_at_pose(CW._box_world(f"rack_{name}", (0.09, 0.09, 0.03), (0.45, 0.33, 0.22)),
                                                   HomogeneousTransformationMatrix.from_xyz_rpy(
                                                       sx, sy, self.counter + 0.015, reference_frame=self.world.root))
            slots = {}
            for name, (sx, sy) in SLOTS.items():
                T = np.eye(4); T[:3, :3] = Rd; T[:3, 3] = (sx, sy, z)
                slots[name] = T
            self.ee.spawn(self.world, slots)
        self.align = M.cut_alignment_frame(self.world, np.array([X, Y, self.top + 0.03]))
        Rx = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)            # lemon lying, long axis along y
        self.lemon = spawn_piece(self.world, self.meshes, "lemon", resting(self.meshes, "lemon", *self.place("lemon", LEMON_HOME),
                                                                            self.counter, R=Rx), "lemon")
        self.lemon_home = self.lemon.global_pose.to_np()
        lo, hi = self.meshes.bounds("lemon", np.c_[np.r_[Rx, [[0, 0, 0]]], [0, 0, 0, 1]])
        self.lemon_width = float(hi[0] - lo[0])
        self.lemon_centre = (lo + hi) / 2 + self.lemon_home[:3, 3]
        self.agent = None
        self.hold = None
        self.queue = queue.Queue()
        self.log = []
        self.busy = None
        self.knife_in_hand = True
        self.spoon_in_hand = False
        self.tool_T_spoon = None
        self.at_counter = False
        self.pieces = {}
        self._last = {}
        self.new_avocado()
        self.commands = {n: Command(n, label, "action", h) for n, label, h in ACTIONS}
        self.commands.update({n: Command(n, label, "question", h) for n, label, h in QUESTIONS})
        self.commands.update({n: Command(n, label, "thought", h) for n, label, h in THOUGHTS})
        Command.KITCHEN = self
        self.refresh()
        self.register()

    # %% tools and end effectors
    def mount_tool(self, arm, tool_world, mount):
        """Rigidly attach a tool to the arm's tool frame; the mount is written in the PR2 tool frame and converted to
        the robot's (M.mount_for_robot)."""
        from semantic_digital_twin.world_description.connections import FixedConnection
        tf = arm.end_effector.tool_frame
        c = FixedConnection(parent=tf, child=tool_world.root, parent_T_connection_expression=HomogeneousTransformationMatrix(
            M.mount_for_robot(mount), reference_frame=tf))
        with self.world.modify_world():
            self.world.merge_world(tool_world, c)
        return c.child

    def exchange(self, side, tool):
        """Tool changer: make ``tool`` (probe, gripper, finray, or None) the one on the arm. The tool in hand goes back
        to its rack slot first (the knife and the spoon to their rest places, by the lay-down motions). No-op without a
        changer on that side."""
        ee = self.ee
        if ee is None or side not in ee.changer or ee.held[side] == tool:
            return
        arm = self.R if side == "right" else self.L
        cur = ee.held[side]
        self.__dict__.setdefault("exchanges", []).append(dict(t=time.time(), side=side, off=cur, on=tool))
        self.go("standard")
        if cur == "knife":
            rest = self.knife_rest_xyz()
            self.near(self.knife_rest_xyz()[1]); self.perform(M.lay_down_tool_steps(self.world, arm, rest))
            M.release(self.world, self.knife.root)
            self.knife_in_hand = False
            self.perform(M.back_off_flat_steps(self.world, arm, rest))
        elif cur == "spoon":
            self.put_spoon_back()
        elif cur in ee.slots:
            self.go_slot(cur, side)
            T = ee.slots[cur]
            Rp = T[:3, :3] @ M.TOOL_C.T                       # the PR2-convention orientation move() expects
            self.perform([ParkArmsAction(arms=[arm]), M.move(self.world, arm, T[:3, 3] + [0, 0, 0.08], Rp),
                          M.move(self.world, arm, T[:3, 3], Rp)])
            M.release(self.world, ee.bodies[cur])
            self.perform([M.move(self.world, arm, T[:3, 3] + [0, 0, 0.08], Rp), ParkArmsAction(arms=[arm])])
            ee.log.append(f"{side}: {cur} back in the rack")
        ee.held[side] = None
        if tool in ee.slots:
            self.go_slot(tool, side)
            T = ee.slots[tool]
            Rp = T[:3, :3] @ M.TOOL_C.T                       # transfer pose (park), above the slot, down, couple, up
            self.perform([ParkArmsAction(arms=[arm]), M.move(self.world, arm, T[:3, 3] + [0, 0, 0.08], Rp),
                          M.move(self.world, arm, T[:3, 3], Rp)])
            M.attach(self.world, ee.bodies[tool], arm)
            self.perform([M.move(self.world, arm, T[:3, 3] + [0, 0, 0.08], Rp), ParkArmsAction(arms=[arm])])
            ee.held[side] = tool
            ee.log.append(f"{side}: {tool} coupled")
        self.go("standard")

    def knife_rest_xyz(self):
        """where the knife is laid down: the template's knife holder (GARMI), the bare counter (PR2 apartment)"""
        if self.scene is not None:
            x_, y_, h = self.scene["places"]["knife"]
            return (x_, y_, self.counter + h + 0.007)
        return (KNIFE_REST[0], KNIFE_REST[1], self.counter + 0.007)

    def place(self, name, default):
        """an (x, y) place of the scene template, or the former constant"""
        if self.scene is not None and name in self.scene["places"]:
            return self.scene["places"][name][:2]
        return default

    def near(self, y, side="right"):
        """Step sideways so the acting arm's shoulder is beside a place at lateral position ``y`` (knife rest, spoon
        home, rack): the arm stretched across the worktop otherwise meets the counter (physics monitor, 2026-11-29)."""
        if not GARMI or os.environ.get("GARMI_NEAR", "0") == "0":
            return
        shoulder = -0.20 if side == "right" else 0.20
        dy = y - shoulder - Y + (0.08 if side == "right" else -0.08)
        if abs(dy) < 0.12:                                   # close enough: stay
            return
        key = f"near_{round(dy, 2)}"
        WORK_POSE[key] = (0.0, dy)
        self.go(key)

    def go_slot(self, tool, side):
        """Step sideways to a rack slot: the exchanging arm's shoulder beside the slot (a stretched arm over the worktop
        meets the counter; found with the physics monitor and collision avoidance, 2026-11-29)."""
        if not GARMI or tool not in SLOTS:
            return
        sy = SLOTS[tool][1]
        shoulder = -0.20 if side == "right" else 0.20       # shoulders ~0.2 m beside the base centre (FR3 mounts)
        WORK_POSE[f"slot_{tool}"] = (0.0, sy - shoulder - Y + (0.08 if side == "right" else -0.08))
        self.go(f"slot_{tool}")

    def go(self, name):
        """Drive the omni base to one of its work poses at the counter (GARMI only)."""
        if not GARMI:
            return
        import counter_world as CW
        bx, by = CW.base_xy(Y)
        dx, dy = WORK_POSE[name]
        # the remembered pose name is not enough: full-body motions (taking a tool from its holder) move the base,
        # and the cut then started wherever the last pick left it (diagnosed 2026-12-07: the base stood 0.2 m
        # forward and 0.2 m right of the fruit stance whatever the stance was set to). Drive back if it strayed.
        here = self.pr2.root.global_pose.to_np()[:2, 3]
        if getattr(self, "work_pose", "standard") == name and np.hypot(here[0] - bx - dx, here[1] - by - dy) < 0.02:
            return
        self.__dict__.setdefault("base_moves", []).append(dict(t=time.time(), to=name))
        self.perform([ParkArmsAction(arms=self.pr2.all_arms),
                      NavigateAction(target_location=Pose.from_xyz_rpy(bx + dx, by + dy, 0, reference_frame=self.world.root))])
        self.work_pose = name
        if os.environ.get("GARMI_TRACE_BASE"):
            now = self.pr2.root.global_pose.to_np()[:2, 3]
            say(f"go({name}): target ({bx + dx:.3f}, {by + dy:.3f}), from ({here[0]:.3f}, {here[1]:.3f}), "
                f"now ({now[0]:.3f}, {now[1]:.3f})")

    def pin_lift(self):
        """Keep GARMI's lift at its working height during manipulation: the planner otherwise uses the lift to ease a
        right-arm trajectory and carries the holding left hand off the fruit (found in the hybrid cut, 2026-11-28).
        Narrows the two lift joints' position limits to the current value (+-0.1 mm)."""
        if not GARMI:
            return
        names = {"lift_0_lower_joint", "lift_0_upper_joint"}
        with self.world.modify_world():
            for c in self.world.connections:
                if c.name.name in names:
                    dof = c.raw_dof
                    q = float(self.world.state[dof.id].position) if hasattr(self.world.state, "__getitem__") else c.position
                    dof.limits.lower.position = q - 1e-4
                    dof.limits.upper.position = q + 1e-4

    def ee_limits(self):
        """The caps the end effectors put on cut, twist and spoon under the current belief (the robot's own model of
        itself; the mental simulation uses them)."""
        D = EE.DESIGNS[ROBOT]
        r = self.node.belief.summary()["diameter_D"]["mean"] * 0.5e-3
        twist = min([1.5] + [EE.grasp_capacity(D[role], bruise_N=self._safe_grip(D[role]), r_m=r)[1]
                             for role in ("hold", "twist")])
        L = dict(cut=min(40.0, EE.tool_capacity(D["knife"])), twist=twist, spoon=min(25.0, EE.tool_capacity(D["spoon"])))
        self.node.ee_limits = L
        return L

    def _safe_grip(self, instrument):
        """S6: the strongest bruise-safe grip, from the knowledge base when the scenario has one (AdmissibleGrip, a
        certified choice on a force grid), else the belief's 2 % quantile (the plain lab)."""
        kr = getattr(self, "knowrob", None)
        if kr is None or os.environ.get("AVOCADO_GRIP_FROM_KB", "1") != "1":
            return self.node.safe_grip(instrument)
        import avocado_designators as DES
        return DES.safe_grip_from_kb(kr, self.node, instrument)

    def twist_limit(self, g):
        """Torque the two grasps on the halves transmit: friction grasps gripping at the strongest force the belief
        says will not bruise (capped by the device's grip force); a grip above the true bruise force bruises."""
        r = g.diameter_m / 2
        caps, terms = [1.5], {}
        for role in ("hold", "twist"):
            inst = EE.DESIGNS[ROBOT][role]
            safe = self._safe_grip(inst)
            _, T = EE.grasp_capacity(inst, bruise_N=safe, r_m=r)
            grip = EE.grip_force(inst, safe)
            true_bf = self.truth.bruise_force(inst)
            hurt = grip > true_bf
            # S10 three-valued (2026-12-07): the bruise risk at this grip under the belief, against the 2 % the safe grip
            # allows; certified within -> no bruise expected, certified above -> expected, undetermined -> expected
            # too (cautious rule, author decision), said as "may"
            from krr import Verdict, weighted_atom
            thr = self.node.bruise_forces(inst)
            w = self.node.belief.weights
            p_b = float(np.sum(w * (grip > thr)) / np.sum(w))
            atom = weighted_atom("withinGripBruiseBound", f"grip_{role}", p_b, self.node.belief.ess(), 0.02)
            if atom.verdict is not Verdict.TRUE:
                self.expected_bruise = True
                if atom.verdict is Verdict.UNKNOWN:
                    self.bruise_hedged = True
            self.bruised = self.bruised or hurt
            caps.append(T)
            terms[role] = dict(instrument=inst, grip_N=round(grip, 2), safe_N=round(safe, 2), T_cap_Nm=round(T, 3),
                               bruised=hurt, true_bruise_N=round(float(true_bf), 2), p_bruise=round(p_b, 4),
                               bruise_atom=atom.verdict.value)
        self.ee_terms["twist"] = dict(terms, T_max_Nm=round(min(caps), 3))
        hurt_any = any(t.get("bruised") for t in terms.values())
        self.truth.log.add(dict(ok=not hurt_any, outcome="bruised" if hurt_any else "intact", measured={},
                                truth=dict(terms, T_max_Nm=round(min(caps), 3))),
                           "food/end_effector.py", self.truth.stage, action="grip")
        return min(caps)

    def holding_hand(self):
        """The left arm's holding end effector ready (Fin Ray module in the full tool-changer variant)."""
        self.exchange("left", "finray")

    # %% scene
    def new_avocado(self):
        self.truth = TrueAvocado(INSTANCE)
        self.colour_looks, self._colour_looks = [], 0        # per fruit (colour in the loop)
        self.looks = []                                       # per fruit (cavity looks, S8)
        self.tear_look = None                                 # per fruit (the tear look, S6)
        fseed = os.environ.get("AVOCADO_FRUIT_SEED")
        if fseed:                        # a fruit drawn from the register (vignette_bench.py): new hidden truth, same mesh
            from food.params import sample
            hp = {k_: v for k_, v in sample("avocado", int(fseed)).items() if not k_.startswith("_")}
            self.truth.hp = hp
            self.truth.avo = AvocadoModel(int(fseed), overrides=hp)
            self.truth.stage = float(hp["ripeness_stage"])
            self.truth.truth = dict(stage=self.truth.stage, seed_length=hp["seed_length"],
                                    testa_adheres_to=hp["testa_adheres_to"])
            # each fruit its own process and sensor streams (2026-12-08): every fruit used default_rng(2) / (11), so
            # all fruit drew the same random numbers (a twist tore iff the same uniform draw fell above each fruit's
            # P(clean); identical chunks). Seeding by the fruit keeps arms paired and makes fruit independent.
            # AVOCADO_SHARED_STREAMS=1 reproduces the old benchmark.
            if os.environ.get("AVOCADO_SHARED_STREAMS") != "1":
                self.truth.rng = np.random.default_rng([int(fseed), 2])
                self.truth.sensor = np.random.default_rng([int(fseed), 11])
        stage = __import__("avocado_vignette_run").FRUITS.get(os.environ.get("AVOCADO_FRUIT", "lab"))
        if stage is not None:            # the scenario's fruits: the instance at another ripeness (hidden truth only)
            self.truth.hp["ripeness_stage"] = stage
            self.truth.stage = stage
            self.truth.avo.p["ripeness_stage"] = stage
        self.truth_clock = FruitClock.of(self.truth.hp)
        self.half_clocks = {}            # tag -> (FruitClock of the cut half, storage treatment)
        self.clock_h = 0.0
        self.remnant = 0.0
        self.bruised = False                 # hidden truth (simulator)
        self.expected_bruise = False         # what the robot itself expects (grip above its believed safe force)
        self.bruise_hedged = False           # expected only because the bruise atom is undetermined (cautious rule)
        self.ee_terms = {}               # step -> the end-effector terms applied (food/end_effector.py, TW-05)
        self.gouged = False              # per fruit (the live axiom audit found it carried over a reset)
        self.node = None
        self.T_whole = resting(self.meshes, "whole", X, Y, self.top, R=FRUIT_CUT_HORIZONTAL)
        self.add_piece("whole", self.T_whole, "avocado_whole")
        self.g = None

    def add_piece(self, piece, T, tag, annotate=True):
        body = spawn_piece(self.world, self.meshes, piece, T, tag)
        if annotate:
            with self.world.modify_world():
                a = Avocado(root=body)
                self.world.add_semantic_annotations([a])
            if self.node is not None:
                a.sdt = self.node
        self.pieces[tag] = body
        return body

    def drop_piece(self, tag):
        body = self.pieces.pop(tag)
        with self.world.modify_world():
            for a in [a for a in self.world.get_semantic_annotations_by_type(Avocado) if a.root is body]:
                self.world.remove_semantic_annotation(a)
            self.world.remove_branch_from_world(body)

    def perform(self, steps):
        if GARMI:                       # each action as its own plan (see avocado_lab.py)
            for st in steps:
                perform_steps(self.world, self.pr2, [st])
            return None
        return perform_steps(self.world, self.pr2, steps)

    # %% the query panel
    def register(self):
        bridge = getattr(getattr(self.viz, "provider", None), "bridge", None)
        if bridge is None:
            return
        from cramera.knowledge.presets import Preset
        from cramera.knowledge.query_domain import QueryDomain
        from cramera.knowledge.queryable_knowledge import QueryableKnowledge, QueryScope
        node = (lambda: self.node)
        domains = [QueryDomain(f"cmd_{n}", Command, [c]) for n, c in self.commands.items()]
        domains += [QueryDomain("command", Command, Live(lambda: list(self.commands.values()))),
                    QueryDomain("command_log", CommandRecord, Live(lambda: self.log[::-1])),
                    QueryDomain("avocado", Avocado, Live(lambda: self.world.get_semantic_annotations_by_type(Avocado))),
                    QueryDomain("belief_variable", SDT.BeliefVariable, Live(lambda: node().variables if node() else [])),
                    QueryDomain("answer", SDT.CompetenceAnswer, Live(lambda: node().answers[::-1] if node() else [])),
                    QueryDomain("imagined", SDT.ImaginedOutcome, Live(lambda: node().imagined if node() else [])),
                    QueryDomain("monitoring", SDT.MonitoringRecord, Live(lambda: node().monitoring if node() else [])),
                    QueryDomain("plan_option", AG.OptionResult, Live(lambda: self.agent.results if self.agent else [])),
                    QueryDomain("decision", AG.Decision, Live(lambda: self.agent.decisions if self.agent else [])),
                    QueryDomain("effect_audit", AG.EffectAudit, Live(lambda: self.agent.audits if self.agent else []))]
        knowledge = [QueryableKnowledge(scope=QueryScope.CURRENT_STATE, domains=domains,
                                        extra_names={"world": self.world, "kitchen": self})]

        def code(n):
            return f"an(entity(cmd_{n}).where(cmd_{n}.issued == True))"
        presets = [Preset(c.label, code(n)) for n, c in self.commands.items()]
        presets += [Preset("Show what I can ask or command", "an(entity(command))"),
                    Preset("Show the robot's answers", "an(entity(answer))"),
                    Preset("Show the robot's belief about the avocado", "an(entity(belief_variable))"),
                    Preset("Show what the robot imagined", "an(entity(imagined))"),
                    Preset("Show how the execution went", "an(entity(monitoring))"),
                    Preset("Show the command log", "an(entity(command_log))"),
                    Preset("Show the plans the agent compared", "an(entity(plan_option))"),
                    Preset("Show the agent's decision", "an(entity(decision))"),
                    Preset("Show which goals were achieved and which risks prevented", "an(entity(effect_audit))")]
        unlisted = [Preset(t, code(n)) for n, ts in SAYINGS.items() for t in ts]
        bridge.register_query_source(knowledge, "avocado kitchen", presets, unlisted)

    # %% state and preconditions
    def integrity(self):
        return self.node.integrity if self.node is not None else "whole"

    def refusal(self, name):
        if name == "reset":
            return None
        if name in ("bws_ca", "bws_self", "bws_clearance", "bws_layout"):
            return None
        if name.startswith("mission_") or name in ("vignette", "bench"):
            if self.node is not None and self.integrity() != "whole":
                return f"the avocado is already cut ({self.integrity()}): reset for a fresh one"
            return None if (self.knife_in_hand or self.ee is not None) else "the knife is not in my hand (reset)"
        if name == "detect":
            return "the avocado is already detected (reset to start over)" if self.node is not None else None
        if self.node is None:
            return "I have not detected an avocado yet: detect it first"
        st, seed = self.integrity(), self.node.seed
        if name == "squeeze":
            return None if st == "whole" else f"it is no longer whole ({st})"
        if name == "wait":
            return None if st == "whole" else f"it is already cut ({st}); cut flesh browns, it does not ripen"
        if name == "cut":
            if st not in ("whole", "partly_scored"):
                return f"it is already cut ({st})"
            return None if (self.knife_in_hand or self.ee is not None) else "the knife is not in my hand (reset)"
        if name == "twist":
            return None if st in ("scored", "partly_scored") else (
                "it has to be cut round the seed first" if st == "whole" else f"the halves are already apart ({st})")
        if name == "spoon":
            if st not in ("halved", "halved_torn"):
                return "the halves have to be apart first" if st in ("whole", "scored", "partly_scored") else st
            return None if seed == "in" else "the seed is already out"
        return None

    def refresh(self):
        for n, c in self.commands.items():
            if c.kind == "action":
                r = self.refusal(n)
                c.available = "yes" if r is None else f"no: {r}"
            else:
                c.available = "yes" if (self.node is not None or n == "what_can_i_do") else "no: nothing detected yet"

    def record(self, name, state, detail=""):
        self.log.append(CommandRecord(name, state, detail, time.strftime("%H:%M:%S")))
        if name in self.commands:
            self.commands[name].status = f"{state}: {detail}" if detail else state
        say(f"[{name}] {state}{': ' + detail if detail else ''}")

    # %% requests (from the panel's query evaluation, or the --do list)
    def request(self, cmd):
        now = time.time()
        if now - self._last.get(cmd.name, 0.0) < 1.5:          # the attribute is read more than once per query
            return True
        self._last[cmd.name] = now
        if cmd.kind == "question":
            self.record(cmd.name, "answered", self.answer_now(cmd.name))
            return True
        idle = self.queue.empty() and self.busy is None
        reason = self.refusal(cmd.name) if idle and cmd.kind == "action" else None
        if cmd.kind == "thought" and self.node is None:
            reason = "I have not detected an avocado yet"
        if reason:
            self.record(cmd.name, "refused", reason)
            return True
        self.queue.put(cmd.name)
        self.record(cmd.name, "queued", f"{self.queue.qsize()} in the queue" + (f", busy with {self.busy}"
                                                                                  if self.busy else ""))
        return True

    def answer_now(self, name):
        if name == "what_can_i_do":
            ok = [self.commands[n].label for n, _, _ in ACTIONS if self.refusal(n) is None]
            no = [f"{self.commands[n].label.lower()} ({self.refusal(n)})" for n, _, _ in ACTIONS
                  if self.refusal(n) is not None and n != "reset"]
            return "I can: " + "; ".join(ok) + (". Not now: " + "; ".join(no) if no else "")
        if self.node is None:
            return "I have not detected an avocado yet"
        if name in ("risks", "why"):
            if self.agent is None or not self.agent.decisions:
                return "I have not planned a mission yet"
            d = self.agent.decisions[-1]
            if name == "risks":
                bounds = "; ".join(f"{b.effect} <= {b.p:g}" + (" (safety rule)" if b.hard else "")
                                   for b in self.agent.mission.guards)
                return f"predicted for '{d.chosen}': {d.risks}. Bounds I keep: {bounds}"
            return f"{d.mission}: {d.chosen} -- {d.why}"
        f = {"what_is_it": self.node.what_is_it, "how_ripe": self.node.how_ripe,
             "where_is_the_seed": self.node.where_is_the_seed, "what_am_i_doing": self.node.what_am_i_doing}[name]
        return f().answer

    # %% the worker
    def serve(self, stop_when_idle=False):
        while True:
            if stop_when_idle and self.queue.empty():
                return
            name = self.queue.get()
            reason = self.refusal(name) if self.commands[name].kind == "action" else None
            if reason:
                self.record(name, "refused", reason)
                continue
            self.busy = name
            self.record(name, "running")
            t0 = time.time()
            try:                                                  # an interactive tool reports a failed step and goes on
                detail = getattr(self, f"do_{name}")()
                self.record(name, "done", f"{detail} ({time.time() - t0:.0f} s)")
            except Exception as e:
                logger.error(traceback.format_exc())
                self.record(name, "failed", f"{type(e).__name__}: {str(e)[:200]}")
            self.busy = None
            self.refresh()

    # %% actions
    def geometry(self):
        S = self.node.belief.summary()
        L_ = S["seed_length"]["mean"] * 1e-3
        return M.FruitGeometry(self.T_whole[:3, 3].copy(), S["length_L"]["mean"] * 1e-3,
                               S["diameter_D"]["mean"] * 1e-3, L_, S["seed_width_ratio"]["mean"] * L_)

    def do_detect(self):
        target = Pose.from_xyz_rpy(X, Y, self.top + 0.03, reference_frame=self.world.root)
        if GARMI:          # GARMI stands at the counter already; the lift at mid height puts the shoulders ~0.3 m above it
            self.perform([ParkArmsAction(arms=self.pr2.all_arms), MoveTorsoAction(torso_state=GARMI_LIFT)])
            if os.environ.get("GARMI_LOOK_POSE", "0") == "1":   # a fixed step back to look (with a locked base);
                self.go("look")                   # with full-body motion the look steps back by itself if it must
            steps = []
        else:
            steps = [ParkArmsAction(arms=self.pr2.all_arms), MoveTorsoAction(torso_state=TorsoState.HIGH),
                     NavigateAction(target_location=Pose.from_xyz_rpy(*BASE_XYZ, reference_frame=self.world.root))]
        steps += [
                 LookAtAction(target=target),
                 DetectAction(technique=DetectionTechnique.TYPES, object_sem_annotation=Avocado)]
        self.perform(steps)
        if GARMI:
            # the full-body look lowers the lift to bring the board into the head's 45-degree gaze (to 0.07 m from
            # 0.2 m); pinned there, the shoulders stood 26 cm lower than the stance was laid out for and met the
            # worktop on the next drive (diagnosed 2026-12-07: 'at the failure: lift 0.071'). Back to the working
            # height before the lift is pinned.
            self.perform([ParkArmsAction(arms=self.pr2.all_arms), MoveTorsoAction(torso_state=GARMI_LIFT)])
            self.go("standard")
        self.pin_lift()
        self.at_counter = True
        p_en = __import__("avocado_vignette_run").population_energy_prior()   # the hybrid mechanism, across fruit
        self.node = SDT.AvocadoSDT.on_detection("avocado_1", p_energy=p_en)
        self.node.squeeze_instrument = EE.DESIGNS[ROBOT]["squeeze"]
        self.ee_limits()
        for a in self.world.get_semantic_annotations_by_type(Avocado):
            a.sdt = self.node
        txt = f"SDT node created ({SDT.summary_line(self.node.belief)})"
        if (os.path.exists(CAMERA_IMAGE) and os.environ.get("AVOCADO_FRUIT", "lab") == "lab"
                and not os.environ.get("AVOCADO_FRUIT_SEED")):   # the photo shows the lab
            # fruit; another scenario fruit (firm, soft) has no photo of its own, so the robot only presses it
            obs, _ = SDT.photo_observations(CAMERA_IMAGE, self.node.belief.time_h)
            self.node.perceive(obs)
            txt += f"; head camera image: {SDT.summary_line(self.node.belief)}"
        return txt

    def do_squeeze(self, force=None):
        """``force``: from the resolved SqueezeTest designator (KnowRob: AdmissibleSqueeze); else the belief's own."""
        p = None
        if force is None:
            force, p = self.node.squeeze_force()
        if force is None:
            return f"not squeezed: every force risks a bruise (P >= {p:.2f})"
        g = self.geometry()
        depth = force / max(self.node.expected_squeeze(force)[0], 0.5)
        self.node.current_task = "SqueezeTest"
        if self.ee is not None and "right" in self.ee.changer:
            self.exchange("right", "probe")          # the force-sensing probe presses the fruit's upper flank
            c = g.origin + np.array([0.0, -0.08 * g.length_m, g.diameter_m / 2])
            Rp = M.TOP_ALONG_Y
            self.perform([M.move(self.world, self.R, c + [0, 0, 0.06], Rp), M.move(self.world, self.R, c + [0, 0, 0.005], Rp),
                          M.move(self.world, self.R, c - [0, 0, depth * 1e-3], Rp), M.move(self.world, self.R, c + [0, 0, 0.06], Rp)])
        else:
            self.perform(M.squeeze_steps(self.world, self.L, g, depth))
        inst = EE.DESIGNS[ROBOT]["squeeze"]
        k, bruised = self.truth.squeeze(force, inst)
        self.ee_terms["squeeze"] = dict(instrument=inst, force_N=force,
                                        rel_sd=round(EE.squeeze_rel_sd(inst, force, k), 3),
                                        bruise_force_true_N=round(self.truth.bruise_force(inst), 2), bruised=bruised)
        self.bruised = self.bruised or bruised
        rec = self.node.monitor_squeeze(k, force)
        self.ee_limits()                                 # a narrower belief allows a firmer safe grip
        return f"{force:.0f} N, {rec.measured}: {rec.verdict}; ripeness {SDT.summary_line(self.node.belief, ('ripeness_stage',))}"

    def do_wait(self):
        return self.advance_time(48.0, "counter")

    def look_colour(self):
        """Colour in the loop (phase 3, docs/COLOUR_ABS.md): a photo of the hidden fruit at its true stage under a
        random light (rendered, SIMULATION), read by the robot's own vision against the cutting board and folded into
        the belief with the model fitted by analysis by synthesis. AVOCADO_COLOUR_LOOP=1 switches it on."""
        from food import avocado_colour as COL
        self._colour_looks = getattr(self, "_colour_looks", 0) + 1
        fseed = int(os.environ.get("AVOCADO_FRUIT_SEED") or 0)
        out = Path(os.environ.get("CRAMERA_DATA", "/tmp")) / f"colour_{fseed}_{self._colour_looks}.png"
        shot = COL.render_photo(self.truth.stage, fseed * 10 + self._colour_looks, out)
        hp = Path(str(out).replace(".png", "_height.npy"))
        f = COL.reference_features(out, hp if hp.exists() else None)   # the RGB-D outline when the depth map exists
        before = self.node.belief.summary()["ripeness_stage"]
        self.node.perceive([SDT.AB.Observation("skin_colour_ref", f, self.node.belief.time_h,
                                           f"rendered photo {out.name} ({shot['light']}, {shot['kelvin']} K)")])
        after = self.node.belief.summary()["ripeness_stage"]
        self.__dict__.setdefault("colour_looks", []).append(dict(truth=round(float(self.truth.stage), 3), **shot,
                                                                 features={k: round(v, 2) for k, v in f.items()
                                                                           if k in ("rL", "ra", "rb")},
                                                                 mask_px=f["mask_px"],
                                                                 before=[round(before["mean"], 2), round(before["sd"], 2)],
                                                                 after=[round(after["mean"], 2), round(after["sd"], 2)]))
        return (f"colour ({shot['kelvin']} K light, board reference): ripeness {before['mean']:.2f} +- "
                f"{before['sd']:.2f} -> {after['mean']:.2f} +- {after['sd']:.2f}")

    def advance_time(self, hours, storage="counter"):
        """Simulated time passes: the whole fruit ripens in ``storage`` (hidden truth and belief), cut halves brown
        and age under their treatments."""
        from food.avocado_lifetime import temperature_factor, STORAGE_T
        before = SDT.summary_line(self.node.belief, ("ripeness_stage",)) if self.node else ""
        if "avocado_whole" in self.pieces or self.integrity() == "whole":
            self.truth_clock = self.truth_clock.advance(hours, storage)
            self.truth.stage = self.truth_clock.stage
            self.truth.avo.p["ripeness_stage"] = self.truth.stage
            self.truth.hp["ripeness_stage"] = self.truth.stage   # every reader of the truth sees the ripened fruit
            if self.node is not None:
                self.node.belief.predict(hours * temperature_factor(STORAGE_T[storage]), self.node.rng)
        for tag, (c, tr) in list(self.half_clocks.items()):
            self.half_clocks[tag] = (c.advance(hours, "fridge" if "fridge" in tr else "counter", tr), tr)
        self.clock_h += hours
        after = SDT.summary_line(self.node.belief, ("ripeness_stage",)) if self.node else ""
        if self.node is not None:
            whole = "avocado_whole" in self.pieces
            self.node.monitoring.append(SDT.MonitoringRecord(f"Time +{hours:.0f} h" + (f" (whole in the {storage})"
                                                                                       if whole else ""),
                                                             "ripening / browning models", f"clock {self.clock_h:.0f} h",
                                                             "as expected", before, after))
        return f"{hours:.0f} h later (clock {self.clock_h:.0f} h): belief {after}"

    def take_knife(self):
        """Pick the knife up again where it lies (a repair needs it)."""
        rest = self.knife_rest_xyz()
        self.go("standard")
        if self.spoon_in_hand:
            self.put_spoon_back()
        self.perform([M.gripper(self.R, True)] + M.lay_down_tool_steps(self.world, self.R, rest) +
                     [M.gripper(self.R, False)])
        M.attach(self.world, self.knife.root, self.R)
        self.knife_in_hand = True
        self.perform([M.move(self.world, self.R, np.array(rest) + [0, 0, 0.15], M.KNIFE_FLAT)])

    def do_cut(self):
        g = self.geometry()
        self.node.current_task = "CutRoundSeed"
        expected = self.node.expect("CutRoundSeed")
        self.holding_hand()
        if self.ee is not None and self.ee.held["right"] in ("probe", "gripper"):
            self.exchange("right", None)
        if not self.knife_in_hand:
            self.take_knife()
            if self.ee is not None:
                self.ee.held["right"] = "knife"
        if self.hold is None:
            _, self.hold = AG.plan_hold(g)
        if os.environ.get("GARMI_TRACE_BASE") and self.hold is not None:
            say(f"cut: fruit origin {np.round(g.origin, 3).tolist()}, hold {self.hold}, left arm "
                f"{getattr(self.L, 'name', self.L)}, right arm {getattr(self.R, 'name', self.R)}")
        if self.hold is None:
            raise RuntimeError("no hold keeps the gripper 10 mm clear of the blade: not cutting")
        tag = "avocado_whole" if "avocado_whole" in self.pieces else "avocado_half_a"
        target = self.pieces[tag]
        self.go("fruit")
        self.perform(M.hold_at_steps(self.world, self.L, g, self.hold) + [
            M.CutRoundSeedAction(object_to_cut=target, arm=self.R, tool=self.knife, align_frame=self.align,
                                 seed_centre=tuple(g.seed_centre),
                                 seed_semi_axes=(g.seed_length_m / 2, g.seed_width_m / 2), pointer_stride=5)])
        tcp = self.L.end_effector.tool_frame.global_pose.to_np()[:3, 3]
        self.clearance_mm = 1e3 * (tcp[2] - g.cut_z - AG.PAD_HALF_HEIGHT - AG.BLADE_HALF_THICKNESS)
        F_max = min(40.0, EE.tool_capacity(EE.DESIGNS[ROBOT]["knife"]))
        self.ee_terms["cut"] = dict(knife=EE.DESIGNS[ROBOT]["knife"], F_max_N=round(F_max, 1))
        out = self.truth.cut_round_seed(F_max)
        rec = self.node.monitor("CutRoundSeed", out, expected)
        if "avocado_whole" in self.pieces:
            self.drop_piece("avocado_whole")
            self.add_piece("half_a", self.T_whole, "avocado_half_a")
            self.add_piece("half_b_clean", self.T_whole, "avocado_half_b")
            for tag in ("avocado_half_a", "avocado_half_b"):                    # the cut faces start to brown
                c = self.truth_clock
                self.half_clocks[tag] = (FruitClock(c.stage, c.rate_per_day, c.hours_ripe, c.ripe_window_h,
                                                    c.spoil_days, cut=True), "none")
        rest = self.knife_rest_xyz()
        self.perform(M.let_go_at_steps(self.world, self.L, g, self.hold))
        self.go("standard")
        self.near(self.knife_rest_xyz()[1]); self.perform(M.lay_down_tool_steps(self.world, self.R, rest))
        M.release(self.world, self.knife.root)
        self.knife_in_hand = False
        if self.ee is not None:
            self.ee.held["right"] = None
        self.perform(M.back_off_flat_steps(self.world, self.R, rest))
        return f"{rec.verdict}: {rec.measured}; {self.hold['name']}, blade clearance {self.clearance_mm:.1f} mm"

    # %% the scenario's further steps as planned motions (quartering cut, slicing strokes, peeling path; 2026-11-29)
    def _knife_ready(self):
        self.holding_hand()
        if self.ee is not None and self.ee.held["right"] in ("probe", "gripper"):
            self.exchange("right", None)
        if not self.knife_in_hand:
            self.take_knife()
            if self.ee is not None:
                self.ee.held["right"] = "knife"
        if getattr(self, "qalign", None) is None:
            self.qalign = M.quarter_alignment_frame(self.world, np.array([X, Y, self.top + 0.03]))

    def _knife_away(self):
        rest = self.knife_rest_xyz()
        self.go("standard")
        self.near(self.knife_rest_xyz()[1]); self.perform(M.lay_down_tool_steps(self.world, self.R, rest))
        M.release(self.world, self.knife.root)
        self.knife_in_hand = False
        if self.ee is not None:
            self.ee.held["right"] = None
        self.perform(M.back_off_flat_steps(self.world, self.R, rest))

    def _held_bodies(self):
        """bodies the robot holds or has coupled now (for the physics monitor: contact with the hand is intended)"""
        out = []
        if self.knife_in_hand:
            out += list(self.knife.bodies) if hasattr(self.knife, "bodies") else [self.knife.root]
        if self.spoon_in_hand:
            out.append(self.spoon)
        ee = getattr(self, "ee", None)
        if ee is not None:
            for side in ("left", "right"):
                t = ee.held.get(side)
                b = getattr(ee, "bodies", {}).get(t) if t else None
                if b is not None:
                    out.append(b)
        for tag, body in self.pieces.items():                 # pieces attached to a gripper (twist, lift)
            if body.parent_connection is not None and body.parent_connection.parent is not self.world.root and \
                    "map" not in str(body.parent_connection.parent.name):
                out.append(body)
        return out

    def do_qcut(self):
        return self.do_quarter_cut()

    def do_slices(self):
        return self.do_slice_strokes([t for t in ("avocado_half_a", "avocado_half_b", "avocado_whole") if t in self.pieces])

    def do_peelpath(self):
        return self.do_peel_path([t for t in ("avocado_half_a", "avocado_half_b", "avocado_whole") if t in self.pieces])

    def do_quarter_cut(self):
        """The second cut round the seed, in the vertical plane through the long axis (QuarterRoundSeedAction)."""
        g = self.geometry()
        self._knife_ready()
        if self.hold is None:
            _, self.hold = AG.plan_hold(g)
        target = next((self.pieces[t] for t in ("avocado_half_a", "avocado_whole") if t in self.pieces), None)
        self.go("fruit")
        self.perform(M.hold_at_steps(self.world, self.L, g, self.hold) + [
            M.QuarterRoundSeedAction(object_to_cut=target, arm=self.R, tool=self.knife, align_frame=self.qalign,
                                     seed_centre=tuple(g.seed_centre),
                                     seed_semi_axes=(g.seed_length_m / 2, g.seed_width_m / 2), pointer_stride=5)])
        self.perform(M.let_go_at_steps(self.world, self.L, g, self.hold))
        self._knife_away()
        return "quartering cut performed (planned motion)"

    def do_slice_strokes(self, tags):
        """Lengthwise slicing strokes over each piece in ``tags`` (SliceStrokesAction)."""
        self._knife_ready()
        done = []
        for tag in tags:
            if tag not in self.pieces:
                continue
            c = self.pieces[tag].global_pose.to_np()[:3, 3]
            self.go("fruit")
            self.perform([M.SliceStrokesAction(object_to_cut=self.pieces[tag], arm=self.R, tool=self.knife,
                                               align_frame=self.qalign, centre=(c[0], c[1], self.top),
                                               top=0.045, depth=0.002, pointer_stride=5)])
            done.append(tag)
        self._knife_away()
        return f"slicing strokes over {done} (planned motion)"

    def do_peel_path(self, tags):
        """The spoon between flesh and skin of each piece (the scoop path at the piece)."""
        if not self.spoon_in_hand:
            self.go("standard")
            self.perform([ParkArmsAction(arms=self.pr2.all_arms)])   # from the knife work's end pose to a clean start
            self.near(self.spoon_home[1, 3]); self.perform(M.spoon_grasp_steps(self.world, self.R, self.spoon))
            M.attach(self.world, self.spoon, self.R)
            self.spoon_in_hand = True
            if self.ee is not None:
                self.ee.held["right"] = "spoon"
            self.tool_T_spoon = (np.linalg.inv(self.R.end_effector.tool_frame.global_pose.to_np()) @
                                 self.spoon.global_pose.to_np())
        self.go("fruit")
        done = []
        for tag in tags:
            if tag not in self.pieces:
                continue
            c = self.pieces[tag].global_pose.to_np()[:3, 3]
            g = self.geometry()                     # the scoop path (reachable, as in RemoveSeed) at this piece:
            under, out = M.scoop_waypoints(g)       # the spoon runs between flesh and skin
            dy = c[1] - g.seed_centre[1]
            path = [((p[0], p[1] + dy, p[2]), a) for p, a in under + out]
            self.perform(M.spoon_moves(self.world, self.R, path, self.tool_T_spoon))
            done.append(tag)
        self.put_spoon_back()
        return f"peeling paths over {done} (planned motion)"

    def do_twist(self):
        g = self.geometry()
        self.node.current_task = "TwistApart"
        expected = self.node.expect("TwistApart")
        self.holding_hand()
        self.exchange("right", "gripper")
        self.go("fruit")
        grasp, c = M.twist_steps(self.world, self.R, g)
        self.perform(M.hold_steps(self.world, self.L, g, dz=-0.012) + grasp)
        out = self.truth.twist_apart(self.twist_limit(g))
        self.last_twist = out
        rec = self.node.monitor("TwistApart", out, expected)
        if not out.ok:
            self.perform([M.gripper(self.R, True), M.move(self.world, self.R, c + [0, 0, 0.12], M.TOP_ACROSS)] +
                         M.let_go_steps(self.world, self.L, g))
            return f"{rec.verdict}: {rec.measured} (the halves stay together)"
        if out.outcome == "halved_torn":                            # the upper half shows the torn cavity wall
            T = self.pieces["avocado_half_b"].global_pose.to_np()
            self.drop_piece("avocado_half_b")
            self.add_piece("half_b", T, "avocado_half_b")
        hb = self.pieces["avocado_half_b"]
        M.attach(self.world, hb, self.R)
        self.perform(M.twist_motion(self.world, self.R, c))
        self.perform(M.put_aside_steps(self.world, self.R, self.place("half_aside", HALF_ASIDE), self.top, c[2] - g.cut_z))
        M.release(self.world, hb)
        self.perform([M.gripper(self.R, True), M.move(self.world, self.R, (*self.place("half_aside", HALF_ASIDE), self.top + 0.15),
                                                      M.rot_z(90) @ M.TOP_ACROSS)] + M.let_go_steps(self.world, self.L, g))
        return f"{rec.verdict}: {rec.measured}"

    def do_spoon(self):
        g = self.geometry()
        self.node.current_task = "RemoveSeed"
        expected = self.node.expect("RemoveSeed")
        if self.ee is not None and self.ee.held["right"] in ("probe", "gripper"):
            self.exchange("right", None)
        if not self.spoon_in_hand:
            self.go("standard")
            self.near(self.spoon_home[1, 3]); self.perform(M.spoon_grasp_steps(self.world, self.R, self.spoon))
            M.attach(self.world, self.spoon, self.R)
            self.spoon_in_hand = True
            if self.ee is not None:
                self.ee.held["right"] = "spoon"
            self.tool_T_spoon = (np.linalg.inv(self.R.end_effector.tool_frame.global_pose.to_np()) @
                                 self.spoon.global_pose.to_np())
        under, lift = M.scoop_waypoints(g)
        self.go("fruit")
        self.perform(M.spoon_moves(self.world, self.R, under, self.tool_T_spoon))
        F_max = min(25.0, EE.tool_capacity(EE.DESIGNS[ROBOT]["spoon"]))
        self.ee_terms["spoon"] = dict(spoon=EE.DESIGNS[ROBOT]["spoon"], F_max_N=round(F_max, 1))
        out = self.truth.remove_seed("spoon", F_max)
        rec = self.node.monitor("RemoveSeed", out, expected)
        self.remnant = out.truth.get("testa_remnant_fraction", 0.0) if out.ok else self.remnant
        self.gouged = bool(out.truth.get("gouges")) if out.ok else False
        if not out.ok:
            self.perform(M.spoon_moves(self.world, self.R, [lift[-1]], self.tool_T_spoon))
            return f"{rec.verdict}: {rec.measured} (the seed stays in)"
        T = self.pieces["avocado_half_a"].global_pose.to_np()
        self.drop_piece("avocado_half_a")
        self.add_piece("half_a_pitted", T, "avocado_half_a_pitted")
        self.half_clocks["avocado_half_a_pitted"] = self.half_clocks.pop("avocado_half_a")
        seed = self.add_piece("seed", T, "avocado_seed", annotate=False)
        M.attach(self.world, seed, self.R)
        drop = (*self.place("seed_drop", SEED_DROP), self.top + 0.022)
        self.perform(M.spoon_moves(self.world, self.R, lift + M.seed_drop_waypoints(drop), self.tool_T_spoon))
        p = seed.global_pose.to_np()[:3, 3]
        self.drop_piece("avocado_seed")                              # the seed rolls off the spoon onto the board
        self.add_piece("seed", resting(self.meshes, "seed", p[0], p[1], self.top), "avocado_seed", annotate=False)
        self.perform(M.spoon_moves(self.world, self.R, [((drop[0], drop[1], drop[2] + 0.10), 25.0)], self.tool_T_spoon))
        return f"{rec.verdict}: {rec.measured}"

    def do_reset(self):
        steps = []
        if self.ee is not None:
            for side in ("left", "right"):
                if self.ee.held[side] in self.ee.slots:
                    self.exchange(side, None)
        if self.spoon_in_hand:                                       # put the spoon back where it was
            self.put_spoon_back()
        if not self.knife_in_hand:                                   # take the knife up again where it lies
            rest = self.knife_rest_xyz()
            self.perform(steps + [M.gripper(self.R, True)] + M.lay_down_tool_steps(self.world, self.R, rest) +
                         [M.gripper(self.R, False)])
            M.attach(self.world, self.knife.root, self.R)
            self.knife_in_hand = True
            if self.ee is not None:
                self.ee.held["right"] = "knife"
            steps = [M.move(self.world, self.R, np.array(rest) + [0, 0, 0.15], M.KNIFE_FLAT)]
        self.perform(steps + [ParkArmsAction(arms=self.pr2.all_arms)])
        for tag in list(self.pieces):
            self.drop_piece(tag)
        self.new_avocado()
        self.agent, self.hold = None, None
        return "knife in the hand, spoon on the counter, a fresh avocado on the board"

    def put_spoon_back(self):
        self.go("standard")
        self.near(self.spoon_home[1, 3])
        steps, p, Rm = M.spoon_back_steps(self.world, self.R, self.spoon_home, self.tool_T_spoon)
        self.perform(steps)
        M.release(self.world, self.spoon)
        self.spoon_in_hand = False
        if self.ee is not None:
            self.ee.held["right"] = None
        self.perform([M.gripper(self.R, True), M.move(self.world, self.R, p + [0, 0, 0.12], Rm)])

    # %% corrective and preventive actions
    def do_peel_coat(self):
        """Lift the seed-coat sheets left in the cavity with the spoon tip (enforces 'cavity clean')."""
        g = self.geometry()
        if not self.spoon_in_hand:
            self.near(self.spoon_home[1, 3]); self.perform(M.spoon_grasp_steps(self.world, self.R, self.spoon))
            M.attach(self.world, self.spoon, self.R)
            self.spoon_in_hand = True
            self.tool_T_spoon = (np.linalg.inv(self.R.end_effector.tool_frame.global_pose.to_np()) @
                                 self.spoon.global_pose.to_np())
        self.perform(M.spoon_moves(self.world, self.R, M.peel_coat_waypoints(g), self.tool_T_spoon))
        out = self.truth.log.add(PRC.peel_seed_coat(None, self.truth.rng, self.remnant, passes=1),
                                 "food/avocado_process.py", self.truth.stage)
        self.remnant = out.truth["testa_remnant_fraction"]
        self.gouged = self.gouged or bool(out.truth["gouges"])
        seen = out.measured["testa_visible_in_cavity"]
        if not seen:                                                 # the cavity looks clean now
            T = self.pieces["avocado_half_a_pitted"].global_pose.to_np()
            clk = self.half_clocks.pop("avocado_half_a_pitted")
            self.drop_piece("avocado_half_a_pitted")
            self.add_piece("half_a_pitted_clean", T, "avocado_half_a_pitted")
            self.half_clocks["avocado_half_a_pitted"] = clk
            self.node.seed_coat = "removed"
        self.node.monitoring.append(SDT.MonitoringRecord("PeelSeedCoat", "P(clean after one pass) = 0.85",
                                                         "cavity clean" if not seen else "sheets still visible",
                                                         "as expected" if not seen else "unexpected", "", ""))
        return "cavity clean" if not seen else "seed-coat sheets still visible"

    def do_lemon(self, half_tag="avocado_half_a_pitted"):
        """Squeeze the lemon over a cut face (prevents browning; the juice itself is not simulated)."""
        if self.spoon_in_hand:
            self.put_spoon_back()
        self.exchange("right", "gripper")
        self.perform(M.lemon_grasp_steps(self.world, self.R, self.lemon_centre, self.lemon_width))
        M.attach(self.world, self.lemon, self.R)
        over = self.pieces[half_tag].global_pose.to_np()[:3, 3].copy()
        over[2] = self.top + 0.04
        self.perform(M.lemon_squeeze_steps(self.world, self.R, over, self.lemon_width))
        self.perform([M.move(self.world, self.R, self.lemon_centre + [0, 0, 0.12], M.TOP_ACROSS),
                      M.move(self.world, self.R, self.lemon_centre, M.TOP_ACROSS)])
        M.release(self.world, self.lemon)
        self.perform([M.gripper(self.R, True), M.move(self.world, self.R, self.lemon_centre + [0, 0, 0.15],
                                                      M.TOP_ACROSS)])
        return "lemon juice on the cut face"

    def keep_half(self, tag, treatment):
        """Treat and store a half for later. Lemon: PR2 motion; wrap, vacuum and fridge: emulated (no motion)."""
        if "lemon" in treatment:
            self.do_lemon(tag)
        c, _ = self.half_clocks[tag]
        self.half_clocks[tag] = (c, treatment)
        emulated = [t for t in ("wrap", "vacuum", "fridge") if t in treatment]
        self.node.monitoring.append(SDT.MonitoringRecord(f"Keep {tag.replace('avocado_', '')}", treatment,
                                                         treatment + (f" ({', '.join(emulated)} emulated: no PR2 "
                                                                      f"motion yet)" if emulated else ""),
                                                         "as expected", "", ""))

    def serve_halves(self, tags):
        """Serve halves (emulated: no PR2 motion); returns the hidden truth of their eating quality and look."""
        out = []
        for tag in tags:
            c, tr = self.half_clocks[tag]
            out.append(dict(tag=tag, quality=c.eating_quality, dE=c.dE, browned=c.browned, spoiled=c.spoiled,
                            treatment=tr))
            self.node.monitoring.append(SDT.MonitoringRecord(
                f"Serve {tag.replace('avocado_', '')} at {self.clock_h:.0f} h", "edible, not brown",
                f"eating quality {c.eating_quality:.2f}, dE {c.dE:.1f} (simulator truth)",
                "as expected" if c.eating_quality >= 0.6 and not c.browned else "unexpected", "", ""))
        return out

    # %% the agent's missions
    def rk_goal(self, q, otype="Avocado", location="cutting_board", attributes=()):
        from robokudo_msgs.action import Query
        g = Query.Goal()
        g.query, g.obj.type, g.obj.location = q, otype, location
        g.obj.attribute = list(attributes)
        return g

    def do_rk_detect(self):
        import avocado_robokudo as RK
        r = RK.query(self, self.rk_goal("detect"))
        return f"{r.text_result}: " + "; ".join(f"{o.uid} ({o.type}) at {[round(o.pose[0].pose.position.x, 3), round(o.pose[0].pose.position.y, 3), round(o.pose[0].pose.position.z, 3)]}" for o in r.res)

    def do_rk_examine(self):
        import avocado_robokudo as RK
        import avocado_sdt as SDT
        before = SDT.summary_line(self.node.belief, ("length_L", "diameter_D")) if self.node else ""
        r = RK.query(self, self.rk_goal("examine"))
        after = SDT.summary_line(self.node.belief, ("length_L", "diameter_D")) if self.node else ""
        return (f"{r.text_result}: " + "; ".join(f"{o.uid}: {', '.join(o.attribute)}" for o in r.res)
                + f" | SDT belief {before} -> {after} (truth L {self.truth.hp['length_L']:.1f}, D {self.truth.hp['diameter_D']:.1f})")

    def do_bws_self(self):
        """robot self-distances below 2 cm between bodies that are not parent and child"""
        from semantic_digital_twin.collision_checking.collision_matrix import CollisionCheck, CollisionMatrix
        rb = [b for b in self.pr2.bodies if b.has_collision()]
        adj = set()
        for b in rb:
            pc = b.parent_connection
            if pc is not None:
                adj.add(frozenset((id(b), id(pc.parent))))
        checks = {CollisionCheck.create_and_validate(a, b, 0.02) for i, a in enumerate(rb) for b in rb[i + 1:]
                  if frozenset((id(a), id(b))) not in adj}
        res = self.world.collision_manager.collision_detector.check_collisions(CollisionMatrix(checks))
        worst = sorted(res.contacts, key=lambda c: c.distance)[:12]
        return f"{len(res.contacts)} self pairs < 2 cm: " + "; ".join(
            f"{c.body_a.name.name}/{c.body_b.name.name} {1e3 * c.distance:.0f} mm" for c in worst)

    def do_bws_layout(self):
        """Check the scene template (P4, P8, P10): clearance between all items at rest, and reach of each place by the
        hand that uses it (collision avoidance on, from the parked pose, base costed)."""
        from semantic_digital_twin.collision_checking.collision_matrix import CollisionCheck, CollisionMatrix
        robot = {id(b) for b in self.pr2.bodies}
        ob = [b for b in self.world.bodies if b.has_collision() and id(b) not in robot
              and str(b.name.name) not in ("countertop", "counter_cabinet", "map")]
        res = self.world.collision_manager.collision_detector.check_collisions(CollisionMatrix(
            {CollisionCheck.create_and_validate(a, b, 0.05) for i, a in enumerate(ob) for b in ob[i + 1:]}))
        close = sorted((c for c in res.contacts if not ({str(c.body_a.name.name), str(c.body_b.name.name)} & {
            "cutting_board"} and any(t in str(c.body_a.name.name) + str(c.body_b.name.name) for t in ("avocado",)))
            and not any(h in str(c.body_a.name.name) + "|" + str(c.body_b.name.name) for h in ("holder|", "|holder"))),
            key=lambda c: c.distance)
        gaps = [f"{c.body_a.name.name}/{c.body_b.name.name} {1e3 * c.distance:.0f} mm" for c in close[:10]]
        reach = {}
        if self.scene is not None:
            P = self.scene["places"]
            targets = {k: (P[k][0], P[k][1], self.counter + P[k][2] + 0.08) for k in ("knife", "spoon", "lemon",
                                                                                     "half_aside", "seed_drop")}
            for t, (sx, sy) in self.scene["slots"].items():
                targets[f"slot_{t}"] = (sx, sy, self.counter + self.scene["station"]["slot_height"] + 0.08)
            for name, p in targets.items():
                arm = self.L if name == "slot_finray" else self.R
                try:
                    self.perform([ParkArmsAction(arms=[arm]), M.move(self.world, arm, np.array(p), M.TOP_ALONG_Y)])
                    tcp = arm.end_effector.tool_frame.global_pose.to_np()[:3, 3]
                    reach[name] = f"ok ({1e3 * float(np.linalg.norm(tcp - np.array(p))):.0f} mm)"
                except Exception as e:  # noqa: BLE001
                    reach[name] = f"FAILED ({type(e).__name__})"
            self.perform([ParkArmsAction(arms=self.pr2.all_arms)])
        return f"gaps < 50 mm: {gaps or 'none'} | reach from above: {reach}"

    def do_bws_ca(self):
        """what Giskard's collision avoidance sees now: the active matrix's pairs within their buffer zone"""
        cm = self.world.collision_manager
        with self.world.modify_world():
            cm.update_collision_matrix()
        res = cm.compute_collisions()
        rows = sorted([c for c in res.contacts if c.distance < cm.get_buffer_zone_distance(c.body_a, c.body_b) - 1e-4],
                      key=lambda c: c.distance - cm.get_buffer_zone_distance(c.body_a, c.body_b))
        return f"{len(rows)} pairs inside their buffer: " + "; ".join(
            f"{c.body_a.name.name}/{c.body_b.name.name} {1e3 * c.distance:.0f} mm "
            f"(buffer {1e3 * cm.get_buffer_zone_distance(c.body_a, c.body_b):.0f}, violated "
            f"{1e3 * cm.get_violated_distance(c.body_a, c.body_b):.0f})" for c in rows[:30])

    def do_bws_clearance(self):
        from semantic_digital_twin.collision_checking.collision_matrix import CollisionCheck, CollisionMatrix
        robot = {id(b) for b in self.pr2.bodies}
        rb = [b for b in self.world.bodies if b.has_collision() and id(b) in robot]
        ob = [b for b in self.world.bodies if b.has_collision() and id(b) not in robot]
        res = self.world.collision_manager.collision_detector.check_collisions(
            CollisionMatrix({CollisionCheck.create_and_validate(a, b, 0.3) for a in rb for b in ob}))
        worst = sorted(res.contacts, key=lambda c: c.distance)[:8]
        return "; ".join(f"{c.body_a.name.name}/{c.body_b.name.name} {1e3 * c.distance:.0f} mm" for c in worst)

    def do_look(self):
        import avocado_robokudo as RK
        r = RK.look(self)
        if "tissues" not in r:
            return f"RoboKudo pipeline did not reach the avocado annotator: {r}"
        return (f"RoboKudo: {r['object_hypotheses']} object hypotheses, avocado tissues seen {r['tissues']}, "
                f"seed coat visible {r['seed_coat_visible']} ({r['seconds']} s); colours {r.get('colours')}; "
                f"camera {r.get('camera')}")

    def do_bench(self):
        import vignette_bench as VB
        return VB.bench(self)

    def do_vignette(self):
        import avocado_vignette_run as V
        return V.run(self)

    def do_mission_now(self):
        return self.run_mission("guacamole_now")

    def do_mission_half(self):
        return self.run_mission("half_now_half_tomorrow")

    def do_mission_two_days(self):
        return self.run_mission("guacamole_in_two_days")

    def watch(self, after, t_start):
        """Goal watch after a step: goals now below their bound are reported with the reason and what is done."""
        st = dict(integrity=self.integrity(), seed=self.node.seed, remnant=self.remnant)
        for goal, p, bound, why in self.agent.reassess(self.clock_h - t_start, st):
            key = goal
            if key in self._watched:
                continue
            self._watched.add(key)
            action = {"cavity_clean": "enforcing it: peel the sheets off with the spoon tip",
                      "edible_at_service": "nothing restores ripeness after the cut: serving as asked, flagged",
                      "flesh_intact": "cannot be repaired: carry on, quality reduced"}.get(goal, "flagged")
            self.node.monitoring.append(SDT.MonitoringRecord(f"Goal watch after {after}", f"{goal} P >= {bound:g}",
                                                             f"P = {p:.2f}: {why}", "goal at risk", "", action))
            self.node._answer(f"Is the goal '{goal}' still safe?", f"no (P = {p:.2f} < {bound:g}): {why}; {action}",
                              "goal watch: the open goals re-predicted from the updated belief", "goal watch")

    def run_mission(self, name):
        m = AG.mission(name)
        t_start = self.clock_h
        self._watched = set()
        if self.node is None:
            self.do_detect()
        self.agent = AG.AvocadoAgent(self.node, m)
        # 1 information before deciding: squeeze if it is worth it and will not bruise
        force, voi, p_bruise, _ = self.node.value_of_squeeze()
        if force is not None:
            self.do_squeeze()
            self.watch("SqueezeTest", t_start)
        # 2 geometry: where the holding hand may be while the blade sweeps the cut plane
        g = self.geometry()
        cands, self.hold = AG.plan_hold(g)
        self.node._answer("Where may my holding hand be while the blade cuts?",
                          "; ".join(f"{c['name']}: pads {1e3 * c['tcp_height']:.0f} mm above the cut, clearance "
                                    f"{c['clearance_mm']:.0f} mm, " + ("grips" if c["grip"] else "cannot grip (fruit "
                                                                         "too low there)") for c in cands)
                          + f" -> {self.hold['name'] if self.hold else 'no safe hold'}",
                          "fruit profile from the belief means; blade held flat (+-6 mm); 10 mm clearance rule",
                          "geometry")
        # 3 decide: goals to enforce, risks to prevent, over the fruit's lifetime
        self.agent.hold_choice = dict(clear=self.hold is not None)
        best, dec = self.agent.decide()
        self.node._answer("Which plan, and why?", f"{dec.chosen}: {dec.why}", f"risks {dec.risks}; lifetime "
                          f"{dec.lifetime}", "mental simulation")
        if self.hold is None:
            return "stopped: no hold keeps the gripper clear of the blade"
        opt = best.option
        # 4 lifetime: keep it whole until it should be cut
        if opt.prepare_at_h > 0:
            self.node.monitoring.append(SDT.MonitoringRecord("Store whole", opt.keep_whole_in,
                                                             f"kept in the {opt.keep_whole_in} (emulated: no PR2 "
                                                             "motion yet)", "as expected", "", ""))
            self.advance_time(opt.prepare_at_h, opt.keep_whole_in)
            best, dec = self.agent.decide()                       # re-decide from the updated belief before cutting
            self.node._answer("Does the plan still hold before I cut?", f"{dec.chosen}: {dec.why}",
                              "re-deliberation after the storage time", "mental simulation")
            opt = best.option
        # 5 cut, enforcing 'scored'
        self.do_cut()
        if self.integrity() == "partly_scored":
            self.do_cut()
        self.watch("CutRoundSeed", t_start)
        # 6 twist, enforcing 'halves apart' (re-cut a stuck fruit once)
        self.do_twist()
        if self.integrity() in ("scored", "partly_scored"):
            self.do_cut()
            self.do_twist()
        apart = self.integrity() in ("halved", "halved_torn")
        self.watch("TwistApart", t_start)
        # 7 seed out (the knife twist is excluded by the safety rule)
        if apart:
            self.do_spoon()
        out = self.node.seed == "out"
        self.watch("RemoveSeed", t_start)
        # 8 cavity clean: peel the seed-coat sheets while they are seen (at most two passes)
        passes = 0
        while out and opt.peel_coat and self.remnant > 0.05 and passes < 2:
            self.do_peel_coat()
            passes += 1
        if self.spoon_in_hand:
            self.put_spoon_back()
        # 9 servings; a half kept for later is treated at once
        served = []
        halves = [t for t in ("avocado_half_b", "avocado_half_a_pitted") if t in self.half_clocks]
        later = [h for p, h in m.servings if h > m.first_service_h]
        for k, (portion, at_h) in enumerate(m.servings):
            wait = t_start + at_h - self.clock_h
            if wait > 0:
                self.advance_time(wait, "counter")
            if portion == "whole":
                served += self.serve_halves(halves)
            else:
                tag = halves[0] if k == 0 else halves[-1]
                served += self.serve_halves([tag])
                if k == 0 and later:
                    self.keep_half(halves[-1], opt.kept_treatment)
        # 10 audit: were the goals achieved and the risks prevented?
        twist_torn = self.integrity() == "halved_torn"
        observed = dict(halves_apart=apart, seed_out=out, cavity_clean=out and self.remnant <= 0.05,
                        flesh_intact=apart and not twist_torn and not getattr(self, "gouged", False),
                        edible_at_service=all(s["quality"] >= 0.6 for s in served),
                        fresh_at_service=not any(s["browned"] for s in served), bruise=self.bruised,
                        torn=twist_torn, gouge=getattr(self, "gouged", False), testa_left=out and self.remnant > 0.05,
                        hazard=False, blade_near_hand=getattr(self, "clearance_mm", 99) < 1e3 * AG.CLEARANCE_MIN - 0.5,
                        spoiled=any(s["spoiled"] for s in served), browned=any(s["browned"] for s in served))
        audits = self.agent.audit(observed)
        bad = [a for a in audits if a.status in ("missed", "occurred")]
        return (f"{m.label}: {dec.chosen}. " + (f"Not as intended: {', '.join(a.effect for a in bad)}" if bad else
                                                "every goal achieved, every risk prevented"))

    # %% queued questions
    def do_should_i_squeeze(self):
        self.node.value_of_squeeze()
        return self.node.answers[-1].answer

    def do_guacamole(self):
        self.node.decide()
        return self.node.answers[-1].answer

    def do_when_best(self):
        ag = AG.AvocadoAgent(self.node, AG.mission("guacamole_now"))
        txt = ag.lifetime_summary()
        self.node._answer("When is it best to eat?", txt, "lifetime model (ripening at the storage temperature, ripe "
                          "window, decline, spoilage) over the belief", "lifetime analysis")
        return txt

    def do_what_if(self):
        best, _ = self.node.what_if_halved_now()
        self.node.how_to_do_it(best)
        return self.node.answers[-3].answer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--do", default="", help="comma-separated commands to run headless, then exit")
    args, _ = ap.parse_known_args()
    k = AvocadoKitchen()
    say("avocado kitchen ready: " + ", ".join(c.label for c in k.commands.values()))
    if args.do:
        for n in args.do.split(","):
            k._last.clear()
            k.request(k.commands[n])
            k.serve(stop_when_idle=True)
        for c in k.commands.values():
            say(f"   {c.label:36s} available: {c.available[:80]:80s} last: {c.status[:120]}")
        if k.agent is not None:
            for d in k.agent.decisions:
                say(f"DECISION {d.chosen} | {d.why}")
            for a in k.agent.audits:
                say(f"AUDIT {a.kind:8s} {a.effect:18s} predicted {a.predicted:10s} observed {a.observed:4s} -> {a.status}")
        if k.node is not None:
            for m in k.node.monitoring:
                say(f"STEP {m.step:28s} {m.verdict:12s} {m.measured[:90]}")
        return k
    worker = threading.Thread(target=k.serve, daemon=True)
    worker.start()
    return k


if __name__ == "__main__":
    main()
