"""Head-camera position of GARMI at the working stance (counter_world: parked arms, torso MID, after the twin's camera
placement fix), for the layout facts' sight lines (cram/layout_facts.py). Writes data/garmi_camera_pose.json.

    cram/run_garmi.sh python cram/garmi_camera_pose.py
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from coraplex.robot_plans.actions.core.robot_body import MoveTorsoAction, ParkArmsAction  # noqa: E402
from semantic_digital_twin.datastructures.definitions import TorsoState  # noqa: E402
from semantic_digital_twin.robots.garmi import Garmi  # noqa: E402
from semantic_digital_twin.robots.robot_parts import Camera  # noqa: E402

from avocado_robokudo import place_head_camera  # noqa: E402
from counter_world import counter_with_garmi  # noqa: E402
from plan_running import perform_steps  # noqa: E402

world = counter_with_garmi((2.4, 2.2))
g = Garmi.from_world(world)
g.mobile_base.full_body_controlled = False
import os  # noqa: E402
from counter_world import COUNTER_TOP  # noqa: E402
LIFT = os.environ.get("REACH_LIFT", "MID")
perform_steps(world, g, [ParkArmsAction(arms=g.all_arms), MoveTorsoAction(torso_state=getattr(TorsoState, LIFT))])
place_head_camera(world)
out = {}
for cam in world.get_semantic_annotations_by_type(Camera):
    T = cam.root.global_pose.to_np()
    out[str(cam.root.name)] = dict(xyz=[round(float(v), 4) for v in T[:3, 3]],
                                   optical_axis=[round(float(v), 4) for v in T[:3, 2]])
shoulders = {}
from counter_world import garmi_arms  # noqa: E402
for name, arm in zip(("left", "right"), garmi_arms(g)):
    T = arm.root.global_pose.to_np()
    shoulders[name] = [round(float(v), 4) for v in T[:3, 3]]
base = g.root.global_pose.to_np()[:3, 3]
res = dict(stance=f"parked, torso {LIFT}, base at counter_world default", counter_top=COUNTER_TOP, lift=LIFT,
           shoulders=shoulders, base_xyz=[round(float(v), 4) for v in base],
           cameras=out, status="SIMULATION (measured in the twin's kinematic model)")
(HERE.parent / ("data/garmi_camera_pose.json" if "REACH_TAG" not in os.environ else
                f"data/garmi_camera_pose_{os.environ['REACH_TAG']}.json")).write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
