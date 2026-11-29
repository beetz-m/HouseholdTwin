"""The scene of a generated layout (cram/scene_generator.py): the fixed counter at its height, GARMI at its stance
with the chosen lift and parked arms, and every item on its support (round items as boxes of their diameter, the
twin's geometry where it exists comes later), then the physics check at rest: no penetration between any bodies
(robot x objects, objects x objects; resting contacts within 4 mm allowed) and the start posture's clearance to the
counter. Writes data/scenes/<name>_check.json.

    cram/run_garmi.sh python cram/scene_world.py data/scenes/<name>.json
"""
import json
import os
import sys
from pathlib import Path

L = json.loads(Path(sys.argv[1]).read_text())
os.environ["GARMI_COUNTER_TOP"] = str(L["counter"]["top"])       # before counter_world is imported
os.environ.setdefault("AVOCADO_ROBOT", L["design"])
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from coraplex.robot_plans.actions.core.robot_body import MoveTorsoAction, ParkArmsAction  # noqa: E402
from semantic_digital_twin.collision_checking.collision_matrix import CollisionCheck, CollisionMatrix  # noqa: E402
from semantic_digital_twin.datastructures.definitions import TorsoState  # noqa: E402
from semantic_digital_twin.robots.garmi import Garmi  # noqa: E402
try:
    from krrood_spatial_math.spatial_types import HomogeneousTransformationMatrix  # noqa: E402
except ImportError:
    from semantic_digital_twin.spatial_types.spatial_types import HomogeneousTransformationMatrix  # noqa: E402

import counter_world as CW  # noqa: E402
from plan_running import perform_steps  # noqa: E402

RGB = {"WorkSurface": (0.77, 0.60, 0.42), "ToolHome": (0.55, 0.40, 0.25), "Tool": (0.3, 0.3, 0.32),
       "ServingPlace": (0.95, 0.95, 0.93), "Container": (0.8, 0.88, 0.95), "WastePlace": (0.7, 0.7, 0.7),
       "Ingredient": (0.55, 0.7, 0.35), "Supply": (0.9, 0.8, 0.3), "ToolChangerStation": (0.43, 0.43, 0.47)}
board = L["items"].get("board")
world = CW.counter_with_garmi((board["x"], board["y"]) if board else (2.4, 2.2))
g = Garmi.from_world(world)
g.mobile_base.full_body_controlled = False
perform_steps(world, g, [ParkArmsAction(arms=g.all_arms),
                         MoveTorsoAction(torso_state=getattr(TorsoState, L["working_height"]["lift"]))])
top = CW.COUNTER_TOP
assert abs(top - L["counter"]["top"]) < 1e-9, (top, L["counter"]["top"])
items = L["items"]


def base_of(n):
    s = items[n].get("rests_on")
    return items[s]["top_m"] if s else 0.0


bodies = {}
for n in sorted(items, key=lambda k: items[k].get("rests_on") is not None):
    it = items[n]
    h = it["top_m"] - base_of(n)
    size = (2 * it["size"][0], 2 * it["size"][0], h) if it["shape"] == "circle" else (it["size"][0], it["size"][1], h)
    if n == "board":
        size = (it["size"][0], it["size"][1], h)
    world.merge_world_at_pose(CW._box_world(n, size, RGB.get(it["role"], (0.8, 0.8, 0.8))),
                              HomogeneousTransformationMatrix.from_xyz_rpy(it["x"], it["y"], top + base_of(n) + h / 2,
                                                                           reference_frame=world.root))
    bodies[n] = world.get_body_by_name(n)
robot = {id(b) for b in g.bodies}
coll = [b for b in world.bodies if b.has_collision()]
rb = [b for b in coll if id(b) in robot]
ob = [b for b in coll if id(b) not in robot]
checks = {CollisionCheck.create_and_validate(a, b, 0.05) for a in rb for b in ob}
checks |= {CollisionCheck.create_and_validate(a, b, 0.0) for i, a in enumerate(ob) for b in ob[i + 1:]}
res = world.collision_manager.collision_detector.check_collisions(CollisionMatrix(checks))
rows = []
for c in res.contacts:
    a, b = str(c.body_a.name.name), str(c.body_b.name.name)
    d = float(c.distance)
    rob = id(c.body_a) in robot or id(c.body_b) in robot
    support = {items.get(a, {}).get("rests_on"), items.get(b, {}).get("rests_on")}
    resting = (b in support or a in support or "counter" in a + b) and -d <= 0.004
    rows.append(dict(a=a, b=b, distance_mm=round(1e3 * d, 1), robot=rob,
                     verdict="penetration" if d < -0.003 and not resting else ("resting" if resting else
                                                                             ("within 5 cm" if rob else "touching"))))
pen = [r for r in rows if r["verdict"] == "penetration"]
near = sorted([r for r in rows if r["robot"]], key=lambda r: r["distance_mm"])[:8]
out = dict(layout=sys.argv[1], counter_top=top, lift=L["working_height"]["lift"], bodies=len(world.bodies),
           items_spawned=len(bodies), penetrations=pen, robot_closest=near,
           start_posture_clear=all(r["distance_mm"] >= 15 for r in rows if r["robot"]),
           status="SIMULATION (kinematic world, Bullet closest points)")
Path(sys.argv[1].replace(".json", "_check.json")).write_text(json.dumps(out, indent=1))
print(json.dumps(dict(items=len(bodies), penetrations=len(pen), start_posture_clear=out["start_posture_clear"],
                      robot_closest=near[:5], first_penetrations=pen[:5]), indent=1))
