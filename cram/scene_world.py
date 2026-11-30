"""The scene of a generated layout (cram/scene_generator.py): the fixed counter at its height, GARMI at its stance
with the chosen lift and parked arms, and every item on its support (round items as boxes of their diameter, the
twin's geometry where it exists comes later), then the physics check at rest: no penetration between any bodies
(robot x objects, objects x objects; resting contacts within 4 mm allowed) and the start posture's clearance to the
counter. Writes data/scenes/<name>_check.json.

    cram/run_garmi.sh python cram/scene_world.py data/scenes/<name>.json [--live PORT]

With --live the scene stays up as a live CRAMERA session (viewer: ?layout=scene&live=http://127.0.0.1:PORT). Items
use the twin's models where they exist (eggs: food/egg.py shell geometry; cup and bowls: open vessels of the
catalogue's size; egg carton with six eggs), boxes otherwise.
"""
import json
import os
import sys
from pathlib import Path

L = json.loads(Path(sys.argv[1]).read_text())
LIVE = int(sys.argv[sys.argv.index("--live") + 1]) if "--live" in sys.argv else None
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


import numpy as np  # noqa: E402
from egg_kitchen import _mesh_body, _place, egg_mesh, vessel_mesh  # noqa: E402
from egg_kitchen import disc_mesh  # noqa: E402
VESSEL_RGB = {"cup": (0.95, 0.95, 0.93), "bowl": (0.80, 0.86, 0.92), "waste_bowl": (0.62, 0.62, 0.62)}
KIND_RGB = {"BreadSlices": (0.86, 0.72, 0.50), "ButterDish": (0.97, 0.93, 0.70), "Cheese": (0.98, 0.80, 0.30),
            "Lettuce": (0.40, 0.70, 0.30), "Tomato": (0.85, 0.20, 0.15), "Lemon": (0.95, 0.85, 0.25),
            "Avocado": (0.25, 0.35, 0.18), "Knife": (0.75, 0.76, 0.78), "Spoon": (0.75, 0.76, 0.78),
            "Plate": (0.96, 0.96, 0.95)}
bodies, extra = {}, []
for n in sorted(items, key=lambda k: items[k].get("rests_on") is not None):
    it = items[n]
    h = it["top_m"] - base_of(n)
    z0 = top + base_of(n)
    size = (2 * it["size"][0], 2 * it["size"][0], h) if it["shape"] == "circle" else (it["size"][0], it["size"][1], h)
    if n == "board":
        size = (it["size"][0], it["size"][1], h)
    if it["kind"] == "StrikeSpot":                          # a place on the board, not a body
        continue
    T = np.eye(4)
    T[:3, 3] = (it["x"], it["y"], z0)
    if it["kind"] in ("Cup", "Bowl"):                      # open vessels of the catalogue's radius and height
        path = vessel_mesh(f"scene_{n}_{int(1000 * it['size'][0])}_{int(1000 * h)}", it["size"][0], h)
        bodies[n] = _place(world, _mesh_body(n, path, VESSEL_RGB.get(n, (0.9, 0.9, 0.9))), T)
        continue
    if it["kind"] == "BreadRack":                          # a rack base with three slices standing across y
        # slices stand with their thickness along y (pitch along y), so the hand takes one in its measured standard
        # orientation (fingers closing along y, the reach map's "from above"); a turned hand stalled (sandwich step 1)
        base_h, sl = 0.02, (0.11, 0.012, 0.11)               # slice: 12 mm thick, 110 x 110 mm (ILLUSTRATIVE)
        world.merge_world_at_pose(CW._box_world(n, (size[0], size[1], base_h), (0.55, 0.40, 0.25)),
                                  HomogeneousTransformationMatrix.from_xyz_rpy(it["x"], it["y"], z0 + base_h / 2,
                                                                               reference_frame=world.root))
        bodies[n] = world.get_body_by_name(n)
        toward = -1 if it["y"] > items["board"]["y"] else 1    # slice 1 is the one nearest the board
        for i, dy in enumerate((0.05 * toward, 0.0, -0.05 * toward)):   # 50 mm pitch
            world.merge_world_at_pose(CW._box_world(f"bread_slice_{i + 1}", sl, (0.86, 0.72, 0.50)),
                                      HomogeneousTransformationMatrix.from_xyz_rpy(
                                          it["x"], it["y"] + dy, z0 + base_h + sl[2] / 2, reference_frame=world.root))
            extra.append(world.get_body_by_name(f"bread_slice_{i + 1}"))
        continue
    if it["kind"] == "ButterDish":                         # a dish base with a block of butter on it (the knife dips in)
        dish_h = 0.015
        world.merge_world_at_pose(CW._box_world(n, (size[0], size[1], dish_h), (0.92, 0.92, 0.90)),
                                  HomogeneousTransformationMatrix.from_xyz_rpy(it["x"], it["y"], z0 + dish_h / 2,
                                                                               reference_frame=world.root))
        bodies[n] = world.get_body_by_name(n)
        bh = h - dish_h                                    # butter up to the item's height (ILLUSTRATIVE block)
        world.merge_world_at_pose(CW._box_world("butter_block", (size[0] - 0.03, size[1] - 0.04, bh), (0.98, 0.90, 0.55)),
                                  HomogeneousTransformationMatrix.from_xyz_rpy(it["x"], it["y"], z0 + dish_h + bh / 2,
                                                                               reference_frame=world.root))
        extra.append(world.get_body_by_name("butter_block"))
        continue
    if it["kind"] == "EggCarton":                        # a carton tray with six eggs standing in two rows
        tray_h = 0.03
        world.merge_world_at_pose(CW._box_world(n, (size[0], size[1], tray_h), (0.78, 0.70, 0.56)),
                                  HomogeneousTransformationMatrix.from_xyz_rpy(it["x"], it["y"], z0 + tray_h / 2,
                                                                               reference_frame=world.root))
        bodies[n] = world.get_body_by_name(n)
        for i, (dx, dy) in enumerate([(dx, dy) for dx in (-0.027, 0.027) for dy in (-0.055, 0.0, 0.055)]):
            Te = np.eye(4)
            Te[:3, 3] = (it["x"] + dx, it["y"] + dy, z0 + tray_h)
            extra.append(_place(world, _mesh_body(f"egg_{i + 1}", egg_mesh(3), (0.93, 0.91, 0.86)), Te))
        continue
    if it["shape"] == "circle" and it["kind"] in KIND_RGB:  # round food and plates as discs of their diameter
        path = disc_mesh(f"scene_disc_{int(1000 * it['size'][0])}_{int(1000 * h)}", it["size"][0], h)
        bodies[n] = _place(world, _mesh_body(n, path, KIND_RGB[it["kind"]]), T)
        continue
    world.merge_world_at_pose(CW._box_world(n, size, KIND_RGB.get(it["kind"], RGB.get(it["role"], (0.8, 0.8, 0.8)))),
                              HomogeneousTransformationMatrix.from_xyz_rpy(it["x"], it["y"], z0 + h / 2,
                                                                           reference_frame=world.root))
    bodies[n] = world.get_body_by_name(n)
carton = next((k for k, v in items.items() if v.get("kind") in ("EggCarton", "BreadRack")), None)
for e in extra:                                            # eggs and slices rest on their carton / rack
    items.setdefault(str(e.name.name), dict(rests_on="butter_dish" if str(e.name.name) == "butter_block" else carton))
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
print(json.dumps(dict(items=len(bodies) + len(extra), penetrations=len(pen), start_posture_clear=out["start_posture_clear"],
                      robot_closest=near[:5], first_penetrations=pen[:5]), indent=1))

if LIVE:
    import time
    from cramera_bridge.visualization import LiveVisualization
    viz = LiveVisualization(world=world, port=LIVE, read_ros_markers=False, read_robokudo_images=False).start()
    perform_steps(world, g, [ParkArmsAction(arms=g.all_arms)], extensions=[viz.progress()])
    print(f"scene live: http://127.0.0.1:8714/?layout=scene&live=http://127.0.0.1:{LIVE}", flush=True)
    while True:
        time.sleep(5)
