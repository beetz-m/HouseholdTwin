"""Reach of the compact GARMI at the counter (cram/counter_world.py), measured before laying out the items (isaac-twin
gotcha: guessed layouts fail as 'stopped approaching a goal'). For each arm and a grid of points 3 cm above the
countertop, and for the poses the avocado motions use (from above; knife flat), a kinematic MoveManipulator run from the
park pose: reached or not. Writes data/garmi_reach.json.

    cram/run_garmi.sh python cram/garmi_reach.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from coraplex.robot_plans.actions.core.robot_body import MoveTorsoAction, ParkArmsAction  # noqa: E402
from semantic_digital_twin.datastructures.definitions import TorsoState  # noqa: E402
from semantic_digital_twin.robots.garmi import Garmi  # noqa: E402

import avocado_motions as M  # noqa: E402
from counter_world import COUNTER_FRONT_X, COUNTER_SIZE, COUNTER_TOP, counter_with_garmi, garmi_arms  # noqa: E402
from plan_running import perform_steps  # noqa: E402

X, Y = 2.4, 2.2
M.use_tool_convention("franka")
world = counter_with_garmi((X, Y))
g = Garmi.from_world(world)
perform_steps(world, g, [ParkArmsAction(arms=g.all_arms), MoveTorsoAction(torso_state=TorsoState.MID)])
state = world.state.data.copy()
out = []
xs = np.arange(COUNTER_FRONT_X + 0.08, COUNTER_FRONT_X + COUNTER_SIZE[0] - 0.05, 0.1)
ys = np.arange(Y - 0.55, Y + 0.56, 0.1)
t0 = time.time()
GL, GR = garmi_arms(g)
for arm_name, arm in (("right", GR), ("left", GL)):
    for x in xs:
        for y in ys:
            for orient, R in (("from above", M.TOP_ALONG_Y), ("knife flat", M.KNIFE_FLAT)):
                world.state.data[:] = state
                world.notify_state_change()
                p = np.array([x, y, COUNTER_TOP + 0.08])
                try:
                    perform_steps(world, g, [M.move(world, arm, p, R)])
                    ok = True
                except Exception as e:  # noqa: BLE001
                    ok = False
                out.append(dict(arm=arm_name, x=round(float(x), 3), y=round(float(y), 3), orient=orient, ok=ok))
            print(arm_name, round(x, 2), [r["ok"] for r in out[-2 * len(ys):]][::2].count(True), "of", len(ys), flush=True)
Path(HERE.parent / "data").mkdir(exist_ok=True)
(HERE.parent / "data/garmi_reach.json").write_text(json.dumps(dict(counter_top=COUNTER_TOP, front_x=COUNTER_FRONT_X,
                                                                   board=(X, Y), torso="mid", points=out,
                                                                   seconds=round(time.time() - t0)), indent=1))
print("done", sum(r["ok"] for r in out), "of", len(out))
