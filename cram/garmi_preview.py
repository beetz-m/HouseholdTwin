"""Show a compact GARMI variant at the countertop live in CRAMERA (visual check). Arms in the park pose, lift at mid.

    cram/run_garmi.sh python cram/garmi_preview.py hybrid|toolchanger|hands [live_port]
"""
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import counter_world as CW  # noqa: E402
from coraplex.robot_plans.actions.core.robot_body import MoveTorsoAction, ParkArmsAction  # noqa: E402
from cramera_bridge.visualization import LiveVisualization  # noqa: E402
from semantic_digital_twin.datastructures.definitions import TorsoState  # noqa: E402
from semantic_digital_twin.robots.garmi import Garmi  # noqa: E402
from plan_running import perform_steps  # noqa: E402

variant = sys.argv[1] if len(sys.argv) > 1 else "hybrid"
port = int(sys.argv[2]) if len(sys.argv) > 2 else 8782
CW.URDF = HERE / f"robots/garmi_{variant}/garmi_{variant}.urdf"
world = CW.counter_with_garmi((2.4, 2.2))
g = Garmi.from_world(world)
viz = LiveVisualization(world=world, port=port, read_ros_markers=False, read_robokudo_images=False).start()
perform_steps(world, g, [ParkArmsAction(arms=g.all_arms), MoveTorsoAction(torso_state=TorsoState.MID)],
              extensions=[viz.progress()])
print("preview live on", port, flush=True)
while True:
    time.sleep(5)
