#!/usr/bin/env bash
# CRAMERA lab "Preparing an avocado" on the assistance labs' stack (~/.virtualenvs/cramera-assist, STACK.md of
# ~/WORK/cramera-assistance). Starts the lab's own viewer (AVOCADO_VIEWER_PORT, default 8714) unless one runs there,
# then the live kitchen (AVOCADO_LIVE_PORT, default 8772) and the lab page (AVOCADO_PANEL_PORT, default 8773).
# Recordings go to cram/cramera_data_lab/scenes. AVOCADO_VENV and ROS_WORKSPACE override the stack paths.
# Laptop setup: docs/AVOCADO_LAB_LAPTOP.md.
#   cram/avocado_lab.sh                 interactive: open http://127.0.0.1:8773/ (lab page: 3D view + controls)
#   cram/avocado_lab.sh --do detect,squeeze,cut,twist,spoon     scripted run, recorded, exits
set -eo pipefail
cd "$(dirname "$0")"
# the ROS workspace with iai_pr2_description and iai_apartment: $ROS_WORKSPACE, else ~/ros_ws, else ~/WORK/ros2_ws
if [ -z "${ROS_WORKSPACE:-}" ] && [ ! -d "$HOME/ros_ws/install" ] && [ -d "$HOME/WORK/ros2_ws/install" ]; then
  ROS_WORKSPACE="$HOME/WORK/ros2_ws"
fi
ROS_WS="${ROS_WORKSPACE:-$HOME/ros_ws}"
source /opt/ros/jazzy/setup.bash; source "$ROS_WS/install/setup.bash"
set -u
VENV="${AVOCADO_VENV:-$HOME/.virtualenvs/cramera-assist}"
export CRAMERA_DATA="$PWD/cramera_data_lab" HOUSEHOLD_APARTMENT="${HOUSEHOLD_APARTMENT:-iai}"
export AVOCADO_LIVE_PORT="${AVOCADO_LIVE_PORT:-8772}" AVOCADO_VIEWER_PORT="${AVOCADO_VIEWER_PORT:-8714}" AVOCADO_PANEL_PORT="${AVOCADO_PANEL_PORT:-8773}" PYTHONPATH="$PWD/..:${PYTHONPATH:-}"
VIEWER="${AVOCADO_VIEWER_PORT:-8714}"
mkdir -p "$CRAMERA_DATA/scenes"
# AVOCADO_ROBOT=hybrid|toolchanger|hands: GARMI at a single countertop (cram/garmi_compact.py, counter_world.py)
export AVOCADO_ROBOT="${AVOCADO_ROBOT:-hybrid}"   # GARMI only (user decision 2026-11-28); pr2 = the old apartment kitchen
if [ "$AVOCADO_ROBOT" != pr2 ] && [ ! -f "robots/garmi_$AVOCADO_ROBOT/garmi_$AVOCADO_ROBOT.urdf" ]; then "$VENV/bin/python" garmi_compact.py; fi
# the KnowRob pane of the lab's scenes (avocado_knowrob: KnowRob queries over the avocado knowledge base, answers shown
# on the kitchen's bodies; also puts the Layers menu into the playback footer), installed once into the environment
"$VENV/bin/pip" show -q cramera-avocado-knowrob > /dev/null 2>&1 || "$VENV/bin/pip" install -q -e "$PWD/avocado_knowrob" --no-deps
if [ "${1:-}" != "--do" ] && ! ss -ltn | grep -q ":$VIEWER "; then
  nohup "$VENV/bin/cramera" --port "$VIEWER" --keep-running --no-browser > "$CRAMERA_DATA/viewer.log" 2>&1 &
  echo "viewer pid $! on :$VIEWER"
fi
echo "lab page: http://127.0.0.1:${AVOCADO_PANEL_PORT:-8773}/   (3D view alone: http://127.0.0.1:$VIEWER/?live=http://127.0.0.1:$AVOCADO_LIVE_PORT)"
echo "CRAMERA with the KnowRob pane: http://127.0.0.1:$VIEWER/?live=http://127.0.0.1:$AVOCADO_LIVE_PORT  (recording: ?scene=avocado_halve_pit)"
CORAPLEX_VISUALIZATION=none exec "$VENV/bin/python" avocado_lab.py "$@"
