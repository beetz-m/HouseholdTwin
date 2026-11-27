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
ROS_WS="${ROS_WORKSPACE:-$HOME/ros_ws}"
source /opt/ros/jazzy/setup.bash; source "$ROS_WS/install/setup.bash"
set -u
VENV="${AVOCADO_VENV:-$HOME/.virtualenvs/cramera-assist}"
export CRAMERA_DATA="$PWD/cramera_data_lab" HOUSEHOLD_APARTMENT="${HOUSEHOLD_APARTMENT:-iai}"
export AVOCADO_LIVE_PORT="${AVOCADO_LIVE_PORT:-8772}" AVOCADO_VIEWER_PORT="${AVOCADO_VIEWER_PORT:-8714}" AVOCADO_PANEL_PORT="${AVOCADO_PANEL_PORT:-8773}" PYTHONPATH="$PWD/..:${PYTHONPATH:-}"
VIEWER="${AVOCADO_VIEWER_PORT:-8714}"
mkdir -p "$CRAMERA_DATA/scenes"
if [ "${1:-}" != "--do" ] && ! ss -ltn | grep -q ":$VIEWER "; then
  nohup "$VENV/bin/cramera" --port "$VIEWER" --keep-running --no-browser > "$CRAMERA_DATA/viewer.log" 2>&1 &
  echo "viewer pid $! on :$VIEWER"
fi
echo "lab page: http://127.0.0.1:${AVOCADO_PANEL_PORT:-8773}/   (3D view alone: http://127.0.0.1:$VIEWER/?live=http://127.0.0.1:$AVOCADO_LIVE_PORT)"
CORAPLEX_VISUALIZATION=none exec "$VENV/bin/python" avocado_lab.py "$@"
