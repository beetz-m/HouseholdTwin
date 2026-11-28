#!/usr/bin/env bash
# Run a script against the compact GARMI on the assist stack (ROS workspace for garmi_description's meshes).
set -eo pipefail
if [ -z "${ROS_WORKSPACE:-}" ] && [ ! -d "$HOME/ros_ws/install" ] && [ -d "$HOME/WORK/ros2_ws/install" ]; then ROS_WORKSPACE="$HOME/WORK/ros2_ws"; fi
source /opt/ros/jazzy/setup.bash; source "${ROS_WORKSPACE:-$HOME/ros_ws}/install/setup.bash"
cd "$(dirname "$0")/.."
VENV="${AVOCADO_VENV:-$HOME/.virtualenvs/cramera-assist}"
[ -f cram/robots/garmi_hybrid/garmi_hybrid.urdf ] || "$VENV/bin/python" cram/garmi_compact.py
export PYTHONPATH="$PWD:$PWD/cram:${PYTHONPATH:-}" CORAPLEX_VISUALIZATION=none
shift_py=$1; shift
[ "$shift_py" = python ] && exec "$VENV/bin/python" "$@"
exec "$shift_py" "$@"
