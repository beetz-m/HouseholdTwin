#!/usr/bin/env bash
# Start the avocado explorer: rebuild the knowledge base and its recorded answers (a few seconds), export the 3D parts if
# they are missing, then serve http://127.0.0.1:${AVOCADO_EXPLORER_PORT:-8774}/ and open it.
#   AVOCADO_VENV           the assist stack's environment (krrood with KnowRob queries), default ~/.virtualenvs/cramera-assist
#   AVOCADO_EXPLORER_PORT  default 8774;  NO_OPEN=1 does not open a browser
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(dirname "$HERE")
PY=${AVOCADO_VENV:-$HOME/.virtualenvs/cramera-assist}/bin/python
PORT=${AVOCADO_EXPLORER_PORT:-8774}
cd "$ROOT"
[ -x "$PY" ] || { echo "no Python at $PY: set AVOCADO_VENV (the assist stack, docs/AVOCADO_LAB_LAPTOP.md step 2)"; exit 2; }
if ss -ltn | grep -q "127.0.0.1:$PORT "; then echo "port $PORT is in use: set AVOCADO_EXPLORER_PORT"; exit 2; fi
"$PY" avocado_explorer/build_kb.py > /dev/null
"$PY" -I avocado_explorer/run_queries.py | tail -1
if [ ! -f avocado_explorer/build/web/parts.json ]; then
  echo "exporting the 3D parts (needs manifold3d and shapely; or unpack the lab-data package)"
  "$PY" -I avocado_explorer/export_meshes.py || { echo "export failed: pip install shapely into $PY's environment, or unpack lab-data"; exit 1; }
fi
"$PY" -I avocado_explorer/server.py --port "$PORT" &
PID=$!
trap 'kill $PID 2>/dev/null' INT TERM
sleep 2
[ -n "${NO_OPEN:-}" ] || xdg-open "http://127.0.0.1:$PORT/" > /dev/null 2>&1 || true
wait $PID
