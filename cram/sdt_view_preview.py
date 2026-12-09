"""Preview of the lab page's SDT tab without the robot lab (no ROS, no CRAM motion): a stand-in kitchen with a real SDT
node (belief after squeezes) and a register fruit as the hidden truth, served with the lab page and the same
/api/sdt endpoints (cram/avocado_sdt_view.py). For developing and screenshotting the tab; the real tab runs in
cram/avocado_lab.py.

    PYTHONPATH=.. ~/.virtualenvs/cramera-assist/bin/python sdt_view_preview.py [--seed 1006] [--port 8790]
    then http://127.0.0.1:8790/#sdt
"""
import argparse
import json
import os
import sys
import types
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import avocado_sdt as SDT  # noqa: E402
import avocado_sdt_view as SV  # noqa: E402
from food.avocado import Avocado  # noqa: E402
from food.params import sample  # noqa: E402


def stand_in(seed, instrument="hand", presses=2):
    hp = {k: v for k, v in sample("avocado", seed).items() if not k.startswith("_")}
    truth = types.SimpleNamespace(hp=hp, avo=Avocado(seed, overrides=hp), stage=float(hp["ripeness_stage"]))
    node = SDT.AvocadoSDT.on_detection("avocado_1", seed=seed)
    node.squeeze_instrument = instrument
    node.ee_limits = dict(cut=40.0, twist=0.99, spoon=25.0)
    import numpy as np
    from food import avocado_belief as AB
    from food.end_effector import squeeze_reading
    P = {k: np.array([float(hp[k])]) for k in AB.RANDOM}
    P["bruised"], P["testa_flesh"] = np.array([False]), np.array([hp["testa_adheres_to"] == "flesh"])
    k_true = float(AB.derived(P)["squeeze_k_N_per_mm"][0])
    rng = np.random.default_rng([seed, 11])
    for _ in range(presses):                         # readings from the true fruit through the sensor model
        node.monitor_squeeze(squeeze_reading(instrument, 4.0, k_true, rng), 4.0)
    return types.SimpleNamespace(node=node, truth=truth, route_verdicts={}, decision_limits=None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1006)
    ap.add_argument("--port", type=int, default=8790)
    a = ap.parse_args()
    k = stand_in(a.seed)
    html = (Path(HERE) / "avocado_lab.html").read_text()
    state = dict(commands=[], busy=None, queued=0, log=[dict(clock="", name="preview", state="stand-in kitchen",
                                                              detail=f"fruit seed {a.seed}")],
                 answers=[], belief=[], monitoring=[], imagined=[], decisions=[], options=[], audit=[], saved=[],
                 viewer="about:blank")

    class H(BaseHTTPRequestHandler):
        def log_message(self, *x):
            pass

        def reply(self, body, ctype="application/json"):
            data = body.encode()
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path.split("#")[0] in ("/", "/index.html"):
                return self.reply(html, "text/html; charset=utf-8")
            if self.path == "/api/state":
                return self.reply(json.dumps(state))
            if self.path == "/api/sdt":
                return self.reply(json.dumps(SV.snapshot(k), default=str))
            self.send_response(404)
            self.end_headers()

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0)) or 0) or b"{}")
            if self.path == "/api/sdt/whatif":
                return self.reply(json.dumps(SV.whatif(k, body), default=str))
            self.send_response(404)
            self.end_headers()

    print(f"SDT preview: http://127.0.0.1:{a.port}/#sdt", flush=True)
    ThreadingHTTPServer(("127.0.0.1", a.port), H).serve_forever()


if __name__ == "__main__":
    main()
