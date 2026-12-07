"""The decision queries against a small knowledge base through the real KnowRob worker (cram/knowrob_worker.py).
Added 2026-12-07 after the S6 grip query asked for a grip whose force IS the grip (entity and force variable both F)
and returned nothing for every instrument - silently: the hybrid design's minimum grip masked it."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1] / "cram"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
rdflib = pytest.importorskip("rdflib")
DES = pytest.importorskip("avocado_designators")
D = pytest.importorskip("avocado_decision_kb")


@pytest.fixture(scope="module")
def ask(tmp_path_factory):
    g = rdflib.Graph()
    D.tbox(g)
    D.abox(g, dict(forces=[dict(F=1.0, p=0.0, ok=True), dict(F=4.0, p=0.3, ok=False)],
                   grips=[dict(instrument="hand", F=0.5, p=0.0, ok=True), dict(instrument="hand", F=1.0, p=0.01, ok=True),
                          dict(instrument="hand", F=2.0, p=0.2, ok=False), dict(instrument="finray", F=3.0, p=0.0, ok=True)]))
    f = tmp_path_factory.mktemp("kb") / "live.ttl"
    f.write_text(g.serialize(format="turtle"))
    p = subprocess.Popen([sys.executable, str(HERE / "knowrob_worker.py"), str(DES.EXPLORER), str(f)],
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1)
    if not p.stdout.readline():
        pytest.skip("KnowRob worker unavailable")

    def q(query):
        p.stdin.write(json.dumps(dict(query=query)) + "\n")
        p.stdin.flush()
        r = json.loads(p.stdout.readline() or "{}").get("ok") or {}
        return (r.get("closed") or r.get("open") or {}).get("rows", [])
    yield q
    p.stdin.write("\n")
    p.stdin.flush()


def test_safe_grip_query_returns_the_strongest_certified_force(ask):
    rows = ask(DES.grip_designator("hand").query())
    assert sorted(float(r[1]) for r in rows) == [0.5, 1.0]


def test_squeeze_query(ask):
    rows = ask(DES.squeeze_designator().params["force"][0].query())
    assert [float(r[1]) for r in rows] == [1.0]
