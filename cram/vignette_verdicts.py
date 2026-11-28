"""Each scene's verdict over the scenario recordings (cram/avocado_vignette_run.py), for the research workbench.

    python cram/vignette_verdicts.py [scene ...]      (default: every recording whose scene.json has a 'vignette')

Writes data/vignette_verdicts.json: per run its robot, fruit and the ten verdicts; per scene the best verdict over
the runs (SHOWN > PARTLY > NOT > NOT REACHED), the runs that reach it and the simplification each names. The
workbench shows these as the scenes' lab state (computed, not assessed by hand).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCENES = HERE / "cramera_data_lab" / "scenes"
OUT = HERE.parent / "data" / "vignette_verdicts.json"
RANK = {"SHOWN": 3, "PARTLY": 2, "NOT": 1, "NOT REACHED": 0}


def main(names):
    if not names:
        names = sorted(p.parent.name for p in SCENES.glob("vignette_*/scene.json")      # GARMI only (2026-11-28)
                       if (d := json.loads(p.read_text())).get("vignette")
                       and d.get("robotVariant") in ("hybrid", "toolchanger", "hands"))
    runs, best = [], {}
    for n in names:
        d = json.loads((SCENES / n / "scene.json").read_text())
        v = d.get("vignette") or []
        fruit = next((f.split("fruit=")[1] for s in v for f in s.get("facts", []) if "fruit=" in f), None)
        runs.append(dict(scene=n, robot=d.get("robotVariant", "pr2"), fruit=fruit or n.split("_")[2] if n.count("_") >= 2
                         else None, verdicts={s["id"]: s["verdict"] for s in v},
                         lines={s["id"]: [f"{l['who']}: {l['text']}" for l in s.get("lines", [])] for s in v}))
        for s in v:
            b = best.setdefault(s["id"], dict(title=s["title"], verdict="NOT REACHED", runs=[], notes={}))
            if RANK[s["verdict"]] > RANK[b["verdict"]]:
                b.update(verdict=s["verdict"], runs=[n])
            elif RANK[s["verdict"]] == RANK[b["verdict"]]:
                b["runs"].append(n)
            if s.get("note"):
                b["notes"][n] = s["note"]
    doc = dict(status="SIMULATION: kinematic runs on the twin's process models (quartering, slicing, peeling laws "
                      "ILLUSTRATIVE)", runs=runs, scenes=best)
    OUT.write_text(json.dumps(doc, indent=1))
    for sid, b in best.items():
        print(f"{sid:4s} {b['verdict']:12s} {', '.join(b['runs'])}")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main(sys.argv[1:])
