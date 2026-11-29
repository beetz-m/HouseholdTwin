"""Compare generated layouts of task variants (e.g. a P17 ablation: with and without the ingredient tray) on the
stage-1 measures: items without a place, wrong-side placements, places of unknown reach, reachability index of the
holding hand's items, use-weighted distance to the board. python3 scripts/compare_layouts.py TASK_A TASK_B"""
import json
import sys
from pathlib import Path

D = Path(__file__).resolve().parent.parent / "data/scenes"
print(f"{'task':20s} {'design':11s} {'no place':>8s} {'wrong side':>10s} {'reach unk.':>10s} {'left idx min/mean':>18s} "
      f"{'uses x dist':>11s} {'top-level left items':>20s}")
for t in sys.argv[1:]:
    for d in ("hybrid", "toolchanger", "hands"):
        L = json.loads((D / f"{d}_{t}_top090.json").read_text())
        E, I = L["explanation"], L["items"]
        none = [n for n, e in E.items() if e["reason"].startswith("NO")]
        terms = {n: e["terms"] for n, e in E.items() if "terms" in e}
        wrong = [n for n, x in terms.items() if x["wrong_side"] > 0]
        unk = [n for n, e in E.items() if "UNKNOWN" in e["reason"]]
        left = [x["reach_index"] for n, x in terms.items() if x["hand"] == "left"]
        uses = L["requirements"]["uses"]
        wd = sum(x["distance"] * uses.get(n.replace("_holder", ""), 1) for n, x in terms.items())
        top_left = [n for n, i in I.items() if i["hand"] == "left" and not i.get("rests_on")]
        print(f"{t:20s} {d:11s} {len(none):8d} {len(wrong):10d} {len(unk):10d} "
              f"{min(left):8.2f} / {sum(left) / len(left):4.2f}   {wd:11.2f} {len(top_left):20d}  "
              f"{'no place: ' + ','.join(none) if none else ''} {'wrong: ' + ','.join(wrong) if wrong else ''}")
