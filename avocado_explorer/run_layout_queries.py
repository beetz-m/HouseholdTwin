"""
Answer every competency question of layout_queries.json with the KnowRob engine over the scene-arrangement knowledge
base (layout_kb.py, krrood) and compare the decided world's rows with the question's SPARQL gold (rdflib over the same
Turtle), the way run_queries.py does for the avocado explorer: a negation marked "closure" must stay undetermined in the
open world and be decided by the declared closure; one marked "witness" must be decided in the open world already (a
positive witness refutes it).

Rebuilds the knowledge base from data/layout_facts.json first. Writes build/layout_answers.json; exit 1 on any
difference.

    ~/.virtualenvs/cramera-assist/bin/python avocado_explorer/run_layout_queries.py
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import layout_kb  # noqa: E402
from run_queries import gold_rows, norm  # noqa: E402


def short(v: str) -> str:
    return v.rsplit("#", 1)[-1] if v.startswith("http") else v


def main() -> int:
    from rdflib import Graph
    summary = layout_kb.build()
    t0 = time.time()
    kb = layout_kb.LayoutKB()
    load_s = round(time.time() - t0, 1)
    g = Graph()
    for f in layout_kb.FILES:
        g.parse(f)
    q = layout_kb.questions()
    out, bad = [], 0
    for x in q["questions"]:
        a = kb.ask(x["query"])
        gold = gold_rows(g, x["gold"], q["prefixes"])
        decided = a["closed"] or a["open"]
        rows = decided["rows"] if decided else []
        agree = a["columns"] == x["columns"] and norm(rows) == norm(gold)
        note = ""
        if "not(" in x["query"] and x.get("negation") == "witness" and agree:   # refuted by a witness: open world decides
            agree = norm(a["open"]["rows"]) == norm(gold) and not a["open"]["undetermined"]
            note = "decided in the open world by witnesses" if agree else "the open world did not decide it"
        elif "not(" in x["query"] and x.get("negation", "closure") == "closure" and agree:
            agree = norm(a["open"]["rows"]) != norm(gold) or not gold
            undetermined = len(a["open"]["undetermined"])
            agree = agree and (undetermined > 0 or not a["open"]["rows"])
            note = f"open world: {len(a['open']['rows'])} rows, {undetermined} undetermined; closure decides"
        bad += not agree
        out.append(dict(id=x["id"], level=x["level"], text=x["text"], query=x["query"], columns=a["columns"],
                        status=a["status"], message=a["message"], open=a["open"], closed=a["closed"],
                        rows=[[short(v) for v in r] for r in rows], gold_rows=len(gold), agree=agree, note=note,
                        ms=a["ms"]))
        print(f"{x['id']:4s} {'ok ' if agree else 'BAD'} {a['status']:10s} rows {len(rows):3d} gold {len(gold):3d}  {note}"
              f"{'' if agree else '  engine ' + str(norm(rows)[:4]) + ' gold ' + str(norm(gold)[:4])}")
    commit = subprocess.run(["git", "-C", str(HERE), "rev-parse", "--short", "HEAD"], capture_output=True,
                            text=True).stdout.strip()
    rec = dict(engine="krrood KnowRobQueryEngine (assist stack), open world + declared closure", load_s=load_s,
               kb=summary, commit=commit, answered=time.strftime("%Y-%m-%d %H:%M"),
               agree=sum(o["agree"] for o in out), total=len(out), pending=q.get("pending", []), questions=out)
    (layout_kb.BUILD / "layout_answers.json").write_text(json.dumps(rec, indent=1))
    print(f"{rec['agree']}/{rec['total']} agree with the gold; KB load {load_s} s")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
