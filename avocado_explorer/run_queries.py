"""
Answer every competency question of queries.json with the KnowRob engine (explorer_kb.py over avokb.py, krrood) and
compare the decided world's rows with the question's SPARQL gold (rdflib over the same Turtle). For a query with a
negation the open world must leave the gold rows undetermined (not decided) and the declared closure must decide them;
a negation marked "disjointness" must be decided in the open world already.

Writes build/answers.json (each question: the query, both worlds, the view commands, the gold, agree). Exit 1 on any
difference.

    ~/.virtualenvs/cramera-assist/bin/python avocado_explorer/run_queries.py
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import avokb  # noqa: E402
import explorer_kb  # noqa: E402


def gold_rows(graph, q, prefixes) -> list[list[str]]:
    head = "".join(f"PREFIX {k}: <{v}>\n" for k, v in prefixes.items())
    head += "PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>\n"
    return sorted([[str(v) for v in r] for r in graph.query(head + q)])


def norm(rows):
    def one(v):
        if str(v) in ("True", "False"):                    # krrood writes Python booleans, rdflib xsd:boolean
            return str(v).lower()
        try:
            return f"{float(v):.6g}"
        except ValueError:
            return v
    return sorted([[one(v) for v in r] for r in rows])


def main() -> int:
    from rdflib import Graph
    t0 = time.time()
    kb = explorer_kb.ExplorerKB()
    load_s = round(time.time() - t0, 1)
    g = Graph()
    for f in explorer_kb.ExplorerKB.FILES:
        g.parse(f)
    q = avokb.questions()
    out, bad = [], 0
    for x in q["questions"]:
        a = kb.ask(x["query"])
        gold = gold_rows(g, x["gold"], q["prefixes"])
        decided = a["closed"] or a["open"]
        rows = decided["rows"] if decided else []
        agree = a["columns"] == x["columns"] and norm(rows) == norm(gold)
        has_neg = "not(" in x["query"] and x.get("negation", "closure") == "closure"
        if "not(" in x["query"] and x.get("negation") == "disjointness" and agree:
            agree = norm(a["open"]["rows"]) == norm(gold)
            note = "decided in the open world by disjointness" if agree else "disjointness did not decide the negation"
        elif has_neg and agree:   # the open world must not decide what only the closure decides
            agree = norm(a["open"]["rows"]) != norm(gold) or not gold
            note = "open world undetermined, closure decides" if agree else "the open world decided a negation"
        else:
            note = ""
        bad += not agree
        out.append(dict(id=x["id"], level=x["level"], text=x["text"], query=x["query"], formatted=a.get("formatted"),
                        columns=a["columns"],
                        status=a["status"], message=a["message"], open=a["open"], closed=a["closed"], view=a["view"],
                        gold_rows=len(gold), agree=agree, note=note, ms=a["ms"]))
        print(f"{x['id']:4s} {'ok ' if agree else 'BAD'} {a['status']:10s} rows {len(rows):3d} gold {len(gold):3d}"
              f"  {note}{'' if agree else '  engine ' + str(norm(rows)[:4]) + ' gold ' + str(norm(gold)[:4])}")
    try:
        commit = subprocess.run(["git", "-C", str(HERE), "rev-parse", "--short", "HEAD"], capture_output=True,
                                text=True).stdout.strip()
    except OSError:
        commit = ""
    summary = json.loads((avokb.BUILD / "kb_summary.json").read_text())
    # the chapters' introductions: the rdfs:comment of each chapter's individuals (the part graph's and the module's
    # text, an annotation lookup, not an answer of the engine)
    from rdflib import URIRef
    from rdflib.namespace import RDFS
    expand = lambda c: URIRef(q["prefixes"][c.split(":")[0]] + c.split(":", 1)[1])  # noqa: E731
    comments = {c: [str(x) for x in g.objects(expand(c), RDFS.comment)] for ch in q["chapters"] for c in ch.get("about", [])}
    rec = dict(comments=comments, engine="krrood KnowRobQueryEngine (assist stack), open world + declared closure", load_s=load_s,
               kb=summary, commit=commit, answered=time.strftime("%Y-%m-%d %H:%M"),
               agree=sum(o["agree"] for o in out), total=len(out), questions=out)
    (avokb.BUILD / "answers.json").write_text(json.dumps(rec, indent=1))
    print(f"{rec['agree']}/{rec['total']} agree with the gold; KB load {load_s} s")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
