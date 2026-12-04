"""A KnowRob query worker for one version of the lab's decision knowledge base (cram/avocado_designators.py).

krrood's OntologyKnowledgeBase.from_files rebuilds the process-wide SymbolGraph, whose class diagram collects every
class generated so far in the process, including those of earlier knowledge bases; rebuilding it per decision makes
each rebuild slower than the last (profile 2026-12-04: 86 % of the benchmark's time, fruit 1 -> 3 went 886 -> 3936 s).
So each version of the knowledge base is loaded in a fresh process like this one, which answers that version's queries
and exits; the lab process never loads a knowledge base itself.

Protocol (JSON lines): the worker prints {"ready": true, "load_s": ...} once the knowledge base is loaded, then reads
{"query": "..."} lines and answers each with {"ok": <avokb.AvocadoKB.ask result>} or {"error": "..."}; an empty line or
end of input ends it. Library output goes to stderr, so stdout carries only the protocol.

    python cram/knowrob_worker.py <explorer dir> <live turtle file>
"""
import json
import os
import sys
import time
from pathlib import Path


def main():
    proto = os.fdopen(os.dup(1), "w", buffering=1)          # the protocol channel
    os.dup2(2, 1)                                           # everything else printed goes to stderr
    explorer, live = sys.argv[1], sys.argv[2]
    sys.path.insert(0, explorer)
    import avokb
    avokb.LIVE_FILE = Path(live)
    t0 = time.time()
    kb = avokb.AvocadoKB(live=True)
    proto.write(json.dumps(dict(ready=True, load_s=round(time.time() - t0, 2))) + "\n")
    for line in sys.stdin:
        line = line.strip()
        if not line:
            break
        try:
            q = json.loads(line)["query"]
            proto.write(json.dumps(dict(ok=kb.ask(q)), default=str) + "\n")
        except Exception as e:  # noqa: BLE001 - a query the engine refuses is an answer for the caller
            proto.write(json.dumps(dict(error=f"{type(e).__name__}: {e}")) + "\n")


if __name__ == "__main__":
    main()
