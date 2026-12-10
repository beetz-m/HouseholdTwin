"""
A static copy of the explorer (no server, no reasoning): the page, the 3D parts, the board of the preparation's pieces
(build/web/meshes/pieces, when exported) and the recorded answers of run_queries.py, in build/static/. Opened from a
file server or published as a private Artifact, it shows every Explain chapter of queries.json (with the preparation's:
quartering, slicing and peeling; the pieces; hands, grippers and tools; the scenario; the benchmark), the parts and the
competency questions with their recorded answers; free queries need the local explorer.

    python3 avocado_explorer/export_static.py      (after run.sh or build_kb.py + run_queries.py + export_meshes.py)
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "build/static"


def main():
    shutil.rmtree(OUT, ignore_errors=True)
    shutil.copytree(HERE / "web", OUT)
    for name in ("parts.json", "changes.json",           # changes.json: the structural changes (change_kb.py)
                 "sdt_layers.json", "sdt_automaton.json", "sdt_laws.json"):   # the SDT tab (sdt_api.py)
        if (HERE / "build/web" / name).exists():
            shutil.copy(HERE / "build/web" / name, OUT / name)
    shutil.copytree(HERE / "build/web/meshes", OUT / "meshes")
    (OUT / "data").mkdir()
    shutil.copy(HERE / "queries.json", OUT / "data/queries.json")
    ans = json.loads((HERE / "build/answers.json").read_text())
    if ans["agree"] != ans["total"]:
        raise SystemExit(f"answers.json: {ans['agree']}/{ans['total']} agree with the gold; fix before exporting")
    q = json.loads((HERE / "queries.json").read_text())
    missing = [x["id"] for x in q["questions"] if x["id"] not in {a["id"] for a in ans["questions"]}]
    if missing:
        raise SystemExit(f"answers.json lacks {', '.join(missing)}: run run_queries.py before exporting")
    parts = json.loads((HERE / "build/web/parts.json").read_text())
    shutil.copy(HERE / "build/answers.json", OUT / "data/answers.json")
    page = (OUT / "explorer.html").read_text()
    (OUT / "index.html").write_text(page.replace('<script src="vendor/three.min.js">',
                                                 '<script>window.AX_STATIC = true;</script>\n<script src="vendor/three.min.js">'))
    (OUT / "explorer.html").unlink()
    files = [p for p in OUT.rglob("*") if p.is_file()]
    print(f"{OUT}: {len(files)} files, {sum(p.stat().st_size for p in files) / 1e6:.1f} MB; {len(q['chapters'])} chapters, "
          f"{ans['total']} questions, {len(parts.get('pieces', {}))} pieces on the board"
          + ("" if parts.get("pieces") else " (no pieces: export_meshes.py --pieces on the PC)"))


if __name__ == "__main__":
    main()
