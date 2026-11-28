"""
A static copy of the explorer (no server, no reasoning): the page, the 3D parts and the recorded answers of
run_queries.py, in build/static/. Opened from a file server or published as a private Artifact, it shows the Explain
chapters, the parts and the competency questions with their recorded answers; free queries need the local explorer.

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
    for name in ("parts.json",):
        shutil.copy(HERE / "build/web" / name, OUT / name)
    shutil.copytree(HERE / "build/web/meshes", OUT / "meshes")
    (OUT / "data").mkdir()
    shutil.copy(HERE / "queries.json", OUT / "data/queries.json")
    ans = json.loads((HERE / "build/answers.json").read_text())
    if ans["agree"] != ans["total"]:
        raise SystemExit(f"answers.json: {ans['agree']}/{ans['total']} agree with the gold; fix before exporting")
    shutil.copy(HERE / "build/answers.json", OUT / "data/answers.json")
    page = (OUT / "explorer.html").read_text()
    (OUT / "index.html").write_text(page.replace('<script src="vendor/three.min.js">',
                                                 '<script>window.AX_STATIC = true;</script>\n<script src="vendor/three.min.js">'))
    (OUT / "explorer.html").unlink()
    files = [p for p in OUT.rglob("*") if p.is_file()]
    print(f"{OUT}: {len(files)} files, {sum(p.stat().st_size for p in files) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
