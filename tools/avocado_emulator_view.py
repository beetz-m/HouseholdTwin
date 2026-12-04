"""avocado_emulator_view.py: one self-contained page of the avocado preparation infrastructure in emulation mode.

Reads the scene-graph template package (assets/food/<instance>/sgt/index.json, food/avocado_sgt.configuration),
the piece meshes (cram/meshes/<instance>/, decimated here for the browser), the template build report
(test_reports/avocado_sgt.json) and the emulated episodes (test_reports/avocado_emulation.json), and writes
artifacts/avocado-emulator.html (three.js, data embedded). Edit this script or tools/avocado_emulator_view.html,
not the output.

    ~/Documents/LabAutomationTwin/env_cad/bin/python -I tools/avocado_emulator_view.py
"""
import base64
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from food import avocado_sgt as T  # noqa: E402
from food import sgt_writers as W  # noqa: E402

FACES = {"skin": 2600, "flesh_outer": 1400, "flesh_middle": 900, "flesh_inner": 900, "endocarp": 500, "seed_coat": 1600}


def mesh_blob(inst, piece, part):
    import trimesh
    rec = next(p for p in inst.meshes["pieces"][piece]["parts"] if p["part"] == part)
    m = trimesh.load(inst.mesh_dir / rec["file"], force="mesh")
    V, F = np.asarray(m.vertices, np.float32), np.asarray(m.faces, np.int32)
    # no decimation: fast_simplification wrecks the open skin shells (area -36 %, shifted bounds; checked
    # 2026-12-04), and the exported meshes are already light (<= 9k faces per part)
    V = np.asarray(V, np.float32)
    # asset frame (z = long axis) -> three.js (y up): (x, y, z) -> (x, z, -y)
    V = np.stack([V[:, 0], V[:, 2], -V[:, 1]], 1)
    q = np.round(V / 0.07 * 32767).astype(np.int16)
    return dict(p=base64.b64encode(q.tobytes()).decode(), i=base64.b64encode(np.asarray(F, np.uint16).tobytes()).decode(),
                n=int(len(F)))


def main():
    inst = T.load_instance()
    sgt = ROOT / "assets/food" / inst.name / "sgt"
    index = json.loads((sgt / "index.json").read_text())
    rep = json.loads((ROOT / "test_reports/avocado_sgt.json").read_text())
    emu = json.loads((ROOT / "test_reports/avocado_emulation.json").read_text())
    G = T.label_grid(inst.name)
    centre = (G["P"] * G["rho"][:, None]).sum(0) / G["rho"].sum()
    configs, meshes = {}, {}
    by_key = {c["key"]: c for c in rep["configurations"]}
    for key, st in index["states"].items():
        ck = st["configuration"]
        if ck in configs:
            continue
        pieces, bonds = T.configuration(frozenset(st["fluents"]), inst)
        row = by_key.get(ck, {})
        pmeta = {p["name"]: p for p in row.get("pieces", [])}
        out = []
        for pc in pieces:
            mk = []
            for mp, parts in pc.meshes:
                for part in parts:
                    k = f"{mp}/{part}"
                    if k not in meshes:
                        meshes[k] = mesh_blob(inst, mp, part)
                    mk.append(dict(key=k, part=part))
            meta = pmeta.get(pc.name, {})
            com = np.asarray(meta.get("com_mm", [0, 0, 0])) * 1e-3
            d = com - centre
            out.append(dict(name=pc.name, meshes=mk, mass_g=meta.get("mass_g"), intent=meta.get("intent"),
                            surfaces=meta.get("surfaces"), dir=[float(d[0]), float(d[2]), float(-d[1])]))
        configs[ck] = dict(fluents=st["fluents"], pieces=out, bonds=row.get("bonds", []), tokens=row.get("tokens", []))
    colours = W.part_colours(inst)
    data = dict(instance=inst.name, stage=inst.stage, configs=configs, meshes=meshes,
                colours={k: list(v) for k, v in colours.items()}, rough=W.ROUGH,
                template=dict(states=rep["n_states"], configurations=rep["n_configurations"],
                              transitions=rep["n_transitions"], whole_g=rep["whole_mass_g"],
                              record_g=rep["whole_mass_record_g"], ratios=rep["mass_ratio_seed_skin_flesh_pct"],
                              register=rep["register_mass_ratio"], mjcf=rep.get("mjcf_compile"),
                              contact=rep["contact"]),
                emulation=dict(world=emu["world"], learned_on=emu["learned_on"], hypotheses=emu["hypotheses"],
                               bounds=emu["bounds"], fruits=emu["fruits"]),
                states={k: v["configuration"] for k, v in index["states"].items()})
    tpl = (Path(__file__).resolve().parent / "avocado_emulator_view.html").read_text()
    html = tpl.replace("/*DATA*/null", json.dumps(data, default=float).replace("<", "\\u003c"))
    out = ROOT / "artifacts/avocado-emulator.html"
    out.parent.mkdir(exist_ok=True)
    out.write_text(html)
    print(f"{len(configs)} configurations, {len(meshes)} meshes, {sum(m['n'] for m in meshes.values())} triangles, "
          f"{len(emu['fruits'])} episodes -> {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
