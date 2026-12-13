# Printable parts for the real-fruit check

Source: `half_cup.scad` (parametric). Rendered 2026-12-13 with OpenSCAD 2021.01 (user-space install, wrapper
`~/.local/bin/openscad`); all six meshes are manifold and watertight.

| File | Use | Size (mm) | PETG at 100 % infill (g) |
|---|---|---|---|
| `stl/half_cup_{S,M,L}_lever.stl` | lower cup: on a turntable bearing (M6 bolt into a heat-set insert in the 6.4 mm bore); the force gauge pulls the hook hole at exactly 100 mm from the twist axis | S 155 × 72 × 44, M 161 × 81 × 49, L 168 × 90 × 53 | 165 / 221 / 290 |
| `stl/half_cup_{S,M,L}_handle.stl` | upper cup, held by hand | S 224 × 72 × 46, M 240 × 81 × 51, L 256 × 90 × 55 | 195 / 255 / 328 |

Sizes: S for fruit about 90 × 58 mm, M 106 × 67, L 122 × 76 (register Hass 100 ± 11 × 66 ± 7 mm). The cavity is the
twin's own fruit outline (`food/avocado.py`: egg curve with the stem-end neck, neck 0.14, the register mean) grown by
3 mm for the silicone lining; checked against the twin's M-size fruit along its length (clearance 3.0–3.9 mm). The
seed centre (0.10 L towards the wide end) lies on the twist axis, marked by the star of ribs on the cavity floor, so the
lever measures the torque about the seed. The lever leaves from the stem end. Print with the cavity up, 4 perimeters, 30–40 % infill; the arm then bends in the layer
plane (at 50 N on 100 mm the stress at the root is about 15 MPa, roughly a third of PETG's strength). Keep the pull
perpendicular to the arm (5° off: 0.4 % torque error).

Renders: `png/`.
