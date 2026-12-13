# Printable parts for the real-fruit check

Source: `half_cup.scad` (parametric). Rendered 2026-12-13 with OpenSCAD 2021.01 (user-space install, wrapper
`~/.local/bin/openscad`); all six meshes are manifold and watertight.

| File | Use | Size (mm) | PETG at 100 % infill (g) |
|---|---|---|---|
| `stl/half_cup_{S,M,L}_lever.stl` | lower cup: on a turntable bearing (M6 bolt into a heat-set insert in the 6.4 mm bore); the force gauge pulls the hook hole at exactly 100 mm from the twist axis | S 164 × 72 × 44, M 172 × 81 × 49, L 180 × 90 × 53 | 166 / 222 / 291 |
| `stl/half_cup_{S,M,L}_handle.stl` | upper cup, held by hand | S 224 × 72 × 46, M 240 × 81 × 51, L 256 × 90 × 55 | 195 / 255 / 329 |

Sizes: S for fruit about 90 × 58 mm, M 106 × 67, L 122 × 76 (register Hass 100 ± 11 × 66 ± 7 mm); the cavity has 3 mm
room for the silicone lining. Print with the cavity up, 4 perimeters, 30–40 % infill; the arm then bends in the layer
plane (at 50 N on 100 mm the stress at the root is about 15 MPa, roughly a third of PETG's strength). Keep the pull
perpendicular to the arm (5° off: 0.4 % torque error).

Renders: `png/`.
