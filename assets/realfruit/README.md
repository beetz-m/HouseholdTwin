# Printable parts for the real-fruit check

Source: `half_cup.scad` (parametric). Rendered 2026-12-13 with OpenSCAD 2021.01 (user-space install, wrapper
`~/.local/bin/openscad`); all six meshes are manifold and watertight.

18 cups: three sizes × three neck variants × two kinds. File names: `stl/half_cup_<size>_n<neck>_<kind>.stl`, for
example `stl/half_cup_M_n14_lever.stl` (neck 0.14).

| Kind | Use | M size (mm) | PETG, M, 100 % infill |
|---|---|---|---|
| `lever` | lower cup: on a turntable bearing (M6 bolt into a heat-set insert in the 6.4 mm bore); the force gauge pulls the hook hole at exactly 100 mm from the twist axis | 161 × 81 × 49 | about 221 g |
| `handle` | upper cup, held by hand | 240 × 81 × 51 | about 255 g |

## Which cup for which fruit

Size: by the fruit's length and diameter (S about 90 × 58 mm, M 106 × 67, L 122 × 76; take the nearest, larger if
between). Neck: measure the diameter at 20 % of the length from the stem end and divide by the widest diameter (the
ratio does not depend on size):

| Ratio | Neck | Cup |
|---|---|---|
| above 0.616 | slight taper | `n08` |
| 0.580 – 0.616 | the register's mean | `n14` |
| below 0.580 | strong neck | `n20` |

Never use a cup more necked than the fruit: the lining is then squeezed to 0.6–1.4 mm at the stem end. A cup less
necked than the fruit only leaves more lining there. When in doubt, take the less necked cup; `n08` fits every fruit.

Clearance between cup and the twin's fruit at the stem end (mm, at 0.3 L / 0.4 L from the middle), size M:

| fruit neck \ cup | n08 | n14 | n20 |
|---|---|---|---|
| 0.08 | 3.0 / 3.4 | 1.8 / 2.4 | 0.6 / 1.4 |
| 0.14 | 4.2 / 4.4 | 3.0 / 3.4 | 1.8 / 2.4 |
| 0.20 | 5.4 / 5.4 | 4.2 / 4.4 | 3.0 / 3.4 |

(size S within 0.3 mm of these.)

Sizes: S for fruit about 90 × 58 mm, M 106 × 67, L 122 × 76 (register Hass 100 ± 11 × 66 ± 7 mm). The cavity is the
twin's own fruit outline (`food/avocado.py`: egg curve with the stem-end neck; neck 0.08, 0.14 or 0.20, the register's range and mean) grown by
3 mm for the silicone lining; checked against the twin's M-size fruit along its length (clearance 3.0–3.9 mm). The
seed centre (0.10 L towards the wide end) lies on the twist axis, marked by the star of ribs on the cavity floor, so the
lever measures the torque about the seed. The lever leaves from the stem end. Print with the cavity up, 4 perimeters, 30–40 % infill; the arm then bends in the layer
plane (at 50 N on 100 mm the stress at the root is about 15 MPa, roughly a third of PETG's strength). Keep the pull
perpendicular to the arm (5° off: 0.4 % torque error).

Stem-end marks on every cup: a 4 mm V-notch in the rim at the stem tip (seen from above while placing the half) and an
engraved label on the flat underside with size, neck and an arrow to the stem end (for example `M n14  STEM >`), which
also tells the 18 printed cups apart.

Renders: `png/` (M size; top views of the three neck variants).
