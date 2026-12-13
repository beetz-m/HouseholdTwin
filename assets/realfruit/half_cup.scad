// Cup that holds one avocado half for the twist test (docs/REAL_FRUIT_CHECK.md).
// Two cups per size: one with the hex drive (seated on the torque gauge), one with the clamp flange (held in a vise).
// The cavity is half of the twin's own fruit outline (food/avocado.py Avocado: egg curve with asymmetry w = 0.13 L and
// the stem-end neck taper, register neck uniform 0.08-0.2, mean 0.14) plus room for a silicone lining (cast or a sheet
// glued in) for the skin's texture and the fruit's own deviation. The seed centre (0.10 L from the middle, towards the
// wide end, as in the twin) lies on the twist axis, so the lever measures the torque about the seed.
// Register Hass sizes: length 100 +- 11 mm, diameter 66 +- 7 mm (llanos2003).
//
// openscad -D 'size="M"' -D 'kind="lever"' -o half_cup_M_lever.stl half_cup.scad   (and kind="handle" for the upper cup)

size = "M";            // S, M, L
kind = "lever";        // "lever" (option A: lower cup on a turntable, 100 mm arm pulled by the force gauge),
                       // "handle" (upper cup, held by hand), "hex" (option B: on a torque tester), "flange" (vise)
arm = 100;             // mm, lever arm from the twist axis to the hook hole (torque = force x arm)
bearing_bolt = 6.4;    // mm, centre bore for the turntable's bolt (M6)
lining = 3;            // mm, silicone lining thickness
wall = 4;              // mm, printed wall
hex_af = 12.7;         // mm across flats (option B only: replace by the torque tester's square drive; option A uses the lever version)
hex_len = 15;          // mm
grip_ribs = 6;         // ribs inside the cavity against slipping of the lining
neck = 0.14;           // stem-end taper (register neck, mean of uniform 0.08-0.2)
label_font = "DejaVu Sans:style=Bold";
mark_depth = 0.8;      // mm, depth of the engraved label and of the rim notch
seed_shift = 0.10;     // seed centre from the middle towards the wide end, in units of the length (twin: -0.10 L)

dims = size == "S" ? [90, 58] : size == "L" ? [122, 76] : [106, 67];   // [length, diameter] of the fruit, mm
Lf = dims[0];                                    // the fruit's length and diameter
Df = dims[1];
depth = Df / 2 + lining;                         // a half, cut through the long axis
xs = Lf * seed_shift;                            // shift so the seed centre is on the twist axis (x = 0)

$fn = 96;

// meridian of the twin's fruit: radius y at position x along the long axis (+x = stem end, the neck)
function egg(x) = let(w = 0.13 * Lf, q = (Lf * Lf - 4 * x * x) / (Lf * Lf + 8 * w * x + 4 * w * w))
    Df / 2 * sqrt(max(q, 0));
function pear(x) = let(s = (x + Lf / 2) / Lf, g = min(max((s - 0.45) / 0.45, 0), 1))
    egg(x) * (1 - neck * g * g * (3 - 2 * g));
N = 160;
outline = concat([for (i = [0 : N]) let(x = -Lf / 2 + Lf * i / N) [x, pear(x)]],
                 [for (i = [N : -1 : 0]) let(x = -Lf / 2 + Lf * i / N) [x, -pear(x)]]);

module outline2d(grow) { offset(r = grow) polygon(outline); }

module cavity() {                                 // the fruit grown by the lining, as a solid of revolution about x
    translate([xs, 0, 0]) rotate([0, 90, 0]) rotate_extrude()
        intersection() {
            offset(r = lining) polygon(concat([[0, -Lf / 2]],
                [for (i = [0 : N]) let(x = -Lf / 2 + Lf * i / N) [pear(x), x]], [[0, Lf / 2]]));
            translate([0, -Lf]) square([Df, 2 * Lf]);
        }
}

// stem-end markers: a V-notch in the rim at the stem tip (seen from above while placing the half) and, on the flat
// underside, an engraved label with size, neck and an arrow to the stem end (reads correctly when the cup is turned over)
x_tip = xs + Lf / 2 + lining;                     // the cavity's stem tip
module rim_notch() {
    translate([x_tip + wall / 2, 0, 0]) rotate([0, 0, 0])
        linear_extrude(height = 8, center = true)          // 4 mm deep into the rim
            polygon([[-wall, 0], [wall, -wall * 0.9], [wall, wall * 0.9]]);
}
module bottom_label() {
    lbl = str(size, " n", round(neck * 100) < 10 ? "0" : "", round(neck * 100), "  STEM >");
    translate([xs + Lf * 0.05, -Df * 0.28, -depth - wall - 0.01])
        mirror([0, 1, 0]) linear_extrude(mark_depth + 0.01)
            text(lbl, size = Df * 0.085, font = label_font, halign = "center", valign = "center");
}

module body() {
    difference() {
        translate([xs, 0, -depth - wall]) linear_extrude(depth + wall) outline2d(lining + wall);
        cavity();
        rim_notch();
        bottom_label();
    }
    for (i = [0 : grip_ribs - 1])                // shallow ribs on the cavity floor
        rotate([0, 0, i * 180 / grip_ribs]) translate([0, 0, -depth + 0.5])
            cube([Lf * 0.4, 1.2, 1.5], center = true);
}

module drive() {
    if (kind == "lever")
        difference() {
            translate([0, 0, -depth - wall - 8]) union() {
                cylinder(d = 40, h = 8);
                translate([0, -8, 0]) cube([arm + 12, 16, 8]);
            }
            translate([0, 0, -depth - wall - 9]) cylinder(d = bearing_bolt, h = 12);
            translate([arm, 0, -depth - wall - 9]) cylinder(d = 4, h = 12);      // hook hole at exactly arm mm
        }
    else if (kind == "handle")
        translate([xs - (Lf / 2 + lining + wall + 60), -10, -depth - wall - 10]) cube([Lf + 2 * (lining + wall) + 120, 20, 10]);
    else if (kind == "hex")
        translate([0, 0, -depth - wall - hex_len]) cylinder(d = hex_af / cos(30), h = hex_len, $fn = 6);
    else
        translate([0, 0, -depth - wall - 6]) linear_extrude(6)
            translate([xs, 0]) square([Lf + 2 * (lining + wall) + 40, 30], center = true);
}

union() { body(); drive(); }
