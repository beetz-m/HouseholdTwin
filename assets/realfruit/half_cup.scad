// Cup that holds one avocado half for the twist test (docs/REAL_FRUIT_CHECK.md).
// Two cups per size: one with the hex drive (seated on the torque gauge), one with the clamp flange (held in a vise).
// The cavity is half an ellipsoid of the fruit plus room for a silicone lining (cast or a sheet glued in), which takes
// up the pear shape and the skin's texture. Register Hass sizes: length 100 +- 11 mm, diameter 66 +- 7 mm (llanos2003).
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

dims = size == "S" ? [90, 58] : size == "L" ? [122, 76] : [106, 67];   // [length, diameter] of the fruit, mm
L = dims[0] + 2 * lining;
D = dims[1] + 2 * lining;
depth = D / 2;                                   // a half, cut through the long axis

$fn = 96;

module cavity() {
    scale([L / D, 1, 1]) sphere(d = D);
}

module body() {
    difference() {
        translate([0, 0, -depth - wall]) linear_extrude(depth + wall)
            scale([(L + 2 * wall) / (D + 2 * wall), 1]) circle(d = D + 2 * wall);
        cavity();
    }
    for (i = [0 : grip_ribs - 1])                // shallow ribs on the cavity floor
        rotate([0, 0, i * 180 / grip_ribs]) translate([0, 0, -depth + 0.5])
            cube([L * 0.5, 1.2, 1.5], center = true);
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
        translate([-(L / 2 + wall + 60), -10, -depth - wall - 10]) cube([L + 2 * wall + 120, 20, 10]);
    else if (kind == "hex")
        translate([0, 0, -depth - wall - hex_len]) cylinder(d = hex_af / cos(30), h = hex_len, $fn = 6);
    else
        translate([0, 0, -depth - wall - 6]) linear_extrude(6)
            square([L + 2 * wall + 40, 30], center = true);
}

union() { body(); drive(); }
