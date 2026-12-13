# Real-fruit check: shopping list

For `docs/REAL_FRUIT_CHECK.md`. Written 2026-12-13. Specifications come from what the check must measure; the example
products were looked up on 2026-12-13 (sources at the end). Prices: get quotes; the one price seen is noted. The plan's
first estimate (€500–1,200 for all instruments) was too low for lab-grade gauges.

## What the instruments must cover

| Quantity | Range the twin expects | Resolution needed |
|---|---|---|
| Squeeze force | up to 4 N (never more) | 0.01 N |
| Squeeze indentation at 4 N | about 0.3–0.6 mm (hard) to 2 mm (ripe) | 0.01 mm |
| Separation torque | about 0.1 Nm (ripe) to about 3–5 Nm (hard); the hybrid's limit, about 1 Nm, sits at the transition | 0.005 Nm at the low end |
| Penetrometer force (the stage scale) | ripe 0.4–0.6 kgf (about 4–6 N) to hard > 10 kgf (> 100 N) | 0.05 kgf at the low end |

Two findings from the range check:
- **No single torque gauge covers the range.** A 5 Nm torque gauge typically starts at 0.25 Nm, above what ripe fruit
  need; a 0.5 Nm gauge stops below what firm fruit need. A twist cannot be repeated once the halves separate.
- **No single hand penetrometer covers the range either.** The common hard-fruit model reads from about 1.2 kg; ripe
  avocados read 0.4–0.6 kgf.

Both are solved by one force gauge: on a stand it is the squeeze probe and the soft-range penetrometer, and pulling a
lever arm of 100 mm it is a torque gauge (50 N × 0.1 m = 5 Nm, 0.01 N × 0.1 m = 0.001 Nm).

## Option A (recommended): one force gauge does three jobs

| # | Item | Specification | Example (check before ordering) | Qty |
|---|---|---|---|---|
| A1 | Digital force gauge | 50 N range, 0.01 N resolution, peak hold, data output (USB/RS232), fits a test stand | Sauter FH 50 (50 N, 0.01 N, ±0.5 %, 2000 Hz, RS232); one distributor listing at about €600–800 | 1 |
| A2 | Manual test stand with length measurement | for A1; vertical travel ≥ 150 mm; digital length readout 0.01 mm; stable base | a Sauter manual stand with the LB digital length device (0.01 mm), or any stand A1 mounts on plus a 0.01 mm dial indicator on the crosshead | 1 |
| A3 | Squeeze probe | 30 mm flat disc with a 1–2 mm silicone pad (the twin's probe, end-effector register `probe_pad_diameter_mm`), threaded to fit A1 | print or turn the disc; thread to match A1 (check) | 1 + spare |
| A4 | Magness-Taylor penetrometer tips for A1 | 8 mm and 11.1 mm (7/16 inch) plungers with depth mark, threaded to fit A1 | sold for texture analysers and penetrometers; or turned to the standard profile | 1 each |
| A5 | Hand fruit penetrometer, hard range | 8 and 11 mm tips, about 1.2–12 kg | Effegi/Facchini FT 327 (supplied with 8 and 11 mm tips, 12.7 kg dial, usable 1.2–12.25 kg) | 1 |
| A6 | Torque fixture | lower cup on a turntable bearing with a 100 mm lever arm and a hook for A1; upper cup with a handle held by hand | print the cups (`assets/realfruit/half_cup.scad`, add the arm); turntable ("lazy Susan") bearing about 150 mm | 1 |

How torque is read in option A: A1 pulls the lever at 90°, its peak force × 0.100 m is the separation torque. Keep the
pull perpendicular (a printed guide on the arm); 5° off costs 0.4 %. A1 must be zeroed in the pulling orientation.

## Option B (if the budget allows): dedicated torque gauges

| # | Item | Specification | Example | Qty |
|---|---|---|---|---|
| B1 | Low-range torque tester | 0.025–0.5 Nm, 0.0001 Nm readability, peak hold | Sauter DB 0.5-4 (0.025–0.5 Nm; tool fittings 20 mm and 3/8") | 1 |
| B2 | High-range torque tester | 0.25–5 Nm, 0.001 Nm readability, peak hold | Sauter DB 5-3 or DA 5-3 (0.25–5 Nm); Imada HTGS (5 N·m, 0.001 N·m) | 1 |

Protocol with B: start every fruit on B1; if it reaches 0.45 Nm without the halves separating, stop, move the cup to
B2 and continue (the test is spent only when the halves separate). The cups then need the testers' square drive
instead of a hex (check the drive size of each). Option B removes the lever and its angle error but does not replace
A1, which is still needed for the squeeze and the soft-range penetration.

## Bench and kitchen items

| Item | Specification | Qty |
|---|---|---|
| Calliper | digital, 150 mm, 0.01 mm | 1 |
| Kitchen scale | 1 kg, 0.1 g (1 g is enough) | 1 |
| Camera and stand | fixed height and angle over the board, phone is fine | 1 |
| The twin's cutting board | the board whose albedo the colour model uses (or measure the new one once) | 1 |
| Chef's knife, spoons | the twin's protocol: cut lengthwise round the seed | 2 knives, 2 spoons |
| Cut-resistant glove | for the hand that holds the fruit while cutting | 2 (sizes) |
| Casting silicone or silicone sheet | Shore A 10–20, for the cup linings and the probe pad | 500 g or 2 sheets of 3 mm |
| PETG filament | cups, lever arm, probe disc | 1 spool |
| Room thermometer | storage temperature | 1 |
| Labels, food-safe marker | fruit IDs F01–F50 | 1 set |
| Hass avocados | 50, from two shops over 3–4 days, mixed ripeness | 50 |

## Before ordering: check

1. Which tip the stage scale's source (avo_au_stages) uses for which band (11.1 mm or 8 mm); the analysis converts
   with the tip recorded per fruit.
2. A1's thread, so that A3, A4 and the lever hook fit.
3. That A1's stand gives a readable indentation at 4 N (0.01 mm), on a fruit lying in a V-block (print one).
4. For option B: each tester's square drive, for the cup's drive.

## Sources (looked up 2026-12-13)

- Sauter FH 50: https://uk.rs-online.com/web/p/force-gauges/0559785 ; https://buerklin.com/en/p/sauter/tension-pressure-and-force-testers/fh-50/12L7145
- Sauter stands and LB length measurement: https://kern-sohn.com/shop/en/products/measuring-instruments/sets/TVM-5000N230N-LB
- Effegi FT 327 and FT 011: https://www.agriculture-xprt.com/products/ft-327penetrometer-496669 ; https://www.environmental-expert.com/products/model-ft-011-penetrometer-496670
- Sauter DB 0.5-4: https://www.denios.co.uk/sauter-torque-meter-db-0-5-4-measurement-range-0-5-nm-readability-0-0001-nm-30300710151100/283629
- Sauter DB 5-3 / DA 5-3: https://www.kern-sohn.com/shop/en/products/measuring-instruments/torque-gauges/db-5-3/ ; https://www.kern-sohn.com/shop/en/products/measuring-instruments/torque-gauges/da-5-3/
- Imada HTGS: https://www.directindustry.com/prod/imada/product-31618-2797176.html
