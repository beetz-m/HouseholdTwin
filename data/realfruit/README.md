# Real-fruit check: data

Plan and criteria: `docs/REAL_FRUIT_CHECK.md`. Script: `tools/realfruit_check.py`. Photos go to
`~/GithubStorage/images/avocado-realfruit/` (file names as in the `photo` column); this folder keeps the tables and
the frozen predictions.

Order per fruit: fill its row in `fruit.csv`, then run

    ~/.virtualenvs/cramera-assist/bin/python tools/realfruit_check.py predict <id>

**before** the fruit is cut. The prediction is written to `predictions/<id>.json` with the twin's commit and a hash of
the row; it is never overwritten, and the analysis refuses a fruit whose row changed after its prediction. Then cut,
twist, measure, and fill its row in `outcomes.csv`. Commit the twin before the first fruit and do not change code under
`food/`, `cram/` or `tools/` during the check (the prediction records `twin_dirty` if you do).

## fruit.csv (before cutting)

| column | unit | how |
|---|---|---|
| id | | F01 .. F50, written on the fruit |
| batch | | purchase lot (same shop and day) |
| shop | | |
| purchase_date | YYYY-MM-DD | |
| days_since_purchase | d | |
| storage_temp_C | °C | room thermometer near the fruit |
| mass_g | g | kitchen scale |
| length_mm | mm | calliper, stem end to blossom end |
| diameter_mm | mm | calliper, widest point across the long axis |
| diameter_stem20_mm | mm | calliper, at 20 % of the length from the stem end (picks the cup's neck variant: `assets/realfruit/README.md`) |
| photo | | file name of the photo on the twin's cutting board (optional) |
| squeeze1_force_N, squeeze1_indent_mm | N, mm | force gauge on the stand, 30 mm flat disc with a thin silicone pad (the twin's probe); press at the equator to 4 N, read the indentation; never above 4 N |
| squeeze2_force_N, squeeze2_indent_mm | N, mm | the same on the opposite side |

## outcomes.csv (after cutting)

| column | values | how |
|---|---|---|
| id | | |
| outcome | clean / torn / none | after a full cut round the seed, twist the halves apart in the cups: clean = the cavity of the half without the seed is smooth; torn = flesh stays on the seed; none = no separation up to 5 Nm |
| torque_peak_Nm | Nm | peak reading of the torque gauge (empty for none) |
| outcome_rater2 | clean / torn / none | second person, from the photos of both halves, without seeing the predictions |
| coat_side | seed / flesh | after spooning out the seed: does the brown seed coat stay on the seed or in the cavity |
| pen1_kgf, pen2_kgf | kgf | penetrometer on the cut face, away from the seed, two points |
| tip_mm | mm | penetrometer tip used (see the plan: match the tip the stage scale's source specifies) |
| notes | | anything unusual (bruise, internal browning, uneven ripening) |
