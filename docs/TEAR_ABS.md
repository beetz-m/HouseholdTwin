# The tear as an observational atom (SDT core plan, phase 3)

**Status: SIMULATION.** Replaces (not yet in the loop) the twist law's perfect read
`flesh_on_seed_visible = bool(chunks)`.

- Geometry: `scripts/tear_abs_mesh.py` carves the twist law's chunks (1-3 ellipsoids, radii 4-10 x 4-10 x 2-5 mm, on
  the seed at (psi, lat); psi mapped into half B's hemisphere - ILLUSTRATIVE) from half B's flesh in the 1 mm label
  grid; marching cubes, tissue vertex colours, cut face up. Clean halves go through the same pipeline. One fruit
  instance (avocado_4): the tears vary, the fruit does not.
- Renders: `scripts/tear_abs_render.py` (Mitsuba, the board, the head camera, randomised light, RGB-D height with
  2 mm noise).
- Atom HalfTorn, three-valued, thresholds by the seed-coat rule (FALSE at or below the largest clean training score,
  TRUE at 1.5 x that, floors 0.001 / 0.003). Criteria fixed before testing: false alarms <= 0.05, detection >= 0.8.

| detector | testbig (v1's certification set) | testbig2 (v2's, rendered after v2) |
|---|---|---|
| v1 `tear_fraction`: smoothed height, grey closing (disc 8 px ~ 4 mm), pits >= 1.5 mm | detection 0.817 (lower 0.715); false alarms 0/60 (upper 0.049) | 0.717 (0.606); 0/60 |
| v2 `tear_residual`: the observed surface against the intact half's expected surface (analysis by synthesis), pits >= 1 mm | 0.833 (0.734); 0/60 | 0.750 (0.642); 0/60 |

False alarms are certified for both; detection is not. v1 missed chunks wider than its closing disc (the reason for
v2); v2's out-of-sample noise floor is high (clean halves up to t = 0.028 against the expected surface: the 2 mm depth
noise), so small and mid-size chunks (350-1700 voxels) land just below the threshold. The settings of v1 were chosen
on one clean/torn smoke pair; v2's expected surface is the mean of 20 clean training halves (the other 20 calibrate).

Remedies (each a new variant, needing a fresh certification set): average several depth frames (4 halve the noise),
look a second time (as for the seed coat, where it certified detection), or fuse the torque quantile the robot already
uses. Model in use: v2 (`data/tear_abs/model.json`); v1 kept as `model_v1.json` / `eval_v1.json`.
