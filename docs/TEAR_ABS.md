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

## v3: frames and a second look (certified)

Defined before testbig3 was rendered (2026-12-08): v2's detector with N averaged depth frames and/or a second look
with the half turned round; the expected surfaces are noise-free renders of the intact half (front and turned - what
the twin renders); thresholds from 20 clean training halves under the same N (`tools/tear_abs_v3.py`,
`data/tear_abs/eval_v3.json`).

| variant (testbig3) | false alarms | detection (one-sided lower bound) |
|---|---|---|
| 1 frame, 1 look | 0/60 (upper 0.049) | 52/60 (0.772) |
| 4 frames, 1 look | 0/60 | 52/60 (0.772) |
| **1 frame, 2 looks** | **0/60 (upper 0.049) - certified** | **60/60 (0.951) - certified** |
| 4 frames, 2 looks | 0/60 | 60/60 (0.951) |

Averaging frames changes nothing: the misses were NOT at the depth-noise floor (my earlier reading, refuted by this
test) but out of the front view - chunks on the cavity walls the camera cannot see, as with the seed coat. The second
look sees them. Not yet in the scenario (S6 still takes the tear from the twist outcome): next step.

**Not reported above: the undetermined share (added 2026-12-08, from `tools/cross_renderer_eval.py` on the same
renders, the frozen model).** With two looks, 11 of the 60 intact halves are *undetermined* (front look alone: 8 of
60), none of the torn ones. False alarms count only TRUE verdicts, so the certificate holds - but an intact half
undetermined one time in five is a cost the table hid: the scenario treats undetermined as torn (slices instead of
halves), and until the 2026-12-08 fix it also created a commitment from it (hybrid p3on, fruit 1002). The band between
t_reject (the clean training maximum) and t_accept (1.5 x) is wide relative to the clean test halves' scores; the
thresholds stay frozen (they are certified), a narrower band would need its own fresh test.

Second renderer (2026-12-08, pre-registered): on Blender Cycles position passes of the same 120 halves, with the
Mitsuba expected surfaces, two looks give 0/60 false alarms and 60/60 detections (certified), undetermined intact 2/60
(Mitsuba 11/60). The tear residual reads geometry only, so this is a weak test of renderer independence; the change in
the undetermined share comes from silhouette pixel filtering, i.e. from the depth sensor's edge behaviour, which is not
modelled from a source.
