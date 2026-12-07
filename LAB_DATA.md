# Avocado lab data (generated, not in main)

`avocado_lab_data.tar.gz` (sha256 starts with eada16b013b8afc0): what `cram/avocado_lab.sh` reads that main ignores as
regenerable - `cram/meshes/` (avocado_4 pieces, lemon, spoon, ...) and `assets/food/avocado_4/`
{instance.json, sdt.usda, truth.usda, belief/}. Built from main f2072bc (2026-11-28: adds the scenario's 16 pieces - quarters, peeled quarters, slices of each half - from cram/export_vignette_meshes.py). Unpack in the repo root:

    git fetch origin lab-data
    git show origin/lab-data:avocado_lab_data.tar.gz > avocado_lab_data.tar.gz && tar xzf avocado_lab_data.tar.gz

Regenerate instead (GPU PC): scripts/build_food_assets.py (avocado seed 4), then cram/export_meshes.py.

`avocado_explorer_data.tar.gz` (sha256 starts with becd8f1e2dbd85c5): the avocado explorer's 3D parts,
`avocado_explorer/build/web/` (parts.json and the part meshes whole, halves, quarter cut, and the prepared pieces board,
avocado_explorer/export_meshes.py, needs manifold3d and shapely), plus the scene-graph template's structural changes
`assets/food/avocado_4/sgt/changes.json` (scripts/build_avocado_sgt.py, 198 configurations, 1147 changes; slices named
by their half, each slice peeled on its own), which avocado_explorer/change_kb.py turns into the chapter "How actions
change the structure". Built from main 946775e (2026-12-07). Unpack in the repo root:

    git show origin/lab-data:avocado_explorer_data.tar.gz > avocado_explorer_data.tar.gz && tar xzf avocado_explorer_data.tar.gz

`garmi_hands_data.tar.gz` (sha256 starts with 399ca2f6988a45b3): the Fourier 6-DoF dexterous hand that the GARMI
variant `hands` mounts (cram/garmi_compact.py), for machines without WindRobotLibrary's `vendor/` folder. It is an
unmodified copy of `Dexterous_hand/fourier_hand_6dof/` from https://github.com/FFTAI/Wiki-GRx-Models (commit
7d96c758f048fe1bf92b3258864d94771ae0c093; 2 URDFs, 24 meshes), **GPL-3.0**, with its LICENSE, UPSTREAM_COMMIT and a
NOTICE. It unpacks to `cram/robots/fourier_hand_6dof/` (gitignored); garmi_compact.py references it in place
(main 02759ca and later; `FOURIER_HAND_DIR` still wins). Unpack in the repo root, then rebuild the variant:

    git show origin/lab-data:garmi_hands_data.tar.gz > garmi_hands_data.tar.gz && tar xzf garmi_hands_data.tar.gz
    cram/run_garmi.sh python cram/garmi_compact.py hands

The variants `hybrid` and `toolchanger` need no extra data: their meshes come from garmi_description in the ROS workspace.
