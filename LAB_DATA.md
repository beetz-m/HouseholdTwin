# Avocado lab data (generated, not in main)

`avocado_lab_data.tar.gz` (sha256 starts with eada16b013b8afc0): what `cram/avocado_lab.sh` reads that main ignores as
regenerable - `cram/meshes/` (avocado_4 pieces, lemon, spoon, ...) and `assets/food/avocado_4/`
{instance.json, sdt.usda, truth.usda, belief/}. Built from main f2072bc (2026-11-28: adds the scenario's 16 pieces - quarters, peeled quarters, slices of each half - from cram/export_vignette_meshes.py). Unpack in the repo root:

    git fetch origin lab-data
    git show origin/lab-data:avocado_lab_data.tar.gz > avocado_lab_data.tar.gz && tar xzf avocado_lab_data.tar.gz

Regenerate instead (GPU PC): scripts/build_food_assets.py (avocado seed 4), then cram/export_meshes.py.

`avocado_explorer_data.tar.gz` (sha256 starts with 3b66bf0426fbc9fe): the avocado explorer's 3D parts,
`avocado_explorer/build/web/` (parts.json and the part meshes whole, halves, quarter cut), built from main 0c1e66b by
avocado_explorer/export_meshes.py (needs manifold3d and shapely). Unpack in the repo root:

    git show origin/lab-data:avocado_explorer_data.tar.gz > avocado_explorer_data.tar.gz && tar xzf avocado_explorer_data.tar.gz
