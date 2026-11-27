# Avocado lab data (generated, not in main)

`avocado_lab_data.tar.gz` (sha256 starts with 0b35eea1df9099ea): what `cram/avocado_lab.sh` reads that main ignores as
regenerable - `cram/meshes/` (avocado_4 pieces, lemon, spoon, ...) and `assets/food/avocado_4/`
{instance.json, sdt.usda, truth.usda, belief/}. Built from main a20b168. Unpack in the repo root:

    git fetch origin lab-data
    git show origin/lab-data:avocado_lab_data.tar.gz > avocado_lab_data.tar.gz && tar xzf avocado_lab_data.tar.gz

Regenerate instead (GPU PC): scripts/build_food_assets.py (avocado seed 4), then cram/export_meshes.py.
