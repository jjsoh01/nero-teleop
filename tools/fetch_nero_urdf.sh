#!/usr/bin/env bash
# Download AgileX's Nero URDF + STL meshes (github.com/agilexrobotics/agx_arm_urdf, MIT) into assets/nero/
# for the 3D view of tools/gui_pc.py. Only the desktop needs it; assets/ is git-ignored (~11 MB).
#   bash tools/fetch_nero_urdf.sh
set -e
cd "$(dirname "$0")/.."
REV=${REV:-680fa925cd00db7e2628563d2edc5540963045de}      # pinned: the 3D view was checked against this revision
BASE=https://raw.githubusercontent.com/agilexrobotics/agx_arm_urdf/$REV
OUT=assets/nero
mkdir -p "$OUT/urdf" "$OUT/meshes"
get() { curl -fsSL --retry 3 -o "$OUT/$2" "$BASE/$1" && echo "  $2"; }
echo "[fetch] agx_arm_urdf @ ${REV:0:7} → $OUT"
get LICENSE LICENSE
get nero/urdf/nero_description.urdf urdf/nero_description.urdf
for m in base_link link1 link2 link3 link4 link5 link6 link7; do
  get "nero/meshes/$m.stl" "meshes/$m.stl"
done
echo "[fetch] done ($(du -sh "$OUT" | cut -f1)) — restart tools/gui_pc.py"
