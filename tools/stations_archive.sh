#!/usr/bin/env bash
# Move all current stations to src/data/stations/archive_<date>/ so new ones start at st_01
# (digit keys 1-9 in the teleop map to st_01..st_09).
#   bash tools/stations_archive.sh            # archive everything
#   bash tools/stations_archive.sh st_11 st_12   # keep these (renamed to st_01, st_02 in order)
set -e
cd "$(dirname "$0")/../src/data/stations"
stamp=$(date +%Y%m%d_%H%M%S)
mkdir -p "archive_$stamp"
keep=("$@")
for f in st_*.json; do
  [ -e "$f" ] || continue
  mv "$f" "archive_$stamp/"
done
mv ./*.bak-* "archive_$stamp/" 2>/dev/null || true
echo "archived to src/data/stations/archive_$stamp/"
i=1
for k in "${keep[@]}"; do
  src="archive_$stamp/$k.json"
  [ -e "$src" ] || { echo "  $k: not found, skipped"; continue; }
  new=$(printf "st_%02d" $i)
  python3 - "$src" "$new.json" "$new" <<'PY'
import json, sys
d = json.load(open(sys.argv[1])); d["name"] = sys.argv[3]
json.dump(d, open(sys.argv[2], "w"), indent=2, ensure_ascii=False)
PY
  echo "  $k -> $new (key $i)"
  i=$((i+1))
done
ls st_*.json 2>/dev/null || echo "no stations now — teach with h / t"
