#!/usr/bin/env bash
# 检查数据是否就位，并生成 manifest
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RAW="$ROOT/data/raw"
FOOD="$RAW/food-101-coursework-6classes"
IMG="$RAW/imagenette2-320"
PY="${PYTHON:-python3}"

missing=0
[ -d "$FOOD" ] || { echo "缺少: $FOOD"; missing=1; }
[ -d "$IMG" ]  || { echo "缺少: $IMG"; missing=1; }

if [ "$missing" -ne 0 ]; then
  cat >&2 <<'EOF'

请先把这两个压缩包解压到 data/raw/：
  PJ2--food_101_dataset.tgz
  PJ2--imagenette2-320.tgz

  tar -xzf PJ2--food_101_dataset.tgz -C data/raw/
  tar -xzf PJ2--imagenette2-320.tgz -C data/raw/
EOF
  exit 1
fi

"$PY" "$ROOT/src/data_prep.py" "$@"
echo
echo "manifest 已生成，可以开始提取特征。"