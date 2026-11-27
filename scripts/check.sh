#!/usr/bin/env bash
# 本地自检：语法 + 入口 + 接口契约
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

pick_python() {
  local cands=()
  [ -n "${PYTHON:-}" ] && cands+=("$PYTHON")
  cands+=("python3" "python" "$HOME/miniforge3/envs/pj2/bin/python" "$HOME/miniforge3/bin/python")
  for c in "${cands[@]}"; do
    command -v "$c" >/dev/null 2>&1 || continue
    if "$c" -c "import cv2, sklearn, numpy" >/dev/null 2>&1; then
      echo "$c"; return 0
    fi
  done
  return 1
}

PY="$(pick_python)" || {
  echo "找不到装了 opencv + scikit-learn 的 Python，先执行："
  echo "    bash scripts/setup_env.sh && conda activate pj2"
  exit 1
}
echo "使用解释器: $PY"

FAIL=0
echo "== 1. 语法检查"
if ! "$PY" -m py_compile src/*.py experiments/*.py tests/*.py; then
  echo "  语法错误"; FAIL=1
else
  echo "  OK"
fi

echo "== 2. 脚本入口"
for f in src/*.py experiments/*.py; do
  if ! "$PY" "$f" --help >/dev/null 2>&1; then
    echo "  FAIL: $f --help"; FAIL=1
  fi
done
[ $FAIL -eq 0 ] && echo "  OK"

echo "== 3. 接口契约"
"$PY" tests/test_contract.py || FAIL=1

echo
if [ $FAIL -ne 0 ]; then echo "检查未通过"; exit 1; fi
echo "全部通过"