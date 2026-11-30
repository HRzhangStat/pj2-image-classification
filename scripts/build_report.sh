#!/usr/bin/env bash
# 合并 report/*.md 生成 docx
# 命名要求：Project2-学号-姓名-组号.docx
# 用法：PREFIX=25213050188-黄昊-14-1 bash scripts/build_report.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PREFIX="${PREFIX:-Project2-组号}"
OUT="$ROOT/${PREFIX}.docx"
TEMPLATE="$ROOT/report/template.docx"

if ! command -v pandoc >/dev/null 2>&1; then
  echo "未安装 pandoc。Ubuntu: sudo apt install pandoc" >&2
  exit 1
fi

mapfile -t FILES < <(ls "$ROOT"/report/[0-9]*.md 2>/dev/null | sort)
if [ ${#FILES[@]} -eq 0 ]; then
  echo "report/ 下没有 0*.md" >&2
  exit 1
fi

echo "合并："
printf '  %s\n' "${FILES[@]##*/}"

ARGS=("${FILES[@]}" -o "$OUT" --resource-path="$ROOT")
if [ -f "$TEMPLATE" ]; then
  ARGS+=(--reference-doc="$TEMPLATE")
fi

pandoc "${ARGS[@]}"

if command -v python3 >/dev/null 2>&1 && [ -f "$ROOT/scripts/fix_docx_tables.py" ]; then
  python3 "$ROOT/scripts/fix_docx_tables.py" "$OUT" || true
fi

if command -v python3 >/dev/null 2>&1 && [ -f "$ROOT/scripts/add_page_numbers.py" ]; then
  python3 "$ROOT/scripts/add_page_numbers.py" "$OUT" || true
fi

echo
echo "已生成: $OUT"