#!/usr/bin/env python3
"""E：汇总所有结果，做全局 vs 局部、两个数据集的对比。

输入  outputs/metrics/*.json
输出  outputs/experiments/compare.csv
      outputs/experiments/compare.md
      outputs/experiments/compare.png

用法:
    python experiments/exp_compare.py
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
METRICS = ROOT / "outputs" / "metrics"
OUT = ROOT / "outputs" / "experiments"


def load_all() -> list[dict]:
    rows = []
    for path in sorted(METRICS.glob("*.json")):
        d = json.loads(path.read_text(encoding="utf-8"))
        rows.append({
            "dataset": d.get("dataset", "?"),
            "method": d.get("method", "?"),
            "clf": d.get("classifier", "?"),
            "accuracy": d.get("accuracy"),
            "macro_f1": d.get("macro_f1"),
        })
    return rows


def plot(rows: list[dict], out: Path) -> None:
    """TODO(E): 每个数据集画一张分组柱状图（全局 vs 局部），x 轴为方法，y 轴为 accuracy。"""
    raise NotImplementedError("E 实现：对比柱状图")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", type=Path, default=OUT)
    args = ap.parse_args()

    rows = load_all()
    if not rows:
        raise SystemExit("outputs/metrics/ 为空，先跑分类和评估")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.out_dir / "compare.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    lines = ["# 全局特征 vs 局部特征", "",
             "| 数据集 | 方法 | 分类器 | Accuracy | Macro-F1 |",
             "|---|---|---|---:|---:|"]
    for r in sorted(rows, key=lambda x: (x["dataset"], -x["accuracy"])):
        lines.append(f"| {r['dataset']} | {r['method']} | {r['clf']} | "
                     f"{r['accuracy']:.4f} | {r['macro_f1']:.4f} |")
    md_path = args.out_dir / "compare.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    if rows and rows[0]["macro_f1"] is not None:
        plot(rows, args.out_dir / "compare.png")

    print(f"-> {csv_path}")
    print(f"-> {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())