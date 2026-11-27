#!/usr/bin/env python3
"""D：评估预测结果。

输入  outputs/pred/{dataset}_{method}_{clf}.json
输出  outputs/metrics/{...}.json
      outputs/figures/confusion_{...}.png

用法:
    python src/evaluate.py --pred outputs/pred/food101_hsv_hist_svm.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
METRICS = ROOT / "outputs" / "metrics"
FIGURES = ROOT / "outputs" / "figures"


def compute_metrics(pred: dict) -> dict:
    """TODO(D): 用 sklearn.metrics 计算 accuracy、macro-F1、每类 P/R/F1。

    返回在 pred 基础上增加:
      macro_f1: float
      per_class: {class_name: {"precision","recall","f1","support"}}
    """
    raise NotImplementedError("D 实现：指标计算")


def plot_confusion(pred: dict, out: Path) -> None:
    """TODO(D): 画混淆矩阵热图（matplotlib），坐标轴用类别名，数值标在格子里。"""
    raise NotImplementedError("D 实现：混淆矩阵图")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pred", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--fig", type=Path, default=None)
    args = ap.parse_args()

    pred = json.loads(args.pred.read_text(encoding="utf-8"))
    stem = args.pred.stem

    metrics = compute_metrics(pred)
    out = args.out or (METRICS / f"{stem}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(metrics, ensure_ascii=False, indent=1), encoding="utf-8")

    fig = args.fig or (FIGURES / f"confusion_{stem}.png")
    FIGURES.mkdir(parents=True, exist_ok=True)
    plot_confusion(pred, fig)

    print(f"[{stem}] acc={pred['accuracy']:.4f} macro_f1={metrics['macro_f1']:.4f}")
    print(f"-> {out}")
    print(f"-> {fig}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())