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
    """从逐样本预测重算指标；固定 classes 顺序，零分母记 0。"""
    from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

    classes = pred.get("classes")
    if (not isinstance(classes, list) or len(classes) < 2
            or any(not isinstance(c, str) or not c for c in classes)
            or len(set(classes)) != len(classes)):
        raise ValueError("classes 必须是至少两个非空且不重复的类别名")
    y_true, y_pred = np.asarray(pred.get("y_true")), np.asarray(pred.get("y_pred"))
    for name, y in (("y_true", y_true), ("y_pred", y_pred)):
        if y.ndim != 1 or not y.size or y.dtype.kind not in "iu":
            raise ValueError(f"{name} 必须是非空一维整数列表")
        if np.any(y < 0) or np.any(y >= len(classes)):
            raise ValueError(f"{name} 标签超出 classes 范围")
    if len(y_true) != len(y_pred):
        raise ValueError("y_true 和 y_pred 长度不同")
    labels = np.arange(len(classes))
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0,
    )
    return {
        **pred, "accuracy": float(accuracy_score(y_true, y_pred)),
        "confusion": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "macro_f1": float(f1.mean()),
        "per_class": {name: {"precision": float(precision[i]), "recall": float(recall[i]),
                              "f1": float(f1[i]), "support": int(support[i])}
                      for i, name in enumerate(classes)},
    }


def plot_confusion(pred: dict, out: Path, *, normalize: bool = False) -> None:
    """行是真实类别，列是预测类别；可选行归一化，原始 JSON 始终存计数。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay

    metrics = compute_metrics(pred)
    cm = np.asarray(metrics["confusion"])
    if normalize:
        support = cm.sum(axis=1, keepdims=True)
        cm = np.divide(cm, support, out=np.zeros_like(cm, dtype=float), where=support != 0)
    size = max(6.0, len(metrics["classes"]) * .75)
    fig, ax = plt.subplots(figsize=(size + 1.5, size))
    try:
        display = ConfusionMatrixDisplay(cm, display_labels=metrics["classes"])
        display.plot(ax=ax, cmap="Blues", values_format=".2f" if normalize else "d",
                     xticks_rotation=45, colorbar=True,
                     text_kw={"fontsize": 8})
        ax.set_xlabel("Predicted label")
        ax.set_ylabel("True label")
        for tick in ax.get_xticklabels():
            tick.set_ha("right")
        title = " / ".join(str(metrics.get(k, "")) for k in ("dataset", "method", "classifier"))
        ax.set_title(f"{title}\nAccuracy={metrics['accuracy']:.4f}, Macro-F1={metrics['macro_f1']:.4f}")
        display.im_.colorbar.set_label("Row proportion" if normalize else "Count")
        fig.tight_layout()
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=180, bbox_inches="tight")
    finally:
        plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pred", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--fig", type=Path, default=None)
    ap.add_argument("--normalize", action="store_true", help="绘制按真实类别行归一化的矩阵")
    ap.add_argument("--overwrite", action="store_true", help="显式允许覆盖已有指标和图")
    args = ap.parse_args()

    pred = json.loads(args.pred.read_text(encoding="utf-8"))
    stem = args.pred.stem

    out = args.out or (METRICS / f"{stem}.json")
    fig = args.fig or (FIGURES / f"confusion_{stem}.png")
    paths = [args.pred.resolve(), out.resolve(), fig.resolve()]
    if len(set(paths)) != 3:
        ap.error("输入预测、输出指标和输出图片须使用不同路径")
    if not args.overwrite:
        for path in (out, fig):
            if path.exists():
                ap.error(f"拒绝覆盖已有产物: {path}；请使用新的 --out / --fig")
    try:
        metrics = compute_metrics(pred)
    except ValueError as exc:
        ap.error(str(exc))
    plot_confusion(metrics, fig, normalize=args.normalize)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w" if args.overwrite else "x", encoding="utf-8") as stream:
        json.dump(metrics, stream, ensure_ascii=False, indent=1, allow_nan=False)

    print(f"[{stem}] acc={metrics['accuracy']:.4f} macro_f1={metrics['macro_f1']:.4f}")
    print(f"-> {out}")
    print(f"-> {fig}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
