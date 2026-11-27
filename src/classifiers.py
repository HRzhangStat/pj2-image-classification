#!/usr/bin/env python3
"""D：分类器训练与预测。

输入  outputs/features/{global|local}_{dataset}_{method}.npz
输出  outputs/pred/{dataset}_{method}_{clf}.json

用法:
    python src/classifiers.py --features outputs/features/global_food101_hsv_hist.npz --clf svm
    python src/classifiers.py --features outputs/features/local_food101_sift_bovw.npz --clf knn
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs" / "pred"
CLFS = ("knn", "svm", "logreg")


def load_features(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["meta"]))
        return {
            "X_train": z["X_train"], "y_train": z["y_train"],
            "X_test": z["X_test"], "y_test": z["y_test"],
            "classes": [str(c) for c in z["classes"]],
            "meta": meta,
        }


def make_classifier(name: str):
    """TODO(D): 返回 sklearn 分类器。

    knn    -> KNeighborsClassifier(n_neighbors=5, metric="euclidean", n_jobs=-1)
    svm    -> SVC(kernel="rbf", C=10, gamma="scale") 或 LinearSVC
    logreg -> LogisticRegression(max_iter=1000, n_jobs=-1)
    """
    raise NotImplementedError("D 实现：构造分类器")


def standardize(X_train: np.ndarray, X_test: np.ndarray):
    """TODO(D): 用 StandardScaler 在训练集上 fit，再 transform 测试集。

    注意：scaler 绝不能碰测试集。直方图特征也可以选择 L2 归一化后直接用。
    """
    raise NotImplementedError("D 实现：特征标准化")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", type=Path, required=True)
    ap.add_argument("--clf", required=True, choices=CLFS)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    d = load_features(args.features)
    X_train, X_test = standardize(d["X_train"], d["X_test"])

    clf = make_classifier(args.clf)
    clf.fit(X_train, d["y_train"])
    y_pred = clf.predict(X_test)

    from sklearn.metrics import accuracy_score, confusion_matrix
    acc = float(accuracy_score(d["y_test"], y_pred))
    cm = confusion_matrix(d["y_test"], y_pred).tolist()

    name = args.out or (OUT / f"{d['meta']['dataset']}_{d['meta']['method']}_{args.clf}.json")
    name.parent.mkdir(parents=True, exist_ok=True)
    name.write_text(json.dumps({
        "dataset": d["meta"]["dataset"],
        "method": d["meta"]["method"],
        "classifier": args.clf,
        "accuracy": acc,
        "classes": d["classes"],
        "y_true": d["y_test"].tolist(),
        "y_pred": [int(v) for v in y_pred],
        "confusion": cm,
    }, ensure_ascii=False, indent=1), encoding="utf-8")

    print(f"[{d['meta']['dataset']}/{d['meta']['method']}/{args.clf}] acc={acc:.4f}")
    print(f"-> {name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())