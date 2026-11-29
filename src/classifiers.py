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
import hashlib
import json
from pathlib import Path
import platform
import re
from time import perf_counter
import warnings

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs" / "pred"
CLFS = ("knn", "svm", "logreg")


def load_features(path: Path) -> dict:
    """读取文件契约；在训练前拒绝形状、标签或元数据错误。"""
    with np.load(path, allow_pickle=False) as z:
        required = {"X_train", "y_train", "X_test", "y_test", "classes", "meta"}
        if not required.issubset(z.files):
            raise ValueError(f"特征缺少键: {sorted(required - set(z.files))}")
        raw_classes, raw_meta = z["classes"], z["meta"]
        if raw_classes.ndim != 1 or raw_classes.dtype.kind not in "US":
            raise ValueError("classes 必须是一维字符串数组")
        classes = raw_classes.astype(str).tolist()
        if len(classes) < 2 or len(set(classes)) != len(classes) or not all(classes):
            raise ValueError("classes 必须包含至少两个非空且不重复的类别名")
        if raw_meta.ndim != 0 or raw_meta.dtype.kind not in "US":
            raise ValueError("meta 必须是标量 JSON 字符串")
        meta = json.loads(str(raw_meta.astype(str)))
        if not isinstance(meta, dict):
            raise ValueError("meta 必须是 JSON 对象")
        for key in ("dataset", "method"):
            value = meta.get(key)
            if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", value):
                raise ValueError(f"meta.{key} 必须是非空且不含路径分隔符的标识符")
        if not isinstance(meta.get("params"), dict):
            raise ValueError("meta.params 必须是对象")
        data = {
            "X_train": z["X_train"], "y_train": z["y_train"],
            "X_test": z["X_test"], "y_test": z["y_test"],
            "classes": classes, "meta": meta,
        }
    for split in ("train", "test"):
        X, y = data[f"X_{split}"], data[f"y_{split}"]
        if X.ndim != 2 or not all(X.shape) or X.dtype.kind not in "fiu":
            raise ValueError(f"X_{split} 必须是非空的二维实数数组")
        if not np.isfinite(X).all():
            raise ValueError(f"X_{split} 含 NaN 或 Inf")
        if y.ndim != 1 or y.dtype.kind not in "iu" or len(y) != len(X):
            raise ValueError(f"y_{split} 必须是一维整数标签，且与特征行数相同")
        if np.any(y < 0) or np.any(y >= len(classes)):
            raise ValueError(f"y_{split} 标签超出 classes 下标范围")
    dim = data["X_train"].shape[1]
    if data["X_test"].shape[1] != dim:
        raise ValueError("训练和测试特征维度不一致")
    if type(meta.get("dim")) is not int or meta["dim"] != dim:
        raise ValueError("meta.dim 与实际特征维度不一致")
    if len(np.unique(data["y_train"])) != len(classes):
        raise ValueError("训练集必须包含 classes 中的每个类别")
    return data


def make_classifier(name: str, *, seed: int = 2026, jobs: int = 1,
                    knn_k: int = 5, svm_c: float = 10.0,
                    svm_gamma: str | float = "scale", logreg_c: float = 1.0,
                    max_iter: int = 1000):
    """固定基线参数；不以测试集选择参数。CPU 并发默认限制为 1。"""
    from sklearn.linear_model import LogisticRegression
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.svm import SVC

    if name == "knn":
        return KNeighborsClassifier(n_neighbors=knn_k, weights="uniform",
                                    metric="euclidean", n_jobs=jobs)
    if name == "svm":
        return SVC(kernel="rbf", C=svm_c, gamma=svm_gamma, random_state=seed)
    if name == "logreg":
        return LogisticRegression(C=logreg_c, solver="lbfgs", max_iter=max_iter,
                                  random_state=seed)
    raise ValueError(f"未知分类器: {name}；可选 {CLFS}")


def standardize(X_train: np.ndarray, X_test: np.ndarray):
    """仅在 X_train 上拟合 StandardScaler；常数列按 sklearn 规则处理。"""
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler()
    return scaler.fit_transform(X_train), scaler.transform(X_test)


def positive_int(value: str) -> int:
    result = int(value)
    if result < 1:
        raise argparse.ArgumentTypeError("必须为正整数")
    return result


def positive_float(value: str) -> float:
    result = float(value)
    if not np.isfinite(result) or result <= 0:
        raise argparse.ArgumentTypeError("必须为有限正数")
    return result


def gamma_value(value: str) -> str | float:
    return value if value in ("scale", "auto") else positive_float(value)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", type=Path, required=True)
    ap.add_argument("--clf", required=True, choices=CLFS)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--jobs", type=positive_int, default=1, help="CPU 线程/近邻并发上限")
    ap.add_argument("--knn-k", type=positive_int, default=5)
    ap.add_argument("--svm-c", type=positive_float, default=10.0)
    ap.add_argument("--svm-gamma", type=gamma_value, default="scale")
    ap.add_argument("--logreg-c", type=positive_float, default=1.0)
    ap.add_argument("--max-iter", type=positive_int, default=1000, help="逻辑回归迭代上限")
    ap.add_argument("--overwrite", action="store_true", help="显式允许覆盖已有预测")
    args = ap.parse_args()
    if not 0 <= args.seed < 2**32:
        ap.error("seed 必须在 [0, 2**32) 内")

    try:
        d = load_features(args.features)
    except (ValueError, KeyError, OSError) as exc:
        ap.error(str(exc))
    name = args.out or (OUT / f"{d['meta']['dataset']}_{d['meta']['method']}_{args.clf}.json")
    if name.resolve() == args.features.resolve():
        ap.error("预测输出不能覆盖输入特征")
    if name.exists() and not args.overwrite:
        ap.error(f"拒绝覆盖已有预测: {name}；请使用新的 --out")
    if args.clf == "knn" and args.knn_k > len(d["y_train"]):
        ap.error("knn-k 不能超过训练样本数；请显式指定合适的 --knn-k")

    from sklearn import __version__ as sklearn_version
    from sklearn.exceptions import ConvergenceWarning
    from threadpoolctl import threadpool_limits

    clf = make_classifier(args.clf, seed=args.seed, jobs=args.jobs, knn_k=args.knn_k,
                          svm_c=args.svm_c, svm_gamma=args.svm_gamma,
                          logreg_c=args.logreg_c, max_iter=args.max_iter)
    with threadpool_limits(limits=args.jobs):
        t0 = perf_counter()
        X_train, X_test = standardize(d["X_train"], d["X_test"])
        preprocess_seconds = perf_counter() - t0
        t0 = perf_counter()
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            try:
                clf.fit(X_train, d["y_train"])
            except ConvergenceWarning as exc:
                ap.error(f"分类器未收敛，请在训练内验证后调整迭代上限: {exc}")
        train_seconds = perf_counter() - t0
        t0 = perf_counter()
        y_pred = clf.predict(X_test)
        predict_seconds = perf_counter() - t0

    from sklearn.metrics import accuracy_score, confusion_matrix
    acc = float(accuracy_score(d["y_test"], y_pred))
    cm = confusion_matrix(d["y_test"], y_pred, labels=np.arange(len(d["classes"]))).tolist()

    digest = hashlib.sha256()
    with args.features.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    name.parent.mkdir(parents=True, exist_ok=True)
    result = {
        "dataset": d["meta"]["dataset"],
        "method": d["meta"]["method"],
        "classifier": args.clf,
        "accuracy": acc,
        "classes": d["classes"],
        "y_true": d["y_test"].tolist(),
        "y_pred": [int(v) for v in y_pred],
        "confusion": cm,
        "n_train": len(d["y_train"]), "n_test": len(d["y_test"]),
        "dim": d["meta"]["dim"], "seed": args.seed, "jobs": args.jobs,
        "classifier_params": clf.get_params(), "preprocessing": "StandardScaler(train_only)",
        "preprocess_seconds": preprocess_seconds,
        "train_seconds": train_seconds, "predict_seconds": predict_seconds,
        "features": str(args.features.resolve()), "features_sha256": digest.hexdigest(),
        "feature_meta": d["meta"],
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "scikit-learn": sklearn_version},
    }
    with name.open("w" if args.overwrite else "x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=1, allow_nan=False)

    print(f"[{d['meta']['dataset']}/{d['meta']['method']}/{args.clf}] acc={acc:.4f}")
    print(f"-> {name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
