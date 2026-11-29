#!/usr/bin/env python3
"""C：固定分类协议，对比 SIFT/ORB 与不同视觉词表大小。

默认运行训练集标准化后的 RBF SVM（C=10、gamma=scale）。
用 --backend project 可改用项目的分类和评估脚本。

    python experiments/exp_local.py --dataset food101
    python experiments/exp_local.py --dataset imagenette --reuse-features
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parent.parent
METHODS = ("sift_bovw", "orb_bovw")
VOCABS = (64, 128, 256)


def run(*args: str) -> None:
    command = [sys.executable, *args]
    print("$", shlex.join(command), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def read_feature_meta(path: Path, args, method: str, k: int, manifest_hash: str) -> dict:
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(data["meta"].item())
    expected_params = {
        "vocab": k, "seed": args.seed, "max_desc_per_image": args.max_desc_per_image,
        "max_train_descriptors": args.max_train_descriptors, "workers": args.workers,
    }
    if (meta["dataset"], meta["method"], meta["dim"], meta["manifest_sha256"]) != (
        args.dataset, method, k, manifest_hash,
    ) or any(meta["params"].get(key) != value for key, value in expected_params.items()):
        raise ValueError(f"{path} 与本次 manifest 或参数不一致，请重新提取")
    return meta


def evaluate_baseline(path: Path, meta: dict, pred_path: Path, metrics_path: Path) -> dict:
    """给本包消融使用固定的 SVM 设置，预测文件遵循 README 接口。"""
    with np.load(path, allow_pickle=False) as data:
        X_train, X_test = data["X_train"], data["X_test"]
        y_train, y_test = data["y_train"], data["y_test"]
        classes = data["classes"].tolist()

    config = {"kernel": "rbf", "C": 10.0, "gamma": "scale"}
    clf = SVC(**config, cache_size=512)
    scaler = StandardScaler()
    t0 = time.perf_counter()
    clf.fit(scaler.fit_transform(X_train), y_train)
    train_seconds = time.perf_counter() - t0
    t0 = time.perf_counter()
    y_pred = clf.predict(scaler.transform(X_test))
    predict_seconds = time.perf_counter() - t0

    labels = np.arange(len(classes))
    pred = {
        "dataset": meta["dataset"], "method": meta["method"], "classifier": "svm",
        "backend": "baseline", "vocab": meta["dim"], "classifier_params": config,
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "classes": classes, "y_true": y_test.tolist(), "y_pred": y_pred.tolist(),
        "confusion": confusion_matrix(y_test, y_pred, labels=labels).tolist(),
        "train_seconds": train_seconds, "predict_seconds": predict_seconds,
    }
    precision, recall, f1, support = precision_recall_fscore_support(
        y_test, y_pred, labels=labels, zero_division=0,
    )
    metrics = {
        **pred,
        "macro_f1": float(f1.mean()),
        "per_class": {
            name: {"precision": float(p), "recall": float(r), "f1": float(f), "support": int(n)}
            for name, p, r, f, n in zip(classes, precision, recall, f1, support)
        },
    }
    for out, result in ((pred_path, pred), (metrics_path, metrics)):
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return metrics


def write_results(out: Path, dataset: str, rows: list[dict]) -> None:
    out.mkdir(parents=True, exist_ok=True)
    csv_path = out / f"local_{dataset}.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        f"# 局部特征实验 · {dataset}", "",
        "| 方法 | K | 分类器 | Accuracy | Macro-F1 | 描述子 (ms/图) | 拟合词表 (s) | 编码 (s) |",
        "|---|---:|---|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['method']} | {row['vocab']} | {row['clf']} | {row['accuracy']:.4f} | "
            f"{row['macro_f1']:.4f} | {row['descriptor_ms_per_image']:.2f} | "
            f"{row['fit_vocab_seconds']:.2f} | {row['encode_seconds']:.2f} |"
        )
    lines += [
        "",
        "描述子耗时按训练集和测试集的提取墙钟总时间除以图像数计算。"
        "同一方法的不同 K 复用这一步，拟合词表和编码分别计时。",
        "",
    ]
    (out / f"local_{dataset}.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"-> {csv_path}  ({len(rows)} 行)", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, choices=["food101", "imagenette"])
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--vocabs", nargs="+", type=int, default=VOCABS)
    parser.add_argument("--clf", default="svm", choices=["knn", "svm", "logreg"])
    parser.add_argument("--backend", choices=["baseline", "project"],
                        help="svm 默认用 baseline，其他分类器默认用 project")
    parser.add_argument("--manifest", type=Path, default=ROOT / "data" / "manifest.json")
    parser.add_argument("--output-root", type=Path, default=ROOT / "outputs")
    parser.add_argument("--max-desc-per-image", type=int, default=50)
    parser.add_argument("--max-train-descriptors", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--reuse-features", action="store_true",
                        help="复用相同 manifest 和参数的 NPZ，提取缺失的配置")
    args = parser.parse_args()
    backend = args.backend or ("baseline" if args.clf == "svm" else "project")
    if backend == "baseline" and args.clf != "svm":
        parser.error("baseline 目前只支持 --clf svm")
    if min(args.vocabs) < 1 or max(args.vocabs) > args.max_train_descriptors:
        parser.error("K 须为正整数且不超过 --max-train-descriptors")
    if len(set(args.vocabs)) != len(args.vocabs) or len(set(args.methods)) != len(args.methods):
        parser.error("--methods 和 --vocabs 均不能包含重复项")
    if args.workers < 1 or args.max_desc_per_image < 1 or not 0 <= args.seed < 2**32:
        parser.error("线程数和每图采样数须为正整数，种子须在 [0, 2**32) 内")

    output = args.output_root.resolve()
    manifest = args.manifest.resolve()
    manifest_hash = hashlib.sha256(manifest.read_bytes()).hexdigest()
    rows = []
    for method in args.methods:
        features = {
            k: output / "features" / f"local_{args.dataset}_{method}_k{k}.npz" for k in args.vocabs
        }
        missing = []
        for k, path in features.items():
            if args.reuse_features and path.is_file():
                read_feature_meta(path, args, method, k, manifest_hash)
            else:
                missing.append(k)
        if missing:
            run("src/local_features.py", "--dataset", args.dataset, "--method", method,
                "--manifest", str(manifest), "--out-dir", str(output / "features"),
                "--max-desc-per-image", str(args.max_desc_per_image),
                "--max-train-descriptors", str(args.max_train_descriptors),
                "--seed", str(args.seed), "--workers", str(args.workers),
                "--vocab", *map(str, missing))

        for k, path in features.items():
            meta = read_feature_meta(path, args, method, k, manifest_hash)
            stem = f"{args.dataset}_{method}_k{k}_{args.clf}"
            pred_path = output / "pred" / f"{stem}.json"
            metrics_path = output / "metrics" / f"{stem}.json"
            if backend == "baseline":
                metrics = evaluate_baseline(path, meta, pred_path, metrics_path)
            else:
                figures = output / "figures"
                figures.mkdir(parents=True, exist_ok=True)
                run("src/classifiers.py", "--features", str(path), "--clf", args.clf,
                    "--out", str(pred_path))
                run("src/evaluate.py", "--pred", str(pred_path), "--out", str(metrics_path),
                    "--fig", str(figures / f"confusion_{stem}.png"))
                metrics = json.loads(metrics_path.read_text(encoding="utf-8"))

            timing = meta["timing"]
            descriptor_seconds = timing["extract_train_seconds"] + timing["extract_test_seconds"]
            rows.append({
                "dataset": args.dataset, "feature": "local", "method": method, "vocab": k,
                "clf": args.clf, "accuracy": metrics["accuracy"], "macro_f1": metrics["macro_f1"],
                "backend": backend, "n_train": meta["n_train"], "n_test": meta["n_test"],
                "train_descriptors_used": meta["train_descriptors_used"],
                "empty_train": meta["empty_train"], "empty_test": meta["empty_test"],
                "descriptor_seconds": descriptor_seconds,
                "descriptor_ms_per_image": 1000 * descriptor_seconds / (meta["n_train"] + meta["n_test"]),
                "sample_seconds": timing["sample_seconds"],
                "fit_vocab_seconds": timing["fit_vocab_seconds"],
                "encode_seconds": timing["encode_train_seconds"] + timing["encode_test_seconds"],
                "feature_seconds": sum(timing.values()),
                "train_seconds": metrics.get("train_seconds"),
                "predict_seconds": metrics.get("predict_seconds"),
                "feature_path": path.relative_to(output).as_posix(),
                "metrics_path": metrics_path.relative_to(output).as_posix(),
            })
            print(f"[{stem}] Accuracy={metrics['accuracy']:.4f} "
                  f"Macro-F1={metrics['macro_f1']:.4f}", flush=True)
    write_results(output / "experiments", args.dataset, rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
