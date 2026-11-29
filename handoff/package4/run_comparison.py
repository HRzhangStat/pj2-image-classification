#!/usr/bin/env python3
"""用已有 NPZ 比较三种分类器；通过 CLI 文件接口调用包4，不重新提取特征。

    python handoff/package4/run_comparison.py --features outputs/features

固定参数的测试结果可全部列出，不据此选超参数或声称验证集最优。
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FIELDS = ["dataset", "feature", "method", "bins", "vocab", "dim", "clf", "n_train", "n_test",
          "accuracy", "macro_f1", "preprocess_seconds", "train_seconds", "predict_seconds",
          "features_sha256", "features", "metrics", "figure"]


def feature_info(path: Path) -> tuple[dict, str, str, str]:
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["meta"]))
        digest = hashlib.sha256(json.dumps(z["classes"].astype(str).tolist(), ensure_ascii=False).encode())
        for key in ("y_train", "y_test"):
            y = z[key]
            if y.ndim != 1 or y.dtype.kind not in "iu":
                raise ValueError(f"{key} 应为一维整数数组")
            digest.update(str(y.shape).encode())
            digest.update(y.astype("<i8").tobytes())
    dataset, method = meta["dataset"], meta["method"]
    for value in (dataset, method):
        if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", value):
            raise ValueError(f"非法 dataset/method: {path}")
    params = meta["params"]
    tag = f"{dataset}_{method}"
    # B 的 bins16 文件与默认文件同名；C 的 meta.method 不带 K，须显式区分。
    if "bins" in params and "hist" in method:
        tag += f"_bins{int(params['bins'])}"
    if "vocab" in params:
        tag += f"_k{int(params['vocab'])}"
    family = "global" if path.name.startswith("global_") else "local" if path.name.startswith("local_") else "unknown"
    return meta, tag, family, digest.hexdigest()


def save_summary(out: Path, rows: list[dict]) -> None:
    table = out / "experiments/classifiers.csv"
    table.parent.mkdir(parents=True, exist_ok=True)
    with table.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    lines = ["# 分类器对比", "", "固定参数逐项测试；未根据测试指标选择配置。",
             "Accuracy / Macro-F1 为 0–1 比例。耗时为单次 CPU 墙钟测量；训练和预测均不含标准化、读文件、进程启动或绘图。",
             "", "| 数据集 | 特征 | bins / K | 分类器 | Accuracy | Macro-F1 | 训练(s) | 预测(s) |",
             "|---|---|---|---|---:|---:|---:|---:|"]
    for row in rows:
        params = f"bins={row['bins']}" if row["bins"] != "" else ""
        if row["vocab"] != "":
            params = f"K={row['vocab']}"
        lines.append(f"| {row['dataset']} | {row['method']} | {params} | {row['clf']} | "
                     f"{row['accuracy']:.4f} | {row['macro_f1']:.4f} | "
                     f"{row['train_seconds']:.4f} | {row['predict_seconds']:.4f} |")
    table.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", type=Path, nargs="+", required=True,
                    help="NPZ 文件或目录；目录递归扫描 global_*.npz / local_*.npz")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "outputs",
                    help="产物根目录，内含 pred/、metrics/、figures/、experiments/")
    ap.add_argument("--clfs", nargs="+", choices=["knn", "svm", "logreg"], default=["knn", "svm", "logreg"])
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--append", action="store_true",
                    help="向已有CSV追加全新配置，保留既有预测、指标及耗时，拒绝重复配置")
    ap.add_argument("--manifest", type=Path, default=None,
                    help="可选官方 manifest；存在 data/manifest.json 时默认自动核对其 SHA256")
    args = ap.parse_args()
    if args.jobs < 1 or not 0 <= args.seed < 2**32:
        ap.error("jobs 须为正整数；seed 须在 [0, 2**32) 内")
    if len(set(args.clfs)) != len(args.clfs):
        ap.error("clfs 不能重复")
    files = set()
    for path in args.features:
        if path.is_dir():
            files.update(p.resolve() for p in path.rglob("*.npz")
                         if p.name.startswith(("global_", "local_")))
        elif path.is_file() and path.suffix == ".npz":
            files.add(path.resolve())
        else:
            ap.error(f"特征路径不存在或不是 NPZ: {path}")
    if not files:
        ap.error("未找到特征 NPZ；请先接收 B/C 特征文件")
    summary = args.out_dir / "experiments/classifiers.csv"
    rows, datasets, checked_features = [], {}, set()
    if args.append:
        if not summary.is_file():
            ap.error("--append 需要已有 classifiers.csv")
        with summary.open(encoding="utf-8") as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames != FIELDS:
                ap.error("已有CSV字段与本入口不兼容")
            rows = list(reader)
        for row in rows:
            for key in ("accuracy", "macro_f1", "preprocess_seconds", "train_seconds", "predict_seconds"):
                row[key] = float(row[key])
            metric = Path(row["metrics"])
            if not metric.is_file():
                ap.error(f"已有指标不存在: {metric}")
            previous = json.loads(metric.read_text(encoding="utf-8"))
            if previous["seed"] != args.seed or previous["features_sha256"] != row["features_sha256"]:
                ap.error(f"已有结果seed或输入哈希不一致: {metric}")
            feature = Path(previous["features"])
            if feature not in checked_features:
                if not feature.is_file() or hashlib.sha256(feature.read_bytes()).hexdigest() != previous["features_sha256"]:
                    ap.error(f"已有结果的源特征缺失或发生变化: {feature}")
                meta, _, _, labels_hash = feature_info(feature)
                reference = datasets.get(meta["dataset"])
                source_hash = meta.get("manifest_sha256")
                if reference and (reference[0] != labels_hash or
                                  reference[1] and source_hash and reference[1] != source_hash):
                    ap.error(f"已有数据集划分或来源不一致: {feature}")
                datasets[meta["dataset"]] = (labels_hash, source_hash)
                checked_features.add(feature)
    manifest_path = args.manifest or ROOT / "data/manifest.json"
    manifest_hash = None
    if manifest_path.exists():
        manifest_hash = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    elif args.manifest:
        ap.error(f"manifest 不存在: {args.manifest}")
    jobs, tags = [], set()
    for path in sorted(files):
        try:
            meta, tag, family, labels_hash = feature_info(path)
        except (ValueError, KeyError, TypeError, OSError) as exc:
            ap.error(f"{path}: {exc}")
        source_hash = meta.get("manifest_sha256")
        if manifest_hash and source_hash != manifest_hash:
            ap.error(f"特征的 manifest SHA256 缺失或不匹配: {path}")
        reference = datasets.get(meta["dataset"])
        if reference:
            if reference[0] != labels_hash:
                ap.error(f"同一数据集的类别顺序或 train/test 标签序列不一致: {path}")
            if reference[1] and source_hash and reference[1] != source_hash:
                ap.error(f"同一数据集的特征来自不同 manifest: {path}")
        datasets[meta["dataset"]] = (labels_hash, source_hash or (reference[1] if reference else None))
        if tag in tags:
            ap.error(f"多份特征对应相同配置 {tag}；请分开指定 --features 和 --out-dir")
        tags.add(tag)
        for clf in args.clfs:
            stem = f"{tag}_{clf}"
            pred = args.out_dir / "pred" / f"{stem}.json"
            metrics = args.out_dir / "metrics" / f"{stem}.json"
            figure = args.out_dir / "figures" / f"confusion_{stem}.png"
            jobs.append((path, meta, family, clf, pred, metrics, figure))
    planned = [summary, summary.with_suffix(".md")]
    for job in jobs:
        planned.extend(job[-3:])
    for path in planned:
        if args.append and path in (summary, summary.with_suffix(".md")):
            continue
        if path.exists():
            ap.error(f"拒绝覆盖已有产物: {path}；请指定新的 --out-dir")
    old_stems = {Path(row["metrics"]).stem for row in rows}
    for job in jobs:
        if job[-2].stem in old_stems:
            ap.error(f"拒绝追加重复配置: {job[-2].stem}")
    for path, meta, family, clf, pred, metrics, figure in jobs:
        commands = [
            [sys.executable, str(ROOT / "src/classifiers.py"), "--features", str(path),
             "--clf", clf, "--out", str(pred), "--seed", str(args.seed), "--jobs", str(args.jobs)],
            [sys.executable, str(ROOT / "src/evaluate.py"), "--pred", str(pred),
             "--out", str(metrics), "--fig", str(figure)],
        ]
        for command in commands:
            subprocess.run(command, check=True)
        result = json.loads(metrics.read_text(encoding="utf-8"))
        rows.append({
            **{k: result[k] for k in ("dataset", "method", "dim", "n_train", "n_test", "accuracy",
                                     "macro_f1", "preprocess_seconds", "train_seconds", "predict_seconds",
                                     "features_sha256")},
            "feature": family, "bins": meta["params"].get("bins", ""),
            "vocab": meta["params"].get("vocab", ""), "clf": clf,
            "features": str(path), "metrics": str(metrics.resolve()), "figure": str(figure.resolve()),
        })
        save_summary(args.out_dir, rows)
    print(f"-> {summary} ({len(rows)} rows)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
