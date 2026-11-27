#!/usr/bin/env python3
"""接口契约测试：检查 manifest / 特征 / 预测文件是否符合 README 约定。

用法:
    python tests/test_contract.py
    pytest tests/
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "data" / "manifest.json"
FEATURES = ROOT / "outputs" / "features"
PREDS = ROOT / "outputs" / "pred"
METRICS = ROOT / "outputs" / "metrics"


def check_manifest(data: dict) -> list[str]:
    errs = []
    for name in ("food101", "imagenette"):
        d = data.get("datasets", {}).get(name)
        if not d:
            errs.append(f"manifest 缺少数据集 {name}")
            continue
        classes = d.get("classes")
        if not isinstance(classes, list) or len(classes) < 2:
            errs.append(f"{name}.classes 非法")
            continue
        for split in ("train", "test"):
            items = d.get(split)
            if not isinstance(items, list) or not items:
                errs.append(f"{name}.{split} 为空")
                continue
            bad = [it for it in items[:200]
                   if not (isinstance(it, dict) and it.get("path") and it.get("label") in classes)]
            if bad:
                errs.append(f"{name}.{split} 有 {len(bad)} 条记录的 path/label 非法")
    return errs


def check_features(path: Path) -> list[str]:
    errs = []
    with np.load(path, allow_pickle=False) as z:
        need = {"X_train", "y_train", "X_test", "y_test", "classes", "meta"}
        if not need.issubset(set(z.files)):
            return [f"{path.name} 缺少键: {need - set(z.files)}"]
        Xtr, Xte = z["X_train"], z["X_test"]
        ytr, yte = z["y_train"], z["y_test"]
        classes = z["classes"]
        if Xtr.ndim != 2 or Xte.ndim != 2:
            errs.append(f"{path.name} X 应为二维")
        elif Xtr.shape[1] != Xte.shape[1]:
            errs.append(f"{path.name} 训练/测试维度不一致")
        if len(ytr) != len(Xtr) or len(yte) != len(Xte):
            errs.append(f"{path.name} 样本数与标签数不一致")
        if ytr.min() < 0 or ytr.max() >= len(classes) or yte.max() >= len(classes):
            errs.append(f"{path.name} 标签越界")
        json.loads(str(z["meta"]))  # meta 必须能被解析
    return errs


def check_pred(path: Path) -> list[str]:
    d = json.loads(path.read_text(encoding="utf-8"))
    need = {"dataset", "method", "classifier", "accuracy", "classes",
            "y_true", "y_pred", "confusion"}
    missing = need - set(d)
    if missing:
        return [f"{path.name} 缺少字段: {missing}"]
    errs = []
    if len(d["y_true"]) != len(d["y_pred"]):
        errs.append(f"{path.name} y_true/y_pred 长度不一致")
    c = len(d["classes"])
    if len(d["confusion"]) != c or any(len(row) != c for row in d["confusion"]):
        errs.append(f"{path.name} confusion 应为 {c}x{c}")
    if not 0 <= d["accuracy"] <= 1:
        errs.append(f"{path.name} accuracy 越界")
    return errs


def check_metrics(path: Path) -> list[str]:
    d = json.loads(path.read_text(encoding="utf-8"))
    if "macro_f1" not in d or "per_class" not in d:
        return [f"{path.name} 缺少 macro_f1 / per_class"]
    return []


def main() -> int:
    failed = 0

    if MANIFEST.exists():
        errs = check_manifest(json.loads(MANIFEST.read_text(encoding="utf-8")))
        print(f"[{'PASS' if not errs else 'FAIL'}] manifest")
        for e in errs:
            print("   ", e)
        failed += bool(errs)
    else:
        print("[skip] data/manifest.json 不存在")

    for folder, fn, label in ((FEATURES, check_features, "features"),
                              (PREDS, check_pred, "pred"),
                              (METRICS, check_metrics, "metrics")):
        if not folder.exists():
            print(f"[skip] {folder.relative_to(ROOT)} 不存在")
            continue
        for path in sorted(folder.glob("*.npz" if label == "features" else "*.json")):
            errs = fn(path)
            print(f"[{'PASS' if not errs else 'FAIL'}] {label}: {path.name}")
            for e in errs:
                print("   ", e)
            failed += bool(errs)

    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())