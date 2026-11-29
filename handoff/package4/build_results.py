#!/usr/bin/env python3
"""独立核验包4产物，从真实指标生成报告2.3；不按测试成绩选择配置。"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import re

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CLFS = ("knn", "svm", "logreg")


def validate(path: Path, feature_root: Path | None = None) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    truth = np.asarray(data["y_true"], dtype=np.int64)
    prediction = np.asarray(data["y_pred"], dtype=np.int64)
    classes = data["classes"]
    assert truth.shape == prediction.shape == (data["n_test"],), path
    assert np.all((truth >= 0) & (truth < len(classes))), path
    assert np.all((prediction >= 0) & (prediction < len(classes))), path
    cm = np.zeros((len(classes), len(classes)), dtype=np.int64)
    np.add.at(cm, (truth, prediction), 1)
    np.testing.assert_array_equal(cm, data["confusion"], err_msg=str(path))
    support, predicted = cm.sum(axis=1), cm.sum(axis=0)
    precision = np.divide(cm.diagonal(), predicted, out=np.zeros(len(classes)), where=predicted != 0)
    recall = np.divide(cm.diagonal(), support, out=np.zeros(len(classes)), where=support != 0)
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros(len(classes)), where=precision + recall != 0)
    assert np.isclose(data["accuracy"], np.mean(truth == prediction), atol=1e-12, rtol=0), path
    assert np.isclose(data["macro_f1"], f1.mean(), atol=1e-12, rtol=0), path
    for i, name in enumerate(classes):
        actual = data["per_class"][name]
        for key, values in (("precision", precision), ("recall", recall), ("f1", f1)):
            assert np.isclose(actual[key], values[i], atol=1e-12, rtol=0), (path, name, key)
        assert actual["support"] == int(support[i]), (path, name)
    feature = Path(data["features"])
    if not feature.is_file():
        feature_root = (feature_root or ROOT / "outputs/features").resolve()
        positions = [i for i, part in enumerate(feature.parts) if part == "features"]
        relative = Path(*feature.parts[positions[-1] + 1:]) if positions else Path(feature.name)
        candidate = (feature_root / relative).resolve()
        assert candidate.is_relative_to(feature_root), path
        feature = candidate
    assert hashlib.sha256(feature.read_bytes()).hexdigest() == data["features_sha256"], path
    with np.load(feature, allow_pickle=False) as z:
        np.testing.assert_array_equal(z["y_test"], truth)
        assert z["classes"].tolist() == classes, path
        assert len(z["y_train"]) == data["n_train"], path
    for key in ("train_seconds", "predict_seconds", "preprocess_seconds"):
        assert np.isfinite(data[key]) and data[key] >= 0, (path, key)
    return data


def config(data: dict) -> tuple:
    params = data["feature_meta"]["params"]
    bins = params.get("bins", "") if "hist" in data["method"] else ""
    return data["dataset"], data["method"], bins, params.get("vocab", "")


def confusion_text(data: dict) -> str:
    cm = np.asarray(data["confusion"])
    pairs = [(int(cm[i, j]), i, j) for i in range(len(cm)) for j in range(len(cm)) if i != j]
    pairs.sort(key=lambda item: (-item[0], item[1], item[2]))
    pairs = [p for p in pairs[:3] if p[0]]
    errors = "；".join(f"{data['classes'][i]} → {data['classes'][j]}（{n} 张）" for n, i, j in pairs)
    scores = sorted(data["per_class"].items(), key=lambda pair: (pair[1]["f1"], pair[0]))
    return (f"较多的误判为：{errors}。其中 {scores[0][0]} 的 F1 为 {scores[0][1]['f1']:.4f}，"
            f"{scores[-1][0]} 的 F1 为 {scores[-1][1]['f1']:.4f}。"
            "这些是计数及类别指标的描述，不能仅凭混淆矩阵确定误判的图像成因。")


def render(groups: dict) -> str:
    lines = ["## 2.3 分类器对比", "",
             "对每份特征使用相同的完整训练/测试划分，训练集拟合 StandardScaler 后应用于测试集。"
             "固定基线为 kNN（k=5、欧氏距离、等权）、RBF SVM（C=10、gamma=scale）及"
             "L2 逻辑回归（C=1、lbfgs、max_iter=1000），种子2026，单CPU线程。"
             "以下列出全部预设配置，不按测试集成绩选择参数。", "",
             "表中每格为 **Accuracy / Macro-F1（%）**。bins 仅用于直方图，颜色矩不分箱。", ""]
    datasets = sorted({key[0] for key in groups})
    for dataset in datasets:
        name = "Food-101（6类，4500/1500）" if dataset == "food101" else "Imagenette（10类，9469/3925）"
        lines += [f"### {name}", "", "| 特征 | bins / K | kNN | SVM | 逻辑回归 |",
                  "|---|---|---:|---:|---:|"]
        for key in sorted(k for k in groups if k[0] == dataset):
            _, method, bins, vocab = key
            params = f"K={vocab}" if vocab != "" else str(bins) if bins != "" else "—"
            values = [f"{groups[key][clf]['accuracy']*100:.2f} / {groups[key][clf]['macro_f1']*100:.2f}" for clf in CLFS]
            lines.append(f"| {method} | {params} | " + " | ".join(values) + " |")
        lines.append("")
    lines += ["### 分类器表现与计算开销", "",
              "下表对每个数据集已交付的全部预设特征配置等权汇总；均值仅描述本次矩阵，"
              "不是交叉验证估计，不据此宣称统计显著性。训练时间仅覆盖 fit，预测时间仅覆盖 predict，"
              "标准化另行计时，均不含进程启动、读文件及绘图。", "",
              "| 数据集 | 分类器 | 配置数 | 平均Accuracy(%) | 平均Macro-F1(%) | 训练总秒数 | 预测总秒数 |",
              "|---|---|---:|---:|---:|---:|---:|"]
    for dataset in datasets:
        for clf in CLFS:
            rows = [group[clf] for key, group in groups.items() if key[0] == dataset]
            lines.append(f"| {dataset} | {clf} | {len(rows)} | "
                         f"{np.mean([r['accuracy'] for r in rows])*100:.2f} | "
                         f"{np.mean([r['macro_f1'] for r in rows])*100:.2f} | "
                         f"{sum(r['train_seconds'] for r in rows):.3f} | "
                         f"{sum(r['predict_seconds'] for r in rows):.3f} |")
    lines.append("")
    for dataset in datasets:
        rows = {clf: np.mean([group[clf]["macro_f1"] for key, group in groups.items() if key[0] == dataset]) for clf in CLFS}
        order = sorted(CLFS, key=lambda clf: -rows[clf])
        lines.append(f"在 {dataset} 的上述固定特征集合上，平均 Macro-F1 从高到低为 "
                     + "、".join(f"{clf}（{rows[clf]*100:.2f}%）" for clf in order) + "。")
    wins = {clf: sum(group[clf]["accuracy"] == max(row["accuracy"] for row in group.values())
                     for group in groups.values()) for clf in CLFS}
    lines += ["", f"逐配置比较Accuracy，{len(groups)}份特征中取得最高值的次数（并列均计）为："
              + "、".join(f"{clf} {wins[clf]}次" for clf in CLFS) + "。"
              "各行保持特征和样本不变，因此反映的是上述分类器及固定参数的差异；"
              "kNN的拟合主要保存训练样本，较少的fit耗时不代表完整分类成本较低，须同时看predict耗时。"]
    lines += ["", "### 固定配置的混淆矩阵分析", "",
              "全局特征展示预先指定的空间HSV（bins8）+ SVM；局部特征沿用项目流水线默认的SIFT（K=256）+ SVM，"
              "不按本轮测试指标选择展示配置。图中行是真实类别，列是预测类别，类别顺序与输入 NPZ 一致。", ""]
    for dataset in datasets:
        for method, bins, vocab, label, suffix in [
            ("hsv_hist_spatial", 8, "", "空间HSV bins8", "hsv_hist_spatial_bins8"),
            ("sift_bovw", "", 256, "SIFT K256", "sift_bovw_k256"),
        ]:
            key = dataset, method, bins, vocab
            if key in groups:
                data = groups[key]["svm"]
                lines += [f"**{dataset} / {label}**：Accuracy={data['accuracy']*100:.2f}%，Macro-F1={data['macro_f1']*100:.2f}%。"
                          + confusion_text(data), "",
                          f"![{dataset} {label}与SVM混淆矩阵](outputs/figures/confusion_{dataset}_{suffix}_svm.png)", ""]
    has_local = any(key[1] in ("sift_bovw", "orb_bovw") for key in groups)
    if not has_local:
        lines += ["**局部特征状态**：C 的12份局部 NPZ 和完整 manifest 尚未交付，本轮36组结果仅覆盖全局颜色特征。"
                  "本包分类/评估入口支持相同文件契约，收到局部特征后可直接补跑三分类器；"
                  "C 自行完成的固定SVM结果不混作本轮kNN/逻辑回归实测。", ""]
    lines += ["逐样本预测、每类P/R/F1/support、原始混淆矩阵、耗时和输入哈希均由 JSON/CSV 自动生成并独立核验。"
              "完整产物按仓库约定不入Git，交付包及对象存储归档位置见 `handoff/package4/交接说明.md`。", ""]
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output-root", type=Path, default=ROOT / "outputs")
    ap.add_argument("--report", type=Path, default=ROOT / "report/02-实验结果.md")
    ap.add_argument("--expected", type=int, default=72)
    ap.add_argument("--features-root", type=Path, default=ROOT / "outputs/features",
                    help="迁移交付包后原始绝对路径不可用时，从此目录按原相对位置核验特征")
    args = ap.parse_args()
    groups = defaultdict(dict)
    checked = {}
    paths = sorted((args.output_root / "metrics").glob("*.json"))
    if len(paths) != args.expected:
        ap.error(f"需要 {args.expected} 份指标，实际 {len(paths)}")
    for path in paths:
        data = validate(path, args.features_root)
        key, clf = config(data), data["classifier"]
        assert clf in CLFS and clf not in groups[key], path
        groups[key][clf] = data
        checked[path.resolve()] = data
        pred = args.output_root / "pred" / path.name
        original = json.loads(pred.read_text(encoding="utf-8"))
        for field in ("dataset", "method", "classifier", "classes", "y_true", "y_pred", "features_sha256"):
            assert original[field] == data[field], (path, field)
        figure = args.output_root / "figures" / f"confusion_{path.stem}.png"
        assert figure.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"), figure
    for key, group in groups.items():
        assert set(group) == set(CLFS), key
        assert len({tuple(group[clf]["y_true"]) for clf in CLFS}) == 1, key
    with (args.output_root / "experiments/classifiers.csv").open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == len(checked), "CSV与实际指标数量不一致"
    seen = set()
    for row in rows:
        # CSV may retain original absolute paths after unpacking on another machine.
        metric = (args.output_root / "metrics" / Path(row["metrics"]).name).resolve()
        assert metric in checked and metric not in seen, row
        seen.add(metric)
        data = checked[metric]
        assert (row["dataset"], row["method"], row["clf"], row["features_sha256"]) == (
            data["dataset"], data["method"], data["classifier"], data["features_sha256"]), row
        params = data["feature_meta"]["params"]
        assert row["bins"] == str(params.get("bins", "")), row
        assert row["vocab"] == str(params.get("vocab", "")), row
        for field in ("n_train", "n_test", "dim"):
            assert int(row[field]) == data[field], (metric, field)
        for field in ("accuracy", "macro_f1", "preprocess_seconds", "train_seconds", "predict_seconds"):
            assert np.isclose(float(row[field]), data[field], rtol=0, atol=1e-12), (metric, field)
    text = args.report.read_text(encoding="utf-8")
    updated, count = re.subn(r"## 2\.3 分类器对比\n.*?(?=## 2\.4 )", render(groups) + "\n", text, flags=re.S)
    assert count == 1, "未找到唯一的报告2.3区段"
    args.report.write_text(updated, encoding="utf-8")
    material = ROOT / "handoff/package4/报告1.4与1.5.md"
    if material.exists():
        fragment = material.read_text(encoding="utf-8")
        fragment = fragment[fragment.index("## 1.4 分类器"):fragment.index("## 实现依据")]
        combined = args.output_root / "experiments/package4_report.md"
        combined.parent.mkdir(parents=True, exist_ok=True)
        combined.write_text("# 包4报告交付正文\n\n" + fragment + render(groups) + "\n", encoding="utf-8")
    print(f"PASS: {len(paths)} metrics/predictions/figures independently checked; report updated: {args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
