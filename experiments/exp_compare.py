#!/usr/bin/env python3
"""汇总两个数据集的官方测试结果，生成 compare.csv、compare.md 与 compare.png。"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
METRICS = ROOT / "outputs" / "metrics"
OUT = ROOT / "outputs" / "experiments"
REPORT = ROOT / "report" / "02-实验结果.md"
REPORT_START = "<!-- compare:start -->"
REPORT_END = "<!-- compare:end -->"
DATASETS = {"food101": ("Food-101", 1500), "imagenette": ("Imagenette", 3925)}
METHODS = {
    "rgb_hist": ("global", "bins", 8, "RGB"),
    "hsv_hist": ("global", "bins", 8, "HSV"),
    "color_moments": ("global", "", None, "Color moments"),
    "hsv_hist_spatial": ("global", "bins", 8, "Spatial HSV"),
    "sift_bovw": ("local", "k", 256, "SIFT-BoVW"),
    "orb_bovw": ("local", "k", 256, "ORB-BoVW"),
}
CLFS = {"knn": "kNN", "svm": "SVM", "logreg": "Logistic regression"}
FIELDS = ("dataset", "feature", "method", "bins", "vocab", "clf", "accuracy", "macro_f1", "source")
VARIANT = re.compile(r"^(.+?)_(bins|k)([1-9]\d*)$")
REPORT_SOURCE = "report/02-实验结果.md §2.3"


def metric_value(data: dict, field: str) -> float:
    value = data[field]
    if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f"{field} 必须是 0 到 1 之间的数值")
    return value


def parse_method(data: dict, path: Path) -> tuple[str, str, int | None]:
    method = data["method"]
    tag = VARIANT.fullmatch(method)
    if tag:
        method = tag[1]
    family, parameter, default, _ = METHODS[method]

    # 包 3 的参数在文件名中，包 2 的参数在测试指标文件名中。
    file_tag = re.search(rf"(?:^|_){re.escape(method)}_(bins|k)([1-9]\d*)(?:_|$)", path.stem)
    variants = [match.groups()[-2:] for match in (tag, file_tag) if match]
    # 包 2 的颜色矩沿用 bins 标签，但颜色矩本身没有分箱参数。
    if len(set(variants)) > 1 or any(kind != (parameter or "bins") for kind, _ in variants):
        raise ValueError("指标内容与文件名中的特征参数不一致")
    return method, family, int(variants[0][1]) if variants and parameter else default


def sorted_rows(rows) -> list[dict]:
    return sorted(rows, key=lambda row: (
        list(DATASETS).index(row["dataset"]), list(METHODS).index(row["method"]),
        row["bins"] or row["vocab"] or 0, list(CLFS).index(row["clf"]),
    ))


def load_all(metrics_dir: Path, global_dir: Path) -> list[dict]:
    paths = set(metrics_dir.glob("*.json"))
    for dataset in DATASETS:
        paths.update((global_dir / dataset).glob("*_test_metrics.json"))

    rows = {}
    test_sets = {}
    for path in sorted(paths):
        try:
            data = json.loads(path.read_text(encoding="utf-8-sig"))
            if not isinstance(data, dict):
                raise ValueError("指标 JSON 必须是对象")
            stage = data.get("stage", data.get("split", "test"))
            if stage not in ("test", "official_test") or re.search(
                r"(?:^|_)(?:validation|val|probe)(?:_|$)", path.stem
            ) or str(data.get("method", "")).endswith(("_validation", "_val")):
                continue
            dataset, clf = data["dataset"], data["classifier"]
            _, expected_count = DATASETS[dataset]
            if clf not in CLFS:
                raise ValueError(f"未知分类器 {clf}")
            classes, labels = data["classes"], data["y_true"]
            if not isinstance(classes, list) or not isinstance(labels, list) or len(labels) != expected_count:
                raise ValueError(f"需要官方测试集的 {expected_count} 条标签和类别顺序")
            signature = (classes, labels)
            if test_sets.setdefault(dataset, signature) != signature:
                raise ValueError("同一数据集的测试标签顺序或类别顺序不一致")
            method, family, value = parse_method(data, path)
            source = path.resolve()
            source = source.relative_to(ROOT) if source.is_relative_to(ROOT) else path
            row = dict(dataset=dataset, feature=family, method=method,
                       bins=value if METHODS[method][1] == "bins" else None,
                       vocab=value if family == "local" else None, clf=clf,
                       accuracy=metric_value(data, "accuracy"), macro_f1=metric_value(data, "macro_f1"),
                       source=source.as_posix())
        except (KeyError, TypeError, ValueError, OSError) as exc:
            raise ValueError(f"{path}: {exc}") from exc

        key = (dataset, method, value, clf)
        previous = rows.get(key)
        if previous:
            if (previous["accuracy"], previous["macro_f1"]) != (row["accuracy"], row["macro_f1"]):
                raise ValueError(f"同一配置有冲突结果，请核对来源：{previous['source']} 和 {path}")
        else:
            rows[key] = row
    return sorted_rows(rows.values())


def load_package4_table() -> list[dict]:
    """读取包 4 已合并的正式分数表，使用其公布精度。"""
    report = REPORT.read_text(encoding="utf-8")
    segment = re.search(r"^## 2\.3 .*?\n(.*?)(?=^## 2\.4 )", report, re.S | re.M)
    if segment is None:
        raise ValueError("未找到包 4 的报告 2.3 分数表")
    expected = {
        (method, value)
        for method, (family, parameter, _, _) in METHODS.items()
        for value in ((64, 128, 256) if family == "local"
                      else (None,) if not parameter
                      else (8,) if method == "hsv_hist_spatial"
                      else (8, 16))
    }
    seen = {dataset: set() for dataset in DATASETS}
    rows = []
    dataset = None
    for line in segment[1].splitlines():
        if line.startswith("### "):
            dataset = next((key for key, (label, _) in DATASETS.items()
                            if line.startswith(f"### {label}")), None)
        elif line.startswith("**表"):
            # 2.3 的表格标题形如“**表 2-5 分类器结果（Food-101，...）**”。
            dataset = next((key for key, (label, _) in DATASETS.items()
                            if label in line), None)
        if dataset is None or not line.startswith("|"):
            continue
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        method = cells[0]
        if method not in METHODS:
            continue
        if len(cells) != len(CLFS) + 2:
            raise ValueError(f"{dataset} {method} 的分类器列数不符")
        family, parameter, _, _ = METHODS[method]
        value = int(cells[1].removeprefix("K=")) if parameter else None
        config = (method, value)
        if config not in expected or config in seen[dataset]:
            raise ValueError(f"{dataset} 有异常或重复配置 {config}")
        seen[dataset].add(config)
        for clf, cell in zip(CLFS, cells[2:]):
            match = re.fullmatch(r"(\d+\.\d{2})\s*/\s*(\d+\.\d{2})", cell)
            if match is None:
                raise ValueError(f"{dataset} {config} {clf} 缺少正式分数")
            scores = dict(zip(("accuracy", "macro_f1"), (float(score) / 100 for score in match.groups())))
            rows.append(dict(dataset=dataset, feature=family, method=method,
                             bins=value if parameter == "bins" else None,
                             vocab=value if parameter == "k" else None, clf=clf,
                             accuracy=metric_value(scores, "accuracy"), macro_f1=metric_value(scores, "macro_f1"),
                             source=REPORT_SOURCE))
    for dataset, configs in seen.items():
        if configs != expected:
            raise ValueError(f"{dataset} 的包 4 表缺少配置：{sorted(expected - configs)}")
    return sorted_rows(rows)


def feature_label(row: dict) -> str:
    label = METHODS[row["method"]][3]
    if row["bins"]:
        return f"{label} (bins={row['bins']})"
    if row["vocab"]:
        return f"{label} (K={row['vocab']})"
    return label


def score_cell(row: dict | None) -> str:
    return f"{row['accuracy']:.2%} / {row['macro_f1']:.2%}" if row else "待评估"


def reference_comparison(rows: list[dict]) -> list[tuple[str, dict | None, dict | None]]:
    paired = []
    for dataset, (name, _) in DATASETS.items():
        entries = {(row["method"], row["bins"] or row["vocab"]): row for row in rows
                   if row["dataset"] == dataset and row["clf"] == "svm"}
        paired.append((name, entries.get(("hsv_hist", 8)), entries.get(("sift_bovw", 256))))
    return paired


def reference_table(paired: list[tuple[str, dict | None, dict | None]]) -> list[str]:
    lines = [
        "| 数据集 | HSV Acc./F1 | SIFT-BoVW Acc./F1 | Δ Acc. | Δ F1 |",
        "|:--------------------|:--------------------------------|:--------------------------------|------------:|------------:|",
    ]
    for name, global_row, local_row in paired:
        differences = [
            f"{100 * (local_row[metric] - global_row[metric]):+.2f}"
            if global_row and local_row else "—"
            for metric in ("accuracy", "macro_f1")
        ]
        lines.append(f"| {name} | {score_cell(global_row)} | {score_cell(local_row)} | {' | '.join(differences)} |")
    return lines


def markdown(rows: list[dict]) -> str:
    lines = [
        "# 全局颜色与局部特征对比", "",
        "主对照采用项目默认配置：HSV 直方图（8 bins）与 SIFT-BoVW（K=256），均使用 SVM。",
        "基于两个数据集各自的官方测试集，配置在查看测试分数前固定。",
        "差值为局部减全局，单位为百分点。", "",
    ]
    lines.extend(reference_table(reference_comparison(rows)))
    if rows[0]["source"] == REPORT_SOURCE:
        lines.extend(["", "来源为报告 2.3 中包 4 的 72 组正式结果。差值按已公布的两位小数计算。"])
    lines.extend([
        "", "## 已有官方测试结果", "",
        "| 数据集 | 特征类型 | 配置 | 分类器 | Accuracy | Macro-F1 |",
        "|---|---|---|---|---:|---:|",
    ])
    lines.extend(
        f"| {DATASETS[row['dataset']][0]} | {'全局' if row['feature'] == 'global' else '局部'}"
        f" | {feature_label(row)} | {CLFS[row['clf']]} | {row['accuracy']:.2%} | {row['macro_f1']:.2%} |"
        for row in rows
    )
    lines.extend(["", "![两个数据集的官方测试准确率对比](compare.png)"])
    return "\n".join(lines) + "\n"


def updated_report(rows: list[dict], figure: Path) -> str:
    source = REPORT.read_text(encoding="utf-8")
    if source.count(REPORT_START) != 1 or source.count(REPORT_END) != 1:
        raise ValueError("报告缺少唯一的 2.4 更新标记")
    before, _, rest = source.partition(REPORT_START)
    _, end, after = rest.partition(REPORT_END)
    if not end:
        raise ValueError("报告 2.4 更新标记的顺序有误")

    fig_path = figure.resolve().relative_to(ROOT).as_posix()
    paired = reference_comparison(rows)
    lines = [REPORT_START, "", *reference_table(paired), ""]
    if rows[0]["source"] == REPORT_SOURCE:
        lines.extend(["结果来自第 2.3 节公布的正式评估表，差值按表中两位小数计算。", ""])
    missing = [name for name, global_row, local_row in paired if not (global_row and local_row)]
    if missing:
        lines.extend([f"{'、'.join(missing)} 的主对照尚未配齐，表中保留缺项。", ""])
    lines.extend([f"![图 2-5 两个数据集的官方测试准确率对比](<{fig_path}>)", "", REPORT_END])
    return before + "\n".join(lines) + after


def plot(rows: list[dict], out: Path) -> None:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import PercentFormatter

    width = 0.24
    colors = ("#2878B5", "#D47726", "#36806B")
    shown_clfs = [clf for clf in CLFS if any(row["clf"] == clf for row in rows)]
    fig = Figure(figsize=(12, 7.5), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(len(DATASETS), 1, sharey=True)
    handles = {}
    for ax, (dataset, (name, _)) in zip(axes, DATASETS.items()):
        present = {(feature_label(row), row["clf"]): row["accuracy"]
                   for row in rows if row["dataset"] == dataset}
        labels = list(dict.fromkeys(label for label, _ in present))
        ax.set_title(name, loc="left", fontweight="bold")
        ax.set_ylabel("Accuracy")
        ax.set_ylim(0, 1)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)
        if not labels:
            ax.text(0.5, 0.5, "No official test results", ha="center", transform=ax.transAxes)
        for index, (clf, label) in enumerate(CLFS.items()):
            bars = [(i + (index - 1) * width, present[(method, clf)])
                    for i, method in enumerate(labels) if (method, clf) in present]
            if bars:
                x, y = zip(*bars)
                handles[clf] = ax.bar(x, y, width, color=colors[index], label=label)
        ax.set_xticks(range(len(labels)), labels, rotation=20, ha="right")
    fig.legend([handles[clf] for clf in shown_clfs], [CLFS[clf] for clf in shown_clfs],
               loc="outside upper center", ncols=len(shown_clfs), frameon=False)
    fig.savefig(out, dpi=180)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics-dir", type=Path, default=METRICS, help="包 4 的指标目录")
    parser.add_argument("--global-experiments-dir", type=Path, default=OUT,
                        help="包含包 2 的 food101/ 和 imagenette/ 实验子目录")
    parser.add_argument("--out-dir", type=Path, default=OUT)
    parser.add_argument("--from-report", action="store_true",
                        help="使用报告 2.3 已公布的包 4 全部 72 组正式测试分数")
    parser.add_argument("--update-report", action="store_true", help="将对照表和图同步到报告 2.4")
    args = parser.parse_args()
    try:
        rows = load_package4_table() if args.from_report else load_all(args.metrics_dir, args.global_experiments_dir)
    except ValueError as exc:
        parser.error(str(exc))
    if not rows:
        parser.exit(1, "暂无官方测试指标。收到包 4 的评估结果后重新运行。\n")

    csv_path = args.out_dir / "compare.csv"
    md_path = args.out_dir / "compare.md"
    figure_path = args.out_dir / "compare.png"
    try:
        report_text = updated_report(rows, figure_path) if args.update_report else None
    except (ValueError, OSError) as exc:
        parser.error(str(exc))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    plot(rows, figure_path)
    with csv_path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    md_path.write_text(markdown(rows), encoding="utf-8")
    if report_text is not None:
        REPORT.write_text(report_text, encoding="utf-8")
        print(f"-> {REPORT} (2.4)")
    for path in (csv_path, md_path, figure_path):
        print(f"-> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
