#!/usr/bin/env python3
"""B：全局颜色特征的对比实验（不同特征 × 不同分类器）。

输出  outputs/experiments/global_{dataset}.csv
      outputs/experiments/global_{dataset}.md

用法:
    python experiments/exp_global.py --dataset food101
    python experiments/exp_global.py --dataset food101 --methods rgb_hist hsv_hist
"""
from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable
OUT = ROOT / "outputs" / "experiments"
METHODS = ["rgb_hist", "hsv_hist", "color_moments", "hsv_hist_spatial"]
CLFS = ["knn", "svm", "logreg"]


def run(cmd):
    print("$", " ".join(cmd))
    return subprocess.run(cmd, cwd=ROOT).returncode


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["food101", "imagenette"])
    ap.add_argument("--methods", nargs="*", default=METHODS)
    ap.add_argument("--clfs", nargs="*", default=CLFS)
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for method in args.methods:
        feat = f"outputs/features/global_{args.dataset}_{method}.npz"
        if run([PY, "src/global_features.py", "--dataset", args.dataset,
                "--method", method]) != 0:
            continue
        for clf in args.clfs:
            pred = f"outputs/pred/{args.dataset}_{method}_{clf}.json"
            if run([PY, "src/classifiers.py", "--features", feat, "--clf", clf]) != 0:
                continue
            if run([PY, "src/evaluate.py", "--pred", pred]) != 0:
                continue
            import json
            acc = json.loads((ROOT / pred).read_text())["accuracy"]
            rows.append({"dataset": args.dataset, "feature": "global",
                         "method": method, "clf": clf, "accuracy": acc})

    csv_path = OUT / f"global_{args.dataset}.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["dataset", "feature", "method", "clf", "accuracy"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"-> {csv_path}  ({len(rows)} 行)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())