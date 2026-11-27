#!/usr/bin/env python3
"""C：局部特征 / 词袋参数对比实验。

输出  outputs/experiments/local_{dataset}.csv
      outputs/experiments/local_{dataset}.md

用法:
    python experiments/exp_local.py --dataset food101
    python experiments/exp_local.py --dataset food101 --vocabs 64 128 256
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable
OUT = ROOT / "outputs" / "experiments"
METHODS = ["sift_bovw", "orb_bovw"]


def run(cmd):
    print("$", " ".join(cmd))
    return subprocess.run(cmd, cwd=ROOT).returncode


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["food101", "imagenette"])
    ap.add_argument("--methods", nargs="*", default=METHODS)
    ap.add_argument("--vocabs", nargs="*", type=int, default=[64, 128, 256])
    ap.add_argument("--clf", default="svm", choices=["knn", "svm", "logreg"])
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for method in args.methods:
        for k in args.vocabs:
            feat = f"outputs/features/local_{args.dataset}_{method}_k{k}.npz"
            if run([PY, "src/local_features.py", "--dataset", args.dataset,
                    "--method", method, "--vocab", str(k), "--out", feat]) != 0:
                continue
            pred = f"outputs/pred/{args.dataset}_{method}_k{k}_{args.clf}.json"
            if run([PY, "src/classifiers.py", "--features", feat,
                    "--clf", args.clf, "--out", pred]) != 0:
                continue
            if run([PY, "src/evaluate.py", "--pred", pred]) != 0:
                continue
            acc = json.loads((ROOT / pred).read_text())["accuracy"]
            rows.append({"dataset": args.dataset, "feature": "local",
                         "method": method, "vocab": k,
                         "clf": args.clf, "accuracy": acc})

    csv_path = OUT / f"local_{args.dataset}.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["dataset", "feature", "method",
                                                "vocab", "clf", "accuracy"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"-> {csv_path}  ({len(rows)} 行)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())