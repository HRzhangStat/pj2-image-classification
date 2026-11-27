#!/usr/bin/env python3
"""组长：一键跑完 数据 → 全局特征 → 分类 → 评估 → 局部特征 → 分类 → 评估。

用法:
    python src/pipeline.py --dataset food101
    python src/pipeline.py --dataset imagenette --clf svm
    python src/pipeline.py --dataset food101 --skip local
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable


def run(cmd: list[str]) -> bool:
    print(f"\n=== {' '.join(cmd)}")
    t0 = time.time()
    code = subprocess.run(cmd, cwd=ROOT).returncode
    print(f"=== {'OK' if code == 0 else f'FAIL({code})'}  {time.time() - t0:.1f}s")
    return code == 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["food101", "imagenette"])
    ap.add_argument("--global-method", default="hsv_hist")
    ap.add_argument("--local-method", default="sift_bovw")
    ap.add_argument("--vocab", type=int, default=256)
    ap.add_argument("--clf", default="svm", choices=["knn", "svm", "logreg"])
    ap.add_argument("--skip", nargs="*", default=[], choices=["data", "global", "local"])
    args = ap.parse_args()

    ds = args.dataset
    steps = []
    if "data" not in args.skip:
        steps.append(["src/data_prep.py"])

    g_feat = f"outputs/features/global_{ds}_{args.global_method}.npz"
    g_pred = f"outputs/pred/{ds}_{args.global_method}_{args.clf}.json"
    l_feat = f"outputs/features/local_{ds}_{args.local_method}.npz"
    l_pred = f"outputs/pred/{ds}_{args.local_method}_{args.clf}.json"

    if "global" not in args.skip:
        steps += [
            ["src/global_features.py", "--dataset", ds, "--method", args.global_method],
            ["src/classifiers.py", "--features", g_feat, "--clf", args.clf],
            ["src/evaluate.py", "--pred", g_pred],
        ]
    if "local" not in args.skip:
        steps += [
            ["src/local_features.py", "--dataset", ds, "--method", args.local_method,
             "--vocab", str(args.vocab)],
            ["src/classifiers.py", "--features", l_feat, "--clf", args.clf],
            ["src/evaluate.py", "--pred", l_pred],
        ]

    for step in steps:
        if not run([PY] + step):
            print(f"\n失败步骤: {' '.join(step)}")
            return 1
    print("\n全部完成")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())