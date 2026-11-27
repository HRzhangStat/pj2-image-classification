#!/usr/bin/env python3
"""C：局部特征 + 词袋（BoVW）。

输入  data/manifest.json
输出  outputs/features/local_{dataset}_{method}.npz

流程:
    1. SIFT / ORB 提取每张图的描述子
    2. 从**训练集**采样描述子，MiniBatchKMeans 聚成 K 个视觉词
    3. 每张图统计视觉词直方图（L1 归一化）

用法:
    python src/local_features.py --dataset food101 --method sift_bovw --vocab 256
    python src/local_features.py --dataset imagenette --method orb_bovw --vocab 128
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "data" / "manifest.json"
OUT = ROOT / "outputs" / "features"
METHODS = ("sift_bovw", "orb_bovw")


def load_manifest(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))["datasets"]


def make_detector(method: str):
    """TODO(C): 返回 (detector, 描述子维度)。

    sift_bovw -> cv2.SIFT_create()
    orb_bovw  -> cv2.ORB_create(nfeatures=500)
    """
    raise NotImplementedError("C 实现：构造 SIFT / ORB")


def extract_descriptors(image_path: Path, detector) -> np.ndarray:
    """TODO(C): 读图（兼容中文路径）→ 灰度 → detectAndCompute → 描述子 (n, D)。"""
    raise NotImplementedError("C 实现：描述子提取")


def build_vocabulary(items: list[dict], detector, vocab_size: int,
                      max_per_image: int, seed: int = 0) -> np.ndarray:
    """TODO(C): 从训练集采样描述子，MiniBatchKMeans 得到 (vocab_size, D) 的词表。

    注意：只用训练集，绝对不能碰测试集。
    """
    raise NotImplementedError("C 实现：词袋训练")


def encode(items: list[dict], detector, vocab: np.ndarray,
           max_per_image: int) -> np.ndarray:
    """TODO(C): 每张图的描述子分配到最近的视觉词，统计直方图并 L1 归一化。"""
    raise NotImplementedError("C 实现：词袋编码")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=["food101", "imagenette"])
    ap.add_argument("--method", required=True, choices=METHODS)
    ap.add_argument("--vocab", type=int, default=256)
    ap.add_argument("--max-desc-per-image", type=int, default=50,
                    help="词袋训练时每张图最多采样多少描述子")
    ap.add_argument("--manifest", type=Path, default=MANIFEST)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    data = load_manifest(args.manifest)[args.dataset]
    classes = data["classes"]
    name_to_idx = {c: i for i, c in enumerate(classes)}

    detector, dim = make_detector(args.method)
    print(f"[{args.dataset}/{args.method}] 训练词袋 K={args.vocab}")
    vocab = build_vocabulary(data["train"], detector, args.vocab,
                             args.max_desc_per_image)

    print("编码训练集")
    X_train = encode(data["train"], detector, vocab, args.max_desc_per_image)
    print("编码测试集")
    X_test = encode(data["test"], detector, vocab, args.max_desc_per_image)

    y_train = np.array([name_to_idx[it["label"]] for it in data["train"]], dtype=np.int32)
    y_test = np.array([name_to_idx[it["label"]] for it in data["test"]], dtype=np.int32)

    out = args.out or (OUT / f"local_{args.dataset}_{args.method}.npz")
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        X_train=X_train, y_train=y_train,
        X_test=X_test, y_test=y_test,
        classes=np.array(classes),
        meta=json.dumps({"dataset": args.dataset, "method": args.method,
                         "dim": int(X_train.shape[1]),
                         "params": {"vocab": args.vocab, "desc_dim": int(dim)}}),
    )
    print(f"-> {out}  dim={X_train.shape[1]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())