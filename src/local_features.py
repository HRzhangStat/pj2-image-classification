#!/usr/bin/env python3
"""C：用 SIFT/ORB 和视觉词袋提取局部特征。

单组配置沿用 README 的 local_{dataset}_{method}.npz 路径。
传入多个 K 或 --out-dir 时，保存为 local_{dataset}_{method}_k{K}.npz。

    python src/local_features.py --dataset food101 --method sift_bovw --vocab 256
    python src/local_features.py --dataset imagenette --method orb_bovw --vocab 64 128 256
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import pairwise_distances_argmin
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "data" / "manifest.json"
OUT = ROOT / "outputs" / "features"
METHODS = ("sift_bovw", "orb_bovw")
MAX_SIDE = 320
MAX_KEYPOINTS = 500
BATCH_IMAGES = 32
KMEANS_BATCH_SIZE = 4096
KMEANS_N_INIT = 3
KMEANS_MAX_ITER = 100


def make_detector(method: str):
    """返回 OpenCV 检测器及其原始描述子宽度。"""
    if method == "sift_bovw":
        detector = cv2.SIFT_create(nfeatures=MAX_KEYPOINTS)
    elif method == "orb_bovw":
        detector = cv2.ORB_create(nfeatures=MAX_KEYPOINTS)
    else:
        raise ValueError(f"未知局部特征方法: {method}")
    return detector, detector.descriptorSize()


def extract_descriptors(image_path: Path, detector) -> np.ndarray:
    """解码灰度图，把长边限制在 320 px，并提取最多 500 个描述子。"""
    try:
        gray = cv2.imdecode(np.fromfile(image_path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    except (OSError, cv2.error) as exc:
        raise ValueError(f"无法读取图像: {image_path}") from exc
    if gray is None:
        raise ValueError(f"无法解码图像: {image_path}")

    height, width = gray.shape
    scale = MAX_SIDE / max(height, width)
    if scale < 1:
        size = (max(1, round(width * scale)), max(1, round(height * scale)))
        gray = cv2.resize(gray, size, interpolation=cv2.INTER_AREA)

    keypoints, descriptors = detector.detectAndCompute(gray, None)
    if descriptors is None:
        dtype = np.uint8 if detector.descriptorType() == cv2.CV_8U else np.float32
        return np.empty((0, detector.descriptorSize()), dtype=dtype)
    if len(descriptors) > MAX_KEYPOINTS:
        # OpenCV 可保留截止响应值处并列的关键点。
        responses = [keypoint.response for keypoint in keypoints]
        indices = np.argsort(-np.asarray(responses), kind="stable")[:MAX_KEYPOINTS]
        return descriptors[indices]
    return descriptors


def extract_split(items: list[dict], method: str, workers: int, split: str) -> list[np.ndarray]:
    local = threading.local()

    def initialize():
        local.detector, _ = make_detector(method)

    def extract(item):
        return extract_descriptors(ROOT / item["path"], local.detector)

    descriptors = []
    with ThreadPoolExecutor(max_workers=workers, initializer=initialize) as pool:
        for i, desc in enumerate(pool.map(extract, items), start=1):
            descriptors.append(desc)
            if i % 1000 == 0 or i == len(items):
                print(f"  提取 {split}: {i}/{len(items)}", flush=True)
    return descriptors


def descriptor_vectors(descriptors: np.ndarray) -> np.ndarray:
    # ORB 的 32 字节是 256 个二值分量。按位展开后才能对位计算欧氏距离。
    if descriptors.dtype == np.uint8:
        descriptors = np.unpackbits(descriptors, axis=1)
    return descriptors.astype(np.float32, copy=False)


def sample_training_descriptors(
    train: list[np.ndarray], max_per_image: int, max_total: int, seed: int,
) -> np.ndarray:
    """对训练图逐张无放回抽样，再限制整个词表训练池的大小。"""
    rng = np.random.default_rng(seed)
    sampled = []
    for descriptors in train:
        if len(descriptors) > max_per_image:
            indices = rng.choice(len(descriptors), size=max_per_image, replace=False)
            descriptors = descriptors[indices]
        if len(descriptors):
            sampled.append(descriptors)
    if not sampled:
        raise ValueError("训练图像均无描述子，无法拟合词表")

    pool = np.concatenate(sampled)
    if len(pool) > max_total:
        pool = pool[rng.choice(len(pool), size=max_total, replace=False)]
    return descriptor_vectors(pool)


def build_vocabulary(train_vectors: np.ndarray, vocab_size: int, seed: int) -> np.ndarray:
    if len(train_vectors) < vocab_size:
        raise ValueError(f"训练描述子只有 {len(train_vectors)} 个，小于 K={vocab_size}")
    model = MiniBatchKMeans(
        n_clusters=vocab_size, batch_size=KMEANS_BATCH_SIZE, n_init=KMEANS_N_INIT,
        max_iter=KMEANS_MAX_ITER, random_state=seed,
    )
    return model.fit(train_vectors).cluster_centers_


def encode(descriptors: list[np.ndarray], vocabulary: np.ndarray) -> np.ndarray:
    """将每个描述子投票给最近的视觉词，得到每图的 L1 归一化直方图。"""
    k = len(vocabulary)
    features = np.zeros((len(descriptors), k), dtype=np.float32)
    for start in range(0, len(descriptors), BATCH_IMAGES):
        batch = descriptors[start:start + BATCH_IMAGES]
        counts = np.array([len(desc) for desc in batch])
        if not counts.any():
            continue
        vectors = descriptor_vectors(np.concatenate(batch))
        nearest = pairwise_distances_argmin(vectors, vocabulary, metric="euclidean")
        image_index = np.repeat(np.arange(len(batch)), counts)
        histograms = np.bincount(image_index * k + nearest, minlength=len(batch) * k)
        rows = features[start:start + len(batch)]
        np.divide(histograms.reshape(-1, k), counts[:, None], out=rows, where=counts[:, None] > 0)
    return features


def save_features(path: Path, **arrays) -> None:
    """先写完整临时文件，再替换目标，避免留下半份 NPZ。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    file = temp.open("xb")
    try:
        with file:
            np.savez_compressed(file, **arrays)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def positive_int(value: str) -> int:
    integer = int(value)
    if integer < 1:
        raise argparse.ArgumentTypeError("须为正整数")
    return integer


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, choices=["food101", "imagenette"])
    parser.add_argument("--method", required=True, choices=METHODS)
    parser.add_argument("--vocab", type=positive_int, nargs="+", default=[256], metavar="K")
    parser.add_argument("--max-desc-per-image", type=positive_int, default=50,
                        help="拟合词表时每图最多采样的描述子数")
    parser.add_argument("--max-train-descriptors", type=positive_int, default=100_000,
                        help="拟合词表时训练描述子总数上限")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--workers", type=positive_int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--out", type=Path, help="单个 K 的 NPZ 输出文件")
    output.add_argument("--out-dir", type=Path, help="保存带 K 后缀的 NPZ 的目录")
    args = parser.parse_args()
    if args.out and len(args.vocab) != 1:
        parser.error("--out 仅适用于单个 K")
    if len(set(args.vocab)) != len(args.vocab):
        parser.error("--vocab 中的 K 不能重复")
    if max(args.vocab) > args.max_train_descriptors:
        parser.error("K 不能超过 --max-train-descriptors")
    if not 0 <= args.seed < 2**32:
        parser.error("--seed 须在 [0, 2**32) 内")

    manifest = args.manifest.read_bytes()
    data = json.loads(manifest.decode("utf-8-sig"))["datasets"][args.dataset]
    if not data["train"] or not data["test"]:
        parser.error("manifest 的训练集和测试集均须包含图像")
    classes = np.asarray(data["classes"], dtype=str)
    name_to_idx = {name: i for i, name in enumerate(classes)}
    y_train = np.array([name_to_idx[item["label"]] for item in data["train"]], dtype=np.int32)
    y_test = np.array([name_to_idx[item["label"]] for item in data["test"]], dtype=np.int32)

    cv2.setNumThreads(1)
    _, raw_dim = make_detector(args.method)
    print(f"[{args.dataset}/{args.method}] K={args.vocab}，提取局部描述子", flush=True)
    t0 = time.perf_counter()
    train = extract_split(data["train"], args.method, args.workers, "train")
    train_seconds = time.perf_counter() - t0
    t0 = time.perf_counter()
    train_vectors = sample_training_descriptors(
        train, args.max_desc_per_image, args.max_train_descriptors, args.seed,
    )
    sample_seconds = time.perf_counter() - t0
    if len(train_vectors) < max(args.vocab):
        parser.error(f"训练描述子只有 {len(train_vectors)} 个，无法拟合 K={max(args.vocab)}")
    t0 = time.perf_counter()
    test = extract_split(data["test"], args.method, args.workers, "test")
    test_seconds = time.perf_counter() - t0
    print(f"  描述子: train {train_seconds:.2f}s, test {test_seconds:.2f}s；"
          f"词表拟合使用 {len(train_vectors)} 个训练描述子", flush=True)

    params = {
        "raw_desc_dim": raw_dim, "desc_dim": train_vectors.shape[1],
        "max_keypoints": MAX_KEYPOINTS, "max_side": MAX_SIDE,
        "max_desc_per_image": args.max_desc_per_image,
        "max_train_descriptors": args.max_train_descriptors,
        "seed": args.seed, "workers": args.workers,
        "distance": "euclidean", "normalization": "l1",
        "kmeans_batch_size": KMEANS_BATCH_SIZE, "kmeans_n_init": KMEANS_N_INIT,
        "kmeans_max_iter": KMEANS_MAX_ITER,
    }
    manifest_sha256 = hashlib.sha256(manifest).hexdigest()
    empty_train = sum(len(desc) == 0 for desc in train)
    empty_test = sum(len(desc) == 0 for desc in test)
    stem = f"local_{args.dataset}_{args.method}"
    with threadpool_limits(limits=args.workers):
        for k in args.vocab:
            t0 = time.perf_counter()
            vocabulary = build_vocabulary(train_vectors, k, args.seed)
            vocab_seconds = time.perf_counter() - t0
            t0 = time.perf_counter()
            X_train = encode(train, vocabulary)
            encode_train_seconds = time.perf_counter() - t0
            t0 = time.perf_counter()
            X_test = encode(test, vocabulary)
            encode_test_seconds = time.perf_counter() - t0
            meta = {
                "dataset": args.dataset, "method": args.method, "dim": k,
                "params": {**params, "vocab": k},
                "manifest_sha256": manifest_sha256,
                "n_train": len(train), "n_test": len(test),
                "train_descriptors_used": len(train_vectors),
                "empty_train": empty_train, "empty_test": empty_test,
                "timing": {
                    "extract_train_seconds": train_seconds, "extract_test_seconds": test_seconds,
                    "sample_seconds": sample_seconds, "fit_vocab_seconds": vocab_seconds,
                    "encode_train_seconds": encode_train_seconds,
                    "encode_test_seconds": encode_test_seconds,
                },
            }
            if args.out:
                path = args.out if args.out.suffix == ".npz" else Path(f"{args.out}.npz")
            elif args.out_dir or len(args.vocab) > 1:
                path = (args.out_dir or OUT) / f"{stem}_k{k}.npz"
            else:
                path = OUT / f"{stem}.npz"
            save_features(path, X_train=X_train, y_train=y_train, X_test=X_test, y_test=y_test,
                          classes=classes, meta=json.dumps(meta, ensure_ascii=False))
            print(f"  K={k}: 拟合 {vocab_seconds:.2f}s，"
                  f"编码 {encode_train_seconds + encode_test_seconds:.2f}s -> {path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
