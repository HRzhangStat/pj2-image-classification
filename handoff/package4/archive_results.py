#!/usr/bin/env python3
"""打包本轮CSV引用的包4产物，归档回读校验后可清理散落staging；保留组内交付ZIP。"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[2]
AUTHORIZED = "quxiaoye:moegroup/xuluxin/"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output-root", type=Path, default=ROOT / "outputs")
    ap.add_argument("--name", default="package4_results_20261129")
    ap.add_argument("--remote", required=True, help="唯一实验前缀，限授权的 quxiaoye:moegroup/xuluxin/")
    ap.add_argument("--rclone", type=Path, default=Path("/mnt/shared-storage-user/xuluxin/bin/rclone"))
    ap.add_argument("--config", type=Path, default=Path("/mnt/shared-storage-user/xuluxin/.config/rclone/rclone.conf"))
    ap.add_argument("--prune-staging", action="store_true", help="回读校验后仅清理本交付包已收录的 outputs 文件")
    ap.add_argument("--include-features", action="store_true", help="将CSV引用的仓库内NPZ一并交付，以便组内复现")
    args = ap.parse_args()
    if (not args.remote.startswith(AUTHORIZED) or ".." in args.remote.split("/")
            or not args.name or Path(args.name).name != args.name):
        ap.error("归档路径或名称非法")
    out = args.output_root.resolve()
    if not out.is_relative_to(ROOT):
        ap.error("output-root 须在本仓库内，以便保留标准相对路径")
    table = out / "experiments/classifiers.csv"
    with table.open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        ap.error("没有已完成的分类结果")
    files = {table, table.with_suffix(".md")}
    for row in rows:
        metric, figure = Path(row["metrics"]).resolve(), Path(row["figure"]).resolve()
        for path in (metric, figure, out / "pred" / metric.name):
            if not path.is_relative_to(out) or not path.is_file():
                ap.error(f"结果路径越界或缺失: {path}")
            files.add(path)
        if args.include_features:
            feature = Path(row["features"]).resolve()
            if not feature.is_relative_to(out / "features") or not feature.is_file():
                ap.error(f"待归档特征须位于本输出根的features目录: {feature}")
            if sha256(feature) != row["features_sha256"]:
                ap.error(f"特征SHA256与实际实验不一致: {feature}")
            files.add(feature)
    for relative in ("experiments/package4_report.md", "checks/worker_environment.log",
                     "checks/formal_run.log", "checks/formal_resources.json", "checks/real_smoke.log",
                     "checks/project_check.log", "checks/package4_checks.log", "checks/local_worker_environment.log",
                     "checks/local_smoke.log", "checks/local_formal_run.log", "checks/local_resources.json",
                     "checks/c_baseline_comparison.json", "checks/validation_extras.log", "checks/append_check.log"):
        path = out / relative
        if path.is_file():
            files.add(path)
    for relative in ("checks/c_original_function_check.log", "checks/c_solver_diagnostic.json",
                     "checks/c_solver_diagnostic.log", "checks/final_validation.log"):
        path = out / relative
        if path.is_file():
            files.add(path)
    for relative in ("handoff/package4/input_inventory.json", "handoff/package4/报告1.4与1.5.md",
                     "handoff/package4/实验计划与验收.md", "handoff/package4/交接说明.md",
                     "handoff/package4/run_metadata.json", "handoff/package4/c_baseline_verification.json",
                     "handoff/package4/requirements-resolved.txt"):
        path = ROOT / relative
        if path.is_file():
            files.add(path)
    delivery = out / "delivery"
    delivery.mkdir(parents=True, exist_ok=True)
    archive = delivery / f"{args.name}.zip"
    if archive.exists():
        ap.error(f"交付包已存在: {archive}；拒绝覆盖")
    manifest = {str(path.relative_to(ROOT)): {"bytes": path.stat().st_size, "sha256": sha256(path)}
                for path in sorted(files)}
    with ZipFile(archive, "x", compression=ZIP_DEFLATED, compresslevel=6) as bundle:
        for path in sorted(files):
            bundle.write(path, path.relative_to(ROOT))
        bundle.writestr("package4_artifact_manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2))
    with ZipFile(archive) as bundle:
        assert bundle.testzip() is None, "ZIP CRC核验失败"
    digest = sha256(archive)
    checksum = archive.with_suffix(".zip.sha256")
    checksum.write_text(f"{digest}  {archive.name}\n", encoding="utf-8")
    remote = args.remote.rstrip("/") + "/"

    def copy(source, target):
        subprocess.run([str(args.rclone), "copyto", str(source), str(target), "--config", str(args.config),
                        "--immutable", "--retries", "2", "--low-level-retries", "2"], check=True)

    copy(archive, remote + archive.name)
    copy(checksum, remote + checksum.name)
    with tempfile.TemporaryDirectory(prefix="pj2-archive-readback-") as temporary:
        restored = Path(temporary) / archive.name
        copy(remote + archive.name, restored)
        assert sha256(restored) == digest, "远端回读SHA256不匹配，不清理staging"
        with ZipFile(restored) as bundle:
            assert bundle.testzip() is None
            for name, expected in manifest.items():
                value = bundle.read(name)
                assert len(value) == expected["bytes"]
                assert hashlib.sha256(value).hexdigest() == expected["sha256"], name
    receipt = {"remote": remote + archive.name, "sha256": digest, "bytes": archive.stat().st_size,
               "configurations": len(rows), "files": len(files), "readback_verified": True,
               "staging_cleanup_requested": args.prune_staging,
               "delivery_consumer": "用户及组长下载/集成；确认接收后清理本地ZIP", "local_delivery": str(archive)}
    completion = delivery / f"{args.name}.complete.json"
    completion.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    copy(completion, remote + completion.name)
    with tempfile.TemporaryDirectory(prefix="pj2-marker-readback-") as temporary:
        restored = Path(temporary) / completion.name
        copy(remote + completion.name, restored)
        assert json.loads(restored.read_text()) == receipt
    if args.prune_staging:
        for path in sorted(files):
            if path.is_relative_to(out):
                assert sha256(path) == manifest[str(path.relative_to(ROOT))]["sha256"], path
                path.unlink()
    (ROOT / "handoff/package4/archive_receipt.json").write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
