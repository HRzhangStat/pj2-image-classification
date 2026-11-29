#!/usr/bin/env python3
"""包4回归检查。仅使用临时合成特征；不生成或冒充课程实验结果。"""
from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from classifiers import load_features, make_classifier, standardize
from evaluate import compute_metrics, plot_confusion


class ClassificationChecks(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="pj2-package4-")
        self.addCleanup(self.temp.cleanup)
        self.work = Path(self.temp.name)

    def fixture(self, path=None, **overrides):
        rng = np.random.default_rng(2026)
        y_train = np.repeat(np.arange(3, dtype=np.int32), 12)
        y_test = np.repeat(np.arange(3, dtype=np.int32), 3)
        centers = np.array([-6, 0, 6], dtype=np.float32)
        data = dict(
            X_train=(centers[y_train, None] + rng.normal(0, .02, (36, 4))).astype(np.float32),
            X_test=(centers[y_test, None] + rng.normal(0, .02, (9, 4))).astype(np.float32),
            y_train=y_train, y_test=y_test, classes=np.array(["zeta", "alpha", "mu"]),
            meta=json.dumps({"dataset": "synthetic", "method": "hsv_hist", "dim": 4,
                             "params": {"bins": 8}}),
        )
        data.update(overrides)
        path = path or self.work / "global_synthetic_hsv_hist.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **data)
        return path

    def cli(self, script, *args, ok=True):
        env = dict(os.environ, PYTHONNOUSERSITE="1", MPLBACKEND="Agg",
                   MPLCONFIGDIR=str(self.work / "mplconfig"), OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
        result = subprocess.run([sys.executable, str(ROOT / script), *map(str, args)],
                                cwd=self.work, env=env, capture_output=True, text=True)
        if ok:
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        else:
            self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        return result

    def test_standardization_uses_only_training_and_preserves_inputs(self):
        train = np.array([[0., 7.], [2., 7.]])
        test = np.array([[100., 7.]])
        tr, te = standardize(train, test)
        np.testing.assert_allclose(tr, [[-1, 0], [1, 0]])
        np.testing.assert_allclose(te, [[99, 0]])
        np.testing.assert_array_equal(train, [[0, 7], [2, 7]])
        np.testing.assert_array_equal(test, [[100, 7]])

    def test_load_preserves_feature_and_class_order(self):
        data = load_features(self.fixture())
        self.assertEqual(data["classes"], ["zeta", "alpha", "mu"])
        self.assertEqual(data["X_train"].shape, (36, 4))

    def test_load_rejects_invalid_feature_contract(self):
        cases = [
            {"X_test": np.zeros((9, 3))},
            {"X_train": np.full((36, 4), np.nan)},
            {"y_test": np.array([-1] * 9)},
            {"y_test": np.zeros(9, dtype=float)},
            {"y_test": np.zeros((9, 1), dtype=int)},
            {"y_train": np.zeros(36, dtype=int)},
            {"X_test": np.empty((0, 4)), "y_test": np.array([], dtype=int)},
            {"classes": np.array(["a", "a", "c"])},
            {"meta": json.dumps({"dataset": "x", "method": "y", "dim": 3, "params": {}})},
            {"meta": json.dumps({"dataset": "../../x", "method": "y", "dim": 4, "params": {}})},
            {"meta": np.array(["{}", "{}"])},
        ]
        for overrides in cases:
            with self.subTest(keys=list(overrides)), self.assertRaises(ValueError):
                load_features(self.fixture(**overrides))
        path = self.work / "missing.npz"
        np.savez(path, X_train=np.zeros((4, 2)))
        with self.assertRaises(ValueError):
            load_features(path)

    def test_metrics_match_hand_calculation_and_include_absent_class(self):
        pred = {"classes": ["zeta", "alpha", "missing"], "y_true": [0, 0, 1, 1],
                "y_pred": [0, 1, 1, 1], "accuracy": 0, "confusion": []}
        result = compute_metrics(pred)
        self.assertEqual(result["accuracy"], .75)
        self.assertEqual(result["confusion"], [[1, 1, 0], [0, 2, 0], [0, 0, 0]])
        self.assertAlmostEqual(result["macro_f1"], (2 / 3 + .8) / 3)
        self.assertEqual(result["per_class"]["missing"],
                         {"precision": 0, "recall": 0, "f1": 0, "support": 0})
        self.assertEqual(result["per_class"]["alpha"]["support"], 2)
        self.assertEqual(pred["confusion"], [])

    def test_metrics_reject_invalid_predictions(self):
        for truth, prediction in [([], []), ([0], [0, 1]), ([0, -1], [0, 1]),
                                  ([0, 1], [0, 3]), ([0., 1.], [0, 1]), ([True], [0])]:
            with self.subTest(truth=truth), self.assertRaises(ValueError):
                compute_metrics({"classes": ["a", "b", "c"], "y_true": truth, "y_pred": prediction})

    def test_no_predicted_positive_has_zero_precision(self):
        result = compute_metrics({"classes": ["a", "b"], "y_true": [0, 1], "y_pred": [0, 0]})
        self.assertEqual(result["per_class"]["b"]["precision"], 0)
        self.assertAlmostEqual(result["macro_f1"], 1 / 3)

    def test_plot_normalized_zero_support_row_and_nested_output(self):
        pred = {"classes": ["a", "b", "c"], "y_true": [0, 0, 1], "y_pred": [0, 1, 1]}
        path = self.work / "nested/normalized.png"
        plot_confusion(pred, path, normalize=True)
        self.assertTrue(path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))

    def test_classifier_defaults_and_bad_name(self):
        self.assertEqual(make_classifier("knn").n_neighbors, 5)
        self.assertEqual(make_classifier("svm").C, 10)
        self.assertEqual(make_classifier("logreg").random_state, 2026)
        with self.assertRaises(ValueError):
            make_classifier("invalid")

    def test_all_classifier_and_evaluation_clis(self):
        feature = self.fixture()
        original_hash = hashlib.sha256(feature.read_bytes()).hexdigest()
        for clf in ("knn", "svm", "logreg"):
            with self.subTest(clf=clf):
                pred = self.work / f"{clf}/pred.json"
                metrics = self.work / f"{clf}/metrics.json"
                figure = self.work / f"{clf}/figures/cm.png"
                self.cli("src/classifiers.py", "--features", feature, "--clf", clf, "--out", pred)
                self.cli("src/evaluate.py", "--pred", pred, "--out", metrics, "--fig", figure)
                result = json.loads(metrics.read_text())
                self.assertEqual(result["accuracy"], 1)
                self.assertEqual(result["macro_f1"], 1)
                self.assertEqual(result["confusion"], [[3, 0, 0], [0, 3, 0], [0, 0, 3]])
                self.assertEqual(result["classes"], ["zeta", "alpha", "mu"])
                self.assertEqual(result["features_sha256"], original_hash)
                for key in ("train_seconds", "predict_seconds", "preprocess_seconds"):
                    self.assertGreaterEqual(result[key], 0)
                self.assertGreater(figure.stat().st_size, 1000)
                # 与仓库现有契约独立核对，不修改统筹所有的 tests/。
                sys.path.insert(0, str(ROOT / "tests"))
                from test_contract import check_pred, check_metrics
                self.assertEqual(check_pred(pred), [])
                self.assertEqual(check_metrics(metrics), [])

    def test_missing_test_class_keeps_full_confusion(self):
        feature = self.fixture(X_test=np.full((2, 4), -6, dtype=np.float32),
                               y_test=np.zeros(2, dtype=np.int32))
        pred = self.work / "pred.json"
        self.cli("src/classifiers.py", "--features", feature, "--clf", "svm", "--out", pred)
        result = json.loads(pred.read_text())
        self.assertEqual(result["confusion"], [[2, 0, 0], [0, 0, 0], [0, 0, 0]])

    def test_existing_outputs_and_input_files_are_protected(self):
        feature = self.fixture()
        pred = self.work / "pred.json"
        args = ("--features", feature, "--clf", "svm", "--out", pred)
        self.cli("src/classifiers.py", *args)
        content = pred.read_bytes()
        result = self.cli("src/classifiers.py", *args, ok=False)
        self.assertIn("拒绝覆盖", result.stderr)
        self.assertEqual(content, pred.read_bytes())
        self.cli("src/evaluate.py", "--pred", pred, "--out", pred, ok=False)
        self.assertEqual(content, pred.read_bytes())

    def test_small_training_set_requires_explicit_knn_k(self):
        feature = self.fixture(X_train=np.eye(3, 4, dtype=np.float32),
                               y_train=np.arange(3, dtype=np.int32))
        pred = self.work / "pred.json"
        result = self.cli("src/classifiers.py", "--features", feature, "--clf", "knn", "--out", pred, ok=False)
        self.assertIn("knn-k", result.stderr)
        self.assertFalse(pred.exists())

    def test_comparison_handles_b_bins_variants_without_overwriting(self):
        root = self.work / "features"
        self.fixture(root / "global_synthetic_hsv_hist.npz")
        self.fixture(root / "bins16/global_synthetic_hsv_hist.npz",
                     meta=json.dumps({"dataset": "synthetic", "method": "hsv_hist", "dim": 4,
                                      "params": {"bins": 16}}))
        out = self.work / "comparison"
        self.cli("handoff/package4/run_comparison.py", "--features", root, "--out-dir", out,
                 "--clfs", "svm", "logreg")
        with (out / "experiments/classifiers.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 4)
        self.assertEqual({row["bins"] for row in rows}, {"8", "16"})
        self.assertTrue(all(float(row["accuracy"]) == 1 for row in rows))
        self.assertEqual(len(list((out / "metrics").glob("*.json"))), 4)
        content = (out / "experiments/classifiers.csv").read_bytes()
        self.cli("handoff/package4/run_comparison.py", "--features", root, "--out-dir", out, ok=False)
        self.assertEqual(content, (out / "experiments/classifiers.csv").read_bytes())

    def test_comparison_rejects_inconsistent_dataset_before_training(self):
        first = self.fixture(self.work / "features/global_synthetic_hsv_hist.npz")
        second = self.fixture(self.work / "features/bins16/global_synthetic_hsv_hist.npz",
                              y_train=np.tile(np.arange(3, dtype=np.int32), 12),
                              meta=json.dumps({"dataset": "synthetic", "method": "hsv_hist", "dim": 4,
                                               "params": {"bins": 16}}))
        out = self.work / "comparison"
        result = self.cli("handoff/package4/run_comparison.py", "--features", first, second,
                          "--out-dir", out, ok=False)
        self.assertIn("标签序列不一致", result.stderr)
        self.assertFalse(out.exists())

    def test_append_adds_new_configs_and_preserves_existing_predictions(self):
        first = self.fixture(self.work / "features/global_synthetic_hsv_hist.npz")
        second = self.fixture(self.work / "features/bins16/global_synthetic_hsv_hist.npz",
                              meta=json.dumps({"dataset": "synthetic", "method": "hsv_hist", "dim": 4,
                                               "params": {"bins": 16}}))
        out = self.work / "comparison"
        self.cli("handoff/package4/run_comparison.py", "--features", first, "--out-dir", out, "--clfs", "svm")
        original = (out / "pred/synthetic_hsv_hist_bins8_svm.json").read_bytes()
        self.cli("handoff/package4/run_comparison.py", "--features", second, "--out-dir", out,
                 "--clfs", "svm", "--append")
        with (out / "experiments/classifiers.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 2)
        self.assertEqual(original, (out / "pred/synthetic_hsv_hist_bins8_svm.json").read_bytes())
        self.cli("handoff/package4/run_comparison.py", "--features", second, "--out-dir", out,
                 "--clfs", "svm", "--append", ok=False)
        third = self.fixture(self.work / "features/bins32/global_synthetic_hsv_hist.npz",
                             y_train=np.tile(np.arange(3, dtype=np.int32), 12),
                             meta=json.dumps({"dataset": "synthetic", "method": "hsv_hist", "dim": 4,
                                              "params": {"bins": 32}}))
        result = self.cli("handoff/package4/run_comparison.py", "--features", third, "--out-dir", out,
                          "--clfs", "svm", "--append", ok=False)
        self.assertIn("标签序列不一致", result.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
