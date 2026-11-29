#!/usr/bin/env python3
"""包2实验。文件接口调用包4；固定训练内分层验证，禁止按测试成绩选配置。
默认四种 bins=8 × 三分类器，加 RGB/HSV bins=16 × SVM。
包4不可用时仍提取所有特征，并以空指标和失败日志交接。
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path
import numpy as np
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'outputs/experiments'
METHODS = ['rgb_hist', 'hsv_hist', 'color_moments', 'hsv_hist_spatial']
CLFS = ['knn', 'svm', 'logreg']
FIELDS = ['dataset', 'feature', 'method', 'bins', 'dim', 'n_train', 'n_test', 'clf',
          'stage', 'status', 'accuracy', 'macro_f1', 'extraction_seconds',
          'train_seconds', 'predict_seconds', 'reason', 'features']


def run(cmd, log):
    result = subprocess.run([str(x) for x in cmd], cwd=ROOT, capture_output=True, text=True)
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text('$ ' + ' '.join(map(str, cmd)) + '\n' + result.stdout + result.stderr)
    return result.returncode


def save_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--dataset', required=True, choices=['food101', 'imagenette'])
    ap.add_argument('--methods', nargs='+', choices=METHODS, default=METHODS)
    ap.add_argument('--clfs', nargs='+', choices=CLFS, default=CLFS)
    ap.add_argument('--seed', type=int, default=2026)
    ap.add_argument('--validation-size', type=float, default=.2)
    args = ap.parse_args()
    if not 0 < args.validation_size < 1:
        ap.error('validation-size 必须在 0 与 1 之间')
    OUT.mkdir(parents=True, exist_ok=True)
    csv_path = OUT / f'global_{args.dataset}.csv'
    if csv_path.exists():
        ap.error(f'拒绝覆盖已有实验: {csv_path}；请先移至归档目录')
    work = OUT / args.dataset
    work.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((ROOT/'data/manifest.json').read_text())['datasets'][args.dataset]
    labels = [manifest['classes'].index(it['label']) for it in manifest['train']]
    fit, val = train_test_split(np.arange(len(labels)), test_size=args.validation_size,
                                random_state=args.seed, stratify=labels)
    fit, val = np.sort(fit), np.sort(val)
    (work/'validation_split.json').write_text(json.dumps({
        'seed': args.seed, 'validation_size': args.validation_size,
        'fit_indices': fit.tolist(), 'validation_indices': val.tolist(),
        'manifest_sha256': hashlib.sha256((ROOT/'data/manifest.json').read_bytes()).hexdigest()}, indent=1))

    # 实际 CLI 探测，不凭 --help 成功判断实现可用；此探测不产生课程实验数字。
    probe = work/'probe.npz'
    x = np.arange(96, dtype=np.float32).reshape(12, 8)
    np.savez_compressed(probe, X_train=x, y_train=np.arange(12, dtype=np.int32)%2,
                        X_test=x[:4], y_test=np.arange(4, dtype=np.int32)%2,
                        classes=np.array(['probe_a','probe_b']),
                        meta=json.dumps({'dataset':'probe','method':'probe','dim':8,'params':{}}))
    ready = {}
    for clf in args.clfs:
        pred = work/f'probe_{clf}.json'
        rc = run([sys.executable, 'src/classifiers.py', '--features', probe, '--clf', clf,
                  '--out', pred, '--seed', args.seed], work/f'probe_{clf}.log')
        if rc == 0:
            rc = run([sys.executable, 'src/evaluate.py', '--pred', pred,
                      '--out', work/f'probe_{clf}_metrics.json', '--fig', work/f'probe_{clf}.png'],
                     work/f'probe_{clf}_evaluate.log')
        ready[clf] = rc == 0
    rows = []
    for method in args.methods:
        for bins in ([8,16] if method in ('rgb_hist','hsv_hist') else [8]):
            folder = ROOT/'outputs/features' if bins == 8 else ROOT/'outputs/features/bins16'
            feature = folder/f'global_{args.dataset}_{method}.npz'
            tag = f'{method}_bins{bins}'
            if not feature.exists():
                rc = run([sys.executable, 'src/global_features.py', '--dataset', args.dataset,
                          '--method', method, '--bins', bins, '--out', feature], work/f'{tag}_extract.log')
                if rc:
                    raise RuntimeError(f'特征提取失败，见 {work}/{tag}_extract.log')
            with np.load(feature, allow_pickle=False) as z:
                d = {k:z[k] for k in z.files}
            meta = json.loads(str(d['meta']))
            assert meta['dataset'] == args.dataset and meta['method'] == method
            assert meta['params']['bins'] == bins and meta.get('limit') is None
            assert meta['manifest_sha256'] == hashlib.sha256((ROOT/'data/manifest.json').read_bytes()).hexdigest()
            assert np.array_equal(d['y_train'], labels)
            assert np.array_equal(d['classes'], manifest['classes'])
            assert len(d['y_test']) == len(manifest['test'])
            validation = work/f'{tag}_validation.npz'
            vm = dict(meta, method=tag+'_validation')
            np.savez_compressed(validation, X_train=d['X_train'][fit], y_train=d['y_train'][fit],
                                X_test=d['X_train'][val], y_test=d['y_train'][val],
                                classes=d['classes'], meta=json.dumps(vm))
            for clf in (args.clfs if bins == 8 else [c for c in args.clfs if c == 'svm']):
                base = dict(dataset=args.dataset, feature='global', method=method, bins=bins,
                            dim=d['X_train'].shape[1], n_train=len(d['y_train']), n_test=len(d['y_test']),
                            clf=clf, extraction_seconds=meta['extraction_seconds'],
                            train_seconds='', predict_seconds='', features=str(feature.relative_to(ROOT)))
                if not ready[clf]:
                    rows.append(dict(base, stage='validation_and_test', status='blocked_package4',
                                     accuracy='', macro_f1='', reason=f'包4 CLI 探测失败；见 {work.name}/probe_{clf}.log'))
                    save_csv(csv_path, rows)
                    continue
                for stage, path in [('validation', validation), ('test', feature)]:
                    pred = work/f'{tag}_{clf}_{stage}.json'
                    metrics = work/f'{tag}_{clf}_{stage}_metrics.json'
                    rc = run([sys.executable,'src/classifiers.py','--features',path,'--clf',clf,'--out',pred,'--seed',args.seed],
                             work/f'{tag}_{clf}_{stage}_classifier.log')
                    if rc == 0:
                        rc = run([sys.executable,'src/evaluate.py','--pred',pred,'--out',metrics,
                                  '--fig',work/f'{tag}_{clf}_{stage}.png'], work/f'{tag}_{clf}_{stage}_evaluate.log')
                    if rc:
                        raise RuntimeError(f'包4执行失败: {tag}/{clf}/{stage}；保留已完成 CSV')
                    m = json.loads(metrics.read_text())
                    rows.append(dict(base, n_train=len(fit) if stage=='validation' else len(d['y_train']),
                                     n_test=len(val) if stage=='validation' else len(d['y_test']),
                                     stage=stage,status='completed', accuracy=m['accuracy'],
                                     macro_f1=m['macro_f1'],train_seconds=m.get('train_seconds',''),
                                     predict_seconds=m.get('predict_seconds',''),
                                     reason='' if 'train_seconds' in m and 'predict_seconds' in m else '包4未提供独立计时'))
                    save_csv(csv_path,rows)
    # 仅用训练内验证 macro-F1 选择；平分时按配置名固定排序。
    completed = [r for r in rows if r['stage']=='validation' and r['status']=='completed']
    if completed:
        best = sorted(completed, key=lambda r:(-r['macro_f1'],r['method'],r['bins'],r['clf']))[0]
        (work/'selected_by_validation.json').write_text(json.dumps(best,ensure_ascii=False,indent=2))
    print(f'{csv_path}: {len(rows)} rows; package4={ready}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
