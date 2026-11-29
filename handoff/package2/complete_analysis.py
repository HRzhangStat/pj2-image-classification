#!/usr/bin/env python3
"""核验包4交付，补跑包2预设14组/数据集验证，按验证macro-F1选择展示。
只通过CLI调用包4；不修改包4，不覆盖旧实验。测试结果复用已核验交付。
"""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import platform
import time
import numpy as np

ROOT=Path(__file__).resolve().parents[2]

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def write_json(p,d):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')

def verify_metrics(d):
    truth=np.asarray(d['y_true']);pred=np.asarray(d['y_pred']);c=len(d['classes'])
    assert truth.shape==pred.shape==(d['n_test'],)
    assert ((truth>=0)&(truth<c)&(pred>=0)&(pred<c)).all()
    cm=np.zeros((c,c),np.int64);np.add.at(cm,(truth,pred),1)
    np.testing.assert_array_equal(cm,d['confusion'])
    support=cm.sum(1);predicted=cm.sum(0)
    precision=np.divide(cm.diagonal(),predicted,out=np.zeros(c),where=predicted!=0)
    recall=np.divide(cm.diagonal(),support,out=np.zeros(c),where=support!=0)
    f1=np.divide(2*precision*recall,precision+recall,out=np.zeros(c),where=precision+recall!=0)
    np.testing.assert_allclose(d['accuracy'],np.mean(truth==pred),atol=1e-12,rtol=0)
    np.testing.assert_allclose(d['macro_f1'],f1.mean(),atol=1e-12,rtol=0)
    for i,name in enumerate(d['classes']):
        for key,value in [('precision',precision[i]),('recall',recall[i]),('f1',f1[i]),('support',support[i])]:
            np.testing.assert_allclose(d['per_class'][name][key],value,atol=1e-12,rtol=0)
    return cm

def command(parts,log):
    env=dict(os.environ, MPLBACKEND='Agg', MPLCONFIGDIR=str(ROOT/'outputs/.mplconfig'),
             OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONNOUSERSITE='1')
    cmd=[sys.executable,*map(str,parts)]
    result=subprocess.run(cmd,cwd=ROOT,env=env,capture_output=True,text=True)
    log.write_text('$ '+' '.join(cmd)+'\n'+result.stdout+result.stderr)
    if result.returncode:raise RuntimeError(f'命令失败：{log}')

def table_row(d,stage,source):
    meta=d['feature_meta'];p=meta['params']
    return dict(dataset=d['dataset'],method=meta['method'],bins=p['bins'] if 'hist' in meta['method'] else '',
                dim=d['dim'],clf=d['classifier'],stage=stage,n_train=d['n_train'],n_test=d['n_test'],
                accuracy=d['accuracy'],macro_f1=d['macro_f1'],extraction_seconds=meta['extraction_seconds'],
                train_seconds=d['train_seconds'],predict_seconds=d['predict_seconds'],
                preprocess_seconds=d['preprocess_seconds'],source=source)

def save_csv(p,rows):
    with p.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--received',type=Path,default=ROOT/'outputs/package2_received/package4_all72')
    ap.add_argument('--out',type=Path,default=ROOT/'outputs/package2_final')
    args=ap.parse_args();received=args.received;out=args.out
    if out.exists():ap.error(f'拒绝覆盖：{out}')
    out.mkdir(parents=True)
    started=time.perf_counter()
    # 先冻结预设矩阵，后续展示排序只读取验证指标。
    plan={'seed':2026,'validation_fraction':.2,'selection':'validation macro_f1 descending; method,bins,clf ascending ties',
          'bins8_methods':['rgb_hist','hsv_hist','color_moments','hsv_hist_spatial'],
          'bins8_classifiers':['knn','svm','logreg'],'bins16_methods':['rgb_hist','hsv_hist'],
          'bins16_classifier':'svm','test_source':'package4 fixed baseline; no test-based tuning'}
    write_json(out/'plan.json',plan)
    members=json.loads((received/'package4_artifact_manifest.json').read_text())
    for name,entry in members.items():
        p=received/name
        assert p.stat().st_size==entry['bytes'] and digest(p)==entry['sha256'],p
    manifest=json.loads((ROOT/'data/manifest.json').read_text())['datasets']
    local={digest(p):p for p in (ROOT/'outputs/features').rglob('global_*.npz')}
    metrics=[];lookup={}
    for p in sorted((received/'outputs/metrics').glob('*.json')):
        d=json.loads(p.read_text());verify_metrics(d)
        # 72项都核验交付内的原始输入和逐样本预测。
        feature=received/'outputs/features'/str(d['features']).split('/features/')[-1]
        assert feature.exists() and digest(feature)==d['features_sha256']
        with np.load(feature,allow_pickle=False) as z:
            np.testing.assert_array_equal(z['y_test'],d['y_true'])
            assert list(z['classes'])==d['classes']
        pred=json.loads((received/'outputs/pred'/p.name).read_text())
        assert pred['y_pred']==d['y_pred'] and pred['y_true']==d['y_true']
        if d['features_sha256'] not in local:continue
        with np.load(local[d['features_sha256']]) as z:
            np.testing.assert_array_equal(z['y_test'],d['y_true'])
            assert list(z['classes'])==manifest[d['dataset']]['classes']
            np.testing.assert_array_equal(z['y_test'],[d['classes'].index(it['label']) for it in manifest[d['dataset']]['test']])
        row=table_row(d,'test',str(p.relative_to(ROOT)));metrics.append(row)
        lookup[(row['dataset'],row['method'],row['bins'],row['clf'])]=(p,d)
    assert len(metrics)==36
    write_json(out/'archive_verification.json',{'manifest_members_verified':len(members),
                'metrics_independently_verified':72,'matching_global_test_configurations':36,'matching_features':len(local)})
    print('PASS archive, 72 metrics and 12 local feature hashes; 36 global test rows',flush=True)
    for ds in ['food101','imagenette']:
        work=out/ds;work.mkdir();validation=[]
        split=json.loads((ROOT/f'outputs/experiments/{ds}/validation_split.json').read_text())
        fit,val=np.array(split['fit_indices']),np.array(split['validation_indices'])
        assert split['seed']==2026 and split['validation_size']==.2
        assert not set(fit)&set(val) and sorted(np.r_[fit,val])==list(range(len(manifest[ds]['train'])))
        write_json(work/'validation_split.json',split)
        for method in plan['bins8_methods']:
            for bins in ([8,16] if method in plan['bins16_methods'] else [8]):
                folder=ROOT/'outputs/features' if bins==8 else ROOT/'outputs/features/bins16'
                feature=folder/f'global_{ds}_{method}.npz'
                with np.load(feature,allow_pickle=False) as z: f={k:z[k] for k in z.files}
                assert json.loads(str(f['meta']))['manifest_sha256']==digest(ROOT/'data/manifest.json')
                tag=f'{method}_bins{bins}';vf=work/f'{tag}_validation.npz'
                # 保留原method供结果归组；stage与文件路径区分验证和测试。
                np.savez_compressed(vf,X_train=f['X_train'][fit],y_train=f['y_train'][fit],
                                    X_test=f['X_train'][val],y_test=f['y_train'][val],classes=f['classes'],meta=f['meta'])
                for clf in (plan['bins8_classifiers'] if bins==8 else ['svm']):
                    stem=f'{tag}_{clf}';pred=work/f'{stem}_pred.json';mp=work/f'{stem}_metrics.json'
                    command(['src/classifiers.py','--features',vf,'--clf',clf,'--seed','2026','--jobs','1','--out',pred],work/f'{stem}_fit.log')
                    command(['src/evaluate.py','--pred',pred,'--out',mp,'--fig',work/f'{stem}_validation.png'],work/f'{stem}_evaluate.log')
                    d=json.loads(mp.read_text());verify_metrics(d)
                    test=lookup[(ds,method,bins if 'hist' in method else '',clf)][1]
                    assert d['classifier_params']==test['classifier_params']
                    assert d['preprocessing']==test['preprocessing'] and d['seed']==test['seed']==2026
                    row=table_row(d,'validation',str(mp.relative_to(ROOT)));validation.append(row)
                    save_csv(work/'validation.csv',validation)
                    print(ds,stem,'val F1',round(d['macro_f1'],4),flush=True)
        best=sorted(validation,key=lambda r:(-r['macro_f1'],r['method'],str(r['bins']),r['clf']))[0]
        testpath,test=lookup[(ds,best['method'],best['bins'],best['clf'])]
        write_json(work/'selected_by_validation.json',{'validation':best,'test':table_row(test,'test',str(testpath.relative_to(ROOT))),
                   'test_predictions_reused':True,'reason':'same input SHA256, classifier parameters, seed and training-only preprocessing; no new test fit needed'})
        command(['src/evaluate.py','--pred',testpath,'--out',work/'selected_test_metrics.json','--fig',work/'selected_test_confusion.png'],work/'selected_test_evaluate.log')
        rows=[r for r in metrics if r['dataset']==ds]+validation
        save_csv(out/f'global_{ds}.csv',rows)
    write_json(out/'run_environment.json',{'python':sys.version,'platform':platform.platform(),'seed':2026,
               'wall_seconds':time.perf_counter()-started,'classifier_source_sha256':digest(ROOT/'src/classifiers.py'),
               'evaluate_source_sha256':digest(ROOT/'src/evaluate.py')})
    print('DONE',out,flush=True)

if __name__=='__main__':main()
