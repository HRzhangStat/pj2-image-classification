"""补充核查最终包2验证、复用测试与真实错图；不改包4。"""
import csv
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import accuracy_score,f1_score,confusion_matrix

ROOT=Path(__file__).resolve().parents[2]
ap=argparse.ArgumentParser(description=__doc__)
ap.add_argument('--out',type=Path,default=ROOT/'outputs/package2_final')
OUT=ap.parse_args().out.resolve()
manifest=json.loads((ROOT/'data/manifest.json').read_text())['datasets']
for ds in ['food101','imagenette']:
    work=OUT/ds
    rows=list(csv.DictReader((OUT/f'global_{ds}.csv').open()))
    assert len(rows)==32
    assert sum(r['stage']=='test' for r in rows)==18
    assert sum(r['stage']=='validation' for r in rows)==14
    v=list(csv.DictReader((work/'validation.csv').open()))
    expected=sorted(v,key=lambda r:(-float(r['macro_f1']),r['method'],r['bins'],r['clf']))[0]
    selected=json.loads((work/'selected_by_validation.json').read_text())
    for key in ['method','bins','clf']:assert str(selected['validation'][key])==expected[key]
    split=json.loads((work/'validation_split.json').read_text())
    fit,val=split['fit_indices'],split['validation_indices']
    assert not set(fit)&set(val) and sorted(fit+val)==list(range(len(manifest[ds]['train'])))
    for p in sorted(work.glob('*_metrics.json')):
        d=json.loads(p.read_text());y=d['y_true'];pred=d['y_pred'];labels=list(range(len(d['classes'])))
        np.testing.assert_allclose(d['accuracy'],accuracy_score(y,pred),atol=1e-12,rtol=0)
        np.testing.assert_allclose(d['macro_f1'],f1_score(y,pred,labels=labels,average='macro',zero_division=0),atol=1e-12,rtol=0)
        np.testing.assert_array_equal(d['confusion'],confusion_matrix(y,pred,labels=labels))
        if p.name!='selected_test_metrics.json':
            assert d['n_train']==len(fit) and d['n_test']==len(val)
            expected_y=[d['classes'].index(manifest[ds]['train'][i]['label']) for i in val]
            np.testing.assert_array_equal(y,expected_y)
            feature=Path(d['features'])
            assert hashlib.sha256(feature.read_bytes()).hexdigest()==d['features_sha256']
        else:
            assert len(y)==len(manifest[ds]['test'])
            np.testing.assert_array_equal(y,[d['classes'].index(it['label']) for it in manifest[ds]['test']])
        for key in ['train_seconds','predict_seconds','preprocess_seconds']:
            assert np.isfinite(d[key]) and d[key]>=0
    test=json.loads((work/'selected_test_metrics.json').read_text())
    examples=json.loads((work/'misclassified_examples.json').read_text());assert len(examples)==6
    for e in examples:
        i=e['test_index'];item=manifest[ds]['test'][i]
        assert e['path']==item['path'] and e['true']==item['label']
        assert e['true']==test['classes'][test['y_true'][i]]
        assert e['predicted']==test['classes'][test['y_pred'][i]] and e['true']!=e['predicted']
        assert hashlib.sha256((ROOT/e['path']).read_bytes()).hexdigest()==e['image_sha256']
    for name in ['selected_test_confusion.png','misclassified_examples.png']:assert (work/name).stat().st_size>1000
    print('PASS',ds,'14 validation + 18 reused test rows, selection, indices, metrics, times, 6 real error images')
print('PASS 28 newly fitted validation configurations; 36 package4 test results reused with provenance')
