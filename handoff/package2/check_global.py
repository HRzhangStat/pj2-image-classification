"""包2独立检查，不修改统筹拥有的 tests/。"""
import importlib.util
import json
from pathlib import Path
import tempfile
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('global_features', ROOT/'src/global_features.py')
g = importlib.util.module_from_spec(spec)
spec.loader.exec_module(g)


def check_synthetic():
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp)/'中文 图.png'
        red = np.zeros((5, 7, 3), np.uint8)
        red[:,:,2] = 255
        assert cv2.imwrite(str(p), red)
        expected = np.zeros(24, np.float32)
        expected[[7,8,16]] = 1/3
        np.testing.assert_allclose(g.extract_feature(p,'rgb_hist',8), expected)
        hsv = np.zeros(24, np.float32)
        hsv[[0,15,23]] = 1/3
        np.testing.assert_allclose(g.extract_feature(p,'hsv_hist',8), hsv)
        np.testing.assert_allclose(g.extract_feature(p,'color_moments',8), [1,0,0,0,0,0,0,0,0])
        # 奇数高宽四块颜色不同；覆盖全部像素，固定块顺序和等权。
        image = red.copy()
        image[:2,3:] = [0,255,0]
        image[2:,:3] = [255,0,0]
        image[2:,3:] = [255,255,255]
        cv2.imwrite(str(p),image)
        feature = g.extract_feature(p,'hsv_hist_spatial',8)
        for k, (y0,y1,x0,x1) in enumerate([(0,2,0,3),(0,2,3,7),(2,5,0,3),(2,5,3,7)]):
            q = Path(tmp)/f'{k}.png'
            cv2.imwrite(str(q),image[y0:y1,x0:x1])
            np.testing.assert_allclose(feature[k*24:(k+1)*24],g.extract_feature(q,'hsv_hist',8)/4)
        # 已知非零偏度分布：红通道 3 个0与1个255。
        image = np.zeros((2,2,3),np.uint8)
        image[0,0,2]=255
        cv2.imwrite(str(p),image)
        m=g.extract_feature(p,'color_moments',8)
        np.testing.assert_allclose(m[:3],[.25,np.sqrt(3)/4,2/np.sqrt(3)],rtol=1e-6)
        # 与独立 NumPy histogram 计数对照，包含 H=179 和 RGB=255 边界。
        rng=np.random.default_rng(2026)
        image=rng.integers(0,256,size=(11,13,3),dtype=np.uint8)
        image[0,0]=[255,255,255]
        cv2.imwrite(str(p),image)
        for method,code,ranges in [('rgb_hist',cv2.COLOR_BGR2RGB,[256]*3),
                                    ('hsv_hist',cv2.COLOR_BGR2HSV,[180,256,256])]:
            converted=cv2.cvtColor(image,code)
            for bins in [8,16]:
                ref=np.concatenate([np.histogram(converted[:,:,c],bins=bins,range=(0,upper))[0]
                                    for c,upper in enumerate(ranges)]).astype(np.float32)
                ref/=ref.sum()
                np.testing.assert_allclose(g.extract_feature(p,method,bins),ref,rtol=1e-6)
        for bad in [Path(tmp)/'missing.png',Path(tmp)/'bad.png']:
            if bad.name=='bad.png': bad.write_bytes(b'broken')
            try: g.extract_feature(bad,'rgb_hist',8)
            except ValueError as e: assert str(bad) in str(e)
            else: raise AssertionError('读图失败必须报错')
        for method,bins in [('unknown',8),('rgb_hist',0),('hsv_hist',-1)]:
            try: g.extract_feature(p,method,bins)
            except ValueError: pass
            else: raise AssertionError('无效配置必须报错')
        tiny=Path(tmp)/'tiny.png'
        cv2.imwrite(str(tiny),np.zeros((1,3,3),np.uint8))
        try: g.extract_feature(tiny,'hsv_hist_spatial',8)
        except ValueError as e: assert str(tiny) in str(e)
        else: raise AssertionError('过小图片必须明确拒绝')
        for method in g.METHODS:
            for bins in [8,16]:
                v=g.extract_feature(p,method,bins)
                assert v.dtype==np.float32 and np.isfinite(v).all()
                assert len(v)==(9 if method=='color_moments' else 12*bins if method=='hsv_hist_spatial' else 3*bins)
                if method!='color_moments': np.testing.assert_allclose(v.sum(),1,rtol=1e-6)
    print('PASS synthetic: RGB/BGR, HSV, moments/skew, odd spatial, errors, dimensions')


def check_real():
    manifest=json.loads((ROOT/'data/manifest.json').read_text())['datasets']
    count=0
    for path in sorted((ROOT/'outputs/features').rglob('global_*.npz')):
        with np.load(path,allow_pickle=False) as z:
            m=json.loads(str(z['meta'])); d=manifest[m['dataset']]
            assert z['meta'].shape==() and list(z['classes'])==d['classes']
            for split in ['train','test']:
                X,y=z['X_'+split],z['y_'+split]
                assert X.dtype==np.float32 and y.dtype==np.int32
                assert X.shape==(len(d[split]),m['dim']) and y.shape==(len(d[split]),)
                assert np.isfinite(X).all()
                np.testing.assert_array_equal(y,[d['classes'].index(it['label']) for it in d[split]])
                if m['method']!='color_moments':
                    assert (X>=0).all()
                    np.testing.assert_allclose(X.sum(axis=1),1,rtol=1e-6,atol=1e-6)
                # 同一提取函数可复现训练/测试首中末样本，未改变规则或顺序。
                for i in [0,len(y)//2,len(y)-1]:
                    np.testing.assert_array_equal(X[i],g.extract_feature(ROOT/d[split][i]['path'],m['method'],m['params']['bins']))
        print('PASS',path.relative_to(ROOT))
        count+=1
    assert count==12, f'预期12份完整特征，实际{count}'
    print('PASS all 12 full feature archives')

def check_validation():
    import csv
    manifest=json.loads((ROOT/'data/manifest.json').read_text())['datasets']
    for ds,d in manifest.items():
        work=ROOT/'outputs/experiments'/ds
        split=json.loads((work/'validation_split.json').read_text())
        fit,val=split['fit_indices'],split['validation_indices']
        assert not set(fit)&set(val)
        assert sorted(fit+val)==list(range(len(d['train'])))
        for indices in [fit,val]:
            assert set(d['train'][i]['label'] for i in indices)==set(d['classes'])
        paths=list(work.glob('*_validation.npz'))
        assert len(paths)==6
        for path in paths:
            method,bins=path.name.removesuffix('_validation.npz').split('_bins')
            folder=ROOT/'outputs/features' if bins=='8' else ROOT/'outputs/features/bins16'
            with np.load(path) as z,np.load(folder/f'global_{ds}_{method}.npz') as f:
                for k in ['X','y']:
                    np.testing.assert_array_equal(z[k+'_train'],f[k+'_train'][fit])
                    np.testing.assert_array_equal(z[k+'_test'],f[k+'_train'][val])
        rows=list(csv.DictReader((ROOT/f'outputs/experiments/global_{ds}.csv').open()))
        assert len(rows)==14
        assert all(r['status']=='blocked_package4' and r['accuracy']=='' and r['macro_f1']=='' for r in rows)
        print('PASS training-only stratified validation and explicitly blocked CSV:',ds,len(fit),len(val))


if __name__=='__main__':
    check_synthetic()
    if (ROOT/'outputs/features').exists() and list((ROOT/'outputs/features').rglob('global_*.npz')):
        check_real()
        check_validation()
