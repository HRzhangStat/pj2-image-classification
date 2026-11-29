#!/usr/bin/env python3
"""从已核验预测生成包2结果表、可追溯错图网格和独立报告素材。"""
from pathlib import Path
import csv
import argparse
import json
import hashlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import cv2

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/package2_final'

def read(p):return json.loads(p.read_text())

def main():
    global OUT
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,default=OUT,help='读取的完整接续结果目录')
    args=ap.parse_args();OUT=args.out.resolve()
    manifest=read(ROOT/'data/manifest.json')['datasets']
    text=['## 2.1 颜色特征实验结果','',
          '2026年11月29日完成。正式测试结果来自包4交付包；已独立核验预测、指标、输入SHA256与本地manifest。新增验证实验在本机CPU运行，未重复提取特征。',
          '', '预设选型矩阵为四种8-bin特征×三分类器，加RGB/HSV 16-bin×SVM，每数据集14组。训练内部按种子2026分层留出20%，仅按验证macro-F1选择展示配置，平分依次按方法名、bins、分类器名排序。包4另有16-bin×kNN/逻辑回归结果，表中如实列出，但未加入本轮验证选型。',
          '', '固定参数：StandardScaler仅在相应训练部分拟合；kNN的k=5、欧氏距离、等权；SVM为RBF、C=10、gamma=scale；逻辑回归C=1、lbfgs、max_iter=1000。seed=2026、jobs=1。新验证与对应包4测试的分类器参数、seed、预处理字段逐项一致。']
    all_examples=[]
    for ds in ['food101','imagenette']:
        work=OUT/ds;selection=read(work/'selected_by_validation.json');best=selection['validation'];test=read(work/'selected_test_metrics.json')
        rows=list(csv.DictReader((OUT/f'global_{ds}.csv').open()));tests=[r for r in rows if r['stage']=='test']
        vals=[r for r in rows if r['stage']=='validation']
        text+=['',f'### {ds} 测试结果','', '每格为 Accuracy / Macro-F1（%）。这些是预设固定配置的描述性比较，不按测试分数选“最佳模型”。','',
               '| 特征 | bins | 维度 | kNN | SVM | 逻辑回归 |','|---|---:|---:|---:|---:|---:|']
        configs=sorted({(r['method'],r['bins'],r['dim']) for r in tests})
        for method,bins,dim in configs:
            cells=[]
            for clf in ['knn','svm','logreg']:
                r=next(r for r in tests if r['method']==method and r['bins']==bins and r['clf']==clf)
                cells.append(f"{float(r['accuracy'])*100:.2f} / {float(r['macro_f1'])*100:.2f}")
            text.append(f'| {method} | {bins or "—"} | {dim} | '+ ' | '.join(cells)+' |')
        text+=['',f"验证集选定：**{best['method']}，bins={best['bins'] or '不适用'}，{best['clf']}**。拟合/验证规模为{best['n_train']}/{best['n_test']}；验证Accuracy={best['accuracy']*100:.2f}%，macro-F1={best['macro_f1']*100:.2f}%。该配置用完整官方训练集训练后的测试Accuracy={test['accuracy']*100:.2f}%，macro-F1={test['macro_f1']*100:.2f}%。",'',
               '| 验证配置 | Accuracy (%) | Macro-F1 (%) |','|---|---:|---:|']
        for r in sorted(vals,key=lambda r:-float(r['macro_f1'])):
            text.append(f"| {r['method']} / bins{r['bins'] or 'NA'} / {r['clf']} | {float(r['accuracy'])*100:.2f} | {float(r['macro_f1'])*100:.2f} |")
        text+=['','相同SVM下的bin数比较：']
        for method in ['rgb_hist','hsv_hist']:
            b8=next(r for r in tests if r['method']==method and r['bins']=='8' and r['clf']=='svm')
            b16=next(r for r in tests if r['method']==method and r['bins']=='16' and r['clf']=='svm')
            delta=(float(b16['macro_f1'])-float(b8['macro_f1']))*100
            text.append(f"- {method}：8→16 bins，维度24→48，测试macro-F1变化{delta:+.2f}个百分点。这只是已规定参数对比，不能据测试分数再挑bin数。")
        hsv8=next(r for r in tests if r['method']=='hsv_hist' and r['bins']=='8' and r['clf']=='svm')
        rgb8=next(r for r in tests if r['method']=='rgb_hist' and r['bins']=='8' and r['clf']=='svm')
        spatial8=next(r for r in tests if r['method']=='hsv_hist_spatial' and r['clf']=='svm')
        text += ['',f"固定SVM、bins=8时，HSV相对RGB的测试macro-F1变化为{(float(hsv8['macro_f1'])-float(rgb8['macro_f1']))*100:+.2f}个百分点；空间HSV相对整图HSV为{(float(spatial8['macro_f1'])-float(hsv8['macro_f1']))*100:+.2f}个百分点。观察到粗分块特征在本次数据上提供了更高分数，与其保留粗略位置的设计相符，但不能仅凭这次对比确定提升的因果来源。"]
        cm=np.asarray(test['confusion']);cm=cm.copy();np.fill_diagonal(cm,0)
        pairs=sorted([(int(cm[i,j]),i,j) for i in range(len(cm)) for j in range(len(cm)) if i!=j],key=lambda x:(-x[0],x[1],x[2]))[:3]
        truth=np.array(test['y_true']);pred=np.array(test['y_pred']);examples=[]
        for count,i,j in pairs:
            indices=np.flatnonzero((truth==i)&(pred==j))[:2]
            for index in indices:
                item=manifest[ds]['test'][index]
                assert item['label']==test['classes'][i]
                examples.append(dict(dataset=ds,test_index=int(index),path=item['path'],true=test['classes'][i],predicted=test['classes'][j],pair_count=count,
                                     image_sha256=hashlib.sha256((ROOT/item['path']).read_bytes()).hexdigest()))
        fig,axes=plt.subplots(2,3,figsize=(14,9),layout='constrained')
        for k,(ax,item) in enumerate(zip(axes.ravel(),examples)):
            image=cv2.imdecode(np.fromfile(ROOT/item['path'],dtype=np.uint8),cv2.IMREAD_COLOR)
            assert image is not None
            image=cv2.cvtColor(image,cv2.COLOR_BGR2RGB)
            h,w=image.shape[:2];scale=min(400/w,300/h)
            thumb=cv2.resize(image,(max(1,round(w*scale)),max(1,round(h*scale))))
            canvas=np.full((300,400,3),255,dtype=np.uint8)
            th,tw=thumb.shape[:2];y=(300-th)//2;x=(400-tw)//2
            canvas[y:y+th,x:x+tw]=thumb
            ax.imshow(canvas);ax.axis('off')
            ax.set_title(f"#{k+1} test[{item['test_index']}]\nTrue: {item['true']}\nPred: {item['predicted']}",fontsize=10)
        fig.suptitle(f"{ds}: validation-selected {best['method']} / {best['clf']}\nFirst two manifest examples in each of three largest off-diagonal pairs",fontsize=12)
        fig.savefig(work/'misclassified_examples.png',dpi=150);plt.close(fig)
        (work/'misclassified_examples.json').write_text(json.dumps(examples,ensure_ascii=False,indent=2))
        all_examples+=examples
        text+=['','混淆矩阵行表示真实类别，列表示预测类别，类别顺序来自classes。计数最多的三个误判方向：']
        for count,i,j in pairs:text.append(f"- {test['classes'][i]} → {test['classes'][j]}：{count}张。")
        text+=['',f'![{ds} 验证选定配置的测试混淆矩阵](../../{OUT.relative_to(ROOT).as_posix()}/{ds}/selected_test_confusion.png)',
               '',f'![{ds} 真实误分类图片](../../{OUT.relative_to(ROOT).as_posix()}/{ds}/misclassified_examples.png)',
               '', '错图按三个最大非对角方向各取manifest顺序最前两张，规则固定、共六张；不是人工挑选“最像原因”的图片。逐图路径、测试索引、标签和图像SHA256见misclassified_examples.json。它们是定性示例，不能代表所有错图。']
        # 下述文字来自本次目视检查；复现若图片改变，必须重新观察，禁止套用旧解释。
        observed_indices={'food101':[1008,1013,9,10,1255,1260],
                          'imagenette':[1157,1164,1145,1151,3141,3170]}
        assert [e['test_index'] for e in examples]==observed_indices[ds], '错图已改变，需重新目视检查并更新观察文字'
        observations = {
            'food101': [
                '图1（test[1008]）不仅有红色鱼肉，还有黄色、黑色配菜和白盘；图2（test[1013]）主体偏暗且桌面/餐具占较大面积。这些是实际可见内容。推测：综合色彩统计混合了配菜、背景和光照信息，可能削弱鱼肉主体的识别；不能据此断定它们与提拉米苏具有某种特定相似度。',
                '图3（test[9]）寿司上覆盖大面积浅黄色酱料和褐色食材；图4（test[10]）是大型混合拼盘，前景还有其他海鲜。推测：以整图/四块统计颜色时，模型可能受到酱料、餐盘和其他食材影响；这些图片也说明数据中主体占比与构图并不统一。',
                '图5（test[1255]）华夫饼周围有巧克力、香蕉、橙片和咖啡；图6（test[1260]）仍能明显看到华夫饼格纹，却被判成章鱼烧。推测：颜色特征未显式编码格纹与形状，空间2×2划分也不能代替纹理描述，因此存在这类识别局限。'],
            'imagenette': [
                '图1（test[1157]）是灰褐色链锯形模型/展示物，背景有桌面、电线；图2（test[1164]）有人手持链锯，衣服和门占较大区域。类别标签严格沿用manifest，未因外观异常改标签。推测：颜色分布对链锯的齿形与结构不敏感，背景和人物可能影响判断。',
                '图3（test[1145]）和图4（test[1151]）的链锯都处于树木、绿叶环境，其中图4主体占比更小。推测：粗颜色统计可能混入大量环境信息，但没有特征归因证据证明某一块背景直接造成了tench预测。',
                '图5（test[3141]）中高尔夫球很小，位于木柱底部附近，木柱和草地占据大部分画面；图6（test[3170]）是草地上的多包白色高尔夫球。推测：整图颜色统计难以主动定位小目标，也不能通过圆形和表面纹理确认类别；不能仅由这六张示例概括全部测试集。']}
        text+=['','#### 真实错图观察与可能原因','']
        text += ['- '+item for item in observations[ds]]
    text+=['','### 耗时与局限','',
           'CSV记录特征提取、预处理、训练fit与预测predict耗时。特征提取耗时来自包2此前macOS运行；正式测试分类耗时来自包4的Linux CPU，新增验证耗时来自本机macOS CPU，运行机器与样本数不同，不可混合比较或相加为同一次运行总时长。',
           '', '这是单次固定分层留出验证，没有做交叉验证或显著性检验。验证选择只包含预设14组，无测试集调参；所有正式测试结果已由包4先行固定，本次复用相同输入哈希与参数的完整训练结果。全局直方图丢失形状、纹理、位置与通道关联；空间分块仅保留粗略位置且受构图变化影响；颜色矩把分布压缩为少数统计量。',
           '', '独立检查确认数值与来源，但不把一次准确率差异解释成统计显著优势。真实错图原因仅作观察与推测，不作因果结论。']
    text+=['','### 原始特征提取耗时','', '| 数据集 | 特征 | bins | 维度 | 秒 |','|---|---|---:|---:|---:|']
    extraction=list(csv.DictReader((ROOT/'outputs/experiments/global_extraction.csv').open()))
    for r in extraction:
        text.append(f"| {r['dataset']} | {r['method']} | {r['bins'] if 'hist' in r['method'] else '—'} | {r['dim']} | {float(r['extraction_seconds']):.2f} |")
    source=ROOT/'handoff/package2/方法与实验素材.md';old=source.read_text();prefix=old[:old.index('## 2.1')].rstrip()+'\n'
    prefix=prefix.replace('分类实验是否完成，以包2交接说明和 CSV 的 status 为准。','2026年11月29日已补齐验证选型、已核验测试结果和真实错图分析。')
    source.write_text(prefix+'\n'+'\n'.join(text)+'\n',encoding='utf-8')
    (OUT/'analysis.md').write_text('\n'.join(text)+'\n',encoding='utf-8')
    print('Generated tables and 12 traceable real misclassification examples')

if __name__=='__main__':main()
