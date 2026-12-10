#!/usr/bin/env python3
"""Paired comparison of OmniAID v2 scores with the frozen active CNN scores."""
import argparse,csv,json
from pathlib import Path
import numpy as np
from sklearn.metrics import accuracy_score,average_precision_score,confusion_matrix,roc_auc_score

SEED=20261207
def load(path):
    with open(path,newline='') as f:return {r['sample_id']:r for r in csv.DictReader(f)}
def score(rows,threshold=.5):
    y=np.array([int(r['label']) for r in rows]);s=np.array([float(r['score_ai']) for r in rows]);p=(s>=threshold).astype(int)
    cm=confusion_matrix(y,p,labels=[0,1]);return {'n':len(y),'auroc':float(roc_auc_score(y,s)),
      'auprc':float(average_precision_score(y,s)),'accuracy_at_0_5':float(accuracy_score(y,p)),
      'fpr_at_0_5':float(cm[0,1]/cm[0].sum()),'confusion_tn_fp_fn_tp':cm.tolist()}
def main():
    p=argparse.ArgumentParser();p.add_argument('--omniaid',default='outputs/omniaid_v2_cifake_trial/omniaid_pretrained_test_predictions.csv')
    p.add_argument('--cnn',default='outputs/cifake_detector_titanxp/test_predictions.csv');p.add_argument('--out',default='outputs/omniaid_v2_cifake_trial')
    p.add_argument('--bootstrap',type=int,default=2000);p.add_argument('--variant',choices=['pretrained','finetuned'],default='pretrained')
    a=p.parse_args();o=load(a.omniaid);c=load(a.cnn);ids=sorted(set(o)&set(c))
    rows=[]
    for i in ids:
        if o[i]['label']!=c[i]['label']:raise SystemExit(f'label mismatch for {i}')
        rows.append({'sample_id':i,'label':o[i]['label'],'score_ai':o[i]['score_ai']})
    if len(ids)!=len(o) or len(ids)!=len(c):raise SystemExit(f'Prediction set mismatch OmniAID={len(o)}, CNN={len(c)}, paired={len(ids)}')
    om={i:{'sample_id':i,'label':o[i]['label'],'score_ai':o[i]['score_ai']} for i in ids}
    cn={i:{'sample_id':i,'label':c[i]['label'],'score_ai':c[i]['score_ai']} for i in ids}
    base=score(list(cn.values()));new=score(list(om.values()));y=np.array([int(om[i]['label']) for i in ids])
    os=np.array([float(om[i]['score_ai']) for i in ids]);cs=np.array([float(cn[i]['score_ai']) for i in ids])
    rng=np.random.default_rng(SEED);diff=[]
    # Paired, stratified bootstrap: retain observed class counts and sample rows
    # independently within class; original-content groups were deduplicated.
    cls=[np.where(y==k)[0] for k in (0,1)]
    for _ in range(a.bootstrap):
        ix=np.concatenate([rng.choice(v,len(v),replace=True) for v in cls]);
        diff.append(roc_auc_score(y[ix],os[ix])-roc_auc_score(y[ix],cs[ix]))
    result={'paired_test_n':len(ids),'threshold':.5,'active_cnn':base,f'omniaid_v2_{a.variant}':new,
      'delta_auroc_omniaid_minus_cnn':new['auroc']-base['auroc'],
      'paired_stratified_bootstrap_95ci_delta_auroc':np.quantile(diff,[.025,.975]).tolist(),
      'bootstrap_replicates':a.bootstrap,'seed':SEED,
      'note':'CIFAKE test only; this is not performance on high-resolution food/customer photos or other generators.'}
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True);(out/'same_test_comparison.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
