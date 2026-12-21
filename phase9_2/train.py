"""Phase 9.2: train on distinct model seeds; compare on untouched fault families."""
import json, sys, subprocess
from pathlib import Path
import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, confusion_matrix, f1_score
ROOT=Path(__file__).resolve().parents[1]
def forest(seed=42):return RandomForestClassifier(n_estimators=48,max_depth=7,min_samples_leaf=3,random_state=seed,n_jobs=1)
def export(m):
    ts=[]
    models=m.estimators_ if isinstance(m,RandomForestClassifier) else m.estimators_[:,0]
    rf=isinstance(m,RandomForestClassifier)
    for e in models:
        t=e.tree_
        ts.append([[int(t.feature[i]),float(t.threshold[i]),int(t.children_left[i]),int(t.children_right[i])] if t.children_left[i]>=0 else [-1,float(t.value[i,0,1]/t.value[i,0].sum()) if rf else float(t.value[i,0,0])] for i in range(t.node_count)])
    return dict(type='forest',trees=ts) if rf else dict(type='boost',trees=ts,bias=float(m._raw_predict_init(np.zeros((1,m.n_features_in_)))[0,0]),rate=m.learning_rate)
def threshold(y,s):
    th=np.unique(np.r_[s, np.nextafter(s.max(),np.inf)]); pred=s[:,None]>=th[None,:];tp=pred[y==1].sum(axis=0);fp=pred[y==0].sum(axis=0)
    ba=(tp/sum(y)+1-fp/sum(y==0))/2
    return float(th[np.lexsort((fp,-ba))[0]])
def metric(y,s,th):
    tn,fp,fn,tp=confusion_matrix(y,s>=th,labels=[0,1]).ravel()
    return dict(auc=float(roc_auc_score(y,s)),ap=float(average_precision_score(y,s)),precision=float(tp/max(tp+fp,1)),recall=float(tp/max(tp+fn,1)),f1=float(2*tp/max(2*tp+fp+fn,1)),fpr=float(fp/max(fp+tn,1)),tp=int(tp),fp=int(fp),fn=int(fn),tn=int(tn),threshold=float(th))
def train(rows):
    groups={s:[r for r in rows if r['split']==s] for s in ['train','validation','test']}
    sets=[{r['seed'] for r in a} for a in groups.values()];assert not (sets[0]&sets[1] or sets[0]&sets[2] or sets[1]&sets[2])
    tr,va,te=groups.values()
    X,V,T=[np.array([r['x'] for r in a]) for a in (tr,va,te)];y,v,t=[np.array([r['truth'] for r in a]) for a in (tr,va,te)]
    models={'Random forest':forest().fit(X,y),'Gradient boosting':GradientBoostingClassifier(n_estimators=75,max_depth=3,min_samples_leaf=5,random_state=42).fit(X,y)}
    val={};res={}
    for name,m in models.items():
        p=m.predict_proba(V)[:,1];val[name]=metric(v,p,threshold(v,p))
    name=max(val,key=lambda n:val[n]['auc'])
    for n,m in models.items():
        p=m.predict_proba(T)[:,1];th=val[n]['threshold'];res[n]=dict(validation=val[n],test=metric(t,p,th),unseen_recall=float(np.mean(p[[r['ood'] for r in te]]>=th)))
    m=models[name];layer=[];lth=[];lmetrics=[];ls=[]
    for i in range(2):
        a,b,c=[np.array([r['layers'][i] for r in q]) for q in (tr,va,te)];f=forest(100+i).fit(X,a);th=threshold(b,f.predict_proba(V)[:,1]);p=f.predict_proba(T)[:,1]
        layer.append(export(f));lth.append(th);lmetrics.append(metric(c,p,th));ls.append(p)
    p=m.predict_proba(T)[:,1];th=val[name]['threshold'];ood=np.array([r['ood'] for r in te]);old=np.array([r['old'] for r in te]) if 'old' in te[0] else None
    out=dict(counts={s:{'examples':len(a),'models':len({r['seed'] for r in a})} for s,a in groups.items()},selected=name,models=res,layer_metrics=lmetrics,ood_examples=int(sum(ood)),ood_by_family={k:dict(n=int(sum(mask)),recall=float(np.mean(p[mask]>=th))) for k in sorted({r['kind'] for r in te if r['ood']}) if any(mask:=np.array([r['ood'] and r['kind']==k for r in te]))})
    if old is not None:
        oth=json.loads((ROOT/'phase9_1/results.json').read_text())['models']['Random forest']['validation']['threshold']
        out['phase9_1_same_test']=dict(test=metric(t,old,oth),unseen_recall=float(np.mean(old[ood]>=oth)))
    artifact=dict(version='9.2',method=name,detector=export(m),layers=layer,layerThresholds=lth,threshold=th)
    out['parity']=[dict(x=r['x'],score=float(p[j]),layers=[float(q[j]) for q in ls]) for j,r in enumerate(te[:10])]
    return out,artifact,te,np.array(ls).T
if __name__=='__main__':
    rows=json.loads(Path(sys.argv[1]).read_text() if len(sys.argv)>1 else subprocess.check_output(['node',str(ROOT/'phase9_2/generate.cjs')],text=True))
    result,artifact,te,ls=train(rows)
    repair=[]
    for r,sc in zip(te,ls):
        if not r['kind'].startswith('mixed'):continue
        selected=sc>=artifact['layerThresholds'];ref=np.array(r['reference']);dam=np.array(r['weights']);approved=np.array(r['approved']);fixed=np.where(np.repeat(selected,[32,9]),ref,dam)
        keep=np.repeat(np.logical_not(r['layers']),[32,9])
        def predict(w,x):return 1/(1+np.exp(-np.clip(np.tanh(x@w[:24].reshape(8,3).T+w[24:32])@w[32:40]+w[40],-100,100)))
        x=np.array([q['x'] for q in r['probe']]);y=np.array([q['y'] for q in r['probe']])
        repair.append(dict(kind=r['kind'],selected=selected.tolist(),true_layers=r['layers'],exact=bool(np.array_equal(fixed,approved)),retained=bool(np.array_equal(fixed[keep],approved[keep])),before_error=float(np.sqrt(np.mean((dam-approved)**2))),after_error=float(np.sqrt(np.mean((fixed-approved)**2))),rollback_error=float(np.sqrt(np.mean((ref-approved)**2))),before_accuracy=r['accuracy'],after_accuracy=float(np.mean((predict(fixed,x)>=.5)==y)),approved_accuracy=r['approvedAccuracy']))
    rec=dict(cases=len(repair),exact_recoveries=sum(r['exact'] for r in repair),authorized_block_preserved=sum(r['retained'] for r in repair),mean={k:float(np.mean([r[k] for r in repair])) for k in ['before_error','after_error','rollback_error','before_accuracy','after_accuracy','approved_accuracy']},rows=repair)
    (ROOT/'phase9_2/results.json').write_text(json.dumps(result,indent=2)+'\n')
    (ROOT/'phase9_3/results.json').write_text(json.dumps(rec,indent=2)+'\n')
    (ROOT/'demo/integrity-general-model.js').write_text('/* Generated by phase9_2/train.py. */\n(function(root){const artifact='+json.dumps(artifact,separators=(',',':'))+';root.GeneralIntegrityModel=artifact;if(typeof module!=="undefined")module.exports=artifact;})(typeof globalThis!=="undefined"?globalThis:this);\n')
    print(json.dumps({k:v for k,v in result.items() if k!='parity'},indent=2));print('repair', {k:v for k,v in rec.items() if k!='rows'})
