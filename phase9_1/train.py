"""Train and compare checkpoint detectors; select using validation only; final test untouched."""
import json, subprocess, sys
from pathlib import Path
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score, confusion_matrix, average_precision_score
ROOT=Path(__file__).resolve().parent.parent
rows=json.loads(Path(sys.argv[1]).read_text() if len(sys.argv)>1 else subprocess.check_output(['node',str(ROOT/'phase9_1/generate.cjs')],text=True))
def subset(s):
    rr=[r for r in rows if r['split']==s]
    return rr,np.array([r['x'] for r in rr]),np.array([r['truth'] for r in rr])
tr,X,y=subset('train'); va,V,v=subset('validation'); te,T,t=subset('test')
assert not ({r['seed'] for r in tr}&{r['seed'] for r in va} or {r['seed'] for r in tr}&{r['seed'] for r in te} or {r['seed'] for r in va}&{r['seed'] for r in te})
def rf():return RandomForestClassifier(n_estimators=40,max_depth=5,min_samples_leaf=4,random_state=42,n_jobs=1)
def tree(est, classifier=False):
    a=est.tree_
    return [[int(a.feature[i]),float(a.threshold[i]),int(a.children_left[i]),int(a.children_right[i])] if a.children_left[i]>=0 else [-1,float(a.value[i,0,1] / a.value[i,0].sum()) if classifier else float(a.value[i,0,0])] for i in range(a.node_count)]
def forest(m):return dict(type='forest',trees=[tree(e,True) for e in m.estimators_])
def logistic(x):
    sc=StandardScaler().fit(x); m=LogisticRegression(max_iter=1000).fit(sc.transform(x),y)
    return dict(type='logistic',center=sc.mean_.tolist(),scale=sc.scale_.tolist(),coef=m.coef_[0].tolist(),bias=float(m.intercept_[0])),lambda z:m.predict_proba(sc.transform(z))[:,1]
def train():
    models={}
    m,p=logistic(X[:,:6]);models['Behaviour-only logistic baseline']=(m,lambda z:p(z[:,:6]))
    m,p2=logistic(X);models['Multimodal logistic']=(m,p2)
    f=rf().fit(X,y);models['Random forest']=(forest(f),lambda z:f.predict_proba(z)[:,1])
    g=GradientBoostingClassifier(n_estimators=50,max_depth=2,min_samples_leaf=5,random_state=42).fit(X,y)
    models['Gradient boosting']=(dict(type='boost',bias=float(g._raw_predict_init(X[:1])[0,0]),rate=g.learning_rate,trees=[tree(e[0]) for e in g.estimators_]),lambda z:g.predict_proba(z)[:,1])
    sc=StandardScaler().fit(X[y==0]); clean=sc.transform(X[y==0]); ae=MLPRegressor(hidden_layer_sizes=(9,4,9),activation='tanh',solver='lbfgs',max_iter=1200,random_state=42).fit(clean,clean)
    models['Benign-only bottleneck autoencoder']=(dict(type='autoencoder',center=sc.mean_.tolist(),scale=sc.scale_.tolist(),weights=[a.tolist() for a in ae.coefs_],biases=[a.tolist() for a in ae.intercepts_]),lambda z:np.mean((sc.transform(z)-ae.predict(sc.transform(z)))**2,axis=1))
    return models
def metrics(y,s,th):
    pred=s>=th; tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return dict(auc=float(roc_auc_score(y,s)),average_precision=float(average_precision_score(y,s)),precision=float(precision_score(y,pred,zero_division=0)),recall=float(recall_score(y,pred,zero_division=0)),f1=float(f1_score(y,pred,zero_division=0)),fpr=float(fp/(fp+tn)),tp=int(tp),fp=int(fp),fn=int(fn),tn=int(tn),threshold=float(th))
models=train(); val={}
for name,(m,predict) in models.items():
    s=predict(V); thresholds=np.unique(s); pred=s[:,None]>=thresholds[None,:]; tp=pred[v==1].sum(axis=0); fp=pred[v==0].sum(axis=0); f1=2*tp/(tp+fp+sum(v)); th=thresholds[np.lexsort((fp,-f1))[0]]
    val[name]=metrics(v,s,th)
selected=max((n for n in models if n!='Behaviour-only logistic baseline'),key=lambda n:(val[n]['auc'],val[n]['f1']))
results={}
for name,(m,predict) in models.items():
    scores=predict(T); th=val[name]['threshold']
    results[name]=dict(validation=val[name],test=metrics(t,scores,th),unseen_fault_recall=float(np.mean(scores[[r['ood'] for r in te]]>=th)),small_accuracy_change_recall=float(np.mean(scores[np.array([r['truth'] and abs(r['accuracy']-next(q['accuracy'] for q in te if q['seed']==r['seed'] and q['kind']=='unchanged'))<=.01 for r in te],dtype=bool)]>=th)))
layer_models=[]; layer_results=[]
for i in range(2):
    ly=np.array([r['layers'][i] for r in tr]); lt=np.array([r['layers'][i] for r in te]); model=rf().fit(X,ly)
    layer_models.append(forest(model)); layer_results.append(metrics(lt,model.predict_proba(T)[:,1],.5))
m,predict=models[selected]; artifact=dict(version='9.1',method=selected,detector=m,layers=layer_models)
out=dict(scope='Synthetic 3-8-1 models; checkpoint reliability benchmark, not proof of authorization.',counts={s:{'examples':len(rr),'base_models':len({r['seed'] for r in rr})} for s,rr in [('train',tr),('validation',va),('test',te)]},selected=selected,selection='Highest validation ROC-AUC among advanced methods; decision thresholds maximize validation F1; no test selection.',models=results,layer_test=layer_results,parity=[dict(x=r['x'],score=float(predict(T)[j])) for j,r in enumerate(te[:8])])
(ROOT/'phase9_1/results.json').write_text(json.dumps(out,indent=2)+'\n')
(ROOT/'demo/integrity-model.js').write_text('/* Generated by phase9_1/train.py; no training data or executable checkpoint content. */\n(function(root){const artifact='+json.dumps(artifact,separators=(',',':'))+';root.IntegrityModel=artifact;if(typeof module!=="undefined")module.exports=artifact;})(typeof globalThis!=="undefined"?globalThis:this);\n')
print(json.dumps({k:{'auc':round(v['test']['auc'],3),'precision':round(v['test']['precision'],3),'recall':round(v['test']['recall'],3),'f1':round(v['test']['f1'],3),'fpr':round(v['test']['fpr'],3),'unseen':round(v['unseen_fault_recall'],3),'val_auc':round(v['validation']['auc'],3)} for k,v in results.items()},indent=2))
print('selected',selected,'counts',out['counts'])
