"""Compare learned poisoning rankers and baselines on disjoint dataset seeds."""
import sys,json,subprocess
from pathlib import Path
import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score,average_precision_score,confusion_matrix
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'phase9_2'))
from train import export
cases=json.loads(Path(sys.argv[1]).read_text() if len(sys.argv)>1 else subprocess.check_output(['node',str(ROOT/'phase10/generate.cjs')],text=True))
groups={s:[c for c in cases if c['split']==s] for s in ['train','validation','test']}
sets=[{c['seed'] for c in a} for a in groups.values()];assert not (sets[0]&sets[1] or sets[0]&sets[2] or sets[1]&sets[2])
def flat(a):
 return [p for c in a for p in c['features']]
tr,va,te=map(flat,groups.values());X,V,T=[np.array([p['x'] for p in a]) for a in (tr,va,te)];y,v,t=[np.array([p['truth'] for p in a]) for a in (tr,va,te)]
sc=StandardScaler().fit(X);lr=LogisticRegression(max_iter=1000).fit(sc.transform(X),y)
rf=RandomForestClassifier(n_estimators=48,max_depth=8,min_samples_leaf=18,random_state=42,n_jobs=1).fit(X,y)
gb=GradientBoostingClassifier(n_estimators=70,max_depth=2,min_samples_leaf=20,random_state=42).fit(X,y)
models={'Feature-only nearest-neighbor outlier':(None,lambda a,x:np.array([p['outlier'] for p in a])),
'Original influence ranking':(None,lambda a,x:np.array([p['influence'] for p in a])),
'Logistic combination':(dict(type='logistic',center=sc.mean_.tolist(),scale=sc.scale_.tolist(),coef=lr.coef_[0].tolist(),bias=float(lr.intercept_[0])),lambda a,x:lr.predict_proba(sc.transform(x))[:,1]),
'Random forest':(export(rf),lambda a,x:rf.predict_proba(x)[:,1]),
'Gradient boosting':(export(gb),lambda a,x:gb.predict_proba(x)[:,1])}
def threshold(y,s):
 # Exact balanced-accuracy search in O(n log n); ties favor fewer false alarms.
 order=np.argsort(-s,kind='stable');s=s[order];y=y[order];tp=np.cumsum(y);fp=np.cumsum(1-y);last=np.r_[s[1:]!=s[:-1],True];ba=(tp/sum(y)+1-fp/sum(1-y))/2;idx=np.flatnonzero(last);j=idx[np.argmax(ba[idx])];return float(s[j]) if ba[j]>.5 else float(np.nextafter(s.max(),np.inf))
def metrics(y,s,th):
 tn,fp,fn,tp=confusion_matrix(y,s>=th,labels=[0,1]).ravel();return dict(auc=float(roc_auc_score(y,s)),ap=float(average_precision_score(y,s)),precision=float(tp/max(tp+fp,1)),recall=float(tp/max(tp+fn,1)),f1=float(2*tp/max(2*tp+fp+fn,1)),fpr=float(fp/max(fp+tn,1)),tp=int(tp),fp=int(fp),fn=int(fn),tn=int(tn),threshold=th)
val={};res={}
for n,(m,p) in models.items():
 z=p(va,V);val[n]=metrics(v,z,threshold(v,z))
name=max((n for n in models if models[n][0] is not None),key=lambda n:val[n]['ap'])
for n,(m,p) in models.items():
 z=p(te,T);th=val[n]['threshold'];by={};i=0;case_predictions=[]
 for c in groups['test']:
  a=c['features'];j=i+len(a);s=z[i:j];truth=t[i:j];i=j
  # A fixed 15% review budget, independent of hidden poison prevalence.
  budget=max(1,round(.15*len(a)));order=np.argsort(-s,kind='stable')[:budget]
  case_predictions.append(dict(kind=c['kind'],n=len(a),tp=int(sum(truth[order])),fp=int(budget-sum(truth[order])),positives=int(sum(truth)),score=s.tolist(),truth=truth.tolist()))
 for k in sorted({c['kind'] for c in case_predictions}):
  aa=[c for c in case_predictions if c['kind']==k];yy=np.concatenate([c['truth'] for c in aa]);ss=np.concatenate([c['score'] for c in aa]);hit=sum(c['tp'] for c in aa);false=sum(c['fp'] for c in aa);positive=sum(c['positives'] for c in aa)
  by[k]=dict(cases=len(aa),ap=float(average_precision_score(yy,ss)) if positive else None,threshold_recall=float(np.mean(ss[yy==1]>=th)) if positive else None,threshold_fpr=float(np.mean(ss[yy==0]>=th)),budget_precision=hit/max(hit+false,1),budget_recall=hit/positive if positive else None)
 res[n]=dict(validation=val[n],test=metrics(t,z,th),by_scenario=by)
artifact=dict(version='10',method=name,detector=models[name][0],threshold=val[name]['threshold'])
if artifact['detector']['type']=='forest':
 for tree in artifact['detector']['trees']:
  for node in tree:
   if node[0]<0:node[1]=round(node[1],12)
result=dict(scope='Synthetic annotation/measurement corruption, clean-control datasets; scores not proof of malicious intent.',selected=name,counts={s:dict(dataset_seeds=len({c['seed'] for c in a}),scenarios=len(a),records=sum(len(c['features']) for c in a)) for s,a in groups.items()},models=res,parity=[dict(x=p['x'],score=float(z)) for p,z in zip(te[:12],models[name][1](te,T)[:12])])
(ROOT/'phase10/results.json').write_text(json.dumps(result,indent=2)+'\n')
(ROOT/'demo/poison-model.js').write_text('/* Generated using phase10/train.py. */\n(function(root){const artifact='+json.dumps(artifact,separators=(',',':'))+';root.PoisonModel=artifact;if(typeof module!=="undefined")module.exports=artifact;})(typeof globalThis!=="undefined"?globalThis:this);\n')
print(json.dumps({n:dict(val_ap=r['validation']['ap'],test=r['test'],scenarios=r['by_scenario']) for n,r in res.items()},indent=2));print('selected',name,result['counts'])
