"""Real handwritten digits, binary 3 vs 8. Different 64-12-1 architecture.
Synthetic checkpoint faults only; no real compromised model and no intrusion dataset claim."""
from pathlib import Path
import sys,json
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'phase9_2'))
from train import train,metric
ROOT=Path(__file__).resolve().parents[1]
d=load_digits();mask=np.isin(d.target,[3,8]);X=d.data[mask]/16.; y=(d.target[mask]==8).astype(int)
Xdev,Xtest,ydev,ytest=train_test_split(X,y,test_size=.2,random_state=17,stratify=y)
Xfit,Xprobe,yfit,yprobe=train_test_split(Xdev,ydev,test_size=.25,random_state=18,stratify=ydev)
D,H=64,12; cut=D*H+H; total=cut+H+1
def forward(w,x):
    h=np.tanh(x@w[:D*H].reshape(H,D).T+w[D*H:cut]);q=1/(1+np.exp(-np.clip(h@w[cut:cut+H]+w[-1],-100,100)));return h,q
def fit(seed,x,y,start=None,epochs=160):
    r=np.random.default_rng(seed);w=r.normal(0,.08,total) if start is None else start.copy();m=np.zeros(total);v=m.copy()
    for k in range(1,epochs+1):
        h,p=forward(w,x);e=(p-y)/len(y);dh=e[:,None]*w[cut:cut+H]*(1-h*h)
        g=np.r_[(dh.T@x).ravel(),dh.sum(0),h.T@e,e.sum()]+.003*w;m=.9*m+.1*g;v=.999*v+.001*g*g;w-=.014*(m/(1-.9**k))/(np.sqrt(v/(1-.999**k))+1e-8)
    return w
def stats(z):return [np.mean(abs(z)),np.sqrt(np.mean(z*z)),np.max(abs(z)),np.mean(z)]
def block(a,b):return [*stats(b-a),np.mean(b==0),np.mean(a==0),np.mean(abs(b-a))/(np.sqrt(np.mean(a*a))+1e-9)]
def features(a,b):
    h,p=forward(a,Xprobe);j,q=forward(b,Xprobe);delta=q-p
    loss=lambda z:-np.log(np.maximum(1e-9,np.where(yprobe,z,1-z)))
    return [np.mean(abs(delta)),np.sqrt(np.mean(delta*delta)),np.max(abs(delta)),np.mean((p>=.5)!=(q>=.5)),np.mean(delta),np.mean(loss(q)-loss(p)),*stats((np.sort(j,axis=1)-np.sort(h,axis=1)).ravel()),*stats(np.sort(b[:cut])-np.sort(a[:cut])),*stats(np.sort(b[cut:])-np.sort(a[cut:])),*block(a[:cut],b[:cut]),*block(a[cut:],b[cut:])]
def acc(w):return float(np.mean((forward(w,Xtest)[1]>=.5)==ytest))
def damage(w,r,kind,loc,mag):
    w=w.copy();idx=np.arange(0,cut) if loc==0 else np.arange(cut,total) if loc==1 else np.arange(total)
    if kind=='noise':w[idx]+=r.uniform(-mag,mag,len(idx))
    elif kind=='missing':w[idx[r.random(len(idx))<mag]]=0
    elif kind=='scale':w[idx]*=1+mag
    else:
        idx=idx[r.random(len(idx))<.25];w[idx]+=r.uniform(-mag,mag,len(idx))
    return w
rows=[];accuracies=[]
for split,start,count in [('train',8001,20),('validation',9001,8),('test',10001,10)]:
    for seed in range(start,start+count):
        r=np.random.default_rng(seed);ix=r.choice(len(Xfit),len(Xfit),replace=True);a=fit(seed,Xfit[ix],yfit[ix]);b=fit(seed,Xfit,yfit,a,45)
        if split=='test':accuracies.append(acc(a))
        def add(kind,w,tr=0,loc=2,ood=False,approved=None):
            if tr and np.array_equal(w,a if approved is None else approved):return
            rows.append(dict(seed=seed,split=split,kind=kind,truth=tr,layers=[int(tr and loc!=1),int(tr and loc!=0)],ood=ood,x=[float(v) for v in features(a,w)],accuracy=acc(w)))
        add('unchanged',a);add('fine-tune',b);add('fresh retrain',fit(seed+555,Xfit,yfit))
        for k in [10,100]:add('rounding',np.round(a*k)/k)
        order=np.arange(H)[::-1];w=np.r_[a[:D*H].reshape(H,D)[order].ravel(),a[D*H:cut][order],a[cut:cut+H][order],a[-1]];add('equivalent reorder',w)
        for loc in [0,1]:
            approved=a.copy();approved[cut:]=b[cut:] if loc==0 else a[cut:];approved[:cut]=b[:cut] if loc==1 else a[:cut];add('approved partial revision',approved)
            for kind in ['noise','missing']+(['scale','sparse'] if split=='test' else []):
                add('mixed '+kind,damage(approved,r,kind,loc,.2),1,loc,kind in ['scale','sparse'],approved)
        for kind in ['noise','missing']+(['scale','sparse'] if split=='test' else []):
            for loc in [0,1,2]:
                for mag in [.035,.15,.4] if kind!='missing' else [.08,.25]:add(kind,damage(a,r,kind,loc,mag),1,loc,kind in ['scale','sparse'])
result,_,_,_=train(rows)
# Evaluate unchanged synthetic detector on real-data models without refitting or threshold changes.
artifact=json.loads((ROOT/'demo/integrity-general-model.js').read_text().split('const artifact=',1)[1].split(';root.GeneralIntegrityModel=',1)[0])
def infer(m,x):
    def tree(t):
        i=0
        while t[i][0]>=0:
            f,th,l,r=t[i];i=l if np.float32(x[f])<=th else r
        return t[i][1]
    p=[tree(t) for t in m['trees']]
    return float(np.mean(p)) if m['type']=='forest' else float(1/(1+np.exp(-(m['bias']+m['rate']*sum(p)))))
te=[r for r in rows if r['split']=='test'];t=np.array([r['truth'] for r in te]);sc=np.array([infer(artifact['detector'],r['x']) for r in te])
result['synthetic_to_real_transfer']=dict(test=metric(t,sc,artifact['threshold']),unseen_recall=float(np.mean(sc[[r['ood'] for r in te]]>=artifact['threshold'])))
result['dataset']=dict(name='scikit-learn handwritten digits, classes 3 and 8',examples=len(X),train=len(Xfit),probe=len(Xprobe),test=len(Xtest),architecture='64-12-1 tanh',clean_test_accuracy_mean=float(np.mean(accuracies)))
result.pop('parity')
(ROOT/'phase9_4/results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
