"""UNLEARN Phase 3: benchmarking empirical retraining fidelity, not certified privacy."""
import os
for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"): os.environ[k]="1"
import csv, time, argparse
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.datasets import load_digits, load_breast_cancer, load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

REG=.005
TOL=.002
SEEDS=[11,22,33,44,55]
FRACTIONS=[.01,.02,.07,.10]

def loss(w,x,y):
    z=x@w
    return np.logaddexp(0,z)-y*z

def objective(w,x,y): return loss(w,x,y).mean()+REG*(w@w)/2

def grad(w,x,y): return x.T@(expit(x@w)-y)/len(y)+REG*w

def optimize(x,y,start=None):
    w=np.zeros(x.shape[1]) if start is None else start.copy()
    r=minimize(objective,w,args=(x,y),jac=grad,method='L-BFGS-B',
               options={'gtol':1e-11,'ftol':1e-15,'maxiter':1500})
    if np.linalg.norm(grad(r.x,x,y))>1e-6:
        raise RuntimeError(f'Optimization residual too large: {r.message}')
    return r.x

def step(w,x,y):
    p=expit(x@w)
    H=(x.T*(p*(1-p)))@x/len(y)+REG*np.eye(x.shape[1])
    g=grad(w,x,y)
    d=np.linalg.solve(H,g)
    t=1.
    base=objective(w,x,y)
    while objective(w-t*d,x,y)>base+1e-14 and t>1e-8: t*=.5
    return w-t*d

def run_adaptive(w,x,y,xcal):
    # Strong convexity + sigmoid Lipschitz constant yields a deterministic
    # prediction error bound on calibration inputs relative to the exact optimum.
    # This does not provide a DP/certified removal guarantee.
    maxnorm=np.linalg.norm(xcal,axis=1).max()
    threshold=4*REG*TOL/maxnorm
    n=0
    while np.linalg.norm(grad(w,x,y))>threshold and n<5:
        w=step(w,x,y); n+=1
    fallback=np.linalg.norm(grad(w,x,y))>threshold
    if fallback: w=optimize(x,y,w)
    return w,n,bool(fallback)

def data(name):
    if name=='digits_parity':
        d=load_digits(); return d.data,(d.target%2).astype(int)
    if name=='breast_cancer':
        d=load_breast_cancer(); return d.data,d.target.astype(int)
    d=load_wine(); return d.data,(d.target==2).astype(int)

def run():
    rows=[]
    for name in ['digits_parity','breast_cancer','wine_class2']:
      for seed in SEEDS:
        X,Y=data(name)
        Xp,Xrem,yp,yrem=train_test_split(X,Y,train_size=.15,stratify=Y,random_state=seed)
        Xtr,Xte,ytr,yte=train_test_split(Xrem,yrem,test_size=.25,stratify=yrem,random_state=seed+1)
        scaler=StandardScaler().fit(Xp)
        transform=lambda x: np.column_stack([scaler.transform(x),np.ones(len(x))])
        Xp,Xtr,Xte=map(transform,[Xp,Xtr,Xte])
        n=len(ytr)
        orig=optimize(Xtr,ytr)
        for scenario in ['random','high_loss']:
          rng=np.random.default_rng(seed)
          order=rng.permutation(n) if scenario=='random' else np.argsort(-loss(orig,Xtr,ytr),kind='stable')
          active=np.ones(n,bool)
          states={m:orig.copy() for m in ['one_step','warm_start','adaptive']}
          offset=0
          for req,fraction in enumerate(FRACTIONS,1):
            batch=order[offset:offset+max(1,round(n*fraction))];offset+=len(batch)
            active[batch]=False
            xr,yr=Xtr[active],ytr[active]; xf,yf=Xtr[~active],ytr[~active]
            t=time.perf_counter(); ref=optimize(xr,yr); rt=time.perf_counter()-t
            candidates=[('no_removal',orig,0,0,False),('retrain',ref,rt,0,False)]
            for m in states:
                t=time.perf_counter()
                if m=='one_step': w=step(states[m],xr,yr); steps=1;fb=False
                elif m=='warm_start': w=optimize(xr,yr,states[m]);steps=0;fb=False
                else: w,steps,fb=run_adaptive(states[m],xr,yr,Xp)
                elapsed=time.perf_counter()-t;states[m]=w
                candidates.append((m,w,elapsed,steps,fb))
            ref_grad=np.linalg.norm(grad(ref,xr,yr))
            for m,w,elapsed,steps,fb in candidates:
                pf=expit(xf@w); pt=expit(Xte@w)
                gap=np.abs(pf-expit(xf@ref))
                calgap=np.abs(expit(Xp@w)-expit(Xp@ref))
                # Numerical reference residual correction makes this an upper bound
                # relative to the computed reference as well, in exact arithmetic.
                residual=np.linalg.norm(grad(w,xr,yr))
                bound=np.linalg.norm(Xp,axis=1).max()*(residual+ref_grad)/(4*REG)
                row=dict(dataset=name,seed=seed,scenario=scenario,request=req,n_train=n,
                    n_deleted=len(yf),method=m,seconds=elapsed,
                    test_accuracy=np.mean((pt>=.5)==yte),retain_accuracy=np.mean((expit(xr@w)>=.5)==yr),
                    forget_mae=gap.mean(),forget_p95=np.quantile(gap,.95),forget_max=gap.max(),
                    calibration_max=calgap.max(),calibration_bound=bound,
                    gradient_norm=residual,steps=steps,fallback=fb,
                    removed_fraction_over_tolerance=np.mean(gap>TOL))
                # Descriptive score only, not a privacy guarantee; targeted deletion selection biases it.
                scores=np.r_[-loss(w,xf,yf),-loss(w,Xte,yte)]
                row['loss_membership_auc']=roc_auc_score(np.r_[np.ones(len(yf)),np.zeros(len(yte))],scores)
                rows.append(row)
    return rows

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',default='benchmark.csv');a=p.parse_args()
    rows=run()
    with open(a.output,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print(f'Wrote {len(rows)} measurements')
