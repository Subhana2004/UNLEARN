"""UNLEARN pilot: sequential deletion with fixed and adaptive Newton updates.
Uses synthetic data only. Empirical audit, not certified removal.
"""
import os
for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[key]="1"
import argparse, csv, time
from pathlib import Path
import numpy as np
from scipy.special import expit
from scipy.optimize import minimize
from sklearn.datasets import make_classification
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split

REG=0.005
TOL=1e-5
MAX_STEPS=5

def loss_vec(w,X,y):
    z=X@w
    return np.logaddexp(0,z)-y*z

def objective(w,X,y):
    return loss_vec(w,X,y).mean()+REG/2*(w@w)

def grad(w,X,y):
    return X.T@(expit(X@w)-y)/len(y)+REG*w

def fit(X,y):
    out=minimize(objective,np.zeros(X.shape[1]),args=(X,y),jac=grad,
                 method='L-BFGS-B',options={'gtol':1e-10,'ftol':1e-15,'maxiter':1000})
    if np.linalg.norm(grad(out.x,X,y))>1e-6:
        raise RuntimeError("Reference fit did not converge")
    return out.x

def update(w,X,y):
    p=expit(X@w)
    h=(X.T*(p*(1-p)))@X/len(y)+REG*np.eye(X.shape[1])
    d=np.linalg.solve(h,grad(w,X,y))
    t=1.0
    old=objective(w,X,y)
    while objective(w-t*d,X,y)>old+1e-14 and t>1e-8:
        t*=.5
    return w-t*d

def accuracy(w,X,y):
    return accuracy_score(y,(X@w>=0).astype(int))

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',default='results.csv')
    args=parser.parse_args()
    rows=[]
    for seed in [10,20,30]:
        for scenario in ['random','class_targeted']:
            X,y=make_classification(n_samples=18000,n_features=24,n_informative=12,
                n_redundant=4,class_sep=.8,flip_y=.04,random_state=seed)
            # Fixed public-independent transform: no fitted normalization statistics.
            X=np.column_stack([X, np.ones(len(X))])
            Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.25,stratify=y,random_state=seed)
            rng=np.random.default_rng(seed)
            eligible=np.arange(len(ytr)) if scenario=='random' else np.flatnonzero(ytr==1)
            order=rng.permutation(eligible)
            batch_size=round(.05*len(ytr))
            active=np.ones(len(ytr),bool)
            original=fit(Xtr,ytr)
            fixed=original.copy(); adaptive=original.copy()
            for step in range(1,5):
                active[order[(step-1)*batch_size:step*batch_size]]=False
                xr,yr=Xtr[active],ytr[active]
                xf,yf=Xtr[~active],ytr[~active]
                # Holdout positives only in targeted experiment to avoid obvious label shift.
                audit_x,audit_y=(Xte,yte) if scenario=='random' else (Xte[yte==1],yte[yte==1])
                start=time.perf_counter(); ref=fit(xr,yr); ref_time=time.perf_counter()-start
                start=time.perf_counter(); fixed=update(fixed,xr,yr); fixed_time=time.perf_counter()-start
                start=time.perf_counter(); count=0; fallback=False
                while np.linalg.norm(grad(adaptive,xr,yr))>TOL and count<MAX_STEPS:
                    adaptive=update(adaptive,xr,yr); count+=1
                if np.linalg.norm(grad(adaptive,xr,yr))>TOL:
                    adaptive=fit(xr,yr); fallback=True
                adaptive_time=time.perf_counter()-start
                for name,w,elapsed,steps,fb in [
                    ('no_removal',original,0,0,False),('retrain',ref,ref_time,0,False),
                    ('one_step',fixed,fixed_time,1,False),('adaptive',adaptive,adaptive_time,count,fallback)]:
                    scores=np.r_[-loss_vec(w,xf,yf),-loss_vec(w,audit_x,audit_y)]
                    auc=roc_auc_score(np.r_[np.ones(len(yf)),np.zeros(len(audit_y))],scores)
                    rows.append(dict(seed=seed,scenario=scenario,request=step,
                        deleted_fraction=(~active).mean(),method=name,test_accuracy=accuracy(w,Xte,yte),
                        retained_accuracy=accuracy(w,xr,yr),
                        removed_prediction_mae=np.abs(expit(xf@w)-expit(xf@ref)).mean(),
                        holdout_prediction_mae=np.abs(expit(Xte@w)-expit(Xte@ref)).mean(),
                        removed_vs_holdout_loss_auc=auc,gradient_norm=np.linalg.norm(grad(w,xr,yr)),
                        seconds=elapsed,newton_steps=steps,retrain_fallback=fb))
    with open(args.output,'w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader();writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to {args.output}")
if __name__=='__main__': main()
