"""Controlled membership-inference audit on entirely synthetic data.
Compare final-only and two-release observers. No real targets or private datasets.
"""
import os
for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):os.environ[key]="1"
import argparse,csv
import numpy as np
from scipy.optimize import minimize
from scipy.linalg import cho_factor,cho_solve
from scipy.special import expit
from sklearn.metrics import roc_auc_score

TOL=.002
N_CAL=30
N_TEST=40
N_PROBE=80
REGIMES={'moderate':(32,.02),'overfit_stress':(128,.001)}
METHODS=['unchanged','scratch','single_newton','fixed_lazy','adaptive_lazy']
OBSERVERS=['final_only','before_after']
FPR_TARGET=.05

def loss(w,x,y):
    z=x@w
    return np.logaddexp(0,z)-y*z

def objective(w,x,y,reg):return loss(w,x,y).mean()+reg*(w@w)/2

def grad(w,x,y,reg):return x.T@(expit(x@w)-y)/len(y)+reg*w

def fit(x,y,reg,w=None):
    if w is None:w=np.zeros(x.shape[1])
    res=minimize(objective,w.copy(),args=(x,y,reg),jac=grad,method='L-BFGS-B',
                 options={'gtol':1e-11,'ftol':1e-15,'maxiter':3000})
    if np.linalg.norm(grad(res.x,x,y,reg))>1e-6:raise RuntimeError('Fit inadequate')
    return res.x

def hessian(w,x,reg):
    p=expit(x@w)
    return cho_factor((x.T*(p*(1-p)))@x/len(x)+reg*np.eye(x.shape[1]),check_finite=False)

def update(w,x,y,reg,xcal,method):
    w=w.copy()
    threshold=4*reg*TOL/np.linalg.norm(xcal,axis=1).max()
    g=grad(w,x,y,reg);residual=np.linalg.norm(g)
    fac=None;refresh=True;age=0
    for step in range(1 if method=='single_newton' else 10):
        if method!='single_newton' and residual<=threshold:break
        if fac is None or refresh:fac=hessian(w,x,reg);age=0
        d=cho_solve(fac,g,check_finite=False)
        a=1.;old=objective(w,x,y,reg)
        while objective(w-a*d,x,y,reg)>old-1e-4*a*(g@d)+1e-14 and a>1e-8:a*=.5
        w-=a*d
        new_g=grad(w,x,y,reg);new_residual=np.linalg.norm(new_g)
        age+=1
        if method=='fixed_lazy':refresh=age>=3
        else:refresh=age>=4 or new_residual>.30*residual or a<.5
        g=new_g;residual=new_residual
    if method!='single_newton' and residual>threshold:w=fit(x,y,reg,w)
    return w

def experiment(regime,seed):
    dims,reg=REGIMES[regime]
    rng=np.random.default_rng(seed)
    # Fixed generative distribution per regime, independent random membership assignments.
    theta=np.zeros(dims);theta[:8]=np.array([1.,-.8,.6,.5,-.5,.4,.3,-.2])
    def generate(n):
        x=rng.normal(size=(n,dims))
        y=rng.binomial(1,expit(x@theta))
        return np.column_stack([x,np.ones(n)]),y
    xb,yb=generate(120);xp,yp=generate(N_PROBE);xc,yc=generate(80);xt,yt=generate(200)
    ids=rng.permutation(N_PROBE)[:N_PROBE//2]
    member=np.zeros(N_PROBE,dtype=bool);member[ids]=True
    original=fit(np.r_[xb,xp[ids]],np.r_[yb,yp[ids]],reg)
    states={m:original.copy() for m in METHODS}
    for deleted in range(10,len(ids)+1,10):
        keep=ids[deleted:]
        x=np.r_[xb,xp[keep]];y=np.r_[yb,yp[keep]]
        states['scratch']=fit(x,y,reg)
        for m in ['single_newton','fixed_lazy','adaptive_lazy']:
            states[m]=update(states[m],x,y,reg,xc,m)
    original_loss=loss(original,xp,yp)
    ref=states['scratch']
    result={}
    for m,w in states.items():
        after=loss(w,xp,yp)
        result[m]={'final_only':-after,'before_after':after-original_loss,
            'accuracy':np.mean((xt@w>=0)==yt),
            'fidelity_max':np.max(np.abs(expit(xp@w)-expit(xp@ref)))}
    return member,result

def metrics(member,score,threshold):
    positive=score>threshold
    return roc_auc_score(member,score),np.mean(positive[member]),np.mean(positive[~member])

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',default='audit.csv');p.add_argument('--summary',default='summary.csv');args=p.parse_args()
    rows=[];summary=[]
    for regime in REGIMES:
        cal=[experiment(regime,seed) for seed in range(100,100+N_CAL)]
        tests=[experiment(regime,seed) for seed in range(1000,1000+N_TEST)]
        for method in METHODS:
            for observer in OBSERVERS:
                negatives=np.concatenate([out[method][observer][~member] for member,out in cal])
                threshold=np.quantile(negatives,1-FPR_TARGET,method='higher')
                metrics_rows=[]
                for run,(member,out) in enumerate(tests):
                    auc,tpr,fpr=metrics(member,out[method][observer],threshold)
                    row=dict(regime=regime,seed=1000+run,method=method,observer=observer,
                        threshold=threshold,auc=auc,tpr=tpr,fpr=fpr,test_accuracy=out[method]['accuracy'],
                        final_probe_max_gap=out[method]['fidelity_max'])
                    rows.append(row);metrics_rows.append([auc,tpr,fpr])
                mat=np.array(metrics_rows)
                boot=np.random.default_rng(882).integers(0,N_TEST,(5000,N_TEST))
                means=mat[boot].mean(1);lo,hi=np.quantile(means,[.025,.975],axis=0)
                summary.append(dict(regime=regime,method=method,observer=observer,
                    auc=mat[:,0].mean(),auc_ci_low=lo[0],auc_ci_high=hi[0],
                    tpr=mat[:,1].mean(),tpr_ci_low=lo[1],tpr_ci_high=hi[1],
                    fpr=mat[:,2].mean(),fpr_ci_low=lo[2],fpr_ci_high=hi[2]))
        print('Completed',regime,flush=True)
    for path,table in [(args.output,rows),(args.summary,summary)]:
        with open(path,'w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(table[0]));writer.writeheader();writer.writerows(table)
    print(f'Wrote {len(rows)} audit rows, {len(summary)} summary rows')
if __name__=='__main__':main()
