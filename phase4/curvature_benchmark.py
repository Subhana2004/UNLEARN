"""Phase 4: compare fresh, fixed-lazy and adaptive-lazy Hessian updates.
Hessian caches are local to a deletion request; empirical fidelity only.
"""
import os
for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"): os.environ[key]="1"
import argparse, csv, time
from pathlib import Path
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.special import expit
from scipy.optimize import minimize
from sklearn.datasets import load_digits,load_breast_cancer,load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

REG=.005
TOL=.002
SEEDS=[11,22,33,44,55]
FRACTIONS=[.01,.02,.07,.10]
REPS=3

def loss(w,x,y):
    z=x@w
    return np.logaddexp(0,z)-y*z

def obj(w,x,y): return loss(w,x,y).mean()+REG*(w@w)/2

def grad(w,x,y): return x.T@(expit(x@w)-y)/len(y)+REG*w

def fit(x,y,start=None):
    if start is None: start=np.zeros(x.shape[1])
    r=minimize(obj,start.copy(),args=(x,y),jac=grad,method='L-BFGS-B',
               options={'gtol':1e-11,'ftol':1e-15,'maxiter':2000})
    if np.linalg.norm(grad(r.x,x,y))>1e-6: raise RuntimeError('Reference convergence failed')
    return r.x

def factor(w,x):
    p=expit(x@w)
    H=(x.T*(p*(1-p)))@x/len(x)+REG*np.eye(x.shape[1])
    return cho_factor(H,check_finite=False)

def newton(w,x,y,g,fac):
    d=cho_solve(fac,g,check_finite=False)
    t=1.; base=obj(w,x,y)
    while obj(w-t*d,x,y)>base-1e-4*t*(g@d)+1e-14 and t>1e-8: t*=.5
    return w-t*d,t

def update(w,x,y,xcal,mode):
    w=w.copy()
    threshold=4*REG*TOL/np.linalg.norm(xcal,axis=1).max()
    g=grad(w,x,y); residual=np.linalg.norm(g)
    steps=builds=age=0
    fac=None; refresh=True
    while residual>threshold and steps<10:
        if mode=='fresh' or fac is None or refresh:
            fac=factor(w,x);builds+=1;age=0
        w,t=newton(w,x,y,g,fac)
        next_g=grad(w,x,y); new_residual=np.linalg.norm(next_g)
        age+=1;steps+=1
        if mode=='fixed_lazy': refresh=age>=3
        elif mode=='adaptive_lazy': refresh=age>=4 or new_residual>0.30*residual or t<0.5
        else: refresh=True
        g=next_g;residual=new_residual
    fallback=residual>threshold
    if fallback:w=fit(x,y,w)
    return w,steps,builds,bool(fallback)

def get_data(name):
    if name.startswith('digits'):
        d=load_digits();x=d.data; y=(d.target%2).astype(int)
        if name=='digits_expanded':
            # Fixed index pairs, chosen independently of labels and data; 64+192 features.
            rng=np.random.default_rng(938)
            pairs=np.array([(i,j) for i in range(64) for j in range(i,64)])
            pairs=pairs[rng.choice(len(pairs),192,replace=False)]
            x=np.column_stack([x,x[:,pairs[:,0]]*x[:,pairs[:,1]]])
        return x,y
    if name=='breast_cancer': d=load_breast_cancer();return d.data,d.target.astype(int)
    d=load_wine();return d.data,(d.target==2).astype(int)

def run():
  rows=[]
  for dataset in ['digits_parity','breast_cancer','wine_class2','digits_expanded']:
    for seed in SEEDS:
      x,y=get_data(dataset)
      xc,xr,yc,yr=train_test_split(x,y,train_size=.15,stratify=y,random_state=seed)
      xt,xh,yt,yh=train_test_split(xr,yr,test_size=.25,stratify=yr,random_state=seed+1)
      scaler=StandardScaler().fit(xc)
      transform=lambda z:np.column_stack([scaler.transform(z),np.ones(len(z))])
      xc,xt,xh=map(transform,[xc,xt,xh])
      n=len(yt);original=fit(xt,yt)
      for scenario in ['random','high_loss']:
        rng=np.random.default_rng(seed)
        order=rng.permutation(n) if scenario=='random' else np.argsort(-loss(original,xt,yt),kind='stable')
        active=np.ones(n,bool);offset=0
        methods=['fresh','fixed_lazy','adaptive_lazy','warm_start','retrain']
        states={m:original.copy() for m in methods}
        for request,fraction in enumerate(FRACTIONS,1):
          batch=order[offset:offset+max(1,round(n*fraction))];offset+=len(batch);active[batch]=False
          xr,yr=xt[active],yt[active];xf=xt[~active]
          results={m:[] for m in methods}
          elapsed={m:[] for m in methods}
          # Round-robin randomized method timing; all repeats start from same state.
          for repeat in range(REPS):
            for m in rng.permutation(methods):
              t=time.perf_counter()
              if m=='retrain': out=(fit(xr,yr),0,0,False)
              elif m=='warm_start':out=(fit(xr,yr,states[m]),0,0,False)
              else:out=update(states[m],xr,yr,xc,m)
              elapsed[m].append(time.perf_counter()-t);results[m].append(out)
          ref=results['retrain'][0][0]; ref_res=np.linalg.norm(grad(ref,xr,yr))
          for m in methods:
            w,steps,builds,fallback=results[m][0]
            assert all(np.allclose(w,r[0],rtol=1e-10,atol=1e-12) for r in results[m])
            states[m]=w
            gap=np.abs(expit(xf@w)-expit(xf@ref))
            cal_gap=np.abs(expit(xc@w)-expit(xc@ref))
            residual=np.linalg.norm(grad(w,xr,yr))
            cal_bound=np.linalg.norm(xc,axis=1).max()*(residual+ref_res)/(4*REG)
            rows.append(dict(dataset=dataset,seed=seed,scenario=scenario,request=request,method=m,
              n_train=n,features=xt.shape[1],n_deleted=len(xf),seconds_median=np.median(elapsed[m]),
              hessian_builds=builds,steps=steps,fallback=fallback,test_accuracy=np.mean((xh@w>=0)==yh),
              forget_mae=gap.mean(),forget_max=gap.max(),forget_over_tol=np.mean(gap>TOL),
              calibration_max=cal_gap.max(),calibration_bound=cal_bound,gradient_norm=residual))
      print(dataset,seed,flush=True)
  return rows

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',default='curvature.csv');a=p.parse_args()
    rows=run()
    with open(a.output,'w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
    print('Wrote',len(rows),'rows')
