"""Controlled, offline membership-inference benchmark; no external targets or private data."""
import os
for var in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[var]='1'
import argparse, json, sys
from pathlib import Path
import numpy as np
from scipy.special import expit
from sklearn.datasets import load_digits
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/('phase5' if (ROOT/'phase5/privacy_audit.py').exists() else 'unlearn_phase5')))
from privacy_audit import fit, update, loss

SPLITS={'train':range(13000,13024),'validation':range(14000,14012),
        'calibration':range(15000,15016),'test':range(16000,16030)}
REGIMES={'moderate':(32,.02),'overfit_stress':(128,.001),'digits_parity':(64,.01)}
CONDITIONS=('original','unlearned_final','retrained_final','unlearned_history','retrained_history')
N_PAIRS=32

def digits_partitions():
    d=load_digits(); x=d.data/16.; y=d.target%2
    rng=np.random.default_rng(13); out={k:[] for k in SPLITS}
    for c in (0,1):
        ids=rng.permutation(np.flatnonzero(y==c)); cuts=(int(.45*len(ids)),int(.65*len(ids)),int(.80*len(ids)))
        for k,group in zip(out,np.split(ids,cuts)):out[k].extend(group.tolist())
    assert len(set(sum(out.values(),[])))==len(y)
    return {k:(x[v],y[v]) for k,v in out.items()}

def design(y,rng):
    """Disjoint, label-matched randomized probe assignments and background sets."""
    pairs=[]
    for label in (0,1):
        ids=rng.permutation(np.flatnonzero(y==label))[:N_PAIRS]
        if len(ids)!=N_PAIRS:raise ValueError('Insufficient same-label probes')
        pairs.extend(ids.reshape(-1,2).tolist())
    pairs=np.array(pairs); flips=rng.integers(0,2,N_PAIRS)
    deleted=pairs[np.arange(N_PAIRS),flips]; never=pairs[np.arange(N_PAIRS),1-flips]
    rest=rng.permutation(np.setdiff1d(np.arange(len(y)),pairs.ravel()))
    if len(rest)<180:raise ValueError('Insufficient disjoint background, bound and utility records')
    return deleted,never,rest[:80],rest[80:120],rest[120:180]

def scenario(regime,seed,pool=None):
    dims,reg=REGIMES[regime]; rng=np.random.default_rng(seed)
    if pool is None:
        theta=np.zeros(dims);theta[:8]=[1,-.8,.6,.5,-.5,.4,.3,-.2]
        x=rng.normal(size=(600,dims)); y=rng.binomial(1,expit(x@theta))
    else:x,y=pool
    # Each pair contains two same-label records. A fair coin decides which was trained.
    deleted,never,base,bound,utility=design(y,rng)
    if len(np.unique(y[base]))!=2:raise ValueError('Background lacks both classes')
    if pool is not None:
        mean=x[base].mean(0);scale=x[base].std(0);scale[scale<1e-8]=1
        x=(x-mean)/scale
    x=np.column_stack([x,np.ones(len(x))]); probe=np.r_[deleted,never]; member=np.r_[np.ones(N_PAIRS,dtype=int),np.zeros(N_PAIRS,dtype=int)]
    ids=np.r_[base,deleted]; original=fit(x[ids],y[ids],reg); adaptive=original.copy()
    for n in (8,16,24,32):
        retained=np.r_[base,deleted[n:]]
        adaptive=update(adaptive,x[retained],y[retained],reg,x[bound],'adaptive_lazy')
    retrained=fit(x[base],y[base],reg)
    def features(w):
        q=expit(x[probe]@w); l=loss(w,x[probe],y[probe]); margin=(2*y[probe]-1)*(x[probe]@w)
        return np.column_stack([l,q,np.abs(q-.5),margin,y[probe]])
    before=features(original); after=features(adaptive); scratch=features(retrained)
    def history(f):return np.column_stack([before,f,f[:,:4]-before[:,:4],np.abs(f[:,:4]-before[:,:4])])
    f={'original':before,'unlearned_final':after,'retrained_final':scratch,'unlearned_history':history(after),'retrained_history':history(scratch)}
    baselines={k:(v[:,5]-v[:,0] if k.endswith('history') else -v[:,0]) for k,v in f.items()}
    return {'seed':seed,'features':f,'baseline':baselines,'member':member,
            'gap':float(np.max(np.abs(expit(x[probe]@adaptive)-expit(x[probe]@retrained)))),
            'accuracy':{k:float(np.mean((x[utility]@w>=0)==y[utility])) for k,w in [('original',original),('unlearned',adaptive),('retrained',retrained)]}}

def concat(runs,condition):return np.concatenate([r['features'][condition] for r in runs]),np.concatenate([r['member'] for r in runs])

def evaluate_regime(regime,pools):
    groups={k:[scenario(regime,s,None if pools is None else pools[k]) for s in seeds] for k,seeds in SPLITS.items()}
    summaries={}; rows=[]
    for condition in CONDITIONS:
        tr,ty=concat(groups['train'],condition)
        candidates={'logistic':make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=1000)),
                    'gradient_boosting':HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,min_samples_leaf=25,l2_regularization=1,random_state=13)}
        validation={}
        for name,model in candidates.items():
            model.fit(tr,ty)
            validation[name]=float(np.mean([roc_auc_score(r['member'],model.predict_proba(r['features'][condition])[:,1]) for r in groups['validation']]))
        chosen=max(validation,key=validation.get); model=candidates[chosen]
        def scores(run,method):return model.predict_proba(run['features'][condition])[:,1] if method=='learned' else run['baseline'][condition]
        result={}
        for method in ('learned','loss_baseline'):
            negatives=np.concatenate([scores(r,method)[r['member']==0] for r in groups['calibration']]); cutoff=float(np.quantile(negatives,.95,method='higher'))
            measured=[]
            for run in groups['test']:
                y=run['member']; sc=scores(run,method); flags=sc>cutoff
                metric=[roc_auc_score(y,sc),np.mean(flags[y==1]),np.mean(flags[y==0])]
                measured.append(metric);rows.append({'regime':regime,'seed':run['seed'],'condition':condition,'method':method,'auc':float(metric[0]),'tpr':float(metric[1]),'fpr':float(metric[2])})
            mat=np.array(measured); rng=np.random.default_rng(13); boot=mat[rng.integers(0,len(mat),(2000,len(mat)))].mean(1)
            result[method]={'auc':float(mat[:,0].mean()),'tpr':float(mat[:,1].mean()),'fpr':float(mat[:,2].mean()),'threshold':cutoff,
                            'auc_seed_bootstrap_95':[float(v) for v in np.quantile(boot[:,0],[.025,.975])]}
        summaries[condition]={'selected':chosen,'validation_auc':validation,**result}
    return {'conditions':summaries,'mean_utility_accuracy':{k:float(np.mean([r['accuracy'][k] for r in groups['test']])) for k in ('original','unlearned','retrained')},
            'max_probe_gap':max(r['gap'] for r in groups['test'])},rows

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=Path(__file__).with_name('results.json'));args=p.parse_args()
    summary={}; rows=[]; pools=digits_partitions()
    for regime in REGIMES:
        summary[regime],r=evaluate_regime(regime,pools if regime=='digits_parity' else None);rows+=r
        print(regime, {k:round(v['learned']['auc'],3) for k,v in summary[regime]['conditions'].items()},flush=True)
    # Compact per-run rows preserve full precision without a large repetitive artifact.
    payload={'protocol':{'seed_groups':{k:list(v) for k,v in SPLITS.items()},'pairs_per_run':N_PAIRS,'calibration_fpr_target':.05},'summary':summary,'runs':rows}
    args.output.write_text(json.dumps(payload,separators=(',',':'))+'\n')

if __name__=='__main__':main()
