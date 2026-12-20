// Reproduce the controlled browser-workbench scenarios with no dependencies.
const assert = require('node:assert/strict');
const S = require('../demo/security-lab.js');

function evaluate(n, budgets, csvRoundTrip) {
  let rows = S.synthetic(n);
  if (csvRoundTrip) {
    const csv = ['x1,x2,x3,x4,label', ...rows.map(p => [...p.x,p.y].join(','))].join('\n');
    rows = S.csv(csv);
  }
  const data = S.split(rows);
  const corruption = S.corrupt(data.train, 20);
  const original = S.fit(corruption.rows).w;
  const attack = S.learnAttack(data.aux);
  let active = corruption.rows.slice(), removed = [], current = original, rounds = [];
  for (const budget of budgets) {
    // Budget is chosen externally. The ranking has no access to corruption IDs.
    const scores = S.detect(active);
    const ids = new Set(scores.slice(0,budget).map(p=>p.id));
    const forget = active.filter(p=>ids.has(p.id));
    const retain = active.filter(p=>!ids.has(p.id));
    assert.equal(forget.length,budget);
    const result = S.recover(retain,forget,data.test,current);
    current = result.update.w;
    active = retain;
    removed.push(...forget);
    // The ground truth is used for evaluation only, after the removal.
    const tp = removed.filter(p=>corruption.ids.has(p.id)).length;
    const fp = removed.length-tp;
    const fn = corruption.ids.size-tp;
    const tn = data.train.length-corruption.ids.size-fp;
    const excluded = removed.filter(p=>!active.some(q=>q.id===p.id)).length;
    assert.equal(excluded,removed.length);
    assert.equal(active.length+removed.length,data.train.length);
    const auc = {
      original:S.privacy(attack,original,removed,data.test),
      unlearned:S.privacy(attack,current,removed,data.test),
      retrained:S.privacy(attack,result.ref.w,removed,data.test)
    };
    rounds.push({
      round:rounds.length+1, reviewBudget:budget, active:active.length,
      requestedCumulative:removed.length, excludedCumulative:excluded,
      detection:{tp,fp,fn,tn,precision:tp/(tp+fp),recall:tp/(tp+fn),
        f1:2*tp/(2*tp+fp+fn),falsePositiveRate:fp/(fp+tn)},
      utility:{original:S.metrics(original,data.test),unlearned:result.metrics,retrained:result.reference},
      fidelity:{maximumHeldoutProbabilityGap:result.gap,optimizationBound:result.bound,
        target:0.002,adaptiveHessianBuilds:result.update.builds,retrainHessianBuilds:result.ref.builds},
      privacy:{auc,rankingSeparability:Object.fromEntries(Object.entries(auc).map(([k,v])=>[k,Math.max(v,1-v)]))}
    });
  }
  return {records:n,train:data.train.length,auxiliary:data.aux.length,test:data.test.length,
    simulatedCorruption:corruption.ids.size,csvRoundTrip,rounds};
}
const results = {description:'Fixed-seed synthetic runs, not real-world attack detection or certified privacy/erasure.',
  scenarios:[evaluate(800,[88,5],false),evaluate(180,[20],true)]};
console.log(JSON.stringify(results,null,2));
