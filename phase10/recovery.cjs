/* Evaluate fixed review-budget removal and warm-start recovery on held-out synthetic cases. */
const fs=require('node:fs'),S=require('../demo/security-lab.js'),P=require('../demo/poison-detector.js'),A=require('../demo/integrity-advanced.js'),M=require('../demo/poison-model.js');
const cases=JSON.parse(fs.readFileSync(process.argv[2]||'/tmp/unlearn10.json','utf8')).filter(c=>c.split==='test');
const mean=a=>a.reduce((s,v)=>s+v,0)/a.length,probGap=(a,b,test)=>mean(test.map(p=>Math.abs(S.prob(a,p)-S.prob(b,p))));
const rows=[];
for(const c of cases){
 const original=S.fit(c.rows).w,truth=new Set(c.features.filter(p=>p.truth).map(p=>p.id)),idealRows=c.rows.filter(p=>!truth.has(p.id)),ideal=S.fit(idealRows).w,clean=S.fit(c.cleanTrain).w,before=S.metrics(original,c.test),budget=Math.round(c.rows.length*.15);
 for(const [name,score] of [['Learned detector',p=>A.infer(M.detector,p.x)],['Feature-only outlier',p=>p.outlier],['Original influence',p=>p.influence]]){
  const ranked=c.features.slice().sort((a,b)=>score(b)-score(a)||a.id-b.id),ids=new Set(ranked.slice(0,budget).map(p=>p.id)),retain=c.rows.filter(p=>!ids.has(p.id)),removed=c.rows.filter(p=>ids.has(p.id)),hits=removed.filter(p=>truth.has(p.id)).length;
  if(new Set(retain.map(p=>p.y)).size!==2)throw Error('Both classes required');
  const t0=performance.now(),r=S.recover(retain,removed,c.test,original),elapsed=performance.now()-t0;
  rows.push({seed:c.seed,kind:c.kind,method:name,budget,poison:truth.size,hits,falsePositives:budget-hits,remaining:truth.size-hits,excluded:removed.every(p=>!retain.some(q=>q.id===p.id)),before,after:r.metrics,ideal:S.metrics(ideal,c.test),clean:S.metrics(clean,c.test),beforeIdealGap:probGap(original,ideal,c.test),afterIdealGap:probGap(r.update.w,ideal,c.test),gap:r.gap,bound:r.bound,updateHessians:r.update.builds,retrainHessians:r.ref.builds,updateSteps:r.update.steps,retrainSteps:r.ref.steps,comparisonMs:elapsed});
 }
}
const grouped={};
for(const method of [...new Set(rows.map(r=>r.method))]){
 const rr=rows.filter(r=>r.method===method&&r.kind!=='clean'),cc=rows.filter(r=>r.method===method&&r.kind==='clean'),sum=k=>rr.reduce((s,r)=>s+r[k],0),avg=fn=>mean(rr.map(fn));
 grouped[method]={cases:rr.length,reviewPrecision:sum('hits')/sum('budget'),reviewRecall:sum('hits')/sum('poison'),removedPoison:sum('hits'),remainingPoison:sum('remaining'),falsePositives:sum('falsePositives'),testAccuracyBefore:avg(r=>r.before.accuracy),testAccuracyAfter:avg(r=>r.after.accuracy),testLossBefore:avg(r=>r.before.loss),testLossAfter:avg(r=>r.after.loss),beforeIdealGap:avg(r=>r.beforeIdealGap),afterIdealGap:avg(r=>r.afterIdealGap),maxRetrainGap:Math.max(...rr.map(r=>r.gap)),withinBoundTarget:rr.filter(r=>r.bound<=.002).length,meanUpdateHessians:avg(r=>r.updateHessians),meanRetrainHessians:avg(r=>r.retrainHessians),cleanControlLossChange:mean(cc.map(r=>r.after.loss-r.before.loss)),cleanControlFalseRemovals:cc.reduce((s,r)=>s+r.falsePositives,0)};
}
const report={scope:'Fixed 15% budget selected before test; exact known corruption IDs used only for ideal benchmark and scoring, not detection. Warm-start update vs full retained-data retraining. Original copies not erased.',grouped,rows};
fs.writeFileSync('phase10/recovery.json',JSON.stringify(report)+'\n');console.log(JSON.stringify(grouped,null,2));
