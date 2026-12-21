/* Offline defensive benchmark on sampled UNSW-NB15 flow features.
 * Corruption is simulated in local training labels only; no external traffic is generated.
 */
'use strict';
const fs=require('node:fs'),path=require('node:path'),crypto=require('node:crypto');
const S=require('../demo/security-lab.js'),P=require('../demo/poison-detector.js'),M=require('../demo/poison-model.js'),A=require('../demo/integrity-advanced.js');
const manifest=require('./source.json'),FEATURES=['dur','spkts','dpkts','sbytes','dbytes','rate','sttl','dttl','sloss','dloss','sinpkt','dinpkt','smean','dmean','swin','dwin'];
const mean=a=>a.reduce((s,v)=>s+v,0)/a.length;
const sum=(a,k)=>a.reduce((s,r)=>s+r[k],0);
function parse(file,split){
 const text=fs.readFileSync(file,'utf8').replace(/^\uFEFF/,'').trim(),lines=text.split(/\r?\n/),header=lines.shift().split(','),spec=manifest.splits[split];
 const cols=FEATURES.map(n=>header.indexOf(n)),label=header.indexOf('label'),id=header.indexOf('id');
 if([...cols,label,id].some(i=>i<0))throw Error('Required UNSW-NB15 columns are missing');
 const expected=spec.blocks.flatMap(([a,b])=>Array.from({length:b-a+1},(_,i)=>a+i-1));
 const sampled=lines.length===spec.n?expected.map(i=>lines[i-1]):lines;
 if(sampled.length!==expected.length)throw Error('Unexpected full or sampled row count for '+split);
 const rows=sampled.map((line,i)=>{const r=line.split(','),x=cols.map(j=>Number(r[j])),y=Number(r[label]);if(Number(r[id])!==expected[i]||!r[label]||![0,1].includes(y)||x.some((v,j)=>!r[cols[j]]||!Number.isFinite(v)||v<0))throw Error('Invalid sampled row at '+split+' '+i);return {id:Number(r[id]),x,y}});
 return {rows,sha256:crypto.createHash('sha256').update(sampled.join('\n')).digest('hex')};
}
const key=p=>JSON.stringify(p.x);
function unique(rows,seen=new Set()){const out=[];for(const p of rows){const k=key(p);if(!seen.has(k)){seen.add(k);out.push(p)}}return out}
function prepare(train,test){
 const seen=new Set(),tr=unique(train,seen),te=unique(test,seen),aux=[],victim=[];
 for(const y of [0,1]){const r=S.shuffled(tr.filter(p=>p.y===y),1100+y),cut=Math.floor(r.length*.3);aux.push(...r.slice(0,cut));victim.push(...r.slice(cut))}
 const log=p=>p.x.map(Math.log1p),a=aux.map(log),center=FEATURES.map((_,i)=>mean(a.map(x=>x[i]))),scale=center.map((m,i)=>Math.sqrt(mean(a.map(x=>(x[i]-m)**2)))||1);
 const transform=rs=>rs.map(p=>({...p,x:[...log(p).map((x,i)=>(x-center[i])/scale[i]),1]}));
 const counts=rs=>({n:rs.length,normal:rs.filter(p=>p.y===0).length,attack:rs.filter(p=>p.y===1).length});
 return {train:transform(victim),aux:transform(aux),test:transform(te),counts:{sampleTrain:counts(train),sampleTest:counts(test),uniqueTrain:counts(tr),train:counts(victim),aux:counts(aux),test:counts(te),trainDuplicates:train.length-tr.length,testDuplicatesAndOverlap:test.length-te.length}};
}
function util(w,test){
 const p=test.map(q=>S.prob(w,q)),y=test.map(q=>q.y);let tp=0,fp=0,fn=0,tn=0;
 y.forEach((v,i)=>{if(p[i]>=.5)v?tp++:fp++;else v?fn++:tn++});
 return {accuracy:(tp+tn)/y.length,precision:tp/Math.max(1,tp+fp),recall:tp/(tp+fn),fpr:fp/(fp+tn),f1:2*tp/Math.max(1,2*tp+fp+fn),auc:S.auc(p.filter((_,i)=>y[i]),p.filter((_,i)=>!y[i])),loss:S.metrics(w,test).loss,tp,fp,fn,tn};
}
function detectMetrics(rank,truth,budget){const top=rank.slice(0,budget),tp=top.filter(r=>truth.has(r.id)).length;let pos=0,ap=0;rank.forEach((r,i)=>{if(truth.has(r.id)){pos++;ap+=pos/(i+1)}});
 return {tp,fp:budget-tp,fn:truth.size-tp,precision:tp/budget,recall:truth.size?tp/truth.size:null,ap:truth.size?ap/truth.size:null,auc:truth.size?S.auc(rank.filter(r=>truth.has(r.id)).map(r=>r.score),rank.filter(r=>!truth.has(r.id)).map(r=>r.score)):null};
}
function benchmark(d){
 const base=S.fit(d.train).w,baseMetrics=util(base,d.test),ref=S.fit(d.aux).w,scenarios=[];
 for(const kind of ['random','ambiguous','clean'])for(const ratio of (kind==='clean'?[0]:[.1,.2]))for(const seed of (kind==='clean'?[11]:[11,22,33])){
  const n=Math.round(d.train.length*ratio),pool=kind==='ambiguous'?d.train.slice().sort((a,b)=>Math.abs(S.prob(ref,a)-.5)-Math.abs(S.prob(ref,b)-.5)).slice(0,n*2):d.train;
  const truth=new Set(S.shuffled(pool,seed).slice(0,n).map(p=>p.id)),rows=d.train.map(p=>truth.has(p.id)?{...p,y:1-p.y}:p),original=S.fit(rows).w,originalMetrics=util(original,d.test),ideal=S.fit(rows.filter(p=>!truth.has(p.id))).w,idealMetrics=util(ideal,d.test);
  const f=P.extract(rows,d.aux),budget=Math.round(rows.length*.15);
  for(const [name,score] of [['Frozen Phase 10 random forest',p=>A.infer(M.detector,p.x)],['Original influence',p=>p.influence],['Feature-only outlier',p=>p.outlier]]){
   const ranked=f.map(p=>({id:p.id,score:score(p)})).sort((a,b)=>b.score-a.score||a.id-b.id),det=detectMetrics(ranked,truth,budget),ids=new Set(ranked.slice(0,budget).map(p=>p.id)),ret=rows.filter(p=>!ids.has(p.id)),forget=rows.filter(p=>ids.has(p.id));
   if(new Set(ret.map(p=>p.y)).size!==2)throw Error('Review budget leaves only one class');
   const r=S.recover(ret,forget,d.aux,original); // Solver tolerance derived from auxiliary features only.
   const maxNorm=rs=>Math.max(...rs.map(p=>Math.hypot(...p.x)));
   const testBound=r.bound*maxNorm(d.test)/maxNorm(d.aux),testGap=Math.max(...d.test.map(p=>Math.abs(S.prob(r.update.w,p)-S.prob(r.ref.w,p))));
   const gap=(w,v)=>mean(d.test.map(p=>Math.abs(S.prob(w,p)-S.prob(v,p))));
   scenarios.push({kind,ratio,seed,method:name,poison:truth.size,budget,...det,allSelectedExcluded:forget.every(p=>!ret.some(q=>q.id===p.id)),before:originalMetrics,after:util(r.update.w,d.test),freshRetained:util(r.ref.w,d.test),ideal:idealMetrics,beforeIdealGap:gap(original,ideal),afterIdealGap:gap(r.update.w,ideal),maxPredictionGap:testGap,bound:testBound,updateHessians:r.update.builds,retrainHessians:r.ref.builds});
  }
  console.error('Completed',kind,ratio,seed);
 }
 const summary={};for(const name of [...new Set(scenarios.map(r=>r.method))]){
  const rr=scenarios.filter(r=>r.method===name&&r.kind!=='clean'),clean=scenarios.find(r=>r.method===name&&r.kind==='clean'),avg=fn=>mean(rr.map(fn));
  summary[name]={cases:rr.length,poison:sum(rr,'poison'),removedPoison:sum(rr,'tp'),legitimateSelected:sum(rr,'fp'),reviewPrecision:sum(rr,'tp')/sum(rr,'budget'),reviewRecall:sum(rr,'tp')/sum(rr,'poison'),meanAuc:avg(r=>r.auc),meanAP:avg(r=>r.ap),accuracyBefore:avg(r=>r.before.accuracy),accuracyAfter:avg(r=>r.after.accuracy),attackRecallBefore:avg(r=>r.before.recall),attackRecallAfter:avg(r=>r.after.recall),falseAlarmBefore:avg(r=>r.before.fpr),falseAlarmAfter:avg(r=>r.after.fpr),f1Before:avg(r=>r.before.f1),f1After:avg(r=>r.after.f1),lossBefore:avg(r=>r.before.loss),lossAfter:avg(r=>r.after.loss),beforeIdealGap:avg(r=>r.beforeIdealGap),afterIdealGap:avg(r=>r.afterIdealGap),worstPredictionGap:Math.max(...rr.map(r=>r.maxPredictionGap)),withinBound:rr.filter(r=>r.bound<=.002).length,meanUpdateHessians:avg(r=>r.updateHessians),meanRetrainHessians:avg(r=>r.retrainHessians),cleanControlFalseRemovals:clean.fp,cleanControlLossChange:clean.after.loss-clean.before.loss};
 }
 return {cleanBaseline:baseMetrics,summary,scenarios};
}
if(require.main===module){const train=parse(process.argv[2]||'/tmp/phase11/train.csv','train'),test=parse(process.argv[3]||'/tmp/phase11/test.csv','test'),d=prepare(train.rows,test.rows);const result={scope:'UNSW-NB15 sampled official partitions via public mirror; simulated training label noise, no real poisoned dataset; correlated repeated scenarios.',features:FEATURES,preprocessing:'log1p; standardization fitted on auxiliary partition only; exact selected-vector duplicates removed across all partitions',sampleHashes:{train:train.sha256,test:test.sha256},counts:d.counts,...benchmark(d)};fs.writeFileSync(path.join(__dirname,'results.json'),JSON.stringify(result,null,2)+'\n');console.log(JSON.stringify({counts:result.counts,cleanBaseline:result.cleanBaseline,summary:result.summary},null,2))}
module.exports={parse,prepare,util,detectMetrics,benchmark};
