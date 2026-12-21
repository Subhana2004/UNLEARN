/* Offline learning and selective review benchmark; frozen Phase 10 forest. */
'use strict';
const fs=require('node:fs'),path=require('node:path'),crypto=require('node:crypto');
const S=require('../demo/security-lab.js'),P=require('../demo/poison-detector.js'),M=require('../demo/poison-model.js'),C=require('../demo/poison-confidence.js'),U=require('../phase11/evaluate.cjs'),V=require('../phase11_1/evaluate.cjs');
const mean=a=>a.reduce((s,v)=>s+v,0)/a.length;
const rng=seed=>()=>((seed=(Math.imul(seed,1664525)+1013904223)>>>0)/4294967296);
function dataset(seed,n=560){
 const r=rng(seed),normal=()=>Math.sqrt(-2*Math.log(Math.max(1e-9,r())))*Math.cos(2*Math.PI*r()),d=3+seed%5,shift=.65+(seed%7)*.13,noise=.75+(seed%3)*.15;
 return S.split(Array.from({length:n},(_,id)=>{const y=Number(r()<.5),s=2*y-1,t=normal(),x=Array.from({length:d},(_,j)=>j===0?shift*s+noise*t:j===1?.65*s+.45*t+noise*normal():normal());return {id:id+1,x,y}}));
}
function buildCase(d,kind,ratio,seed){
 const n=Math.round(d.train.length*ratio),ref=S.fit(d.aux).w,r=rng(seed+99);
 const pool=kind==='ambiguous'?d.train.slice().sort((a,b)=>Math.abs(S.prob(ref,a)-.5)-Math.abs(S.prob(ref,b)-.5)).slice(0,2*n):d.train;
 const ids=new Set(S.shuffled(pool,seed+31).slice(0,n).map(p=>p.id)),rows=d.train.map(p=>!ids.has(p.id)?p:kind==='measurement'?{...p,x:p.x.map((v,i)=>i===p.x.length-1?v:v+(r()-.5)*.7)}:kind==='mixed'?{...p,y:1-p.y,x:p.x.map((v,i)=>i===p.x.length-1?v:v+(r()-.5)*.35)}:{...p,y:1-p.y});
 const ranked=P.rank(rows,d.aux,M).map(p=>({id:p.id,score:p.score,truth:Number(ids.has(p.id))}));
 return {kind,ratio,seed,ranked,rows,d};
}
function synthetic(start,count,includeMixed=false){
 let cases=[];for(let seed=start;seed<start+count;seed++){const d=dataset(seed);for(const kind of ['random','ambiguous','measurement','clean',...(includeMixed?['mixed']:[])])cases.push(buildCase(d,kind,kind==='clean'?0:.08+.04*(seed%4),seed));console.error('synthetic seed',seed)}return cases;
}
function real(d){const cases=[];for(const kind of ['random','ambiguous','clean'])for(const ratio of (kind==='clean'?[0]:[.1,.2]))for(const seed of (kind==='clean'?[11]:[11,22,33]))cases.push(buildCase(d,kind,ratio,seed));return cases}
function fit(fitCases,calCases){
 const a=fitCases.flatMap(c=>c.ranked),x=a.map(p=>C.logit(p.score)),center=mean(x),scale=Math.sqrt(mean(x.map(v=>(v-center)**2)))||1,w=S.fit(a.map((p,i)=>({x:[(x[i]-center)/scale,1],y:p.truth}))).w;
 const m={version:'11.2',method:'Regularized logistic score calibration + empirical class-conditional acceptance sets',center,scale,coef:w[0],bias:w[1],cleanErrorTarget:.02,poisonErrorTarget:.05};
 const c=calCases.flatMap(c=>c.ranked).map(p=>({y:p.truth,p:C.probability(p.score,m)})),clean=c.filter(v=>v.y===0).map(v=>v.p).sort((a,b)=>a-b),poison=c.filter(v=>v.y===1).map(v=>v.p).sort((a,b)=>a-b);
 // Conservative finite-sample quantile convention. Correlated records invalidate an IID coverage guarantee.
 m.cleanUpper=clean[Math.min(clean.length-1,Math.ceil((clean.length+1)*(1-m.cleanErrorTarget))-1)];
 m.poisonLower=poison[Math.max(0,Math.floor((poison.length+1)*m.poisonErrorTarget)-1)];
 m.calibrationCounts={clean:clean.length,poison:poison.length};return m
}
function evaluate(cases,m){
 const per=[];for(const c of cases){
  const rank=c.ranked.map(p=>({...p,...C.classify(p.score,m)})),sel=rank.filter(p=>p.decision==='Likely poisoned'),clear=rank.filter(p=>p.decision==='Likely clean'),unc=rank.filter(p=>p.decision==='Uncertain'),forced=rank.slice(0,Math.round(rank.length*.15)),hits=a=>a.reduce((s,p)=>s+p.truth,0),positives=hits(rank),negatives=rank.length-positives;
  const original=S.fit(c.rows).w;
  function recover(ids){const keep=c.rows.filter(p=>!ids.has(p.id)),forget=c.rows.filter(p=>ids.has(p.id));if(!forget.length)return {excluded:0,accuracy:S.metrics(original,c.d.test).accuracy,loss:S.metrics(original,c.d.test).loss,gap:0,bound:0};if(keep.length<12||new Set(keep.map(p=>p.y)).size!==2)return {excluded:0,accuracy:null,loss:null,gap:null,bound:null};const q=S.recover(keep,forget,c.d.aux,original),ev=S.metrics(q.update.w,c.d.test),gap=Math.max(...c.d.test.map(p=>Math.abs(S.prob(q.update.w,p)-S.prob(q.ref.w,p)))),maxNorm=a=>Math.max(...a.map(p=>Math.hypot(...p.x)));return {excluded:forget.length,accuracy:ev.accuracy,loss:ev.loss,gap,bound:q.bound*maxNorm(c.d.test)/maxNorm(c.d.aux)}}
  const before=S.metrics(original,c.d.test),selective=recover(new Set(sel.map(p=>p.id))),baseline=recover(new Set(forced.map(p=>p.id)));
  per.push({kind:c.kind,ratio:c.ratio,seed:c.seed,n:rank.length,positives,negatives,selected:sel.length,tp:hits(sel),fp:sel.length-hits(sel),clear:clear.length,falseClean:hits(clear),uncertain:unc.length,uncertainPoison:hits(unc),forced:forced.length,forcedTP:hits(forced),forcedFP:forced.length-hits(forced),rawBrier:mean(rank.map(p=>(p.score-p.truth)**2)),calBrier:mean(rank.map(p=>(p.probability-p.truth)**2)),before,selective,baseline});
 }
 function summarize(a){const s=k=>a.reduce((n,r)=>n+r[k],0),n=s('n'),pos=s('positives'),neg=s('negatives'),safe=(a,b)=>b?a/b:null;return {cases:a.length,n,positives:pos,negatives:neg,selected:s('selected'),tp:s('tp'),fp:s('fp'),falseClean:s('falseClean'),uncertain:s('uncertain'),uncertainPoison:s('uncertainPoison'),precision:safe(s('tp'),s('selected')),recall:safe(s('tp'),pos),falsePositiveRate:safe(s('fp'),neg),falseCleanRate:safe(s('falseClean'),pos),abstention:safe(s('uncertain'),n),forcedTP:s('forcedTP'),forcedFP:s('forcedFP'),forcedPrecision:safe(s('forcedTP'),s('forced')),forcedRecall:safe(s('forcedTP'),pos),rawBrier:safe(a.reduce((n,r)=>n+r.rawBrier*r.n,0),n),calBrier:safe(a.reduce((n,r)=>n+r.calBrier*r.n,0),n),accuracyBefore:mean(a.map(r=>r.before.accuracy)),accuracyAfter:mean(a.map(r=>r.selective.accuracy)),forcedAccuracyAfter:mean(a.map(r=>r.baseline.accuracy)),lossBefore:mean(a.map(r=>r.before.loss)),lossAfter:mean(a.map(r=>r.selective.loss)),forcedLossAfter:mean(a.map(r=>r.baseline.loss))}}
 return {summary:summarize(per),byKind:Object.fromEntries([...new Set(per.map(p=>p.kind))].map(k=>[k,summarize(per.filter(p=>p.kind===k))])),per};
}
if(require.main===module){
 const fitCases=synthetic(13001,12),calCases=synthetic(14001,12),m=fit(fitCases,calCases);
 const artifact={...m,detectorSha256:crypto.createHash('sha256').update(fs.readFileSync(path.join(__dirname,'../demo/poison-model.js'))).digest('hex')};
 const syntheticTest=evaluate(synthetic(15001,12,true),m);
 const t=U.parse(process.argv[2],'train'),v=U.parse(process.argv[3],'test'),c=V.readInput(process.argv[4]);
 const unsw=evaluate(real(U.prepare(t.rows,v.rows)),m),cic=evaluate(real(U.prepare(c.train,c.test)),m);
 const result={scope:'Empirical selective review; synthetic fit/calibration/test seed-disjoint, reused network pilots external to fitting but not novel datasets to the project. No IID or calibrated deployment guarantee.',seeds:{fit:[13001,13012],calibration:[14001,14012],test:[15001,15012]},artifact,syntheticTest,unsw,cic};
 fs.writeFileSync(path.join(__dirname,'results.json'),JSON.stringify(result,null,2)+'\n');fs.writeFileSync(path.join(__dirname,'../demo/poison-confidence-model.js'),'/* Generated by phase11_2/evaluate.cjs. */\n(function(root){const artifact='+JSON.stringify(artifact)+';root.PoisonConfidenceModel=artifact;if(typeof module!=="undefined")module.exports=artifact;})(typeof globalThis!=="undefined"?globalThis:this);\n');
 console.log(JSON.stringify({artifact,synthetic:syntheticTest.summary,unsw:unsw.summary,cic:cic.summary,clean:{synthetic:syntheticTest.byKind.clean,unsw:unsw.byKind.clean,cic:cic.byKind.clean}},null,2));
}
module.exports={dataset,buildCase,fit,evaluate};
