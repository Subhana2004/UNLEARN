/* Deterministic synthetic binary logistic-regression demonstration. */
(function(root){
'use strict';
const REG=.012, TOL=.002;
const sigmoid=z=>z>=0?1/(1+Math.exp(-z)):Math.exp(z)/(1+Math.exp(z));
const dot=(a,b)=>a.reduce((s,v,i)=>s+v*b[i],0);
const norm=v=>Math.hypot(...v);
const prob=(w,p)=>sigmoid(dot(w,[p.x,p.y,1]));
const loss=(w,p)=>{const z=dot(w,[p.x,p.y,1]);return Math.max(0,z)+Math.log1p(Math.exp(-Math.abs(z)))-p.label*z};
function rng(seed){return ()=>{seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed/4294967296}}
function generate(seed=23,n=120,testN=180){
 const r=rng(seed),normal=()=>Math.sqrt(-2*Math.log(Math.max(r(),1e-9)))*Math.cos(2*Math.PI*r());
 const make=(count,offset)=>Array.from({length:count},(_,i)=>{let label=r()<.5?0:1;const direction=label?1:-1;
 let x=direction*.82+normal()*.87,y=direction*.52+normal()*.85;
 if(r()<.12){x=-x*.72;y=-y*.72}
 return {id:offset+i,x:Math.max(-3.2,Math.min(3.2,x)),y:Math.max(-3.2,Math.min(3.2,y)),label};});
 return {train:make(n,1),test:make(testN,n+1)};
}
function state(w,rows,hessian=false){
 const g=w.map(v=>REG*v),H=Array.from({length:3},(_,i)=>Array.from({length:3},(_,j)=>i===j?REG:0));
 let f=REG*dot(w,w)/2;
 for(const p of rows){const x=[p.x,p.y,1],q=sigmoid(dot(w,x)),e=q-p.label;f+=loss(w,p)/rows.length;
 for(let i=0;i<3;i++){g[i]+=e*x[i]/rows.length;if(hessian)for(let j=0;j<3;j++)H[i][j]+=q*(1-q)*x[i]*x[j]/rows.length;}}
 return {g,H,f};
}
function solve(a,b){const m=a.map((row,i)=>[...row,b[i]]);for(let k=0;k<3;k++){let best=k;for(let i=k+1;i<3;i++)if(Math.abs(m[i][k])>Math.abs(m[best][k]))best=i;[m[k],m[best]]=[m[best],m[k]];if(Math.abs(m[k][k])<1e-14)throw Error('Singular matrix');let v=m[k][k];for(let j=k;j<4;j++)m[k][j]/=v;for(let i=0;i<3;i++)if(i!==k){v=m[i][k];for(let j=k;j<4;j++)m[i][j]-=v*m[k][j]}}return m.map(row=>row[3])}
function optimize(rows,w=[0,0,0],mode='fresh',threshold=1e-10,max=35){
 if(rows.length<2)throw Error('At least two training records are required');
 w=[...w];let H=null,age=0,refresh=true,steps=0,builds=0;const start=performance.now();
 let s=state(w,rows);
 while(steps<max&&norm(s.g)>threshold){
 if(!H||refresh||mode==='fresh'){H=state(w,rows,true).H;builds++;age=0}
 let d=solve(H,s.g),t=1,next=w.map((v,i)=>v-t*d[i]),ns=state(next,rows);
 while(ns.f>s.f-1e-4*t*dot(s.g,d)+1e-14&&t>1e-8){t*=.5;next=w.map((v,i)=>v-t*d[i]);ns=state(next,rows)}
 age++;steps++;refresh=age>=4||norm(ns.g)>.30*norm(s.g)||t<.5;w=next;s=ns;
 }
 return {w,steps,builds,ms:performance.now()-start,residual:norm(s.g)};
}
function accuracy(w,rows){return rows.filter(p=>(prob(w,p)>=.5?1:0)===p.label).length/rows.length}
function gap(w,ref,rows){let a=rows.map(p=>Math.abs(prob(w,p)-prob(ref,p)));return {mean:a.reduce((x,y)=>x+y,0)/Math.max(1,a.length),max:Math.max(0,...a)}}
function unlearn(retain,removed,test,prior){
 const boundNorm=Math.max(...test.map(p=>Math.hypot(p.x,p.y,1)));
 const threshold=4*REG*TOL/boundNorm;
 const ref=optimize(retain);
 const one=optimize(retain,prior.one,'fresh',0,1);
 let adaptive=optimize(retain,prior.adaptive,'lazy',threshold,10),fallback=false;
 if(adaptive.residual>threshold){const extra=optimize(retain,adaptive.w,'fresh',threshold,35);adaptive={...extra,ms:extra.ms+adaptive.ms,steps:extra.steps+adaptive.steps,builds:extra.builds+adaptive.builds};fallback=true}
 return {reference:ref,one,adaptive:{...adaptive,fallback},bound:boundNorm*(adaptive.residual+ref.residual)/(4*REG),
 accuracy:{reference:accuracy(ref.w,test),one:accuracy(one.w,test),adaptive:accuracy(adaptive.w,test)},
 gap:{one:gap(one.w,ref.w,removed),adaptive:gap(adaptive.w,ref.w,removed)}};
}
// Audits operate on synthetic records only. A before/after score is exploratory,
// not calibrated membership inference, and must never certify privacy.
function auc(positive,negative){
 if(!positive.length||!negative.length)return null;
 let wins=0;for(const a of positive)for(const b of negative)wins+=a>b?1:a===b?.5:0;
 return wins/(positive.length*negative.length);
}
function verifyDeletion(original,active,removed){
 const o=new Set(original.map(p=>p.id)),a=new Set(active.map(p=>p.id)),r=new Set(removed.map(p=>p.id));
 const missing=original.filter(p=>!a.has(p.id)&&!r.has(p.id)).map(p=>p.id);
 const overlap=removed.filter(p=>a.has(p.id)).map(p=>p.id);
 const unknown=[...a,...r].filter(id=>!o.has(id));
 const duplicates=original.length!==o.size||active.length!==a.size||removed.length!==r.size;
 return {requested:removed.length,absent:removed.filter(p=>!a.has(p.id)).length,overlap,missing,unknown,duplicates,
 passed:!overlap.length&&!missing.length&&!unknown.length&&!duplicates&&a.size+r.size===o.size};
}
function auditPrivacy(originalW,finalW,referenceW,removed,never){
 const score=(w,rows)=>rows.map(p=>-loss(w,p));
 const change=(w,rows)=>rows.map(p=>loss(w,p)-loss(originalW,p));
 return {original:auc(score(originalW,removed),score(originalW,never)),final:auc(score(finalW,removed),score(finalW,never)),
 reference:auc(score(referenceW,removed),score(referenceW,never)),
 history:auc(change(finalW,removed),change(finalW,never)),referenceHistory:auc(change(referenceW,removed),change(referenceW,never))};
}
function recoveryExperiment(percent){
 // Random synthetic label corruption with ground-truth IDs. Not automatic detection.
 if(!Number.isFinite(percent)||percent<5||percent>30)throw Error('Invalid corruption rate');
 const data=generate(93,600,1800),r=rng(667),shuffled=data.train.slice();
 for(let i=shuffled.length-1;i>0;i--){const j=Math.floor(r()*(i+1));[shuffled[i],shuffled[j]]=[shuffled[j],shuffled[i]]}
 const count=Math.round(data.train.length*percent/100),ids=new Set(shuffled.slice(0,count).map(p=>p.id));
 const corrupted=data.train.map(p=>ids.has(p.id)?{...p,label:1-p.label}:p);
 const bad=corrupted.filter(p=>ids.has(p.id)),retained=corrupted.filter(p=>!ids.has(p.id));
 const clean=optimize(data.train), compromised=optimize(corrupted);
 const recovered=unlearn(retained,bad,data.test,{one:compromised.w,adaptive:compromised.w});
 return {total:corrupted.length,bad:bad.length,retained:retained.length,ids:[...ids].sort((a,b)=>a-b),
 audit:verifyDeletion(corrupted,retained,bad),
 accuracy:{clean:accuracy(clean.w,data.test),compromised:accuracy(compromised.w,data.test),recovered:recovered.accuracy.adaptive,reference:recovered.accuracy.reference},
 logLoss:Object.fromEntries(Object.entries({clean:clean.w,compromised:compromised.w,recovered:recovered.adaptive.w,reference:recovered.reference.w}).map(([k,w])=>[k,data.test.reduce((sum,p)=>sum+loss(w,p),0)/data.test.length])),
 heldoutGap:gap(recovered.adaptive.w,recovered.reference.w,data.test),removedGap:recovered.gap.adaptive,bound:recovered.bound,
 time:{adaptive:recovered.adaptive.ms,retrain:recovered.reference.ms}};
}
root.Unlearn={generate,optimize,unlearn,prob,accuracy,gap,loss,rng,TOL,verifyDeletion,auditPrivacy,recoveryExperiment,auc};
if(typeof module!=='undefined')module.exports=root.Unlearn;
})(typeof globalThis!=='undefined'?globalThis:this);
