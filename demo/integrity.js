/* Model integrity benchmark: synthetic checkpoints only, no active external systems. */
(function(root){
'use strict';
const B=root.BackdoorLab||(typeof require==='function'?require('./backdoor.js'):null), S=root.SecurityLab||(typeof require==='function'?require('./security-lab.js'):null);
const ARCH='unlearn-tanh-3-8-1-v1',COUNT=41;
const mean=a=>a.reduce((s,v)=>s+v,0)/a.length;
const rng=seed=>()=>((seed=(Math.imul(seed,1664525)+1013904223)>>>0)/4294967296);
function checkpoint(w){if(!Array.isArray(w)||w.length!==COUNT||w.some(v=>typeof v!=='number'||!Number.isFinite(v)||Math.abs(v)>100))throw Error('Invalid checkpoint weights.');return {architecture:ARCH,weights:w.slice()}}
function parse(text){if(text.length>20000)throw Error('Checkpoint file too large.');let obj;try{obj=JSON.parse(text)}catch{throw Error('Invalid JSON checkpoint.')}if(!obj||typeof obj!=='object'||Array.isArray(obj)||Object.keys(obj).length!==2||obj.architecture!==ARCH)throw Error('Only UNLEARN neural checkpoints are supported.');return checkpoint(obj.weights)}
async function fingerprint(model){const canonical=JSON.stringify(checkpoint(model.weights));const bytes=await crypto.subtle.digest('SHA-256',new TextEncoder().encode(canonical));return Array.from(new Uint8Array(bytes),b=>b.toString(16).padStart(2,'0')).join('')}
function setup(seed){const d=B.generate(seed,false),base=B.train(d.training,seed,null,120),revision=B.train(d.trusted,seed+1,base,45);return {base:checkpoint(base),revision:checkpoint(revision),probe:d.test}}
function damage(base,seed,magnitude=.25){const r=rng(seed);return checkpoint(base.weights.map(v=>v+(r()-.5)*2*magnitude))}
function variants(s,seed){return [
 {kind:'Unchanged',truth:0,model:s.base},
 {kind:'Authorized fine-tuning',truth:0,model:s.revision},
 {kind:'Authorized rounded weights',truth:0,model:checkpoint(s.base.weights.map(v=>Math.round(v*100)/100))},
 {kind:'Authorized fine-tuned and rounded',truth:0,model:checkpoint(s.revision.weights.map(v=>Math.round(v*100)/100))},
 ...[.025,.08,.2,.5,.8].map((a,i)=>({kind:'Simulated weight corruption',truth:1,model:damage(s.base,seed*31+i,a)}))
]}
function features(reference,candidate,probe){
 const before=probe.map(p=>B.predict(reference.weights,p.x)),after=probe.map(p=>B.predict(candidate.weights,p.x)),delta=before.map((p,i)=>after[i]-p),abs=delta.map(Math.abs);
 const logloss=(q,y)=>-Math.log(Math.max(1e-9,y?q:1-q));
 return [mean(abs),Math.sqrt(mean(delta.map(v=>v*v))),Math.max(...abs),mean(before.map((q,i)=>Number((q>=.5)!==(after[i]>=.5)))),mean(delta),mean(probe.map((p,i)=>logloss(after[i],p.y)-logloss(before[i],p.y)))];
}
function trainDetector(seeds){
 let examples=[];for(const seed of seeds){const s=setup(seed);for(const v of variants(s,seed))examples.push({x:features(s.base,v.model,s.probe),y:v.truth})}
 const center=examples[0].x.map((_,i)=>mean(examples.map(p=>p.x[i]))),scale=center.map((m,i)=>Math.sqrt(mean(examples.map(p=>(p.x[i]-m)**2)))||1);
 const normalize=x=>[...x.map((v,i)=>(v-center[i])/scale[i]),1];
 const model=S.fit(examples.map(e=>({x:normalize(e.x),y:e.y}))).w;
 return {model,center,scale,examples:examples.length};
}
function score(detector,reference,candidate,probe){const f=features(reference,candidate,probe),x=[...f.map((v,i)=>(v-detector.center[i])/detector.scale[i]),1];const z=x.reduce((sum,v,i)=>sum+v*detector.model[i],0);return {score:1/(1+Math.exp(-z)),features:f}}
function accuracy(model,probe){return mean(probe.map(p=>Number((B.predict(model.weights,p.x)>=.5)===Boolean(p.y))))}
const TRAIN_SEEDS=[101,102,103,104,105,106,107,108,109,110,111,112];
const TEST_SEEDS=[201,202,203,204,205,206];
function benchmark(detector){const rows=[];for(const seed of TEST_SEEDS){const s=setup(seed);for(const v of variants(s,seed)){rows.push({seed,kind:v.kind,truth:v.truth,score:score(detector,s.base,v.model,s.probe).score})}}const auc=S.auc(rows.filter(x=>x.truth).map(x=>x.score),rows.filter(x=>!x.truth).map(x=>x.score));const tp=rows.filter(x=>x.truth&&x.score>=.5).length,fp=rows.filter(x=>!x.truth&&x.score>=.5).length,fn=rows.filter(x=>x.truth&&x.score<.5).length,tn=rows.filter(x=>!x.truth&&x.score<.5).length;return {trainExamples:detector.examples,testExamples:rows.length,auc,tp,fp,fn,tn,precision:tp/(tp+fp),recall:tp/(tp+fn),rows}}
root.IntegrityLab={ARCH,setup,checkpoint,parse,fingerprint,damage,variants,features,trainDetector,score,accuracy,benchmark,TRAIN_SEEDS,TEST_SEEDS};if(typeof module!=='undefined')module.exports=root.IntegrityLab;
})(typeof globalThis!=='undefined'?globalThis:this);
