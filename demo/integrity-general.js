/* Learned diagnostics for synthetic checkpoint faults and selective local recovery. */
(function(root){
'use strict';
const I=root.IntegrityLab||(typeof require==='function'?require('./integrity.js'):null);
const A=root.AdvancedIntegrity||(typeof require==='function'?require('./integrity-advanced.js'):null);
const mean=a=>a.reduce((s,v)=>s+v,0)/a.length;
function block(a,b){
 const d=b.map((v,i)=>v-a[i]),abs=d.map(Math.abs),rms=Math.sqrt(mean(d.map(v=>v*v)));
 return [mean(abs),rms,Math.max(...abs),mean(d),mean(b.map(v=>Number(v===0))),mean(a.map(v=>Number(v===0))),mean(abs)/(Math.sqrt(mean(a.map(v=>v*v)))+1e-9)];
}
function features(ref,cand,probe){return [...A.features(ref,cand,probe),...block(ref.weights.slice(0,32),cand.weights.slice(0,32)),...block(ref.weights.slice(32),cand.weights.slice(32))]}
const rng=seed=>()=>((seed=(Math.imul(seed,1664525)+1013904223)>>>0)/4294967296);
function sample(base,seed,kind,loc,mag=.1){
 const r=rng(seed),w=base.weights.slice();
 for(let i=0;i<w.length;i++){if(loc===0&&i>=32||loc===1&&i<32)continue;
 if(kind==='noise')w[i]+=(r()-.5)*2*mag;
 else if(kind==='missing'){if(r()<mag)w[i]=0;}
 else if(kind==='scale')w[i]*=1+mag;
 else if(kind==='sparse'){if(r()<.25)w[i]+=(r()-.5)*2*mag;}
 }
 return I.checkpoint(w);
}
function mixed(s,seed,loc,kind='noise',mag=.2){
 const w=s.base.weights.map((v,i)=>(loc===0?i>=32:i<32)?s.revision.weights[i]:v),approved=I.checkpoint(w);
 return {approved,model:sample(approved,seed,kind,loc,mag)};
}
function assess(m,ref,cand,probe){const f=features(ref,cand,probe);return {score:A.infer(m.detector,f),features:f,layers:m.layers.map(t=>A.infer(t,f)),method:m.method,scoreType:'Learned damage score'}}
function repair(m,ref,cand,probe){const e=assess(m,ref,cand,probe),chosen=e.layers.map((v,i)=>v>=m.layerThresholds[i]),w=cand.weights.map((v,i)=>chosen[i<32?0:1]?ref.weights[i]:v);return {model:I.checkpoint(w),selected:chosen,scores:e.layers}}
root.GeneralIntegrity={features,sample,mixed,assess,repair};if(typeof module!=='undefined')module.exports=root.GeneralIntegrity;
})(typeof globalThis!=='undefined'?globalThis:this);
