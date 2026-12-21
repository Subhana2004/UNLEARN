/* Defensive checkpoint diagnostics: fixed synthetic architecture, no external targets. */
(function(root){
'use strict';
const I=root.IntegrityLab||(typeof require==='function'?require('./integrity.js'):null);
const B=root.BackdoorLab||(typeof require==='function'?require('./backdoor.js'):null);
const mean=a=>a.reduce((s,v)=>s+v,0)/a.length;
const rms=a=>Math.sqrt(mean(a.map(v=>v*v)));
const stats=a=>[mean(a.map(Math.abs)),rms(a),Math.max(...a.map(Math.abs)),mean(a)];
const sorted=a=>a.slice().sort((a,b)=>a-b);
function hidden(w,x){return Array.from({length:8},(_,j)=>Math.tanh(x.reduce((s,v,k)=>s+w[j*3+k]*v,w[24+j])))}
function features(ref,cand,probe){
 const a=ref.weights,b=cand.weights;
 // Sorted neuron responses reduce sensitivity to function-preserving hidden-unit reordering.
 const h=probe.flatMap(p=>{const x=sorted(hidden(a,p.x)),y=sorted(hidden(b,p.x));return y.map((v,j)=>v-x[j])});
 const layer=(lo,hi)=>{const x=sorted(a.slice(lo,hi)),y=sorted(b.slice(lo,hi));return stats(y.map((v,i)=>v-x[i]))};
 return [...I.features(ref,cand,probe),...stats(h),...layer(0,32),...layer(32,41)];
}
function tree(t,x){let i=0;while(t[i][0]>=0){const [f,th,l,r]=t[i];i=Math.fround(x[f])<=th?l:r}return t[i][1]}
function infer(m,x){
 if(m.type==='forest')return mean(m.trees.map(t=>tree(t,x)));
 if(m.type==='logistic'){const z=m.bias+m.coef.reduce((s,v,i)=>s+v*(x[i]-m.center[i])/m.scale[i],0);return 1/(1+Math.exp(-z))}
 if(m.type==='boost'){const z=m.bias+m.rate*m.trees.reduce((s,t)=>s+tree(t,x),0);return 1/(1+Math.exp(-z))}
 if(m.type==='autoencoder'){const z=x.map((v,i)=>(v-m.center[i])/m.scale[i]);let a=z;for(let l=0;l<m.weights.length;l++){a=m.biases[l].map((v,j)=>{const q=v+a.reduce((s,u,i)=>s+u*m.weights[l][i][j],0);return l===m.weights.length-1?q:Math.tanh(q)})}return mean(z.map((v,i)=>(v-a[i])**2))}
 throw Error('Unknown detector');
}
function assess(artifact,ref,cand,probe){const f=features(ref,cand,probe);return {score:infer(artifact.detector,f),features:f,layers:artifact.layers.map(m=>infer(m,f)),method:artifact.method,scoreType:artifact.detector.type==='autoencoder'?'Reconstruction error':'Learned damage score'}}
root.AdvancedIntegrity={features,infer,assess};if(typeof module!=='undefined')module.exports=root.AdvancedIntegrity;
})(typeof globalThis!=='undefined'?globalThis:this);
