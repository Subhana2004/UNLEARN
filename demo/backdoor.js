/* Defensive evaluation on an isolated, entirely synthetic binary task. */
(function(root){
'use strict';
const D=3,H=8,L2=.008,N=H*D+H+H+1;
const rng=seed=>()=>((seed=(Math.imul(seed,1664525)+1013904223)>>>0)/4294967296);
const sigmoid=z=>z>=0?1/(1+Math.exp(-z)):Math.exp(z)/(1+Math.exp(z));
const mean=a=>a.reduce((s,v)=>s+v,0)/a.length;
function shuffle(rows,seed){const r=rng(seed),a=rows.slice();for(let i=a.length-1;i>0;i--){const j=Math.floor(r()*(i+1));[a[i],a[j]]=[a[j],a[i]]}return a}
function generate(seed=83,poisoned=true){
 const r=rng(seed),normal=()=>Math.sqrt(-2*Math.log(Math.max(1e-9,r())))*Math.cos(2*Math.PI*r());
 function rows(n,offset){return Array.from({length:n},(_,i)=>{const y=r()<.5?0:1,sign=2*y-1;return {id:offset+i,y,x:[sign*1.3+normal()*.65,sign*.9+normal()*.75,r()<.07?1:0]}})}
 const clean=rows(600,1),trusted=rows(240,1001),test=rows(300,2001);
 const chosen=poisoned?shuffle(clean.filter(p=>p.y===0),seed+12).slice(0,90):[],ids=new Set(chosen.map(p=>p.id));
 const training=clean.map(p=>ids.has(p.id)?{id:p.id,y:1,x:[p.x[0],p.x[1],1]}:p);
 const challenge=test.filter(p=>p.y===0).map(p=>({...p,x:[p.x[0],p.x[1],1]}));
 return {clean,training,trusted,test,challenge,ids};
}
function forward(w,x){let z=w[N-1],a=Array(H);for(let j=0;j<H;j++){let h=w[H*D+j];for(let k=0;k<D;k++)h+=w[j*D+k]*x[k];a[j]=Math.tanh(h);z+=w[H*D+H+j]*a[j]}return {a,p:sigmoid(z)}}
function train(rows,seed=7,start=null,epochs=220){
 const rand=rng(seed),w=start?start.slice():Array.from({length:N},()=>.5*(rand()-.5));let m=Array(N).fill(0),v=Array(N).fill(0);
 for(let t=1;t<=epochs;t++){const g=w.map(x=>L2*x);for(const p of rows){const {a,p:q}=forward(w,p.x),e=(q-p.y)/rows.length;g[N-1]+=e;for(let j=0;j<H;j++){g[H*D+H+j]+=e*a[j];const dh=e*w[H*D+H+j]*(1-a[j]*a[j]);g[H*D+j]+=dh;for(let k=0;k<D;k++)g[j*D+k]+=dh*p.x[k]}}
 for(let i=0;i<N;i++){m[i]=.9*m[i]+.1*g[i];v[i]=.999*v[i]+.001*g[i]*g[i];w[i]-=.025*(m[i]/(1-.9**t))/(Math.sqrt(v[i]/(1-.999**t))+1e-8)}}
 return w
}
const dist=(a,b)=>a.reduce((s,x,i)=>s+(x-b[i])**2,0);
function kmeans(points){
 // Two learned centroids per observed class; choose best objective over seeded restarts.
 let best;
 for(let run=0;run<5;run++){const rnd=rng(101+run),first=points[Math.floor(rnd()*points.length)],ds=points.map(p=>dist(p,first)),total=ds.reduce((a,b)=>a+b,0);let k=rnd()*total,index=ds.findIndex(v=>(k-=v)<=0);if(index<0)index=points.length-1;let c=[first.slice(),points[index].slice()],labels=[];
 for(let t=0;t<60;t++){const assign=points.map(p=>dist(p,c[0])<=dist(p,c[1])?0:1);if(labels.length&&assign.every((v,i)=>v===labels[i]))break;labels=assign;c=c.map((old,j)=>{const group=points.filter((_,i)=>labels[i]===j);return group.length?old.map((_,i)=>mean(group.map(p=>p[i]))):old})}
 const cost=points.reduce((s,p,i)=>s+dist(p,c[labels[i]]),0);if(!best||cost<best.cost)best={labels,cost,centroids:c};
 }return best
}
function scan(training,model,trusted){
 // Learned independent reference measures label disagreement, without access to known poison IDs.
 const reference=train(trusted,19),groups=[];
 for(const label of [0,1]){const subset=training.filter(p=>p.y===label);if(subset.length<2)continue;
 const acts=subset.map(p=>forward(model,p.x).a),fit=kmeans(acts);
 for(let j=0;j<2;j++){const records=subset.filter((_,i)=>fit.labels[i]===j);if(!records.length)continue;const disagreement=mean(records.map(p=>{const q=forward(reference,p.x).p;return label?1-q:q}));groups.push({key:label+'-'+j,label,ids:records.map(p=>p.id),count:records.length,disagreement})}}
 return groups.sort((a,b)=>b.disagreement-a.disagreement)
}
function evaluate(w,data){return {accuracy:mean(data.test.map(p=>Number((forward(w,p.x).p>=.5)===Boolean(p.y)))),attackSuccess:mean(data.challenge.map(p=>Number(forward(w,p.x).p>=.5)))}}
function repair(data,model,ids){const selected=new Set(ids),retained=data.training.filter(p=>!selected.has(p.id));if(!retained.length||new Set(retained.map(p=>p.y)).size<2)throw Error('Both classes must remain.');
 const updated=train(retained,7,model,220),fresh=train(retained,7,null,220),clean=train(data.clean,7,null,220);
 const hits=ids.filter(id=>data.ids.has(id)).length,fp=ids.length-hits;
 return {before:evaluate(model,data),after:evaluate(updated,data),fresh:evaluate(fresh,data),clean:evaluate(clean,data),excluded:ids.filter(id=>!retained.some(p=>p.id===id)).length,selected:ids.length,hits,fp,missed:data.ids.size-hits,totalPoison:data.ids.size,precision:ids.length?hits/ids.length:0,recall:data.ids.size?hits/data.ids.size:null,gap:Math.max(...data.test.map(p=>Math.abs(forward(updated,p.x).p-forward(fresh,p.x).p))),attackGap:Math.max(...data.challenge.map(p=>Math.abs(forward(updated,p.x).p-forward(fresh,p.x).p)))}
}
root.BackdoorLab={generate,train,scan,evaluate,repair,predict:(w,x)=>forward(w,x).p};if(typeof module!=='undefined')module.exports=root.BackdoorLab;
})(typeof globalThis!=='undefined'?globalThis:this);
