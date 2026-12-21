/* Local ML security workbench. Numeric binary CSV only; no remote requests. */
(function(root){
'use strict';
const REG=.012, sig=z=>z>=0?1/(1+Math.exp(-z)):Math.exp(z)/(1+Math.exp(z)), dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0), norm=a=>Math.hypot(...a);
const prob=(w,p)=>sig(dot(w,p.x)), loss=(w,p)=>{const z=dot(w,p.x);return Math.max(0,z)+Math.log1p(Math.exp(-Math.abs(z)))-p.y*z};
const rng=seed=>()=>((seed=(Math.imul(seed,1664525)+1013904223)>>>0)/4294967296);
function shuffled(a,seed){a=a.slice();const r=rng(seed);for(let i=a.length-1;i>0;i--){const j=Math.floor(r()*(i+1));[a[i],a[j]]=[a[j],a[i]]}return a}
function csv(text){
 if(text.length>2000000)throw Error('CSV exceeds the 2 MB limit.');
 const rows=text.replace(/^\uFEFF/,'').trim().split(/\r?\n/).map(l=>l.split(',').map(v=>v.trim()));
 const head=rows.shift();if(!head||head.length<2||head.length>21||head.at(-1)!=='label'||new Set(head).size!==head.length||head.some(v=>!v))throw Error('Use 1–20 unique numeric feature columns, followed by label (0 or 1).');
 if(rows.length<100||rows.length>2500)throw Error('Use 100–2,500 records.');
 return rows.map((r,i)=>{if(r.length!==head.length||r.some(v=>!v||!Number.isFinite(Number(v)))||!['0','1'].includes(r.at(-1)))throw Error('Invalid numeric data at CSV line '+(i+2));return {id:i+1,x:r.slice(0,-1).map(Number),y:Number(r.at(-1))}})
}
function synthetic(n=800){const r=rng(41),normal=()=>Math.sqrt(-2*Math.log(Math.max(1e-10,r())))*Math.cos(2*Math.PI*r());return Array.from({length:n},(_,i)=>{const y=r()<.5?0:1;return {id:i+1,y,x:[1.4*(2*y-1)+.75*normal(),.9*(2*y-1)+.8*normal(),normal(),normal()]}})}
function split(rows){
 const by=[rows.filter(p=>p.y===0),rows.filter(p=>p.y===1)];if(by.some(a=>a.length<20))throw Error('Both classes need at least 20 records.');
 let train=[],aux=[],test=[];
 for(const a of by){const s=shuffled(a,71+a[0].y),n=Math.floor(s.length*.55),m=Math.floor(s.length*.25);train.push(...s.slice(0,n));aux.push(...s.slice(n,n+m));test.push(...s.slice(n+m))}
 // Reference population is frozen from auxiliary records only, never victim training.
 const mean=aux[0].x.map((_,j)=>aux.reduce((s,p)=>s+p.x[j],0)/aux.length);
 const scale=mean.map((v,j)=>Math.sqrt(aux.reduce((s,p)=>s+(p.x[j]-v)**2,0)/aux.length)||1);
 const transform=a=>a.map(p=>({...p,x:[...p.x.map((v,j)=>(v-mean[j])/scale[j]),1]}));
 const result={train:transform(train),aux:transform(aux),test:transform(test),dimensions:mean.length};
 if([...result.train,...result.aux,...result.test].some(p=>p.x.some(v=>!Number.isFinite(v)||Math.abs(v)>1e6)))throw Error('Numeric range is too large. Rescale features before upload.');
 return result
}
function objective(w,rows,h=false){
 const d=w.length,g=w.map(v=>REG*v),H=h?Array.from({length:d},(_,i)=>Array.from({length:d},(_,j)=>i===j?REG:0)):null;let f=REG*dot(w,w)/2;
 for(const p of rows){const q=prob(w,p),e=(q-p.y)/rows.length,k=q*(1-q)/rows.length;f+=loss(w,p)/rows.length;for(let i=0;i<d;i++){g[i]+=e*p.x[i];if(h)for(let j=0;j<d;j++)H[i][j]+=k*p.x[i]*p.x[j]}}return {g,H,f}
}
function solve(a,b){const d=b.length,m=a.map((r,i)=>[...r,b[i]]);for(let k=0;k<d;k++){let best=k;for(let i=k+1;i<d;i++)if(Math.abs(m[i][k])>Math.abs(m[best][k]))best=i;[m[k],m[best]]=[m[best],m[k]];const v=m[k][k];if(!Number.isFinite(v)||Math.abs(v)<1e-15)throw Error('Numerical instability');for(let j=k;j<=d;j++)m[k][j]/=v;for(let i=0;i<d;i++)if(i!==k){const c=m[i][k];for(let j=k;j<=d;j++)m[i][j]-=c*m[k][j]}}return m.map(r=>r[d])}
function fit(rows,start=null,tolerance=1e-9,lazy=false){
 if(rows.length<2)throw Error('Too few training rows');
 let w=start?start.slice():Array(rows[0].x.length).fill(0),s=objective(w,rows),H=null,steps=0,builds=0,refresh=true;
 while(steps<50&&norm(s.g)>tolerance){if(refresh||!lazy){H=objective(w,rows,true).H;builds++}const d=solve(H,s.g);let t=1,nw,ns;do{nw=w.map((v,i)=>v-t*d[i]);ns=objective(nw,rows);if(ns.f<=s.f+1e-13)break;t*=.5}while(t>1e-9);refresh=steps%4===3||norm(ns.g)>.3*norm(s.g)||t<.5;w=nw;s=ns;steps++}
 return {w,steps,builds,residual:norm(s.g)}
}
function metrics(w,rows){return {accuracy:rows.filter(p=>(prob(w,p)>=.5?1:0)===p.y).length/rows.length,loss:rows.reduce((s,p)=>s+loss(w,p),0)/rows.length}}
function detect(rows){
 // Cross-fit prediction inconsistency plus the norm of the curvature-preconditioned loss gradient.
 // No known corruption IDs are used. Rank by the learned model's influence proxy.
 const folds=shuffled(rows,129),scores=[];
 for(let k=0;k<5;k++){const train=folds.filter((_,i)=>i%5!==k),hold=folds.filter((_,i)=>i%5===k),w=fit(train).w,H=objective(w,train,true).H;
 for(const p of hold){const e=prob(w,p)-p.y,d=solve(H,p.x.map(v=>v*e));scores.push({id:p.id,score:norm(d),loss:loss(w,p)})}}
 return scores.sort((a,b)=>b.score-a.score||a.id-b.id)
}
function auc(pos,neg){let wins=0;for(const x of pos)for(const y of neg)wins+=x>y?1:x===y?.5:0;return wins/(pos.length*neg.length)}
function attackFeatures(w,p){const q=prob(w,p),correct=p.y?q:1-q;return [Math.log(Math.max(1e-12,correct)),Math.abs(q-.5),p.y,1]}
function learnAttack(aux){
 // Training labels describe membership in shadow models, not the victim.
 const examples=[];for(let i=0;i<8;i++){const s=shuffled(aux,91+i),cut=Math.floor(s.length/2),members=s.slice(0,cut),non=s.slice(cut),w=fit(members).w;for(const [set,y] of [[members,1],[non,0]])for(const p of set)examples.push({x:attackFeatures(w,p),y})}
 return fit(examples).w
}
function privacy(attack,w,members,non){if(!members.length||!non.length)return null;return auc(members.map(p=>sig(dot(attack,attackFeatures(w,p)))),non.map(p=>sig(dot(attack,attackFeatures(w,p)))))}
function recover(active,removed,test,previous){const max=Math.max(...test.map(p=>norm(p.x))),target=4*REG*.002/max;const update=fit(active,previous,target,true),ref=fit(active),gap=Math.max(...test.map(p=>Math.abs(prob(update.w,p)-prob(ref.w,p))));return {update,ref,gap,bound:max*(update.residual+ref.residual)/(4*REG),metrics:metrics(update.w,test),reference:metrics(ref.w,test)}}
function corrupt(rows,percent){const ids=new Set(shuffled(rows,509).slice(0,Math.round(rows.length*percent/100)).map(p=>p.id));return {ids,rows:rows.map(p=>ids.has(p.id)?{...p,y:1-p.y}:p)}}
root.SecurityLab={csv,synthetic,split,fit,metrics,detect,learnAttack,privacy,recover,corrupt,auc,objective,solve,prob,loss,shuffled};if(typeof module!=='undefined')module.exports=root.SecurityLab;
})(typeof globalThis!=='undefined'?globalThis:this);
