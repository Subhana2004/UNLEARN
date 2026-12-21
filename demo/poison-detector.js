/* Local defensive ranking on numeric binary models. No access to evaluation poison labels. */
(function(root){
'use strict';
const S=root.SecurityLab||(typeof require==='function'?require('./security-lab.js'):null),A=root.AdvancedIntegrity||(typeof require==='function'?require('./integrity-advanced.js'):null);
const mean=a=>a.reduce((s,v)=>s+v,0)/a.length;
const dot=(a,b)=>a.reduce((s,v,i)=>s+v*b[i],0),norm=x=>Math.sqrt(dot(x,x)),sig=x=>1/(1+Math.exp(-Math.max(-40,Math.min(40,x))));
const rng=seed=>()=>((seed=(Math.imul(seed,1664525)+1013904223)>>>0)/4294967296);
const distance=(a,b)=>a.slice(0,-1).reduce((s,v,i)=>s+(v-b[i])**2,0);
function embedding(aux){
 // Independently trained small neural reference; labels in auxiliary data are not assumed verified.
 const r=rng(733),d=aux[0].x.length,h=6,w=Array.from({length:h},()=>Array.from({length:d},()=>.15*(r()-.5))),v=Array.from({length:h},()=>.15*(r()-.5));let bias=0;
 const act=x=>w.map(t=>Math.tanh(dot(t,x)));
 for(let epoch=0;epoch<100;epoch++){
  const gw=w.map(t=>t.map(z=>.006*z)),gv=v.map(z=>.006*z);let gb=0;
  for(const p of aux){const a=act(p.x),e=(sig(dot(v,a)+bias)-p.y)/aux.length;gb+=e;for(let j=0;j<h;j++){gv[j]+=e*a[j];const z=e*v[j]*(1-a[j]*a[j]);for(let k=0;k<d;k++)gw[j][k]+=z*p.x[k]}}
  for(let j=0;j<h;j++){v[j]-=.18*gv[j];for(let k=0;k<d;k++)w[j][k]-=.18*gw[j][k]}bias-=.18*gb;
 }
 return {act,prob:x=>sig(dot(v,act(x))+bias)};
}
function clusters(points,k=2){
 let cent=[points[0].slice(),points.reduce((best,p)=>norm(p.map((v,i)=>v-points[0][i]))>norm(best.map((v,i)=>v-points[0][i]))?p:best,points[0]).slice()];
 const dist=(a,b)=>dot(a.map((v,i)=>v-b[i]),a.map((v,i)=>v-b[i]));
 for(let i=0;i<20;i++){const groups=[[],[]];for(const p of points)groups[dist(p,cent[0])<=dist(p,cent[1])?0:1].push(p);cent=cent.map((a,j)=>groups[j].length?a.map((_,l)=>mean(groups[j].map(p=>p[l]))):a)}
 return x=>Math.min(...cent.map(c=>Math.sqrt(dist(x,c))));
}
function extract(rows,aux){
 if(rows.length<12||new Set(rows.map(p=>p.y)).size!==2||new Set(aux.map(p=>p.y)).size!==2)throw Error('Both classes must remain in training and auxiliary data.');
 const ref=S.fit(aux).w,E=embedding(aux),repr=aux.map(p=>({y:p.y,a:E.act(p.x),x:p.x})),by=[0,1].map(y=>clusters(repr.filter(p=>p.y===y).map(p=>p.a)));
 const shuffled=S.shuffled(rows,129),out=[];
 for(let k=0;k<5;k++){
  const fit=shuffled.filter((_,i)=>i%5!==k),hold=shuffled.filter((_,i)=>i%5===k),w=S.fit(fit).w,H=S.objective(w,fit,true).H;
  const g=w.map((_,j)=>mean(aux.map(p=>(S.prob(w,p)-p.y)*p.x[j]))); // unregularized auxiliary loss
  for(const p of hold){
   const q=S.prob(w,p),err=q-p.y,grad=p.x.map(v=>err*v),pre=S.solve(H,grad),a=E.act(p.x);
   const neighbors=repr.map(z=>({y:z.y,d:distance(p.x,z.x)})).sort((a,b)=>a.d-b.d).slice(0,Math.min(9,repr.length));
   const refq=S.prob(ref,p),nnq=E.prob(p.x),own=by[p.y](a),other=by[1-p.y](a),outlier=Math.sqrt(mean(neighbors.map(p=>p.d))/Math.max(1,p.x.length-1));
   // Removing p approximates +H^-1 grad/n; a negative dot means a decrease in auxiliary loss.
   const f=[Math.abs(err),S.loss(w,p),norm(grad)/Math.sqrt(p.x.length),Math.log1p(norm(pre)), -dot(g,pre),Math.abs(refq-p.y),Math.abs(nnq-p.y),mean(neighbors.map(z=>Number(z.y!==p.y))),own,other,own-other,outlier,Math.abs(q-refq),Math.abs(nnq-refq)];
   out.push({id:p.id,x:f,loss:f[1],outlier,influence:norm(pre)});
  }
 }
 return out;
}
function rank(rows,aux,artifact){
 return extract(rows,aux).map(p=>({...p,score:A.infer(artifact.detector,p.x)})).sort((a,b)=>b.score-a.score||a.id-b.id);
}
root.PoisonDetector={extract,rank};if(typeof module!=='undefined')module.exports=root.PoisonDetector;
})(typeof globalThis!=='undefined'?globalThis:this);
