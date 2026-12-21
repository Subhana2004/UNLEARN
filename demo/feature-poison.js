/* Auxiliary-trained contextual reconstruction features for defensive measurement-corruption ranking. */
(function(root){
'use strict';
const S=root.SecurityLab||(typeof require==='function'?require('./security-lab.js'):null),P=root.PoisonDetector||(typeof require==='function'?require('./poison-detector.js'):null),A=root.AdvancedIntegrity||(typeof require==='function'?require('./integrity-advanced.js'):null);
const mean=a=>a.reduce((s,v)=>s+v,0)/a.length,quant=(a,q)=>a.slice().sort((a,b)=>a-b)[Math.min(a.length-1,Math.floor(q*(a.length-1)))];
const dot=(a,b)=>a.reduce((s,v,i)=>s+v*b[i],0),dist=(a,b)=>mean(a.map((v,i)=>(v-b[i])**2));
function context(aux,d){
 const center=Array.from({length:d},(_,j)=>mean(aux.map(p=>p.x[j]))),scale=center.map((v,j)=>Math.sqrt(mean(aux.map(p=>(p.x[j]-v)**2)))||1);
 const z=p=>p.x.slice(0,d).map((v,j)=>(v-center[j])/scale[j]),zs=aux.map(z);
 // Learn regularized conditional feature predictors on auxiliary records only.
 const regress=Array.from({length:d},(_,j)=>{
  const X=zs.map(v=>[...v.filter((_,k)=>k!==j),1]),H=Array.from({length:d},(_,a)=>Array.from({length:d},(_,b)=>mean(X.map(v=>v[a]*v[b]))+(a===b?.015:0))),g=Array.from({length:d},(_,a)=>mean(X.map((v,i)=>v[a]*zs[i][j]))),w=S.solve(H,g);
  const errors=X.map((v,i)=>Math.abs(zs[i][j]-dot(w,v))),rscale=Math.sqrt(mean(errors.map(v=>v*v)))||1;
  return {w,rscale,errors:errors.slice().sort((a,b)=>a-b)};
 });
 const rank=(a,v)=>{let lo=0,hi=a.length;while(lo<hi){const m=(lo+hi)>>1;if(a[m]<=v)lo=m+1;else hi=m}return lo/a.length};
 const absMarg=Array.from({length:d},(_,j)=>zs.map(v=>Math.abs(v[j])).sort((a,b)=>a-b));
 const neighborScores=zs.map((v,i)=>Math.sqrt(mean(zs.map((u,k)=>k===i?Infinity:dist(v,u)).sort((a,b)=>a-b).slice(0,Math.min(5,zs.length-1))))).sort((a,b)=>a-b);
 return p=>{
  const v=z(p),er=regress.map((r,j)=>Math.abs(v[j]-dot(r.w,[...v.filter((_,k)=>k!==j),1]))),norm=er.map((v,j)=>v/regress[j].rscale),tail=er.map((v,j)=>rank(regress[j].errors,v)),marg=v.map((v,j)=>rank(absMarg[j],Math.abs(v)));
  const nn=zs.map(u=>dist(v,u)).sort((a,b)=>a-b),near=Math.sqrt(mean(nn.slice(0,Math.min(5,nn.length))));
  return [mean(norm),Math.max(...norm),quant(norm,.75),mean(tail),Math.max(...tail),mean(marg),Math.max(...marg),near,rank(neighborScores,near),Math.sqrt(mean(v.map(x=>x*x))),Math.max(...v.map(Math.abs))];
 }
}
function extract(rows,aux,old){
 const d=rows[0].x.length-1,f=context(aux,d),classContext=[0,1].map(y=>context(aux.filter(p=>p.y===y),d)),map=new Map(rows.map(p=>[p.id,p]));
 return P.extract(rows,aux).map(p=>{const r=map.get(p.id),base=A.infer(old.detector,p.x),all=f(r),own=classContext[r.y](r),other=classContext[1-r.y](r);return {...p,oldScore:base,x:[...p.x,base,...all,...own,...other,own[0]-other[0],own[7]-other[7]]}});
}
function rank(rows,aux,old,artifact){return extract(rows,aux,old).map(p=>({...p,score:A.infer(artifact.detector,p.x)})).sort((a,b)=>b.score-a.score||a.id-b.id)}
root.FeaturePoison={context,extract,rank};if(typeof module!=='undefined')module.exports=root.FeaturePoison;
})(typeof globalThis!=='undefined'?globalThis:this);
