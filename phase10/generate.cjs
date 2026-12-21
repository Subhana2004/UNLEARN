/* Offline simulation; only labels used to score detector performance, never as detector inputs. */
const S=require('../demo/security-lab.js'),P=require('../demo/poison-detector.js');
const rng=seed=>()=>((seed=(Math.imul(seed,1664525)+1013904223)>>>0)/4294967296);
function dataset(seed,n=560){
 const r=rng(seed),normal=()=>Math.sqrt(-2*Math.log(Math.max(1e-9,r())))*Math.cos(2*Math.PI*r()),d=3+seed%5,shift=.65+(seed%7)*.13,noise=.75+(seed%3)*.15;
 return Array.from({length:n},(_,id)=>{const y=Number(r()<.5),s=2*y-1,t=normal(),x=Array.from({length:d},(_,j)=>j===0?shift*s+noise*t:j===1?.65*s+.45*t+noise*normal():normal());return {id:id+1,x,y}})
}
function simulate(d,kind,seed){
 const r=rng(seed+99),ratio=.08+.04*(seed%4),size=Math.round(d.train.length*ratio);
 let selected=S.shuffled(d.train,seed+31).slice(0,size);
 // Boundary cases are a controlled difficult annotation-noise scenario, not an optimized external attack.
 if(kind==='ambiguous'){const w=S.fit(d.aux).w;selected=d.train.slice().sort((a,b)=>Math.abs(S.prob(w,a)-.5)-Math.abs(S.prob(w,b)-.5)).slice(0,size)}
 if(kind==='clean')selected=[];
 const ids=new Set(selected.map(p=>p.id));
 const rows=d.train.map(p=>{if(!ids.has(p.id))return p;if(kind==='measurement')return {...p,x:p.x.map((v,i)=>i===p.x.length-1?v:v+(r()-.5)*.7)};if(kind==='mixed')return {...p,y:1-p.y,x:p.x.map((v,i)=>i===p.x.length-1?v:v+(r()-.5)*.35)};return {...p,y:1-p.y}});
 return {rows,ids}
}
const cases=[];
for(const [split,start,count] of [['train',10001,24],['validation',11001,8],['test',12001,12]])for(let seed=start;seed<start+count;seed++){
 const d=S.split(dataset(seed)),kinds=['random','ambiguous','measurement','clean',...(split==='test'?['mixed']:[])];
 for(const kind of kinds){const {rows,ids}=simulate(d,kind,seed),features=P.extract(rows,d.aux).map(p=>({id:p.id,x:p.x,outlier:p.outlier,influence:p.influence,truth:Number(ids.has(p.id))}));cases.push({seed,split,kind,features,...(split==='test'?{rows,test:d.test,cleanTrain:d.train}:{} )})}
}
console.log(JSON.stringify(cases));
