/* Controlled offline measurement/label corruption, independent dataset seeds. */
'use strict';
const S=require('../demo/security-lab.js'),F=require('../demo/feature-poison.js'),M=require('../demo/poison-model.js'),U=require('../phase11/evaluate.cjs'),V=require('../phase11_1/evaluate.cjs');
const rng=seed=>()=>((seed=(Math.imul(seed,1664525)+1013904223)>>>0)/4294967296);
function dataset(seed,n=560){
 const r=rng(seed),normal=()=>Math.sqrt(-2*Math.log(Math.max(1e-9,r())))*Math.cos(2*Math.PI*r()),d=3+seed%5,shift=.65+(seed%7)*.13,noise=.75+(seed%3)*.15;
 // Include both independent-noise and correlated sensor populations; held-out seeds share neither rows nor fits.
 return S.split(Array.from({length:n},(_,id)=>{const y=Number(r()<.5),s=2*y-1,t=normal(),x=Array.from({length:d},(_,j)=>j===0?shift*s+noise*t:j===1?.65*s+.45*t+noise*normal():seed%2?.65*t+.55*normal():normal());return {id:id+1,x,y}}));
}
function example(d,kind,seed,ratio,split,domain='synthetic'){
 const random=rng(seed+99),n=Math.round(d.train.length*ratio),ref=S.fit(d.aux).w;
 const pool=kind==='ambiguous'?d.train.slice().sort((a,b)=>Math.abs(S.prob(ref,a)-.5)-Math.abs(S.prob(ref,b)-.5)).slice(0,2*n):d.train,ids=new Set(S.shuffled(pool,seed+31).slice(0,n).map(p=>p.id));
 const rows=d.train.map(p=>{if(!ids.has(p.id))return p;
  if(['random','ambiguous'].includes(kind))return {...p,y:1-p.y};
  const width=p.x.length-1,axis=Math.floor(random()*width),sign=random()<.5?-1:1;
  return {...p,x:p.x.map((v,i)=>i===width?v:kind==='measurement'?v+(random()-.5)*.7:kind==='sparse'?v+(i===axis?sign*1.5:0):kind==='shift'?v+sign*.9:kind==='scale'?v*1.8:v)};
 });
 const ranked=F.extract(rows,d.aux,M),features=ranked.map(p=>({id:p.id,x:p.x,truth:Number(ids.has(p.id)),old:p.oldScore,outlier:p.outlier}));
 return {domain,split,kind,seed,ratio,features};
}
function generate(){
 const output=[];
 for(const [split,start,count] of [['train',16001,16],['validation',17001,8],['test',18001,12]])for(let seed=start;seed<start+count;seed++){
  const d=dataset(seed);
  for(const kind of ['measurement','sparse','shift','random','ambiguous','clean',...(split==='test'?['scale']:[])])output.push(example(d,kind,seed,kind==='clean'?0:.08+.04*(seed%4),split));
  console.error(split,seed)
 }
 if(process.argv.length>=5){
  const t=U.parse(process.argv[2],'train'),v=U.parse(process.argv[3],'test'),c=V.readInput(process.argv[4]);
  for(const [domain,d] of [['UNSW-NB15',U.prepare(t.rows,v.rows)],['CIC-IDS2017',U.prepare(c.train,c.test)]])for(const kind of ['measurement','sparse','shift','scale','random','ambiguous','clean'])for(const seed of (kind==='clean'?[11]:[11,22,33]))output.push(example(d,kind,seed,kind==='clean'?0:.15,'external',domain));
 }
 return output
}
if(require.main===module)console.log(JSON.stringify(generate()));
module.exports={dataset,example};
