const I=require('../demo/integrity.js'),B=require('../demo/backdoor.js'),A=require('../demo/integrity-advanced.js');
const rng=seed=>()=>((seed=(Math.imul(seed,1664525)+1013904223)>>>0)/4294967296);
function cases(seed, split){
 const s=I.setup(seed),d=B.generate(seed,false),r=rng(seed+9000),out=[];
 function add(kind,truth,model,layers=[0,0],ood=false){out.push({seed,split,kind,truth,layers,ood,x:A.features(s.base,model,s.probe),accuracy:I.accuracy(model,s.probe)});}
 add('unchanged',0,s.base);
 add('authorized fine-tune',0,s.revision);
 add('authorized fresh retrain',0,I.checkpoint(B.train(d.training,seed+171,null,120)));
 for(const k of [10,100])add('authorized rounding',0,I.checkpoint(s.base.weights.map(v=>Math.round(v*k)/k)));
 const w=s.base.weights.slice();for(let i=0;i<8;i++){const j=7-i;for(let k=0;k<3;k++)w[i*3+k]=s.base.weights[j*3+k];w[24+i]=s.base.weights[24+j];w[32+i]=s.base.weights[32+j]}
 add('equivalent neuron reorder',0,I.checkpoint(w));
 // Mix benign fine-tuning and rounding with small, moderate and larger synthetic damage.
 for(const mag of [.015,.04,.1,.25,.5])for(const loc of [0,1,2]){
  const w=s.base.weights.slice(),lo=loc===1?32:0,hi=loc===0?32:41;
  for(let i=lo;i<hi;i++)w[i]+=(r()-.5)*2*mag;
  add('random parameter damage',1,I.checkpoint(w),[Number(loc!==1),Number(loc!==0)]);
 }
 // Only the final test set contains this distinct fault family.
 if(split==='test')for(const loc of [0,1]){
  const w=s.base.weights.slice(),lo=loc?32:0,hi=loc?41:32;
  for(let i=lo;i<hi;i++)if(r()<.25)w[i]=0;
  if(w.every((v,i)=>v===s.base.weights[i]))w[lo]=0;
  add('missing parameter values',1,I.checkpoint(w),[Number(!loc),Number(!!loc)],true);
 }
 return out;
}
const rows=[];for(const [split,start,count] of [['train',1001,32],['validation',2001,12],['test',3001,16]])for(let seed=start;seed<start+count;seed++)rows.push(...cases(seed,split));
console.log(JSON.stringify(rows));
