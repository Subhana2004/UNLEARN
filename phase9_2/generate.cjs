const I=require('../demo/integrity.js'),B=require('../demo/backdoor.js'),A=require('../demo/integrity-advanced.js'),G=require('../demo/integrity-general.js'),old=require('../demo/integrity-model.js');
function cases(seed,split){
 const s=I.setup(seed),d=B.generate(seed,false),out=[];
 function add(kind,truth,model,layers=[0,0],approved=s.base,ood=false){
 if(truth&&model.weights.every((v,i)=>v===approved.weights[i]))return;
 const x=G.features(s.base,model,s.probe);
 out.push({seed,split,kind,truth,layers,ood,x,old:A.infer(old.detector,x.slice(0,18)),accuracy:I.accuracy(model,s.probe),weights:model.weights,reference:s.base.weights,approved:approved.weights,approvedAccuracy:I.accuracy(approved,s.probe),probe:s.probe});
 }
 add('unchanged',0,s.base);add('fine-tune',0,s.revision);add('fresh retrain',0,I.checkpoint(B.train(d.training,seed+171,null,120)));
 for(const k of [10,100])add('rounding',0,I.checkpoint(s.base.weights.map(v=>Math.round(v*k)/k)));
 for(const loc of [0,1]){const approved=G.mixed(s,seed,loc).approved;add('approved partial revision',0,approved);}
 const w=s.base.weights.slice();for(let i=0;i<8;i++){const j=7-i;for(let k=0;k<3;k++)w[i*3+k]=s.base.weights[j*3+k];w[24+i]=s.base.weights[24+j];w[32+i]=s.base.weights[32+j]}add('equivalent neuron reorder',0,I.checkpoint(w));
 for(const kind of ['noise','missing',...(split==='test'?['scale','sparse']:[])])for(const mag of (kind==='missing'?[.08,.25]:[.035,.15,.4]))for(const loc of [0,1,2]){
 const model=G.sample(s.base,seed*37+loc,kind,loc,mag);add(kind,1,model,[Number(loc!==1),Number(loc!==0)],s.base,['scale','sparse'].includes(kind));
 }
 for(const loc of [0,1])for(const kind of ['noise','missing',...(split==='test'?['scale','sparse']:[])]){
 const q=G.mixed(s,seed*31+loc,loc,kind,.2);add('mixed '+kind,1,q.model,[Number(!loc),Number(!!loc)],q.approved,['scale','sparse'].includes(kind));
 }
 // Only weights/probes needed for a separate repair benchmark on held-out simulations.
 return out.map(r=>split==='test'&&r.kind.startsWith('mixed')?r:(({weights,reference,approved,probe,...rest})=>rest)(r));
}
const rows=[];for(const [split,start,count] of [['train',4001,32],['validation',5001,12],['test',6001,16]])for(let seed=start;seed<start+count;seed++)rows.push(...cases(seed,split));console.log(JSON.stringify(rows));
