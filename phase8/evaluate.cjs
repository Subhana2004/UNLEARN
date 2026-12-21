const B=require('../demo/backdoor.js');
const trials=[83,84,85,86,87].map(seed=>{const data=B.generate(seed),model=B.train(data.training),clusters=B.scan(data.training,model,data.trusted);return {seed,clusters:clusters.map(({ids,...g})=>g),result:B.repair(data,model,clusters[0].ids)}});
const data=B.generate(83,false),model=B.train(data.training),clusters=B.scan(data.training,model,data.trusted);
const control={seed:83,clusters:clusters.map(({ids,...g})=>g),result:B.repair(data,model,clusters[0].ids)};
const mean=(f)=>trials.reduce((sum,t)=>sum+f(t.result),0)/trials.length;
console.log(JSON.stringify({scope:'Five fixed-seed synthetic trials; highest learned-disagreement cluster selected for benchmarking. Clean control forces removal only to demonstrate risk.',trials,control,averages:{attackBefore:mean(r=>r.before.attackSuccess),attackAfter:mean(r=>r.after.attackSuccess),cleanAccuracyBefore:mean(r=>r.before.accuracy),cleanAccuracyAfter:mean(r=>r.after.accuracy),precision:mean(r=>r.precision),recall:mean(r=>r.recall)}},null,2))
