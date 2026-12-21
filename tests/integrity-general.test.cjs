const assert=require('node:assert/strict'),I=require('../demo/integrity.js'),A=require('../demo/integrity-advanced.js'),G=require('../demo/integrity-general.js'),M=require('../demo/integrity-general-model.js'),R=require('../phase9_2/results.json'),P=require('../phase9_3/results.json'),D=require('../phase9_4/results.json');
for(const p of R.parity){assert(Math.abs(A.infer(M.detector,p.x)-p.score)<1e-9);for(let i=0;i<2;i++)assert(Math.abs(A.infer(M.layers[i],p.x)-p.layers[i])<1e-9)}
const s=I.setup(301),a=G.mixed(s,988,1,'noise',.2),b=G.repair(M,s.base,a.model,s.probe);
assert.deepEqual(b.selected,[false,true]);assert.deepEqual(b.model.weights,a.approved.weights);assert.notDeepEqual(b.model.weights,s.base.weights);assert.deepEqual(b.model.weights.slice(0,32),a.model.weights.slice(0,32));
const bad=G.mixed(s,988,0,'noise',.2),r=G.repair(M,s.base,bad.model,s.probe);assert.notDeepEqual(r.model.weights,bad.approved.weights);assert(P.exact_recoveries<P.cases);assert(D.dataset.examples===357);
assert(G.features(s.base,s.base,s.probe).every(Number.isFinite));console.log('Generalization parity, selective repair success and failure, real-data benchmark checks passed.');
