const assert=require('node:assert/strict'),I=require('../demo/integrity.js'),A=require('../demo/integrity-advanced.js'),M=require('../demo/integrity-model.js'),R=require('../phase9_1/results.json');
assert.equal(M.method,R.selected);
for(const f of R.parity)assert(Math.abs(A.infer(M.detector,f.x)-f.score)<1e-9,'Browser/Python inference mismatch');
const s=I.setup(301),unchanged=A.assess(M,s.base,s.base,s.probe),damaged=A.assess(M,s.base,I.damage(s.base,999,.5),s.probe);
assert(unchanged.features.every(v=>v===0));assert(damaged.score>unchanged.score);
assert.equal(damaged.layers.length,2);assert(damaged.layers.every(v=>v>=0&&v<=1));
assert.equal(R.counts.test.base_models,16);assert.equal(R.counts.test.examples,368);
console.log('Advanced integrity parity, feature extraction and layer scores passed.',unchanged.score,damaged.score);
