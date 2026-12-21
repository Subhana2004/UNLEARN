'use strict';
const test=require('node:test'),assert=require('node:assert/strict'),crypto=require('node:crypto'),fs=require('node:fs'),path=require('node:path');
const F=require('../demo/feature-poison.js'),M=require('../demo/poison-model.js'),A=require('../demo/integrity-advanced.js'),model=require('../demo/feature-poison-model.js'),r=require('../phase11_3/results.json'),S=require('../demo/security-lab.js');
test('contextual forest frozen-base identity and exported Python parity',()=>{
 assert.equal(model.baseModelSha256,crypto.createHash('sha256').update(fs.readFileSync(path.join(__dirname,'../demo/poison-model.js'))).digest('hex'));assert.equal(model.method,r.selected);assert.equal(model.featureCount,50);
 for(const p of r.parity){assert.equal(p.x.length,50);assert.ok(Math.abs(A.infer(model.detector,p.x)-p.score)<1e-9)}
});
test('contextual evidence finite and independent of ground truth annotations',()=>{
 const d=S.split(S.synthetic(200)),a=F.rank(d.train,d.aux,M,model),b=F.rank(d.train.map(p=>({...p,truth:1})),d.aux,M,model);
 assert.equal(a.length,d.train.length);assert.deepEqual(a,b);
 assert.ok(a.every(p=>p.x.length===50&&p.x.every(Number.isFinite)&&p.score>=0&&p.score<=1));
});
test('paired evaluation accounting and untouched scaling family',()=>{
 assert.equal(r.counts.train.seeds,16);assert.equal(r.counts.validation.seeds,8);assert.equal(r.counts.test.seeds,12);
 for(const methods of [r.validation,r.test,...Object.values(r.external)])for(const data of Object.values(methods))for(const v of Object.values(data)){
  assert.ok(v.tp<=v.positive);assert.ok(v.fp>=0);if(v.positive)assert.equal(v.recall,v.tp/v.positive);else assert.equal(v.recall,null);
  assert.ok(v.precision>=0&&v.precision<=1);
 }
 assert.ok(!r.validation[r.selected].scale);assert.ok(r.test[r.selected].scale);
});
