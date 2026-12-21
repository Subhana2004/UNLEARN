'use strict';
const test=require('node:test'),assert=require('node:assert/strict'),fs=require('node:fs'),path=require('node:path'),crypto=require('node:crypto');
const C=require('../demo/poison-confidence.js'),m=require('../demo/poison-confidence-model.js'),r=require('../phase11_2/results.json');
test('frozen detector artifact and learned calibration',()=>{
 assert.equal(m.detectorSha256,crypto.createHash('sha256').update(fs.readFileSync(path.join(__dirname,'../demo/poison-model.js'))).digest('hex'));
 assert.deepEqual(m,r.artifact);assert.ok(m.coef>0&&m.scale>0&&m.cleanUpper>m.poisonLower);
 const decisions=Array.from({length:1001},(_,i)=>C.classify(i/1000,m));
 assert.ok(decisions.some(p=>p.decision==='Uncertain'));assert.ok(decisions.some(p=>p.decision==='Likely poisoned'));assert.ok(decisions.some(p=>p.decision==='Likely clean'));
 for(let i=1;i<decisions.length;i++)assert.ok(decisions[i].probability>=decisions[i-1].probability);
 assert.equal(C.classify(NaN,m).decision,'Uncertain');
});
test('all selected, clear and uncertain cases accounted for; recovery and held-out comparison',()=>{
 for(const d of [r.syntheticTest,r.unsw,r.cic])for(const v of d.per){
  assert.equal(v.selected+v.clear+v.uncertain,v.n);assert.equal(v.tp+v.falseClean+v.uncertainPoison,v.positives);
  assert.equal(v.tp+v.fp,v.selected);assert.equal(v.forcedTP+v.forcedFP,v.forced);
  assert.equal(v.selective.excluded,v.selected);assert.equal(v.baseline.excluded,v.forced);
  assert.ok(v.selective.gap<=v.selective.bound+1e-9);assert.ok(v.baseline.gap<=v.baseline.bound+1e-9);
  for(const t of [v.rawBrier,v.calBrier])assert.ok(t>=0&&t<=1);
 }
 assert.equal(r.syntheticTest.per.length,60);assert.equal(r.unsw.per.length,13);assert.equal(r.cic.per.length,13);
 assert.ok(r.seeds.fit[1]<r.seeds.calibration[0]&&r.seeds.calibration[1]<r.seeds.test[0]);
});
