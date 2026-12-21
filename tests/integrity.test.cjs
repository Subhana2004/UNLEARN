const assert=require('node:assert/strict'),I=require('../demo/integrity.js');
(async()=>{const s=I.setup(301),base=await I.fingerprint(s.base),copy=I.parse(JSON.stringify(s.base)),changed=I.damage(s.base,999,.5);
assert.equal(await I.fingerprint(copy),base);assert.notEqual(await I.fingerprint(changed),base);assert.notEqual(await I.fingerprint(s.revision),base);
assert.throws(()=>I.parse('{"architecture":"other","weights":[]}'));assert.throws(()=>I.parse(JSON.stringify({...s.base,code:'malicious'})));assert.throws(()=>I.checkpoint([...s.base.weights.slice(1),NaN]));
const detector=I.trainDetector(I.TRAIN_SEEDS),results=I.benchmark(detector);assert.equal(results.testExamples,54);assert(results.auc>.5&&results.auc<=1);assert.equal(results.tp+results.fp+results.fn+results.tn,54);
const a=I.score(detector,s.base,copy,s.probe);assert(a.features.every(v=>v===0));const b=I.score(detector,s.base,changed,s.probe);assert(b.features[0]>0);assert.equal(await I.fingerprint(s.base),base);
console.log('Checkpoint parsing, SHA-256 comparison, held-out detector evaluation and rollback identity passed. AUC',results.auc.toFixed(4))})().catch(e=>{console.error(e);process.exitCode=1});
