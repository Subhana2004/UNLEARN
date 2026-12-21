const {test}=require('node:test'),assert=require('node:assert/strict');
const A=require('../demo/signed-audit.js');
test('all three report types verify; trusted reference is optional but not implied',async()=>{
 const signer=await A.createSigner();
 for(const type of ['poisoning-recovery','backdoor-recovery','model-integrity']){
  const report=await signer.sign(type,{excludedIds:[4,9],metrics:{accuracy:.94},scope:'experimental'});
  const untrusted=await A.verify(report);assert.equal(untrusted.valid,true);assert.equal(untrusted.anchored,false);
  const trusted=await A.verify(JSON.parse(JSON.stringify(report,null,2)),signer.fingerprint);assert.equal(trusted.valid,true);assert.equal(trusted.anchored,true);
  const reordered={...report,payload:{scope:'experimental',metrics:{accuracy:.94},excludedIds:[4,9]}};
  assert.equal((await A.verify(reordered,signer.fingerprint)).anchored,true);
 }
});
test('changed metrics, records, metadata, signature and extra envelope fields fail',async()=>{
 const signer=await A.createSigner(),r=await signer.sign('poisoning-recovery',{excludedIds:[9],metrics:{accuracy:.82}});
 for(const changed of [
  {...r,payload:{...r.payload,metrics:{accuracy:.99}}},
  {...r,payload:{...r.payload,excludedIds:[8]}},
  {...r,type:'backdoor-recovery'},
  {...r,createdAt:'2020-01-01T00:00:00Z'},
  {...r,signature:(r.signature[0]==='0'?'1':'0')+r.signature.slice(1)},
  {...r,fingerprint:'0'.repeat(64)},
  {...r,success:true},
  {...r,publicKey:'0'.repeat(182)},
  {payload:r.payload},null
 ])assert.equal((await A.verify(changed,signer.fingerprint)).valid,false);
});
test('report replacement with a new key is caught by an independently saved fingerprint',async()=>{
 const a=await A.createSigner(),b=await A.createSigner();
 const forged=await b.sign('model-integrity',{accuracy:1});
 assert.equal((await A.verify(forged)).valid,true);
 const checked=await A.verify(forged,a.fingerprint);
 assert.equal(checked.valid,true);assert.equal(checked.anchored,false);assert.equal(checked.keyMismatch,true);
 assert.equal((await A.verify(forged,'invalid')).valid,false);
});
