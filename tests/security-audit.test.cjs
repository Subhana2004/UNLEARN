const assert=require('node:assert/strict');
const U=require('../demo/engine.js');
const d=U.generate(), w=U.optimize(d.train).w;
const removed=d.train.slice(0,12),active=d.train.slice(12);
assert.equal(U.verifyDeletion(d.train,active,removed).passed,true);
assert.equal(U.verifyDeletion(d.train,d.train,removed).passed,false);
assert.equal(U.verifyDeletion(d.train,active.slice(1),removed).passed,false);
assert.equal(U.verifyDeletion(d.train,active.concat(active[0]),removed).passed,false);
const res=U.unlearn(active,removed,d.test,{one:w,adaptive:w});
assert.ok(Object.values(U.auditPrivacy(w,res.adaptive.w,res.reference.w,removed,d.test)).every(v=>v>=0&&v<=1));
assert.equal(U.auc([1],[1]),.5);
assert.equal(U.auc([2],[1]),1);
for(const n of [5,10,15,20,25,30]){
 const z=U.recoveryExperiment(n);
 assert.equal(z.audit.passed,true);
 assert.equal(z.audit.absent,z.bad);
 assert.ok(z.heldoutGap.max<=.002);
 assert.ok(Object.values(z.logLoss).every(Number.isFinite));
}
console.log('Security audit and recovery controls passed');
