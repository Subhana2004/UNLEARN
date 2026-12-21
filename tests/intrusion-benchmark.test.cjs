'use strict';
const test=require('node:test'),assert=require('node:assert/strict');
const r=require('../phase11/results.json'),source=require('../phase11/source.json'),{prepare}=require('../phase11/evaluate.cjs');
test('source counts and split provenance',()=>{
 for(const [k,s] of Object.entries(source.splits)){
  assert.equal(s.blocks.reduce((n,[a,b])=>n+b-a+1,0),k==='train'?r.counts.sampleTrain.n:r.counts.sampleTest.n);
  assert.ok(s.blocks.every(([a,b],i)=>a>=2&&b<=s.n+1&&a<=b&&(!i||a>s.blocks[i-1][1])));
 }
 assert.equal(r.counts.train.n+r.counts.aux.n,r.counts.uniqueTrain.n);
 assert.equal(r.counts.sampleTrain.n-r.counts.trainDuplicates,r.counts.uniqueTrain.n);
 assert.equal(r.counts.sampleTest.n-r.counts.testDuplicatesAndOverlap,r.counts.test.n);
});
test('selected feature deduplication and auxiliary-only scaling',()=>{
 const train=Array.from({length:20},(_,i)=>({id:i,x:Array(16).fill(i),y:i%2}));
 const testRows=[{id:99,x:Array(16).fill(2),y:0},{id:100,x:Array(16).fill(22),y:1}];
 const a=prepare(train,testRows),b=prepare(train,[{id:99,x:Array(16).fill(2),y:0},{id:100,x:Array(16).fill(999),y:1}]);
 assert.equal(a.test.length,1);assert.deepEqual(a.train,b.train);assert.deepEqual(a.aux,b.aux);
 assert.equal(new Set([...a.train,...a.aux,...a.test].map(p=>JSON.stringify(p.x))).size,21);
});
test('evaluation bookkeeping and recovery checks',()=>{
 assert.equal(r.scenarios.length,39);
 for(const s of r.scenarios){
  assert.equal(s.tp+s.fp,s.budget);assert.equal(s.tp+s.fn,s.poison);assert.ok(s.allSelectedExcluded);
  assert.ok(s.maxPredictionGap<=s.bound+1e-9);
  for(const v of [s.before,s.after,s.freshRetained,s.ideal]){
   assert.equal(v.tp+v.tn+v.fp+v.fn,r.counts.test.n);
   for(const m of ['accuracy','precision','recall','fpr','f1','auc'])assert.ok(v[m]>=0&&v[m]<=1);
   assert.ok(Number.isFinite(v.loss));
  }
  if(s.kind==='clean')assert.equal(s.fp,s.budget);
 }
 for(const v of Object.values(r.summary))assert.equal(v.cases,12);
});
