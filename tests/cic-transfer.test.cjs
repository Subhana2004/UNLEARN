'use strict';
const test=require('node:test'),assert=require('node:assert/strict'),fs=require('node:fs'),crypto=require('node:crypto'),path=require('node:path');
const r=require('../phase11_1/results.json'),s=require('../phase11_1/source.json'),{features,parseBlocks}=require('../phase11_1/evaluate.cjs');
test('CIC source, frozen detector and partitions',()=>{
 assert.equal(s.blocks.length,20);assert.equal(features.length,16);
 assert.ok(s.blocks.every((b,i)=>b.end-b.start+1===100&&b.start>=2&&b.end<=s.n+1&&(!i||b.start>s.blocks[i-1].end)&&b.split===(i%2?'test':'train')));
 assert.equal(r.detectorSha256,crypto.createHash('sha256').update(fs.readFileSync(path.join(__dirname,'../demo/poison-model.js'))).digest('hex'));
 for(const k of ['train','test'])assert.equal(r.counts[k==='train'?'sampleTrain':'sampleTest'].n+r.excluded[k],1000);
 assert.equal(r.counts.train.n+r.counts.aux.n,r.counts.uniqueTrain.n);
 for(const k of ['train','aux','test'])assert.ok(r.counts[k].normal>0&&r.counts[k].attack>0);
});
test('CIC parser rejects unexpected labels and removes invalid selected values',()=>{
 const header=[...features,'Label'].join(','),line=[...Array(16).fill('1'),'BENIGN'].join(','),blocks=s.blocks.map(()=>Array(100).fill(line).join('\n'));
 const first=blocks[0].split('\n');first[0]=first[0].replace('BENIGN','DDoS');first[1]=first[1].replace(/^1,/,'Infinity,');blocks[0]=first.join('\n');
 const a=parseBlocks(header,blocks);
 assert.equal(a.train.length,999);assert.equal(a.test.length,1000);assert.equal(a.excluded.train,1);assert.equal(a.train[0].y,1);
 assert.equal(new Set([...a.train,...a.test].map(p=>p.id)).size,1999);
 blocks[0]=blocks[0].replace('DDoS','unknown');assert.throws(()=>parseBlocks(header,blocks),/Unexpected label/);
});
test('CIC metrics, clean control and retained recovery bound',()=>{
 assert.equal(r.scenarios.length,39);
 for(const v of r.scenarios){
  assert.equal(v.tp+v.fp,v.budget);assert.equal(v.tp+v.fn,v.poison);assert.ok(v.allSelectedExcluded);
  assert.ok(v.maxPredictionGap<=v.bound+1e-9);
  for(const m of [v.before,v.after,v.freshRetained,v.ideal]){
   assert.equal(m.tp+m.fp+m.fn+m.tn,r.counts.test.n);
   assert.ok(Number.isFinite(m.loss));for(const k of ['accuracy','precision','recall','fpr','f1','auc'])assert.ok(m[k]>=0&&m[k]<=1);
  }
  if(v.kind==='clean')assert.equal(v.fp,v.budget);
 }
 for(const m of Object.values(r.summary))assert.equal(m.cases,12);
});
