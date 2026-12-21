const assert=require('node:assert/strict'),S=require('../demo/security-lab.js'),A=require('../demo/integrity-advanced.js'),P=require('../demo/poison-detector.js'),M=require('../demo/poison-model.js'),R=require('../phase10/results.json'),B=require('../phase10/recovery.json');
assert.equal(M.method,R.selected);for(const p of R.parity)assert(Math.abs(A.infer(M.detector,p.x)-p.score)<1e-9);
const d=S.split(S.synthetic(320)),c=S.corrupt(d.train,20),rank=P.rank(c.rows,d.aux,M);assert.equal(rank.length,c.rows.length);assert.equal(new Set(rank.map(p=>p.id)).size,rank.length);assert(rank.every(p=>p.x.length===14&&p.x.every(Number.isFinite)&&p.score>=0&&p.score<=1));
assert(rank.every((p,i)=>i===0||p.score<=rank[i-1].score));assert.equal(R.counts.test.dataset_seeds,12);
const ids=new Set(rank.slice(0,12).map(p=>p.id)),ret=c.rows.filter(p=>!ids.has(p.id)),removed=c.rows.filter(p=>ids.has(p.id));const r=S.recover(ret,removed,d.test,S.fit(c.rows).w);assert(r.gap<=.002);assert(removed.every(p=>!ret.some(q=>p.id===q.id)));
const clean=P.rank(d.train,d.aux,M);assert.equal(clean.length,d.train.length);assert(B.rows.every(r=>r.excluded));assert(B.grouped['Learned detector'].reviewRecall>B.grouped['Feature-only outlier'].reviewRecall);
console.log('Learned poison ranking parity, clean-control ranking, record exclusion and recovery passed.');
