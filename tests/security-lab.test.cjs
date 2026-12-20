const assert=require('node:assert/strict'), S=require('../demo/security-lab.js');
const source=S.synthetic();const csv=['x1,x2,x3,x4,label',...source.map(p=>[...p.x,p.y].join(','))].join('\n');
assert.deepEqual(S.csv(csv),source);
assert.throws(()=>S.csv(csv.replace('label','target')));
assert.throws(()=>S.csv(csv.replace(/\n[^\n]+/,'\nNaN,0,0,0,1')));
const d=S.split(S.csv(csv));
assert.equal(new Set([...d.train,...d.aux,...d.test].map(p=>p.id)).size,source.length);
const c=S.corrupt(d.train,20),w=S.fit(c.rows).w,scores=S.detect(c.rows);
assert.equal(scores.length,d.train.length);
const ids=new Set(scores.slice(0,c.ids.size).map(p=>p.id)),retain=c.rows.filter(p=>!ids.has(p.id)),removed=c.rows.filter(p=>ids.has(p.id));
const hits=removed.filter(p=>c.ids.has(p.id)).length;assert(hits>c.ids.size*.5);
assert(removed.every(p=>!retain.some(q=>p.id===q.id)));
const r=S.recover(retain,removed,d.test,w);assert(r.gap<=.002);assert(r.metrics.loss<S.metrics(w,d.test).loss);
const attack=S.learnAttack(d.aux);for(const model of [w,r.update.w,r.ref.w]){const auc=S.privacy(attack,model,removed,d.test);assert(auc>=0&&auc<=1)}
const second=S.recover(retain.slice(5),retain.slice(0,5),d.test,r.update.w);assert(second.gap<=.002);
console.log('CSV, split isolation, threat scoring, sequential repair and learned privacy evaluation passed. Simulation:',hits,'/',c.ids.size,'hits; false positives:',removed.length-hits);
