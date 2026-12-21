(function(){
'use strict';
const E=id=>document.getElementById(id), S=window.SecurityLab;
let dataset=null,active=[],removed=[],selected=new Set(),scores=[],original=null,current=null,attack=null,known=null,last=null,rounds=0,baseline=null,loading=0;
const n=x=>Number.isFinite(x)?x.toFixed(4):'—', precise=x=>Number.isFinite(x)?x===0?'0':Math.abs(x)<.0001?x.toExponential(3):x.toFixed(6):'—', pct=x=>(100*x).toFixed(2)+'%';
function status(s){E('wbStatus').textContent=s}
function showStep(step){
 E('wbLoadCard').hidden=step!==1;E('wbSession').hidden=step===1;
 E('wbScanStage').hidden=step!==2;E('wbResultsStage').hidden=step!==3;
 for(let i=1;i<=3;i++){const el=E('wbStep'+i);el.classList.toggle('complete',i<step);if(i===step)el.setAttribute('aria-current','step');else el.removeAttribute('aria-current')}
}
function cards(id,items){const parent=E(id);parent.replaceChildren();for(const [label,value,sub] of items){const div=document.createElement('div');div.className='metric';for(const [tag,v] of [['span',label],['strong',value],['small',sub]]){const el=document.createElement(tag);el.textContent=v;div.append(el)}parent.append(div)}}
function resetModel(rows,ids=null){active=rows.slice();removed=[];selected=new Set();scores=[];original=S.fit(active).w;current=original.slice();baseline=S.metrics(original,dataset.test);known=ids;last=null;rounds=0;E('wbScanNote').textContent='Model ready. Click Scan model to rank suspicious training records.';E('wbSimulation').open=false;E('wbManual').open=false;E('wbBudget').value=12;render();showStep(2)}
function load(rows,name,makeAttack=false){const next=S.split(rows),nextAttack=S.learnAttack(next.aux);dataset=next;attack=nextAttack;E('wbDatasetName').textContent=name;E('wbDatasetInfo').textContent=rows.length+' total rows · '+dataset.train.length+' training · '+dataset.test.length+' held out for testing · '+dataset.aux.length+' auxiliary';if(makeAttack){const c=S.corrupt(dataset.train,20);resetModel(c.rows,c.ids);E('wbScanNote').textContent='Sample attack ready: 20% of training labels were deliberately corrupted. Scan the model to investigate.'}else resetModel(dataset.train)}
function renderScores(){
 const tbody=E('wbScores');tbody.replaceChildren();const map=new Map(scores.map(p=>[p.id,p]));const shown=[...new Set([...selected,...scores.slice(0,100).map(p=>p.id)])];
 for(const id of shown){if(!active.some(p=>p.id===id))continue;const row=document.createElement('tr'),cell=document.createElement('td'),check=document.createElement('input');check.type='checkbox';check.checked=selected.has(id);check.setAttribute('aria-label','Select record '+id);check.addEventListener('change',()=>{if(check.checked)selected.add(id);else selected.delete(id);renderScores()});cell.append(check);row.append(cell);for(const value of [id,map.has(id)?n(map.get(id).score):'Not scanned',map.has(id)?n(map.get(id).loss):'—']){const td=document.createElement('td');td.textContent=value;row.append(td)}tbody.append(row)}
 E('wbReview').hidden=!scores.length&&!selected.size;E('wbSelected').textContent=selected.size+' selected';E('wbRepair').disabled=!selected.size||active.length-selected.size<12;E('wbSelect').disabled=!scores.length;E('wbDeselect').disabled=!selected.size;
}
function render(){
 const live=S.metrics(current,dataset.test);
 cards('wbMetrics',[['Training records',active.length,'Currently used by model'],['Removed records',removed.length,rounds+' completed rounds'],['Model accuracy',pct(live.accuracy),'On independent test records']]);renderScores();E('wbReport').disabled=!last;
 if(!last){for(const id of ['wbRecovery','wbTechnical','wbPrivacy'])E(id).replaceChildren();return}
 const r=last,activeIds=new Set(active.map(p=>p.id)),count=removed.filter(p=>!activeIds.has(p.id)).length;
 E('wbResultSummary').textContent=count===removed.length?'All requested records are absent from active training. The model has been updated.':'Some requested records remain in active training.';
 cards('wbRecovery',[['Records excluded',count+' / '+removed.length,'Checked against active training'],['Model accuracy',pct(r.metrics.accuracy),'Before: '+pct(baseline.accuracy)],['Match to retraining',r.bound<=.002?'Within target':'Outside target','Numerical fidelity, not privacy']]);
 E('wbDetection').hidden=!known;
 if(known){const hits=removed.filter(p=>known.has(p.id)).length,fp=removed.length-hits;E('wbDetection').replaceChildren();const h=document.createElement('h3'),p=document.createElement('p');h.textContent='Simulated attack detection';p.textContent=hits+' of '+known.size+' corrupted records removed ('+pct(hits/known.size)+' recall). '+fp+' legitimate records also removed; '+(known.size-hits)+' corrupted records remain. The detector did not know which IDs were corrupted.';E('wbDetection').append(h,p)}
 cards('wbTechnical',[['Maximum prediction gap',precise(r.gap),'Updated vs fresh retrain'],['Optimization bound',precise(r.bound),'Target: 0.002'],['Test log loss',n(r.metrics.loss),'Before '+n(baseline.loss)+' · retrain '+n(r.reference.loss)]]);
 E('wbAudit').textContent='Removed IDs: '+removed.map(p=>p.id).join(', ')+'. '+count+' of '+removed.length+' absent from active training. Original and audit copies remain in memory. Rounds: '+rounds+'.';
 const a0=S.privacy(attack,original,removed,dataset.test),a1=S.privacy(attack,current,removed,dataset.test),a2=S.privacy(attack,r.ref.w,removed,dataset.test),sep=a=>Math.max(a,1-a);
 E('wbPrivacySummary').textContent='The learned privacy test scored '+n(sep(a1))+' after removal, compared with '+n(sep(a2))+' after full retraining. '+' A score closer to 0.5 means less distinguishability; values closer to 1 indicate a stronger separation signal. This test cannot prove privacy.';
 cards('wbPrivacy',[['Original model AUC',n(a0),'Ranking separability '+n(sep(a0))],['Unlearned model AUC',n(a1),'Ranking separability '+n(sep(a1))],['Retrained model AUC',n(a2),'Ranking separability '+n(sep(a2))],['Comparison samples',removed.length+' / '+dataset.test.length,'Removed / never trained']]);
}
function sample(corrupted){loading++;E('wbFile').value='';try{load(S.synthetic(),corrupted?'Synthetic attack example':'Clean synthetic example',corrupted)}catch(err){status(err.message)}}
E('wbSample').onclick=()=>sample(true);E('wbCleanSample').onclick=()=>sample(false);
E('wbFile').onchange=async()=>{const file=E('wbFile').files[0],seq=++loading;if(!file)return;try{if(file.size>2000000)throw Error('CSV exceeds 2 MB.');const content=await file.text();if(seq!==loading)return;load(S.csv(content),file.name)}catch(err){if(seq===loading){status('Dataset not loaded: '+err.message);E('wbFile').value=''}}};
function clear(){loading++;dataset=null;active=[];removed=[];selected.clear();scores=[];original=current=attack=known=last=baseline=null;rounds=0;E('wbFile').value='';for(const id of ['wbMetrics','wbScores','wbRecovery','wbTechnical','wbPrivacy'])E(id).replaceChildren();E('wbAudit').textContent='';E('wbScanNote').textContent='';status('Session cleared from the interface. Browser memory and your original file are not certified erased.');showStep(1)}
E('wbClear').onclick=clear;E('wbResultReset').onclick=clear;
E('wbSim').onclick=()=>{try{const v=Number(E('wbPoison').value);if(!Number.isInteger(v)||v<5||v>30)throw Error('Enter 5–30%.');const c=S.corrupt(dataset.train,v);resetModel(c.rows,c.ids);E('wbScanNote').textContent='Simulation ready: '+c.ids.size+' training labels flipped. Scan without access to these IDs.'}catch(err){E('wbScanNote').textContent=err.message}};
function scan(){try{scores=S.detect(active);E('wbScanNote').textContent='Scan complete. '+scores.length+' training records scored; the top 100 are shown below. Choose how many to review or select individual records. Scores are not proof of poisoning.';renderScores()}catch(err){E('wbScanNote').textContent=err.message}}
E('wbScan').onclick=scan;
E('wbSelect').onclick=()=>{const k=Math.min(100,active.length-12,Math.max(1,Math.floor(Number(E('wbBudget').value)||1)));selected=new Set(scores.slice(0,k).map(p=>p.id));renderScores()};
E('wbAdd').onclick=()=>{const id=Number(E('wbId').value);if(!active.some(p=>p.id===id)){E('wbScanNote').textContent='ID not present in the active training set.';return}if(selected.has(id))selected.delete(id);else selected.add(id);renderScores()};
E('wbDeselect').onclick=()=>{selected.clear();renderScores()};
E('wbRepair').onclick=()=>{try{const retain=active.filter(p=>!selected.has(p.id)),forget=active.filter(p=>selected.has(p.id));if(!forget.length||retain.length<12||new Set(retain.map(p=>p.y)).size!==2)throw Error('Select records and retain at least 12 records and both classes.');const r=S.recover(retain,forget,dataset.test,current);if(!Number.isFinite(r.gap)||!Number.isFinite(r.bound))throw Error('Model update did not converge.');active=retain;removed.push(...forget);current=r.update.w;last=r;rounds++;selected.clear();scores=[];render();showStep(3);E('wbResultSummary').scrollIntoView({block:'nearest'})}catch(err){E('wbScanNote').textContent=err.message}};
E('wbAgain').onclick=()=>{showStep(2);scan()};
E('wbReport').onclick=()=>{if(!last)return;const report={scope:'local experimental self-report; not certified erasure or privacy',rounds,removedIds:removed.map(p=>p.id),excluded:removed.every(p=>!active.some(q=>q.id===p.id)),originalCopiesRetained:true,fitGap:last.gap,bound:last.bound,metrics:last.metrics,baseline,reference:last.reference,privacy:{original:S.privacy(attack,original,removed,dataset.test),unlearned:S.privacy(attack,current,removed,dataset.test),reference:S.privacy(attack,last.ref.w,removed,dataset.test)},simulation:known?{total:known.size,removed:removed.filter(p=>known.has(p.id)).length,falsePositives:removed.filter(p=>!known.has(p.id)).length}:null};const u=URL.createObjectURL(new Blob([JSON.stringify(report,null,2)],{type:'application/json'}));const a=document.createElement('a');a.href=u;a.download='unlearn-ai-security-audit.json';a.click();setTimeout(()=>URL.revokeObjectURL(u),1000)};
showStep(1);
})();
