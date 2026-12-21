'use strict';
const $=id=>document.getElementById(id), U=window.Unlearn;
let data,active,removed,selected,original,reference,prior,last,history,layout,random,round=0;
const fmt=v=>(v*100).toFixed(2)+'%', gapfmt=v=>v===0?'0.000000':v<.000001?v.toExponential(2):v.toFixed(6), msec=v=>v.toFixed(2)+' ms';
const canvas=$('plot'),ctx=canvas.getContext('2d');
function initialize(){
 data=U.generate();active=data.train.slice();removed=[];selected=new Set();round=0;history=[];random=U.rng(821);
 original=U.optimize(active).w;reference=original.slice();prior={one:original.slice(),adaptive:original.slice()};last=null;
 $('status').textContent='Select a batch or click individual points. The model is currently trained on all 120 records.';
 update();
}
function draw(){
 const bounds=canvas.getBoundingClientRect();if(bounds.width<1||bounds.height<1)return;
 const dpr=window.devicePixelRatio||1,w=bounds.width,h=bounds.height;
 canvas.width=Math.round(w*dpr);canvas.height=Math.round(h*dpr);ctx.setTransform(dpr,0,0,dpr,0,0);
 const pad={left:44,right:22,top:17,bottom:33},x0=pad.left,y0=pad.top,W=w-pad.left-pad.right,H=h-pad.top-pad.bottom;
 const min=-3.5,max=3.5,px=x=>x0+(x-min)/(max-min)*W,py=y=>y0+H-(y-min)/(max-min)*H;
 layout={px,py};
 ctx.fillStyle='#111e25';ctx.fillRect(0,0,w,h);
 ctx.font='10px system-ui';ctx.textAlign='center';ctx.textBaseline='middle';
 for(let k=-3;k<=3;k++){
   ctx.strokeStyle=k===0?'#3a515b':'#253942';ctx.lineWidth=1;ctx.beginPath();ctx.moveTo(px(k),y0);ctx.lineTo(px(k),y0+H);ctx.stroke();
   ctx.beginPath();ctx.moveTo(x0,py(k));ctx.lineTo(x0+W,py(k));ctx.stroke();ctx.fillStyle='#8ea4af';ctx.fillText(k,px(k),y0+H+13);ctx.textAlign='right';ctx.fillText(k,x0-9,py(k));ctx.textAlign='center';
 }
 ctx.fillStyle='#9eb0b9';ctx.fillText('Feature 1',x0+W/2,h-7);
 ctx.save();ctx.translate(11,y0+H/2);ctx.rotate(-Math.PI/2);ctx.fillText('Feature 2',0,0);ctx.restore();
 ctx.save();ctx.beginPath();ctx.rect(x0,y0,W,H);ctx.clip();
 function boundary(weights,color,dash,width){const [a,b,c]=weights;const candidates=[];
 if(Math.abs(b)>1e-10)for(const x of [min,max]){const y=-(a*x+c)/b;if(y>=min&&y<=max)candidates.push([x,y]);}
 if(Math.abs(a)>1e-10)for(const y of [min,max]){const x=-(b*y+c)/a;if(x>=min&&x<=max)candidates.push([x,y]);}
 if(candidates.length<2)return;ctx.strokeStyle=color;ctx.setLineDash(dash);ctx.lineWidth=width;ctx.beginPath();ctx.moveTo(px(candidates[0][0]),py(candidates[0][1]));ctx.lineTo(px(candidates[1][0]),py(candidates[1][1]));ctx.stroke();ctx.setLineDash([]);
 }
 if(last){boundary(original,'#8295a0',[2,5],1.5);boundary(prior.adaptive,'#65dac5',[],3);boundary(reference,'#ffffff',[6,5],1.3)}else boundary(original,'#65dac5',[],2);
 for(const p of removed){const x=px(p.x),y=py(p.y);ctx.strokeStyle='#66737b';ctx.lineWidth=1;ctx.beginPath();ctx.moveTo(x-3,y-3);ctx.lineTo(x+3,y+3);ctx.moveTo(x+3,y-3);ctx.lineTo(x-3,y+3);ctx.stroke()}
 for(const p of active){const x=px(p.x),y=py(p.y),sel=selected.has(p.id);ctx.fillStyle=p.label?'#a8a6f8':'#65dac5';ctx.globalAlpha=.88;ctx.beginPath();ctx.arc(x,y,sel?5:3.7,0,Math.PI*2);ctx.fill();ctx.globalAlpha=1;if(sel){ctx.strokeStyle='#ffc476';ctx.lineWidth=2;ctx.beginPath();ctx.arc(x,y,8,0,Math.PI*2);ctx.stroke()}}
 ctx.restore();
}
function update(){
 $('retained').textContent=active.length;$('deleted').textContent=removed.length;$('rounds').textContent=round+' deletion round'+(round===1?'':'s');$('acc').textContent=fmt(U.accuracy(prior.adaptive,data.test));$('gap').textContent=last?gapfmt(last.gap.adaptive.mean):'—';
 $('selectedCount').textContent=selected.size;$('plotCount').textContent=active.length+' active';$('deleteBtn').disabled=selected.size===0||active.length-selected.size<12;$('clearBtn').disabled=selected.size===0;$('selectBtn').disabled=active.length<=12;
 $('batchSize').max=Math.max(1,Math.min(30,active.length-12));$('batchSize').value=Math.min(Number($('batchSize').value),Number($('batchSize').max));$('batchLabel').textContent=$('batchSize').value+' records';
 $('export').disabled=history.length===0;$('comparisonStatus').textContent=last?'Round '+round:'No requests yet';
 if(last){
   $('methods').innerHTML=[
     ['Full retraining','reference',null],['Single Newton step','one',last.gap.one],['Adaptive reuse','adaptive',last.gap.adaptive]
   ].map(([label,k,g])=>'<tr class="'+(k==='adaptive'?'highlight':'')+'"><td>'+label+'</td><td>'+fmt(last.accuracy[k])+'</td><td>'+gapfmt(g?g.mean:0)+'</td><td>'+gapfmt(g?g.max:0)+'</td><td>'+msec(last[k].ms)+'</td><td>'+last[k].steps+'</td></tr>').join('');
   $('boundNote').textContent='Adaptive bound on held-out input probabilities: '+gapfmt(last.bound)+' (target 0.002). '+(last.adaptive.fallback?'Fallback correction used. ':'')+'This is an optimization fidelity check, not proof of privacy. Browser times vary.';
 }else{
   $('methods').innerHTML='<tr><td colspan="6" class="empty">Run a deletion request to compare methods.</td></tr>';
   $('boundNote').textContent='Prediction agreement is not a privacy guarantee. Update times depend on your browser.';
 }
 $('history').innerHTML=history.length?history.map(r=>'<tr><td>'+r.round+'</td><td>'+r.new+'</td><td>'+r.total+'</td><td>'+fmt(r.accuracy)+'</td><td>'+gapfmt(r.adaptive)+'</td><td>'+gapfmt(r.one)+'</td></tr>').join(''):'<tr><td colspan="6" class="empty">Your deletion history will appear here.</td></tr>';
 renderAudit();
 draw();
}
$('batchSize').addEventListener('input',()=>{$('batchLabel').textContent=$('batchSize').value+' records'});
$('selectBtn').addEventListener('click',()=>{
 const n=Math.min(Number($('batchSize').value),active.length-12);
 let items=active.slice();
 if($('selectionMode').value==='hard')items.sort((a,b)=>U.loss(prior.adaptive,b)-U.loss(prior.adaptive,a));
 else for(let i=items.length-1;i>0;i--){let j=Math.floor(random()*(i+1));[items[i],items[j]]=[items[j],items[i]]}
 selected=new Set(items.slice(0,n).map(p=>p.id));$('status').textContent=n+' records selected. Review the highlighted points, then apply unlearning.';update();
});
$('clearBtn').addEventListener('click',()=>{selected.clear();$('status').textContent='Selection cleared.';update()});
$('reset').addEventListener('click',initialize);
canvas.addEventListener('click',e=>{
 if(!layout)return;const b=canvas.getBoundingClientRect(),x=e.clientX-b.left,y=e.clientY-b.top;
 let best=null,dist=Infinity;for(const p of active){const d=Math.hypot(layout.px(p.x)-x,layout.py(p.y)-y);if(d<dist){best=p;dist=d}}
 if(best&&dist<=12){if(selected.has(best.id))selected.delete(best.id);else if(active.length-selected.size>12)selected.add(best.id);$('status').textContent=selected.size+' record'+(selected.size===1?'':'s')+' selected. At least 12 records must remain.';update()}
});
$('deleteBtn').addEventListener('click',()=>{
 if(!selected.size||active.length-selected.size<12)return;
 const newRemoved=active.filter(p=>selected.has(p.id)),nextActive=active.filter(p=>!selected.has(p.id)),nextRemoved=removed.concat(newRemoved);
 try{
 const result=U.unlearn(nextActive,nextRemoved,data.test,prior);
 if(!Number.isFinite(result.bound))throw Error('Non-finite model output');
 active=nextActive;removed=nextRemoved;last=result;reference=last.reference.w;prior={one:last.one.w,adaptive:last.adaptive.w};
 selected.clear();round++;
 history.push({round,new:newRemoved.length,total:removed.length,accuracy:last.accuracy.adaptive,adaptive:last.gap.adaptive.mean,one:last.gap.one.mean});
 $('status').textContent='Round '+round+' complete. '+newRemoved.length+' records removed. '+(last.bound<=U.TOL?'Adaptive result within the held-out input tolerance.':'Adaptive bound exceeds the target tolerance.');
 update();
 }catch(e){$('status').textContent='Model update did not complete. No records were removed.';console.error(e)}
});
$('export').addEventListener('click',()=>{
 if(!history.length)return;const csv=['round,new_deletions,total_deleted,adaptive_test_accuracy,adaptive_deleted_mae,single_step_deleted_mae',...history.map(r=>[r.round,r.new,r.total,r.accuracy,r.adaptive,r.one].join(','))].join('\n');
 const url=URL.createObjectURL(new Blob([csv],{type:'text/csv'})),a=document.createElement('a');a.href=url;a.download='unlearn-experiment.csv';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
});
function tab(view){for(const [section,button] of [['lab','labTab'],['workbench','workbenchTab'],['backdoor','backdoorTab'],['integrity','integrityTab'],['security','auditTab'],['research','researchTab']]){const on=section===view;$(section).hidden=!on;$(button).classList.toggle('active',on);$(button).setAttribute('aria-selected',String(on))}if(view==='lab')requestAnimationFrame(draw);if(view==='security')renderAudit()}
$('workbenchTab').addEventListener('click',()=>tab('workbench'));$('labTab').addEventListener('click',()=>tab('lab'));$('auditTab').addEventListener('click',()=>tab('security'));$('researchTab').addEventListener('click',()=>tab('research'));$('verifyShortcut').addEventListener('click',()=>tab('security'));
function renderAudit(){
 if(!data)return;
 const v=U.verifyDeletion(data.train,active,removed),activeIds=new Set(active.map(p=>p.id));
 $('auditAbsent').textContent=removed.length?v.absent+' / '+v.requested:'No request';
 $('auditIntegrity').textContent=v.passed?'Pass':'Check failed';
 $('auditIntegrity').className=v.passed?'audit-good':'audit-warn';
 $('auditFidelity').textContent=last?gapfmt(last.gap.adaptive.max):'—';
 $('auditFidelity').className=last?(last.gap.adaptive.max<=U.TOL?'audit-good':'audit-warn'):'';
 $('auditRows').innerHTML=removed.length?removed.map(p=>{const a=U.prob(original,p),b=U.prob(prior.adaptive,p),c=U.prob(reference,p),g=Math.abs(b-c);return '<tr><td>#'+p.id+'</td><td class="'+(activeIds.has(p.id)?'audit-warn':'audit-good')+'">'+(activeIds.has(p.id)?'Present':'Absent')+'</td><td>Retained</td><td>'+fmt(a)+'</td><td>'+fmt(b)+'</td><td>'+fmt(c)+'</td><td>'+gapfmt(g)+'</td></tr>'}).join(''):'<tr><td colspan="7" class="empty">Delete records in the Experiment tab first.</td></tr>';
 $('auditDetail').textContent=removed.length?'Checked '+v.requested+' requested IDs; '+v.overlap.length+' still in active training, '+v.missing.length+' missing from both partitions, '+v.unknown.length+' unknown IDs. Original and audit copies remain available. '+(last.gap.adaptive.max<=U.TOL?'Observed removed-point discrepancy within 0.002.':'Observed removed-point discrepancy exceeds 0.002.'):'No deletion requests yet.';
 $('auditExport').disabled=!removed.length;
 if(removed.length){const a=U.auditPrivacy(original,prior.adaptive,reference,removed,data.test);
 bars('livePrivacy',[['Original · final only',a.original,a.original.toFixed(3),true],['Unlearned · final only',a.final,a.final.toFixed(3),false],['Retrained · final only',a.reference,a.reference.toFixed(3),true],['Unlearned · two releases',a.history,a.history.toFixed(3),false],['Retrained · two releases',a.referenceHistory,a.referenceHistory.toFixed(3),true]],1);
 }else $('livePrivacy').innerHTML='<p>Complete a deletion request to compute scores.</p>';
 lookupRecord();
}
function lookupRecord(){
 if(!data)return;const id=Number($('recordId').value),rec=data.train.find(p=>p.id===id);
 if(!rec){$('lookupResult').textContent='No such synthetic training record. Enter a whole number from 1 to 120.';return}
 const training=active.some(p=>p.id===id),audit=removed.some(p=>p.id===id);
 $('lookupResult').textContent='Record #'+id+' — active training set: '+(training?'PRESENT':'ABSENT')+'; removed audit copy: '+(audit?'PRESENT':'ABSENT')+'; original dataset copy: PRESENT. '+(audit?'Excluded from training, not permanently erased.':'No completed deletion for this record.');
}
$('lookupBtn').addEventListener('click',lookupRecord);$('recordId').addEventListener('keydown',e=>{if(e.key==='Enter')lookupRecord()});$('auditRefresh').addEventListener('click',renderAudit);
$('auditExport').addEventListener('click',()=>{
 if(!removed.length)return;
 const payload={type:'synthetic-experiment-audit',warning:'Local self-reported check, not certified deletion or privacy. Original and audit records retained.',timestamp:new Date().toISOString(),round,partition:U.verifyDeletion(data.train,active,removed),records:removed.map(p=>({id:p.id,activeTraining:active.some(q=>q.id===p.id),auditCopy:true,originalCopy:true,probabilityGap:Math.abs(U.prob(prior.adaptive,p)-U.prob(reference,p))})),privacyScores:U.auditPrivacy(original,prior.adaptive,reference,removed,data.test)};
 const url=URL.createObjectURL(new Blob([JSON.stringify(payload,null,2)],{type:'application/json'})),a=document.createElement('a');a.href=url;a.download='unlearn-security-audit.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
});
$('corruptionRate').addEventListener('input',()=>{$('corruptionLabel').textContent=$('corruptionRate').value+'%'});
$('runRecovery').addEventListener('click',()=>{
 try{const r=U.recoveryExperiment(Number($('corruptionRate').value));
 $('recoveryMetrics').innerHTML=[['Corrupted records',r.bad+' / '+r.total,'Known synthetic IDs'],['Excluded from training',r.audit.absent+' / '+r.bad,'Training set verified'],['Recovery vs retraining',gapfmt(r.heldoutGap.max),'Maximum held-out probability gap'],['Integrity',r.audit.passed?'Pass':'Fail','Record partition check']].map(([l,v,n])=>'<div class="metric"><span>'+l+'</span><strong>'+v+'</strong><small>'+n+'</small></div>').join('');
 $('recoveryChartTitle').hidden=false;const l=r.logLoss;bars('recoveryBars',[['Clean original',l.clean,l.clean.toFixed(4),true],['Corrupted model',l.compromised,l.compromised.toFixed(4),true],['Adaptive recovery',l.recovered,l.recovered.toFixed(4),false],['Clean retained retrain',l.reference,l.reference.toFixed(4),true]],Math.max(l.clean,l.compromised,l.recovered,l.reference)*1.1);
 $('recoveryNote').textContent='Known corrupted IDs excluded: '+r.ids.join(', ')+'. Recovery changed test accuracy by '+((r.accuracy.recovered-r.accuracy.compromised)*100).toFixed(2)+' percentage points; test log loss changed from '+l.compromised.toFixed(4)+' to '+l.recovered.toFixed(4)+'. Retraining reference excludes the same records. The experiment uses known IDs, not an automatic poisoning detector.';
 }catch(e){$('recoveryNote').textContent='Recovery experiment could not complete.';console.error(e)}
});
function bars(id,items,max){$(id).innerHTML=items.map(([label,v,s,alt])=>'<div class="bar-row"><span>'+label+'</span><div class="bar-track"><div class="bar-fill '+(alt?'alt':'')+'" style="width:'+Math.min(100,v/max*100)+'%"></div></div><strong class="bar-value">'+s+'</strong></div>').join('')}
bars('speedBars',[['Full retraining',9.286,'9.29 ms',true],['Warm-start',8.215,'8.22 ms',true],['Single Newton',.779,'0.78 ms',true],['Adaptive',1.993,'1.99 ms',false]],10);
bars('privacyBars',[['Unchanged',.6734,'0.673',true],['Retrain · final only',.5048,'0.505',true],['Adaptive · final only',.5048,'0.505',false],['Adaptive · two releases',.7209,'0.721',false]],1);
new ResizeObserver(draw).observe(canvas);
initialize();

document.querySelector('.brand').addEventListener('click',e=>{e.preventDefault();tab('workbench')});
for(const id of ['labTab','auditTab','researchTab','workbenchTab','backdoorTab','integrityTab'])$(id).addEventListener('click',()=>{document.querySelector('.nav-more').open=false});

$('backdoorTab').addEventListener('click',()=>tab('backdoor'));

$('integrityTab').addEventListener('click',()=>tab('integrity'));
