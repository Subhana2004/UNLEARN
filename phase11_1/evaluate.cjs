/* Cross-dataset evaluation of frozen Phase 10 ranking on CIC-IDS2017.
 * Only offline simulated label errors, no traffic generation. */
'use strict';
const fs=require('node:fs'),path=require('node:path'),crypto=require('node:crypto');
const {prepare,benchmark}=require('../phase11/evaluate.cjs');
const source=require('./source.json');
const features=['Flow Duration','Total Fwd Packets','Total Backward Packets','Total Length of Fwd Packets','Total Length of Bwd Packets','Fwd Packet Length Mean','Bwd Packet Length Mean','Fwd Packet Length Std','Bwd Packet Length Std','Flow IAT Mean','Flow IAT Std','Fwd IAT Mean','Bwd IAT Mean','Packet Length Mean','Packet Length Std','Down/Up Ratio'];
function parseBlocks(header,blocks){
 const names=header.replace(/^\uFEFF/,'').split(',').map(s=>s.trim());
 const columns=features.map(n=>names.indexOf(n)),label=names.indexOf('Label');
 if([...columns,label].some(i=>i<0))throw Error('Missing CIC columns');
 const train=[],test=[],excluded={train:0,test:0},hashes={train:[],test:[]};
 for(const [i,b] of source.blocks.entries()){
  const raw=blocks[i].replace(/\r/g,'').trimEnd(),lines=raw.split('\n');
  if(lines.length!==b.end-b.start+1)throw Error('Unexpected block size '+i);
  hashes[b.split].push(raw);
  lines.forEach((line,j)=>{
   const cells=line.split(',').map(s=>s.trim()),lab=cells[label],x=columns.map(c=>Number(cells[c]));
   if(!['BENIGN','DDoS'].includes(lab))throw Error('Unexpected label '+lab);
   if(x.some((v,i)=>!cells[columns[i]]||!Number.isFinite(v)||v<0)){excluded[b.split]++;return}
   (b.split==='train'?train:test).push({x,y:Number(lab==='DDoS'),id:b.start+j});
  });
 }
 const sampleHashes=Object.fromEntries(Object.entries(hashes).map(([s,parts])=>[s,crypto.createHash('sha256').update(parts.join('\n')).digest('hex')]));
 return {train,test,excluded,sampleHashes};
}
function readInput(input){
 if(fs.statSync(input).isDirectory())return parseBlocks(fs.readFileSync(path.join(input,'header.csv'),'utf8').trimEnd(),source.blocks.map((_,i)=>fs.readFileSync(path.join(input,'block-'+String(i).padStart(2,'0')+'.csv'),'utf8')));
 const rows=fs.readFileSync(input,'utf8').trimEnd().split(/\r?\n/);
 if(rows.length!==source.n+1)throw Error('Unexpected capture row count');
 return parseBlocks(rows[0],source.blocks.map(b=>rows.slice(b.start-1,b.end).join('\n')));
}
if(require.main===module){
 const p=readInput(process.argv[2]),d=prepare(p.train,p.test);
 for(const set of [d.train,d.aux,d.test])if(new Set(set.map(p=>p.y)).size!==2)throw Error('All partitions must contain both classes');
 const result={scope:'Single CIC-IDS2017 Friday DDoS capture sampled from public mirror; alternate source-order block splits, simulated label corruption only, repeated seeds not independent; no detector retraining.',features,excluded:p.excluded,sampleHashes:p.sampleHashes,counts:d.counts,detectorSha256:crypto.createHash('sha256').update(fs.readFileSync(path.join(__dirname,'../demo/poison-model.js'))).digest('hex'),...benchmark(d)};
 fs.writeFileSync(path.join(__dirname,'results.json'),JSON.stringify(result,null,2)+'\n');
 console.log(JSON.stringify({counts:result.counts,excluded:result.excluded,cleanBaseline:result.cleanBaseline,summary:result.summary},null,2));
}
module.exports={parseBlocks,readInput,features};
