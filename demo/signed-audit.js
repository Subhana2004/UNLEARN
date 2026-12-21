(function(root){
'use strict';
const crypto=root.crypto, enc=new TextEncoder();
const schema='unlearn-audit-v1', algorithm='ECDSA-P256-SHA256';
const types=new Set(['poisoning-recovery','backdoor-recovery','model-integrity']);
const hex=bytes=>Array.from(new Uint8Array(bytes),b=>b.toString(16).padStart(2,'0')).join('');
function unhex(s){if(typeof s!=='string'||!s.length||s.length%2||!/^[0-9a-f]+$/.test(s))throw Error('Invalid hexadecimal encoding');return Uint8Array.from(s.match(/../g),b=>parseInt(b,16))}
function canonical(value){
 if(value===null||typeof value==='string'||typeof value==='boolean')return JSON.stringify(value);
 if(typeof value==='number'&&Number.isFinite(value))return JSON.stringify(value);
 if(Array.isArray(value))return '['+value.map(canonical).join(',')+']';
 if(value&&typeof value==='object')return '{'+Object.keys(value).sort().map(k=>JSON.stringify(k)+':'+canonical(value[k])).join(',')+'}';
 throw Error('Unsupported report value');
}
function subtle(){if(!crypto?.subtle)throw Error('Digital signatures require HTTPS or localhost');return crypto.subtle}
async function createSigner(){
 const c=subtle(),keys=await c.generateKey({name:'ECDSA',namedCurve:'P-256'},false,['sign','verify']);
 const spki=await c.exportKey('spki',keys.publicKey),publicKey=hex(spki),fingerprint=hex(await c.digest('SHA-256',spki));
 return {fingerprint,async sign(type,payload){
  if(!types.has(type))throw Error('Unsupported report type');
  // Snapshot the data before awaiting the signature; only JSON values are included.
  const body={schema,algorithm,type,createdAt:new Date().toISOString(),publicKey,fingerprint,payload:JSON.parse(JSON.stringify(payload))};
  const signature=hex(await c.sign({name:'ECDSA',hash:'SHA-256'},keys.privateKey,enc.encode(canonical(body))));
  return {...body,signature};
 }};
}
async function verify(report,expected=''){
 try{
  const c=subtle();expected=expected.trim().toLowerCase();
  if(expected&&!/^[0-9a-f]{64}$/.test(expected))throw Error('Expected fingerprint must be 64 hexadecimal characters');
  if(!report||typeof report!=='object'||Array.isArray(report)||Object.keys(report).sort().join(',')!=='algorithm,createdAt,fingerprint,payload,publicKey,schema,signature,type')throw Error('Unsupported report format');
  const {signature,...body}=report;
  if(body.schema!==schema||body.algorithm!==algorithm||!types.has(body.type)||typeof body.createdAt!=='string'||!Number.isFinite(Date.parse(body.createdAt))||!body.payload||typeof body.payload!=='object'||Array.isArray(body.payload))throw Error('Unsupported report metadata');
  if(typeof body.publicKey!=='string'||body.publicKey.length!==182||typeof signature!=='string'||signature.length!==128)throw Error('Invalid key or signature length');
  const spki=unhex(body.publicKey),fingerprint=hex(await c.digest('SHA-256',spki));
  if(fingerprint!==body.fingerprint)throw Error('Public key fingerprint mismatch');
  const key=await c.importKey('spki',spki,{name:'ECDSA',namedCurve:'P-256'},false,['verify']);
  if(!await c.verify({name:'ECDSA',hash:'SHA-256'},key,unhex(signature),enc.encode(canonical(body))))throw Error('Digital signature does not match report');
  return {valid:true,anchored:!!expected&&expected===fingerprint,fingerprint,type:body.type,keyMismatch:!!expected&&expected!==fingerprint};
 }catch(e){return {valid:false,anchored:false,error:e.message}}
}
const api={createSigner,verify};
if(typeof module!=='undefined'&&module.exports)module.exports=api;else root.SignedAudit=api;
})(globalThis);
