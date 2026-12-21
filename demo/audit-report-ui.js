(function(){
'use strict';
const E=id=>document.getElementById(id),A=window.SignedAudit;
let signerPromise=null,verification=0;
async function download(button,type,name,payload){
 const snapshot=JSON.parse(JSON.stringify(payload));
 button.disabled=true;
 let note=button.parentElement.nextElementSibling;
 if(!note?.classList.contains('signed-report-note'))note=null;
 if(!note){note=document.createElement('p');note.className='note signed-report-note';note.setAttribute('role','status');note.style.overflowWrap='anywhere';button.parentElement.insertAdjacentElement('afterend',note)}
 try{
  signerPromise??=A.createSigner().catch(e=>{signerPromise=null;throw e});
  const signer=await signerPromise,report=await signer.sign(type,snapshot);
  const url=URL.createObjectURL(new Blob([JSON.stringify(report,null,2)],{type:'application/json'}));
  const link=document.createElement('a');link.href=url;link.download=name;link.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
  note.textContent='Signed report prepared. Save this signer fingerprint separately in a trusted location: '+signer.fingerprint+'. To check a report, open Verify a signed report in the Security lab.';
 }catch(e){note.textContent='Report signing failed: '+e.message}finally{button.disabled=false}
}
E('signedAuditVerify').onclick=async()=>{
 const id=++verification,note=E('signedAuditResult'),file=E('signedAuditFile').files[0],expected=E('signedAuditFingerprint').value;
 if(!file){note.textContent='Choose a signed report first.';return}
 try{
  if(file.size>2000000)throw Error('Report exceeds 2 MB');
  note.textContent='Checking signature…';
  const result=await A.verify(JSON.parse(await file.text()),expected);if(id!==verification)return;
  note.textContent=!result.valid?'Verification failed: '+result.error:result.keyMismatch?'Signature valid, but the signer fingerprint does NOT match your trusted fingerprint. Do not trust this report.':result.anchored?'Signature valid and signer fingerprint matches your trusted reference. Report contents have not changed since signing.':'Signature valid under the included key. Signer identity is unverified; a replacement key could have signed a forged report.';
  if(result.valid)note.textContent+=' Signer fingerprint: '+result.fingerprint+'. This does not prove data erasure, privacy or truthful metrics.';
 }catch(e){if(id===verification)note.textContent='Verification failed: '+e.message}
};
for(const id of ['signedAuditFile','signedAuditFingerprint'])E(id).addEventListener('input',()=>{verification++;E('signedAuditResult').textContent='Ready to verify.'});
window.AuditReportUI={download};
})();
