/* Selective corruption review: learned calibrated score and class-conditional empirical acceptance sets. */
(function(root){
'use strict';
const logit=s=>Math.log(Math.max(1e-6,Math.min(1-1e-6,s))/(1-Math.max(1e-6,Math.min(1-1e-6,s))));
function probability(score,m){const z=m.bias+m.coef*(logit(score)-m.center)/m.scale;return z>=0?1/(1+Math.exp(-z)):Math.exp(z)/(1+Math.exp(z))}
function classify(score,m){if(!Number.isFinite(score)||score<0||score>1)return {probability:null,decision:'Uncertain'};const p=probability(score,m),clean=p<=m.cleanUpper,poison=p>=m.poisonLower;return {probability:p,decision:clean===poison?'Uncertain':clean?'Likely clean':'Likely poisoned'}}
root.PoisonConfidence={logit,probability,classify};if(typeof module!=='undefined')module.exports=root.PoisonConfidence;
})(typeof globalThis!=='undefined'?globalThis:this);
