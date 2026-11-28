// M3 parallel pilot 005: base-independent connector contract, no pretrained model loading.
import {pathToFileURL} from "node:url";
import * as E from './evidence-contract-v0.2.mjs';
import * as M from './math-backward-v0.2.mjs';
import * as P from './math-parallel-pilot-v0.3.mjs';
function check(v,m){if(!v)throw Error(m);}

function same(a,b){return E.canonical(a)===E.canonical(b);}

function finite(xs){return Array.isArray(xs)&&xs.every(Number.isFinite);}

function dot(a,b){check(a.length===b.length,"dot dimensions");return a.reduce((s,v,j)=>s+v*b[j],0);}

function norm(a){return Math.sqrt(dot(a,a));}

function maxdiff(a,b){check(a.length===b.length,"dimensions");return a.reduce((s,v,j)=>Math.max(s,Math.abs(v-b[j])),0);}

function softmax(z){const m=Math.max(...z),e=z.map(x=>Math.exp(x-m)),s=e.reduce((a,b)=>a+b,0);return e.map(x=>x/s);}

function sigmoid(z){const e=Math.exp(-Math.abs(z));return z>=0?1/(1+e):e/(1+e);}

function kl(p,q){return p.reduce((s,x,i)=>s+(x?x*Math.log(x/q[i]):0),0);}

function mat(W,x){return W.map(r=>dot(r,x));}

function countA(H,V=Array(9).fill(4)){
 check(Number.isSafeInteger(H)&&H>0&&V.length===9&&V.every(n=>Number.isSafeInteger(n)&&n>=2),"shape");
 // Original standalone shape table, replacing its Wh,b_h with frozen hidden.
 const blocks={emb:8*V.reduce((s,n)=>s+n,0),Wk:32*81+32,Wq:32*H,Wu:26*87+26,slot:36*8,scale:36,Wc:32*8+32,Wr:32*41+32,gate:H+64+1,Wo:H*64,Wy:5*H+5};
 return {H,blocks,parameters:Object.values(blocks).reduce((a,b)=>a+b,0)};
}

function connector(h,reader,params,enabled){
 check(finite(h)&&h.length>0&&typeof enabled==="boolean","connector input");
 // Off means a real bypass before memory evaluation, not multiplication by zero.
 if(!enabled)return {h:h.slice(),gate:0,residual:h.map(()=>0),memory:null};
 const m=reader();
 check(finite(m)&&m.length===64&&m.every(x=>Math.abs(x)<=1+1e-12),"memory");
 check(params.W.length===h.length&&params.W.every(r=>finite(r)&&r.length===64)&&finite(params.g)&&params.g.length===h.length+64&&Number.isFinite(params.b),"parameters");
 const s=sigmoid(dot(params.g,[...h,...m])+params.b);
 const d=mat(params.W,m).map(v=>s*v),out=h.map((v,i)=>v+d[i]);
 check(finite(out),"nonfinite connector");
 return {h:out,gate:s,residual:d,memory:m.slice()};
}

function toyParams(H){return {W:Array.from({length:H},(_,i)=>Array.from({length:64},(_,j)=>.03*Math.sin((i+1)*(j+1)*.31))),g:Array.from({length:H+64},(_,j)=>.02*Math.cos(j*.17)),b:.1};}

function fixtureMemory(){
 const {l,R,q}=P.fixture(),v=R("vocab"),schedule=[l.size],ref=q("q0",4,0,0),view=l.view(ref),p=Array.from({length:M.N},(_,i)=>.07*Math.sin(i*.13));
 const a=M.vectorForward(p,{x:view.x,y:null,support:view.rows,p0:view.p0},false),b=P.evaluateB(l,ref,v,schedule,{minKnown:1,maxMissing:.4,maxJS:1});
 check(b.ready&&b.viewIdentity===view.identity,"B fixture view");
 // B's diagnostic interface is NOT its final neural architecture. Share A's E read
 // for this bridge witness; encode B's 5 probabilities in a bounded 32-vector.
 return {A:[...a.mE,...a.mR],B:[...a.mE,...b.p,...Array(27).fill(0)],Bprob:b.p,viewIdentity:view.identity};
}

function toySuffix(h,W){return mat(W,h.map(Math.tanh));}

function suffixLoss(p,h,m,W,y){
 const a=connector(h,()=>m,p,true),z=toySuffix(a.h,W);
 return -Math.log(softmax(z)[y]);
}

function derivative(p,h,m,W,y,i,j){
 const a=connector(h,()=>m,p,true),z=toySuffix(a.h,W),s=softmax(z);
 const adj=a.h.map((x,k)=>(1-Math.tanh(x)**2)*W.reduce((v,row,l)=>v+row[k]*(s[l]-Number(l===y)),0));
 // derivative with respect to output projection coefficient; gate independent of W.
 return adj[i]*a.gate*m[j];
}

function cacheKey(v){return E.canonical(v);}

function toyCausal(tokens,injections,epoch){
 let h=0;const cache=[];
 for(let i=0;i<tokens.length;i++){h=Math.tanh(.7*h+tokens[i]+(injections[i]??0));cache.push(h);}
 return {cache,identity:cacheKey({tokens,injections,epoch,arithmetic:"toy-causal-v1"})};
}

function continueCausal(cache,next,expectedIdentity){
 check(cache.identity===expectedIdentity,"cache dependency mismatch");
 return Math.tanh(.7*cache.cache.at(-1)+next);
}

function run(){
 const tests=[];const test=(name,f)=>{try{f();tests.push({name,status:"PASS"});}catch(e){tests.push({name,status:"FAIL",error:String(e)});}};
 const reject=f=>{let caught=false;try{f();}catch(e){caught=true;}check(caught,"expected rejection");};
 let mem,rows=[],gradChecks=0,maxGradError=0,klCases=0,maxRatio=0,cacheCase=null,infoCase=null;
 test("A projection parameter formula matches existing graph and verified candidate widths",()=>{
  const a=countA(64);check(a.parameters===M.N-5248,"old graph count");
  for(const [name,H,expected] of [["SmolLM2-360M",960,105146],["Qwen3-0.6B-Base",1024,111674],["Qwen3-1.7B-Base",2048,216122]]){
   const r=countA(H);check(r.parameters===expected&&r.parameters===6938+102*H+288,"count");rows.push({name,H,parameters:r.parameters});
  }
 });
 test("same historical view yields actual A and bounded B diagnostic memory bridge",()=>{
  mem=fixtureMemory();for(const m of [mem.A,mem.B])check(m.length===64&&finite(m)&&m.every(x=>Math.abs(x)<=1),"memory contract");
  check(mem.Bprob.length===5,"B predictive mixture");
 });
 test("disabled bridge exact identity before any memory or parameter read",()=>{
  const h=[1,-2,0,.2],out=connector(h,()=>{throw Error("must not read memory");},null,false);
  check(same(out.h,h)&&out.gate===0&&out.memory===null,"identity");
  reject(()=>connector(h,()=>Array(64).fill(NaN),toyParams(4),true));
 });
 test("both A/B bounded active residual and downstream KL bound on frozen toy suffix",()=>{
  mem??=fixtureMemory();
  for(const m of [mem.A,mem.B])for(let t=0;t<20;t++){
   const H=5,h=Array.from({length:H},(_,i)=>Math.sin((i+1)*(t+1))),p=toyParams(H);
   const W=Array.from({length:5},(_,i)=>Array.from({length:H},(_,j)=>.7*Math.cos((i+1)*(j+1)*.23)));
   const a=connector(h,()=>m,p,true),base=toySuffix(h,W),changed=toySuffix(a.h,W),d=changed.map((x,i)=>x-base[i]),range=Math.max(...d)-Math.min(...d);
   const frob=Math.sqrt(p.W.reduce((s,r)=>s+dot(r,r),0)),k=kl(softmax(base),softmax(changed)),bound=range*range/8;
   check(norm(a.residual)<=a.gate*frob*norm(m)+1e-12&&k<=bound+1e-12&&k>=-1e-12,"perturbation or KL");
   if(bound>1e-15)maxRatio=Math.max(maxRatio,k/bound);klCases++;
  }
 });
 test("frozen suffix still transmits adapter gradient; finite difference on both memory inputs",()=>{
  mem??=fixtureMemory();const H=5,h=[.2,-.1,.3,.5,-.4],W=Array.from({length:5},(_,i)=>Array.from({length:H},(_,j)=>.7*Math.cos((i+1)*(j+1)*.23))),p=toyParams(H);
  const frozen=E.canonical(W);let nonzero=0;
  for(const m of [mem.A,mem.B])for(let i=0;i<H;i++)for(let j of [0,4,5,6,32,33,36,63]){
   const a=JSON.parse(JSON.stringify(p)),b=JSON.parse(JSON.stringify(p)),d=1e-5;a.W[i][j]+=d;b.W[i][j]-=d;
   const fd=(suffixLoss(a,h,m,W,0)-suffixLoss(b,h,m,W,0))/(2*d),g=derivative(p,h,m,W,0,i,j),err=Math.abs(fd-g);
   maxGradError=Math.max(maxGradError,err);check(err<1e-8,"gradient");if(Math.abs(g)>1e-9)nonzero++;gradChecks++;
  }
  check(nonzero>0&&frozen===E.canonical(W),"frozen or detached");
 });
 test("active memory can change a frozen downstream output; frozen does not imply retention",()=>{
  const h=[0,0],m=Array(64).fill(0);m[0]=1;
  const p={W:[Array(64).fill(0),Array(64).fill(0)],g:Array(66).fill(0),b:0};p.W[0][0]=4;
  const W=[[2,0],[-2,0]],a=softmax(toySuffix(h,W)),b=softmax(toySuffix(connector(h,()=>m,p,true).h,W));
  check(kl(a,b)>.1&&maxdiff(a,b)>.1,"retention counterexample");
 });
 test("changed memory epoch invalidates dependent cached prefix; rebuild equals full causal replay",()=>{
  const tokens=[.2,.3,.4],old=toyCausal(tokens,{1:.8},"memory-old"),fresh=toyCausal(tokens,{1:-.8},"memory-revised");
  check(old.cache[0]===fresh.cache[0]&&old.cache[1]!==fresh.cache[1]&&old.cache[2]!==fresh.cache[2],"causal dependency");
  reject(()=>continueCausal(old,.5,fresh.identity));
  const sameEpochDifferentContent=toyCausal(tokens,{1:-.8},"memory-old");
  reject(()=>continueCausal(old,.5,sameEpochDifferentContent.identity));
  const stale=continueCausal(old,.5,old.identity),correct=continueCausal(fresh,.5,fresh.identity),oracle=toyCausal([...tokens,.5],{1:-.8},"memory-revised").cache.at(-1);
  check(correct===oracle&&Math.abs(stale-correct)>.01,"cache counterexample");cacheCase={stale,rebuilt:correct,absoluteDifference:Math.abs(stale-correct)};
 });
 test("parameter count covers dimensions but not an added B encoder or LM adaptation",()=>{
  for(const H of [64,960,1024,2048])check(countA(H,[2,3,4,5,6,7,8,9,10]).parameters===6938+102*H+8*54,"general vocabulary count");
  check(countA(1024).parameters-countA(960).parameters===64*102,"backbone-width increment");
 });
 test("conditional information gain measures distinguishing evidence, not surprising evidence alone",()=>{
  // A declared toy predictive joint law: two equally likely hypotheses, binary observation.
  // Same rare event probabilities -> zero I(H;Y), despite high surprisal.
  function info(a,b){const p=[(a+b)/2,1-(a+b)/2];return .5*kl([a,1-a],p)+.5*kl([b,1-b],p);}
  const rare=info(.01,.01),distinguishing=info(.9,.1);
  check(Math.abs(rare)<1e-14&&distinguishing>0&&distinguishing<=Math.log(2),"information law");
  infoCase={rareEventSurprisal:-Math.log(.01),rareEventInformation:rare,distinguishingInformation:distinguishing};
 });
 return {passed:tests.filter(t=>t.status==="PASS").length,failed:tests.filter(t=>t.status==="FAIL").length,tests,parameterEstimates:rows,gradientChecks:gradChecks,maxGradientError:maxGradError,klBoundCases:klCases,maxKLToBoundRatio:maxRatio,cacheCase,infoCase,scope:"M3 shared bridge mathematical witness. Actual A/B fixture memory read; B diagnostic vector only. Toy frozen suffix and causal recurrence, not transformer KV implementation, pretrained checkpoint loading, training, efficacy or M6."};
}
export {countA,connector,run};
if(process.argv[1]&&import.meta.url===pathToFileURL(process.argv[1]).href){const r=run();console.log(JSON.stringify(r,null,2));if(r.failed)process.exitCode=1;}
