// M3 parallel pilot 007: fixed-declaration evidence weighting, not model training.
import {pathToFileURL} from "node:url";
import * as E from './evidence-contract-v0.2.mjs';
import * as O from './outcome-transfer-v0.1.mjs';
import * as M from './math-backward-v0.2.mjs';
import * as A from './math-admission-v0.2.mjs';
import * as B from './math-parallel-pilot-v0.6.mjs';
const C=M.C,KEYS=[...O.DKEY,...O.XKEY],FLOOR=.25;
function check(v,m){if(!v)throw Error(m);}

function copy(x){return JSON.parse(E.canonical(x));}

function same(a,b){return E.canonical(a)===E.canonical(b);}

function cmp(a,b){return a<b?-1:a>b?1:0;}

function key(r){return E.canonical([r.namespace,r.id]);}

function diff(a,b){check(a.length===b.length,"shape");return a.reduce((m,x,i)=>Math.max(m,Math.abs(x-b[i])),0);}

function vec(x){return Array.from(x.v);}

function sum(x){return x.reduce((a,b)=>a+b,0);}

function registry(s,r,k){const x=s.active.find(a=>a.registryKind===k&&a.revision===key(r));check(x,"missing "+k);return x;}

function info(p,q){
 check([p,q].every(x=>Array.isArray(x)&&x.length===5&&x.every(v=>Number.isFinite(v)&&v>=0)&&Math.abs(sum(x)-1)<1e-12),"probability simplex");
 const m=p.map((v,i)=>(v+q[i])/2),kl=x=>sum(x.map((v,i)=>v===0?0:v*Math.log(v/m[i])));
 const j=(kl(p)+kl(q))/2;check(j>=-1e-12&&j<=Math.log(2)+1e-12,"JS bound");return Math.max(0,Math.min(Math.log(2),j));
}

function ruleForecast(fail){return Array.from({length:5},(_,j)=>j===(fail?4:0)?.8:.05);}

function factor(raw,x,mode){
 const a=raw.auth,n=raw.network,ia=KEYS.indexOf("auth"),inn=KEYS.indexOf("network");
 const known=x[ia]>=2&&x[inn]>=2&&["valid","invalid"].includes(a)&&["online","offline"].includes(n);
 const I=known?info(ruleForecast(a==="invalid"),ruleForecast(n==="offline")):null;
 return {I,importance:mode==="uniform"?1:FLOOR+(1-FLOOR)*(I??0)/Math.log(2)};
}

function partition(rows){
 const m=new Map();for(const r of rows){const a=m.get(r.cluster)??[];a.push(r);m.set(r.cluster,a);}
 return [...m].sort(([a],[b])=>cmp(a,b)).map(([k,rs])=>[k,rs.slice().sort((a,b)=>cmp(a.revision,b.revision))]);
}

function budgetRows(rows){
 check(Array.isArray(rows)&&rows.length<=C.cap,"row cap");
 const ids=new Set(),captures=new Set();
 for(const r of rows){
  check(typeof r.revision==="string"&&r.revision.length>0&&!ids.has(r.revision)&&typeof r.capture==="string"&&r.capture.length>0&&!captures.has(r.capture),"duplicate contributor");
  ids.add(r.revision);captures.add(r.capture);
  check(typeof r.cluster==="string"&&r.cluster.length>0&&r.cluster!=="unknown"&&typeof r.g==="string"&&r.g.length>0,"unknown cluster");
  check(Number.isFinite(r.rho)&&r.rho>=0&&r.rho<=1&&Number.isFinite(r.importance)&&r.importance>=FLOOR&&r.importance<=1,"factor range");
  check(Array.isArray(r.x)&&r.x.length===C.J&&r.x.every((x,j)=>Number.isInteger(x)&&x>=0&&x<C.V[j])&&(r.y===null||Number.isInteger(r.y)&&r.y>=0&&r.y<5),"row");
 }
 const weighted=partition(rows).flatMap(([,rs])=>rs.map(r=>({...copy(r),w:r.rho*r.importance/rs.length})));
 const clusters=partition(weighted),mass=sum(weighted.map(r=>r.w)),known=sum(weighted.filter(r=>r.y!==null).map(r=>r.w)),missing=sum(weighted.filter(r=>r.y===null).map(r=>r.w));
 const rawMissing=sum(clusters.map(([,rs])=>rs.filter(r=>r.y===null).length/rs.length));
 check(clusters.every(([,rs])=>sum(rs.map(r=>r.w))<=1+1e-12)&&mass<=clusters.length+1e-12,"cluster cap");
 return {rows:weighted,clusters:clusters.length,mass,known,missing,rawMissing,rawMissingFraction:clusters.length?rawMissing/clusters.length:null,weightedMissingFraction:mass>0?missing/mass:null};
}

class FrozenEvidencePolicy{
 #ledger;#manifest;#vref;#declarations;#mode;#identity;#cutoff;
 constructor(l,manifest,vref,declarations,mode="information",declarationCutoff=l.size){
  check(l instanceof A.MathLedger&&["uniform","information"].includes(mode),"policy");
  const s=l.snapshot(declarationCutoff),m=registry(s,manifest,"manifest");
  check(!s.archive.some(r=>r.registryKind==="capture"&&r.data.manifestRevision===m.revision),"declare before captures");
  const ids=new Set([...m.data.train,...m.data.validation,...m.data.test].map(key)),d=new Map();
  check(Array.isArray(declarations),"declarations");
  for(const x of declarations){
   const k=key(x.capture);check(ids.has(k)&&!d.has(k)&&typeof x.cluster==="string"&&x.cluster.length>0&&x.cluster!=="unknown"&&Number.isFinite(x.rho)&&x.rho>=0&&x.rho<=1,"declaration");
   d.set(k,{cluster:x.cluster,rho:x.rho});
  }
  check(d.size===ids.size,"all capture declarations required");
  // Cluster IDs are a trusted declaration of possible dependence, not proof of independence.
  this.#ledger=l;this.#manifest=m.revision;this.#vref=copy(vref);this.#declarations=d;this.#mode=mode;this.#cutoff=s.seq;
  this.#identity=E.canonical({version:"cluster-information-v1",manifest:m.revision,vocabRef:vref,cutoff:s.seq,mode,declarations:[...d].sort(([a],[b])=>cmp(a,b)),floor:FLOOR,forecast:"two-fixed-status-rules-v1"});
 }
 get identity(){return this.#identity;}
 get declarationCutoff(){return this.#cutoff;}
 replayAtDeclaration(ledger){
  check(ledger instanceof A.MathLedger&&ledger.size===this.#cutoff
   &&ledger.prefixIdentity()===this.#ledger.prefixIdentity(this.#cutoff),"policy declaration history");
  return FrozenEvidencePolicy.recover(ledger,this.#identity);
 }
 static recover(ledger,identity){
  const {manifest,vocabRef,mode,cutoff,declarations}=JSON.parse(identity);
  const ref=id=>{const [namespace,name]=JSON.parse(id);return {namespace,id:name};};
  const entries=declarations.map(([id,attributes])=>({capture:ref(id),...attributes}));
  const policy=new FrozenEvidencePolicy(ledger,ref(manifest),vocabRef,entries,mode,cutoff);
  check(policy.identity===identity,"policy replay identity");
  return policy;
 }
 boundTo(l,vref){return this.#ledger===l&&same(vref,this.#vref);}
 prepare(cutoff,rows){
  check(cutoff>=this.#cutoff,"policy cutoff");
  const s=this.#ledger.snapshot(cutoff),v=registry(s,this.#vref,"vocabulary"),caps=new Map(s.archive.filter(r=>r.registryKind==="capture").map(r=>[r.revision,r])),obs=new Map(s.active.filter(r=>r.kind==="observation").map(r=>[r.revision,r]));
  check(v.data.manifestRevision===this.#manifest&&same(v.data.values.map(x=>x.length+2),C.V),"frozen vocabulary domain");
  const enriched=rows.map(r=>{
   const o=obs.get(r.revision),c=o&&caps.get(o.captureRevision),d=c&&this.#declarations.get(c.revision);
   check(c&&d&&c.data.manifestRevision===this.#manifest&&c.availableSeq>this.#cutoff,"undeclared contributor");
   check(c.availableSeq<o.availableSeq&&r.g===o.group&&r.y===(o.status===null?null:O.LABELS.indexOf(O.STATUS[o.status])),"observation identity");
   check(v.availableSeq<=cutoff,"vocabulary");
   const encoded=KEYS.map((k,j)=>c.data.raw[k]===null?0:2+v.data.values[j].indexOf(c.data.raw[k]));check(same(encoded,r.x),"feature mismatch");
   return {...r,capture:c.revision,...d,...factor(c.data.raw,r.x,this.#mode)};
  });
  return budgetRows(enriched);
 }
 view(ref){
  const v=this.#ledger.view(ref),s=this.#ledger.snapshot(v.cutoff),q=registry(s,ref,"capture"),d=this.#declarations.get(q.revision);
  check(d&&q.data.manifestRevision===this.#manifest&&v.vocabRevision===key(this.#vref),"query declaration/vocabulary");
  const full=this.prepare(v.cutoff,v.rows.map((r,i)=>({...r,revision:v.provenance[i].revision})));
  // Exclude entire declared query cluster, not just the existing retry group.
  const admitted=full.rows.filter(r=>r.cluster!==d.cluster),filtered=budgetRows(admitted);
  return {...filtered,query:{x:v.x,y:null,p0:v.p0},cutoff:v.cutoff,vocab:v.vocabRevision,viewIdentity:v.identity,excluded:full.rows.length-admitted.length};
 }
}

function graphSetup(p,q,T=new M.VectorTape(),{prototypeBank=true}={}){
 const W=B.weights(T,p),F=M.feature(T,W,q.x),h=T.tanh(T.affine(W.Wh,F.x,C.H)),kq=T.tanh(T.plus(T.affine(W.Wk,F.x,C.M),T.affine(W.Wq,h,C.M,false)));
 const p0=q.p0??Array(5).fill(.2);check(p0.length===5&&p0.every(v=>Number.isFinite(v)&&v>=.01)&&Math.abs(sum(p0)-1)<1e-12,"prior");
 return {T,W,F,h,kq,p0,ready:F.mask.every(Boolean),slots:prototypeBank?B.prototypes(T,W):[],inv:T.c(1/Math.sqrt(C.M))};
}

function encode(T,W,rows){return rows.map(r=>({...B.encodeRow(T,W,r),f:M.feature(T,W,r.x),w:r.w}));}

function slotSums(T,slots,fs,mode,F){
 let r=0;const state=[];
 for(let j=0;j<C.J;j++)for(let k=j+1;k<C.J;k++,r++){
  const slot=slots[r],tq=mode==="A"?M.pairSignature(T,F,j,k):slot.k,dim=mode==="A"?3*C.d:C.M;
  let S=T.zero(C.M),n=T.c(0);
  for(const i of fs){
   if(mode==="A"&&(!F.mask[j]||!F.mask[k]||!i.f.mask[j]||!i.f.mask[k]))continue;
   const d=T.minus(mode==="A"?M.pairSignature(T,i.f,j,k):i.k,tq),dist=T.scale(T.dot(d,d),T.c(1/dim));
   const a=T.scale(T.exp(T.scale(T.had(slot.gamma,dist),T.c(-1))),T.c(i.w/C.P));
   S=T.plus(S,T.scale(i.u,a));n=T.plus(n,a);
  }
  state.push({S,n});
 }
 return state;
}

function flatten(K){return K.flatMap(r=>[...r.S,r.n]);}

function stateValues(K){return K.map(r=>({S:vec(r.S),n:r.n.v[0]}));}

function validState(K,mass){check(K.length===C.P&&K.every(r=>r.S.length===C.M&&r.n>=0&&r.n<=mass/C.P+1e-12&&r.S.every(v=>Number.isFinite(v)&&Math.abs(v)<=r.n+1e-12))&&sum(K.map(r=>r.n))<=mass+1e-12,"state mass");}

function finish(G,fs,K,q,needGrad,slotLimit=C.P){
 const {T,W,h,kq,p0,ready,slots,inv}=G;
 let se=T.zero(C.M),ne=T.c(C.eps),rr=T.zero(C.M),rn=T.c(C.eps);
 if(ready){
  for(const i of fs){const b=T.scale(T.exp(T.scale(T.dot(kq,i.k),inv)),T.c(i.w));se=T.plus(se,T.scale(i.u,b));ne=T.plus(ne,b);}
  for(let r=0;r<slotLimit;r++){
   const {S,n}=K[r],slot=slots[r],z=T.cat(T.divide(S,T.plus(n,T.c(C.eps))),T.log(T.plus(n,T.c(1))));
   const val=T.tanh(T.affine(W.Wr,T.cat(slot.c,z),C.M)),a=T.had(n,T.exp(T.scale(T.dot(kq,slot.k),inv)));
   rr=T.plus(rr,T.scale(val,a));rn=T.plus(rn,a);
  }
 }
 const mE=T.divide(se,ne),mR=T.divide(rr,rn),mem=T.cat(mE,mR),g=ready&&fs.some(i=>i.w>0)?T.sigmoid(T.affine(W.gate,T.cat(h,mem),1)):T.c(0);
 const hp=T.plus(h,T.scale(T.affine(W.Wo,mem,C.H,false),g)),s=T.softmax(T.plus(T.affine(W.Wy,hp,C.Y),T.c(p0.map(Math.log)))),p=T.plus(T.scale(s,T.c(1-C.kappa)),T.c(p0.map(v=>C.kappa*v)));
 let loss=null,grad=null;
 if(q.y!==null){check(Number.isInteger(q.y)&&q.y>=0&&q.y<5,"target");const L=T.scale(T.log(T.slice(p,q.y,1)),T.c(-1));loss=L.v[0];if(needGrad&&!T.plan){T.backward(L);grad=M.shapes.flatMap(([name])=>Array.from(W[name].g));check(grad.length===M.N&&grad.every(Number.isFinite),"gradient");}}
 const prob=vec(p);if(!T.plan)check(prob.every(v=>Number.isFinite(v)&&v>=1e-4-1e-15)&&Math.abs(sum(prob)-1)<1e-12,"output");
 return {p:prob,loss,grad,h:vec(h),hp:vec(hp),mE:vec(mE),mR:vec(mR),state:stateValues(K)};
}

function weightedForward(p,q,rows,mode,grad=true){
 check(mode==="A"||mode==="B","mode");const b=budgetRows(rows),G=graphSetup(p,q),fs=encode(G.T,G.W,b.rows);
 const K=slotSums(G.T,G.slots,mode==="A"&&!G.ready?[]:fs,mode,G.F);validState(stateValues(K),b.mass);
 return finish(G,fs,K,q,grad);
}

function serializeCluster(p,rows){
 const T=new M.VectorTape(),W=B.weights(T,p),slots=B.prototypes(T,W),fs=encode(T,W,rows),K=stateValues(slotSums(T,slots,fs,"B",null));
 validState(K,sum(rows.map(r=>r.w)));
 return {encoded:fs.map(e=>({k:vec(e.k),u:vec(e.u),w:e.w})),K};
}

function mergeStates(states){
 const K=Array.from({length:C.P},()=>({S:Array(C.M).fill(0),n:0}));
 for(const s of states)for(let j=0;j<C.P;j++){K[j].n+=s.K[j].n;for(let k=0;k<C.M;k++)K[j].S[k]+=s.K[j].S[k];}
 return K;
}

class WeightedBank{
 #l;#policy;#v;#d;#p;#last=0;#groups=new Map();#pub=new Map();
 constructor(l,policy,v,d,p){check(l instanceof A.MathLedger&&policy instanceof FrozenEvidencePolicy&&policy.boundTo(l,v),"bank");M.validateParams(p);this.#l=l;this.#policy=policy;this.#v=copy(v);this.#d=copy(d);this.#p=Array.from(p);}
 publish(){
  const c=this.#l.size;check(c>this.#last,"publication sequence");const raw=B.cohort(this.#l,c,this.#v,this.#d),b=this.#policy.prepare(c,raw.rows),next=new Map();let computed=0,reused=0;
  for(const [cluster,rs] of partition(b.rows)){const fp=E.canonical(rs),old=this.#groups.get(cluster);if(old?.fp===fp){next.set(cluster,old);reused++;}else{next.set(cluster,{fp,rows:rs,...serializeCluster(this.#p,rs)});computed++;}}
  const groups=[...next.values()],K=mergeStates(groups);validState(K,b.mass);
  const pub={cutoff:c,vocab:raw.vocab,policy:this.#policy.identity,groups,K,mass:b.mass,computed,reused,removed:[...this.#groups.keys()].filter(x=>!next.has(x)).length};
  this.#groups=next;this.#pub.set(c,copy(pub));this.#last=c;return copy(pub);
 }
 at(c){const x=this.#pub.get(c);check(x,"unpublished");return copy(x);}
 read(ref){
  const q=this.#policy.view(ref),pub=this.at(q.cutoff-1);check(pub.vocab===q.vocab&&pub.policy===this.#policy.identity,"publication dependencies");
  const selected=[],parts=partition(q.rows);
  for(const [cluster,rows] of parts){const g=pub.groups.find(x=>x.rows[0].cluster===cluster);if(!g||!same(g.rows,rows))return {p:q.query.p0,structurallyAdmissible:false,reason:"partial_or_unknown_cluster"};selected.push(g);}
  const G=graphSetup(this.#p,q.query),fs=selected.flatMap(g=>g.encoded.map(e=>({k:G.T.c(e.k),u:G.T.c(e.u),w:e.w}))),K=mergeStates(selected);validState(K,q.mass);
  return {...finish(G,fs,K.map(r=>({S:G.T.c(r.S),n:G.T.c(r.n)})),q.query,false),structurallyAdmissible:true,clusters:parts.length,mass:q.mass,excluded:q.excluded};
 }
}

function fixture(mode="information"){
 const l=new A.MathLedger(),R=id=>({namespace:"r",id}),Q=id=>({namespace:"s",id});
 const d={operation:"convert",inputUnit:"m",outputUnit:"cm",protocol:"rpc",schemaClass:"scalar"},aux={operation:"translate",inputUnit:"kg",outputUnit:"g",protocol:"http",schemaClass:"vector"};
 const ctx=(a,n)=>({auth:a?"invalid":"valid",network:n===null?null:n?"offline":"online",inputBand:a?"large":"small",actionShape:n?"two":"one"});
 for(const [id,desc] of [["src",d],["target",d],["aux",aux]])l.descriptor("r",id,0,{toolNamespace:"tools",tool:id,version:"1",environment:"lab",descriptor:desc});
 l.policy("r","policy",0,{allowedOperations:["convert","translate"]});l.prior("r","prior",0,Array(5).fill(.2));
 const train=["a00","a11","a01","a10","dup","missing","aux"],qs=["q0","q1","q2","q3","q4","q5","q6","q7"];
 l.manifest("r","manifest",0,{train:train.map(Q),vocabFit:train.map(Q),validation:[],test:qs.map(Q)});
 const decl=[...train,...qs].map(id=>({capture:Q(id),cluster:id==="dup"||id==="q5"?"a01":id==="q6"?"a00":id,rho:id==="missing"?.5:1}));
 const policy=new FrozenEvidencePolicy(l,R("manifest"),R("vocab"),decl,mode);
 const cap=(id,at,desc,context,group,decision=null)=>l.capture("s",id,at,{manifestRef:R("manifest"),descriptorRef:R(desc),context,group,episode:"e-"+id,decision});
 const obs=(id,rev,at,status,end=null)=>l.observe("s",id,rev,at,{observedAt:at,validFrom:0,validTo:end,status});
 for(const [id,a,n,desc,g] of [["a00",0,0,"src","g00"],["a11",1,1,"src","g11"],["a01",0,1,"src","g01"],["a10",1,0,"src","g10"],["dup",0,1,"src","other-retry-id"],["missing",1,null,"src","gm"],["aux",1,1,"aux","ga"]])cap(id,1,desc,ctx(a,n),g);
 obs("a00","a00r1",2,"OK");obs("a11","a11r1",2,"OTHER_ERROR");obs("aux","auxr1",2,"OK");
 l.vocabulary("r","vocab",3,R("manifest"));
 const dec={policyRef:R("policy"),priorRef:R("prior"),vocabRef:R("vocab"),supportRefs:[]};
 const q=(id,at,a=0,n=0,g=id)=>{cap(id,at,"target",ctx(a,n),g,dec);return Q(id);};
 return {l,R,Q,policy,obs,q,decl};
}

function params(){return Array.from({length:M.N},(_,i)=>.09*Math.sin((i+1)*.071)+.03*Math.cos((i+1)*.019));}

function simpleRows(){
 const x=Array(9).fill(2);
 return [0,1,2].map(i=>({revision:"r"+i,capture:"c"+i,cluster:i===1?"c0":"c"+i,g:"g"+i,x:x.map((v,j)=>j===i?v+1:v),y:i===2?null:i*4,rho:i===1?.5:1,importance:i===1?.8:.25}));
}

function jointInformation(duplicate){
 // P(H)=1/2, first binary sensor equals H with probability .9.
 // Y2 is either a literal copy of Y1, or conditionally independent given H.
 const cells=[];
 for(let h=0;h<2;h++)for(let y=0;y<2;y++)for(let z=0;z<2;z++){
  const a=y===h?.9:.1,b=duplicate?Number(y===z):z===h?.9:.1;
  cells.push({h,y,z,p:.5*a*b});
 }
 const mass=(f)=>sum(cells.filter(f).map(r=>r.p));
 let I1=0,I12=0,I2given1=0;
 for(const r of cells){if(r.p===0)continue;const py=mass(x=>x.y===r.y),pyz=mass(x=>x.y===r.y&&x.z===r.z),phy=mass(x=>x.h===r.h&&x.y===r.y);
  I1+=r.p*Math.log(phy/(.5*py));I12+=r.p*Math.log(r.p/(.5*pyz));I2given1+=r.p*Math.log(r.p*py/(phy*pyz));
 }
 return {I1,I12,I2given1};
}
function run(){
 const tests=[];const test=(name,f)=>{try{f();tests.push({name,status:"PASS"});}catch(e){tests.push({name,status:"FAIL",error:String(e.stack??e)});}};
 const reject=f=>{let b=false;try{f();}catch{b=true;}check(b,"expected rejection");};
 const p=params(),q={x:Array(9).fill(2),y:0,p0:Array(5).fill(.2)},rows=simpleRows();
 let metrics={},fd=0,maxFD=0,comparisons=0,maxReplay=0,maxRead=0,regression=0;
 test("P17 expected distinguishing information differs from surprisal and remains bounded",()=>{
  const sameRare=[.01,.2475,.2475,.2475,.2475],rare=info(sameRare,sameRare),j=info(ruleForecast(false),ruleForecast(true));
  check(rare===0&&j>.39&&j<.4&&info([1,0,0,0,0],[0,1,0,0,0])===Math.log(2),"information");
  metrics.info={identicalRareInformation:rare,identicalRareSurprisal:-Math.log(.01),disagreement:j,normalizedFactor:FLOOR+(1-FLOOR)*j/Math.log(2)};
 });
 test("conditional information distinguishes exact duplicate from conditionally independent sensor",()=>{
  const a=jointInformation(true),b=jointInformation(false);
  check(Math.abs(a.I2given1)<1e-12&&Math.abs(a.I12-a.I1)<1e-12&&b.I2given1>0&&Math.abs(b.I12-b.I1-b.I2given1)<1e-12&&b.I12<=Math.log(2),"chain rule");
  metrics.conditional={duplicate:a,conditionallyIndependent:b};
 });
 test("cluster cap, reliability attenuation, missing kept in denominator and invalid metadata rejected",()=>{
  const b=budgetRows(rows);check(Math.abs(b.mass-.575)<1e-12&&Math.abs(b.known-.325)<1e-12&&Math.abs(b.missing-.25)<1e-12,"mass");
  reject(()=>budgetRows([...rows,rows[0]]));reject(()=>budgetRows([{...rows[0],cluster:"unknown"}]));reject(()=>budgetRows([{...rows[0],rho:1.1}]));
  metrics.mass={total:b.mass,known:b.known,missing:b.missing,clusters:b.clusters};
 });
 test("weighted missing fraction cannot replace raw missingness and clusters are not sample size",()=>{
  const b=budgetRows([{...rows[0],rho:1,importance:1},{...rows[2],rho:0}]);
  check(b.rawMissingFraction===.5&&b.weightedMissingFraction===0&&b.known===1,"hidden missing");
  metrics.missingCounterexample={raw:b.rawMissingFraction,weighted:b.weightedMissingFraction};
 });
 test("uniform declared independent clusters recover historical A/B predictions and gradients",()=>{
  const r=rows.map((x,i)=>({...x,cluster:x.g,rho:1,importance:1})),t={...q,support:r.map(({x,y,g})=>({x,y,g}))};
  for(const mode of ["A","B"]){const a=weightedForward(p,q,r,mode),b=mode==="A"?M.vectorForward(p,t,true):B.neuralB(p,t,true);const e=Math.max(diff(a.p,b.p),diff(a.grad,b.grad));check(e<1e-12,"regression "+mode);regression=Math.max(regression,e);}
 });
 test("both actual weighted graphs differentiate through E/R and persistent B writer",()=>{
  for(const mode of ["A","B"]){const a=weightedForward(p,q,rows,mode);let off=0;
   for(const [name,n] of M.shapes){let j=off;for(let k=off;k<off+n;k++)if(Math.abs(a.grad[k])>Math.abs(a.grad[j]))j=k;check(Math.abs(a.grad[j])>1e-13,"inactive "+mode+"/"+name);
    const x=p.slice(),y=p.slice(),d=1e-5;x[j]+=d;y[j]-=d;const g=(weightedForward(x,q,rows,mode,false).loss-weightedForward(y,q,rows,mode,false).loss)/(2*d),err=Math.abs(g-a.grad[j]);check(err<5e-8,"gradient");fd++;maxFD=Math.max(maxFD,err);off+=n;}
  }
 });
 test("same declared dependence cluster prevents duplicated homogeneous retry inflation in both models",()=>{
  const r={...rows[0],importance:1},dup={...r,revision:"duplicate",capture:"duplicate",g:"distinct-retry-id"},ind={...dup,cluster:"independent"};
  const a=budgetRows([r]),b=budgetRows([r,dup]),c=budgetRows([r,ind]);
  check(a.mass===1&&b.mass===1&&c.mass===2,"mass replication");
  metrics.repeat={};
  for(const mode of ["A","B"]){const x=weightedForward(p,q,[r],mode,false),y=weightedForward(p,q,[r,dup],mode,false),z=weightedForward(p,q,[r,ind],mode,false);check(diff(x.p,y.p)<1e-12&&diff(x.p,z.p)>0,"repeat");
   metrics.repeat[mode]={sameClusterDifference:diff(x.p,y.p),separateClusterDifference:diff(x.p,z.p)};}
 });
 test("partial duplication of heterogeneous cluster still changes mean; no independence estimator claim",()=>{
  const a={...rows[0],rho:1,importance:1},b={...rows[1],rho:1,importance:1},d={...a,revision:"extra",capture:"extra"};
  const r=weightedForward(p,q,[a,b],"B",false),s=weightedForward(p,q,[a,b,d],"B",false);check(diff(flatten(r.state),flatten(s.state))>0,"heterogeneous");
  metrics.heterogeneousStateChange=diff(flatten(r.state),flatten(s.state));
 });
 test("zero reliability cannot force memory use and information does not change with label",()=>{
  const r=rows.map(x=>({...x,rho:0}));
  for(const mode of ["A","B"]){const a=weightedForward(p,q,r,mode,false);check(same(a.h,a.hp)&&a.mE.every(v=>v===0)&&a.mR.every(v=>v===0),"zero gate");}
  const f=fixture(),{l,R,policy,obs}=f;obs("a01","a01r1",4,"OK");
  let a=policy.prepare(l.size,B.cohort(l,l.size,R("vocab"),R("src")).rows).rows.find(r=>r.capture===key(f.Q("a01")));
  l.correct("s","a01","a01r1","a01r2",5,{status:"OTHER_ERROR"},"correct");
  let b=policy.prepare(l.size,B.cohort(l,l.size,R("vocab"),R("src")).rows).rows.find(r=>r.capture===key(f.Q("a01")));
  check(a.y!==b.y&&a.I===b.I&&a.importance===b.importance&&a.w===b.w,"label-dependent weight");
 });
 test("predeclared metadata immutable, complete and bound before captures",()=>{
  const {l,R,policy,decl,q}=fixture(),id=policy.identity;decl[0].rho=0;
  reject(()=>new FrozenEvidencePolicy(l,R("manifest"),R("vocab"),decl));
  const a=policy.view(q("q0",4));check(policy.identity===id&&a.rows.find(r=>r.cluster==="a00").rho===1,"mutable");
  const other=fixture();reject(()=>new WeightedBank(other.l,policy,R("vocab"),R("src"),p));reject(()=>new WeightedBank(l,policy,R("wrong-vocab"),R("src"),p));
  const bad=B.cohort(l,l.size,R("vocab"),R("src")).rows;bad[0].y=bad[0].y===0?4:0;reject(()=>policy.prepare(l.size,bad));
 });
 test("persistent weighted B publication, correction/withdrawal and cluster-safe subset agree with fresh oracle",()=>{
  const {l,R,policy,obs,q}=fixture(),bank=new WeightedBank(l,policy,R("vocab"),R("src"),p),timeline=[];
  function publish(){const a=bank.publish(),b=new WeightedBank(l,policy,R("vocab"),R("src"),p).publish();check(same(a.K,b.K),"cache state");comparisons++;maxReplay=Math.max(maxReplay,diff(flatten(a.K),flatten(b.K)));timeline.push({cutoff:a.cutoff,reused:a.reused,computed:a.computed,removed:a.removed,mass:a.mass});return a;}
  function read(ref){const a=bank.read(ref),v=policy.view(ref),b=weightedForward(p,v.query,v.rows,"B",false);check(a.structurallyAdmissible,"read");const e=Math.max(diff(a.p,b.p),diff(flatten(a.state),flatten(b.state)));check(e<1e-12,"read oracle");maxRead=Math.max(maxRead,e);return a;}
  publish();const oldRef=q("q0",4),old=read(oldRef);
  obs("a01","a01r1",5,"OK");publish();read(q("q1",5));
  obs("dup","dupr1",6,"OK");publish();const a=read(q("q2",6));
  l.correct("s","a01","a01r1","a01r2",7,{status:"OTHER_ERROR"},"correct");const c=publish();const b=read(q("q3",7));check(c.computed===1&&c.reused===2&&diff(a.p,b.p)>0,"correction");
  l.retract("s","dup","dupr1",8,"withdraw");publish();read(q("q4",8));
  publish();const whole=q("q5",8),v=policy.view(whole),z=read(whole);check(v.excluded===1&&z.clusters===2,"query cluster");
  check(same(old,bank.read(oldRef)),"past changed");
  metrics.revision={timeline,correctionProbabilityChange:diff(a.p,b.p),wholeClusterExcluded:v.excluded};
 });
 test("fixed state safely excludes expired whole cluster but rejects expired partial cluster",()=>{
  const {l,R,policy,q,obs}=fixture(),bank=new WeightedBank(l,policy,R("vocab"),R("src"),p);
  obs("a01","a01r1",4,"OK",5);obs("dup","dupr1",4,"OK");bank.publish();
  const z=q("q0",5),a=bank.read(z);check(!a.structurallyAdmissible&&a.reason==="partial_or_unknown_cluster","partial expiry");
  bank.publish();const r=q("q1",5);check(bank.read(r).structurallyAdmissible,"republished partial");
  const f=fixture(),b=new WeightedBank(f.l,f.policy,f.R("vocab"),f.R("src"),p);f.obs("a01","a01r1",4,"OK",5);b.publish();
  const t=f.q("q0",5),read=b.read(t),v=f.policy.view(t),fresh=weightedForward(p,v.query,v.rows,"B",false);
  check(read.structurallyAdmissible&&diff(read.p,fresh.p)<1e-12,"whole expiry");
 });
 test("partial cluster via original group exclusion is rejected, not silently renormalized",()=>{
  const {l,R,policy,q,obs}=fixture(),bank=new WeightedBank(l,policy,R("vocab"),R("src"),p);
  obs("a01","a01r1",4,"OK");obs("dup","dupr1",4,"OK");bank.publish();
  const v=q("q0",4,0,0,"g01"),a=bank.read(v);check(!a.structurallyAdmissible&&a.reason==="partial_or_unknown_cluster","partial");
 });
 return {passed:tests.filter(t=>t.status==="PASS").length,failed:tests.filter(t=>t.status==="FAIL").length,tests,metrics,finiteDifferenceCoordinates:fd,maxFiniteDifferenceError:maxFD,baselineMaxProbabilityOrGradientDifference:regression,publicationComparisons:comparisons,publicationCoordinates:comparisons*1188,maxPublicationDiscrepancy:maxReplay,maxReadDiscrepancy:maxRead,scope:"M3 declared dependence-cluster and fixed ex-ante predictive-information weighting of actual A/B tensor graphs; no learned reliability, automatic dependence identification, training, LLM integration, or efficacy."};
}
export {FrozenEvidencePolicy,WeightedBank,weightedForward,budgetRows,fixture,graphSetup,encode,finish,run};
if(process.argv[1]&&import.meta.url===pathToFileURL(process.argv[1]).href){const r=run();console.log(JSON.stringify(r,null,2));if(r.failed)process.exitCode=1;}
