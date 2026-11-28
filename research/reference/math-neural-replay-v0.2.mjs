// M3 G03: exact grouped inference on actual historical E/R contribution terms. No learning.
import {pathToFileURL} from "node:url";
import * as E from './evidence-contract-v0.2.mjs';
import * as M from './math-backward-v0.2.mjs';
import * as N from './math-numerical-v0.2.mjs';
import * as A from './math-admission-v0.2.mjs';
import {legacyForward} from './math-replay-legacy-v0.2.mjs';
const Legacy={vectorForward:legacyForward};
const SLOTS=37,WIDTH=33;
function check(ok,msg){if(!ok)throw Error(msg);}

function same(a,b){return E.canonical(a)===E.canonical(b);}

function zero(){return Array(WIDTH).fill(0n);}

function add(a,b,sign=1n){for(let k=0;k<WIDTH;k++)a[k]+=sign*b[k];return a;}

function diff(a,b){check(a.length===b.length,"shape");return a.reduce((m,v,j)=>Math.max(m,Math.abs(v-b[j])),0);}

function validateTerm(t){check(Array.isArray(t)&&t.length===WIDTH&&t.every(Number.isFinite)&&t[32]>=0&&t[32]<=300,"term domain");check(t.slice(0,32).every(v=>Math.abs(v)<=t[32]),"mass bound");}

function directBlock(terms){
 // Independent row-wise exact sum of terms actually emitted by the neural graph.
 const s=zero();for(const r of terms){validateTerm(r.term);for(let j=0;j<WIDTH;j++)s[j]+=N.units(r.term[j]);}return s;
}

function validateAggregate(s){check(s[32]>=0n&&s.slice(0,32).every(x=>x>=-s[32]&&x<=s[32]),"aggregate bound");}

class ExactNeuralReplay{
 #ledger;#version=null;#blocks=[];
 constructor(ledger){check(ledger instanceof A.MathLedger,"authoritative ledger required");this.#ledger=ledger;}
 infer(queryRef,params){
  check(Array.isArray(params)&&params.length===M.N&&params.every(x=>Number.isFinite(x)&&x>=-5&&x<=5),"parameter domain");
  const v=this.#ledger.view(queryRef);
  check(same(v.vocabSizes,M.C.V)&&v.rows.length===v.provenance.length,"view shape");
  const q={x:v.x,y:null,support:v.rows,p0:v.p0};
  const cap=this.#ledger.snapshot().archive.find(r=>r.revision===v.queryRevision);
  check(cap?.registryKind==="capture","capture lineage");
  // Includes parameter contents, not a caller-provided version name. Time/cutoff/support changes
  // are handled by regenerating all current terms; changes in model/context/registry force rebuild.
  const version=E.canonical({graph:"ER-vector-v0.2-exact-term-audit-v1",params,x:v.x,p0:v.p0,vocab:v.vocabRevision,prior:v.priorRevision,policy:v.policyRevision,descriptor:cap.data.descriptorRevision,manifest:cap.data.manifestRevision,groupRule:"one-over-all-eligible-group-members",arithmetic:"historical-rounded-weight-then-value"});
  const rebuild=version!==this.#version,draft=[],changed=new Set(),reused=new Set(),states=[],rawTerms=[];
  const audit={reduce:(slot,terms)=>{
   check(slot===draft.length&&slot<SLOTS,"slot order");
   const old=rebuild?null:this.#blocks[slot],fresh=new Map(),grouped=new Map();
   const indices=new Set();
   for(const t of terms){
    check(Number.isInteger(t.index)&&t.index>=0&&t.index<v.rows.length&&!indices.has(t.index),"term provenance index");indices.add(t.index);
    check(t.group===v.rows[t.index].g,"term group mismatch");validateTerm(t.term);
    const g=grouped.get(t.group)??[];g.push({revision:v.provenance[t.index].revision,term:t.term});grouped.set(t.group,g);
   }
   const total=old?old.total.slice():zero();
   if(old)for(const [g,o] of old.groups)if(!grouped.has(g)){add(total,o.z,-1n);changed.add(g);}
   for(const [g,rows] of grouped){
    rows.sort((a,b)=>a.revision<b.revision?-1:a.revision>b.revision?1:0);
    const fingerprint=E.canonical(rows),prev=old?.groups.get(g);
    if(prev?.fingerprint===fingerprint){fresh.set(g,prev);reused.add(g);continue;}
    const z=zero();for(const row of rows)for(let j=0;j<WIDTH;j++)z[j]+=N.units(row.term[j]);
    if(prev)add(total,prev.z,-1n);add(total,z);fresh.set(g,{fingerprint,z});changed.add(g);
   }
   validateAggregate(total);const oracle=directBlock(terms);
   check(total.every((n,j)=>n===oracle[j]),"exact neural replay differs from direct sum");
   const rounded=total.map(N.roundUnits);
   draft.push({total,groups:fresh});states.push(...total.map(String));rawTerms.push(terms.length);
   return rounded;
  }};
  const p=M.vectorForward(params,q,false,audit);
  check(draft.length===SLOTS&&states.length===SLOTS*WIDTH,"full state");
  // No old state is mutated before the whole forward and replay checks succeed.
  this.#version=version;this.#blocks=draft;
  return {p:p.p,h:p.h,hp:p.hp,mE:p.mE,mR:p.mR,masses:p.masses,viewIdentity:v.identity,exact:states,rebuild,changedGroups:changed.size,reusedGroups:reused.size,rawTerms};
 }
}

function fixture(){
 const l=new A.MathLedger(),R=id=>({namespace:"reg",id}),Q=id=>({namespace:"s",id});
 const d={operation:"convert",inputUnit:"m",outputUnit:"cm",protocol:"rpc",schemaClass:"scalar"},d2={operation:"translate",inputUnit:"kg",outputUnit:"g",protocol:"http",schemaClass:"vector"};
 const x={auth:"valid",network:"online",inputBand:"small",actionShape:"one"},x2={auth:"invalid",network:"offline",inputBand:"large",actionShape:"two"};
 for(const [id,tool,desc] of [["src","src",d],["target","target",d],["aux","aux",d2],["missing","missing",{...d,inputUnit:null}]]){
  l.descriptor("reg",id,0,{toolNamespace:"tools",tool,version:"1",environment:"lab",descriptor:desc});
 }
 l.policy("reg","policy",0,{allowedOperations:["convert","translate"]});l.prior("reg","prior",0,Array(5).fill(.2));l.prior("reg","biased",0,[.6,.1,.1,.1,.1]);
 const train=["a","b","c","d","e","exp","later","missingSrc"],test=Array.from({length:64},(_,i)=>"q"+i);
 l.manifest("reg","manifest",0,{train:train.map(Q),vocabFit:train.map(Q),validation:[],test:test.map(Q)});
 const capture=(id,at,descriptor,context,group,decision=null)=>l.capture("s",id,at,{manifestRef:R("manifest"),descriptorRef:R(descriptor),context,group,episode:"ep-"+id,decision});
 const obs=(id,rev,at,status,validTo=null)=>l.observe("s",id,rev,at,{observedAt:at,validFrom:0,validTo,status});
 capture("a",1,"src",x,"g1");capture("b",1,"src",x2,"g1");capture("c",1,"src",x,"g2");capture("d",1,"aux",x2,"g3");
 capture("e",1,"src",{...x,network:null},"g4");capture("exp",1,"src",x,"g5");capture("later",1,"src",x2,"g6");capture("missingSrc",1,"missing",x,"g7");
 obs("a","a1",2,"OK");obs("b","b1",2,"AUTH_REJECTED");obs("c","c1",2,"TRANSPORT_ERROR");obs("d","d1",2,"OK");obs("e","e1",2,null);obs("exp","exp1",2,"OK",7);obs("missingSrc","missing1",2,"OK");
 l.vocabulary("reg","vocab",3,R("manifest"));
 const dec={policyRef:R("policy"),priorRef:R("prior"),vocabRef:R("vocab"),supportRefs:[]};
 let idx=0;const query=(at,over={})=>{const id="q"+idx++;capture(id,at,over.descriptor??"target",over.context??x,"query-group",over.decision??dec);return Q(id);};
 return {l,Q,R,query,obs,x,x2,dec};
}

function params(salt=1){return Array.from({length:M.N},(_,i)=>.08*Math.sin((i+1)*.37*salt)+.025*Math.cos((i+1)*.13));}

function run(){
 const tests=[];const test=(name,f)=>{try{f();tests.push({name,status:"PASS"});}catch(e){tests.push({name,status:"FAIL",error:String(e)});}};
 const reject=f=>{let y=false;try{f();}catch(e){y=true;}check(y,"expected rejection");};
 let comparisons=0,coordinateComparisons=0,maxProbabilityDrift=0,maxReadoutDrift=0,changedPrediction=null,transitions=0,ordinaryRegressionError=0;
 const compare=(L,cache,ref,p)=>{
  const a=cache.infer(ref,p),b=new ExactNeuralReplay(L).infer(ref,p),ordinary=L.infer(ref,p);
  check(a.exact.length===SLOTS*WIDTH&&same(a.exact,b.exact)&&same(a.p,b.p)&&same(a.mE,b.mE)&&same(a.mR,b.mR)&&same(a.masses,b.masses),"cached vs fresh full replay");
  const err=diff(a.p,ordinary.p),read=Math.max(diff(a.mE,ordinary.mE),diff(a.mR,ordinary.mR),diff(a.masses,ordinary.masses));
  check(err<1e-10&&read<1e-10,"ordinary reference discrepancy");
  maxProbabilityDrift=Math.max(maxProbabilityDrift,err);maxReadoutDrift=Math.max(maxReadoutDrift,read);comparisons++;coordinateComparisons+=a.exact.length;return a;
 };
 test("ordinary inference remains unchanged and audit cannot enter backward or target evaluation",()=>{
  const {l,query}=fixture(),ref=query(4),v=l.view(ref),q={x:v.x,y:null,support:v.rows,p0:v.p0},p=params();
  const a=M.vectorForward(p,q,false),b=Legacy.vectorForward(p,q,false);
  ordinaryRegressionError=Math.max(diff(a.p,b.p),diff(a.mE,b.mE),diff(a.mR,b.mR));check(ordinaryRegressionError===0,"legacy regression");
  reject(()=>M.vectorForward(p,q,true,{reduce:()=>[]}));
  reject(()=>M.vectorForward(p,{...q,y:0},false,{reduce:()=>[]}));
 });
 test("ledger revision, group move, expiry, delayed addition and retraction reach exact final prediction",()=>{
  const {l,query,obs}=fixture(),cache=new ExactNeuralReplay(l),p=params(),q0=query(4),a=compare(l,cache,q0,p);
  check(a.rebuild&&a.exact.length===1221,"initial state");
  l.correct("s","a","a1","a2",5,{status:"AUTH_REJECTED"},"status correction");
  const q1=query(5),b=compare(l,cache,q1,p);check(!b.rebuild&&b.changedGroups===1&&b.reusedGroups>0,"changed group");
  changedPrediction=diff(a.p,b.p);check(changedPrediction>0,"status has no effect in fixture");
  l.correct("s","b","b1","b2",6,{group:"g2"},"group correction");const c=compare(l,cache,query(6),p);check(!c.rebuild&&c.changedGroups===2,"group denominator");
  const d=compare(l,cache,query(7),p);check(!d.rebuild&&d.changedGroups===1,"expiry");
  obs("later","later1",8,"OK");const e=compare(l,cache,query(8),p);check(!e.rebuild&&e.changedGroups===1,"new support");
  l.retract("s","c","c1",9,"withdrawal");const f=compare(l,cache,query(9),p);check(!f.rebuild&&f.changedGroups===1,"retraction");
  const historical=compare(l,cache,q0,p);check(same(historical.p,a.p)&&same(historical.exact,a.exact),"past replay changed");
 });
 test("query context, prior and parameter changes invalidate exact dependency version",()=>{
  const {l,query,dec,R,x2}=fixture(),cache=new ExactNeuralReplay(l),p=params();
  compare(l,cache,query(4),p);
  check(compare(l,cache,query(5,{context:x2}),p).rebuild,"query change");
  check(compare(l,cache,query(6,{context:x2,decision:{...dec,priorRef:R("biased")}}),p).rebuild,"prior change");
  const ref=query(7,{context:x2,decision:{...dec,priorRef:R("biased")}});
  check(!compare(l,cache,ref,p).rebuild,"same dependencies");
  const p2=p.slice();p2[400]+=.001;check(compare(l,cache,ref,p2).rebuild,"parameter content change");
 });
 test("missing query disables memory and exact state is zero even with admissible evidence",()=>{
  const {l,query}=fixture(),cache=new ExactNeuralReplay(l),p=params(),ref=query(4,{descriptor:"missing"}),r=compare(l,cache,ref,p);
  check(r.exact.every(x=>x==="0")&&same(r.h,r.hp)&&r.mE.every(x=>x===0)&&r.mR.every(x=>x===0),"missing gate");
 });
 test("same-time observation commit does not leak into earlier captured query",()=>{
  const {l,query,Q,dec}=fixture(),cache=new ExactNeuralReplay(l),p=params(),ref=query(4),a=compare(l,cache,ref,p);
  l.observe("s",ref.id,"q-outcome",4,{observedAt:4,validFrom:0,validTo:null,status:"OK"});
  check(same(compare(l,cache,ref,p).exact,a.exact),"future target leaked");
  const next=query(4,{decision:{...dec,supportRefs:[Q(ref.id)]}});
  // The fixture uses same query group, so even explicitly named support is excluded.
  check(!l.view(next).provenance.some(r=>JSON.parse(r.revision)[1]==="q-outcome"),"same group leaked");
  compare(l,cache,next,p);
 });
 test("seeded corrections and group reassignment at fixed parameters preserve bitwise replay",()=>{
  const {l,query}=fixture(),cache=new ExactNeuralReplay(l),p=params(2);let seed=0x1629c,revision="a1";
  const rng=()=>{seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed/2**32;};
  compare(l,cache,query(4),p);
  const labels=["OK","AUTH_REJECTED","TRANSPORT_ERROR","INPUT_REJECTED","OTHER_ERROR",null];
  for(let i=0;i<24;i++){const rev="a-rev-"+i;
   l.correct("s","a",revision,rev,5+i,{status:labels[Math.floor(rng()*labels.length)],group:"g"+(1+Math.floor(rng()*4))},"seeded correction");revision=rev;
   const r=compare(l,cache,query(5+i),p);check(!r.rebuild,"unexpected full dependency rebuild");transitions++;
  }
 });
 test("failed parameter input does not mutate previous state; returned state is a copy",()=>{
  const {l,query}=fixture(),cache=new ExactNeuralReplay(l),p=params(),ref=query(4),a=compare(l,cache,ref,p);
  reject(()=>cache.infer(ref,p.map((v,j)=>j?v:Infinity)));
  const bad=cache.infer(ref,p);bad.exact[0]="forged";bad.p[0]=99;
  const b=compare(l,cache,ref,p);check(!b.rebuild&&same(b.exact,a.exact)&&same(b.p,a.p),"cache mutation");
 });
 return {passed:tests.filter(t=>t.status==="PASS").length,failed:tests.filter(t=>t.status==="FAIL").length,tests,comparisons,coordinateComparisons,seededTransitions:transitions,maxOrdinaryProbabilityDiscrepancy:maxProbabilityDrift,maxOrdinaryReadoutDiscrepancy:maxReadoutDrift,fixtureCorrectionProbabilityChange:changedPrediction,ordinaryRegressionError,scope:"Actual E/R neural rounded terms connected to authoritative historical views; exact grouped sums and fresh inference equal on tested fixed fixtures. No training, efficacy, production cache speed or whole-network precision proof."};
}
export {ExactNeuralReplay};
if(process.argv[1]&&import.meta.url===pathToFileURL(process.argv[1]).href){const result=run();console.log(JSON.stringify(result,null,2));if(result.failed)process.exitCode=1;}
