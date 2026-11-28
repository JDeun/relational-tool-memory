// M3 parallel exploratory pilot, not a fitted model benchmark.
import {pathToFileURL} from "node:url";
import * as E from './evidence-contract-v0.2.mjs';
import * as O from './outcome-transfer-v0.1.mjs';
import * as A from './math-admission-v0.2.mjs';
import * as M from './math-backward-v0.2.mjs';
import * as Cmp from './math-comparators-v0.2.mjs';
const KEYS=[...O.DKEY,...O.XKEY],J=9,P=36,C=5;
function check(v,m){if(!v)throw Error(m);}

function same(a,b){return E.canonical(a)===E.canonical(b);}

function diff(a,b){check(a.length===b.length,"shape");return a.reduce((m,v,i)=>Math.max(m,Math.abs(v-b[i])),0);}

function key(ns,id){return E.canonical([ns,id]);}

function reg(s,ref,kind){const a=s.active.find(r=>r.revision===key(ref.namespace,ref.id)&&r.registryKind===kind);check(a,"missing "+kind);return a;}

function sorted(m){return [...m.entries()].sort(([a],[b])=>a<b?-1:a>b?1:0);}

function label(s){return s===null?null:O.LABELS.indexOf(O.STATUS[s]);}

function cell(j,a,k,b){return E.canonical(k===undefined?[j,a]:[j,a,k,b]);}

function sourceRows(l,cutoff,vref){
 const s=l.snapshot(cutoff),v=reg(s,vref,"vocabulary"),caps=new Map(s.archive.filter(r=>r.registryKind==="capture").map(r=>[r.revision,r])),groups=new Map();
 for(const r of s.active.filter(r=>r.kind==="observation")){
  const c=caps.get(r.captureRevision);check(c&&c.availableSeq<r.availableSeq,"lineage");
  if(c.data.manifestRevision!==v.data.manifestRevision)continue;
  const row={revision:r.revision,g:r.group,x:KEYS.map((k,j)=>c.data.raw[k]===null?0:2+v.data.values[j].indexOf(c.data.raw[k])),y:label(r.status)};
  const a=groups.get(row.g)??[];a.push(row);groups.set(row.g,a);
 }
 for(const rs of groups.values())rs.sort((a,b)=>a.revision<b.revision?-1:a.revision>b.revision?1:0);
 return {groups,vocab:v.revision,manifest:v.data.manifestRevision};
}

function groupBank(rows){
 const cells=new Map();
 for(const r of rows){
  const put=k=>{const a=cells.get(k)??[];a.push({revision:r.revision,y:r.y});cells.set(k,a);};
  for(let j=0;j<J;j++)if(r.x[j]>=2){put(cell(j,r.x[j]));for(let k=j+1;k<J;k++)if(r.x[k]>=2)put(cell(j,r.x[j],k,r.x[k]));}
 }
 return {fp:E.canonical(rows),rows,cells};
}

function identity(gs){return E.canonical(sorted(gs).map(([g,b])=>[g,b.rows,sorted(b.cells)]));}

class PersistentBank{
 #l;#groups=new Map();#vocab=null;#manifest=null;#cutoff=null;
 constructor(l){check(l instanceof A.MathLedger,"ledger");this.#l=l;}
 consolidate(c,vref){
  const v=sourceRows(this.#l,c,vref),next=new Map(),rebuild=v.vocab!==this.#vocab||v.manifest!==this.#manifest;let changed=0,reused=0;
  for(const [g,rs] of sorted(v.groups)){const old=rebuild?null:this.#groups.get(g);if(old?.fp===E.canonical(rs)){next.set(g,old);reused++;}else{next.set(g,groupBank(rs));changed++;}}
  if(!rebuild)for(const k of this.#groups.keys())if(!next.has(k))changed++;
  this.#groups=next;this.#vocab=v.vocab;this.#manifest=v.manifest;this.#cutoff=c;
  return {cutoff:c,identity:identity(next),groups:next.size,cells:[...next.values()].reduce((s,b)=>s+b.cells.size,0),postings:[...next.values()].reduce((s,b)=>s+[...b.cells.values()].reduce((a,x)=>a+x.length,0),0),changed,reused};
 }
 read(ref,kind="interaction",lambda=1){
  check(["marginal","interaction"].includes(kind)&&Number.isFinite(lambda)&&lambda>0,"read");
  const v=this.#l.view(ref);check(this.#cutoff===v.cutoff-1&&this.#vocab===v.vocabRevision,"bank must match pre-capture prefix");
  const allowed=new Map();
  for(let i=0;i<v.rows.length;i++){const r=v.rows[i],g=allowed.get(r.g)??new Map();g.set(v.provenance[i].revision,r);allowed.set(r.g,g);}
  const keys=[];if(v.x.every(x=>x>=2))for(let j=0;j<J;j++){if(kind==="marginal")keys.push(cell(j,v.x[j]));else for(let k=j+1;k<J;k++)keys.push(cell(j,v.x[j],k,v.x[k]));}
  const counts=Array(C).fill(0);let missing=0,visited=0;
  for(const [g,members] of sorted(allowed)){
   const b=this.#groups.get(g);check(b,"bank group missing");
   for(const [id,r] of members){const old=b.rows.find(z=>z.revision===id);check(old&&same(old.x,r.x)&&old.y===r.y,"view mismatch");}
   const w=1/((kind==="marginal"?J:P)*members.size);
   for(const k of keys)for(const r of b.cells.get(k)??[]){visited++;if(!members.has(r.revision))continue;if(r.y===null)missing+=w;else counts[r.y]+=w;}
  }
  const m=counts.reduce((a,b)=>a+b,0);return {p:counts.map((x,j)=>(lambda*v.p0[j]+x)/(lambda+m)),counts,missingMass:missing,knownMass:m,visited,identity:identity(this.#groups)};
 }
}

function fixture(){
 const l=new A.MathLedger(),R=id=>({namespace:"r",id}),Q=id=>({namespace:"s",id}),good={auth:"valid",network:"online",inputBand:"small",actionShape:"one"},bad={auth:"invalid",network:"offline",inputBand:"large",actionShape:"two"};
 const d={operation:"convert",inputUnit:"m",outputUnit:"cm",protocol:"rpc",schemaClass:"scalar"},aux={operation:"translate",inputUnit:"kg",outputUnit:"g",protocol:"http",schemaClass:"vector"};
 for(const [id,tool,version,environment,descriptor] of [["src","src","1","lab",d],["target","target","2","lab",d],["aux","aux","1","lab",aux],["old","target","1","lab",d],["other","other","1","prod",d]])l.descriptor("r",id,0,{toolNamespace:"tools",tool,version,environment,descriptor});
 l.policy("r","policy",0,{allowedOperations:["convert","translate"]});l.prior("r","prior",0,Array(5).fill(.2));
 const fit=["good","bad","retry","aux","old","other","missing","expires","late","newEvidence"];
 l.manifest("r","manifest",0,{train:fit.map(Q),vocabFit:fit.map(Q),validation:[],test:Array.from({length:40},(_,i)=>Q("q"+i))});
 const cap=(id,at,desc,context,group,decision=null)=>l.capture("s",id,at,{manifestRef:R("manifest"),descriptorRef:R(desc),context,group,episode:"ep-"+id,decision});
 const obs=(id,rev,at,status,validTo=null)=>l.observe("s",id,rev,at,{observedAt:at,validFrom:0,validTo,status});
 for(const [id,desc,ctx,g] of [["good","src",good,"g1"],["bad","src",bad,"g2"],["retry","src",bad,"g2"],["aux","aux",bad,"g3"],["old","old",good,"g4"],["other","other",good,"g5"],["missing","src",{...good,network:null},"g6"],["expires","src",good,"g7"],["late","src",good,"g8"],["newEvidence","src",{...good,network:"offline"},"g9"]])cap(id,1,desc,ctx,g);
 for(const [id,status,end] of [["good","OK",null],["bad","OTHER_ERROR",null],["retry","OTHER_ERROR",null],["aux","OK",null],["old","OK",null],["other","OK",null],["missing",null,null],["expires","OK",7]])obs(id,id+"1",2,status,end);
 l.vocabulary("r","vocab",3,R("manifest"));const dec={policyRef:R("policy"),priorRef:R("prior"),vocabRef:R("vocab"),supportRefs:[]};let i=0;
 const query=(at,ctx=good)=>{const id="q"+i++;cap(id,at,"target",ctx,"qgroup",dec);return Q(id);};
 return {l,R,query,obs,good,bad};
}

function input(l,r,y=null){const v=l.view(r);return {x:v.x,y,g:"q",support:v.rows,p0:v.p0};}

function params(){return Array.from({length:M.N},(_,i)=>.09*Math.sin((i+1)*.31)+.04*Math.cos((i+1)*.17));}

function block(p,name){const x=p.slice();let off=0;for(const [k,n] of M.shapes){if(k===name){x.fill(0,off,off+n);return x;}off+=n;}throw Error(name);}

function hypotheses(l,c,vref){
 // Fixed candidate predictive rules, same cohort, no causal interpretation.
 const s=l.snapshot(c),v=reg(s,vref,"vocabulary"),caps=new Map(s.archive.filter(r=>r.registryKind==="capture").map(r=>[r.revision,r])),groups=new Map(),t=Math.max(0,...s.archive.map(r=>r.availableAt??0));
 for(const r of s.active.filter(r=>r.kind==="observation")){
  const x=caps.get(r.captureRevision);if(!x||x.data.manifestRevision!==v.data.manifestRevision||x.data.split!=="train"||x.data.scope.tool!==key("tools","src")||x.data.scope.version!=="1"||x.data.scope.environment!=="lab"||r.validFrom>t||r.validTo!==null&&t>=r.validTo)continue;
  const a=groups.get(r.group)??[];a.push({revision:r.revision,y:label(r.status),auth:x.data.raw.auth,network:x.data.raw.network});groups.set(r.group,a);
 }
 const log=[Math.log(.5),Math.log(.5)],used=[];
 for(const [,rs] of sorted(groups))for(const r of rs){
  if(r.y===null||r.auth===null||r.network===null)continue;
  for(let h=0;h<2;h++){const fail=h===0?r.auth==="invalid":r.network==="offline";const target=label(fail?"OTHER_ERROR":"OK");log[h]+=Math.log(r.y===target?.8:.05)/rs.length;}
  used.push(r.revision);
 }
 const e=log.map(x=>Math.exp(x-Math.max(...log))),z=e[0]+e[1];return {scores:e.map(x=>x/z),used:used.sort(),cutoff:c};
}

function run(){
 const tests=[];const test=(name,f)=>{try{f();tests.push({name,status:"PASS"});}catch(e){tests.push({name,status:"FAIL",error:String(e)});}};
 const reject=f=>{let b=false;try{f();}catch{b=true;}check(b,"expected rejection");};
 let ar={},br={},comparisons=0,maxError=0,transitions=0;
 test("A memory bypass with nonzero E/R and zero projection",()=>{
  const {l,query}=fixture(),q=input(l,query(4),0),p=block(params(),"Wo"),a=M.vectorForward(p,q,true),b=M.vectorForward(p,{...q,support:[]},true);
  check(q.support.length>0&&a.mE.some(x=>x!==0)&&a.mR.some(x=>x!==0)&&same(a.p,b.p)&&same(a.h,a.hp)&&a.loss===b.loss,"bypass");
  let off=0,mem=0,proj=0;for(const [k,n] of M.shapes){const mx=Math.max(...a.grad.slice(off,off+n).map(Math.abs));if(["Wk","Wq","Wu","slot","scale","Wc","Wr","gate"].includes(k))mem=Math.max(mem,mx);if(k==="Wo")proj=mx;off+=n;}
  check(mem===0&&proj>0,"gradient bypass");ar.bypass={rows:q.support.length,probabilityDiff:diff(a.p,b.p),memoryExclusiveDataGradientMax:mem,projectionGradientMax:proj};
 });
 test("A collapsed category embeddings make different known queries indistinguishable",()=>{
  const {l,query,good,bad}=fixture(),a=input(l,query(4,good)),b=input(l,query(4,bad)),p=block(params(),"emb"),x=M.vectorForward(p,a,false),y=M.vectorForward(p,b,false);
  check(!same(a.x,b.x)&&same(x.p,y.p)&&same(x.masses,y.masses),"collapse");ar.collapse={probabilityDiff:diff(x.p,y.p),massDiff:diff(x.masses,y.masses)};
 });
 test("A existing nonzero fixture reacts to revision while past inference remains unchanged",()=>{
  const {l,query}=fixture(),p=params(),q=query(4),a=M.vectorForward(p,input(l,q),false);
  l.correct("s","good","good1","good2",5,{status:"OTHER_ERROR"},"record correction");const b=M.vectorForward(p,input(l,query(5)),false);
  check(diff(a.p,b.p)>0&&same(a.p,M.vectorForward(p,input(l,q),false).p),"response");ar.response={maxProbabilityChange:diff(a.p,b.p),before:a.p,after:b.p};
 });
 test("B1 query-independent state and equivalence to actual query-time count comparator",()=>{
  const {l,R,query,bad}=fixture(),bank=new PersistentBank(l);
  function compare(r,st){for(const kind of ["marginal","interaction"]){const a=bank.read(r,kind),b=Cmp.stats(input(l,r),kind);const e=Math.max(diff(a.p,b.p),diff(a.counts,b.counts),Math.abs(a.missingMass-b.missingMass));check(e<1e-12&&a.identity===st.identity,"equivalence");maxError=Math.max(maxError,e);comparisons++;}}
  const a=bank.consolidate(l.size,R("vocab")),q=query(4);compare(q,a);
  const b=bank.consolidate(l.size,R("vocab"));compare(query(4,bad),b);check(a.identity===b.identity&&b.changed===0,"query mutated bank");
  br.initial={groups:a.groups,cells:a.cells,postings:a.postings,common:l.view(q).rows.length,exact:l.view(q).exact.length};
 });
 test("B1 group revision, expiry, add, withdrawal and full rebuild / past replay",()=>{
  const {l,R,query,obs}=fixture(),bank=new PersistentBank(l),states=[];
  function step(at){const c=l.size,a=bank.consolidate(c,R("vocab")),b=new PersistentBank(l).consolidate(c,R("vocab"));check(a.identity===b.identity,"state rebuild");const q=query(at),v=l.view(q);
   for(const kind of ["marginal","interaction"]){const x=bank.read(q,kind),y=Cmp.stats(input(l,q),kind);const e=Math.max(diff(x.p,y.p),diff(x.counts,y.counts),Math.abs(x.missingMass-y.missingMass));check(e<1e-12,"read equality");maxError=Math.max(maxError,e);comparisons++;}
   const p=bank.read(q).p;states.push({c,q,a,p,common:v.rows.length});transitions++;return a;}
  const first=step(4);l.correct("s","good","good1","good2",5,{status:"OTHER_ERROR"},"correction");check(step(5).changed===1,"correction");
  l.correct("s","retry","retry1","retry2",6,{group:"g1"},"group move");check(step(6).changed===2,"group move");
  check(step(7).changed===0&&states.at(-1).common<states.at(-2).common,"expiry");
  obs("late","late1",8,"OK");check(step(8).changed===1,"add");l.retract("s","good","good2",9,"withdraw");check(step(9).changed===1,"withdraw");
  const old=states[0];reject(()=>bank.read(old.q));bank.consolidate(old.c,R("vocab"));check(same(bank.read(old.q).p,old.p)&&bank.read(old.q).identity===first.identity,"past replay");
  br.revision=states.map(s=>({cutoff:s.c,changed:s.a.changed,reused:s.a.reused,common:s.common,p:s.p}));
 });
 test("paired A/B predictions use identical historical query and admissible rows",()=>{
 const {l,R,query}=fixture(),bank=new PersistentBank(l),p=params(),vref=R("vocab");
 const paired=at=>{const state=bank.consolidate(l.size,vref),ref=query(at),view=l.view(ref),q=input(l,ref);
  const a=M.vectorForward(p,q,false).p,b=bank.read(ref).p;
  check(same(view.rows,q.support)&&state.identity===bank.read(ref).identity,"common information");
  return {ref,cutoff:view.cutoff,rows:view.rows.length,revisionIds:view.provenance.map(r=>r.revision),A:a,B:b,stateCutoff:state.cutoff};};
 const before=paired(4);
 l.correct("s","good","good1","good2",5,{status:"OTHER_ERROR"},"paired correction");
 const after=paired(5);
 check(diff(before.A,after.A)>0&&diff(before.B,after.B)>0,"both candidates respond");
 check(same(before.A,M.vectorForward(p,input(l,before.ref),false).p),"A past changed");
 bank.consolidate(before.stateCutoff,vref);check(same(before.B,bank.read(before.ref).p),"B past changed");
 br.paired={before,after,maxAChange:diff(before.A,after.A),maxBChange:diff(before.B,after.B),note:"Different fixed predictors and scales; changes are sensitivity only, not evidence of accuracy or superiority."};
 });
 test("B2 fixed predictive hypothesis competition responds to new evidence and correction, not inferred causality",()=>{
  const {l,R,obs}=fixture(),v=R("vocab"),c=l.size,a=hypotheses(l,c,v);check(diff(a.scores,[.5,.5])<1e-12,"equivalent hypotheses");
  obs("newEvidence","new1",4,"OTHER_ERROR");const b=hypotheses(l,l.size,v);check(Math.abs(b.scores[1]-16/17)<1e-12&&a.used.every(x=>b.used.includes(x)),"new evidence");
  l.correct("s","newEvidence","new1","new2",5,{status:"OK"},"corrected recording");const d=hypotheses(l,l.size,v);check(Math.abs(d.scores[0]-16/17)<1e-12&&!d.used.includes(key("s","new1")),"corrected hypothesis");
  l.retract("s","newEvidence","new2",6,"withdraw");const e=hypotheses(l,l.size,v);check(diff(e.scores,[.5,.5])<1e-12&&same(a.scores,hypotheses(l,c,v).scores),"replay");
  br.hypotheses={labels:["auth-invalid predictive rule","network-offline predictive rule"],initial:a.scores,add:b.scores,correct:d.scores,retract:e.scores};
 });
 return {passed:tests.filter(x=>x.status==="PASS").length,failed:tests.filter(x=>x.status==="FAIL").length,tests,trackA:ar,trackB:br,statisticalEquivalenceComparisons:comparisons,maxEquivalenceDiscrepancy:maxError,persistentSnapshotTransitions:transitions,scope:"Exploratory M3 mathematical fixtures. Actual A forward, B explicit persistent count bank and fixed hypothesis scores; no training, causal identification, structure discovery or M4 efficacy."};
}
export {PersistentBank,hypotheses,run};
if(process.argv[1]&&import.meta.url===pathToFileURL(process.argv[1]).href){const result=run();console.log(JSON.stringify(result,null,2));if(result.failed)process.exitCode=1;}
