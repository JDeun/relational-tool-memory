// RTM integrated synthetic in-memory reference. Not production or a learned model.
import { pathToFileURL } from "node:url";
import * as E from "./evidence-contract-v0.2.mjs";
import * as O from "./outcome-transfer-v0.1.mjs";

function requireThat(ok,msg){if(!ok)throw Error(msg);}

function knownID(x){return typeof x==="string"&&x.trim()===x&&x.length>0&&x!=="unknown";}

function nonnegativeInt(x){return Number.isSafeInteger(x)&&x>=0;}

function copy(x){return JSON.parse(E.canonical(x));}

function refKey(ns,id){requireThat(knownID(ns)&&knownID(id),"invalid namespaced identity");return E.canonical([ns,id]);}

function fields(obj,allowed,required=allowed){
 requireThat(obj&&typeof obj==="object"&&!Array.isArray(obj),"object required");
 for(const k of Object.keys(obj))requireThat(allowed.includes(k),"unexpected field "+k);
 for(const k of required)requireThat(Object.hasOwn(obj,k),"missing field "+k);
}

function descriptorData(d,keys){fields(d,keys);for(const k of keys)requireThat(d[k]===null||knownID(d[k]),"invalid feature "+k);return copy(d);}

function checkPrior(p){requireThat(Array.isArray(p)&&p.length===O.LABELS.length&&p.every(v=>Number.isFinite(v)&&v>0)&&Math.abs(p.reduce((a,b)=>a+b,0)-1)<1e-10,"invalid prior");}

function registerData(kind,d){
 if(kind==="descriptor"){
  fields(d,["toolNamespace","tool","version","environment","descriptor"]);refKey(d.toolNamespace,d.tool);requireThat(knownID(d.version)&&knownID(d.environment),"descriptor identity");descriptorData(d.descriptor,O.DKEY);
 }else if(kind==="policy"){
  fields(d,["mode","allowedOperations"]);requireThat(["exact","descriptor_transfer"].includes(d.mode)&&Array.isArray(d.allowedOperations)&&d.allowedOperations.every(knownID)&&new Set(d.allowedOperations).size===d.allowedOperations.length,"invalid policy");
 }else if(kind==="prior"){
  fields(d,["p","strength"]);checkPrior(d.p);requireThat(Number.isFinite(d.strength)&&d.strength>0,"invalid strength");
 }else throw Error("unsupported registry");
 return copy(d);
}

class Ledger {
 #events=[];#receipts=new Map();
 get size(){return this.#events.length;}
 #state(c=this.size){
  requireThat(nonnegativeInt(c)&&c<=this.size,"invalid snapshot cutoff");
  const s=E.replay(this.#events,c);
  return {...s,at:c===0?0:s.at};
 }
 #registry(state,kind,ref){
  fields(ref,["namespace","id"]);const key=refKey(ref.namespace,ref.id);
  const rec=state.archive.get(key);
  requireThat(rec?.kind==="declaration"&&rec.registryKind===kind&&state.active.get(E.canonical(["declaration",rec.entity]))?.revision===key,"registry absent at cutoff");
  return rec;
 }
 #capturedDescriptor(ref,captureSeq,decisionAt){
  const s=this.#state(captureSeq);
  requireThat(nonnegativeInt(decisionAt)&&s.at<=decisionAt,"capture snapshot after decision");
  return this.#registry(s,"descriptor",ref);
 }
 append(ev){
  fields(ev,["namespace","receipt","at","op","kind","id","revision","targetRevision","payload","reason"],["namespace","receipt","at","op","kind","id"]);
  const receipt=refKey(ev.namespace,ev.receipt),fingerprint=E.canonical(ev);
  if(this.#receipts.has(receipt)){
   const old=this.#receipts.get(receipt);requireThat(old.fingerprint===fingerprint,"conflicting receipt");return old.seq;
  }
  const before=this.#state(),seq=this.size+1;
  requireThat(nonnegativeInt(ev.at)&&ev.at>=before.at,"nonmonotone commit time");
  requireThat(["ADD","CORRECT","RETRACT"].includes(ev.op),"invalid operation");
  const entity=refKey(ev.namespace,ev.id);
  const target=ev.op==="ADD"?null:refKey(ev.namespace,ev.targetRevision);
  const rev=ev.op==="RETRACT"?null:refKey(ev.namespace,ev.revision);
  requireThat(ev.op==="ADD"?!Object.hasOwn(ev,"targetRevision"):knownID(ev.reason),"invalid revision reason/target");
  if(ev.op==="RETRACT")requireThat(!Object.hasOwn(ev,"payload")&&!Object.hasOwn(ev,"revision"),"retraction payload forbidden");
  let record=null;
  const base={entity,revision:rev,namespace:ev.namespace,localId:ev.id,availableSeq:seq,availableAt:ev.at};
  if(["descriptor","policy","prior"].includes(ev.kind)){
   requireThat(ev.op==="ADD"&&ev.id===ev.revision,"registry immutable; register a distinct version");
   const data=registerData(ev.kind,ev.payload);
   if(ev.kind==="descriptor")for(const r of before.active.values())if(r.registryKind==="descriptor"){
    const old=r.data;
    requireThat(!["toolNamespace","tool","version","environment"].every(k=>old[k]===data[k]),"descriptor for scope already declared");
   }
   record={...base,kind:"declaration",registryKind:ev.kind,data};
  }else if(ev.kind==="observation"){
   if(ev.op==="ADD"){
    const p=ev.payload;fields(p,["descriptorRef","captureSeq","decisionAt","observedAt","validFrom","validTo","group","episode","context","observedStatus"]);
    requireThat(nonnegativeInt(p.observedAt)&&p.observedAt>=p.decisionAt&&p.observedAt<=ev.at,"invalid observation chronology");
    requireThat(knownID(p.group)&&knownID(p.episode),"invalid group/episode");
    const d=this.#capturedDescriptor(p.descriptorRef,p.captureSeq,p.decisionAt);
    record={...base,kind:"observation",...copy(p),scope:{tool:refKey(d.data.toolNamespace,d.data.tool),version:d.data.version,environment:d.data.environment,function:d.data.descriptor.operation??"unknown"},descriptor:copy(d.data.descriptor),descriptorRevision:d.revision,context:descriptorData(p.context,O.XKEY)};
   }else{
    const old=before.archive.get(target);
    requireThat(old?.kind==="observation"&&old.entity===entity,"wrong observation target");
    if(ev.op==="CORRECT"){
     fields(ev.payload,["observedStatus","validFrom","validTo","group"],[]);
     requireThat(Object.keys(ev.payload).length>0,"empty correction");
     record={...copy(old),...copy(ev.payload),...base};
    }
   }
   if(record){
    requireThat(record.observedStatus===null||typeof record.observedStatus==="string"&&Object.hasOwn(O.STATUS,record.observedStatus),"unsupported observed status");
    requireThat(knownID(record.group)&&nonnegativeInt(record.validFrom)&&(record.validTo===null||nonnegativeInt(record.validTo)&&record.validFrom<record.validTo),"invalid observation interval/group");
    // v0.2 replay requires a finite vector and assignment; derive, never trust caller.
    record.value=O.LABELS.map(y=>Number(O.STATUS[record.observedStatus]===y)).concat(Number(record.observedStatus===null));record.assignment=[1];
   }
  }else if(ev.kind==="assessment"||ev.kind==="hypothesis"){
   if(ev.op!=="ADD"){
    const old=before.archive.get(target);requireThat(old?.kind===ev.kind&&old.entity===entity,"wrong metadata target");
   }
   if(ev.op!=="RETRACT"){
    if(ev.kind==="assessment"){
     fields(ev.payload,["targetNamespace","targetRevision","evaluator","judgment"]);
     const targetRevision=refKey(ev.payload.targetNamespace,ev.payload.targetRevision);
     requireThat(knownID(ev.payload.evaluator)&&knownID(ev.payload.judgment),"invalid assessment");
     record={...base,kind:"assessment",targetRevision,evaluator:ev.payload.evaluator,judgment:ev.payload.judgment};
    }else{
     fields(ev.payload,["statement"]);requireThat(knownID(ev.payload.statement),"invalid hypothesis");
     record={...base,kind:"hypothesis",statement:ev.payload.statement};
    }
   }
  }else throw Error("unsupported record kind");
  const native={id:receipt,seq,at:ev.at,op:ev.op};
  if(record)native.record=record;if(target)native.target=target;if(ev.op!=="ADD")native.reason=ev.reason;
  // Atomic in-memory publication: replay the complete candidate prefix before mutation.
  E.replay([...this.#events,native],seq);
  this.#events.push(copy(native));this.#receipts.set(receipt,{fingerprint,seq});return seq;
 }
 snapshot(c=this.size){
  const s=this.#state(c);return {seq:s.seq,committedAt:s.at,active:[...s.active.values()].map(copy),archive:[...s.archive.values()].map(copy)};
 }
 #prepare(query){
  fields(query,["namespace","queryId","time","cutoff","descriptorRef","policyRef","priorRef","context"]);
  const s=this.#state(query.cutoff);requireThat(nonnegativeInt(query.time)&&s.at<=query.time,"future query snapshot");
  const d=this.#registry(s,"descriptor",query.descriptorRef),p=this.#registry(s,"policy",query.policyRef),a=this.#registry(s,"prior",query.priorRef);
  const q={namespace:query.namespace,queryId:query.queryId,time:query.time,cutoff:query.cutoff,tool:refKey(d.data.toolNamespace,d.data.tool),version:d.data.version,environment:d.data.environment,descriptor:d.data.descriptor,context:descriptorData(query.context,O.XKEY)};
  const policy={...p.data,version:p.revision,availableSeq:p.availableSeq,availableAt:p.availableAt},prior={...a.data,version:a.revision,availableSeq:a.availableSeq,availableAt:a.availableAt};
  const rows=[...s.active.values()].filter(r=>r.kind==="observation").map(r=>({kind:r.kind,namespace:r.namespace,revision:r.revision,eventId:r.localId,availableSeq:r.availableSeq,availableAt:r.availableAt,observedAt:r.observedAt,validFrom:r.validFrom,validTo:r.validTo,tool:r.scope.tool,version:r.scope.version,environment:r.scope.environment,group:r.group,descriptor:r.descriptor,context:r.context,observedStatus:r.observedStatus}));
  const full=O.predict(q,{seq:s.seq,committedAt:s.at,rows},policy,prior);
  const ids=new Set(full.refs);
  const contributors=rows.filter(r=>ids.has(E.canonical([r.namespace,r.revision]))).sort((a,b)=>a.revision.localeCompare(b.revision)).map(r=>({group:refKey(r.namespace,r.group),revision:r.revision,value:O.LABELS.map(y=>Number(O.STATUS[r.observedStatus]===y)).concat(Number(r.observedStatus===null)),assignment:[1]}));
  return {full,contributors,prior};
 }
 predict(query){return copy(this.#prepare(query).full);}
 compare(previousQuery,currentQuery){
  const old=this.#prepare(previousQuery),cur=this.#prepare(currentQuery),d=O.LABELS.length+1;
  const before=E.aggregate(old.contributors,1,d),updated=E.deltaUpdate(old.contributors,cur.contributors,before,1,d),direct=E.aggregate(cur.contributors,1,d);
  requireThat(E.close(updated.state,direct),"delta vs direct mismatch");
  const v=updated.state[0],counts=v.slice(0,O.LABELS.length).map(x=>Math.max(0,x)),mass=counts.reduce((a,b)=>a+b,0);
  const p=counts.map((n,j)=>(n+cur.prior.strength*cur.prior.p[j])/(mass+cur.prior.strength));
  const expected=cur.full.counts.concat(cur.full.missingMass,cur.full.groupCount);
  requireThat(E.close([v],[expected]),"delta vs outcome count mismatch");
  requireThat(E.close([p],[cur.full.p]),"delta vs outcome probability mismatch");
  return {p,full:copy(cur.full),changedGroups:updated.changed.length,maxCountError:Math.max(...v.map((n,j)=>Math.abs(n-expected[j]))),maxProbabilityError:Math.max(...p.map((n,j)=>Math.abs(n-cur.full.p[j])))};
 }
 rank(queries,utilityVector,gate){
  requireThat(Array.isArray(queries)&&queries.length>0,"actions required");
  const first=queries[0];
  for(const q of queries)requireThat(q.cutoff===first.cutoff&&q.time===first.time&&E.canonical(q.policyRef)===E.canonical(first.policyRef)&&E.canonical(q.priorRef)===E.canonical(first.priorRef),"ranking requires a common snapshot, time, policy and prior");
  const rows=queries.map((q,i)=>{const pred=this.predict(q),label=O.select(pred,gate.threshold,gate.minMass,gate.maxMissing);return {i,p:pred.p,abstained:label===null,utility:O.utility(pred,utilityVector)};});
  const ranked=rows.filter(r=>!r.abstained).sort((a,b)=>b.utility-a.utility||a.i-b.i);
  return {winner:ranked[0]?.i??null,rows};
 }
}

function runTests(){
 const tests=[];const test=(name,fn)=>{try{fn();tests.push({name,status:"PASS"});}catch(e){tests.push({name,status:"FAIL",error:String(e)});}};
 const assert=requireThat,near=(a,b)=>assert(Math.abs(a-b)<1e-10,"expected "+b+" got "+a),rejects=fn=>{let threw=false;try{fn();}catch{threw=true;}assert(threw,"expected rejection");};
 const descriptor={operation:"convert",inputUnit:"m",outputUnit:"cm",protocol:"rpc",schemaClass:"scalar"},ctx={auth:"valid",network:"online",inputBand:"small",actionShape:"one_arg"};
 const ref=id=>({namespace:"registry",id});
 const reg=(l,kind,id,payload,at=0)=>l.append({namespace:"registry",receipt:"reg-"+id,at,op:"ADD",kind,id,revision:id,payload});
 const setup=()=>{
  const l=new Ledger();
  reg(l,"descriptor","source-v1",{toolNamespace:"tools",tool:"source",version:"1",environment:"lab",descriptor});
  reg(l,"descriptor","target-v2",{toolNamespace:"tools",tool:"target",version:"2",environment:"lab",descriptor});
  reg(l,"descriptor","target-v1",{toolNamespace:"tools",tool:"target",version:"1",environment:"lab",descriptor});
  reg(l,"policy","transfer",{mode:"descriptor_transfer",allowedOperations:["convert"]});
  reg(l,"policy","exact",{mode:"exact",allowedOperations:[]});
  reg(l,"prior","uniform",{p:[.2,.2,.2,.2,.2],strength:1});
  return l;
 };
 const event=(l,id,status,opts={})=>({namespace:"source",receipt:"add-"+id,at:10,op:"ADD",kind:"observation",id,revision:id+"-r1",payload:{descriptorRef:ref("source-v1"),captureSeq:l.size,decisionAt:10,observedAt:10,validFrom:0,validTo:null,group:id,episode:"ep-"+id,context:ctx,observedStatus:status},...opts});
 const add=(l,id,status,p={})=>{const e=event(l,id,status);e.payload={...e.payload,...p};return l.append(e);};
 const correct=(l,id,target,revision,payload,at=20,namespace="source")=>l.append({namespace,receipt:"correct-"+revision,at,op:"CORRECT",kind:"observation",id,targetRevision:target,revision,payload,reason:"fixture correction"});
 const retract=(l,id,target,at=30)=>l.append({namespace:"source",receipt:"retract-"+id,at,op:"RETRACT",kind:"observation",id,targetRevision:target,reason:"fixture withdrawal"});
 const q=(l,over={})=>({namespace:"query",queryId:"q",time:100,cutoff:l.size,descriptorRef:ref("target-v2"),policyRef:ref("transfer"),priorRef:ref("uniform"),context:ctx,...over});
 test("replay original fixtures still pass",()=>{assert(E.runTests().failed===0&&O.runTests().failed===0,"upstream regression");});
 test("registry and event prefix predict",()=>{const l=setup();add(l,"a","OK");near(l.predict(q(l)).p[0],.6);});
 test("registry identity namespace distinguishes same local tool",()=>{const l=setup();reg(l,"descriptor","alias",{toolNamespace:"other",tool:"target",version:"2",environment:"lab",descriptor});add(l,"a","OK",{descriptorRef:ref("alias")});near(l.predict(q(l,{policyRef:ref("exact")})).knownMass,0);near(l.predict(q(l)).knownMass,1);});
 test("same-tool old version excluded",()=>{const l=setup();add(l,"a","OK",{descriptorRef:ref("target-v1")});near(l.predict(q(l)).knownMass,0);});
 test("immutable registry rejects overwrite",()=>{const l=setup(),n=l.size;rejects(()=>reg(l,"prior","uniform",{p:[.2,.2,.2,.2,.2],strength:2}));assert(l.size===n,"mutated");});
 test("registry scope duplicate rejected",()=>{const l=setup();rejects(()=>reg(l,"descriptor","dupe",{toolNamespace:"tools",tool:"target",version:"2",environment:"lab",descriptor}));});
 test("future descriptor at capture rejected",()=>{const l=setup();const e=event(l,"a","OK");e.payload.captureSeq=0;rejects(()=>l.append(e));});
 test("capture chronology rejected",()=>{const l=setup();const e=event(l,"a","OK");e.payload.observedAt=9;rejects(()=>l.append(e));});
 test("registry selected from recorded cutoff not caller payload",()=>{const l=setup(),old=q(l);reg(l,"prior","biased",{p:[.8,.05,.05,.05,.05],strength:1},20);rejects(()=>l.predict({...old,priorRef:ref("biased")}));near(l.predict(q(l,{priorRef:ref("biased")})).p[0],.8);});
 test("receipt retransmission and conflict atomic",()=>{const l=setup(),e=event(l,"a","OK");const n=l.append(e);assert(l.append(e)===n&&l.size===n,"duplicate applied");rejects(()=>l.append({...e,payload:{...e.payload,observedStatus:"AUTH_REJECTED"}}));assert(l.size===n,"conflict mutated");});
 test("unknown fields fail closed",()=>{const l=setup(),e=event(l,"a","OK");e.payload.hiddenRootCause="secret";rejects(()=>l.append(e));rejects(()=>l.predict({...q(l),label:"success"}));});
 test("frozen capture cannot be edited by correction",()=>{const l=setup();add(l,"a","OK");rejects(()=>correct(l,"a","a-r1","a-r2",{context:{...ctx,auth:"invalid"}}));});
 test("correct status without changing history",()=>{const l=setup();add(l,"a","OK");const old=q(l);correct(l,"a","a-r1","a-r2",{observedStatus:"AUTH_REJECTED"});near(l.predict(old).p[0],.6);near(l.predict(q(l)).p[2],.6);const d=l.compare(old,q(l));near(d.maxProbabilityError,0);assert(l.snapshot().archive.some(r=>r.localId==="a"&&r.observedStatus==="OK"),"archive lost");});
 test("retraction returns to prior and old snapshot remains",()=>{const l=setup();add(l,"a","OK");const old=q(l);retract(l,"a","a-r1");near(l.compare(old,q(l)).p[0],.2);near(l.predict(old).p[0],.6);});
 test("group denominator changes after mixed missing retraction",()=>{const l=setup();add(l,"a","OK",{group:"g"});add(l,"b",null,{group:"g"});const old=q(l);near(l.predict(old).missingMass,.5);retract(l,"b","b-r1");const d=l.compare(old,q(l));near(d.full.knownMass,1);near(d.full.missingMass,0);near(d.p[0],.6);});
 test("group reassignment refreshes both contributors",()=>{const l=setup();add(l,"a","OK",{group:"g"});add(l,"b","AUTH_REJECTED",{group:"g"});const old=q(l);correct(l,"b","b-r1","b-r2",{group:"h"});const d=l.compare(old,q(l));near(d.full.knownMass,2);assert(d.changedGroups===2,"changed groups");});
 test("namespace prevents retry group collision",()=>{const l=setup();add(l,"a","OK",{group:"g"});const e=event(l,"a","OK",{namespace:"other"});e.payload.group="g";l.append(e);near(l.predict(q(l)).knownMass,2);});
 test("assessment conflict and hypothesis do not rewrite raw outcome",()=>{const l=setup();add(l,"a","OK");const old=q(l);for(const [i,judgment] of ["good","bad"].entries())l.append({namespace:"eval",receipt:"a"+i,at:10,op:"ADD",kind:"assessment",id:"a"+i,revision:"a"+i+"r",payload:{targetNamespace:"source",targetRevision:"a-r1",evaluator:"e"+i,judgment}});l.append({namespace:"eval",receipt:"h",at:10,op:"ADD",kind:"hypothesis",id:"h",revision:"hr",payload:{statement:"auth failed"}});near(l.compare(old,q(l)).p[0],.6);assert(l.predict(q(l)).rootCause==="not_inferred","cause fabricated");});
 test("assessment cannot target retracted revision",()=>{const l=setup();add(l,"a","OK");retract(l,"a","a-r1");rejects(()=>l.append({namespace:"eval",receipt:"a",at:30,op:"ADD",kind:"assessment",id:"a",revision:"ar",payload:{targetNamespace:"source",targetRevision:"a-r1",evaluator:"e",judgment:"good"}}));});
 test("snapshot cannot be mutated by caller",()=>{const l=setup();add(l,"a","OK");const s=l.snapshot();s.active.find(r=>r.kind==="observation").observedStatus="AUTH_REJECTED";near(l.predict(q(l)).p[0],.6);});
 test("self support stable logical observation identity survives correction",()=>{const l=setup();add(l,"a","OK");correct(l,"a","a-r1","a-r2",{observedStatus:"AUTH_REJECTED"});rejects(()=>l.predict(q(l,{namespace:"source",queryId:"a"})));});
 test("same timestamp different cutoff policy binding",()=>{const l=setup();add(l,"a","OK");const old=q(l);reg(l,"policy","none",{mode:"exact",allowedOperations:[]},10);rejects(()=>l.predict({...old,policyRef:ref("none")}));near(l.predict(q(l,{policyRef:ref("none")})).knownMass,0);});
 test("expiry alters eligible contributors without new event",()=>{const l=setup();add(l,"a","OK",{validTo:50});const d=l.compare(q(l,{time:49}),q(l,{time:50}));near(d.p[0],.2);assert(d.changedGroups===1,"time invalidation");});
 test("missing query context forces abstention",()=>{const l=setup();add(l,"a","OK");const r=l.predict(q(l,{context:{...ctx,network:null}}));assert(r.forcedAbstain&&r.knownMass===0,"missing context");});
 test("two actions reverse rank without rewriting predictions",()=>{const l=setup();for(let i=0;i<9;i++)add(l,"a"+i,i<7?"OK":"AUTH_REJECTED");for(let i=0;i<9;i++)add(l,"b"+i,i<5?"OK":"INPUT_REJECTED",{context:{...ctx,actionShape:"two_args"}});const qs=[q(l),q(l,{queryId:"q2",context:{...ctx,actionShape:"two_args"}})],gate={threshold:0,minMass:1,maxMissing:1};const r=l.rank(qs,[1,0,0,0,0],gate),s=l.rank(qs,[1,0,-5,0,0],gate);assert(r.winner===0&&s.winner===1,"no reversal");assert(E.canonical(r.rows.map(x=>x.p))===E.canonical(s.rows.map(x=>x.p)),"goal changed distribution");});
 test("ranking rejects mismatched decision snapshots",()=>{const l=setup();const old=q(l);add(l,"a","OK");rejects(()=>l.rank([old,q(l)],[1,0,0,0,0],{threshold:0,minMass:0,maxMissing:1}));});
 test("all abstained means no action",()=>{const l=setup();assert(l.rank([q(l)],[1,0,0,0,0],{threshold:0,minMass:1,maxMissing:1}).winner===null,"unsafe choice");});
 let transitions=0,maxCountError=0,maxProbabilityError=0;
 test("seeded integrated state transitions with time, corrections, withdrawals, scope and prior changes",()=>{
  const l=setup();reg(l,"prior","biased-random",{p:[.6,.1,.1,.1,.1],strength:2});
  let seed=0x9271d;const random=()=>{seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed/2**32;};
  const live=new Map(),statuses=["OK","INPUT_REJECTED","AUTH_REJECTED","TRANSPORT_ERROR","OTHER_ERROR",null];let previous=q(l,{time:100});
  for(let i=0;i<240;i++){
   const at=100+i,keys=[...live.keys()],u=random(),status=statuses[Math.floor(random()*statuses.length)];
   if(!keys.length||u<.55){
    const id="random"+i,e=event(l,id,status,{at});e.payload={...e.payload,decisionAt:at,observedAt:at,group:"g"+Math.floor(random()*12),validTo:random()<.25?at+5:null,descriptorRef:ref(random()<.25?"target-v1":"source-v1"),context:{...ctx,actionShape:random()<.4?"two_args":"one_arg"}};l.append(e);live.set(id,id+"-r1");
   }else{const id=keys[Math.floor(random()*keys.length)],r=live.get(id);
    if(u<.82){const next=id+"-r"+(i+2);correct(l,id,r,next,{observedStatus:status,group:"g"+Math.floor(random()*12)},at);live.set(id,next);}
    else{retract(l,id,r,at);live.delete(id);}
   }
   const now=q(l,{time:at,policyRef:ref(random()<.2?"exact":"transfer"),priorRef:ref(random()<.35?"biased-random":"uniform"),context:{...ctx,actionShape:random()<.4?"two_args":"one_arg"}});
   const d=l.compare(previous,now);maxCountError=Math.max(maxCountError,d.maxCountError);maxProbabilityError=Math.max(maxProbabilityError,d.maxProbabilityError);previous=now;transitions++;
  }
 });
 return {passed:tests.filter(t=>t.status==="PASS").length,failed:tests.filter(t=>t.status==="FAIL").length,tests,transitions,maxCountError,maxProbabilityError};
}

export { Ledger, runTests };
if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
 const result=runTests(); console.log(JSON.stringify(result,null,2)); if(result.failed)process.exitCode=1;
}
