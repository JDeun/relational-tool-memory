import {pathToFileURL} from "node:url";
import {createHash} from "node:crypto";
// M3 authoritative mathematical input contract and representational witnesses. No training.
import * as E from './evidence-contract-v0.2.mjs';
import * as O from './outcome-transfer-v0.1.mjs';
import * as M from './math-backward-v0.2.mjs';
const KEYS=[...O.DKEY,...O.XKEY],SCOPE=['operation','protocol','schemaClass'];
function ok(v,m){if(!v)throw Error(m);}

function id(v){return typeof v==="string"&&v.length>0&&v.trim()===v&&v!=="unknown";}

function uint(v){return Number.isSafeInteger(v)&&v>=0;}

function copy(v){return JSON.parse(E.canonical(v));}

function key(ns,v){ok(id(ns)&&id(v),"identity "+JSON.stringify([ns,v]));return E.canonical([ns,v]);}

function fields(v,names){ok(v&&typeof v==="object"&&!Array.isArray(v)&&Object.keys(v).length===names.length&&names.every(k=>Object.hasOwn(v,k)),"schema: "+names);}

function ref(r){fields(r,["namespace","id"]);return key(r.namespace,r.id);}

function features(v,keys){fields(v,keys);ok(keys.every(k=>v[k]===null||id(v[k])),"feature");return copy(v);}

function byRevision(a,b){return a.revision<b.revision?-1:a.revision>b.revision?1:0;}

function encode(raw,vocab){return KEYS.map((k,j)=>raw[k]===null?0:2+vocab.values[j].indexOf(raw[k]));}

function priorValid(p){ok(Array.isArray(p)&&p.length===5&&p.every(v=>Number.isFinite(v)&&v>=.01)&&Math.abs(p.reduce((a,b)=>a+b,0)-1)<1e-12,"prior");}

function label(s){ok(s===null||typeof s==="string"&&Object.hasOwn(O.STATUS,s),"observed status");return s===null?null:O.LABELS.indexOf(O.STATUS[s]);}

class MathLedger {
 #events=[];#receipts=new Map();#replayOnly=false;#persist;
 constructor(persist){
  ok(persist===undefined||typeof persist==="function","ledger persistence");
  this.#persist=persist;
 }
 get size(){return this.#events.length;}
 prefixIdentity(c=this.size){
  ok(uint(c)&&c<=this.size,"cutoff");
  return createHash("sha256").update(E.canonical(this.#events.slice(0,c))).digest("hex");
 }
 replayCursor(){
  const ledger=new MathLedger();ledger.#replayOnly=true;
  return {ledger,through:c=>{
   ok(uint(c)&&c>=ledger.size&&c<=this.size,"replay cutoff");
   ledger.#events=this.#events.slice(0,c);
  }};
 }
 #state(c=this.size){ok(uint(c)&&c<=this.size,"cutoff");const s=E.replay(this.#events,c);return {...s,at:c?s.at:0};}
 #get(s,kind,r){const k=ref(r),d=s.archive.get(k);ok(d?.kind==="declaration"&&d.registryKind===kind&&s.active.get(E.canonical(["declaration",d.entity]))?.revision===k,"registry unavailable: "+kind);return d;}
 #write(namespace,receipt,at,op,record,target,reason,input,command,args){
  ok(!this.#replayOnly,"replay ledger is read-only");
  const rid=key(namespace,receipt),fp=E.canonical({at,op,input});
  if(this.#receipts.has(rid)){const r=this.#receipts.get(rid);ok(r.fp===fp,"receipt conflict");return r.seq;}
  const s=this.#state();ok(uint(at)&&at>=s.at,"commit time");
  const seq=this.size+1,ev={id:rid,seq,at,op};
  if(record)ev.record={...copy(record),availableSeq:seq,availableAt:at};
  if(target)ev.target=target;if(reason)ev.reason=reason;
  const next=[...this.#events,ev];
  E.replay(next,seq);
  if(this.#persist) this.#persist(copy({seq,command,args,prefixIdentity:createHash("sha256").update(E.canonical(next)).digest("hex")}));
  this.#events.push(copy(ev));this.#receipts.set(rid,{fp,seq});return seq;
 }
 #declare(kind,namespace,name,at,data,input=data){const k=key(namespace,name);return this.#write(namespace,"declare:"+kind+":"+name,at,"ADD",{kind:"declaration",registryKind:kind,entity:k,revision:k,namespace,localId:name,data},null,null,{kind,name,data},kind,[namespace,name,at,input]);}
 descriptor(ns,name,at,d){
  fields(d,["toolNamespace","tool","version","environment","descriptor"]);key(d.toolNamespace,d.tool);ok(id(d.version)&&id(d.environment),"scope");
  features(d.descriptor,O.DKEY);const s=this.#state();for(const r of s.active.values())if(r.registryKind==="descriptor"&&r.revision!==key(ns,name))ok(!["toolNamespace","tool","version","environment"].every(k=>r.data[k]===d[k]),"duplicate descriptor scope");
  return this.#declare("descriptor",ns,name,at,d);
 }
 policy(ns,name,at,d){fields(d,["allowedOperations"]);ok(Array.isArray(d.allowedOperations)&&d.allowedOperations.every(id)&&new Set(d.allowedOperations).size===d.allowedOperations.length,"operation policy");return this.#declare("policy",ns,name,at,d);}
 prior(ns,name,at,p){priorValid(p);return this.#declare("prior",ns,name,at,{p},p);}
 manifest(ns,name,at,d){
  fields(d,["train","validation","test","vocabFit"]);const s=this.#state(),ids=new Set(),existing=s.archive.get(key(ns,name));
  if(existing?.registryKind==="manifest")return this.#declare("manifest",ns,name,at,d);
  for(const split of ["train","validation","test"]){ok(Array.isArray(d[split]),"partition");for(const r of d[split]){const k=ref(r);ok(!ids.has(k)&&!s.archive.has(k),"manifest must predeclare distinct, not-yet-captured IDs");ids.add(k);}}
  ok(Array.isArray(d.vocabFit)&&d.vocabFit.length>0,"fit manifest");const fit=d.vocabFit.map(ref);
  ok(new Set(fit).size===fit.length&&fit.every(k=>d.train.some(r=>ref(r)===k)),"fit must be distinct subset of train");
  return this.#declare("manifest",ns,name,at,d);
 }
 capture(ns,name,at,d){
  fields(d,["manifestRef","descriptorRef","context","group","episode","decision"]);const s=this.#state();
  const m=this.#get(s,"manifest",d.manifestRef),desc=this.#get(s,"descriptor",d.descriptorRef),k=key(ns,name);
  const splits=["train","validation","test"].filter(p=>m.data[p].some(r=>ref(r)===k));ok(splits.length===1,"capture not in manifest");ok(id(d.group)&&id(d.episode),"group/episode");
  const context=features(d.context,O.XKEY),fit=m.data.vocabFit.some(r=>ref(r)===k);
  if(d.decision!==null){
   ok(!fit,"fit-only capture cannot become modeled decision");fields(d.decision,["policyRef","priorRef","vocabRef","supportRefs"]);
   this.#get(s,"policy",d.decision.policyRef);this.#get(s,"prior",d.decision.priorRef);const v=this.#get(s,"vocabulary",d.decision.vocabRef);
   ok(v.data.manifestRevision===m.revision,"vocabulary manifest mismatch");
   ok(Array.isArray(d.decision.supportRefs),"support list");const seen=new Set();
   for(const rr of d.decision.supportRefs){const c=this.#get(s,"capture",rr);ok(c.revision!==k&&!seen.has(c.revision)&&c.data.manifestRevision===m.revision&&c.data.split===splits[0],"invalid explicit support");seen.add(c.revision);}
  }else ok(fit,"only predeclared training-fit captures may omit decision refs");
  const data={manifestRevision:m.revision,descriptorRevision:desc.revision,scope:{tool:key(desc.data.toolNamespace,desc.data.tool),version:desc.data.version,environment:desc.data.environment},raw:{...desc.data.descriptor,...context},group:key(ns,d.group),episode:key(ns,d.episode),decision:copy(d.decision),split:splits[0],fit};
  return this.#declare("capture",ns,name,at,data,d);
 }
 vocabulary(ns,name,at,manifestRef){
  const s=this.#state(),m=this.#get(s,"manifest",manifestRef);
  const train=m.data.vocabFit.map(r=>this.#get(s,"capture",r));ok(train.every(r=>r.data.manifestRevision===m.revision&&r.data.fit&&r.data.split==="train"),"not vocabulary-fit capture");
  const values=KEYS.map(k=>[...new Set(train.map(c=>c.data.raw[k]).filter(v=>v!==null))].sort());
  return this.#declare("vocabulary",ns,name,at,{manifestRevision:m.revision,fitRevisions:train.map(x=>x.revision).sort(),values},manifestRef);
 }
 observe(ns,captureId,revision,at,d){
  fields(d,["observedAt","validFrom","validTo","status"]);const s=this.#state(),c=this.#get(s,"capture",{namespace:ns,id:captureId});label(d.status);
  ok(uint(d.observedAt)&&d.observedAt>=c.availableAt&&d.observedAt<=at&&uint(d.validFrom)&&(d.validTo===null||uint(d.validTo)&&d.validTo>d.validFrom),"observation time");
  const k=key(ns,captureId),r=key(ns,revision);
  return this.#write(ns,"observe:"+revision,at,"ADD",{kind:"observation",entity:k,revision:r,namespace:ns,captureRevision:c.revision,observedAt:d.observedAt,validFrom:d.validFrom,validTo:d.validTo,group:c.data.group,scope:{...c.data.scope,function:c.data.raw.operation??"unknown"},status:d.status,value:[Number(d.status===null)],assignment:[1]},null,null,{captureId,revision,d},"observe",[ns,captureId,revision,at,d]);
 }
 correct(ns,captureId,oldRevision,newRevision,at,d,reason){
  const s=this.#state(),target=key(ns,oldRevision),old=s.archive.get(target);ok(old?.kind==="observation"&&old.entity===key(ns,captureId)&&id(reason),"correction target/reason");
  ok(d&&typeof d==="object"&&!Array.isArray(d)&&Object.keys(d).length>0&&Object.keys(d).every(k=>["status","validFrom","validTo","group"].includes(k)),"capture is immutable");
  const r={...copy(old),...copy(d),revision:key(ns,newRevision)};if(Object.hasOwn(d,"group"))r.group=key(ns,d.group);
  label(r.status);ok(uint(r.validFrom)&&(r.validTo===null||uint(r.validTo)&&r.validTo>r.validFrom),"correction interval");
  r.value=[Number(r.status===null)];return this.#write(ns,"correct:"+newRevision,at,"CORRECT",r,target,reason,{captureId,oldRevision,newRevision,d,reason},"correct",[ns,captureId,oldRevision,newRevision,at,d,reason]);
 }
 retract(ns,captureId,revision,at,reason){
  const s=this.#state(),target=key(ns,revision),old=s.archive.get(target);ok(old?.kind==="observation"&&old.entity===key(ns,captureId)&&id(reason),"withdrawal target");
  return this.#write(ns,"retract:"+revision,at,"RETRACT",null,target,reason,{captureId,revision,reason},"retract",[ns,captureId,revision,at,reason]);
 }
 snapshot(c=this.size){const s=this.#state(c);return copy({active:[...s.active.values()],archive:[...s.archive.values()],seq:s.seq,committedAt:s.at});}
 // Training targets are fetched separately from a frozen later label snapshot.
 trainingBatch(manifestRef,labelCutoff){
  const s=this.#state(labelCutoff),m=this.#get(s,"manifest",manifestRef),fit=new Set(m.data.vocabFit.map(ref)),ids=m.data.train.filter(r=>!fit.has(ref(r)));
  ok(ids.length>0,"no modeled training query");
  ok(![...s.active.values()].some(r=>r.registryKind==="capture"&&r.data.manifestRevision===m.revision&&r.data.split!=="train"),"training labels must freeze before any held-out capture");
  return copy(ids.map(rr=>{
   const q=this.#get(s,"capture",rr);ok(q.data.split==="train"&&!q.data.fit&&q.data.manifestRevision===m.revision,"nontrain target");
   const row=s.active.get(E.canonical(["observation",q.entity]));
   ok(row?.kind==="observation"&&row.captureRevision===q.revision&&row.availableSeq>q.availableSeq,"training target not recorded at label cutoff");
   const v=this.view(rr),input=modelInput(v);
   return {query:{...input,y:label(row.status),g:q.data.group},lineage:{queryRevision:q.revision,decisionCutoff:v.cutoff,labelRevision:row.revision,labelCutoff:s.seq,viewIdentity:v.identity}};
  }));
 }
 infer(queryRef,params){return M.vectorForward(params,modelInput(this.view(queryRef)),false);}
 view(queryRef){
  const now=this.#state(),q=this.#get(now,"capture",queryRef);ok(q.data.decision!==null,"not a decision capture");
  const s=this.#state(q.availableSeq),t=q.availableAt,d=q.data,refs=d.decision;
  const policy=this.#get(s,"policy",refs.policyRef),prior=this.#get(s,"prior",refs.priorRef),v=this.#get(s,"vocabulary",refs.vocabRef);
  ok([policy,prior,v].every(r=>r.availableSeq<q.availableSeq),"future artifacts");
  const x=encode(d.raw,v.data),ready=x.every(a=>a>=2),rows=[],exact=[],provenance=[],allowed=new Set(refs.supportRefs.map(ref));
  for(const r of [...s.active.values()].filter(r=>r.kind==="observation").sort(byRevision)){
   const c=s.archive.get(r.captureRevision);ok(c?.registryKind==="capture"&&c.availableSeq<r.availableSeq&&c.availableAt<=r.observedAt&&r.observedAt<=r.availableAt,"observation lineage");
   const z=c.data,scope=z.scope,raw=z.raw;
   if(c.revision===q.revision||z.manifestRevision!==d.manifestRevision||z.split!=="train"&&!(z.split===d.split&&allowed.has(c.revision)))continue;
   if(z.episode===d.episode||r.group===d.group)continue;
   if(r.observedAt>t||r.validFrom>t||(r.validTo!==null&&t>=r.validTo))continue;
   const encoded=encode(raw,v.data);
   if(scope.environment!==d.scope.environment||SCOPE.some(k=>encoded[KEYS.indexOf(k)]<2||x[KEYS.indexOf(k)]<2)||raw.protocol!==d.raw.protocol||raw.schemaClass!==d.raw.schemaClass)continue;
   if(scope.tool===d.scope.tool){if(scope.version!==d.scope.version||raw.operation!==d.raw.operation)continue;}
   else if(!policy.data.allowedOperations.includes(raw.operation)||!policy.data.allowedOperations.includes(d.raw.operation))continue;
   const row={x:encoded,y:label(r.status),g:r.group};rows.push(row);provenance.push({revision:r.revision,capture:c.revision,captureSeq:c.availableSeq,observationSeq:r.availableSeq});
   if(KEYS.every(k=>raw[k]!==null&&raw[k]===d.raw[k])&&row.x.every(a=>a>=2))exact.push(provenance.at(-1).revision);
  }
  ok(rows.length<=256,"common view capacity exceeded");
  const body={queryRevision:q.revision,cutoff:s.seq,time:t,vocabRevision:v.revision,policyRevision:policy.revision,priorRevision:prior.revision,vocabSizes:v.data.values.map(a=>a.length+2),x,p0:prior.data.p,ready,rows,provenance,exact};
  return copy({...body,identity:E.canonical(body)});
 }
}

function modelInput(view){ok(E.canonical(view.vocabSizes)===E.canonical(M.C.V),"witness vocabulary dimensions do not match");return {x:view.x,y:null,support:view.rows,p0:view.p0};}

function pairKernel(a,b,q1,q2,gamma){const sig=(x,y)=>[x,y,x*y];const x=sig(a,b),q=sig(q1,q2);return Math.exp(-gamma*x.reduce((s,v,j)=>s+(v-q[j])**2,0)/3);}

function interactionWitness(a,gamma){
 const vals=[-a,a],histories=[[],[]];
 for(let i=0;i<2;i++)for(let j=0;j<2;j++)for(let h=0;h<2;h++)histories[h].push({i,j,y:Number((i^j)===h)});
 const marg=h=>{const c=Array(8).fill(0);for(const r of h){c[2*r.i+r.y]++;c[4+2*r.j+r.y]++;}return c;};
 const pool=h=>h.reduce((s,r)=>s+pairKernel(vals[r.i],vals[r.j],vals[0],vals[0],gamma)*r.y,0);
 const k1=Math.exp(-gamma*4*(a*a+a**4)/3),k2=Math.exp(-gamma*8*a*a/3);
 return {equalMarginals:E.canonical(marg(histories[0]))===E.canonical(marg(histories[1])),difference:pool(histories[0])-pool(histories[1]),formula:1+k2-2*k1,gramEigenvalues:[1+2*k1+k2,1-k2,1-k2,1-2*k1+k2]};
}

function budgets(){
 const shared=288+5248+2624+2048+2288+129+4096+325,relation=288+36+288+1344;
 const rows=[["E+R",64,shared+relation],["E+generic",64,shared+129*15+32],["E+generic exact-count",64,shared+96*15+4+15*32+32],["E-only",64,5238+152*64],["R-only",64,7194+152*64],["Head-only",64,293+87*64],["E-only width control",91,5238+152*91],["R-only width control",78,7194+152*78],["Head-only width control",215,293+87*215]];
 return rows.map(([model,H,n])=>({model,H,parameters:n,difference:n-(shared+relation)}));
}

function flatSetOracle(params,q){
 // Independent numerical construction of the flattened query-conditioned group set map.
 const shapes=[["emb",288],["Wh",5248],["Wk",2624],["Wq",2048],["Wu",2288],["slot",288],["scale",36],["Wc",288],["Wr",1344],["gate",129],["Wo",4096],["Wy",325]];
 const W={};let off=0;for(const [name,n] of shapes){W[name]=params.slice(off,off+n);off+=n;}ok(off===params.length,"oracle shape");
 const dot=(a,b)=>a.reduce((s,v,j)=>s+v*b[j],0);
 const aff=(w,x,d,b=true)=>Array.from({length:d},(_,j)=>dot(w.slice(j*x.length,(j+1)*x.length),x)+(b?w[d*x.length+j]:0));
 const add=(a,b)=>a.map((x,j)=>x+b[j]),t=a=>a.map(Math.tanh),sig=z=>{const e=Math.exp(-Math.abs(z));return z>=0?1/(1+e):e/(1+e);};
 const feat=x=>{const e=x.map((v,j)=>t(W.emb.slice((4*j+v)*8,(4*j+v+1)*8))),mask=x.map(v=>Number(v>=2));return {e,mask,x:[...e.flat(),...mask]};};
 const signature=(f,j,k)=>[...f.e[j],...f.e[k],...f.e[j].map((v,i)=>v*f.e[k][i])];
 const f=feat(q.x),h=t(aff(W.Wh,f.x,64)),kq=t(add(aff(W.Wk,f.x,32),aff(W.Wq,h,32,false))),pairs=[];
 for(let j=0;j<9;j++)for(let k=j+1;k<9;k++)pairs.push([j,k]);
 const groups=new Map(),rows=f.mask.every(Boolean)?q.support:[];
 for(const row of rows){
  const x=feat(row.x),o=Array.from({length:6},(_,j)=>Number(j===(row.y===null?5:row.y))),u=[...o,...t(aff(W.Wu,[...x.x,...o],26))],k=t(aff(W.Wk,x.x,32));
  const b=Math.exp(dot(kq,k)/Math.sqrt(32)),z=[...u.map(v=>b*v),b];
  for(let r=0;r<pairs.length;r++){
   const [j,k]=pairs[r],a=signature(f,j,k),v=signature(x,j,k);
   const d=dot(a.map((x,i)=>x-v[i]),a.map((x,i)=>x-v[i]))/24;
   const w=f.mask[j]*f.mask[k]*x.mask[j]*x.mask[k]*Math.exp(-(1+sig(W.scale[r]))*d)/36;
   z.push(...u.map(v=>w*v),w);
  }
  ok(z.length===1221,"flat state dimension");const old=groups.get(row.g)??{n:0,z:Array(1221).fill(0)};old.n++;old.z=add(old.z,z);groups.set(row.g,old);
 }
 let total=Array(1221).fill(0);for(const g of groups.values())total=add(total,g.z.map(v=>v/g.n));
 const mE=total.slice(0,32).map(v=>v/(.25+total[32]));let num=Array(32).fill(0),den=.25,masses=[];
 for(let r=0;r<36;r++){
  const s=33*(r+1),n=total[s+32],z=[...total.slice(s,s+32).map(v=>v/(n+.25)),Math.log1p(n)];
  masses.push(n);const c=t(W.slot.slice(8*r,8*r+8)),kr=t(aff(W.Wc,c,32)),vr=t(aff(W.Wr,[...c,...z],32)),a=n*Math.exp(dot(kq,kr)/Math.sqrt(32));
  num=add(num,vr.map(v=>v*a));den+=a;
 }
 const mR=num.map(v=>v/den),mem=[...mE,...mR],g=rows.length?sig(aff(W.gate,[...h,...mem],1)[0]):0,hp=add(h,aff(W.Wo,mem,64,false).map(v=>g*v));
 const p0=q.p0??Array(5).fill(.2),logits=aff(W.Wy,hp,5).map((v,j)=>v+Math.log(p0[j])),mx=Math.max(...logits),e=logits.map(v=>Math.exp(v-mx)),sum=e.reduce((a,b)=>a+b,0);
 return {mE,mR,masses,p:e.map((v,j)=>.99*v/sum+.01*p0[j]),stateDimension:total.length};
}
function run(){
 const tests=[];const test=(name,fn)=>{try{fn();tests.push({name,status:"PASS"});}catch(e){tests.push({name,status:"FAIL",error:String(e)});}};
 const fail=fn=>{let f=false;try{fn();}catch{f=true;}ok(f,"expected rejection");};
 const same=(a,b)=>E.canonical(a)===E.canonical(b),refId=id=>({namespace:"r",id}),captureRef=id=>({namespace:"s",id});
 const A={operation:"convert",inputUnit:"m",outputUnit:"cm",protocol:"rpc",schemaClass:"scalar"},B={operation:"translate",inputUnit:"kg",outputUnit:"g",protocol:"http",schemaClass:"vector"},ctx={auth:"valid",network:"online",inputBand:"small",actionShape:"one"},ctx2={auth:"invalid",network:"offline",inputBand:"large",actionShape:"two"};
 const setup=()=>{const l=new MathLedger();const desc=(name,tool,version,env,descriptor)=>l.descriptor("r",name,0,{toolNamespace:"tools",tool,version,environment:env,descriptor});
 desc("source","src","1","lab",A);desc("other","other","1","lab",{...A,operation:"translate",inputUnit:"kg",outputUnit:"g"});desc("otherProto","otherp","1","lab",B);desc("target","target","2","lab",A);desc("stale","target","1","lab",A);desc("badEnv","bad","1","prod",A);desc("unknownScope","unknown-tool","1","lab",{...A,operation:null});desc("oov","new","1","lab",{...A,inputUnit:"unseen"});desc("missing","missing-tool","1","lab",{...A,inputUnit:null});
 l.policy("r","policy",0,{allowedOperations:["convert","translate"]});l.prior("r","prior",0,[.2,.2,.2,.2,.2]);
 const fit=["fitA","fitB","fitC","fitD","fitE","fitF","fitG","fitH","fitI","sameGroup","sameEpisode"],train=[...fit,"trainQ"],validation=["val"],test=["q","q2","q3","q4","oovQ","missQ","future","q5","q6"];
 l.manifest("r","manifest",0,{train:train.map(captureRef),validation:validation.map(captureRef),test:test.map(captureRef),vocabFit:fit.map(captureRef)});
 const capture=(name,at,d,c,decision=null,extra={})=>l.capture("s",name,at,{manifestRef:refId("manifest"),descriptorRef:refId(d),context:c,group:name,episode:name,decision,...extra});
 const observe=(name,at,status,extra={})=>l.observe("s",name,name+"-r1",at,{observedAt:at,validFrom:0,validTo:null,status,...extra});
 capture("fitA",1,"source",ctx);capture("fitB",1,"other",ctx2);capture("fitC",1,"otherProto",ctx2);capture("fitD",1,"stale",ctx);capture("fitE",1,"badEnv",ctx);capture("fitF",1,"unknownScope",ctx);capture("fitG",1,"missing",ctx);capture("fitH",1,"source",ctx2);capture("fitI",1,"source",{...ctx,network:null});capture("sameGroup",1,"source",ctx,null,{group:"q"});capture("sameEpisode",1,"source",ctx,null,{episode:"q"});
 for(const n of fit)observe(n,2,n==="fitB"?"AUTH_REJECTED":"OK");
 l.vocabulary("r","vocab",3,refId("manifest"));
 const dec={policyRef:refId("policy"),priorRef:refId("prior"),vocabRef:refId("vocab"),supportRefs:[]};
 return {l,capture,observe,dec};};
 let counts=null,probabilityChange=null,checks=0,flatCases=0,maxFlatError=0;
 test("broad common set includes nonmatching combinations; rejects version, env, protocol, missing scope, episode/group",()=>{
 const {l,capture,dec}=setup();capture("q",4,"target",ctx,dec);const v=l.view(captureRef("q"));const ids=v.provenance.map(r=>JSON.parse(r.capture)[1]);
 ok(same(ids.sort(),["fitA","fitB","fitG","fitH","fitI"].sort()),"admissible identities "+JSON.stringify(ids));ok(v.exact.length===1&&v.ready,"exact baseline");
 ok(v.rows.some(r=>r.x.includes(0)),"support missing lost");ok(same(v.vocabSizes,Array(9).fill(4)),"vocab shape");
 counts={common:v.rows.length,exact:v.exact.length,missingSupport:v.rows.filter(r=>r.x.includes(0)).length};
 });
 test("unseen tuple: no exact match, common support remains available to pair kernel",()=>{
 const {l,capture,dec}=setup();capture("q2",4,"target",{...ctx,auth:"invalid",inputBand:"large"},dec);const v=l.view(captureRef("q2"));
 ok(v.rows.length>0&&v.exact.length===0,"composition blocked");const f=l.infer(captureRef("q2"),Array(M.N).fill(.02));ok(f.masses.some(n=>n>0)&&f.p.every(Number.isFinite),"pair view");
 });
 test("outcome needs committed capture; duplicate logical outcome rejected",()=>{
 const {l,capture,observe,dec}=setup();fail(()=>observe("future",4,"OK"));capture("q",4,"target",ctx,dec);const seq=observe("q",5,"OK");ok(observe("q",5,"OK")===seq,"receipt retry");fail(()=>l.observe("s","q","second-outcome",5,{observedAt:5,validFrom:0,validTo:null,status:"OK"}));
 });
 test("future decision refs, capture mutation and evaluator fields rejected",()=>{
 const {l,capture,dec}=setup();fail(()=>capture("q",4,"target",ctx,{...dec,vocabRef:refId("future")}));
 fail(()=>capture("q",4,"target",{...ctx,label:"success"},dec));capture("q",4,"target",ctx,dec);
 fail(()=>capture("q",4,"target",ctx2,dec));fail(()=>l.correct("s","fitA","fitA-r1","bad",5,{context:ctx2},"bad"));
 });
 test("held-out cannot fit vocabulary; disjoint manifest and OOV",()=>{
 const {l,capture,dec}=setup();fail(()=>capture("q",4,"target",ctx,null));fail(()=>l.manifest("r","bad",4,{train:[captureRef("future")],validation:[],test:[captureRef("future")],vocabFit:[captureRef("future")]}));
 capture("val",4,"oov",ctx,dec);const v=l.view(captureRef("val"));ok(v.x[1]===1&&!v.ready,"OOV leaked");ok(same(v.vocabSizes,Array(9).fill(4)),"vocabulary changed");
 });
 test("vocabulary fit requires all predeclared fit captures and leaves train queries available",()=>{
 const l=new MathLedger();l.manifest("r","m",0,{train:[captureRef("t")],validation:[],test:[],vocabFit:[captureRef("t")]});fail(()=>l.vocabulary("r","v",1,refId("m")));
 const s=setup();s.capture("trainQ",4,"target",ctx,s.dec);ok(s.l.view(captureRef("trainQ")).ready,"training decision blocked");
 });
 test("historical view survives outcome and correction; matched new query reflects correction",()=>{
 const {l,capture,observe,dec}=setup();capture("q",4,"target",ctx,dec);const old=l.view(captureRef("q")),p=Array.from({length:M.N},(_,i)=>.07*Math.sin(i+1));
 observe("q",5,"OK");l.correct("s","fitA","fitA-r1","fitA-r2",5,{status:"TRANSPORT_ERROR"},"source correction");
 ok(same(old,l.view(captureRef("q"))),"past view changed");
 capture("q2",6,"target",ctx,dec,{group:"q",episode:"q"});const next=l.view(captureRef("q2"));ok(next.provenance.some(r=>JSON.parse(r.revision)[1]==="fitA-r2"),"new revision absent");
 ok(next.rows.length===old.rows.length&&next.provenance.every(r=>JSON.parse(r.revision)[1]!=="fitA-r1"),"stale revision or changed support");
 const a=M.vectorForward(p,modelInput(old),false).p,b=M.vectorForward(p,modelInput(next),false).p;
 probabilityChange=Math.max(...a.map((v,j)=>Math.abs(v-b[j])));ok(probabilityChange>0,"no fixture change");
 l.retract("s","fitA","fitA-r2",7,"withdrawn");capture("q3",8,"target",ctx,dec,{group:"q",episode:"q"});ok(!l.view(captureRef("q3")).provenance.some(r=>JSON.parse(r.capture)[1]==="fitA"),"withdrawal");
 });
 test("training batch binds every predeclared modeled train target at independent label cutoff",()=>{
 const {l,capture,observe,dec}=setup();capture("trainQ",4,"target",ctx,dec);const before=l.size;fail(()=>l.trainingBatch(refId("manifest"),before));observe("trainQ",5,"OK");const labelCutoff=l.size;
 const batch=l.trainingBatch(refId("manifest"),labelCutoff);ok(batch.length===1&&batch[0].query.y===0&&batch[0].lineage.decisionCutoff<labelCutoff,"training provenance");
 const old=batch[0];l.correct("s","trainQ","trainQ-r1","trainQ-r2",6,{status:"AUTH_REJECTED"},"target correction");
 ok(same(l.trainingBatch(refId("manifest"),labelCutoff),batch),"label snapshot changed");const now=l.trainingBatch(refId("manifest"),l.size)[0];
 ok(now.query.y===2&&same(now.query.support,old.query.support)&&now.lineage.viewIdentity===old.lineage.viewIdentity,"label revision changed support");
 l.correct("s","trainQ","trainQ-r2","trainQ-r3",6,{status:null},"missing outcome correction");ok(l.trainingBatch(refId("manifest"),l.size)[0].query.y===null,"missing target replaced");
 capture("val",7,"target",ctx,dec);observe("val",7,"OK");fail(()=>l.trainingBatch(refId("manifest"),l.size));ok(same(l.trainingBatch(refId("manifest"),labelCutoff),batch),"frozen label cutoff changed");
 });
 test("valid-time expiration and delayed commit are enforced before encoding",()=>{
 const {l,capture,observe,dec}=setup();
 l.correct("s","fitA","fitA-r1","fitA-r2",3,{validTo:5},"known validity");
 capture("q",4,"target",ctx,dec);const old=l.view(captureRef("q"));ok(old.provenance.some(r=>JSON.parse(r.revision)[1]==="fitA-r2"),"valid observation");
 capture("q2",5,"target",ctx,dec);ok(!l.view(captureRef("q2")).provenance.some(r=>JSON.parse(r.capture)[1]==="fitA"),"expired");
 l.observe("s","q","q-r1",6,{observedAt:4,validFrom:0,validTo:null,status:"OK"});ok(!l.view(captureRef("q2")).provenance.some(r=>JSON.parse(r.capture)[1]==="q")&&same(old,l.view(captureRef("q"))),"delayed outcome leaked");
 });
 test("same timestamp sequence and explicit held-out support; no implicit test outcome",()=>{
 const {l,capture,observe,dec}=setup();capture("q",4,"target",ctx,dec);const before=l.view(captureRef("q"));observe("q",4,"OK");
 capture("q2",4,"target",ctx,dec);ok(!l.view(captureRef("q2")).provenance.some(r=>JSON.parse(r.capture)[1]==="q"),"implicit test support");
 capture("q3",4,"target",ctx,{...dec,supportRefs:[captureRef("q")]});ok(same(before,l.view(captureRef("q"))),"retroactive");ok(l.view(captureRef("q3")).provenance.some(r=>JSON.parse(r.capture)[1]==="q"),"explicit support missing");
 });
 test("validation cannot enter test support list; future support rejected",()=>{
 const {l,capture,observe,dec}=setup();capture("val",4,"target",ctx,dec);observe("val",4,"OK");
 fail(()=>capture("q",4,"target",ctx,{...dec,supportRefs:[captureRef("val")]}));fail(()=>capture("q",4,"target",ctx,{...dec,supportRefs:[captureRef("future")]}));
 });
 test("not-ready query masks memory; MISSING and OOV distinct",()=>{
 const {l,capture,dec}=setup();capture("oovQ",4,"oov",ctx,dec);capture("missQ",4,"missing",ctx,dec);
 const a=l.view(captureRef("oovQ")),b=l.view(captureRef("missQ"));ok(a.x[1]===1&&b.x[1]===0&&!a.ready&&!b.ready,"mask");
 const p=Array(M.N).fill(.02);for(const v of [a,b]){const f=M.vectorForward(p,modelInput(v),false);ok(same(f.h,f.hp)&&f.mE.every(n=>n===0)&&f.mR.every(n=>n===0),"nonempty memory for not-ready");}
 });
 test("returned archive/view copies cannot mutate state",()=>{
 const {l,capture,dec}=setup();capture("q",4,"target",ctx,dec);const v=l.view(captureRef("q")),original=v.identity;v.rows[0].x[0]=99;const s=l.snapshot();s.active[0].data=null;ok(l.view(captureRef("q")).identity===original,"state mutated");
 });
 test("pair kernel separates XOR/XNOR histories with identical feature-outcome marginals",()=>{
 for(const a of [.1,.3,.5,.8,.95])for(const g of [1.1,1.5,1.9]){const z=interactionWitness(a,g);ok(z.equalMarginals&&z.difference>0&&z.gramEigenvalues.every(v=>v>0)&&Math.abs(z.difference-z.formula)<1e-12,"pair identity");checks++;}
 });
 test("flattened hierarchical set pooling reproduces actual E/R readouts and probabilities",()=>{
 const {l,capture,dec}=setup();
 capture("q",4,"target",ctx,dec);capture("q2",4,"target",{...ctx,auth:"invalid",inputBand:"large"},dec);capture("missQ",4,"missing",ctx,dec);
 const cases=["q","q2","missQ"].map(n=>modelInput(l.view(captureRef(n))));
 cases.push({...cases[0],support:[]});
 for(let i=0;i<3;i++){const p=Array.from({length:M.N},(_,j)=>.19*Math.sin((j+1)*(i+1)*.041));
  for(const q of cases){const a=flatSetOracle(p,q),b=M.vectorForward(p,q,false);for(const k of ["mE","mR","masses","p"]){
   ok(a[k].length===b[k].length,"shape");for(let j=0;j<a[k].length;j++)maxFlatError=Math.max(maxFlatError,Math.abs(a[k][j]-b[k][j]));
  }ok(a.stateDimension===1221&&maxFlatError<1e-12,"flat equivalence");flatCases++;}
 }
 });
 test("active parameter counts and matched widths",()=>{const b=budgets();ok(b[0].parameters===M.N&&b[1].parameters===19013&&b[2].parameters===19002&&b[3].parameters===14966&&b[4].parameters===16922&&b[5].parameters===5861&&b.slice(6).every(x=>Math.abs(x.difference)<=68),"budget");});
 return {passed:tests.filter(x=>x.status==="PASS").length,failed:tests.filter(x=>x.status==="FAIL").length,tests,commonView:counts,fixtureProbabilityChange:probabilityChange,pairCases:checks,flatSetCases:flatCases,maxFlatSetError:maxFlatError,budgets:budgets(),scope:"Mathematical contract fixtures, not M4 data generator, training, efficacy, real tool authenticity, or causal discovery."};
}

export {MathLedger,run};
if(process.argv[1]&&import.meta.url===pathToFileURL(process.argv[1]).href){const result=run();console.log(JSON.stringify(result,null,2));if(result.failed)process.exitCode=1;}
