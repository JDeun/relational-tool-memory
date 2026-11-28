// M3 parallel pilot 003; no model fitting.
import {pathToFileURL} from "node:url";
import * as E from './evidence-contract-v0.2.mjs';
import * as O from './outcome-transfer-v0.1.mjs';
import * as A from './math-admission-v0.2.mjs';
import * as M from './math-backward-v0.2.mjs';
import * as B from './math-parallel-pilot-v0.2.mjs';
import * as U from './math-uncertainty-v0.2.mjs';
function check(v,m){if(!v)throw Error(m);}

function copy(v){return JSON.parse(E.canonical(v));}

function same(a,b){return E.canonical(a)===E.canonical(b);}

function key(r){return E.canonical([r.namespace,r.id]);}

function knownId(s){return typeof s==="string"&&s.length>0;}

function getReg(s,r,kind){const k=key(r),a=s.active.find(x=>x.revision===k&&x.registryKind===kind);check(a,"registry "+kind);return a;}

function capFor(s,r){return getReg(s,r,"capture");}

function outcome(r){check(r.status===null||Object.hasOwn(O.STATUS,r.status),"status");return r.status===null?null:O.LABELS.indexOf(O.STATUS[r.status]);}

function mass(rows){
 const groups=new Map();for(const r of rows){check(knownId(r.g),"group");groups.set(r.g,(groups.get(r.g)??0)+1);}
 let known=0,missing=0;for(const r of rows){const w=1/groups.get(r.g);if(r.y===null)missing+=w;else known+=w;}
 return {groups:groups.size,known,missing,fraction:groups.size?missing/groups.size:null};
}

function gate(v,m,config,extra=[]){
 const reasons=extra.slice();
 if(!v.ready)reasons.push("query_missing_or_oov");
 if(m.known<config.minKnown)reasons.push("insufficient_known_mass");
 if(m.fraction===null||m.fraction>config.maxMissing)reasons.push("missing_fraction");
 return {ready:reasons.length===0,reasons};
}

function assertP(p){check(Array.isArray(p)&&p.length===5&&p.every(x=>Number.isFinite(x)&&x>=1e-4-1e-15)&&Math.abs(p.reduce((a,b)=>a+b,0)-1)<1e-12,"probability");}

function winner(p){let k=0;for(let i=1;i<5;i++)if(p[i]>p[k])k=i;return k;}

function tv(a,b){return .5*a.reduce((s,x,i)=>s+Math.abs(x-b[i]),0);}

function entropy(p){return -p.reduce((s,x)=>s+(x>0?x*Math.log(x):0),0);}

function mixture(weights,a,n){
 check((a===0||a===1)&&(n===0||n===1)&&weights.length>0,"known predicates");
 check(weights.every(w=>Number.isFinite(w.weight)&&w.weight>=0)&&Math.abs(weights.reduce((s,w)=>s+w.weight,0)-1)<1e-12,"weight simplex");
 const ps=weights.map(w=>({id:w.id,weight:w.weight,p:Array.from({length:5},(_,y)=>y===B.predicts(w.id,{a,n})?.8:.05)}));
 const p=Array.from({length:5},(_,y)=>ps.reduce((s,w)=>s+w.weight*w.p[y],0));
 const js=entropy(p)-ps.reduce((s,w)=>s+w.weight*entropy(w.p),0);
 let diameter=0;for(const u of ps)for(const v of ps)diameter=Math.max(diameter,tv(u.p,v.p));
 assertP(p);check(js>=-1e-12&&js<=Math.log(ps.length)+1e-12,"JS bound");
 return {p,js:Math.max(0,js),diameter,components:ps};
}

function supportRows(v){return {x:v.x,p0:v.p0,y:null,support:v.rows};}

function evaluateA(ledger,ref,params,config){
 const v=ledger.view(ref);check(same(v.vocabSizes,M.C.V),"A shape");
 const p=M.vectorForward(params,supportRows(v),false).p;assertP(p);const m=mass(v.rows);
 return {p,mass:m,...gate(v,m,config),viewIdentity:v.identity,cutoff:v.cutoff};
}

function evaluateB(ledger,ref,vref,schedule,config){
 const v=ledger.view(ref),s=ledger.snapshot(v.cutoff),q=capFor(s,ref),m=mass(v.rows),extra=[];
 const a=q.data.raw.auth==="valid"?0:q.data.raw.auth==="invalid"?1:null,n=q.data.raw.network==="online"?0:q.data.raw.network==="offline"?1:null;
 const current=B.rowsAt(ledger,v.cutoff,vref);
 const eligible=new Map(v.provenance.map((r,i)=>[r.revision,v.rows[i]]));
 // Explicit fixed source cohort from pilot 002. Require same vocabulary & manifest, and
 // a published pre-query structure decision; no query-time proposal or latest fallback.
 const vr=getReg(s,vref,"vocabulary");
 check(v.vocabRevision===vr.revision,"B vocabulary");
 let model=null;
 if(!schedule.length||schedule.at(-1)!==v.cutoff-1)extra.push("no_fresh_structure_snapshot");
 else{
  const last=B.rowsAt(ledger,schedule.at(-1),vref);
  if(!same(last.groups,current.groups))extra.push("stale_validity");
  for(const c of schedule){
   const historical=B.rowsAt(ledger,c,vref);
   if(historical.groups.some(([,rows])=>rows.some(r=>!eligible.has(r.revision)))){extra.push("inadmissible_structure_lineage");break;}
   if(historical.groups.some(([,rows])=>rows.some(r=>r.a!==null&&r.n!==null&&[...O.DKEY,...O.XKEY].some((k,j)=>(k==="auth"||k==="network")&&eligible.get(r.revision).x[j]<2)))){extra.push("inadmissible_predicate_encoding");break;}
  }
  if(!extra.length)model=B.replayStructure(ledger,vref,schedule).at(-1);
 }
 if(a===null||n===null)extra.push("unknown_predicate");
 // No usable rule state: prior-only diagnostic, never accepted.
 let result={p:v.p0.slice(),js:null,diameter:null,components:[]};
 let ruleMass=null;
 if(model&&a!==null&&n!==null){
  result=mixture(model.weights,a,n);
  // Check rule-specific known mass, not total broad A mass.
  ruleMass=mass(current.groups.flatMap(([g,rows])=>rows.map(r=>({g,y:r.a===null||r.n===null?null:r.y}))));
  if(ruleMass.known<config.minKnown)extra.push("insufficient_rule_known_mass");
  if(ruleMass.fraction===null||ruleMass.fraction>config.maxMissing)extra.push("rule_missing_fraction");
  if(result.js>config.maxJS)extra.push("rule_disagreement");
 }
 assertP(result.p);
 return {...result,mass:m,ruleMass,...gate(v,m,config,extra),viewIdentity:v.identity,cutoff:v.cutoff,structureCutoff:model?.cutoff??null};
}

function decision(r,t){
 check(t===null||Number.isFinite(t)&&t>=0&&t<=1,"threshold");
 const k=winner(r.p),accepted=r.ready&&t!==null&&r.p[k]>=t;
 return {accepted,label:accepted?k:null,confidence:r.p[k],reasons:r.reasons.concat(t===null?["reject_all"]:r.p[k]<t?["confidence"]:[])};
}

class FrozenEvaluation{
 #ledger;#manifest;#vref;#policy;#prior;#cutoff;#params;#config;#grid;#schedule;#identity;#alpha;#risk;
 constructor(l,{manifest,vocab,policy,prior,params,config,grid,schedule,alpha=.05,riskTarget=.2}){
  check(l instanceof A.MathLedger,"ledger");
  check(Array.isArray(params)&&params.length===M.N&&params.every(v=>Number.isFinite(v)&&v>=-5&&v<=5),"parameters");
  check(config&&Number.isFinite(config.minKnown)&&config.minKnown>0&&Number.isFinite(config.maxMissing)&&config.maxMissing>=0&&config.maxMissing<=1&&Number.isFinite(config.maxJS)&&config.maxJS>=0,"gate config");
  check(Array.isArray(grid)&&grid.length>0&&grid.every(x=>Number.isFinite(x)&&x>=0&&x<=1)&&new Set(grid).size===grid.length,"thresholds");
  check(alpha>0&&alpha<1&&riskTarget>=0&&riskTarget<1,"risk");
  const s=l.snapshot(),m=getReg(s,manifest,"manifest"),v=getReg(s,vocab,"vocabulary"),po=getReg(s,policy,"policy"),pr=getReg(s,prior,"prior");check(v.data.manifestRevision===m.revision,"manifest vocab");
  check(!s.archive.some(r=>r.registryKind==="capture"&&r.data.manifestRevision===m.revision&&r.data.split!=="train"),"freeze before heldout");
  check(Array.isArray(schedule)&&schedule.length>0&&schedule.at(-1)===s.seq&&schedule.every((c,i)=>Number.isSafeInteger(c)&&c>0&&(i===0||c>schedule[i-1])),"structure schedule freeze");
  B.replayStructure(l,vocab,schedule);
  this.#ledger=l;this.#manifest=copy(manifest);this.#vref=copy(vocab);this.#policy=po.revision;this.#prior=pr.revision;this.#cutoff=s.seq;this.#params=params.slice();this.#config=copy(config);this.#grid=grid.slice();this.#schedule=schedule.slice();this.#alpha=alpha;this.#risk=riskTarget;
  this.#identity=E.canonical({graph:"parallel-pilot-003",manifest:m.revision,vocab:v.revision,policy:po.revision,prior:pr.revision,cutoff:s.seq,params,config,grid,schedule,alpha,riskTarget,labelRule:"first-complete-active-validation-prefix"});
 }
 get identity(){return this.#identity;}
 predict(ref){
  const l=this.#ledger,v=l.view(ref),s=l.snapshot(v.cutoff),q=capFor(s,ref),m=getReg(s,this.#manifest,"manifest");
  check(q.availableSeq>this.#cutoff&&q.data.manifestRevision===m.revision&&q.data.split!=="train","heldout capture");
  // Frozen validation law: no training or explicit heldout support changes. Structure
  // is refreshed only via deterministic read-only publication of the same train bank.
  check(q.data.decision.supportRefs.length===0,"adaptive heldout support");
  check(v.policyRevision===this.#policy&&v.priorRevision===this.#prior&&v.vocabRevision===key(this.#vref),"frozen registries");
  const frozen=l.snapshot(this.#cutoff),caps=new Map(frozen.archive.filter(r=>r.registryKind==="capture").map(r=>[r.revision,r]));
  const currentCaps=new Map(s.archive.filter(r=>r.registryKind==="capture").map(r=>[r.revision,r]));
  const trainRows=(snap,cs)=>snap.active.filter(r=>r.kind==="observation"&&cs.get(r.captureRevision)?.data.manifestRevision===m.revision&&cs.get(r.captureRevision)?.data.split==="train").sort((a,b)=>a.revision<b.revision?-1:a.revision>b.revision?1:0);
  check(same(trainRows(frozen,caps),trainRows(s,currentCaps)),"training evidence changed after freeze");
  // This checks declared group/episode identity, not true statistical independence.
  for(const c of currentCaps.values())if(c.data.manifestRevision===m.revision&&c.data.split!==q.data.split){
   check(c.data.group!==q.data.group&&c.data.episode!==q.data.episode,"cross-split group or episode");
  }
  check(!trainRows(s,currentCaps).some(r=>r.group===q.data.group),"corrected training group overlaps heldout");
  const schedule=this.#schedule.at(-1)===v.cutoff-1?this.#schedule:this.#schedule.concat(v.cutoff-1);
  return {A:evaluateA(l,ref,this.#params,this.#config),B:evaluateB(l,ref,this.#vref,schedule,this.#config),group:q.data.group,split:q.data.split,id:q.revision,artifact:this.#identity};
 }
 validate(labelCutoff){
  const s=this.#ledger.snapshot(labelCutoff),m=getReg(s,this.#manifest,"manifest");
  check(labelCutoff>this.#cutoff&&m.data.validation.length>0,"validation cutoff");
  check(!s.archive.some(r=>r.registryKind==="capture"&&r.data.manifestRevision===m.revision&&r.data.split==="test"),"test already captured");
  // First prefix at which every declared validation target has an active record.
  // A null status counts as a recorded, missing label. No adaptive relabeling of this calibration.
  const complete=snap=>m.data.validation.every(ref=>snap.active.some(r=>r.kind==="observation"&&r.captureRevision===key(ref)));
  check(complete(s),"validation labels incomplete");
  check(!complete(this.#ledger.snapshot(labelCutoff-1)),"label cutoff must be first complete prefix");
  // Retraction/reappearance is forbidden by the observation ledger; completeness can
  // only go from true to false, not back to true, for a fixed manifest's capture IDs.
  const rows={A:[],B:[]};
  for(const ref of m.data.validation){
   const q=capFor(s,ref),r=s.active.find(x=>x.kind==="observation"&&x.captureRevision===q.revision);
   check(r&&r.availableSeq>q.availableSeq&&q.data.split==="validation","validation label unavailable");
   const p=this.predict(ref);
   for(const k of ["A","B"])rows[k].push({id:q.revision,group:q.data.group,y:outcome(r),p:p[k].p,ready:p[k].ready,split:"validation"});
  }
  // Union bound across both predeclared predictor families and their threshold grids.
  return {artifact:this.#identity,labelCutoff,rows,alphaPerModel:this.#alpha/2,selection:Object.fromEntries(["A","B"].map(k=>[k,U.certifyGrid(rows[k],this.#grid,{alpha:this.#alpha/2,riskTarget:this.#risk})]))};
 }
}

function fixture(){
 const l=new A.MathLedger(),R=id=>({namespace:"r",id}),Q=id=>({namespace:"s",id}),ctx=(a,n)=>({auth:a===null?null:a?"invalid":"valid",network:n===null?null:n?"offline":"online",inputBand:a?"large":"small",actionShape:n?"two":"one"});
 const d={operation:"convert",inputUnit:"m",outputUnit:"cm",protocol:"rpc",schemaClass:"scalar"},aux={operation:"translate",inputUnit:"kg",outputUnit:"g",protocol:"http",schemaClass:"vector"};
 for(const [id,tool,descriptor] of [["src","src",d],["target","target",d],["aux","aux",aux]])l.descriptor("r",id,0,{toolNamespace:"tools",tool,version:"1",environment:"lab",descriptor});
 l.policy("r","policy",0,{allowedOperations:["convert","translate"]});l.prior("r","prior",0,Array(5).fill(.2));
 const train=["a00","a11","a01","a10","missing","expiry","aux"],validation=["v0","v1"],test=["q0","q1","q2","q3","q4","q5"];
 l.manifest("r","manifest",0,{train:train.map(Q),vocabFit:train.map(Q),validation:validation.map(Q),test:test.map(Q)});
 const cap=(id,at,desc,context,group,decision=null)=>l.capture("s",id,at,{manifestRef:R("manifest"),descriptorRef:R(desc),context,group,episode:"e-"+id,decision});
 const obs=(id,rev,at,status,end=null)=>l.observe("s",id,rev,at,{observedAt:at,validFrom:0,validTo:end,status});
 for(const [id,a,n,desc,g] of [["a00",0,0,"src","g00"],["a11",1,1,"src","g11"],["a01",0,1,"src","g01"],["a10",1,0,"src","g10"],["missing",1,null,"src","gm"],["expiry",0,0,"src","gx"],["aux",1,1,"aux","ga"]])cap(id,1,desc,ctx(a,n),g);
 obs("a00","a00r1",2,"OK");obs("a11","a11r1",2,"OTHER_ERROR");obs("aux","auxr1",2,"OK");
 l.vocabulary("r","vocab",3,R("manifest"));
 const dec={policyRef:R("policy"),priorRef:R("prior"),vocabRef:R("vocab"),supportRefs:[]};
 const q=(id,at,a,n,group=id,decision=dec)=>{cap(id,at,"target",ctx(a,n),group,decision);return Q(id);};
 return {l,R,Q,obs,q,dec};
}

function run(){
 const tests=[];const test=(name,f)=>{try{f();tests.push({name,status:"PASS"});}catch(e){tests.push({name,status:"FAIL",error:String(e)});}};
 const reject=f=>{let b=false;try{f();}catch{b=true;}check(b,"expected rejection");};
 const cfg={minKnown:1,maxMissing:.4,maxJS:.1},params=Array(M.N).fill(0);params[M.N-5]=5;params[M.N-1]=-5;
 let ar={},br={},paired=0;
 test("A actual high confidence head cannot override missing or low mass gate",()=>{
  const {l,R,q,obs}=fixture();const a=evaluateA(l,q("q0",4,0,0),params,cfg);check(a.ready&&decision(a,.8).accepted,"ready");
  const b=evaluateA(l,q("q1",4,0,null),params,cfg);check(!b.ready&&!decision(b,0).accepted&&winner(b.p)===0,"missing query");
  l.retract("s","a00","a00r1",5,"withdraw");l.retract("s","a11","a11r1",5,"withdraw");
  obs("missing","mr1",5,null);const c=evaluateA(l,q("q2",5,0,0),params,cfg);check(!c.ready&&c.mass.known===0&&!decision(c,0).accepted,"missing mass");
  ar={known:a.mass,unknown:b.reasons,allMissing:c.reasons,confidence:c.p[winner(c.p)]};
 });
 test("B same ambiguous hypotheses can agree or disagree on outcomes",()=>{
  const {l,R,q}=fixture(),v=R("vocab"),schedule=[l.size],a=evaluateB(l,q("q0",4,0,0),v,schedule,cfg);
  const b=evaluateB(l,q("q1",4,0,1),v,[...schedule,l.size-1],cfg);
  check(a.ready&&Math.abs(a.p[0]-.8)<1e-12&&a.js<1e-12&&a.diameter===0,"agreement");
  check(!b.ready&&b.reasons.includes("rule_disagreement")&&Math.abs(b.p[0]-.425)<1e-12&&Math.abs(b.p[4]-.425)<1e-12&&Math.abs(b.diameter-.75)<1e-12,"disagreement");
  br.ambiguity={agreement:{p:a.p,js:a.js},disagreement:{p:b.p,js:b.js,diameter:b.diameter,reasons:b.reasons}};
 });
 test("B admitted conjunction changes prediction using same view as A",()=>{
  const {l,R,q,obs}=fixture(),v=R("vocab"),s=[l.size];obs("a01","a01r1",4,"OK");s.push(l.size);obs("a10","a10r1",5,"OK");s.push(l.size);
  const ref=q("q0",5,0,1),a=evaluateA(l,ref,params,cfg),b=evaluateB(l,ref,v,s,{...cfg,maxJS:1});
  check(a.viewIdentity===b.viewIdentity&&b.components.some(c=>c.id==="and")&&Math.abs(b.p[0]-.725)<1e-12,"paired structure mixture");
  check(b.ready&&b.structureCutoff===s.at(-1),"state");
  br.compound={p:b.p,js:b.js,components:b.components.map(c=>({id:c.id,weight:c.weight})),rows:a.mass};paired++;
 });
 test("B correction cannot silently retain inadmissible historical structure dependencies",()=>{
  const {l,R,q,obs}=fixture(),v=R("vocab"),s=[l.size];obs("a01","a01r1",4,"OK");s.push(l.size);obs("a10","a10r1",5,"OK");s.push(l.size);
  const old=q("q0",5,0,1),a=evaluateB(l,old,v,s,{...cfg,maxJS:1});
  l.correct("s","a01","a01r1","a01r2",6,{status:"OTHER_ERROR"},"correct");const end=l.size,ref=q("q1",6,0,1),b=evaluateB(l,ref,v,[...s,end],cfg);
  check(a.ready&&!b.ready&&b.reasons.includes("inadmissible_structure_lineage"),"history leakage");
  check(same(a,evaluateB(l,old,v,s,{...cfg,maxJS:1})),"past changed");
  // Explicit fresh epoch from current evidence is a different structure policy, not a continuation.
  const fresh=evaluateB(l,ref,v,[end],{...cfg,maxJS:1});check(fresh.ready,"fresh epoch");
  br.correction={continuation:b.reasons,freshEpoch:fresh.p,old:a.p};
 });
 test("B expired between consolidation and query rejected",()=>{
  const {l,R,q,obs}=fixture(),v=R("vocab");obs("expiry","xr1",4,"OK",5);const s=[l.size],r=q("q0",5,0,0),b=evaluateB(l,r,v,s,cfg);
  check(!b.ready&&b.reasons.includes("stale_validity")&&b.reasons.includes("inadmissible_structure_lineage"),"expiry");
 });
 test("B current query group exclusion invalidates inherited structural state",()=>{
  const {l,R,q}=fixture(),s=[l.size],ref=q("q0",4,0,0,"g00"),b=evaluateB(l,ref,R("vocab"),s,cfg);check(!b.ready&&b.reasons.includes("inadmissible_structure_lineage"),"same group leak");
 });
 test("B agreement is not a guarantee of correctness; wrong grammar witness",()=>{
  const w=[{id:"auth",weight:.5},{id:"network",weight:.5}],a=mixture(w,0,0);check(a.js===0&&winner(a.p)===0&&a.p[4]===.05,"agreement witness");
  br.wrongGrammar={confidence:a.p[0],actualConstructedClass:4,js:a.js};
 });
 test("frozen A/B validation derives labels at later cutoff, accounts for full candidate family",()=>{
  const {l,R,q,obs}=fixture(),options={manifest:R("manifest"),vocab:R("vocab"),policy:R("policy"),prior:R("prior"),params:params.slice(),config:{...cfg},grid:[.5,.8],schedule:[l.size]};
  const f=new FrozenEvaluation(l,options),identity=f.identity;options.params.fill(0);options.grid[0]=0;options.config.maxJS=9;
  const r=q("v0",4,0,0),a=f.predict(r);obs("v0","v0r1",4,"OK");q("v1",5,0,1);obs("v1","v1r1",5,null);const cutoff=l.size,b=f.validate(cutoff);
  check(f.identity===identity&&same(a,f.predict(r))&&b.rows.A.length===2&&b.rows.B.length===2&&b.rows.A[1].y===null,"frozen");
  check(b.alphaPerModel===.025&&b.selection.A.M===2&&Math.abs(b.selection.A.radius-Math.sqrt(Math.log(8/.05)/4))<1e-12,"family multiplicity");
  check(b.selection.A.threshold===null&&b.selection.B.threshold===null,"tiny sample");
  l.correct("s","v0","v0r1","v0r2",6,{status:"OTHER_ERROR"},"label correction");check(same(b,f.validate(cutoff)),"label cutoff");reject(()=>f.validate(l.size));
  q("q0",7,0,0);reject(()=>f.validate(l.size));reject(()=>new FrozenEvaluation(l,{...options,schedule:[l.size]}));
  ar.validation={groups:b.selection.A.G,alphaPerModel:b.alphaPerModel,radius:b.selection.A.radius,thresholds:{A:b.selection.A.threshold,B:b.selection.B.threshold},unknownLabels:b.rows.A.filter(r=>r.y===null).length};
 });
 test("frozen evaluator rejects substituted registries and declared cross-split group overlap",()=>{
  const {l,R,q,dec}=fixture(),f=new FrozenEvaluation(l,{manifest:R("manifest"),vocab:R("vocab"),policy:R("policy"),prior:R("prior"),params,config:cfg,grid:[.5],schedule:[l.size]});
  l.prior("r","newprior",4,[.6,.1,.1,.1,.1]);const r=q("v0",4,0,0,"v0",{...dec,priorRef:R("newprior")});reject(()=>f.predict(r));
  const z=q("v1",4,0,0,"g00");reject(()=>f.predict(z));
 });
 test("frozen evaluator rejects post-freeze changed training evidence",()=>{
  const {l,R,q,obs}=fixture(),f=new FrozenEvaluation(l,{manifest:R("manifest"),vocab:R("vocab"),policy:R("policy"),prior:R("prior"),params,config:cfg,grid:[.5],schedule:[l.size]});
  obs("a01","a01r1",4,"OK");const ref=q("v0",4,0,0);reject(()=>f.predict(ref));
 });
 return {passed:tests.filter(x=>x.status==="PASS").length,failed:tests.filter(x=>x.status==="FAIL").length,tests,trackA:ar,trackB:br,pairedComparisons:paired,scope:"M3 fixed mathematical fixtures; actual A inference and B finite-grammar mixture, conservative structure lineage gate, conditional multi-model threshold accounting. Not trained calibration, efficacy, causal inference or final architecture."};
}
export {evaluateA,evaluateB,mixture,FrozenEvaluation,fixture,run};
if(process.argv[1]&&import.meta.url===pathToFileURL(process.argv[1]).href){const r=run();console.log(JSON.stringify(r,null,2));if(r.failed)process.exitCode=1;}
