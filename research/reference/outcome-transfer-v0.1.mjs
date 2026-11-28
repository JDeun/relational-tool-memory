import { pathToFileURL } from "node:url";
// RTM #12 outcome / transfer reference; synthetic snapshot fixtures only.
// Run: node research/reference/outcome-transfer-v0.1.mjs
const LABELS=["success","input_rejected","auth_rejected","transport_error","other_error"];
const DKEY=["operation","inputUnit","outputUnit","protocol","schemaClass"];
const XKEY=["auth","network","inputBand","actionShape"];
const STATUS={"OK":"success","INPUT_REJECTED":"input_rejected","AUTH_REJECTED":"auth_rejected","TRANSPORT_ERROR":"transport_error","OTHER_ERROR":"other_error"};

function check(ok,msg){if(!ok)throw new Error(msg);}

function known(x){return typeof x==="string"&&x.length>0&&x!=="unknown";}

function uint(x){return Number.isSafeInteger(x)&&x>=0;}

function tuple(o,keys){return keys.map(k=>o?.[k]??null);}

function complete(v){return v.every(known);}

function eq(a,b){return a.length===b.length&&a.every((v,i)=>v===b[i]);}

function key(ns,id){return JSON.stringify([ns,id]);}

function outcome(status){if(status===null)return null;check(typeof status==="string"&&Object.hasOwn(STATUS,status),"unknown status code");return STATUS[status];}

function distribution(p){check(Array.isArray(p)&&p.length===LABELS.length&&p.every(v=>Number.isFinite(v)&&v>0)&&Math.abs(p.reduce((a,b)=>a+b,0)-1)<1e-10,"invalid positive distribution");}

function project(q){return {descriptor:tuple(q.descriptor,DKEY),context:tuple(q.context,XKEY),tool:q.tool,version:q.version,environment:q.environment,time:q.time,cutoff:q.cutoff,queryId:q.queryId,namespace:q.namespace};}

function available(v,s){return v&&known(v.version)&&uint(v.availableSeq)&&v.availableSeq<=s.seq&&uint(v.availableAt)&&v.availableAt<=s.committedAt;}

function eligible(r,q,policy){
 if(r.kind!=="observation"||r.validFrom>q.time||r.validTo!==null&&q.time>=r.validTo)return false;
 if(![r.tool,r.version,r.environment,r.group].every(known)||r.environment!==q.environment)return false;
 const d=tuple(r.descriptor,DKEY),x=tuple(r.context,XKEY);
 if(!complete(d)||!complete(x)||!eq(d,q.descriptor)||!eq(x,q.context))return false;
 return r.tool===q.tool?r.version===q.version:policy.mode==="descriptor_transfer"&&policy.allowedOperations.includes(q.descriptor[0]);
}

function predict(query,s,policy,prior){
 const q=project(query);
 check([q.namespace,q.queryId].every(known)&&uint(q.cutoff)&&uint(q.time),"query identity/time");
 check(s&&s.seq===q.cutoff&&uint(s.committedAt)&&s.committedAt<=q.time&&Array.isArray(s.rows),"snapshot");
 check(available(policy,s)&&["exact","descriptor_transfer"].includes(policy.mode)&&Array.isArray(policy.allowedOperations)&&policy.allowedOperations.every(known),"policy availability");
 check(available(prior,s)&&Number.isFinite(prior.strength)&&prior.strength>0,"prior availability/strength");distribution(prior.p);
 const ready=complete(q.descriptor)&&complete(q.context)&&[q.tool,q.version,q.environment].every(known);
 const ids=new Set(),groups=new Map(),refs=[];
 for(const r of s.rows){
   check(known(r.namespace)&&known(r.revision)&&uint(r.availableSeq)&&r.availableSeq>=1&&r.availableSeq<=s.seq&&uint(r.availableAt)&&r.availableAt<=s.committedAt,"future/malformed active record");
   const k=key(r.namespace,r.revision);check(!ids.has(k),"duplicate active revision");ids.add(k);
   if(r.kind!=="observation")continue;
   check(known(r.eventId)&&uint(r.observedAt)&&r.observedAt<=r.availableAt&&uint(r.validFrom)&&(r.validTo===null||uint(r.validTo)&&r.validTo>r.validFrom),"observation chronology");
   check(!(r.namespace===q.namespace&&r.eventId===q.queryId),"query in own support");
   const label=outcome(r.observedStatus);
   if(!ready||!eligible(r,q,policy))continue;
   const g=key(r.namespace,r.group);if(!groups.has(g))groups.set(g,{n:0,counts:Array(LABELS.length).fill(0),missing:0});
   const b=groups.get(g);b.n++;if(label===null)b.missing++;else b.counts[LABELS.indexOf(label)]++;
   refs.push(k);
 }
 const counts=Array(LABELS.length).fill(0);let missing=0;
 for(const g of [...groups.keys()].sort()){const b=groups.get(g);for(let j=0;j<counts.length;j++)counts[j]+=b.counts[j]/b.n;missing+=b.missing/b.n;}
 const mass=counts.reduce((a,b)=>a+b,0),p=counts.map((n,j)=>(n+prior.strength*prior.p[j])/(prior.strength+mass));distribution(p);
 return {p,counts,knownMass:mass,missingMass:missing,groupCount:groups.size,missingFraction:groups.size?missing/groups.size:0,forcedAbstain:!ready,refs:refs.sort(),snapshotSeq:s.seq,policyVersion:policy.version,priorVersion:prior.version,rootCause:"not_inferred"};
}

function argmax(p){return p.reduce((k,v,i)=>v>p[k]?i:k,0);}

function select(pred,threshold,minMass,maxMissing){
 check(threshold===null||Number.isFinite(threshold)&&threshold>=0&&threshold<=1,"threshold");
 check(Number.isFinite(minMass)&&minMass>=0&&Number.isFinite(maxMissing)&&maxMissing>=0&&maxMissing<=1,"selection gates");
 const k=argmax(pred.p);
 return pred.forcedAbstain||threshold===null||pred.knownMass<minMass||pred.missingFraction>maxMissing||pred.p[k]<threshold?null:LABELS[k];
}

function utility(pred,u){distribution(pred.p);check(Array.isArray(u)&&u.length===LABELS.length&&u.every(Number.isFinite),"utility vector");return pred.p.reduce((a,v,i)=>a+v*u[i],0);}

function metrics(rows,threshold,minMass,maxMissing,bins=10){
 check(rows.length>0&&uint(bins)&&bins>=1,"metrics settings");
 let n=0,accepted=0,acceptedLabeled=0,wrong=0,nll=0,brier=0,correct=0;
 const buckets=Array.from({length:bins},()=>({n:0,confidence:0,correct:0}));
 for(const r of rows){
   const p=r.pred.p;distribution(p);const decision=select(r.pred,threshold,minMass,maxMissing);if(decision!==null)accepted++;
   if(r.label===null)continue;
   const y=LABELS.indexOf(r.label);check(y>=0,"bad label");n++;
   const k=argmax(p),conf=p[k],hit=Number(k===y);correct+=hit;nll-=Math.log(p[y]);brier+=p.reduce((a,v,j)=>a+(v-Number(j===y))**2,0);
   const b=buckets[Math.min(bins-1,Math.floor(conf*bins))];b.n++;b.confidence+=conf;b.correct+=hit;
   if(decision!==null){acceptedLabeled++;wrong+=Number(decision!==r.label);}
 }
 return {queries:rows.length,labeled:n,missingLabels:rows.length-n,coverage:accepted/rows.length,labeledCoverage:n?acceptedLabeled/n:null,acceptedLabeled,acceptedUnlabeled:accepted-acceptedLabeled,risk:acceptedLabeled?wrong/acceptedLabeled:null,nll:n?nll/n:null,brier:n?brier/n:null,accuracy:n?correct/n:null,ece:n?buckets.reduce((a,b)=>a+(b.n?Math.abs(b.correct-b.confidence)/n:0),0):null};
}

function lockThreshold(rows,grid,gates){
 const {minMass,maxMissing,maxRisk,minAccepted}=gates;
 check(rows.length>0&&rows.every(r=>r.split==="validation"&&r.label!==null&&known(r.group)),"validation only");
 check(new Set(rows.map(r=>r.group)).size===rows.length,"one query per validation group");
 check(grid.length>0&&grid.every(v=>Number.isFinite(v)&&v>=0&&v<=1)&&Number.isFinite(maxRisk)&&maxRisk>=0&&maxRisk<=1&&uint(minAccepted)&&minAccepted>0,"grid");
 const list=[...new Set(grid)].map(t=>({threshold:t,...metrics(rows,t,minMass,maxMissing)})).filter(r=>r.acceptedLabeled>=minAccepted&&r.risk!==null&&r.risk<=maxRisk).sort((a,b)=>b.coverage-a.coverage||a.risk-b.risk||b.threshold-a.threshold);
 return {threshold:list[0]?.threshold??null,...gates,validationGroups:rows.length,selected:list[0]??null};
}

function auditFamilyPartitions(parts){
 const seen=new Map();
 for(const split of ["train","validation","test"]){check(Array.isArray(parts[split])&&parts[split].length,"empty partition");for(const r of parts[split])for(const f of ["family","template","tool","group","episode"]){check(known(r[f]),"missing split metadata "+f);const k=key(f,r[f]);check(!seen.has(k)||seen.get(k)===split,"cross partition "+f);seen.set(k,split);}}
 return true;
}

function auditSupport({mode,query,support,targetGroupBudget,callBudget}){
 check(["zero_shot","support_adapted"].includes(mode)&&uint(targetGroupBudget)&&uint(callBudget)&&support.length<=callBudget,"support budget/mode");
 const groups=new Set(),ids=new Set();
 for(const r of support){
   check([r.episode,r.namespace,r.group,r.eventId,r.tool,r.version].every(known)&&r.episode!==query.episode&&uint(r.availableSeq)&&r.availableSeq<=query.cutoff,"future or self support");
   const event=key(r.namespace,r.eventId);check(!ids.has(event),"duplicate support event");ids.add(event);
   if(r.tool===query.tool){check(mode!=="zero_shot","target-tool observation in zero-shot");check(r.version===query.version,"stale target version");groups.add(key(r.namespace,r.group));}
 }
 check(groups.size<=targetGroupBudget,"target group budget");return groups.size;
}

function runTests(){
 const tests=[];const test=(name,fn)=>{try{fn();tests.push({name,status:"PASS"});}catch(e){tests.push({name,status:"FAIL",error:String(e)});}};
 const rejects=fn=>{let threw=false;try{fn();}catch{threw=true;}check(threw,"expected rejection");};
 const near=(a,b)=>check(Math.abs(a-b)<1e-12,"expected "+b+", got "+a);
 const d={operation:"convert",inputUnit:"m",outputUnit:"cm",protocol:"rpc",schemaClass:"scalar"},x={auth:"valid",network:"online",inputBand:"small",actionShape:"one_arg"};
 const q=(o={})=>({namespace:"fixture",queryId:"query",time:100,cutoff:20,tool:"target",version:"2",environment:"lab",descriptor:d,context:x,...o});
 const row=(n,status,o={})=>({kind:"observation",namespace:"fixture",revision:n+"-r1",eventId:n,availableSeq:1,availableAt:10,observedAt:9,validFrom:0,validTo:null,tool:"source",version:"1",environment:"lab",descriptor:d,context:x,group:n,observedStatus:status,...o});
 const policy=(o={})=>({version:"policy1",availableSeq:0,availableAt:0,mode:"descriptor_transfer",allowedOperations:["convert"],...o});
 const prior=(o={})=>({version:"prior1",availableSeq:0,availableAt:0,p:[0.2,0.2,0.2,0.2,0.2],strength:1,...o});
 const pred=(rows=[],query=q(),p=policy(),a=prior())=>predict(query,{seq:query.cutoff,committedAt:20,rows},p,a);
 const a=row("a","OK"),b=row("b","AUTH_REJECTED"),m=row("m",null);
 test("empty support and prior-only abstention",()=>{const r=pred();r.p.forEach(v=>near(v,0.2));check(r.knownMass===0&&select(r,0,1,1)===null,"prior only");});
 test("cross-tool public descriptor transfer",()=>{const r=pred([a]);near(r.p[0],0.6);check(r.refs.length===1,"transfer");});
 test("exact mode denies novel tool",()=>near(pred([a],q(),policy({mode:"exact"})).knownMass,0));
 test("exact mode same tool/version",()=>near(pred([row("t","OK",{tool:"target",version:"2"})],q(),policy({mode:"exact"})).knownMass,1));
 test("old same-tool version denied",()=>near(pred([row("t","OK",{tool:"target",version:"1"})]).knownMass,0));
 test("operation not allowed",()=>near(pred([a],q(),policy({allowedOperations:[]})).knownMass,0));
 test("output unit mismatch",()=>near(pred([row("w","OK",{descriptor:{...d,outputUnit:"mm"}})]).knownMass,0));
 test("action shape mismatch",()=>near(pred([row("w","OK",{context:{...x,actionShape:"two_args"}})]).knownMass,0));
 test("environment mismatch",()=>near(pred([row("w","OK",{environment:"prod"})]).knownMass,0));
 test("unknown source scope is not wildcard",()=>near(pred([row("w","OK",{context:{...x,network:"unknown"}})]).knownMass,0));
 test("unknown query context forces abstention",()=>{const r=pred([a],q({context:{...x,network:null}}));check(r.forcedAbstain&&select(r,0,0,1)===null,"unknown query");});
 test("exclusive validity upper bound",()=>near(pred([row("x","OK",{validTo:100})]).knownMass,0));
 test("future policy same timestamp denied by seq",()=>rejects(()=>pred([a],q(),policy({availableSeq:21,availableAt:20}))));
 test("policy committed after snapshot time denied",()=>rejects(()=>pred([a],q(),policy({availableSeq:20,availableAt:21}))));
 test("future prior denied",()=>rejects(()=>pred([a],q(),policy(),prior({availableSeq:21,availableAt:20}))));
 test("future snapshot record rejected",()=>rejects(()=>pred([row("x","OK",{availableSeq:21})])));
 test("query self outcome rejected",()=>rejects(()=>pred([row("query","OK")])));
 test("duplicate active revision rejected",()=>rejects(()=>pred([a,a])));
 test("declaration assessment hypothesis excluded",()=>{const extra=["hypothesis","assessment","declaration"].map((kind,i)=>({kind,namespace:"fixture",revision:"meta"+i,availableSeq:1,availableAt:1,observedStatus:"OK"}));const r=pred([...extra,b]);near(r.knownMass,1);near(r.p[2],0.6);check(r.rootCause==="not_inferred","no causal code");});
 test("unknown raw status rejected",()=>rejects(()=>pred([row("x","ROOT_CAUSE_KEY_EXPIRED")])));
 test("identical retry group invariant",()=>{const r=pred([a,row("retry","OK",{group:"a"})]);near(r.knownMass,1);near(r.p[0],pred([a]).p[0]);});
 test("group namespace separation",()=>near(pred([a,row("other","OK",{namespace:"other",group:"a"})]).knownMass,2));
 test("mixed missing records preserve denominator",()=>{const r=pred([a,row("missing-record",null,{group:"a"})]);near(r.knownMass,0.5);near(r.missingMass,0.5);near(r.p[0],0.7/1.5);check(select(r,0,0,0.25)===null,"missing gate");});
 test("unobserved support stays prior",()=>{const r=pred([m]);near(r.knownMass,0);near(r.missingMass,1);near(r.p[0],0.2);});
 const wrong=prior({p:[0.8,0.05,0.05,0.05,0.05],strength:2}),wrongResult=pred(Array.from({length:8},(_,i)=>row("bad"+i,"AUTH_REJECTED")),q(),policy(),wrong);
 test("contradictory evidence outweighs wrong prior",()=>{check(wrongResult.p[2]>wrongResult.p[0],"prior dominated");near(wrongResult.p[2],0.81);});
 test("zero-probability prior rejected",()=>rejects(()=>pred([],q(),policy(),prior({p:[1,0,0,0,0]}))));
 test("tool identity permutation does not change cross-tool distribution",()=>check(eq(pred([a],q({tool:"renamed-target"})).p,pred([a]).p),"identity"));
 test("evaluator secrets cannot influence visible projection",()=>check(eq(pred([a],q({hiddenRootCause:"A",label:"success",goal:"G1"})).p,pred([a],q({hiddenRootCause:"B",label:"other_error",goal:"G2"})).p),"hidden field leakage"));
 test("goal changes utility not prediction",()=>{const r=pred([a,b]);near(utility(r,[0,0,10,0,0]),2*utility(r,[5,0,0,0,0]));check(eq(r.p,pred([a,b],q({goal:"different"})).p),"goal leakage");});
 test("indistinguishable balanced worlds have same distribution",()=>{const p1=pred([],q({hiddenRootCause:"A"})),p2=pred([],q({hiddenRootCause:"B"}));check(eq(p1.p,p2.p)&&p1.rootCause===p2.rootCause,"secret");const r=metrics([{pred:p1,label:"success"},{pred:p2,label:"transport_error"}],0,0,1);check(r.accuracy<=0.5&&r.nll>=Math.log(2),"two-world bound");});
 const ep=p=>({p,forcedAbstain:false,knownMass:2,missingFraction:0});
 test("exact NLL Brier ECE fixture",()=>{const r=metrics([{pred:ep([0.6,0.1,0.1,0.1,0.1]),label:"success"}],0.5,1,1);near(r.nll,-Math.log(0.6));near(r.brier,0.2);near(r.ece,0.4);near(r.coverage,1);near(r.risk,0);});
 test("abstention does not hide NLL",()=>{const r=metrics([{pred:ep([0.6,0.1,0.1,0.1,0.1]),label:"success"}],0.9,1,1);check(r.risk===null&&r.coverage===0&&r.labeled===1,"zero coverage");near(r.nll,-Math.log(0.6));});
 test("missing evaluation labels reported separately",()=>{const p=ep([0.6,0.1,0.1,0.1,0.1]),r=metrics([{pred:p,label:"success"},{pred:p,label:null}],0.5,1,1);check(r.missingLabels===1&&r.acceptedUnlabeled===1&&r.labeled===1,"missing eval");});
 const vrows=[{split:"validation",group:"v1",pred:ep([0.8,0.05,0.05,0.05,0.05]),label:"success"},{split:"validation",group:"v2",pred:ep([0.6,0.1,0.1,0.1,0.1]),label:"transport_error"}],gate={minMass:1,maxMissing:0,maxRisk:0,minAccepted:1};
 const lock=lockThreshold(vrows,[0.5,0.7,0.9],gate);
 test("validation-only threshold choice",()=>{near(lock.threshold,0.7);near(lock.selected.coverage,0.5);near(lock.selected.risk,0);});
 test("test data tuning rejected",()=>rejects(()=>lockThreshold(vrows.map(r=>({...r,split:"test"})),[0.5],gate)));
 test("repeated validation group rejected",()=>rejects(()=>lockThreshold(vrows.map(r=>({...r,group:"same"})),[0.5],gate)));
 test("no feasible threshold means reject-all",()=>check(lockThreshold(vrows,[0.5],gate).threshold===null,"infeasible"));
 const part=n=>({family:"family"+n,template:"template"+n,tool:"tool"+n,group:"group"+n,episode:"ep"+n}),parts={train:[part(1)],validation:[part(2)],test:[part(3)]};
 test("disjoint family partition",()=>check(auditFamilyPartitions(parts),"partition"));
 test("same template different tool rejected",()=>rejects(()=>auditFamilyPartitions({...parts,test:[{...part(3),template:"template1"}]})));
 test("cross-partition group rejected",()=>rejects(()=>auditFamilyPartitions({...parts,test:[{...part(3),group:"group2"}]})));
 const sq={tool:"target",version:"2",episode:"ep-query",cutoff:10},sr={tool:"target",version:"2",episode:"ep-support",availableSeq:9,namespace:"n",group:"g",eventId:"event1"};
 const support=(rows,mode="support_adapted",targetGroupBudget=1,callBudget=2)=>auditSupport({mode,query:sq,support:rows,targetGroupBudget,callBudget});
 test("zero-shot excludes target observations at any version",()=>{rejects(()=>support([sr],"zero_shot",0));rejects(()=>support([{...sr,version:"1"}],"zero_shot",0));});
 test("adapted support counts groups AND calls",()=>near(support([sr,{...sr,eventId:"event2"}]),1));
 test("duplicate support event rejected",()=>rejects(()=>support([sr,sr])));
 test("support stale target version rejected",()=>rejects(()=>support([{...sr,version:"1"}])));
 test("future or self support denied",()=>{rejects(()=>support([{...sr,availableSeq:11}]));rejects(()=>support([{...sr,episode:sq.episode}]));});
 test("target-group budget enforced",()=>rejects(()=>support([sr,{...sr,eventId:"event2",group:"g2"}])));
 test("raw call budget enforced independently",()=>rejects(()=>support([sr,{...sr,eventId:"event2"}],"support_adapted",1,1)));
 return {passed:tests.filter(t=>t.status==="PASS").length,failed:tests.filter(t=>t.status==="FAIL").length,tests,fixtures:{labels:LABELS,wrongPriorBefore:wrong.p,wrongPriorAfter:wrongResult.p,validationThreshold:lock,note:"Constructed contract fixtures only. Not an empirical generalization or calibration result."}};
}


export { predict, utility, select, LABELS, STATUS, DKEY, XKEY, runTests };
if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const result=runTests();
  console.log(JSON.stringify(result,null,2));
  if(result.failed)process.exitCode=1;
}
