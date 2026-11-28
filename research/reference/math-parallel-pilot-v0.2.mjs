// M3 parallel mathematical pilot 002. No model fitting.
import {pathToFileURL} from "node:url";
import * as E from './evidence-contract-v0.2.mjs';
import * as O from './outcome-transfer-v0.1.mjs';
import * as A from './math-admission-v0.2.mjs';
import * as M from './math-backward-v0.2.mjs';
const RULES=[{"id":"auth","size":1},{"id":"network","size":1},{"id":"and","size":2},{"id":"or","size":2}],ALPHA=Math.log(2),ENTER=Math.log(2),EXIT=.5*Math.log(2),MAX_EVENTS=256;
function check(v,m){if(!v)throw Error(m);}

function same(a,b){return E.canonical(a)===E.canonical(b);}

function maxdiff(a,b){check(a.length===b.length,"length");return a.reduce((m,v,i)=>Math.max(m,Math.abs(v-b[i])),0);}

function dot(a,b){return a.reduce((s,x,i)=>s+x*b[i],0);}

function offset(name){let o=0;for(const [k,n] of M.shapes){if(k===name)return o;o+=n;}throw Error(name);}

function zeroBlock(p,name){const a=p.slice(),o=offset(name),n=M.shapes.find(x=>x[0]===name)[1];a.fill(0,o,o+n);return a;}

function fixtureParams(mode){
 const p=Array(M.N).fill(0),w=offset("Wo"),y=offset("Wy");
 // Actual E/R model. Constant gate 0.5, uniform prior, all parameters within box.
 p[y]=5;p[y+4*64]=-5;
 if(mode==="E"){p[w]=2;p[w+4]=-2;}
 if(mode==="R"){const r=offset("Wr");p[r+8]=5;p[r+12]=-5;p[w+32]=5;}
 return p;
}

function pairedObjective(p,plus,minus,grad=true,{margin=2,weight=.1}={}){
 check(same(plus.x,minus.x)&&same(plus.p0,minus.p0)&&plus.y===0&&minus.y===4,"paired contract");
 const ap=M.vectorForward(p,plus,grad),bp=M.vectorForward(p,{...plus,y:4},grad);
 const am=M.vectorForward(p,{...minus,y:0},grad),bm=M.vectorForward(p,minus,grad);
 const d=Math.log(ap.p[0]/ap.p[4])-Math.log(am.p[0]/am.p[4]),h=Math.max(0,margin-d);
 const loss=(ap.loss+bm.loss)/2,penalty=weight*h*h;
 // ∇log(p0/p4) = ∇NLL4 - ∇NLL0.
 const g=grad?ap.grad.map((v,j)=>(v+bm.grad[j])/2-2*weight*h*(bp.grad[j]-v-bm.grad[j]+am.grad[j])):null;
 return {loss:loss+penalty,nll:loss,penalty,margin:d,grad:g,plus:ap.p,minus:bm.p};
}

function key(ns,id){return E.canonical([ns,id]);}

function refRecord(s,r,kind){const a=s.active.find(x=>x.revision===key(r.namespace,r.id)&&x.registryKind===kind);check(a,"missing "+kind);return a;}

function rowsAt(ledger,cutoff,vref){
 const s=ledger.snapshot(cutoff),v=refRecord(s,vref,"vocabulary"),captures=new Map(s.archive.filter(r=>r.registryKind==="capture").map(r=>[r.revision,r])),groups=new Map();
 for(const r of s.active.filter(r=>r.kind==="observation")){
  const c=captures.get(r.captureRevision);check(c&&c.availableSeq<r.availableSeq,"lineage");
  const d=c.data;
  if(d.manifestRevision!==v.data.manifestRevision||d.split!=="train"||d.scope.tool!==key("tools","src")||d.scope.version!=="1"||d.scope.environment!=="lab"||r.validFrom>s.committedAt||(r.validTo!==null&&s.committedAt>=r.validTo))continue;
  const a=d.raw.auth,n=d.raw.network;
  const row={revision:r.revision,a:a==="invalid"?1:a==="valid"?0:null,n:n==="offline"?1:n==="online"?0:null,y:r.status===null?null:O.LABELS.indexOf(O.STATUS[r.status])};
  const rs=groups.get(r.group)??[];rs.push(row);groups.set(r.group,rs);
 }
 return {groups:[...groups].sort(([a],[b])=>a<b?-1:a>b?1:0).map(([g,rs])=>[g,rs.sort((a,b)=>a.revision<b.revision?-1:a.revision>b.revision?1:0)]),cutoff,time:s.committedAt};
}

function predicts(id,r){
 check(r.a!==null&&r.n!==null,"unknown input");
 const fail=id==="auth"?r.a:id==="network"?r.n:id==="and"?r.a&&r.n:id==="or"?r.a||r.n:(()=>{throw Error("rule");})();
 return fail?4:0;
}

function assess(view){
 const scored=RULES.map(h=>({id:h.id,score:-ALPHA*(h.size-1),used:[],contradictions:[]}));
 let knownMass=0;
 for(const [g,rows] of view.groups){
  for(const r of rows){
   if(r.y===null||r.a===null||r.n===null)continue;
   knownMass+=1/rows.length;
   for(const h of scored){const match=predicts(h.id,r)===r.y;h.score+=Math.log(match?.8:.05)/rows.length;h.used.push(r.revision);if(!match)h.contradictions.push({group:g,revision:r.revision});}
  }
 }
 return {scored,knownMass};
}

function distinguishGroups(view,candidate,base){
 // Groups in which at least one known observed result favors the candidate over baseline.
 const names=[];
 for(const [g,rows] of view.groups)if(rows.some(r=>r.y!==null&&r.a!==null&&r.n!==null&&predicts(candidate,r)===r.y&&predicts(base,r)!==r.y))names.push(g);
 return names;
}

function weights(scored,active){
 const a=scored.filter(r=>active.includes(r.id)),max=Math.max(...a.map(r=>r.score)),es=a.map(r=>Math.exp(r.score-max)),den=es.reduce((s,x)=>s+x,0);
 return a.map((r,i)=>({id:r.id,weight:es[i]/den,score:r.score}));
}

function exceeds(a,b,t){return a-b>t+1e-12*Math.max(1,Math.abs(a),Math.abs(b));}
function byScore(a,b){return b.score-a.score||(a.id<b.id?-1:a.id>b.id?1:0);}
function transition(previous,view){
 const {scored,knownMass}=assess(view),by=new Map(scored.map(h=>[h.id,h])),active=previous.active.slice(),events=[];
 // Always preserve both original predictive hypotheses. Only compounds can retire.
 const seeds=["auth","network"],best=seeds.map(k=>by.get(k)).sort(byScore)[0];
 for(const id of active.slice())if(!seeds.includes(id)&&exceeds(best.score,by.get(id).score,EXIT)){active.splice(active.indexOf(id),1);events.push({op:"RETIRE",id,cutoff:view.cutoff,against:best.id});}
 // At most one newly admitted candidate per explicit decision. Candidate generation is finite and predeclared.
 const incumbent=active.map(k=>by.get(k)).sort(byScore)[0];
 const candidates=scored.filter(h=>!active.includes(h.id)).map(h=>({...h,distinguishingGroups:distinguishGroups(view,h.id,incumbent.id)})).filter(h=>exceeds(h.score,incumbent.score,ENTER)&&h.distinguishingGroups.length>=1).sort(byScore);
 if(candidates.length){const c=candidates[0];active.push(c.id);events.push({op:previous.ever.includes(c.id)?"REACTIVATE":"ADD",id:c.id,cutoff:view.cutoff,against:incumbent.id,gain:c.score-incumbent.score,distinguishingGroups:c.distinguishingGroups});}
 active.sort();
 const ever=[...new Set([...previous.ever,...active])].sort();
 return {cutoff:view.cutoff,time:view.time,active,ever,events,scored,weights:weights(scored,active),knownMass};
}

function initial(){return {cutoff:0,active:["auth","network"],ever:["auth","network"]};}

class StructureBank{
 #ledger;#vref;#schedule=[];#history=[];#state=initial();
 constructor(l,v){check(l instanceof A.MathLedger,"ledger");this.#ledger=l;this.#vref=JSON.parse(E.canonical(v));}
 advance(c){
  check(Number.isSafeInteger(c)&&c>this.#state.cutoff&&c<=this.#ledger.size&&this.#schedule.length<MAX_EVENTS,"ordered bounded structure decisions");
  const v=rowsAt(this.#ledger,c,this.#vref),next=transition(this.#state,v);
  this.#schedule.push(c);this.#history.push(next);this.#state=next;return JSON.parse(E.canonical(next));
 }
 at(c){const v=this.#history.find(s=>s.cutoff===c);check(v,"unpublished structure snapshot");return JSON.parse(E.canonical(v));}
 get schedule(){return this.#schedule.slice();}
}

function replayStructure(ledger,vref,schedule){
 let s=initial(),states=[];
 for(const c of schedule){check(c>s.cutoff,"ordered schedule");s=transition(s,rowsAt(ledger,c,vref));states.push(s);}
 return states;
}

function fixture(){
 const l=new A.MathLedger(),R=id=>({namespace:"r",id}),Q=id=>({namespace:"s",id});
 const d={operation:"convert",inputUnit:"m",outputUnit:"cm",protocol:"rpc",schemaClass:"scalar"},aux={operation:"translate",inputUnit:"kg",outputUnit:"g",protocol:"http",schemaClass:"vector"};
 const ctx=(a,n)=>({auth:a?"invalid":"valid",network:n?"offline":"online",inputBand:a?"large":"small",actionShape:n?"two":"one"});
 for(const [id,tool,descriptor] of [["src","src",d],["target","target",d],["aux","aux",aux]])l.descriptor("r",id,0,{toolNamespace:"tools",tool,version:"1",environment:"lab",descriptor});
 l.policy("r","policy",0,{allowedOperations:["convert","translate"]});l.prior("r","prior",0,Array(5).fill(.2));
 const train=["a00","a11","a01","a10","extra","aux","missing","expiry"];
 l.manifest("r","manifest",0,{train:train.map(Q),vocabFit:train.map(Q),validation:[],test:["q0","q1","q2"].map(Q)});
 const capture=(id,at,desc,context,group,decision=null)=>l.capture("s",id,at,{manifestRef:R("manifest"),descriptorRef:R(desc),context,group,episode:"e-"+id,decision});
 const observe=(id,rev,at,status,end=null)=>l.observe("s",id,rev,at,{observedAt:at,validFrom:0,validTo:end,status});
 for(const [id,a,n,desc,g] of [["a00",0,0,"src","g00"],["a11",1,1,"src","g11"],["a01",0,1,"src","g01"],["a10",1,0,"src","g10"],["extra",0,0,"src","gextra"],["aux",1,1,"aux","gaux"],["missing",1,0,"src","gmissing"],["expiry",0,0,"src","gexpiry"]])capture(id,1,desc,id==="missing"?{...ctx(a,n),network:null}:ctx(a,n),g);
 observe("a00","a00r1",2,"OK");observe("a11","a11r1",2,"OTHER_ERROR");observe("aux","auxr1",2,"OK");observe("missing","missingr1",2,null);
 l.vocabulary("r","vocab",3,R("manifest"));
 const dec={policyRef:R("policy"),priorRef:R("prior"),vocabRef:R("vocab"),supportRefs:[]};let i=0;
 const query=(at,a=0,n=0)=>{const id="q"+i++;capture(id,at,"target",ctx(a,n),"qgroup",dec);return Q(id);};
 return {l,R,Q,observe,query,ctx};
}

function run(){
 const tests=[];const test=(name,f)=>{try{f();tests.push({name,status:"PASS"});}catch(e){tests.push({name,status:"FAIL",error:String(e)});}};
 const reject=f=>{let b=false;try{f();}catch{b=true;}check(b,"expected rejection");};
 const x=Array(9).fill(2),p0=Array(5).fill(.2),plus={x,p0,y:0,support:[{x,y:0,g:"g"}]},minus={x,p0,y:4,support:[{x,y:4,g:"g"}]};
 let ar={},br={},coordinates=0,maxGradError=0,replayed=0;
 test("A T21 paired history loss exposes bypass; E-only and R-only each can satisfy",()=>{
  const z=pairedObjective(fixtureParams("none"),plus,minus,false),e=pairedObjective(fixtureParams("E"),plus,minus,false),r=pairedObjective(fixtureParams("R"),plus,minus,false);
  check(same(z.plus,z.minus)&&z.margin===0&&z.nll>=Math.log(2)&&Math.abs(z.penalty-.4)<1e-12,"bypass bound");
  for(const v of [e,r])check(v.plus[0]>.9&&v.minus[4]>.9&&v.margin>2&&v.penalty===0&&v.nll<Math.log(2),"feasible history-sensitive witness");
  ar.paired={bypass:z,E:e,R:r};
 });
 test("A T21 paired objective reverse derivative vs finite differences",()=>{
  const p=Array.from({length:M.N},(_,i)=>.04*Math.sin((i+1)*.11)+.03*Math.cos((i+1)*.17)),r=pairedObjective(p,plus,minus,true);
  check(r.penalty>0,"active margin");
  let off=0;for(const [name,n] of M.shapes){let j=off;for(let k=off;k<off+n;k++)if(Math.abs(r.grad[k])>Math.abs(r.grad[j]))j=k;const d=1e-5,a=p.slice(),b=p.slice();a[j]+=d;b[j]-=d;const fd=(pairedObjective(a,plus,minus,false).loss-pairedObjective(b,plus,minus,false).loss)/(2*d);const error=Math.abs(fd-r.grad[j]);maxGradError=Math.max(maxGradError,error);check(error<5e-8,name+" derivative "+error);coordinates++;off+=n;}
 });
 test("A paired loss still cannot guarantee escape from jointly zero readout/head",()=>{
  const p=zeroBlock(fixtureParams("E"),"Wy"),z=zeroBlock(p,"Wo"),r=pairedObjective(z,plus,minus,true);
  const a=offset("Wo"),b=offset("Wy"),proj=Math.max(...r.grad.slice(a,a+4096).map(Math.abs)),head=Math.max(...r.grad.slice(b,b+325).map(Math.abs));
  check(proj===0&&r.penalty>0,"joint zero trap");
  ar.jointZero={projectionGradientMax:proj,headGradientMax:head,loss:r.loss,penalty:r.penalty};
 });
 test("A paired objective does not imply R usage; E-only margin can be achieved with R zero",()=>{
  const p=fixtureParams("E"),a=M.vectorForward(p,{...plus,y:null},false);
  check(a.mR.every(v=>v===0)&&a.mE.some(v=>v!==0)&&pairedObjective(p,plus,minus,false).penalty===0,"relation bypass");
 });
 test("A history swap reverses prediction only when memory-sensitive constructed parameters used",()=>{
  const p=fixtureParams("R"),base=M.vectorForward(p,plus,false).p,swapped=M.vectorForward(p,{...plus,support:minus.support},false).p;
  check(base[0]>.9&&swapped[4]>.9,"swap");
  const q=zeroBlock(p,"Wo");check(same(M.vectorForward(q,plus,false).p,M.vectorForward(q,{...plus,support:minus.support},false).p),"bypass swap");
 });
 test("B finite grammar relation admission, correction retirement and reactivation; exact schedule replay",()=>{
  const {l,R,observe}=fixture(),v=R("vocab"),bank=new StructureBank(l,v),states=[];
  const step=()=>{const s=bank.advance(l.size);states.push(s);return s;};
  const a=step();check(same(a.active,["auth","network"])&&a.events.length===0&&a.weights.every(r=>Math.abs(r.weight-.5)<1e-12),"initial ambiguity");
  observe("a01","a01r1",4,"OK");const b=step();
  check(!b.active.includes("and"),"candidate should not beat best single after one discriminating condition");
  observe("a10","a10r1",5,"OK");const c=step();check(c.active.includes("and")&&c.events.some(e=>e.op==="ADD"&&e.id==="and"),"new relation");
  l.correct("s","a01","a01r1","a01r2",6,{status:"OTHER_ERROR"},"record correction");const d=step();
  check(d.events.some(e=>e.op==="RETIRE"&&e.id==="and"),"retirement");
  l.correct("s","a01","a01r2","a01r3",7,{status:"OK"},"restored recording");const e=step();
  check(e.events.some(e=>e.op==="REACTIVATE"&&e.id==="and"),"reactivation");
  l.retract("s","a10","a10r1",8,"withdrawn");const f=step();
  check(!f.active.includes("and"),"withdrawal should favor simpler rule");
  const full=replayStructure(l,v,bank.schedule);
  for(let j=0;j<states.length;j++){check(same(states[j],full[j])&&same(states[j],bank.at(states[j].cutoff)),"ordered replay");replayed++;}
  check(c.scored.find(h=>h.id==="and").used.includes(key("s","a00r1"))&&c.scored.find(h=>h.id==="and").used.includes(key("s","a11r1")),"old evidence reevaluation");
  check(d.scored.every(h=>!h.used.includes(key("s","a01r1"))),"superseded revision");
  check(!f.scored.some(h=>h.used.includes(key("s","a10r1"))),"retracted revision");
  check(l.snapshot().archive.some(r=>r.revision===key("s","a10r1")),"lost archive");
  reject(()=>bank.advance(a.cutoff));reject(()=>bank.at(0));
  br.timeline=states.map(s=>({cutoff:s.cutoff,time:s.time,active:s.active,events:s.events,weights:s.weights,knownMass:s.knownMass}));
 });
 test("B no query/held-out label input and no discovery with unknown conditions",()=>{
  const {l,R,query}=fixture(),v=R("vocab"),bank=new StructureBank(l,v),a=bank.advance(l.size);
  const q=query(4);l.observe("s",q.id,"heldout",4,{observedAt:4,validFrom:0,validTo:null,status:"OTHER_ERROR"});
  const b=bank.advance(l.size);check(same(a.active,b.active)&&same(a.scored,b.scored)&&b.events.length===0,"heldout leak");
  check(!b.scored.some(h=>h.used.includes(key("s","missingr1"))||h.used.includes(key("s","auxr1"))),"unknown or scope leak");
 });
 test("B committed clock, not archive max, controls expiry after retraction",()=>{
  const {l,R,observe}=fixture(),v=R("vocab");
  observe("expiry","ex1",4,"OK",6);observe("extra","extra1",4,"OK");
  const b=new StructureBank(l,v),a=b.advance(l.size);check(a.scored[0].used.includes(key("s","ex1")),"expiry before");
  l.retract("s","extra","extra1",7,"withdrawal");const c=b.advance(l.size);
  check(c.time===7&&!c.scored[0].used.includes(key("s","ex1")),"committed clock lost");
  check(Math.max(...l.snapshot().archive.map(r=>r.availableAt??0))<7,"fixture needs retract-only time");
 });
 test("B finite grammar does not infer a new variable; zero evidence and identical rules remain ambiguous",()=>{
  const empty={groups:[],cutoff:1,time:0},s=transition(initial(),empty);
  check(s.active.length===2&&s.events.length===0&&s.weights.every(r=>r.weight===.5),"empty");
  const v={groups:[["g",[{revision:"a",a:0,n:0,y:0},{revision:"b",a:1,n:1,y:4}]]],cutoff:2,time:0},t=transition(s,v);
  check(t.active.length===2&&t.events.length===0&&t.weights.every(r=>Math.abs(r.weight-.5)<1e-12),"observational equivalence");
 });
 test("B explicit numerical decision margin excludes exact and near threshold ties",()=>{
  check(!exceeds(ENTER,0,ENTER)&&!exceeds(ENTER+1e-14,0,ENTER)&&exceeds(ENTER+1e-8,0,ENTER),"enter boundary");
  check(!exceeds(EXIT,0,EXIT)&&!exceeds(EXIT+1e-14,0,EXIT)&&exceeds(EXIT+1e-8,0,EXIT),"exit boundary");
 });
 test("B group-average scores resist homogeneous repeated attempts but not arbitrary correlated groups",()=>{
  const row={revision:"r",a:0,n:1,y:0},a=assess({groups:[["g",[row]]]}),b=assess({groups:[["g",[row,{...row,revision:"r2"}]]]}),c=assess({groups:[["g",[row]],["h",[{...row,revision:"r2"}]]]});
  check(maxdiff(a.scored.map(h=>h.score),b.scored.map(h=>h.score))<1e-12,"retry");
  check(maxdiff(a.scored.map(h=>h.score),c.scored.map(h=>h.score))>0,"independence not established");
 });
 return {passed:tests.filter(t=>t.status==="PASS").length,failed:tests.filter(t=>t.status==="FAIL").length,tests,trackA:ar,trackB:br,finiteDifferenceCoordinates:coordinates,maxGradientError:maxGradError,orderedReplayComparisons:replayed,scope:"M3 fixed mathematical fixtures. Paired objective and constructed feasible/bypass parameters, finite grammar structure proposal and ordered evidence replay. No fitting, causal inference, unknown variable discovery, held-out efficacy or M4."};
}
export {pairedObjective,StructureBank,replayStructure,rowsAt,predicts,transition,initial,run};
if(process.argv[1]&&import.meta.url===pathToFileURL(process.argv[1]).href){const result=run();console.log(JSON.stringify(result,null,2));if(result.failed)process.exitCode=1;}
