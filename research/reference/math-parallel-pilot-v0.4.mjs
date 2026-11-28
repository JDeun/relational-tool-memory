// M3 parallel pilot 004. Constructed mathematical witnesses, not a fitted benchmark.
import {pathToFileURL} from "node:url";
import * as E from './evidence-contract-v0.2.mjs';
import * as O from './outcome-transfer-v0.1.mjs';
import * as A from './math-admission-v0.2.mjs';
import * as M from './math-backward-v0.2.mjs';
import * as B from './math-parallel-pilot-v0.2.mjs';
import * as P from './math-parallel-pilot-v0.3.mjs';
function check(v,m){if(!v)throw Error(m);}

function copy(x){return JSON.parse(E.canonical(x));}

function same(a,b){return E.canonical(a)===E.canonical(b);}

function diff(a,b){check(a.length===b.length,"length");return a.reduce((z,x,i)=>Math.max(z,Math.abs(x-b[i])),0);}

function blockOffset(name){let o=0;for(const [k,n] of M.shapes){if(k===name)return o;o+=n;}throw Error("block "+name);}

function pairedHistories(){
 const x=Array(9).fill(2),p0=Array(5).fill(.2),good=[],bad=[];
 // Same four known feature tuples, group IDs and outcome marginals; only association differs.
 for(let a=0;a<2;a++)for(let b=0;b<2;b++){
  const f=x.slice();f[0]+=a;f[1]+=b;const g="g"+a+b;
  good.push({x:f,y:a===b?0:4,g});bad.push({x:f,y:a===b?4:0,g});
 }
 return [{x,y:0,p0,support:good},{x,y:4,p0,support:bad}];
}

function constructed(mode){
 const p=Array(M.N).fill(0),emb=blockOffset("emb"),wo=blockOffset("Wo"),wy=blockOffset("Wy"),wr=blockOffset("Wr"),wu=blockOffset("Wu");
 for(let j=0;j<2;j++){p[emb+j*4*8+2*8]=-1;p[emb+j*4*8+3*8]=1;}
 p[wy]=5;p[wy+4*64]=-5;
 if(mode==="R"){p[wr+8]=5;p[wr+12]=-5;p[wo+32]=5;}
 if(mode==="richE"){
  // u_6 = tanh(e_0+e_1+2 * success + bias).
  p[wu]=2;p[wu+8]=2;p[wu+81]=2;p[wu+26*87]=.4;
  // Center the two analytically known latent summaries, so E-only can separate targets.
  const a=4*Math.tanh(1);
  const meanPlus=(Math.tanh(-a+2.4)+Math.tanh(a+2.4)+2*Math.tanh(.4))/4.25;
  const meanMinus=(Math.tanh(-a+.4)+Math.tanh(a+.4)+2*Math.tanh(2.4))/4.25;
  p[wo+6]=-2;const bias=5*(meanPlus+meanMinus)/2;
  p[wy+5*64]=bias;p[wy+5*64+4]=-bias;
 }
 if(mode==="flatE"){p[wo]=2;p[wo+4]=-2;}
 return p;
}

function ablateR(p){const q=p.slice(),o=blockOffset("Wo");for(let i=0;i<64;i++)q.fill(0,o+i*64+32,o+(i+1)*64);return q;}

function contrast(p,pair){
 const f=pair.map(q=>M.vectorForward(p,q,false)),margin=Math.log(f[0].p[0]/f[0].p[4])-Math.log(f[1].p[0]/f[1].p[4]);
 return {f,margin,nll:(f[0].loss+f[1].loss)/2};
}

function projections(ledger,vref,schedule){
 check(Array.isArray(schedule)&&schedule.length>0&&schedule.length<=256&&schedule.every((c,i)=>Number.isSafeInteger(c)&&c>0&&(i===0||c>schedule[i-1])),"schedule");
 const current=B.rowsAt(ledger,schedule.at(-1),vref);
 const allowed=new Set(current.groups.flatMap(([,rows])=>rows.map(r=>r.revision)));
 let removed=0;
 const views=schedule.map(c=>{
  const original=B.rowsAt(ledger,c,vref),groups=[];
  for(const [g,rows] of original.groups){const keep=rows.filter(r=>allowed.has(r.revision));removed+=rows.length-keep.length;if(keep.length)groups.push([g,keep]);}
  return {...original,groups};
 });
 return {views,removed,dependencies:[...new Set(views.flatMap(v=>v.groups.flatMap(([,rs])=>rs.map(r=>r.revision))))].sort()};
}

function fullProjected(views){let s=B.initial();return views.map(v=>s=B.transition(s,v));}

class RepairBank {
 #ledger;#vref;#schedule=[];#views=[];#states=[];#publications=[];
 constructor(ledger,vref){check(ledger instanceof A.MathLedger,"ledger");this.#ledger=ledger;this.#vref=copy(vref);}
 advance(){
  const c=this.#ledger.size;check(this.#schedule.length<256&&c>(this.#schedule.at(-1)??0),"new prefix required");
  const schedule=this.#schedule.concat(c),{views,removed,dependencies}=projections(this.#ledger,this.#vref,schedule);
  let reuse=0;while(reuse<this.#views.length&&same(this.#views[reuse],views[reuse]))reuse++;
  const states=this.#states.slice(0,reuse);let last=states.at(-1)??B.initial();
  for(let j=reuse;j<views.length;j++){last=B.transition(last,views[j]);states.push(last);}
  const oracle=fullProjected(views);check(same(states,oracle),"projected replay mismatch");
  const publication={cutoff:c,schedule,state:states.at(-1),dependencies,reusedPrefix:reuse,recomputed:views.length-reuse,removedOccurrences:removed,projectionIdentity:E.canonical(views),policy:"current-revision-projected-history-v1"};
  this.#schedule=schedule;this.#views=views;this.#states=states;this.#publications.push(copy(publication));
  return copy(publication);
 }
 at(c){const a=this.#publications.find(x=>x.cutoff===c);check(a,"no publication");return copy(a);}
 read(ref){
  const v=this.#ledger.view(ref),publication=this.at(v.cutoff-1),s=this.#ledger.snapshot(v.cutoff),q=s.archive.find(r=>r.revision===v.queryRevision&&r.registryKind==="capture");
  check(q&&v.vocabRevision===E.canonical([this.#vref.namespace,this.#vref.id]),"vocabulary/query");
  const current=B.rowsAt(this.#ledger,v.cutoff,this.#vref),before=B.rowsAt(this.#ledger,publication.cutoff,this.#vref),eligible=new Map(v.provenance.map((r,i)=>[r.revision,v.rows[i]])),reasons=[];
  if(!same(before.groups,current.groups))reasons.push("stale_validity");
  if(publication.dependencies.some(id=>!eligible.has(id)))reasons.push("inadmissible_structure_lineage");
  const keys=[...O.DKEY,...O.XKEY],byID=new Map(current.groups.flatMap(([,rs])=>rs.map(r=>[r.revision,r])));
  if(publication.dependencies.some(id=>{const r=byID.get(id),x=eligible.get(id)?.x;return r&&r.a!==null&&r.n!==null&&x&&[keys.indexOf("auth"),keys.indexOf("network")].some(j=>x[j]<2);}))reasons.push("inadmissible_predicate_encoding");
  const a=q.data.raw.auth==="valid"?0:q.data.raw.auth==="invalid"?1:null,n=q.data.raw.network==="online"?0:q.data.raw.network==="offline"?1:null;
  if(!v.ready||a===null||n===null)reasons.push("query_missing_or_oov");
  if(reasons.length)return {p:v.p0,structurallyAdmissible:false,reasons,cutoff:v.cutoff,structureCutoff:publication.cutoff};
  return {...P.mixture(publication.state.weights,a,n),structurallyAdmissible:true,reasons:[],cutoff:v.cutoff,structureCutoff:publication.cutoff};
 }
}

function run(){
 const tests=[];const test=(name,f)=>{try{f();tests.push({name,status:"PASS"});}catch(e){tests.push({name,status:"FAIL",error:String(e.stack??e)});}};
 const reject=f=>{let b=false;try{f();}catch(e){b=true;}check(b,"expected rejection");};
 const pair=pairedHistories();let ar={},br={},replayChecks=0,fullReadChecks=0;
 test("A identical E summary and feature/outcome marginals do not imply identical R summary",()=>{
  const p=constructed("R"),a=contrast(p,pair),b=contrast(ablateR(p),pair);
  check(same(a.f[0].mE,a.f[1].mE)&&same(a.f[0].masses,a.f[1].masses),"E or mass differs");
  check(diff(a.f[0].mR,a.f[1].mR)>1e-6&&a.margin>0&&b.margin===0&&same(b.f[0].p,b.f[1].p),"conditional relation signal");
  ar.relation={EmaxDiff:diff(a.f[0].mE,a.f[1].mE),RmaxDiff:diff(a.f[0].mR,a.f[1].mR),Rmargin:a.margin,RablatedMargin:b.margin,Rp:a.f.map(f=>f.p),RablatedP:b.f.map(f=>f.p)};
 });
 test("A the same histories can be distinguished by a richer E-only value encoder",()=>{
  const r=contrast(constructed("richE"),pair),fixed=contrast(constructed("flatE"),pair);
  check(diff(r.f[0].mE,r.f[1].mE)>1e-6&&r.margin>1e-6&&r.f[0].p[0]>r.f[0].p[4]&&r.f[1].p[4]>r.f[1].p[0]&&fixed.margin===0,"E can encode interactions");
  ar.richE={EmaxDiff:diff(r.f[0].mE,r.f[1].mE),margin:r.margin,p:r.f.map(f=>f.p)};
 });
 test("A relation-specific ablation is an intervention not an architecture superiority claim",()=>{
  const p=constructed("R"),a=contrast(p,pair),b=contrast(ablateR(p),pair);
  check(a.nll<b.nll&&same(a.f[0].mE,b.f[0].mE)&&same(a.f[1].mR,b.f[1].mR),"same representations");
  ar.ablation={fullNLL:a.nll,ablatedNLL:b.nll,gain:b.nll-a.nll};
 });
 test("B repaired history after correction preserves old publication and matches full projected replay",()=>{
  const {l,R,obs,q}=P.fixture(),v=R("vocab"),bank=new RepairBank(l,v),states=[];
  const step=()=>{const a=bank.advance();states.push(a);const pr=projections(l,v,a.schedule);check(same(a.state,fullProjected(pr.views).at(-1)),"fresh oracle");replayChecks++;return a;};
  const a=step();obs("a01","a01r1",4,"OK");const b=step();obs("a10","a10r1",5,"OK");const c=step();
  check(c.state.active.includes("and")&&b.reusedPrefix===1&&c.reusedPrefix===2,"ordinary prefix reuse");
  const oldRef=q("q0",5,0,1),old=bank.read(oldRef);check(old.structurallyAdmissible&&Math.abs(old.p[0]-.725)<1e-12,"old mixture");
  l.correct("s","a01","a01r1","a01r2",6,{status:"OTHER_ERROR"},"record correction");
  const d=step(),r=q("q1",6,0,1),fresh=bank.read(r),strict=P.evaluateB(l,r,v,d.schedule,{minKnown:1,maxMissing:.4,maxJS:1});
  check(d.reusedPrefix===1&&d.recomputed===3&&d.removedOccurrences===2,"affected suffix boundary");
  check(!d.dependencies.includes(E.canonical(["s","a01r1"]))&&d.dependencies.includes(E.canonical(["s","a01r2"])),"revision dependencies");
  check(!d.state.active.includes("and")&&fresh.structurallyAdmissible&&!strict.ready&&strict.reasons.includes("inadmissible_structure_lineage"),"repair vs strict");
  check(same(old,bank.read(oldRef))&&same(c,bank.at(c.cutoff)),"old publication changed");
  br.correction={timeline:states.map(z=>({cutoff:z.cutoff,active:z.state.active,reusedPrefix:z.reusedPrefix,recomputed:z.recomputed,removedOccurrences:z.removedOccurrences})),oldP:old.p,repairedP:fresh.p,strictReasons:strict.reasons};fullReadChecks+=2;
  l.retract("s","a10","a10r1",7,"withdrawal");const e=step();check(!e.dependencies.includes(E.canonical(["s","a10r1"]))&&e.removedOccurrences>0,"retraction");check(l.snapshot().archive.some(r=>r.revision===E.canonical(["s","a10r1"])),"archive lost");
  const last=q("q2",7,0,1);check(bank.read(last).structurallyAdmissible,"withdrawal read");fullReadChecks++;
 });
 test("B repaired history is not retroactive replacement and recomputes group denominators",()=>{
  const {l,R,obs}=P.fixture(),v=R("vocab"),bank=new RepairBank(l,v);bank.advance();
  obs("a01","a01r1",4,"OK");const a=bank.advance();
  l.correct("s","a01","a01r1","a01r2",5,{group:"g00"},"group correction");const b=bank.advance(),p=projections(l,v,b.schedule);
  check(p.views[1].groups.every(([,rs])=>rs.every(r=>r.revision!==E.canonical(["s","a01r1"])&&r.revision!==E.canonical(["s","a01r2"]))),"replacement backdated");
  const g=p.views.at(-1).groups.find(([k])=>k===E.canonical(["s","g00"]));check(g&&g[1].length===2,"current group move");
  check(b.reusedPrefix===1&&same(a,bank.at(a.cutoff)),"prefix affected");replayChecks+=3;
 });
 test("B current query exclusion and expiration still fail closed",()=>{
  const {l,R,q,obs}=P.fixture(),bank=new RepairBank(l,R("vocab"));bank.advance();
  const r=q("q0",4,0,0,"g00"),a=bank.read(r);check(!a.structurallyAdmissible&&a.reasons.includes("inadmissible_structure_lineage"),"same group");
  obs("expiry","xr1",4,"OK",5);bank.advance();const t=q("q1",5,0,0),b=bank.read(t);check(!b.structurallyAdmissible&&b.reasons.includes("stale_validity"),"expiry");
  bank.advance();const z=q("q2",5,0,0),c=bank.read(z);check(c.structurallyAdmissible,"repaired expired lineage");
  br.expiry={before:b.reasons,afterStructurallyAdmissible:c.structurallyAdmissible};fullReadChecks+=3;
 });
 test("B read requires actual stored pre-capture publication and returned copies are immutable",()=>{
  const {l,R,q}=P.fixture(),bank=new RepairBank(l,R("vocab")),a=bank.advance();
  const r=q("q0",4,0,0);const x=bank.read(r);a.state.active.length=0;a.dependencies.length=0;
  check(same(x,bank.read(r)),"copy mutation");
  const z=q("q1",4,0,0);reject(()=>bank.read(z));reject(()=>bank.at(0));
 });
 test("B projection policy may differ from original ordered history even under same final evidence",()=>{
  const {l,R,obs}=P.fixture(),v=R("vocab"),bank=new RepairBank(l,v);bank.advance();obs("a01","a01r1",4,"OK");bank.advance();obs("a10","a10r1",5,"OK");const c=bank.advance();
  l.correct("s","a01","a01r1","a01r2",6,{status:"OTHER_ERROR"},"correct");const d=bank.advance();
  const original=B.replayStructure(l,v,d.schedule);
  check(!same(original,fullProjected(projections(l,v,d.schedule).views)),"different history policy");
  check(c.state.active.includes("and")&&same(c,bank.at(c.cutoff)),"historical publication");
  br.policy={originalFinalActive:original.at(-1).active,projectedFinalActive:d.state.active,pathsEqual:false};
 });
 return {passed:tests.filter(t=>t.status==="PASS").length,failed:tests.filter(t=>t.status==="FAIL").length,tests,trackA:ar,trackB:br,projectedReplayComparisons:replayChecks,readBoundaryCases:fullReadChecks,scope:"M3 constructed relation-vs-episode counterexamples and query-independent projected ordered structure replay. No fitting, accuracy comparison, causal discovery, statistical calibration or production cache."};
}
export {RepairBank,projections,run};
if(process.argv[1]&&import.meta.url===pathToFileURL(process.argv[1]).href){const r=run();console.log(JSON.stringify(r,null,2));if(r.failed)process.exitCode=1;}
