// M3 parallel pilot 008: dynamic latent structure witness.
import {pathToFileURL} from "node:url";
import * as E from './evidence-contract-v0.2.mjs';
import * as M from './math-backward-v0.2.mjs';
import * as B from './math-parallel-pilot-v0.6.mjs';
import * as W from './math-parallel-pilot-v0.7.mjs';
const C=M.C,MAX=36,MIN_MASS=.1,JOIN=.02,SPLIT=.08,MERGE=.005,EPS=1e-12;
function check(v,m){if(!v)throw Error(m);}

function same(a,b){return E.canonical(a)===E.canonical(b);}

function copy(x){return JSON.parse(E.canonical(x));}

function cmp(a,b){return a<b?-1:a>b?1:0;}

function sum(a){return a.reduce((s,v)=>s+v,0);}

function vec(n){return Array.from(n.v);}

function diff(a,b){check(a.length===b.length,"shape");return a.reduce((m,x,i)=>Math.max(m,Math.abs(x-b[i])),0);}

function dist(a,b){check(a.length===b.length,"distance shape");return sum(a.map((v,i)=>(v-b[i])**2))/a.length;}

function key(r){return E.canonical([r.namespace,r.id]);}

function theta(){const p=Array.from({length:M.N},(_,i)=>.08*Math.sin((i+1)*.073)+.03*Math.cos((i+1)*.017));let off=0;for(const [n,s] of M.shapes){if(n==="emb"){for(let j=0;j<C.J;j++)for(let k=0;k<C.d;k++){p[off+j*4*C.d+2*C.d+k]=-1.1;p[off+j*4*C.d+3*C.d+k]=1.1;}}off+=s;}return p;}

function blockOffset(name){let a=0;for(const [n,s] of M.shapes){if(n===name)return a;a+=s;}throw Error(name);}

function embedding(T,P,x){const f=M.feature(T,P,x),s=f.e.reduce((a,b)=>T.plus(a,b),T.zero(C.d));return T.scale(s,T.c(1/C.J));}

function observations(p,rows){
 const b=W.budgetRows(rows),T=new M.VectorTape(),P=B.weights(T,p);
 const z=b.rows.filter(r=>r.w>0&&r.x.every(v=>v>=2)).map(r=>({id:r.revision,w:r.w,z:vec(embedding(T,P,r.x)),cluster:r.cluster})).sort((a,b)=>cmp(a.id,b.id));
 return {rows:b.rows,z,mass:b.mass};
}

function centroid(z,ids){const map=new Map(z.map(r=>[r.id,r])),rs=ids.map(id=>{const r=map.get(id);check(r,"member");return r;}),mass=sum(rs.map(r=>r.w));
 check(mass>0,"positive center mass");return {mass,center:Array.from({length:C.d},(_,j)=>sum(rs.map(r=>r.w*r.z[j]))/mass)};}

function materialize(z,slots){return slots.map(s=>({...s,...centroid(z,s.members)}));}

function sse(z,slot){const map=new Map(z.map(r=>[r.id,r]));return sum(slot.members.map(id=>map.get(id).w*dist(map.get(id).z,slot.center)));}

function farPair(z,ids){const map=new Map(z.map(r=>[r.id,r]));let best=null;
 for(let i=0;i<ids.length;i++)for(let j=i+1;j<ids.length;j++){const d=dist(map.get(ids[i]).z,map.get(ids[j]).z);if(!best||d>best.d+EPS)best={a:ids[i],b:ids[j],d};}return best;}

function divideMembers(z,slot,pair){const map=new Map(z.map(r=>[r.id,r])),a=[],b=[];for(const id of slot.members){const x=map.get(id).z;if(dist(x,map.get(pair.a).z)<=dist(x,map.get(pair.b).z))a.push(id);else b.push(id);}return [a,b];}

function evolve(previous,z,{cap=MAX,join=JOIN,split=SPLIT,merge=MERGE,minMass=MIN_MASS}={}){
 check(Number.isInteger(cap)&&cap>=1&&cap<=MAX&&[join,split,merge,minMass].every(v=>Number.isFinite(v)&&v>=0)&&merge<join&&join<split,"config");
 check(previous&&Number.isSafeInteger(previous.next)&&previous.next>=1&&Array.isArray(previous.slots)&&previous.slots.length<=cap,"previous");
 const previousIDs=previous.slots.map(s=>s.id);
 check(new Set(previousIDs).size===previousIDs.length&&previous.slots.every(s=>Number.isSafeInteger(s.id)&&s.id>0&&s.id<previous.next&&Array.isArray(s.members)&&s.members.length>0&&s.members.every(id=>typeof id==="string"&&id.length>0)),"slot identity");
 const oldMembers=previous.slots.flatMap(s=>s.members);check(new Set(oldMembers).size===oldMembers.length,"duplicate previous membership");
 const ids=new Set(z.map(r=>r.id));check(ids.size===z.length&&z.every(r=>typeof r.id==="string"&&r.id.length>0&&r.w>0&&r.w<=1&&r.z.length===C.d&&r.z.every(v=>Number.isFinite(v)&&Math.abs(v)<=1+EPS)),"latent rows");
 let next=previous.next,slots=[],events=[];
 const make=(members,parents,op)=>{check(next<Number.MAX_SAFE_INTEGER,"id overflow");const id=next++;events.push({op,id,parents,members:members.slice()});return {id,members:members.slice().sort(cmp)};};
 for(const s of previous.slots){const members=s.members.filter(id=>ids.has(id));if(members.length)slots.push({id:s.id,members});else events.push({op:"RETIRE",id:s.id,parents:[],members:[]});}
 const assigned=new Set(slots.flatMap(s=>s.members));check(assigned.size===sum(slots.map(s=>s.members.length)),"duplicate ownership");
 let refused=0;
 // New revisions are new evidence tokens; old revision never copied to new cutoff.
 for(const r of z){if(assigned.has(r.id))continue;
  const ss=materialize(z,slots).map(s=>({id:s.id,d:dist(r.z,s.center)})).sort((a,b)=>a.d-b.d||a.id-b.id),best=ss[0];
  if((!best||best.d>join+EPS)&&slots.length<cap){slots.push(make([r.id],[],"BIRTH"));}
  else if(best){slots.find(s=>s.id===best.id).members.push(r.id);if(best.d>join+EPS)refused++;}
  else throw Error("no owner");
 }
 slots=slots.map(s=>({...s,members:s.members.slice().sort(cmp)}));
 // At most one split per transition; new IDs, not new parameters.
 if(slots.length<cap){
  const candidates=materialize(z,slots).map(s=>({s,pair:farPair(z,s.members)})).filter(v=>v.pair&&v.pair.d>split+EPS).sort((a,b)=>b.pair.d-a.pair.d||a.s.id-b.s.id);
  for(const {s,pair} of candidates){
   const [a,b]=divideMembers(z,s,pair);if(!a.length||!b.length)continue;
   const ca=centroid(z,a),cb=centroid(z,b);if(Math.min(ca.mass,cb.mass)<minMass-EPS)continue;
   const before=sse(z,s),after=sse(z,{members:a,...ca})+sse(z,{members:b,...cb});
   if(!(after<before-EPS))continue;
   slots=slots.filter(x=>x.id!==s.id);slots.push(make(a,[s.id],"SPLIT"),make(b,[s.id],"SPLIT"));break;
  }
 }
 // At most one merge per transition. Penalized distortion criterion with fixed threshold.
 const ss=materialize(z,slots);let pair=null;
 for(let i=0;i<ss.length;i++)for(let j=i+1;j<ss.length;j++){
  const a=ss[i],b=ss[j],d=dist(a.center,b.center);
  if(d<=merge-EPS&&(!pair||d<pair.d-EPS||Math.abs(d-pair.d)<=EPS&&(a.id<pair.a.id||a.id===pair.a.id&&b.id<pair.b.id)))pair={a,b,d};
 }
 if(pair){const {a,b}=pair,mem=[...a.members,...b.members].sort(cmp);slots=slots.filter(s=>s.id!==a.id&&s.id!==b.id);slots.push(make(mem,[a.id,b.id],"MERGE"));}
 slots=slots.sort((a,b)=>a.id-b.id);
 const all=slots.flatMap(s=>s.members).sort(cmp);check(same(all,[...ids].sort(cmp))&&slots.length<=cap,"partition conservation");
 return {next,slots,events,refused,centers:materialize(z,slots)};
}

function initial(){return {next:1,slots:[]};}

function replay(p,history,cfg){let state=initial();return history.map(rows=>{const z=observations(p,rows).z;state=evolve(state,z,cfg);return state;});}

function dynamicWrite(T,P,rows,structure){
 const b=W.budgetRows(rows),fs=W.encode(T,P,b.rows),by=new Map(b.rows.map((r,i)=>[r.revision,{r,e:fs[i]}])),centers=[];
 const active=structure.slots,memberIDs=active.flatMap(s=>s.members),eligible=b.rows.filter(r=>r.w>0&&r.x.every(x=>x>=2)).map(r=>r.revision).sort(cmp);
 check(active.length<=MAX&&new Set(memberIDs).size===memberIDs.length&&same(memberIDs.slice().sort(cmp),eligible),"structure coverage");
 // All 36 parameter positions remain allocated; active slots use shared projection and shared first scale.
 // No index-dependent learned parameter identity for a born slot. The unused legacy bank is not counted as active.
 const gamma=T.plus(T.c(1),T.sigmoid(T.slice(P.scale,0,1))),shared=T.tanh(T.slice(P.slot,0,C.d));
 const K=[];
 for(const s of active){let a=T.zero(C.d),mass=0;for(const id of s.members){const {r}=by.get(id);a=T.plus(a,T.scale(embedding(T,P,r.x),T.c(r.w)));mass+=r.w;}
  check(mass>0,"zero slot");
  const c=T.tanh(T.plus(T.divide(a,T.c(mass)),shared)),k=T.tanh(T.affine(P.Wc,c,C.M));
  centers.push({c,k,gamma});
  let S=T.zero(C.M),n=T.c(0);
  // Membership ownership is disjoint; each evidence row has at most one latent relation contribution.
  for(const id of s.members){const {r,e}=by.get(id),d=T.minus(e.k,k),d2=T.scale(T.dot(d,d),T.c(1/C.M)),w=T.scale(T.exp(T.scale(T.had(gamma,d2),T.c(-1))),T.c(r.w));S=T.plus(S,T.scale(e.u,w));n=T.plus(n,w);}
  K.push({S,n});
 }
 const n=sum(K.map(s=>s.n.v[0]));check(n<=b.mass+EPS&&K.every(s=>s.S.v.every(v=>Math.abs(v)<=s.n.v[0]+EPS)),"conserved mass");
 // Existing fixed-width reader: inactive slots are mathematically masked with zero mass.
 const pad=MAX-active.length;
 for(let i=0;i<pad;i++){centers.push({c:T.zero(C.d),k:T.zero(C.M),gamma});K.push({S:T.zero(C.M),n:T.c(0)});}
 return {fs,centers,K,mass:n};
}
function relationGraph(p,q,rows,structure,needGrad=true,tape,{activeOnly=false}={}){
 const G=W.graphSetup(p,q,tape,{prototypeBank:!activeOnly}),{fs,centers,K,mass:n}=dynamicWrite(G.T,G.W,rows,structure);
 // Padding is serializable zero state, not evidence. Membership fixes the read count even on a planning tape.
 G.slots=centers;const out=W.finish(G,fs,K,q,needGrad,activeOnly?structure.slots.length:C.P);
 return {...out,active:structure.slots.length,mass:n,parameterLayout:M.N,activeParameterCount:M.N-(C.P-1)*(C.d+1)};
}

function serializeWrite(p,rows,state){
 const T=new M.VectorTape(),P=B.weights(T,p),w=dynamicWrite(T,P,rows,state);
 return {fs:w.fs.map(e=>({k:vec(e.k),u:vec(e.u),w:e.w})),slots:w.centers.map(r=>({c:vec(r.c),k:vec(r.k),gamma:r.gamma.v[0]})),K:w.K.map(r=>({S:vec(r.S),n:r.n.v[0]})),mass:w.mass};
}
function readStored(p,q,w){
 const G=W.graphSetup(p,q),T=G.T;
 G.slots=w.slots.map(r=>({c:T.c(r.c),k:T.c(r.k),gamma:T.c(r.gamma)}));
 const fs=w.fs.map(e=>({k:T.c(e.k),u:T.c(e.u),w:e.w})),K=w.K.map(r=>({S:T.c(r.S),n:T.c(r.n)}));
 return W.finish(G,fs,K,{...q,y:null},false);
}
function projectedHistory(history){
 check(history.length>0,"empty history");
 const current=new Set(history.at(-1).map(r=>r.revision));
 return history.map(rows=>W.budgetRows(rows.filter(r=>current.has(r.revision))).rows);
}
class DynamicBank{
 #l;#policy;#v;#d;#p;#cfg;#schedule=[];#pub=new Map();#views=[];#states=[];
 constructor(l,policy,v,d,p,cfg={}){
  check(policy instanceof W.FrozenEvidencePolicy&&policy.boundTo(l,v),"bound policy");
  M.validateParams(p);this.#l=l;this.#policy=policy;this.#v=copy(v);this.#d=copy(d);this.#p=p.slice();this.#cfg=copy(cfg);
 }
 publish(){
  const c=this.#l.size;check(c>(this.#schedule.at(-1)??0)&&this.#schedule.length<256,"publication schedule");
  const schedule=this.#schedule.concat(c),history=schedule.map(k=>this.#policy.prepare(k,B.cohort(this.#l,k,this.#v,this.#d).rows).rows),views=projectedHistory(history);
  let reused=0;while(reused<this.#views.length&&same(this.#views[reused],views[reused]))reused++;
  const states=this.#states.slice(0,reused);let state=states.at(-1)??initial();
  for(let j=reused;j<views.length;j++){state=evolve(state,observations(this.#p,views[j]).z,this.#cfg);states.push(state);}
  check(same(states,replay(this.#p,views,this.#cfg)),"full projected replay");
  const rows=views.at(-1),write=serializeWrite(this.#p,rows,state),pub={cutoff:c,rows,state,write,schedule,reused,recomputed:views.length-reused,dependencies:rows.map(r=>r.revision),vocab:B.cohort(this.#l,c,this.#v,this.#d).vocab,policy:this.#policy.identity,parameters:E.canonical(this.#p),cfg:this.#cfg};
  this.#schedule=schedule;this.#views=views;this.#states=states;this.#pub.set(c,copy(pub));return copy(pub);
 }
 at(c){const x=this.#pub.get(c);check(x,"unpublished");return copy(x);}
 read(ref){
  const q=this.#policy.view(ref),a=this.at(q.cutoff-1);
  check(a.policy===this.#policy.identity&&a.vocab===q.vocab,"publication binding");
  // Structure and even weight denominators depend on all rows, not just
  // the members of a selected latent cluster. Do not inherit excluded evidence.
  if(!same(a.rows,q.rows))return {p:q.query.p0,structurallyAdmissible:false,reason:"dynamic_structure_view_mismatch"};
  return {...readStored(this.#p,q.query,a.write),structurallyAdmissible:true,cutoff:q.cutoff,publication:a.cutoff};
 }
}
function synthetic(id,b,{w=1,g=id,y=0,fields=9}={}){
 const x=Array(C.J).fill(2);for(let j=0;j<fields;j++)x[j]=b?3:2;return {revision:id,capture:id,cluster:g,g,x,y,rho:w,importance:1};
}

function run(){
 const tests=[];const test=(name,f)=>{try{f();tests.push({name,status:"PASS"});}catch(e){tests.push({name,status:"FAIL",error:String(e.stack??e)});}};
 const p=theta(),a=synthetic("a",0),b=synthetic("b",1),c=synthetic("c",0,{y:4}),q={x:a.x,y:0,p0:Array(5).fill(.2)};
 const lat=rows=>observations(p,rows).z;
 let metrics={},fd=0,maxFD=0,replays=0,maxReplay=0;
 test("bounded birth from encoded observations and independent future query",()=>{
  const st=evolve(initial(),lat([a,b]));check(st.slots.length===2&&st.events.every(e=>e.op==="BIRTH"),"birth");
  const r=relationGraph(p,q,[a,b],st,false),v=relationGraph(p,{...q,x:b.x},[a,b],st,false);
  check(same(r.state,v.state)&&r.mass<=2+EPS,"persistent write");
  metrics.birth={active:st.slots.length,events:st.events.map(e=>e.op),queryIndependentState:true,mass:r.mass,parameters:r.activeParameterCount};
 });
 test("split overloaded heterogeneous slot, positive distortion reduction and no evidence duplication",()=>{
  const z=lat([a,b]),old={next:2,slots:[{id:1,members:["a","b"]}]},st=evolve(old,z);
  check(st.slots.length===2&&st.events.filter(e=>e.op==="SPLIT").length===2,"split");
  const before=sse(z,materialize(z,old.slots)[0]),after=sum(st.centers.map(s=>sse(z,s)));
  check(after<before-EPS,"distortion");metrics.split={before,after,events:st.events.map(e=>e.op)};
 });
 test("merge redundant slots, retirement removes empty state but not raw records",()=>{
  const z=lat([a,c]),old={next:3,slots:[{id:1,members:["a"]},{id:2,members:["c"]}]},st=evolve(old,z);
  check(st.slots.length===1&&st.events.some(e=>e.op==="MERGE"),"merge");
  const gone=evolve(st,[]);check(gone.slots.length===0&&gone.events.some(e=>e.op==="RETIRE")&&gone.next===st.next,"retire");
  const r=relationGraph(p,q,[],gone,false);check(same(r.h,r.hp)&&r.mass===0,"empty identity");
  metrics.mergeRetire={merge:st.events,retire:gone.events};
 });
 test("capacity saturation is explicit; no infinite slot creation or silent evidence deletion",()=>{
  const z=lat([a,b]),st=evolve(initial(),z,{cap:1});check(st.slots.length===1&&st.refused===1&&st.slots[0].members.length===2,"capacity");
  metrics.capacity={active:st.slots.length,forcedAssignments:st.refused};
 });
 test("discrete structure is fixed during differentiable write/read; selected finite differences",()=>{
  const rows=[a,b,c],st=evolve(initial(),lat(rows)),r=relationGraph(p,q,rows,st,true);let off=0;
  for(const [name,n] of M.shapes){let j=off;for(let k=off;k<off+n;k++)if(Math.abs(r.grad[k])>Math.abs(r.grad[j]))j=k;
   check(Math.abs(r.grad[j])>1e-14,"inactive "+name);const x=p.slice(),y=p.slice(),d=1e-5;x[j]+=d;y[j]-=d;
   const g=(relationGraph(x,q,rows,st,false).loss-relationGraph(y,q,rows,st,false).loss)/(2*d),err=Math.abs(g-r.grad[j]);check(err<5e-8,"gradient "+name);fd++;maxFD=Math.max(maxFD,err);off+=n;}
  const unused=Array.from({length:C.P-1},(_,j)=>r.grad[blockOffset("scale")+j+1]);check(unused.every(x=>x===0),"unused scales");
 });
 test("actual historical ledger correction/retraction: ordered lifecycle and prediction replay",()=>{
  const {l,R,policy,obs,q:query}=W.fixture("uniform"),history=[],states=[],pub=[],base=R("src"),v=R("vocab");
  let state=initial();
  const step=()=>{const raw=B.cohort(l,l.size,v,base),rows=policy.prepare(l.size,raw.rows).rows;history.push(copy(rows));state=evolve(state,lat(rows));states.push(copy(state));pub.push({cutoff:l.size,active:state.slots.length,events:state.events.map(e=>e.op)});return {rows,state:copy(state)};};
  const s0=step(),r0=query("q0",4),v0=policy.view(r0);check(same(v0.rows,s0.rows),"common view");const old=relationGraph(p,v0.query,v0.rows,s0.state,false);
  obs("a01","a01r1",5,"OK");step();l.correct("s","a01","a01r1","a01r2",6,{status:"OTHER_ERROR"},"correct");const s2=step(),r2=query("q1",6),v2=policy.view(r2);
  check(!s2.state.slots.some(s=>s.members.includes(E.canonical(["s","a01r1"])))&&s2.state.slots.some(s=>s.members.includes(E.canonical(["s","a01r2"]))),"revision");
  const fresh=relationGraph(p,v2.query,v2.rows,s2.state,false),fixedA=W.weightedForward(p,v2.query,v2.rows,"A",false);
  l.retract("s","a11","a11r1",7,"withdraw");step();const re=replay(p,history);
  for(let i=0;i<states.length;i++){check(same(states[i],re[i]),"structure replay");replays++;const rr=relationGraph(p,{...q,y:null},history[i],states[i],false),ss=relationGraph(p,{...q,y:null},history[i],re[i],false);maxReplay=Math.max(maxReplay,diff(rr.p,ss.p));}
  check(same(old.p,relationGraph(p,policy.view(r0).query,policy.view(r0).rows,s0.state,false).p),"past changed");
  metrics.history={publications:pub,replayMax:maxReplay,pairedRows:v2.rows.length,A:fixedA.p,B:fresh.p,old:old.p};
 });
 test("same final evidence and same capacity can yield different partitions under different histories",()=>{
  const z=synthetic("z",1),mid=synthetic("mid",1,{fields:4}),cfg={cap:2},final=[a,z,mid];
  const left=replay(p,[[a,z],final],cfg).at(-1),right=replay(p,[[a,mid],final],cfg).at(-1);
  const partition=s=>s.slots.map(r=>r.members.join(",")).sort(cmp);
  check(!same(partition(left),partition(right)),"genuine path dependence");
  const after=replay(p,[[a,z],final,[a,mid]],cfg).at(-1);
  check(after.events.some(e=>e.op==="SPLIT")&&after.slots.length===2,"reachable split after capacity frees");
  metrics.nonEquivalence={sameCap:2,left:partition(left),right:partition(right),reachableSplit:after.events};
 });
 test("merge distortion increment equals weighted centroid identity, not a guarantee of predictive equivalence",()=>{
  const z=[{id:"x",w:.3,z:Array(C.d).fill(.01)},{id:"y",w:.8,z:Array(C.d).fill(.04)}],old={next:3,slots:[{id:1,members:["x"]},{id:2,members:["y"]}]};
  const st=evolve(old,z),inc=sum(st.centers.map(s=>sse(z,s))),expected=.3*.8/1.1*.03**2;
  check(st.slots.length===1&&Math.abs(inc-expected)<1e-12&&inc>0,"merge identity");
  metrics.mergeDistortion={observed:inc,expected};
 });
 test("dynamic neural tensor publication and projection repair remove stale row influence without backdating",()=>{
  const {l,R,policy,obs,q:query}=W.fixture("uniform"),bank=new DynamicBank(l,policy,R("vocab"),R("src"),p);
  const s0=bank.publish(),r0=query("q0",4),old=bank.read(r0);check(old.structurallyAdmissible,"old read");
  obs("a01","a01r1",5,"OK");const s1=bank.publish();const r1=query("q1",5),a1=bank.read(r1);
  check(a1.structurallyAdmissible&&s1.reused===1,"unchanged prefix");
  l.correct("s","a01","a01r1","a01r2",6,{status:"OTHER_ERROR"},"correct");const s2=bank.publish(),r2=query("q2",6),a2=bank.read(r2);
  check(a2.structurallyAdmissible&&s2.reused===1&&s2.recomputed===2&&!s2.dependencies.includes(E.canonical(["s","a01r1"])),"revision projection");
  const direct=relationGraph(p,policy.view(r2).query,policy.view(r2).rows,s2.state,false);check(same(a2.p,direct.p)&&same(a2.state,direct.state),"stored read vs full");
  l.retract("s","a11","a11r1",7,"withdraw");const s3=bank.publish(),r3=query("q3",7);check(bank.read(r3).structurallyAdmissible&&s3.reused===0,"retirement repair");
  check(same(bank.read(r0),old)&&same(bank.at(s0.cutoff),s0),"old publication");
  const corrected=E.canonical(["s","a01r2"]),ph=projectedHistory([s0.rows,s1.rows,s2.rows]);
  check(!ph[1].some(r=>r.revision===corrected)&&!ph[1].some(r=>r.revision===E.canonical(["s","a01r1"])),"no backdating");
  metrics.projected={publications:[s0,s1,s2,s3].map(s=>({cutoff:s.cutoff,active:s.state.slots.length,reused:s.reused,recomputed:s.recomputed,dependencies:s.dependencies})),storedVsDirect:diff(a2.p,direct.p),pastUnchanged:true};
 });
 test("dynamic state rejects excluded cluster or missing prequery publication; unknown coordinates remain episodic only",()=>{
  const {l,R,policy,q:query}=W.fixture("uniform"),bank=new DynamicBank(l,policy,R("vocab"),R("src"),p);bank.publish();
  const r=query("q6",4),out=bank.read(r);check(!out.structurallyAdmissible&&out.reason==="dynamic_structure_view_mismatch","excluded cluster");
  const missing={...a,revision:"missing",capture:"missing",x:a.x.map((x,j)=>j===0?0:x),y:null},rows=[a,missing],st=evolve(initial(),lat(rows)),read=relationGraph(p,q,rows,st,false);
  check(st.slots.length===1&&st.slots[0].members.length===1&&read.mE[5]>0,"missing episode retained");
  const r2=query("q0",4);let rejected=false;try{bank.read(r2);}catch(e){rejected=true;}check(rejected,"unpublished");
 });
 test("merge with identical geometric centers can change prediction; geometry does not prove semantic redundancy",()=>{
  const z=lat([a,c]),before={next:3,slots:[{id:1,members:["a"]},{id:2,members:["c"]}]},after=evolve(before,z);
  const f=relationGraph(p,q,[a,c],before,false),g=relationGraph(p,q,[a,c],after,false);
  check(after.slots.length===1&&dist(z[0].z,z[1].z)===0&&diff(f.p,g.p)>1e-12,"merge changes prediction");
  metrics.mergePrediction={before:f.p,after:g.p,maximumChange:diff(f.p,g.p)};
 });
 test("malformed structure and unsupported config fail before lifecycle",()=>{
  const reject=f=>{let caught=false;try{f();}catch{caught=true;}check(caught,"expected rejection");};
  reject(()=>evolve({next:2,slots:[{id:1,members:["a"]},{id:1,members:["b"]}]},lat([a,b])));
  reject(()=>evolve({next:2,slots:[{id:1,members:["a","a"]}]},lat([a])));
  reject(()=>evolve(initial(),lat([a,b]),{cap:37}));
 });
 test("mean embedding can collapse different feature compositions; structure discovery is not guaranteed",()=>{
  const x=synthetic("x",1,{fields:1}),y={...synthetic("y",0),x:Array(C.J).fill(2)};y.x[1]=3;
  const z=lat([x,y]),st=evolve(initial(),z);check(diff(z[0].z,z[1].z)<1e-12&&st.slots.length===1,"mean collision");
  metrics.collision={latentDistance:dist(z[0].z,z[1].z),active:st.slots.length};
 });
 return {passed:tests.filter(t=>t.status==="PASS").length,failed:tests.filter(t=>t.status==="FAIL").length,tests,metrics,finiteDifferences:fd,maxFiniteDifferenceError:maxFD,orderedReplayComparisons:replays,maxReplayDiscrepancy:maxReplay,scope:"M3 bounded dynamic latent partition/slot lifecycle, actual weighted neural reader with piecewise-fixed structure. Constructed fixtures; not pretrained LLM, model fitting, unknown-variable or causal discovery, efficacy, or final design."};
}
export {evolve,relationGraph,observations,replay,DynamicBank,theta,synthetic,run};
if(process.argv[1]&&import.meta.url===pathToFileURL(process.argv[1]).href){const r=run();console.log(JSON.stringify(r,null,2));if(r.failed)process.exitCode=1;}
