// M3 parallel pilot 006: model-internal neural persistent relation state candidate.
import {pathToFileURL} from "node:url";
import * as E from './evidence-contract-v0.2.mjs';
import * as O from './outcome-transfer-v0.1.mjs';
import * as M from './math-backward-v0.2.mjs';
import * as A from './math-admission-v0.2.mjs';
import * as P from './math-parallel-pilot-v0.3.mjs';
const C=M.C;
function check(v,m){if(!v)throw Error(m);}

function copy(x){return JSON.parse(E.canonical(x));}

function same(a,b){return E.canonical(a)===E.canonical(b);}

function maxdiff(a,b){check(a.length===b.length,"shape");return a.reduce((m,v,i)=>Math.max(m,Math.abs(v-b[i])),0);}

function vec(x){return Array.from(x.v);}

function ordered(a,b){return a<b?-1:a>b?1:0;}

function key(r){return E.canonical([r.namespace,r.id]);}

function registry(s,r,k){const a=s.active.find(x=>x.registryKind===k&&x.revision===key(r));check(a,"registry "+k);return a;}

function weights(T,p){
 M.validateParams(p);let off=0;const W={};for(const [name,n] of M.shapes){W[name]=T.c(p.slice(off,off+n));off+=n;}return W;
}

function encodeRow(T,W,r){
 check(typeof r.g==="string"&&r.g.length>0&& (r.y===null||Number.isInteger(r.y)&&r.y>=0&&r.y<5),"row");
 const f=M.feature(T,W,r.x),o=T.c(Array.from({length:6},(_,j)=>Number(j===(r.y===null?5:r.y))));
 return {k:T.tanh(T.affine(W.Wk,f.x,C.M)),u:T.cat(o,T.tanh(T.affine(W.Wu,T.cat(f.x,o),C.U)))};
}

function prototypes(T,W){
 return Array.from({length:C.P},(_,r)=>{
  const c=T.tanh(T.slice(W.slot,r*C.d,C.d)),k=T.tanh(T.affine(W.Wc,c,C.M)),gamma=T.plus(T.c(1),T.sigmoid(T.slice(W.scale,r,1)));
  return {c,k,gamma};
 });
}

function groupRows(rows){
 check(Array.isArray(rows)&&rows.length<=C.cap,"cohort cap");
 const m=new Map();for(const r of rows){const a=m.get(r.g)??[];a.push(r);m.set(r.g,a);}
 return [...m].sort(([a],[b])=>ordered(a,b));
}

function writeGroup(T,W,slots,rows){
 check(rows.length>0,"empty group");
 const encoded=rows.map(r=>encodeRow(T,W,r)),state=[];
 for(const r of slots){
  let S=T.zero(C.M),n=T.c(0);
  for(const e of encoded){
   const d=T.minus(e.k,r.k),dist=T.scale(T.dot(d,d),T.c(1/C.M));
   const a=T.scale(T.exp(T.scale(T.had(r.gamma,dist),T.c(-1))),T.c(1/(C.P*encoded.length)));
   S=T.plus(S,T.scale(e.u,a));n=T.plus(n,a);
  }
  state.push({S,n});
 }
 return {encoded,state};
}

function aggregate(T,groups){
 const out=Array.from({length:C.P},()=>({S:T.zero(C.M),n:T.c(0)}));
 for(const g of groups)for(let r=0;r<C.P;r++){
  out[r].S=T.plus(out[r].S,g.state[r].S);out[r].n=T.plus(out[r].n,g.state[r].n);
 }
 return out;
}

function readGraph(T,W,slots,groups,K,q,needGrad){
 const F=M.feature(T,W,q.x),h=T.tanh(T.affine(W.Wh,F.x,C.H)),kq=T.tanh(T.plus(T.affine(W.Wk,F.x,C.M),T.affine(W.Wq,h,C.M,false)));
 const p0=q.p0??Array(5).fill(.2);check(p0.length===5&&p0.every(x=>Number.isFinite(x)&&x>=.01)&&Math.abs(p0.reduce((a,b)=>a+b,0)-1)<1e-12,"prior");
 const ready=F.mask.every(Boolean),inv=T.c(1/Math.sqrt(C.M));let se=T.zero(C.M),ne=T.c(C.eps),rr=T.zero(C.M),rn=T.c(C.eps),count=0;
 if(ready){
  for(const g of groups)for(const e of g.encoded){
   count++;
   const b=T.scale(T.exp(T.scale(T.dot(kq,e.k),inv)),T.c(1/g.encoded.length));
   se=T.plus(se,T.scale(e.u,b));ne=T.plus(ne,b);
  }
  for(let i=0;i<C.P;i++){
   const {S,n}=K[i],r=slots[i],z=T.cat(T.divide(S,T.plus(n,T.c(C.eps))),T.log(T.plus(n,T.c(1))));
   const val=T.tanh(T.affine(W.Wr,T.cat(r.c,z),C.M)),a=T.had(n,T.exp(T.scale(T.dot(kq,r.k),inv)));
   rr=T.plus(rr,T.scale(val,a));rn=T.plus(rn,a);
  }
 }
 const mE=T.divide(se,ne),mR=T.divide(rr,rn),mem=T.cat(mE,mR),g=count?T.sigmoid(T.affine(W.gate,T.cat(h,mem),1)):T.c(0);
 const hp=T.plus(h,T.scale(T.affine(W.Wo,mem,C.H,false),g)),s=T.softmax(T.plus(T.affine(W.Wy,hp,C.Y),T.c(p0.map(Math.log)))),p=T.plus(T.scale(s,T.c(1-C.kappa)),T.c(p0.map(x=>C.kappa*x)));
 let loss=null,grad=null;
 if(q.y!==null){check(Number.isInteger(q.y)&&q.y>=0&&q.y<5,"target");const L=T.scale(T.log(T.slice(p,q.y,1)),T.c(-1));loss=L.v[0];if(needGrad){T.backward(L);grad=M.shapes.flatMap(([name])=>Array.from(W[name].g));check(grad.every(Number.isFinite),"gradient");}}
 const prob=vec(p);check(prob.every(x=>Number.isFinite(x)&&x>=1e-4-1e-15)&&Math.abs(prob.reduce((a,b)=>a+b,0)-1)<1e-12,"probability");
 return {p:prob,h:vec(h),hp:vec(hp),mE:vec(mE),mR:vec(mR),loss,grad};
}

function unpackState(K){return K.map(r=>({S:vec(r.S),n:r.n.v[0]}));}

function validateState(K,G){
 check(K.length===C.P,"slots");let sum=0;
 for(const r of K){check(r.S.length===C.M&&r.S.every(x=>Number.isFinite(x)&&Math.abs(x)<=r.n+1e-12)&&r.n>=0&&r.n<=G/C.P+1e-12,"mass bound");sum+=r.n;}
 check(sum<=G+1e-12,"total mass");
}

function neuralB(params,q,needGrad=true){
 const T=new M.VectorTape(),W=weights(T,params),slots=prototypes(T,W),groups=groupRows(q.support).map(([,rows])=>writeGroup(T,W,slots,rows)),K=aggregate(T,groups);
 const state=unpackState(K);validateState(state,groups.length);
 return {...readGraph(T,W,slots,groups,K,q,needGrad),state};
}

function serializeGroup(T,W,slots,rows){
 const g=writeGroup(T,W,slots,rows);
 return {encoded:g.encoded.map(e=>({k:vec(e.k),u:vec(e.u)})),state:unpackState(g.state)};
}

function deserializeGroup(T,g){
 return {encoded:g.encoded.map(e=>({k:T.c(e.k),u:T.c(e.u)})),state:g.state.map(r=>({S:T.c(r.S),n:T.c(r.n)}))};
}

function cohort(ledger,cutoff,vref,dref){
 const s=ledger.snapshot(cutoff),v=registry(s,vref,"vocabulary"),d=registry(s,dref,"descriptor"),cs=new Map(s.archive.filter(r=>r.registryKind==="capture").map(r=>[r.revision,r]));
 check(same(v.data.values.map(x=>x.length+2),C.V),"vocabulary shape");
 const keys=[...O.DKEY,...O.XKEY],rows=[];
 for(const r of s.active.filter(r=>r.kind==="observation")){
  const c=cs.get(r.captureRevision);check(c&&c.availableSeq<r.availableSeq,"lineage");
  if(c.data.manifestRevision!==v.data.manifestRevision||c.data.split!=="train"||c.data.descriptorRevision!==d.revision||r.validFrom>s.committedAt||r.validTo!==null&&s.committedAt>=r.validTo)continue;
  rows.push({revision:r.revision,x:keys.map((k,j)=>c.data.raw[k]===null?0:2+v.data.values[j].indexOf(c.data.raw[k])),y:r.status===null?null:O.LABELS.indexOf(O.STATUS[r.status]),g:r.group});
 }
 return {cutoff,time:s.committedAt,vocab:v.revision,descriptor:d.revision,rows:rows.sort((a,b)=>ordered(a.revision,b.revision))};
}

function contentRows(rows){return rows.map(({revision,x,y,g})=>({revision,x,y,g}));}

class PersistentNeuralBank{
 #ledger;#vref;#dref;#p;#groups=new Map();#publications=new Map();#last=0;
 constructor(l,v,d,p){check(l instanceof A.MathLedger,"ledger");M.validateParams(p);this.#ledger=l;this.#vref=copy(v);this.#dref=copy(d);this.#p=Array.from(p);}
 publish(){
  const c=this.#ledger.size;check(c>this.#last,"increasing publication");const v=cohort(this.#ledger,c,this.#vref,this.#dref),T=new M.VectorTape(),W=weights(T,this.#p),slots=prototypes(T,W),next=new Map();let reused=0,computed=0;
  for(const [g,rs] of groupRows(v.rows)){
   const fingerprint=E.canonical(rs),old=this.#groups.get(g);
   if(old?.fingerprint===fingerprint){next.set(g,old);reused++;}
   else{next.set(g,{fingerprint,data:serializeGroup(T,W,slots,rs)});computed++;}
  }
  const groups=[...next.values()].map(g=>g.data),K=unpackState(aggregate(T,groups.map(g=>deserializeGroup(T,g))));validateState(K,groups.length);
  const pub={...v,groups,K,reused,computed,removed:[...this.#groups.keys()].filter(g=>!next.has(g)).length,model:"neural-prototype-v1",parameterIdentity:E.canonical(this.#p)};
  this.#groups=next;this.#publications.set(c,copy(pub));this.#last=c;return copy(pub);
 }
 at(c){const p=this.#publications.get(c);check(p,"unpublished");return copy(p);}
 read(ref){
  const v=this.#ledger.view(ref),p=this.at(v.cutoff-1);
  check(p.vocab===v.vocabRevision,"frozen vocab");
  const now=cohort(this.#ledger,v.cutoff,this.#vref,this.#dref);
  const common=v.rows.map((r,i)=>({revision:v.provenance[i].revision,...r})).sort((a,b)=>ordered(a.revision,b.revision));
  // The fixed-cohort K is not an admissible summary for arbitrary subsetting.
  // Reject, rather than using hidden ineligible contributors or silently dropping rows.
  if(!same(contentRows(p.rows),contentRows(now.rows))||!same(contentRows(p.rows),contentRows(common)))return {p:v.p0,structurallyAdmissible:false,reason:"cohort_view_mismatch",cutoff:v.cutoff};
  const T=new M.VectorTape(),W=weights(T,this.#p),slots=prototypes(T,W),gs=p.groups.map(g=>deserializeGroup(T,g)),K=p.K.map(r=>({S:T.c(r.S),n:T.c(r.n)}));
  return {...readGraph(T,W,slots,gs,K,{x:v.x,y:null,p0:v.p0},false),state:copy(p.K),structurallyAdmissible:true,cutoff:v.cutoff};
 }
}

function params(seed=1){return Array.from({length:M.N},(_,i)=>.13*Math.sin((i+1)*.019*seed)+.06*Math.cos((i+1)*.071));}

function flatten(K){return K.flatMap(r=>[...r.S,r.n]);}

function permute(p){
 const a=p.slice();let off=0;
 for(const [name,n] of M.shapes){if(name==="slot"||name==="scale"){const d=name==="slot"?C.d:1;for(let r=0;r<C.P;r++)for(let j=0;j<d;j++)a[off+r*d+j]=p[off+(C.P-1-r)*d+j];}off+=n;}return a;
}

function input(l,r){const v=l.view(r);return {x:v.x,y:null,p0:v.p0,support:v.rows};}

function run(){
 const tests=[];const test=(name,f)=>{try{f();tests.push({name,status:"PASS"});}catch(e){tests.push({name,status:"FAIL",error:String(e.stack??e)});}};
 let derivatives=0,maxDerivative=0,directions=0,maxDirection=0,coords=0,maxRead=0,replays=0,cacheStats=[],slotSymmetry=null,dependence=null,paired=null;
 const p=params(),x=Array(9).fill(2),q={x,y:0,support:[{x,y:0,g:"g1"},{x:x.map((v,j)=>j%2?3:v),y:4,g:"g1"},{x:x.map((v,j)=>j===6?0:3),y:null,g:"g2"}]};
 test("full neural B shares A's parameter layout, writes bounded 36x33 tensors independent of query",()=>{
  const a=neuralB(p,q),b=neuralB(p,{...q,x:x.map((v,j)=>j%2?3:2),y:4});
  check(M.N===19002&&flatten(a.state).length===1188&&same(a.state,b.state),"persistent write");
  check(maxdiff(a.p,b.p)>0&&a.grad.length===M.N,"query read");
 });
 test("B differentiates through writing and reading: 12 block coordinates and 4 directions",()=>{
  const a=neuralB(p,q),d=1e-5;let off=0;
  for(const [name,n] of M.shapes){let j=off;for(let k=off;k<off+n;k++)if(Math.abs(a.grad[k])>Math.abs(a.grad[j]))j=k;
   check(Math.abs(a.grad[j])>1e-12,"inactive block "+name);const v=p.slice(),w=p.slice();v[j]+=d;w[j]-=d;
   const fd=(neuralB(v,q,false).loss-neuralB(w,q,false).loss)/(2*d),err=Math.abs(fd-a.grad[j]);check(err<5e-8,"FD "+name);maxDerivative=Math.max(maxDerivative,err);derivatives++;off+=n;
  }
  for(let k=1;k<=4;k++){const v=p.map((_,j)=>Math.sin((j+1)*k*.017)/Math.sqrt(M.N)),a1=p.map((x,j)=>x+d*v[j]),a2=p.map((x,j)=>x-d*v[j]),fd=(neuralB(a1,q,false).loss-neuralB(a2,q,false).loss)/(2*d),g=a.grad.reduce((s,x,j)=>s+x*v[j],0),err=Math.abs(fd-g);
   check(err<5e-8,"direction");maxDirection=Math.max(maxDirection,err);directions++;
  }
 });
 test("latent slot identity is not identifiable: simultaneous slot permutation preserves predictions",()=>{
  const a=neuralB(p,q,false),b=neuralB(permute(p),q,false);
  check(maxdiff(a.p,b.p)<1e-12&&maxdiff(flatten(a.state),flatten([...b.state].reverse()))<1e-12,"permutation");
  slotSymmetry={predictionDifference:maxdiff(a.p,b.p),stateDifference:maxdiff(flatten(a.state),flatten([...b.state].reverse()))};
 });
 test("B empty and missing query memory-disabled identity",()=>{
  for(const z of [{...q,support:[]},{...q,x:x.map((v,j)=>j===0?1:v)}]){
   const a=neuralB(p,z);check(same(a.h,a.hp)&&[...a.mE,...a.mR].every(x=>x===0),"disabled");
  }
 });
 test("identical repetition within a group is invariant; new group increases evidence mass",()=>{
  const r={x,y:0,g:"g1"},a=neuralB(p,{...q,support:[r]},false),b=neuralB(p,{...q,support:[r,{...r}]},false),c=neuralB(p,{...q,support:[r,{...r,g:"g2"}]},false);
  check(maxdiff(flatten(a.state),flatten(b.state))<1e-12&&maxdiff(a.p,b.p)<1e-12,"repeated");
  check(c.state.every((v,i)=>Math.abs(v.n-2*a.state[i].n)<1e-12),"split");
  dependence={sameGroupPredictionDifference:maxdiff(a.p,b.p),splitGroupPredictionDifference:maxdiff(a.p,c.p),massRatio:c.state.reduce((s,r)=>s+r.n,0)/a.state.reduce((s,r)=>s+r.n,0)};
 });
 test("authoritative pre-query neural bank, changed group reuse and fixed parameter historical replay",()=>{
  const {l,R,q,obs}=P.fixture(),v=R("vocab"),d=R("src"),bank=new PersistentNeuralBank(l,v,d,p);
  function publish(){const a=bank.publish(),b=new PersistentNeuralBank(l,v,d,p).publish();check(same(a.K,b.K)&&same(a.groups,b.groups),"full rebuild");
   coords+=C.P*(C.M+1);replays++;cacheStats.push({cutoff:a.cutoff,reused:a.reused,computed:a.computed,removed:a.removed});return a;}
  function read(r){const a=bank.read(r),b=neuralB(p,input(l,r),false);check(a.structurallyAdmissible,"read");const e=maxdiff(a.p,b.p);check(e<1e-12&&same(a.state,b.state),"read equivalence");maxRead=Math.max(maxRead,e);return a;}
  const first=publish(),r0=q("q0",4,0,0),a=read(r0);
  const second=publish(),r1=q("q1",4,0,1),b=read(r1);
  check(same(first.K,second.K)&&second.computed===0&&second.reused===2,"unchanged cohort");
  l.correct("s","a00","a00r1","a00r2",5,{status:"OTHER_ERROR"},"correction");const third=publish(),r2=q("q2",5,0,0),c=read(r2);
  check(third.computed===1&&third.reused===1&&maxdiff(a.p,c.p)>0&&same(a,bank.read(r0)),"correction");
  obs("a01","a01r1",6,"OK");const fourth=publish();read(q("q3",6,0,0));check(fourth.computed===1&&fourth.reused===2,"addition");
  l.correct("s","a01","a01r1","a01r2",7,{group:"g00"},"group correction");const fifth=publish();read(q("q4",7,0,0));check(fifth.computed===1&&fifth.removed===1,"group move");
  l.retract("s","a11","a11r1",8,"withdraw");const sixth=publish();read(q("q5",8,0,0));check(sixth.removed===1&&same(a,bank.read(r0)),"retract");
  const aRef=M.vectorForward(p,input(l,r0),false);paired={sameCommonRows:l.view(r0).rows.length,A:aRef.p,B:a.p,correctedB:c.p,change:maxdiff(a.p,c.p),differentQueriesSameWrite:same(a.state,b.state)};
 });
 test("fixed-cohort tensor cannot be reused for excluded group or expiry",()=>{
  const {l,R,q,obs}=P.fixture(),bank=new PersistentNeuralBank(l,R("vocab"),R("src"),p);
  bank.publish();const a=bank.read(q("q0",4,0,0,"g00"));check(!a.structurallyAdmissible,"group exclusion");
  obs("expiry","xr1",4,"OK",5);bank.publish();const b=bank.read(q("q1",5,0,0));check(!b.structurallyAdmissible,"expiry");
  bank.publish();const c=bank.read(q("q2",5,0,0));check(c.structurallyAdmissible,"republish");
 });
 test("compressed total alone cannot recover deletion without contributor state",()=>{
  // Same sum, same mass, different decomposition of the named row.
  const a={r:1,s:0},b={r:0,s:1};check(a.r+a.s===b.r+b.s&&a.s!==b.s,"deletion nonidentifiability");
 });
 return {passed:tests.filter(t=>t.status==="PASS").length,failed:tests.filter(t=>t.status==="FAIL").length,tests,parameters:M.N,relationStateCoordinates:1188,derivativeCoordinates:derivatives,maxDerivativeError:maxDerivative,directionalChecks:directions,maxDirectionError:maxDirection,fullReplayComparisons:replays,fullReplayCoordinates:coords,maxReadDiscrepancy:maxRead,cacheStats,slotSymmetry,dependence,paired,scope:"M3 model-internal persistent latent tensor candidate and fixed-cohort publication witness. No training, LLM execution, dynamic slot birth, causal discovery, or deployment benchmark."};
}
export {neuralB,PersistentNeuralBank,cohort,weights,encodeRow,prototypes,run};
if(process.argv[1]&&import.meta.url===pathToFileURL(process.argv[1]).href){const result=run();console.log(JSON.stringify(result,null,2));if(result.failed)process.exitCode=1;}
