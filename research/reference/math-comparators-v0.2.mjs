import {pathToFileURL} from "node:url";
// M3 comparator/compute contract. Historical vector primitive and optimizer reused; no training.
import {VectorTape,vectorForward,vectorObjective,projectedStep,stableSigmoid,stableSigmoidSlope,stableTanhSlope} from './math-backward-v0.2.mjs';
const Old={vectorForward,vectorObjective};
const J=9,D=8,X=81,M=32,U=26,Y=5,P=36,EPS=.25,KAPPA=.01,L2=1e-4,CAP=256;
const MODES=[["ER",64],["EG",64],["EG4",64],["E",64],["R",64],["H",64],["E",91],["R",78],["H",215]];
const COST_KEYS=["fMAC","bMAC","fBasic","bBasic","fSpecial","bSpecial","fLanes","bLanes"];
function check(v,m){if(!v)throw Error(m);}

function layout(mode,H,V=Array(9).fill(4)){
 check(["ER","EG","EG4","E","R","H"].includes(mode)&&Number.isInteger(H)&&H>0&&H<=215,"model mode/width");
 check(Array.isArray(V)&&V.length===9&&V.every(v=>Number.isInteger(v)&&v>=2&&v<=4096),"vocabulary shape");
 const E=mode==="ER"||mode==="EG"||mode==="EG4"||mode==="E",R=mode==="ER"||mode==="R",G=mode==="EG"||mode==="EG4",mem=32*(Number(E)+Number(R||G)),b=[["emb",D*V.reduce((a,c)=>a+c,0)],["Wh",H*X+H]];
 if(mem)b.push(["Wk",M*X+M],["Wq",M*H],["Wu",U*(X+Y+1)+U]);
 if(R)b.push(["slot",P*D],["scale",P],["Wc",M*D+M],["Wr",M*(D+M+1)+M]);
 if(G)b.push(["A1",15*96+(mode==="EG"?15:4)],["A2",M*15+M]);
 if(mem)b.push(["gate",H+mem+1],["Wo",H*mem]);
 b.push(["Wy",Y*H+Y]);return {mode,H,V:[...V],E,R,G,mem,blocks:b,N:b.reduce((s,x)=>s+x[1],0)};
}

function values(n,salt=1){return Array.from({length:n},(_,i)=>.07*Math.sin((i+1)*.19*salt)+.025*Math.cos((i+1)*.37));}

function fixtureParams(L,salt=1){return L.blocks.flatMap(([name,n])=>values(n,salt*(1+[...name].reduce((s,c)=>s+c.charCodeAt(0),0)%13)));}

function validate(L,params,q){
 check(params===null||Array.isArray(params)&&params.length===L.N&&params.every(v=>Number.isFinite(v)&&v>=-5&&v<=5),"parameter domain");
 const cats=x=>Array.isArray(x)&&x.length===J&&x.every((v,j)=>Number.isInteger(v)&&v>=0&&v<L.V[j]);
 check(q&&cats(q.x)&&Array.isArray(q.support)&&q.support.length<=CAP,"query/support shape");
 check(q.y===null||Number.isInteger(q.y)&&q.y>=0&&q.y<Y,"query label");
 for(const r of q.support)check(cats(r.x)&&(r.y===null||Number.isInteger(r.y)&&r.y>=0&&r.y<Y)&&typeof r.g==="string"&&r.g.length>0,"support row");
 const p0=q.p0??Array(Y).fill(.2);check(Array.isArray(p0)&&p0.length===Y&&p0.every(v=>Number.isFinite(v)&&v>=.01)&&Math.abs(p0.reduce((a,b)=>a+b,0)-1)<1e-12,"prior");
 return p0;
}

function costZero(){return Object.fromEntries(COST_KEYS.map(k=>[k,0]));}

function addCost(a,b){for(const k of COST_KEYS)a[k]+=b[k];return a;}

function work(c){return 2*(c.fMAC+c.bMAC)+c.fBasic+c.bBasic+8*(c.fSpecial+c.bSpecial);}

function opCost(c,name,args,back){
 const n=args[0]?.v?.length??0;let fM=0,bM=0,fB=0,bB=0,fS=0,bS=0,fL=0,bL=0;
 switch(name){
 case "c":fL=typeof args[0]==="number"?1:args[0].length;break;
 case "zero":fL=args[0];break;
 case "slice":fL=args[2];bL=fL;bB=fL;break;
 case "cat":fL=args.reduce((s,x)=>s+x.v.length,0);bL=fL;bB=fL;break;
 case "plus":case "minus":fB=n;bB=2*n;break;
 case "had":fB=n;bM=2*n;break;
 case "dot":fM=n;bM=2*n;break;
 case "scale":fB=n;bM=2*n;break;
 case "divide":fB=n;bM=n;bB=2*n+3;break;
 case "affine":{const d=args[1].v.length,o=args[2],bias=args[3]!==false;fM=d*o;bM=2*d*o;bB=bias?o:0;break;}
 case "tanh":fS=n;bS=2*n;bB=8*n;break;
 case "sigmoid":fS=n;fB=4*n;bS=n;bB=7*n;break;
 case "exp":fS=n;bB=2*n;break;
 case "log":fS=n;bB=3*n;break;
 case "softmax":fS=n;fB=4*n-1;bM=n;bB=3*n;break;
 default:throw Error("unpriced op "+name);
 }
 c.fMAC+=fM;c.fBasic+=fB;c.fSpecial+=fS;c.fLanes+=fL;
 if(back){c.bMAC+=bM;c.bBasic+=bB;c.bSpecial+=bS;c.bLanes+=bL;}
}

function countTape(back,plan=false){
 const cost=costZero(),real=plan?null:new VectorTape(),T={cost,plan};
 for(const op of ["c","zero","slice","cat","plus","minus","had","dot","scale","divide","affine","tanh","sigmoid","exp","log","softmax"]){
  T[op]=(...args)=>{
   opCost(cost,op,args,back&&op!=="c"&&op!=="zero");
   if(!plan)return real[op](...args);
   const n=op==="c"?(typeof args[0]==="number"?1:args[0].length):op==="zero"?args[0]:op==="slice"?args[2]:op==="cat"?args.reduce((s,x)=>s+x.v.length,0):op==="affine"?args[2]:op==="dot"?1:args[0].v.length;
   return {v:new Float64Array(n),g:new Float64Array(0)};
  };
 }
 T.backward=out=>{if(!plan)real.backward(out);};
 return T;
}

class ScalarTape {
 constructor(){this.nodes=[];this.cost=costZero();this.plan=false;}
 leaf(v){const a={v,g:0};return a;}
 n(v,a,wa,b=null,wb=0){const x=this.leaf(v);this.nodes.push([x,a,wa,b,wb]);return x;}
 wrap(a){return {a,v:a.map(x=>x.v),get g(){return a.map(x=>x.g);}};}
 c(v){return this.wrap(Array.from(typeof v==="number"?[v]:v,x=>this.leaf(x)));}
 zero(n){return this.c(Array(n).fill(0));}
 slice(x,s,n){return this.wrap(x.a.slice(s,s+n));}
 cat(...xs){return this.wrap(xs.flatMap(x=>x.a));}
 add(a,b){return this.n(a.v+b.v,a,1,b,1);}
 sub(a,b){return this.n(a.v-b.v,a,1,b,-1);}
 mul(a,b){return this.n(a.v*b.v,a,b.v,b,a.v);}
 div(a,b){return this.n(a.v/b.v,a,1/b.v,b,-a.v/(b.v*b.v));}
 plus(a,b){return this.wrap(a.a.map((v,i)=>this.add(v,b.a[i])));}
 minus(a,b){return this.wrap(a.a.map((v,i)=>this.sub(v,b.a[i])));}
 had(a,b){return this.wrap(a.a.map((v,i)=>this.mul(v,b.a[i])));}
 dot(a,b){let s=this.leaf(0);for(let j=0;j<a.a.length;j++)s=this.add(s,this.mul(a.a[j],b.a[j]));return this.wrap([s]);}
 scale(a,s){return this.wrap(a.a.map(x=>this.mul(x,s.a[0])));}
 divide(a,s){return this.wrap(a.a.map(x=>this.div(x,s.a[0])));}
 affine(w,x,out,bias=true){const d=x.a.length;return this.wrap(Array.from({length:out},(_,j)=>{let s=bias?w.a[out*d+j]:this.leaf(0);for(let k=0;k<d;k++)s=this.add(s,this.mul(w.a[j*d+k],x.a[k]));return s;}));}
 unary(x,f,df){return this.wrap(x.a.map(a=>this.n(f(a.v),a,df(a.v))));}
 tanh(x){return this.unary(x,Math.tanh,stableTanhSlope);}
 sigmoid(x){return this.unary(x,stableSigmoid,stableSigmoidSlope);}
 exp(x){return this.unary(x,Math.exp,Math.exp);}
 log(x){return this.unary(x,Math.log,v=>1/v);}
 softmax(x){const mx=Math.max(...x.v),e=this.exp(this.minus(x,this.c(Array(x.v.length).fill(mx))));let s=this.leaf(0);for(const a of e.a)s=this.add(s,a);return this.divide(e,this.wrap([s]));}
 backward(out){out.a[0].g=1;for(let i=this.nodes.length-1;i>=0;i--){const [x,a,wa,b,wb]=this.nodes[i];a.g+=x.g*wa;if(b)b.g+=x.g*wb;}}
}

function feature(T,W,L,x){
 let off=0;const e=[],mask=[];
 for(let j=0;j<J;j++){e.push(T.tanh(T.slice(W.emb,off+x[j]*D,D)));mask.push(Number(x[j]>=2));off+=L.V[j]*D;}
 return {e,mask,x:T.cat(...e,T.c(mask))};
}

function sig(T,f,j,k){return T.cat(f.e[j],f.e[k],T.had(f.e[j],f.e[k]));}

function evaluate(L,params,q,{grad=true,plan=false,scalar=false}={}){
 const p0=validate(L,plan?null:params,q),back=grad&&q.y!==null,T=scalar?new ScalarTape():countTape(back,plan);
 let off=0;const W={};for(const [name,n] of L.blocks){W[name]=T.c(plan?new Float64Array(n):params.slice(off,off+n));off+=n;}
 const f=feature(T,W,L,q.x),h=T.tanh(T.affine(W.Wh,f.x,L.H)),ready=f.mask.every(Boolean),rows=ready&&L.mem?q.support:[];
 let mE=T.zero(M),mR=T.zero(M),mG=T.zero(M),masses=[],hp=h;
 if(L.mem){
  const kq=T.tanh(T.plus(T.affine(W.Wk,f.x,M),T.affine(W.Wq,h,M,false))),sizes=new Map();
  for(const r of rows)sizes.set(r.g,(sizes.get(r.g)??0)+1);
  const fs=rows.map(r=>{const x=feature(T,W,L,r.x),o=T.c(Array.from({length:6},(_,j)=>Number(j===(r.y===null?5:r.y))));
   return {f:x,u:T.cat(o,T.tanh(T.affine(W.Wu,T.cat(x.x,o),U))),k:L.E?T.tanh(T.affine(W.Wk,x.x,M)):null,w:1/sizes.get(r.g)};
  });
  const inv=T.c(1/Math.sqrt(M));
  if(L.E){
   let se=T.zero(M),ne=T.c(EPS),sg=L.G?T.zero(M):null;
   for(const i of fs){
    const b=T.scale(T.exp(T.scale(T.dot(kq,i.k),inv)),T.c(i.w));
    se=T.plus(se,T.scale(i.u,b));ne=T.plus(ne,b);
    if(L.G){
     const inp=T.cat(i.u,i.k,kq),first=L.mode==="EG"?T.affine(W.A1,inp,15):T.plus(T.affine(T.slice(W.A1,0,1440),inp,15,false),T.cat(T.slice(W.A1,1440,4),T.zero(11)));
     const vg=T.tanh(T.affine(W.A2,T.tanh(first),M));sg=T.plus(sg,T.scale(vg,b));
    }
   }
   mE=T.divide(se,ne);if(L.G)mG=T.divide(sg,ne);
  }
  if(L.R){
   let rr=T.zero(M),rn=T.c(EPS),r=0;
   for(let j=0;j<J;j++)for(let k=j+1;k<J;k++,r++){
    const tq=sig(T,f,j,k),gamma=T.plus(T.c(1),T.sigmoid(T.slice(W.scale,r,1)));let S=T.zero(M),n=T.c(0);
    for(const i of fs){
     if(!f.mask[j]||!f.mask[k]||!i.f.mask[j]||!i.f.mask[k])continue;
     const delta=T.minus(sig(T,i.f,j,k),tq),dist=T.scale(T.dot(delta,delta),T.c(1/(3*D)));
     const a=T.scale(T.exp(T.scale(T.had(gamma,dist),T.c(-1))),T.c(i.w/P));
     S=T.plus(S,T.scale(i.u,a));n=T.plus(n,a);
    }
    masses.push(n.v[0]);const z=T.cat(T.divide(S,T.plus(n,T.c(EPS))),T.log(T.plus(n,T.c(1))));
    const c=T.tanh(T.slice(W.slot,r*D,D)),kr=T.tanh(T.affine(W.Wc,c,M)),vr=T.tanh(T.affine(W.Wr,T.cat(c,z),M));
    const a=T.had(n,T.exp(T.scale(T.dot(kq,kr),inv)));rr=T.plus(rr,T.scale(vr,a));rn=T.plus(rn,a);
   }
   mR=T.divide(rr,rn);
  }
  const mem=T.cat(...(L.E?[mE]:[]),...(L.R?[mR]:L.G?[mG]:[])),g=rows.length?T.sigmoid(T.affine(W.gate,T.cat(h,mem),1)):T.c(0);
  hp=T.plus(h,T.scale(T.affine(W.Wo,mem,L.H,false),g));
 }
 const s=T.softmax(T.plus(T.affine(W.Wy,hp,Y),T.c(p0.map(Math.log)))),p=T.plus(T.scale(s,T.c(1-KAPPA)),T.c(p0.map(v=>KAPPA*v)));
 let loss=null,gradient=null;
 if(q.y!==null){const z=T.scale(T.log(T.slice(p,q.y,1)),T.c(-1));loss=z.v[0];if(back&&!plan){T.backward(z);gradient=L.blocks.flatMap(([name])=>Array.from(W[name].g));check(gradient.length===L.N&&gradient.every(Number.isFinite),"gradient");}}
 if(!plan)check(p.v.every((v,j)=>Number.isFinite(v)&&v>=KAPPA*p0[j]-1e-14)&&Math.abs(Array.from(p.v).reduce((a,b)=>a+b,0)-1)<1e-12,"probability");
 return {loss,grad:gradient,p:Array.from(p.v),h:Array.from(h.v),hp:Array.from(hp.v),mE:Array.from(mE.v),mR:Array.from(mR.v),mG:Array.from(mG.v),masses,cost:T.cost};
}

function objective(L,params,queries,{grad=true,plan=false,scalar=false}={}){
 check(Array.isArray(queries)&&queries.length>0,"query batch");const groups=new Map();
 for(const q of queries){validate(L,plan?null:params,q);check(typeof q.g==="string"&&q.g.length>0,"query group");groups.set(q.g,(groups.get(q.g)??0)+1);}
 const c=costZero(),g=plan?null:new Float64Array(L.N);let m=0,z=0,labeled=0;
 for(const q of queries){if(q.y===null)continue;const w=1/groups.get(q.g),r=evaluate(L,params,q,{grad,plan,scalar});m+=w;z+=w*r.loss;labeled++;addCost(c,r.cost);if(grad&&!plan)for(let i=0;i<L.N;i++)g[i]+=w*r.grad[i];}
 check(m>0,"no labeled query");
 // Accounting convention for outer objective: group weights, weighted loss, L2 dot, gradient summation/normalization.
 c.fBasic+=3*labeled+4;c.fMAC+=L.N;if(grad){c.bMAC+=labeled*L.N;c.bBasic+=3*L.N;}
 if(plan)return {cost:c,work:work(c)};
 let reg=0;for(const v of params)reg+=v*v;
 const loss=z/m+L2*reg/(2*L.N),gradient=grad?Array.from(g,(v,i)=>v/m+L2*params[i]/L.N):null;
 return {loss,grad:gradient,cost:c,work:work(c)};
}

function budgetPlan(L,queries){
 const F=objective(L,null,queries,{grad:false,plan:true}),G=objective(L,null,queries,{grad:true,plan:true});
 return {F:F.work,G:G.work,forward:F.cost,gradient:G.cost};
}

class WorkBudget{
 constructor(cap,plan,{maxGradient=128,maxForward=5248}={}){
  check(Number.isSafeInteger(cap)&&cap>=0&&Number.isSafeInteger(plan.F)&&plan.F>0&&Number.isSafeInteger(plan.G)&&plan.G>0,"budget");
  check(Number.isInteger(maxGradient)&&maxGradient>=0&&maxGradient<=128&&Number.isInteger(maxForward)&&maxForward>=0&&maxForward<=5248,"evaluation limits");
  this.cap=cap;this.plan=plan;this.maxGradient=maxGradient;this.maxForward=maxForward;this.used=0;this.forward=0;this.gradient=0;
 }
 reserve(grad){
  const cost=grad?this.plan.G:this.plan.F;
  if(this.used+cost>this.cap||(grad?this.gradient>=this.maxGradient:this.forward>=this.maxForward))return false;
  this.used+=cost;if(grad)this.gradient++;else this.forward++;return true;
 }
 step(params,evaluateFn,settings={}){
  check(settings.maxHalvings===undefined||Number.isInteger(settings.maxHalvings)&&settings.maxHalvings>=0&&settings.maxHalvings<=40,"matched line-search limit");
  const sentinel={budgetExhausted:true};
  try{return projectedStep(params,(p,g)=>{if(!this.reserve(g))throw sentinel;const r=evaluateFn(p,g);if(r.work!==undefined)check(r.work===(g?this.plan.G:this.plan.F),"plan/evaluation mismatch");return r;},settings);}
  catch(e){if(e!==sentinel)throw e;return {status:"budget_exhausted",params:params.slice(),accepted:false};}
 }
}

function stats(q,kind,lambda=1){
 check(["prior","exact","marginal","interaction","retrieval"].includes(kind)&&Number.isFinite(lambda)&&lambda>0,"stat config");
 const p0=validate(layout("H",64,q.V??Array(J).fill(4)),null,q),rows=q.x.every(v=>v>=2)?q.support:[],groups=new Map();
 for(const r of rows)groups.set(r.g,(groups.get(r.g)??0)+1);
 const sim=r=>r.x.reduce((s,v,j)=>s+Number(v>=2&&q.x[j]>=2&&v===q.x[j]),0);
 const scores=rows.map((r,i)=>({r,i,sim:sim(r)}));
 // Fixed deterministic tie-break requires canonical common-view order. K=8 candidate.
 const top=new Set(scores.slice().sort((a,b)=>b.sim-a.sim||a.i-b.i).slice(0,8).filter(a=>a.sim>0).map(a=>a.i));
 const counts=Array(Y).fill(0);let missing=0,selected=0;
 for(const {r,i,sim:s} of scores){
  let a=kind==="prior"?0:kind==="exact"?Number(s===J):kind==="marginal"?s/J:kind==="interaction"?s*(s-1)/(2*P):top.has(i)?s/J:0;
  a/=groups.get(r.g);selected+=a;if(r.y===null)missing+=a;else counts[r.y]+=a;
 }
 const m=counts.reduce((a,b)=>a+b,0);return {p:counts.map((v,j)=>(lambda*p0[j]+v)/(lambda+m)),counts,knownMass:m,missingMass:missing,selectedMass:selected};
}

function maxDiff(a,b){check(a.length===b.length,"array size");return a.reduce((m,v,i)=>Math.max(m,Math.abs(v-b[i])),0);}

function run(){
 const tests=[];const test=(name,f)=>{try{f();tests.push({name,status:"PASS"});}catch(e){tests.push({name,status:"FAIL",error:String(e)});}};
 const reject=f=>{let y=false;try{f();}catch(e){y=true;}check(y,"expected rejection");};
 const x=[2,3,2,3,2,3,2,3,2],z=[3,2,3,2,3,2,3,2,3],v=[2,2,3,3,2,3,3,2,2],missing=[2,3,2,3,2,0,2,3,2];
 const rows=[{x,y:0,g:"a"},{x:z,y:2,g:"a"},{x:v,y:null,g:"b"},{x:missing,y:1,g:"c"}];
 const q={x,y:0,g:"q1",support:rows},queries=[q,{x:z,y:2,g:"q1",support:rows,p0:[.6,.1,.1,.1,.1]},{x:v,y:null,g:"q2",support:rows}];
 const layouts=MODES.map(([m,h])=>layout(m,h));
 let coords=0,maxGradError=0,maxLossError=0,fdChecks=0,maxFD=0,referenceError=0,planChecks=0,activeBlocks=0,oracleChecks=0;
 test("nine model layouts match declared trainable counts including partial hidden bias",()=>{
  check(JSON.stringify(layouts.map(l=>l.N))===JSON.stringify([19002,19013,19002,14966,16922,5861,19070,19050,18998]),"counts");
 });
 test("ER exactly matches historical forward and full grouped gradient at same layout",()=>{
  const L=layouts[0],p=fixtureParams(L),a=objective(L,p,queries),b=Old.vectorObjective(p,queries,true);
  referenceError=maxDiff(a.grad,b.grad);check(Math.abs(a.loss-b.loss)<1e-12&&referenceError<1e-12,"historical ER mismatch");
  const f=evaluate(L,p,q),g=Old.vectorForward(p,q,true);check(maxDiff(f.p,g.p)<1e-13&&maxDiff(f.mR,g.mR)<1e-13&&maxDiff(f.mE,g.mE)<1e-13,"historic readout");
 });
 test("all nine model layouts: every reverse coordinate vs separate scalar AD, finite differences by block",()=>{
  for(const L of layouts){
   const p=fixtureParams(L,2),a=objective(L,p,queries),b=objective(L,p,queries,{scalar:true});
   maxLossError=Math.max(maxLossError,Math.abs(a.loss-b.loss));check(Math.abs(a.loss-b.loss)<1e-10,"loss discrepancy");
   for(let j=0;j<L.N;j++){const err=Math.abs(a.grad[j]-b.grad[j]);maxGradError=Math.max(maxGradError,err);check(err<2e-10*(1+Math.abs(b.grad[j])),"gradient "+L.mode+"/"+j);coords++;}
   let off=0;for(const [name,n] of L.blocks){let j=off;for(let k=off;k<off+n;k++)if(Math.abs(a.grad[k]-L2*p[k]/L.N)>Math.abs(a.grad[j]-L2*p[j]/L.N))j=k;
    check(Math.abs(a.grad[j]-L2*p[j]/L.N)>1e-13,"inactive fixture block "+L.mode+"/"+name);activeBlocks++;
    const plus=p.slice(),minus=p.slice(),h=1e-5;plus[j]+=h;minus[j]-=h;
    const fd=(objective(L,plus,queries,{grad:false}).loss-objective(L,minus,queries,{grad:false}).loss)/(2*h),err=Math.abs(fd-a.grad[j]);maxFD=Math.max(maxFD,err);check(err<5e-8,"FD "+L.mode+"/"+name);fdChecks++;off+=n;
   }
  }
 });
 test("full-bias and exact-count generic identical when eleven biases fixed zero",()=>{
  const A=layouts[1],B=layouts[2],p=fixtureParams(A,3),b=[];let off=0;
  for(const [name,n] of A.blocks){if(name==="A1"){p.fill(0,off+1444,off+1455);b.push(...p.slice(off,off+1444));}else b.push(...p.slice(off,off+n));off+=n;}
  const a=evaluate(A,p,q),d=evaluate(B,b,q);check(maxDiff(a.p,d.p)<1e-13&&maxDiff(a.mG,d.mG)<1e-13,"exact-count prediction");
  let i=0,j=0;for(const [name,n] of A.blocks){const k=name==="A1"?1444:n;check(maxDiff(a.grad.slice(i,i+k),d.grad.slice(j,j+k))<1e-12,"exact-count gradient");i+=n;j+=k;}
 });
 test("independent explicit numerical generic pooling oracle",()=>{
  for(const L of layouts.slice(1,3)){
   const p=fixtureParams(L,4),W={};let off=0;for(const [name,n] of L.blocks){W[name]=p.slice(off,off+n);off+=n;}
   const dot=(a,b)=>a.reduce((s,v,i)=>s+v*b[i],0),aff=(w,a,n,bias= n)=>Array.from({length:n},(_,j)=>dot(w.slice(j*a.length,(j+1)*a.length),a)+(j<bias?w[n*a.length+j]:0)),t=a=>a.map(Math.tanh);
   const feat=a=>[...a.flatMap((v,j)=>t(W.emb.slice((j*4+v)*8,(j*4+v+1)*8))),...a.map(v=>Number(v>=2))],qx=feat(q.x),h=t(aff(W.Wh,qx,L.H)),a=aff(W.Wk,qx,M),b=aff(W.Wq,h,M,0),kq=t(a.map((v,j)=>v+b[j]));
   const groups=new Map();for(const r of rows)groups.set(r.g,(groups.get(r.g)??0)+1);
   let n=EPS,S=Array(M).fill(0);
   for(const r of rows){const x=feat(r.x),o=Array.from({length:6},(_,j)=>Number(j===(r.y===null?5:r.y))),u=[...o,...t(aff(W.Wu,[...x,...o],U))],k=t(aff(W.Wk,x,M)),w=Math.exp(dot(kq,k)/Math.sqrt(M))/groups.get(r.g);
    const val=t(aff(W.A2,t(aff(W.A1,[...u,...k,...kq],15,L.mode==="EG"?15:4)),M));for(let j=0;j<M;j++)S[j]+=w*val[j];n+=w;
   }
   const f=evaluate(L,p,q,{grad:false});check(maxDiff(S.map(v=>v/n),f.mG)<1e-13,"generic independent oracle");oracleChecks++;
  }
 });
 test("all variants empty or not-ready memory is identity; mixed missing valid",()=>{
  for(const L of layouts){const p=fixtureParams(L);for(const input of [{...q,support:[]},{...q,x:missing}]){const r=evaluate(L,p,input);check(maxDiff(r.h,r.hp)===0,"no memory");check([...r.mE,...r.mR,...r.mG].every(v=>v===0),"memory not zero");}}
 });
 test("shape-only work planner matches actual forward and reverse ledger; arbitrary vocab",()=>{
  for(const L of [...layouts,layout("EG4",64,[4,5,6,4,7,4,4,5,4])]){
   const plan=budgetPlan(L,queries),p=fixtureParams(L),a=objective(L,p,queries),b=objective(L,p,queries,{grad:false});
   check(JSON.stringify(a.cost)===JSON.stringify(plan.gradient)&&JSON.stringify(b.cost)===JSON.stringify(plan.forward)&&a.work===plan.G&&b.work===plan.F,"plan mismatch");planChecks+=2;
  }
 });
 test("nonuniform vocabulary uses categories outside the historical fixture vocabulary",()=>{
  const L=layout("EG4",64,[4,5,6,4,7,4,4,5,4]),p=fixtureParams(L);
  const a={...q,x:[2,4,5,2,6,2,3,4,2]},r=evaluate(L,p,a);
  check(r.p.every(Number.isFinite)&&r.grad.length===L.N,"variable vocabulary");
  check(JSON.stringify(evaluate(L,p,a,{grad:false}).cost)===JSON.stringify(evaluate(L,null,a,{grad:false,plan:true}).cost),"variable vocabulary plan");planChecks++;
  reject(()=>evaluate(L,p,{...a,x:[4,...a.x.slice(1)]}));
 });
 test("actual ER/EG/EG4 mathematical objective cannot exceed common capped work",()=>{
  for(const L of layouts.slice(0,3)){
   const p=fixtureParams(L,2),plan=budgetPlan(L,queries),B=new WorkBudget(plan.G,plan);
   let calls=0;const result=B.step(p,(v,g)=>{calls++;return objective(L,v,queries,{grad:g});});
   check(result.status==="budget_exhausted"&&result.params.every((v,i)=>v===p[i])&&B.used===plan.G&&B.gradient===1&&B.forward===0&&calls===1,"real budget boundary "+L.mode);
  }
 });
 test("statistical controls share full group denominator, do not turn missing into failure",()=>{
  const a={...q,support:[{x,y:0,g:"g"},{x:z,y:null,g:"g"}]};
  const ex=stats(a,"exact"),m=stats(a,"marginal"),r=stats(a,"interaction");
  check(ex.knownMass===.5&&ex.missingMass===0&&m.knownMass===.5&&r.knownMass===.5,"denominator");
  check(maxDiff(stats({...q,support:[]},"exact").p,Array(Y).fill(.2))===0,"empty prior");
  for(const kind of ["prior","exact","marginal","interaction","retrieval"]){const s=stats(q,kind);check(Math.abs(s.p.reduce((a,b)=>a+b,0)-1)<1e-12,"simplex");}
 });
 test("budget charges rejected trials, refuses over-budget before evaluating, preserves current state",()=>{
  const f=(p,g)=>({loss:10*p[0]**2,grad:g?[20*p[0]]:null}),B=new WorkBudget(30,{F:5,G:10});
  let calls=0;const r=B.step([1],(p,g)=>{calls++;return f(p,g);});check(r.status==="budget_exhausted"&&!r.accepted&&r.params[0]===1&&B.used===30&&B.gradient===1&&B.forward===4&&calls===5,"budget exhaustion");
  const S=new WorkBudget(100,{F:5,G:10});const s=S.step([1],f);check(s.accepted&&S.forward===s.halvings+1&&S.used===10+5*S.forward,"trial accounting");
  const zero=new WorkBudget(0,{F:5,G:10});check(zero.step([1],()=>{throw Error("must not evaluate");}).status==="budget_exhausted","preflight");
  reject(()=>S.step([1],f,{maxHalvings:41}));reject(()=>new WorkBudget(100,{F:5,G:10},{maxGradient:129}));
 });
 test("invalid shapes or query labels rejected even when memory disabled",()=>{
  reject(()=>evaluate(layouts[5],fixtureParams(layouts[5]),{...q,support:[{x,y:8,g:"g"}]}));reject(()=>objective(layouts[1],fixtureParams(layouts[1]),[{...q,y:null}]));
 });
 const costs=[];
 for(const n of [0,1,4,16,32,64,128,256]){
  const support=Array.from({length:n},(_,i)=>({x:i%2?x:z,y:i%3,g:"g"+Math.floor(i/4)})),qs=[{...q,support}];
  const out=layouts.slice(0,3).map(L=>({model:L.mode,...budgetPlan(L,qs)}));
  costs.push({N:n,models:out.map(s=>({model:s.model,forwardMAC:s.forward.fMAC,forwardWork:s.F,gradientWork:s.G,forwardSpecial:s.forward.fSpecial,backwardSpecial:s.gradient.bSpecial}))});
 }
 const budget=budgetPlan(layouts[0],queries),caps=[.25,.5,1].map(x=>Math.floor(x*128*(budget.F+budget.G)));
 return {passed:tests.filter(t=>t.status==="PASS").length,failed:tests.filter(t=>t.status==="FAIL").length,tests,layouts:layouts.map(l=>({model:l.mode,H:l.H,parameters:l.N})),coordinateComparisons:coords,maxGradientDiscrepancy:maxGradError,maxLossDiscrepancy:maxLossError,finiteDifferenceCoordinates:fdChecks,maxFiniteDifferenceError:maxFD,activeBlockChecks:activeBlocks,historicalERGradientError:referenceError,planChecks,independentGenericOracleCases:oracleChecks,costs,fixtureBudgetCaps:caps,scope:"Mathematical fixtures and shape-derived arithmetic proxy only. No model fitting, wall-clock benchmark, hardware FLOPs, efficacy or M4."};
}
export {stats, layout, evaluate, objective, budgetPlan, WorkBudget, countTape, costZero, addCost, work};
if(process.argv[1]&&import.meta.url===pathToFileURL(process.argv[1]).href){const result=run();console.log(JSON.stringify(result,null,2));if(result.failed)process.exitCode=1;}
