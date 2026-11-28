import { pathToFileURL } from "node:url";
// M3 reverse-mode and projected optimizer verification. No M4 training or benchmark.
import {scalarObjective,scalarSigmoidProbe,scalarTanhProbe} from './math-scalar-reverse-v0.2.mjs';
import {readFileSync} from 'node:fs';
const C={"J":9,"d":8,"X":81,"H":64,"M":32,"U":26,"Y":5,"P":36,"V":[4,4,4,4,4,4,4,4,4],"eps":0.25,"kappa":0.01,"l2":0.0001,"cap":256};
const shapes=[["emb",288],["Wh",5248],["Wk",2624],["Wq",2048],["Wu",2288],["slot",288],["scale",36],["Wc",288],["Wr",1344],["gate",129],["Wo",4096],["Wy",325]];
const N=shapes.reduce((n,x)=>n+x[1],0);

function ok(v,msg){if(!v)throw Error(msg);}

function finite(a){return Array.from(a).every(Number.isFinite);}

function dotNum(a,b){let t=0;for(let i=0;i<a.length;i++)t+=a[i]*b[i];return t;}

function maxAbs(a){let m=0;for(const v of a)m=Math.max(m,Math.abs(v));return m;}

function maxDiff(a,b){ok(a.length===b.length,"shape diff");return maxAbs(a.map((v,j)=>v-b[j]));}

function stableSigmoid(z){const e=Math.exp(-Math.abs(z));return z>=0?1/(1+e):e/(1+e);}
function stableSigmoidSlope(z){const e=Math.exp(-Math.abs(z)),d=1+e;return e/(d*d);}
function stableTanhSlope(z){const a=-2*Math.abs(z),d=1+Math.exp(a);return Math.exp(Math.log(4)+a)/(d*d);}
class VectorTape {
 constructor(){this.t=[];}
 node(v,back=null){const n={v:Float64Array.from(v),g:new Float64Array(v.length),back};if(back)this.t.push(n);return n;}
 c(v){return this.node(typeof v==="number"?[v]:v);}
 zero(n){return this.c(Array(n).fill(0));}
 slice(x,start,len){return this.node(x.v.slice(start,start+len),g=>{for(let i=0;i<len;i++)x.g[start+i]+=g[i];});}
 cat(...xs){const v=xs.flatMap(x=>Array.from(x.v));return this.node(v,g=>{let off=0;for(const x of xs){for(let i=0;i<x.v.length;i++)x.g[i]+=g[off+i];off+=x.v.length;}});}
 plus(a,b){ok(a.v.length===b.v.length,"plus shape");return this.node(a.v.map((v,i)=>v+b.v[i]),g=>{for(let i=0;i<g.length;i++){a.g[i]+=g[i];b.g[i]+=g[i];}});}
 minus(a,b){ok(a.v.length===b.v.length,"minus shape");return this.node(a.v.map((v,i)=>v-b.v[i]),g=>{for(let i=0;i<g.length;i++){a.g[i]+=g[i];b.g[i]-=g[i];}});}
 had(a,b){ok(a.v.length===b.v.length,"had shape");return this.node(a.v.map((v,i)=>v*b.v[i]),g=>{for(let i=0;i<g.length;i++){a.g[i]+=g[i]*b.v[i];b.g[i]+=g[i]*a.v[i];}});}
 dot(a,b){ok(a.v.length===b.v.length,"dot shape");return this.node([dotNum(a.v,b.v)],g=>{for(let i=0;i<a.v.length;i++){a.g[i]+=g[0]*b.v[i];b.g[i]+=g[0]*a.v[i];}});}
 scale(a,s){ok(s.v.length===1,"scale shape");return this.node(a.v.map(v=>v*s.v[0]),g=>{for(let i=0;i<g.length;i++)a.g[i]+=g[i]*s.v[0];s.g[0]+=dotNum(g,a.v);});}
 divide(a,s){ok(s.v.length===1&&s.v[0]>0,"denominator");const z=s.v[0];return this.node(a.v.map(v=>v/z),g=>{for(let i=0;i<g.length;i++)a.g[i]+=g[i]/z;s.g[0]-=dotNum(g,a.v)/(z*z);});}
 affine(w,x,out,bias=true){
  const d=x.v.length;ok(w.v.length===out*d+(bias?out:0),"affine shape");
  const y=new Float64Array(out);for(let j=0;j<out;j++){let z=bias?w.v[out*d+j]:0;for(let i=0;i<d;i++)z+=w.v[j*d+i]*x.v[i];y[j]=z;}
  return this.node(y,g=>{for(let j=0;j<out;j++){if(bias)w.g[out*d+j]+=g[j];for(let i=0;i<d;i++){w.g[j*d+i]+=g[j]*x.v[i];x.g[i]+=g[j]*w.v[j*d+i];}}});
 }
 unary(x,fn,deriv){const v=x.v.map(fn);return this.node(v,g=>{for(let i=0;i<g.length;i++)x.g[i]+=g[i]*deriv(x.v[i],v[i]);});}
 tanh(x){return this.unary(x,Math.tanh,z=>stableTanhSlope(z));}
 sigmoid(x){return this.unary(x,stableSigmoid,z=>stableSigmoidSlope(z));}
 exp(x){return this.unary(x,Math.exp,(_,y)=>y);}
 log(x){ok(x.v.every(v=>v>0),"log");return this.unary(x,Math.log,v=>1/v);}
 softmax(x){
  const mx=Math.max(...x.v),s=x.v.map(v=>Math.exp(v-mx)),z=s.reduce((a,b)=>a+b,0),p=s.map(v=>v/z);
  return this.node(p,g=>{const inner=dotNum(g,p);for(let j=0;j<g.length;j++)x.g[j]+=p[j]*(g[j]-inner);});
 }
 backward(out){ok(out.v.length===1,"loss scalar");out.g[0]=1;for(let i=this.t.length-1;i>=0;i--)this.t[i].back(this.t[i].g);}
}

function validateParams(params){ok(params.length===N&&finite(params)&&params.every(v=>v>=-5&&v<=5),"parameter domain");}

function feature(T,W,cats){
 ok(Array.isArray(cats)&&cats.length===C.J,"field count");let off=0;const e=[],mask=[];
 for(let j=0;j<C.J;j++){const v=cats[j];ok(Number.isInteger(v)&&v>=0&&v<C.V[j],"category domain");e.push(T.tanh(T.slice(W.emb,off+v*C.d,C.d)));mask.push(Number(v>=2));off+=C.V[j]*C.d;}
 return {e,mask,x:T.cat(...e,T.c(mask))};
}

function pairSignature(T,f,j,k){return T.cat(f.e[j],f.e[k],T.had(f.e[j],f.e[k]));}

function vectorForward(params,q,needGrad=true,audit=null){
 ok(audit===null||(!needGrad&&q.y===null&&typeof audit.reduce==="function"),"exact audit is inference-only");
 validateParams(params);ok(q.support.length<=C.cap,"support cap");
 const p0=q.p0??[.2,.2,.2,.2,.2];ok(p0.length===5&&p0.every(v=>Number.isFinite(v)&&v>=.01)&&Math.abs(p0.reduce((a,b)=>a+b,0)-1)<1e-12,"prior");
 const T=new VectorTape(),W={};let off=0;for(const [name,n] of shapes){W[name]=T.c(params.slice(off,off+n));off+=n;}
 const F=feature(T,W,q.x),h=T.tanh(T.affine(W.Wh,F.x,C.H));
 const kq=T.tanh(T.plus(T.affine(W.Wk,F.x,C.M),T.affine(W.Wq,h,C.M,false)));
 const ready=F.mask.every(Boolean),rows=ready?q.support:[],sizes=new Map();
 for(const r of rows){ok(typeof r.g==="string"&&r.g.length>0,"group");sizes.set(r.g,(sizes.get(r.g)??0)+1);}
 const fs=rows.map((r,index)=>{ok(r.y===null||Number.isInteger(r.y)&&r.y>=0&&r.y<C.Y,"label");const f=feature(T,W,r.x),o=T.c(Array.from({length:6},(_,j)=>Number(j===(r.y===null?5:r.y))));
  return {f,u:T.cat(o,T.tanh(T.affine(W.Wu,T.cat(f.x,o),C.U))),k:T.tanh(T.affine(W.Wk,f.x,C.M)),w:1/sizes.get(r.g),index,group:r.g};
 });
 const inv=T.c(1/Math.sqrt(C.M));
 let se=T.zero(C.M),ne=T.c(C.eps);const eTerms=[];
 for(const i of fs){const b=T.scale(T.exp(T.scale(T.dot(kq,i.k),inv)),T.c(i.w)),v=T.scale(i.u,b);se=T.plus(se,v);ne=T.plus(ne,b);if(audit)eTerms.push({index:i.index,group:i.group,term:[...v.v,b.v[0]]});}
 if(audit){const t=audit.reduce(0,eTerms);ok(t.length===C.M+1&&finite(t)&&t[C.M]>=0,"audit E shape");se=T.c(t.slice(0,C.M));ne=T.plus(T.c(C.eps),T.c(t[C.M]));}
 const mE=T.divide(se,ne);
 let rr=T.zero(C.M),rn=T.c(C.eps),r=0;const masses=[];
 for(let j=0;j<C.J;j++)for(let k=j+1;k<C.J;k++,r++){
  const tq=pairSignature(T,F,j,k),gamma=T.plus(T.c(1),T.sigmoid(T.slice(W.scale,r,1)));
  let S=T.zero(C.M),n=T.c(0);const rTerms=[];
  for(const i of fs){
   if(!F.mask[j]||!F.mask[k]||!i.f.mask[j]||!i.f.mask[k])continue;
   const diff=T.minus(pairSignature(T,i.f,j,k),tq),dist=T.scale(T.dot(diff,diff),T.c(1/(3*C.d)));
   const a=T.scale(T.exp(T.scale(T.had(gamma,dist),T.c(-1))),T.c(i.w/C.P));
   const v=T.scale(i.u,a);S=T.plus(S,v);n=T.plus(n,a);if(audit)rTerms.push({index:i.index,group:i.group,term:[...v.v,a.v[0]]});
  }
  if(audit){const t=audit.reduce(r+1,rTerms);ok(t.length===C.M+1&&finite(t)&&t[C.M]>=0,"audit R shape");S=T.c(t.slice(0,C.M));n=T.c(t[C.M]);}
  masses.push(n.v[0]);const z=T.cat(T.divide(S,T.plus(n,T.c(C.eps))),T.log(T.plus(n,T.c(1))));
  const c=T.tanh(T.slice(W.slot,r*C.d,C.d)),kr=T.tanh(T.affine(W.Wc,c,C.M)),vr=T.tanh(T.affine(W.Wr,T.cat(c,z),C.M));
  const a=T.had(n,T.exp(T.scale(T.dot(kq,kr),inv)));rr=T.plus(rr,T.scale(vr,a));rn=T.plus(rn,a);
 }
 const mR=T.divide(rr,rn),memory=T.cat(mE,mR),g=rows.length?T.sigmoid(T.affine(W.gate,T.cat(h,memory),1)):T.c(0);
 const hp=T.plus(h,T.scale(T.affine(W.Wo,memory,C.H,false),g));
 const s=T.softmax(T.plus(T.affine(W.Wy,hp,C.Y),T.c(p0.map(Math.log))));
 const p=T.plus(T.scale(s,T.c(1-C.kappa)),T.c(p0.map(v=>C.kappa*v)));
 ok(finite(p.v)&&p.v.every((v,j)=>v>=C.kappa*p0[j]-1e-14),"probability");
 let loss=null,grad=null;
 if(q.y!==null){ok(Number.isInteger(q.y)&&q.y>=0&&q.y<C.Y,"query label");
  const L=T.scale(T.log(T.slice(p,q.y,1)),T.c(-1));loss=L.v[0];
  if(needGrad){T.backward(L);grad=shapes.flatMap(([name])=>Array.from(W[name].g));ok(grad.length===N&&finite(grad),"gradient");}
 }
 return {loss,grad,p:Array.from(p.v),h:Array.from(h.v),hp:Array.from(hp.v),mE:Array.from(mE.v),mR:Array.from(mR.v),masses};
}

function vectorObjective(params,queries,needGrad=true){
 validateParams(params);const sizes=new Map();for(const q of queries){ok(typeof q.g==="string"&&q.g.length>0,"query group");sizes.set(q.g,(sizes.get(q.g)??0)+1);}
 let den=0,num=0;const g=new Float64Array(N);
 for(const q of queries){if(q.y===null)continue;const w=1/sizes.get(q.g),r=vectorForward(params,q,needGrad);den+=w;num+=w*r.loss;if(needGrad)for(let j=0;j<N;j++)g[j]+=w*r.grad[j];}
 ok(den>0,"no labeled queries");
 const loss=num/den+C.l2*dotNum(params,params)/(2*N);
 return {loss,grad:needGrad?Array.from(g,(v,j)=>v/den+C.l2*params[j]/N):null};
}

function clamp(v){return Math.min(5,Math.max(-5,v));}

function projectedStep(params,evaluate,{tolerance=1e-7,maxHalvings=40}={}){
 ok(Array.isArray(params)&&params.length>0&&finite(params)&&params.every(v=>v>=-5&&v<=5),"optimizer domain");
 ok(Number.isFinite(tolerance)&&tolerance>=0&&Number.isInteger(maxHalvings)&&maxHalvings>=0&&maxHalvings<=52,"optimizer configuration");
 const initial=evaluate(params,true);
 if(!Number.isFinite(initial.loss)||!initial.grad||initial.grad.length!==params.length||!finite(initial.grad))return {status:"invalid_objective",params:params.slice(),loss:null};
 const residual=maxAbs(params.map((v,i)=>v-clamp(v-initial.grad[i])));
 if(residual<=tolerance)return {status:"stationary_tolerance",params:params.slice(),loss:initial.loss,residual,accepted:false};
 for(let k=0;k<=maxHalvings;k++){
  const eta=2**(-k),trial=params.map((v,i)=>clamp(v-eta*initial.grad[i])),d=trial.map((v,i)=>v-params[i]),norm2=dotNum(d,d);
  if(norm2===0)break;
  const loss=evaluate(trial,false).loss;
  if(!Number.isFinite(loss))continue;
  const decrease=initial.loss-loss,required=norm2/(2*eta),roundoff=8*Number.EPSILON*Math.max(1,Math.abs(initial.loss),Math.abs(loss));
  if(decrease>=required&&decrease>roundoff)return {status:"accepted",params:trial,loss,previousLoss:initial.loss,residual,eta,halvings:k,requiredDecrease:required,actualDecrease:decrease,accepted:true};
 }
 return {status:"no_certified_step",params:params.slice(),loss:initial.loss,residual,accepted:false};
}

function optimize(params,evaluate,{maxIterations=128,tolerance=1e-7,maxHalvings=40}={}){
 ok(Number.isInteger(maxIterations)&&maxIterations>=0&&maxIterations<=128,"iteration budget");
 ok(Array.isArray(params)&&params.length>0&&finite(params)&&params.every(v=>v>=-5&&v<=5),"optimizer domain");
 ok(Number.isFinite(tolerance)&&tolerance>=0&&Number.isInteger(maxHalvings)&&maxHalvings>=0&&maxHalvings<=52,"optimizer configuration");
 let x=params.slice(),trace=[];
 for(let i=0;i<maxIterations;i++){const step=projectedStep(x,evaluate,{tolerance,maxHalvings});trace.push({status:step.status,loss:step.loss,eta:step.eta??null,residual:step.residual??null});if(!step.accepted)return {status:step.status,params:step.params,trace};x=step.params;}
 return {status:"budget_exhausted",params:x,trace};
}

function run(S,dual){
 const tests=[];const test=(name,fn)=>{try{fn();tests.push({name,status:"PASS"});}catch(e){tests.push({name,status:"FAIL",error:String(e)});}};
 const near=(a,b,t=1e-11)=>Math.abs(a-b)<=t;
 const rejects=fn=>{let rejected=false;try{fn();}catch{rejected=true;}ok(rejected,"expected failure");};
 const x=[2,3,2,3,2,3,2,3,2],z=[3,2,3,2,3,2,3,2,3],w=[2,2,3,3,2,3,3,2,2],m=[2,3,2,3,2,0,2,3,2];
 const rows=[{x,y:0,g:"g1"},{x:z,y:2,g:"g1"},{x:w,y:null,g:"g2"},{x:m,y:1,g:"g3"}];
 const Q=[{x,y:0,g:"q1",support:rows},{x:z,y:2,g:"q1",support:rows,p0:[.6,.1,.1,.1,.1]},{x:w,y:3,g:"q2",support:rows},{x:w,y:null,g:"q2",support:rows}];
 const params=Array.from({length:N},(_,i)=>.09*Math.sin((i+1)*.31)+.03*Math.cos((i+1)*.73));
 const p2=Array.from({length:N},(_,i)=>.14*Math.cos((i+1)*.09));
 const p3=Array.from({length:N},(_,i)=>i%3===0?5:i%3===1?-5:0);
 let coordinates=0,fdChecks=0,dirChecks=0,gradMax=0,forwardMax=0,fdMax=0,dirMax=0;
 test("full coordinate vector VJP vs scalar reverse on pinned graph, regular and boundary fixtures",()=>{
  const fixtures=[[params,Q],[p2,[{x:m,y:4,g:"a",support:rows},{x:z,y:1,g:"b",support:[]}]],[p3,[{x,y:2,g:"a",support:rows,p0:[.96,.01,.01,.01,.01]}]]];
  for(const [p,qs] of fixtures){
   const a=vectorObjective(p,qs),b=S.scalarObjective(p,qs),d=dual.objective(p,null,qs).v;
   forwardMax=Math.max(forwardMax,Math.abs(a.loss-b.loss),Math.abs(a.loss-d));ok(near(a.loss,b.loss,1e-9)&&near(a.loss,d,1e-9),"objective mismatch");
   for(let j=0;j<N;j++){const err=Math.abs(a.grad[j]-b.grad[j]);gradMax=Math.max(gradMax,err);ok(err<=2e-10*(1+Math.abs(b.grad[j])),"gradient "+j+" "+err);coordinates++;}
  }
 });
 test("per-block directional derivatives against historic forward dual and central finite differences",()=>{
  const a=vectorObjective(params,Q);let off=0;const dirs=shapes.map(([name,n])=>{const d=Array(N).fill(0);for(let j=0;j<n;j++)d[off+j]=Math.cos((j+1)*.43);off+=n;return [name,d];});
  dirs.push(["all",params.map((_,i)=>Math.sin((i+1)*.39))]);
  for(const [name,d0] of dirs){const norm=Math.sqrt(dotNum(d0,d0)),d=d0.map(v=>v/norm),h=1e-5,ad=dotNum(a.grad,d),forward=dual.objective(params,d,Q).d;
   const fd=(vectorObjective(params.map((v,j)=>v+h*d[j]),Q,false).loss-vectorObjective(params.map((v,j)=>v-h*d[j]),Q,false).loss)/(2*h);
   dirMax=Math.max(dirMax,Math.abs(ad-forward),Math.abs(ad-fd));ok(near(ad,forward,2e-10)&&near(ad,fd,5e-8),name);dirChecks++;
  }
 });
 test("finite difference selected coordinates in every parameter block",()=>{
  const a=vectorObjective(params,Q);let off=0;
  for(const [name,n] of shapes){let largest=off;for(let j=off;j<off+n;j++)if(Math.abs(a.grad[j])>Math.abs(a.grad[largest]))largest=j;const js=new Set([largest,off+Math.floor(n/2)]);
   for(const j of js){const h=1e-5,p=params.slice(),m=params.slice();p[j]+=h;m[j]-=h;const fd=(vectorObjective(p,Q,false).loss-vectorObjective(m,Q,false).loss)/(2*h),err=Math.abs(fd-a.grad[j]);fdMax=Math.max(fdMax,err);ok(err<=5e-8*(1+Math.abs(fd)),name+" "+j);fdChecks++;}
   off+=n;
  }
 });
 test("full forward empty/missing query identity, bounded memory and simplex",()=>{
  for(const q of [{x,y:0,support:[]},{x:m,y:0,support:rows}]){
   const f=vectorForward(params,q);ok(maxDiff(f.h,f.hp)===0&&maxAbs(f.mE)===0&&maxAbs(f.mR)===0,"identity");
  }
  const f=vectorForward(p3,{x,y:0,support:rows,p0:[.96,.01,.01,.01,.01]});
  ok(Math.abs(f.p.reduce((a,b)=>a+b,0)-1)<1e-12&&f.p.every(v=>v>=1e-4-1e-14),"simplex");ok(maxAbs(f.mE)<=1+1e-12&&maxAbs(f.mR)<=1+1e-12,"bounded memory");
 });
 test("invalid parameter / labels / support / zero denominator rejected",()=>{
  rejects(()=>vectorObjective(params.map((v,j)=>j? v:NaN),Q));rejects(()=>vectorObjective(params.map((v,j)=>j?v:5.01),Q));
  rejects(()=>vectorObjective(params,[{...Q[0],y:7}]));rejects(()=>vectorObjective(params,[{...Q[0],y:null}]));
  rejects(()=>vectorObjective(params,[{...Q[0],support:Array(257).fill(rows[0])}]));
  rejects(()=>vectorObjective(params,[{...Q[0],support:[{...rows[0],g:""}]}]));
 });
 test("projected backtracking quadratic forces step reduction and strict certified descent",()=>{
  const f=(p,w)=>({loss:10*p[0]**2,grad:w?[20*p[0]]:null}),r=projectedStep([1],f);
  ok(r.accepted&&r.halvings>0&&r.actualDecrease>=r.requiredDecrease&&r.loss<r.previousLoss,"quadratic Armijo");
 });
 test("box constrained stationary point and clipped update",()=>{
  const f=(p,w)=>({loss:(p[0]-9)**2,grad:w?[2*(p[0]-9)]:null});
  const a=projectedStep([5],f),b=projectedStep([4],f);ok(a.status==="stationary_tolerance"&&!a.accepted&&a.residual===0,"boundary KKT");
  ok(b.accepted&&b.params[0]===5,"clipping");
 });
 test("invalid objective, uncertifiable decrease, iteration budget do not claim convergence",()=>{
  const bad=projectedStep([0],()=>({loss:NaN,grad:[1]}));ok(bad.status==="invalid_objective"&&bad.params[0]===0,"nonfinite");
  const f=()=>({loss:1,grad:[1]}),r=projectedStep([0],f,{maxHalvings:3,tolerance:0});ok(r.status==="no_certified_step"&&r.params[0]===0,"false convergence");
  const budget=optimize([1],(p,w)=>({loss:p[0]**2,grad:w?[2*p[0]]:null}),{maxIterations:0});ok(budget.status==="budget_exhausted"&&budget.params[0]===1,"budget");
 });
 let saturationFixture=[];
 test("stable sigmoid slopes remain representable at both ends of the specified gate range",()=>{
  for(const z of [-645,-400,-40,0,40,400,645]){
   const T=new VectorTape(),x=T.c(z),y=T.sigmoid(x);T.backward(y);
   const ref=S.scalarSigmoidProbe(z),expected=stableSigmoidSlope(z);
   ok(expected>0&&Number.isFinite(expected)&&Number.isFinite(y.v[0]),"nonfinite saturation");
   ok(Math.abs(x.g[0]/expected-1)<1e-14&&Math.abs(ref.gradient/expected-1)<1e-14,"saturation slope");
   saturationFixture.push({z,gradient:x.g[0]});
  }
  const e=Math.exp(645),naive=e/(e*e);
  ok(naive===0&&stableSigmoidSlope(-645)>0&&stableSigmoid(645)*(1-stableSigmoid(645))===0,"naive derivative counterexample");
 });
 let tanhSaturationFixture=[];
 test("stable tanh slopes avoid premature zero and expose unavoidable underflow",()=>{
  for(const z of [-400,-350,-100,-40,0,40,100,350,400]){
   const T=new VectorTape(),x=T.c(z),y=T.tanh(x);T.backward(y);
   const ref=S.scalarTanhProbe(z),expected=stableTanhSlope(z);
   ok(Number.isFinite(x.g[0])&&Number.isFinite(ref.gradient),"nonfinite tanh slope");
   if(Math.abs(z)<=350)ok(expected>0&&Math.abs(x.g[0]/expected-1)<1e-14&&Math.abs(ref.gradient/expected-1)<1e-14,"tanh slope");
   else ok(expected===0&&x.g[0]===0&&ref.gradient===0,"expected representational underflow");
   tanhSaturationFixture.push({z,gradient:x.g[0]});
  }
  ok(1-Math.tanh(40)**2===0&&stableTanhSlope(40)>0,"naive derivative counterexample");
 });
 let activeBlocks=[];
 test("data gradient (regularization removed) reaches all parameter blocks on nondegenerate fixture",()=>{
  const out=vectorObjective(params,Q);let off=0;
  for(const [name,n] of shapes){let m=0;for(let j=off;j<off+n;j++)m=Math.max(m,Math.abs(out.grad[j]-C.l2*params[j]/N));
   ok(m>1e-12,"inactive data-gradient block "+name);activeBlocks.push({name,maxDataGradient:m});off+=n;
  }
 });
 test("empty-memory path has zero data gradient for memory-exclusive parameters",()=>{
  const out=vectorObjective(params,[{x,y:0,g:"q",support:[]}]);let off=0;
  for(const [name,n] of shapes){if(["Wk","Wq","Wu","slot","scale","Wc","Wr","gate","Wo"].includes(name)){
   for(let j=off;j<off+n;j++)ok(Math.abs(out.grad[j]-C.l2*params[j]/N)<=1e-16,"empty-path gradient "+name);
  }off+=n;}
 });
 test("iteration budget zero still validates parameter domain",()=>{
  rejects(()=>optimize([6],()=>({loss:0,grad:[0]}),{maxIterations:0}));
 });
 let optimizerFixture=null;
 test("one full-size projected step on mathematical fixture, not training",()=>{
  const r=projectedStep(params,(x,w)=>vectorObjective(x,Q,w));ok(r.accepted&&r.params.every(v=>v>=-5&&v<=5)&&r.actualDecrease>=r.requiredDecrease,"full model step");
  optimizerFixture={status:r.status,eta:r.eta,halvings:r.halvings,previousLoss:r.previousLoss,loss:r.loss,actualDecrease:r.actualDecrease,requiredDecrease:r.requiredDecrease};
 });
 return {passed:tests.filter(t=>t.status==="PASS").length,failed:tests.filter(t=>t.status==="FAIL").length,tests,parameterCount:N,coordinateComparisons:coordinates,finiteDifferenceCoordinates:fdChecks,directionalComparisons:dirChecks,maxCoordinateGradientError:gradMax,maxObjectiveError:forwardMax,maxFiniteDifferenceError:fdMax,maxDirectionalError:dirMax,activeDataGradientBlocks:activeBlocks,saturationFixture,tanhSaturationFixture,optimizerFixture,scope:"Full-coordinate cross-check of two independent reverse derivative implementations (one on the historical forward graph; vector VJPs separately implemented), small fixed mathematical fixtures only. No training run, no M4 efficacy, no all-input proof."};
}

export {vectorForward,vectorObjective,C,N,VectorTape,projectedStep,stableSigmoid,stableSigmoidSlope,stableTanhSlope,feature,pairSignature,validateParams,shapes,ok,finite};
if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {

// Execute only the known local historical mathematical witness body (no CLI test entry point).
const src=readFileSync(new URL('./math-full-shape-v0.2.mjs',import.meta.url),'utf8');
const marker=src.indexOf('\nfunction run(){');
if(marker<0)throw Error('historical source marker missing');
const dual=Function(src.slice(0,marker)+'\nreturn {objective};')();
const result=run({scalarObjective,scalarSigmoidProbe,scalarTanhProbe},dual);
console.log(JSON.stringify(result,null,2));
if(result.failed)process.exitCode=1;

}
