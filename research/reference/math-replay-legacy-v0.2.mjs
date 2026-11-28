// Frozen historical forward function from 5ca6484586950ca21d3ea255f481cf4e39071886, used only for regression comparison.
import {VectorTape,feature,pairSignature,validateParams,C,N,shapes,ok,finite} from './math-backward-v0.2.mjs';
function legacyForward(params,q,needGrad=true){
 validateParams(params);ok(q.support.length<=C.cap,"support cap");
 const p0=q.p0??[.2,.2,.2,.2,.2];ok(p0.length===5&&p0.every(v=>Number.isFinite(v)&&v>=.01)&&Math.abs(p0.reduce((a,b)=>a+b,0)-1)<1e-12,"prior");
 const T=new VectorTape(),W={};let off=0;for(const [name,n] of shapes){W[name]=T.c(params.slice(off,off+n));off+=n;}
 const F=feature(T,W,q.x),h=T.tanh(T.affine(W.Wh,F.x,C.H));
 const kq=T.tanh(T.plus(T.affine(W.Wk,F.x,C.M),T.affine(W.Wq,h,C.M,false)));
 const ready=F.mask.every(Boolean),rows=ready?q.support:[],sizes=new Map();
 for(const r of rows){ok(typeof r.g==="string"&&r.g.length>0,"group");sizes.set(r.g,(sizes.get(r.g)??0)+1);}
 const fs=rows.map(r=>{ok(r.y===null||Number.isInteger(r.y)&&r.y>=0&&r.y<C.Y,"label");const f=feature(T,W,r.x),o=T.c(Array.from({length:6},(_,j)=>Number(j===(r.y===null?5:r.y))));
  return {f,u:T.cat(o,T.tanh(T.affine(W.Wu,T.cat(f.x,o),C.U))),k:T.tanh(T.affine(W.Wk,f.x,C.M)),w:1/sizes.get(r.g)};
 });
 const inv=T.c(1/Math.sqrt(C.M));
 let se=T.zero(C.M),ne=T.c(C.eps);
 for(const i of fs){const b=T.scale(T.exp(T.scale(T.dot(kq,i.k),inv)),T.c(i.w));se=T.plus(se,T.scale(i.u,b));ne=T.plus(ne,b);}
 const mE=T.divide(se,ne);
 let rr=T.zero(C.M),rn=T.c(C.eps),r=0;const masses=[];
 for(let j=0;j<C.J;j++)for(let k=j+1;k<C.J;k++,r++){
  const tq=pairSignature(T,F,j,k),gamma=T.plus(T.c(1),T.sigmoid(T.slice(W.scale,r,1)));
  let S=T.zero(C.M),n=T.c(0);
  for(const i of fs){
   if(!F.mask[j]||!F.mask[k]||!i.f.mask[j]||!i.f.mask[k])continue;
   const diff=T.minus(pairSignature(T,i.f,j,k),tq),dist=T.scale(T.dot(diff,diff),T.c(1/(3*C.d)));
   const a=T.scale(T.exp(T.scale(T.had(gamma,dist),T.c(-1))),T.c(i.w/C.P));
   S=T.plus(S,T.scale(i.u,a));n=T.plus(n,a);
  }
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

export {legacyForward};
