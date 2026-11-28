// Scalar reverse-mode cross-check derived from math-full-shape-v0.2.mjs at 41d8ee0d616ab32e13348b704324cc246952b83c.
// Only AD primitive/layout and scalar objective adapter differ; historical file preserved.
// RTM M3 full-shape mathematical witness; no learned performance claim.
const C={"fields":9,"embed":8,"x":81,"h":64,"m":32,"latent":26,"y":5,"P":36,"eps":0.25,"kappa":0.01,"lambda2":0.0001,"Nmax":256,"V":[4,4,4,4,4,4,4,4,4]};

// Scalar reverse AD over the pinned historical forward graph.
let tape=[];
function D(v){return {v,i:-1};}
function input(v){const i=tape.length;tape.push([-1,0,-1,0]);return {v,i};}
function node(v,a,wa,b=D(0),wb=0){
 if(a.i<0&&b.i<0)return D(v);
 const i=tape.length;tape.push([a.i,wa,b.i,wb]);return {v,i};
}
function da(a,b){return node(a.v+b.v,a,1,b,1);}
function ds(a,b){return node(a.v-b.v,a,1,b,-1);}
function dm(a,b){return node(a.v*b.v,a,b.v,b,a.v);}
function dd(a,b){return node(a.v/b.v,a,1/b.v,b,-a.v/(b.v*b.v));}
function de(a){const x=Math.exp(a.v);return node(x,a,x);}
function dt(a){const b=-2*Math.abs(a.v),d=1+Math.exp(b);return node(Math.tanh(a.v),a,Math.exp(Math.log(4)+b)/(d*d));}
function scalarTanhProbe(z){tape=[];const a=input(z),out=dt(a),g=reverse(out,1)[0];tape=[];return {value:out.v,gradient:g};}
function dl(a){return node(Math.log(a.v),a,1/a.v);}
function dsig(a){const e=Math.exp(-Math.abs(a.v)),d=1+e;return node(a.v>=0?1/d:e/d,a,e/(d*d));}
function scalarSigmoidProbe(z){tape=[];const a=input(z),out=dsig(a),g=reverse(out,1)[0];tape=[];return {value:out.v,gradient:g};}
function dsum(a){return a.reduce(da,D(0));}
function reverse(out,n){
 const g=new Float64Array(tape.length);if(out.i>=0)g[out.i]=1;
 for(let i=tape.length-1;i>=0;i--){const [a,wa,b,wb]=tape[i],v=g[i];if(a>=0)g[a]+=wa*v;if(b>=0)g[b]+=wb*v;}
 return Array.from(g.slice(0,n));
}
function check(ok,msg){if(!ok)throw Error(msg);}

function pairs(){const p=[];for(let j=0;j<C.fields;j++)for(let k=j+1;k<C.fields;k++)p.push([j,k]);return p;}

function blocks(){return [["emb",C.V.reduce((a,b)=>a+b,0)*C.embed],["Wh",C.h*C.x+C.h],["Wk",C.m*C.x+C.m],["Wq",C.m*C.h],["Wu",C.latent*(C.x+C.y+1)+C.latent],["slot",C.P*C.embed],["scale",C.P],["Wc",C.m*C.embed+C.m],["Wr",C.m*(C.embed+C.m+1)+C.m],["gate",C.h+2*C.m+1],["Wo",C.h*2*C.m],["Wy",C.y*C.h+C.y]];}

function layout(params,direction){
 const out={};let at=0;
 for(const [name,size] of blocks()){out[name]=params.slice(at,at+size).map(input);at+=size;}
 check(at===params.length,"parameter layout");return out;
}

function affine(w,x,out,bias=true){
 const d=x.length;check(w.length===out*d+(bias?out:0),"affine dimension");
 return Array.from({length:out},(_,j)=>{let v=bias?w[out*d+j]:D(0);for(let i=0;i<d;i++)v=da(v,dm(w[j*d+i],x[i]));return v;});
}

function dot(a,b){check(a.length===b.length,"dot shape");return dsum(a.map((v,i)=>dm(v,b[i])));}

function vecAdd(a,b){check(a.length===b.length,"addition shape");return a.map((v,j)=>da(v,b[j]));}

function weighted(a,w){return a.map(v=>dm(v,w));}

function vec0(n){return Array.from({length:n},()=>D(0));}

function softmax(z){const mx=Math.max(...z.map(v=>v.v));const a=z.map(v=>de(ds(v,D(mx)))),den=dsum(a);return a.map(v=>dd(v,den));}

function features(w,cats){
 check(Array.isArray(cats)&&cats.length===C.fields,"field dimension");let off=0,es=[],mask=[];
 for(let j=0;j<C.fields;j++){const v=cats[j];check(Number.isInteger(v)&&v>=0&&v<C.V[j],"vocab");es.push(w.emb.slice(off+v*C.embed,off+(v+1)*C.embed).map(dt));mask.push(v>=2?1:0);off+=C.V[j]*C.embed;}
 const x=es.flat().concat(mask.map(v=>D(v)));check(x.length===C.x,"feature dimension");return {x,es,mask};
}

function signature(f,j,k){return f.es[j].concat(f.es[k],f.es[j].map((v,i)=>dm(v,f.es[k][i])));}

function forward(params,direction,cats,rows,p0=[.2,.2,.2,.2,.2]){
 check(rows.length<=C.Nmax,"support budget");check(p0.length===C.y&&p0.every(v=>Number.isFinite(v)&&v>=.01)&&Math.abs(p0.reduce((a,b)=>a+b,0)-1)<1e-12,"prior");
 const w=layout(params,direction),q=features(w,cats),h=affine(w.Wh,q.x,C.h).map(dt);
 const kq=vecAdd(affine(w.Wk,q.x,C.m),affine(w.Wq,h,C.m,false)).map(dt);
 const ready=q.mask.every(v=>v===1),support=ready?rows:[];
 const sizes=new Map();for(const r of support)sizes.set(r.g,(sizes.get(r.g)??0)+1);
 const fs=support.map(r=>{
   check(r.y===null||Number.isInteger(r.y)&&r.y>=0&&r.y<C.y,"outcome");
   const f=features(w,r.x),out=Array.from({length:C.y+1},(_,j)=>D(Number(j===(r.y===null?C.y:r.y))));
   const u=out.concat(affine(w.Wu,f.x.concat(out),C.latent).map(dt));
   check(u.length===C.m,"value dimension");return {f,u,k:affine(w.Wk,f.x,C.m).map(dt),g:r.g,weight:1/sizes.get(r.g)};
 });
 const norm=Math.sqrt(C.m);
 let Se=vec0(C.m),ne=D(C.eps);
 for(const i of fs){const a=dm(D(i.weight),de(dd(dot(kq,i.k),D(norm))));Se=vecAdd(Se,weighted(i.u,a));ne=da(ne,a);}
 const mE=Se.map(v=>dd(v,ne));
 let SrRead=vec0(C.m),nrRead=D(C.eps),masses=[],pairList=pairs();
 for(let r=0;r<pairList.length;r++){
  const [j,k]=pairList[r],tq=signature(q,j,k);let Sr=vec0(C.m),n=D(0);
  const scale=da(D(1),dsig(w.scale[r]));
  for(const i of fs){
   if(!q.mask[j]||!q.mask[k]||!i.f.mask[j]||!i.f.mask[k])continue;
   const ti=signature(i.f,j,k),delta=ti.map((v,l)=>ds(v,tq[l])),dist=dd(dot(delta,delta),D(3*C.embed));
   const alpha=dm(D(i.weight/C.P),de(dm(D(-1),dm(scale,dist))));
   Sr=vecAdd(Sr,weighted(i.u,alpha));n=da(n,alpha);
  }
  masses.push(n.v);
  const z=Sr.map(v=>dd(v,da(n,D(C.eps)))).concat(dl(da(D(1),n)));
  const c=w.slot.slice(r*C.embed,(r+1)*C.embed).map(dt),kr=affine(w.Wc,c,C.m).map(dt),vr=affine(w.Wr,c.concat(z),C.m).map(dt);
  const a=dm(n,de(dd(dot(kq,kr),D(norm))));
  SrRead=vecAdd(SrRead,weighted(vr,a));nrRead=da(nrRead,a);
 }
 check(pairList.length===C.P,"pair count");
 const mR=SrRead.map(v=>dd(v,nrRead)),memory=mE.concat(mR);
 const g=support.length?dsig(affine(w.gate,h.concat(memory),1)[0]):D(0);
 const hplus=vecAdd(h,weighted(affine(w.Wo,memory,C.h,false),g));
 const logits=affine(w.Wy,hplus,C.y).map((v,j)=>da(v,D(Math.log(p0[j]))));
 const s=softmax(logits),prob=s.map((v,j)=>da(dm(D(1-C.kappa),v),D(C.kappa*p0[j])));
 return {prob,h:h.map(v=>v.v),hplus:hplus.map(v=>v.v),mE:mE.map(v=>v.v),mR:mR.map(v=>v.v),masses,groups:sizes.size,forcedAbstain:!ready};
}

function objective(params,direction,queries){
 let num=D(0),den=0;const size=new Map();for(const q of queries)size.set(q.g,(size.get(q.g)??0)+1);
 for(const q of queries){
  if(q.y===null)continue;
  const w=1/size.get(q.g);den+=w;
  const p=forward(params,direction,q.x,q.support,q.p0).prob[q.y];
  num=da(num,dm(D(-w),dl(p)));
 }
 check(den>0,"no labeled queries");
 let reg=D(0);for(let i=0;i<params.length;i++){const p=D(params[i],direction?.[i]??0);reg=da(reg,dm(p,p));}
 return da(dd(num,D(den)),dm(D(C.lambda2/(2*params.length)),reg));
}

function scalarObjective(params,queries){
 const sizes=new Map();for(const q of queries)sizes.set(q.g,(sizes.get(q.g)??0)+1);
 let den=0,loss=0;const grad=new Float64Array(params.length);
 for(const q of queries){if(q.y===null)continue;const w=1/sizes.get(q.g);den+=w;tape=[];
  const f=forward(params,null,q.x,q.support,q.p0);const out=dm(D(-1),dl(f.prob[q.y]));
  const g=reverse(out,params.length);loss+=w*out.v;for(let i=0;i<g.length;i++)grad[i]+=w*g[i];
 }
 check(den>0,"no labeled queries");let reg=0;
 for(let i=0;i<params.length;i++){reg+=params[i]*params[i];grad[i]=grad[i]/den+C.lambda2*params[i]/params.length;}
 tape=[];return {loss:loss/den+C.lambda2*reg/(2*params.length),grad:Array.from(grad)};
}

export {scalarObjective,scalarSigmoidProbe,scalarTanhProbe};
