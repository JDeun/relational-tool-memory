// RTM M3 full-shape mathematical witness; no learned performance claim.
const C={"fields":9,"embed":8,"x":81,"h":64,"m":32,"latent":26,"y":5,"P":36,"eps":0.25,"kappa":0.01,"lambda2":0.0001,"Nmax":256,"V":[4,4,4,4,4,4,4,4,4]};

function D(v,d=0){return {v,d};}

function da(a,b){return D(a.v+b.v,a.d+b.d);}

function ds(a,b){return D(a.v-b.v,a.d-b.d);}

function dm(a,b){return D(a.v*b.v,a.d*b.v+a.v*b.d);}

function dd(a,b){return D(a.v/b.v,(a.d*b.v-a.v*b.d)/(b.v*b.v));}

function de(a){const x=Math.exp(a.v);return D(x,x*a.d);}

function dt(a){const x=Math.tanh(a.v);return D(x,(1-x*x)*a.d);}

function dl(a){return D(Math.log(a.v),a.d/a.v);}

function dsig(a){return dd(D(1),da(D(1),de(dm(D(-1),a))));}

function dsum(a){return a.reduce(da,D(0));}

function check(ok,msg){if(!ok)throw Error(msg);}

function pairs(){const p=[];for(let j=0;j<C.fields;j++)for(let k=j+1;k<C.fields;k++)p.push([j,k]);return p;}

function blocks(){return [["emb",C.V.reduce((a,b)=>a+b,0)*C.embed],["Wh",C.h*C.x+C.h],["Wk",C.m*C.x+C.m],["Wq",C.m*C.h],["Wu",C.latent*(C.x+C.y+1)+C.latent],["slot",C.P*C.embed],["scale",C.P],["Wc",C.m*C.embed+C.m],["Wr",C.m*(C.embed+C.m+1)+C.m],["gate",C.h+2*C.m+1],["Wo",C.h*2*C.m],["Wy",C.y*C.h+C.y]];}

function layout(params,direction){
 const out={};let at=0;
 for(const [name,size] of blocks()){out[name]=params.slice(at,at+size).map((x,j)=>D(x,direction?.[at+j]??0));at+=size;}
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

function run(){
 const total=blocks().reduce((a,b)=>a+b[1],0),params=Array.from({length:total},(_,i)=>.09*Math.sin((i+1)*.31)+.03*Math.cos((i+1)*.73));
 const x=[2,3,2,3,2,3,2,3,2],x2=[3,2,3,2,3,2,3,2,3],x3=[2,2,3,3,2,3,3,2,2],xm=[2,3,2,3,2,0,2,3,2];
 const rows=[{x,y:0,g:"g1"},{x:x2,y:2,g:"g1"},{x:x3,y:null,g:"g2"},{x:xm,y:1,g:"g3"}];
 const q=[{x,y:0,g:"q1",support:rows},{x:x2,y:2,g:"q1",support:rows,p0:[.6,.1,.1,.1,.1]},{x:x3,y:3,g:"q2",support:rows},{x:x3,y:null,g:"q2",support:rows}];
 const tests=[];const test=(name,fn)=>{try{fn();tests.push({name,status:"PASS"});}catch(e){tests.push({name,status:"FAIL",error:String(e)});}};
 const approx=(a,b,t=1e-10)=>Math.abs(a-b)<=t;
 const approxVec=(a,b,t=1e-10)=>a.length===b.length&&a.every((v,j)=>approx(v,b[j],t));
 let checks=0,maxError=0;
 test("full parameter layout and forward tensor dimensions",()=>{
  check(total===18714+8*C.V.reduce((a,b)=>a+b,0),"count");
  const f=forward(params,null,x,rows);
  check(f.h.length===64&&f.hplus.length===64&&f.mE.length===32&&f.mR.length===32&&f.masses.length===36&&f.prob.length===5,"shapes");
  check(f.prob.every(p=>p.v>=.002-1e-14)&&approx(f.prob.reduce((a,p)=>a+p.v,0),1),"simplex");
  check(f.mE.concat(f.mR).every(v=>Math.abs(v)<=1+1e-12),"bounded readouts");
  check(f.masses.every(v=>v>=0)&&f.masses.reduce((a,b)=>a+b,0)<=f.groups+1e-12,"mass cap");
 });
 test("empty and missing query have exact identity and zero memories",()=>{
  for(const f of [forward(params,null,x,[]),forward(params,null,xm,rows)]){
   check(f.h.every((v,j)=>v===f.hplus[j]),"identity");check(f.mE.concat(f.mR).every(v=>v===0),"zero memory");
  }
  check(forward(params,null,xm,rows).forcedAbstain,"missing query");
 });
 test("missing pair fields contribute zero mass",()=>{
  const f=forward(params,null,x,[{x:xm,y:0,g:"g"}]);
  for(const [r,[j,k]] of pairs().entries())if(j===5||k===5)check(f.masses[r]===0,"unknown pair received mass");
  else check(f.masses[r]>0,"known pair missing");
 });
 test("row order and complete group duplication preserve readout",()=>{
  const a=forward(params,null,x,rows),b=forward(params,null,x,[...rows].reverse()),c=forward(params,null,x,[...rows,...rows.filter(r=>r.g==="g1")]);
  for(const f of [b,c])check(approxVec(a.prob.map(v=>v.v),f.prob.map(v=>v.v))&&approxVec(a.mE,f.mE)&&approxVec(a.mR,f.mR)&&approxVec(a.masses,f.masses),"invariance");
 });
 test("smoothing lower bound with nonuniform prior",()=>{
  const p0=[.96,.01,.01,.01,.01],f=forward(params,null,x,rows,p0);
  check(f.prob.every((v,j)=>v.v>=C.kappa*p0[j]-1e-14),"floor");
 });
 test("support cap enforced",()=>{let threw=false;try{forward(params,null,x,Array.from({length:C.Nmax+1},()=>rows[0]));}catch{threw=true;}check(threw,"cap");});
 test("full-size objective directional derivatives by parameter block and whole model",()=>{
  let at=0;
  const dirs=blocks().map(([name,size])=>{const d=Array(total).fill(0);for(let i=0;i<size;i++)d[at+i]=Math.sin((i+1)*.29+at);at+=size;return [name,d];});
  dirs.push(["all",Array.from({length:total},(_,i)=>Math.cos((i+1)*.43))]);
  for(const [name,raw] of dirs){
   const len=Math.sqrt(raw.reduce((a,b)=>a+b*b,0));const d=raw.map(v=>v/len),eps=1e-5;
   const plus=params.map((v,j)=>v+eps*d[j]),minus=params.map((v,j)=>v-eps*d[j]);
   const ad=objective(params,d,q).d,fd=(objective(plus,null,q).v-objective(minus,null,q).v)/(2*eps),err=Math.abs(ad-fd);
   maxError=Math.max(maxError,err);check(err<=5e-8*(1+Math.abs(fd)),name+" "+err);checks++;
  }
 });
 return {passed:tests.filter(t=>t.status==="PASS").length,failed:tests.filter(t=>t.status==="FAIL").length,tests,parameterCount:total,vocabSizes:C.V,directionalChecks:checks,maxDirectionalError:maxError,scope:"Full standalone candidate dimensions on small constructed support/query; forward-mode directional derivative versus central finite difference, no optimizer training, no LLM, no held-out evaluation."};
}

const result=run();
console.log(JSON.stringify(result,null,2));
if(result.failed)process.exitCode=1;
