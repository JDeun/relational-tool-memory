// RTM M3 mathematical witnesses, not an experiment on learned performance.
// Node.js: node research/reference/math-contract-v0.2.mjs
function assert(ok,msg){if(!ok)throw Error(msg);}

function gcd(a,b){a=a<0n?-a:a;b=b<0n?-b:b;while(b){const t=a%b;a=b;b=t;}return a||1n;}

function rat(n,d=1n){n=BigInt(n);d=BigInt(d);assert(d!==0n,"zero denominator");if(d<0n){n=-n;d=-d;}const g=gcd(n,d);return [n/g,d/g];}

function add(a,b){return rat(a[0]*b[1]+b[0]*a[1],a[1]*b[1]);}

function sub(a,b){return rat(a[0]*b[1]-b[0]*a[1],a[1]*b[1]);}

function mul(a,b){return rat(a[0]*b[0],a[1]*b[1]);}

function div(a,b){return rat(a[0]*b[1],a[1]*b[0]);}

function equal(a,b){return a[0]===b[0]&&a[1]===b[1];}

function le(a,b){return a[0]*b[1]<=b[0]*a[1];}

function abs(a){return rat(a[0]<0n?-a[0]:a[0],a[1]);}

function str(a){return `${a[0]}/${a[1]}`;}

function vzero(){return [rat(0),rat(0),rat(0),rat(0)];}

function vadd(a,b){return a.map((x,i)=>add(x,b[i]));}

function vsub(a,b){return a.map((x,i)=>sub(x,b[i]));}

function veq(a,b){return a.every((x,i)=>equal(x,b[i]));}

function groupState(rows,g){
 const a=rows.filter(x=>x.group===g),out=vzero();
 if(!a.length)return out;
 for(const x of a)for(let r=0;r<2;r++){
  const w=div(x.weights[r],rat(a.length));
  out[2*r]=add(out[2*r],mul(w,x.u));out[2*r+1]=add(out[2*r+1],w);
 }return out;
}

function groupTotal(rows){return vadd(groupState(rows,0),groupState(rows,1));}

function rowOracle(rows){
 const result=vzero();
 for(const x of rows){const size=rows.filter(y=>y.group===x.group).length;for(let r=0;r<2;r++){
  const factor=mul(x.weights[r],rat(1,size));
  result[2*r]=add(result[2*r],mul(x.u,factor));result[2*r+1]=add(result[2*r+1],factor);
 }}return result;
}

function enumerate(){
 const states=[];
 for(let code=0;code<81;code++){
  let t=code;const rows=[];
  for(let i=0;i<4;i++){
   const k=t%3;t=Math.floor(t/3);
   if(k!==0)rows.push({id:i,group:i%2,u:rat(k===1?-1:1),weights:i%2===0?[rat(1,4),rat(1,2)]:[rat(1,2),rat(1,4)]});
  }
  states.push(rows);
 }return states;
}

function countSmoothing(c,p0,lambda){
 const m=c.reduce(add,rat(0));return c.map((x,j)=>div(add(x,mul(lambda,p0[j])),add(m,lambda)));
}

function tv(a,b){return div(a.map((x,i)=>abs(sub(x,b[i]))).reduce(add,rat(0)),rat(2));}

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

function sm(a){const e=a.map(de),s=dsum(e);return e.map(x=>dd(x,s));}

function model(theta,active=-1,rows=[{x:[0,1],y:0,g:0},{x:[1,0],y:1,g:0},{x:[1,1],y:0,g:1}],query=[1,0]){
 const w=theta.map((v,j)=>D(v,Number(j===active)));
 // 2 categorical fields, d_e=1, one pair slot; 2 outcomes+missing; scalar latent/h.
 const embed=x=>[dt(w[x[0]]),dt(w[2+x[1]])];
 const feat=(x)=>{const e=embed(x);return [e[0],e[1],dm(e[0],e[1])];};
 const dot=(a,b)=>dsum(a.map((v,i)=>dm(v,b[i])));
 const xq=embed(query),h=dt(da(dot(xq,[w[4],w[5]]),w[6]));
 const qk=dt(da(da(dot(xq,[w[7],w[8]]),dm(w[9],h)),w[10]));
 const tq=feat(query),scale=da(D(1),dsig(w[11]));
 const mass=rows.map(r=>rows.filter(s=>s.g===r.g).length);
 let se=D(0),ne=D(.25),sr=D(0),nr=D(0);
 for(let i=0;i<rows.length;i++){
  const row=rows[i],x=embed(row.x),t=feat(row.x),y=D(row.y===0?1:row.y===1?-1:0),missing=D(Number(row.y===null));
  const u=dt(dsum([dm(w[12],x[0]),dm(w[13],x[1]),dm(w[14],y),dm(w[15],missing),w[16]]));
  const key=dt(da(dot(x,[w[7],w[8]]),w[10]));
  const aE=dd(de(dm(qk,key)),D(mass[i]));
  se=da(se,dm(aE,u));ne=da(ne,aE);
  const dist=dd(dsum(t.map((v,j)=>dm(ds(v,tq[j]),ds(v,tq[j])))),D(3));
  const aR=dd(de(dm(D(-1),dm(scale,dist))),D(mass[i]));
  sr=da(sr,dm(aR,u));nr=da(nr,aR);
 }
 const me=dd(se,ne),z=dd(sr,da(nr,D(.25))),ln=dl(da(D(1),nr));
 const c=dt(w[17]),kr=dt(da(dm(w[18],c),w[19]));
 const vr=dt(dsum([dm(w[20],c),dm(w[21],z),dm(w[22],ln),w[23]]));
 const ar=dm(nr,de(dm(qk,kr))),mr=dd(dm(ar,vr),da(D(.25),ar));
 const gate=rows.length?dsig(dsum([dm(w[24],h),dm(w[25],me),dm(w[26],mr),w[27]])):D(0);
 const hp=da(h,dm(gate,da(dm(w[28],me),dm(w[29],mr))));
 const s=sm([da(dm(w[30],hp),w[31]),da(dm(w[32],hp),w[33])]);
 const p=s.map(v=>da(dm(D(.99),v),D(.005)));
 const loss=dm(D(-1),dl(p[0]));
 return {loss,prob:p.map(x=>x.v),h:h.v,hp:hp.v,me:me.v,mr:mr.v,n:nr.v};
}

function run(){
 const tests=[];const test=(name,fn)=>{try{fn();tests.push({name,status:"PASS"});}catch(e){tests.push({name,status:"FAIL",error:String(e)});}};
 let exhaustivePairs=0,exactStates=0,smoothingCases=0,gradientChecks=0,maxGradientError=0,maxGradientRelative=0;
 const states=enumerate(),cached=states.map(rows=>({rows,T:groupTotal(rows),parts:[groupState(rows,0),groupState(rows,1)]}));
 test("exact-rational mass, bounded value and row-wise oracle for all finite states",()=>{
  for(const {rows,T} of cached){assert(veq(T,rowOracle(rows)),"oracle mismatch");const G=new Set(rows.map(x=>x.group)).size;
   for(let r=0;r<2;r++){assert(le(rat(0),T[2*r+1])&&le(abs(T[2*r]),T[2*r+1]),"value or mass bound");}
   assert(le(add(T[1],T[3]),rat(G)),"group cap");exactStates++;
  }
 });
 test("exact-rational group-delta identity for every pair of enumerated states",()=>{
  for(const a of cached)for(const b of cached){let d=a.T;for(let g=0;g<2;g++)if(!veq(a.parts[g],b.parts[g]))d=vadd(d,vsub(b.parts[g],a.parts[g]));assert(veq(d,b.T),"exact delta mismatch");exhaustivePairs++;}
 });
 test("permutation and whole-group replication invariant, arbitrary mixed retry not invariant",()=>{
  const x=[{group:0,u:rat(0),weights:[rat(1),rat(0)]},{group:0,u:rat(1),weights:[rat(1),rat(0)]}];
  assert(veq(groupTotal(x),groupTotal([...x].reverse())),"permutation");
  assert(veq(groupTotal(x),groupTotal([...x,...x])),"whole group replication");
  assert(!veq(groupTotal(x),groupTotal([...x,x[1]])),"mixed retry falsely invariant");
 });
 test("simple observation subtraction fails when group denominator changes",()=>{
  const a=[{group:0,u:rat(0),weights:[rat(1),rat(0)]},{group:0,u:rat(1),weights:[rat(1),rat(0)]}];
  const before=groupTotal(a),after=groupTotal([a[1]]),naive=vsub(before,[rat(0),rat(1,2),rat(0),rat(0)]);
  assert(str(after[0])==="1/1"&&str(after[1])==="1/1"&&!veq(after,naive),"counterexample");
 });
 test("exact smoothing positivity, normalization and addition/deletion TV bound",()=>{
  const p0=[rat(1,3),rat(2,3)],l=rat(1,2);
  for(let a=0;a<=8;a++)for(let b=0;b<=8;b++)for(let x=0;x<=4;x++)for(let y=0;y<=4-x;y++){
   const c=[rat(a,2),rat(b,2)],d=[rat(x,4),rat(y,4)],p=countSmoothing(c,p0,l),q=countSmoothing(c.map((v,j)=>add(v,d[j])),p0,l);
   assert(equal(q.reduce(add,rat(0)),rat(1))&&q.every(v=>le(rat(0),v)&&v[0]>0n),"simplex");
   const m=c.reduce(add,rat(0)),w=d.reduce(add,rat(0));
   const bound=div(w,add(add(l,m),w));
   assert(le(tv(p,q),bound),"TV bound");smoothingCases++;
  }
 });
 test("zero mass readout continuous with epsilon; unsmoothed mean discontinuity",()=>{
  const eps=.25;for(const n of [0,1e-15,1e-12,1e-6,.1,1]){const z=n/(n+eps);assert(Number.isFinite(z)&&z>=0&&z<=1,"range");if(n<=1e-6)assert(z<=4e-6+1e-15,"near zero");}
  assert((1e-12)/(1e-12)===1&&(-1e-12)/(1e-12)===-1,"unsmoothed paths");
 });
 test("linear additive binary classifier cannot satisfy XOR margins; pair interaction can",()=>{
  const f=(a,b)=>a+b-2*a*b-.5;
  assert(f(0,0)<0&&f(1,1)<0&&f(0,1)>0&&f(1,0)>0,"interaction witness");
  // For every additive score, s00+s11=s01+s10; XOR sign constraints contradict.
  for(let c=-3;c<=3;c++)for(let a=-3;a<=3;a++)for(let b=-3;b<=3;b++){
   const s=[c,c+b,c+a,c+a+b];assert(s[0]+s[3]===s[1]+s[2],"additive identity");assert(!(s[0]<0&&s[3]<0&&s[1]>0&&s[2]>0),"XOR contradiction");
  }
 });
 test("mean collisions and pairwise marginals cannot identify parity",()=>{
  assert((-1+1)/2===(0+0)/2,"mean collision");
  const parity=bit=>{const out=[];for(let a=0;a<2;a++)for(let b=0;b<2;b++)for(let c=0;c<2;c++)if((a^b^c)===bit)out.push([a,b,c]);return out;};
  for(const [i,j] of [[0,1],[0,2],[1,2]])for(let a=0;a<2;a++)for(let b=0;b<2;b++)assert(parity(0).filter(x=>x[i]===a&&x[j]===b).length===parity(1).filter(x=>x[i]===a&&x[j]===b).length,"pair marginal");
 });
 test("two indistinguishable worlds: exact probability loss lower bound",()=>{
  for(let i=1;i<100;i++){const p=i/100;assert(-.5*Math.log(p)-.5*Math.log(1-p)>=Math.log(2)-1e-14,"NLL lower bound");}
 });
 test("missing not at random: same observed law, different full outcome law",()=>{
  // Both worlds reveal success with probability 1/2 and no observed label otherwise.
  // World A missing cases are successes; world B missing cases are failures.
  const observedA=[.5,0,.5],observedB=[.5,0,.5],fullA=[1,0],fullB=[.5,.5];
  assert(JSON.stringify(observedA)===JSON.stringify(observedB)&&JSON.stringify(fullA)!==JSON.stringify(fullB),"MNAR witness");
 });
 test("dual derivative vs central finite difference through bounded E/R and gated outcome",()=>{
  const rows=[{x:[0,1],y:0,g:0},{x:[1,0],y:1,g:0},{x:[1,1],y:null,g:1}];
  for(let trial=0;trial<4;trial++){
   const p=Array.from({length:34},(_,i)=>.4*Math.sin((i+1)*(trial+1))+.07*Math.cos(i*2+trial));
   for(let j=0;j<p.length;j++){
    const h=1e-5,a=p.slice(),b=p.slice();a[j]+=h;b[j]-=h;
    const analytic=model(p,j,rows).loss.d,fd=(model(a,-1,rows).loss.v-model(b,-1,rows).loss.v)/(2*h);
    const err=Math.abs(analytic-fd);maxGradientError=Math.max(maxGradientError,err);maxGradientRelative=Math.max(maxGradientRelative,err/(1+Math.abs(fd)));
    assert(err<=2e-8*(1+Math.abs(fd)),"gradient mismatch "+trial+"/"+j+" "+err);gradientChecks++;
   }
   const out=model(p,-1,[]);assert(out.h===out.hp&&out.me===0&&out.mr===0,"empty identity");
   assert(Math.abs(out.prob.reduce((a,b)=>a+b,0)-1)<1e-12&&out.prob.every(v=>v>=.005),"probability floor");
  }
 });
 test("direct derivative of smoothed softmax NLL",()=>{
  for(let i=0;i<10;i++){const z=[.3*i-1,.1,-.2,.5,-.5],ex=z.map(Math.exp),sum=ex.reduce((a,b)=>a+b,0),s=ex.map(v=>v/sum),y=2,p=.99*s[y]+.01/5;
   for(let j=0;j<5;j++){
    const analytic=.99*s[y]/p*(s[j]-Number(j===y)),h=1e-5;
    const loss=v=>{const e=v.map(Math.exp);return -Math.log(.99*e[y]/e.reduce((a,b)=>a+b,0)+.01/5);};
    const a=z.slice(),b=z.slice();a[j]+=h;b[j]-=h;assert(Math.abs(analytic-(loss(a)-loss(b))/(2*h))<1e-9,"mixture derivative");
   }
  }
 });
 test("finite parameter count for standalone design",()=>{
  const v=[64*81+64,32*81+32,32*64,26*(81+6)+26,36*8,36,32*8+32,32*(8+33)+32,64+64+1,64*64,5*64+5];
  assert(v.reduce((a,b)=>a+b,0)===18714,"parameter count");
 });
 return {passed:tests.filter(x=>x.status==="PASS").length,failed:tests.filter(x=>x.status==="FAIL").length,tests,exactStates,exhaustivePairs,smoothingCases,gradientChecks,maxGradientError,maxGradientRelative,scope:"Finite rational enumeration and reduced scalar differentiable surrogate only; not a full-dimensional neural implementation, learning experiment, symbolic theorem prover, or proof of RTM efficacy."};
}

const result=run();
console.log(JSON.stringify(result,null,2));
if(result.failed)process.exitCode=1;
