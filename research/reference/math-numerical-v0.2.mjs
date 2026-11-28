import {pathToFileURL} from "node:url";
// M3-G03 exact-dyadic aggregation witness; no neural training.
const buf=new DataView(new ArrayBuffer(8)),U=2**-53,DELTA=Number.MIN_VALUE,MAX_ROWS=256,MAX_A=300;
function check(ok,m){if(!ok)throw Error(m);}

function units(x){
 check(Number.isFinite(x),"nonfinite summand");if(x===0)return 0n;
 buf.setFloat64(0,x,false);const b=buf.getBigUint64(0,false),sign=b>>63n,e=Number((b>>52n)&2047n),frac=b&((1n<<52n)-1n);
 const m=e===0?frac:((1n<<52n)+frac)<<BigInt(e-1);
 return sign?-m:m;
}

function roundUnits(x){
 if(x===0n)return 0;
 const neg=x<0n,n=neg?-x:x,bit=n.toString(2).length,shift=Math.max(0,bit-53),s=BigInt(shift);
 let q=n>>s;
 if(shift){const rem=n-(q<<s),half=1n<<(s-1n);if(rem>half||rem===half&&(q&1n)===1n)q++;}
 const out=Number(q)*2**(shift-1074);check(Number.isFinite(out),"overflow after exact sum");return neg?-out:out;
}

function exactSum(xs){return xs.reduce((a,x)=>a+units(x),0n);}

function zeros(n){return Array(n).fill(0n);}

function addVec(a,b,sign=1n){for(let j=0;j<a.length;j++)a[j]+=sign*b[j];return a;}

function eql(a,b){return a.length===b.length&&a.every((v,i)=>v===b[i]);}

function validate(rows,P,D){
 check(Array.isArray(rows)&&rows.length<=MAX_ROWS&&Number.isInteger(P)&&P>=1&&P<=37&&Number.isInteger(D)&&D>=1&&D<=32,"shape/cap");
 const ids=new Set();
 for(const r of rows){
  check(typeof r.id==="string"&&r.id.length>0&&!ids.has(r.id)&&typeof r.group==="string"&&r.group.length>0,"identity");ids.add(r.id);
  check(Array.isArray(r.a)&&r.a.length===P&&r.a.every(v=>Number.isFinite(v)&&v>=0&&v<=MAX_A),"coefficient");
  check(Array.isArray(r.u)&&r.u.length===D&&r.u.every(v=>Number.isFinite(v)&&Math.abs(v)<=1),"value");
 }
}

function groupMap(rows){const out=new Map();for(const r of rows){if(!out.has(r.group))out.set(r.group,[]);out.get(r.group).push(r);}return out;}

function groupUnits(rows,P,D){
 const out=zeros(P*(D+1));if(!rows.length)return out;
 for(const r of rows)for(let p=0;p<P;p++){
  const w=r.a[p]/rows.length,off=p*(D+1);
  for(let d=0;d<D;d++)out[off+d]+=units(w*r.u[d]);
  out[off+D]+=units(w);
 }
 return out;
}

function fullOracle(rows,P,D){
 validate(rows,P,D);const sizes=new Map();for(const r of rows)sizes.set(r.group,(sizes.get(r.group)??0)+1);
 const out=zeros(P*(D+1));
 for(const r of rows)for(let p=0;p<P;p++){const w=r.a[p]/sizes.get(r.group);for(let j=0;j<=D;j++)out[p*(D+1)+j]+=units(j===D?w:w*r.u[j]);}
 return out;
}

function fingerprint(rows){return JSON.stringify(rows.slice().sort((a,b)=>a.id<b.id?-1:a.id>b.id?1:0).map(r=>[r.id,r.group,r.a,r.u]));}

class ExactGroupedState{
 #groups=new Map();#sum;#version=null;#P;#D;
 constructor(P,D){validate([],P,D);this.#P=P;this.#D=D;this.#sum=zeros(P*(D+1));}
 update(rows,version){
  const P=this.#P,D=this.#D;validate(rows,P,D);check(typeof version==="string"&&version.length>0,"dependency version");
  const fresh=groupMap(rows),changed=[],newGroups=new Map(),rebuild=this.#version!==version;
  const total=rebuild?zeros(P*(D+1)):this.#sum.slice();
  if(!rebuild)for(const [g,old] of this.#groups)if(!fresh.has(g)){addVec(total,old.z,-1n);changed.push(g);}
  for(const [g,r] of fresh){const fp=fingerprint(r),old=rebuild?null:this.#groups.get(g);
   if(old&&old.fp===fp){newGroups.set(g,old);continue;}
   const z=groupUnits(r,P,D);if(old)addVec(total,old.z,-1n);addVec(total,z);newGroups.set(g,{fp,z});changed.push(g);
  }
  for(let p=0;p<P;p++){const n=total[p*(D+1)+D];check(n>=0n,"negative mass");
   for(let d=0;d<D;d++){const v=total[p*(D+1)+d];check(v>=-n&&v<=n,"value bound");}}
  const rounded=total.map(roundUnits);
  this.#groups=newGroups;this.#sum=total;this.#version=version;
  return {exact:total.map(String),rounded,changedGroups:changed.length,rebuild};
 }
}

function ordinary(rows,P,D){const out=Array(P*(D+1)).fill(0),g=groupMap(rows);for(const rs of g.values())for(const r of rs)for(let p=0;p<P;p++){const w=r.a[p]/rs.length;for(let d=0;d<=D;d++)out[p*(D+1)+d]+=d===D?w:w*r.u[d];}return out;}

function run(){
 const tests=[];const test=(name,fn)=>{try{fn();tests.push({name,status:"PASS"});}catch(e){tests.push({name,status:"FAIL",error:String(e)});}};
 const rejects=fn=>{let b=false;try{fn();}catch{b=true;}check(b,"expected rejection");};
 const row=(id,group,a,u)=>({id,group,a,u});
 let transitionChecks=0,fullShapeChecks=0,maxOrdinaryError=0,maxOracleBitLength=0;
 const compare=(state,rows,P,D,version)=>{
  const actual=state.update(rows,version),oracle=fullOracle(rows,P,D);
  check(eql(actual.exact,oracle.map(String))&&eql(actual.rounded,oracle.map(roundUnits)),"exact replay mismatch");
  const naive=ordinary(rows,P,D);
  for(let j=0;j<oracle.length;j++){
   maxOrdinaryError=Math.max(maxOrdinaryError,Math.abs(actual.rounded[j]-naive[j]));
   const v=oracle[j]<0n?-oracle[j]:oracle[j];maxOracleBitLength=Math.max(maxOracleBitLength,v.toString(2).length);
  }
  return actual;
 };
 test("IEEE binary64 decomposition roundtrip including subnormals",()=>{
  for(const x of [0,-0,DELTA,-DELTA,2**-1022,-(2**-1022),2**-54,1,-1,1.1,300,76800,Number.MAX_VALUE,-Number.MAX_VALUE])
   check(roundUnits(units(x))===x,"roundtrip "+x);
 });
 test("round-nearest-even, carry, signed ties and exact subnormal",()=>{
  const a=units(1),half=units(2**-53),ulp=units(2**-52);
  check(roundUnits(a+half)===1&&roundUnits(a+3n*half)===1+2**-51,"tie even");
  check(roundUnits(-(a+half))===-1&&roundUnits(units(2)-half)===2,"negative/carry");
  check(roundUnits(units(1)+ulp)===1+2**-52&&roundUnits(1n)===DELTA,"unit");
 });
 test("naive floating delta loses evidence after cancellation; exact deletion retains it",()=>{
  const a=row("a","a",[1],[1]),b=row("b","b",[2**-54],[1]),state=new ExactGroupedState(1,1);
  const old=compare(state,[a,b],1,1,"v"),now=compare(state,[b],1,1,"v");
  check(old.rounded[0]-1===0&&now.rounded[0]===2**-54&&now.rounded[1]===2**-54,"cancellation");
 });
 test("group denominator change, group move and missing all evidence",()=>{
  const a=row("a","g",[1],[0]),b=row("b","g",[1],[1]),state=new ExactGroupedState(1,1);
  const x=compare(state,[a,b],1,1,"v");check(x.rounded[0]===.5&&x.rounded[1]===1,"before");
  const y=compare(state,[b],1,1,"v");check(y.rounded[0]===1&&y.rounded[1]===1,"remove");
  const z=compare(state,[a,{...b,group:"h"}],1,1,"v");check(z.rounded[0]===1&&z.rounded[1]===2,"group move");
  check(compare(state,[],1,1,"v").rounded.every(v=>v===0),"empty");
 });
 test("query/model version change forces full rebuild and reordering is invariant",()=>{
  const r=[row("a","g",[.1],[.3]),row("b","g",[.2],[-.4])],state=new ExactGroupedState(1,1);
  const a=compare(state,r,1,1,"v"),b=compare(state,[...r].reverse(),1,1,"v");
  check(b.changedGroups===0&&!b.rebuild&&eql(a.exact,b.exact),"order");
  const c=compare(state,r,1,1,"v2");check(c.rebuild&&c.changedGroups===1,"version");
 });
 test("seeded add/correct/retract, group reassignment, coefficient changes and version changes",()=>{
  let seed=0x74a11;const rand=()=>{seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed/2**32;};
  const P=3,D=4,state=new ExactGroupedState(P,D),live=new Map();
  for(let i=0;i<600;i++){
   const keys=[...live.keys()],r=rand(),make=(id)=>row(id,"g"+Math.floor(rand()*17),[rand()*300,rand()/36,rand()<.1?DELTA:2**(-Math.floor(rand()*70))],Array.from({length:D},()=>2*rand()-1));
   if(!keys.length||r<.48&&keys.length<150){const id="x"+i;live.set(id,make(id));}
   else{const id=keys[Math.floor(rand()*keys.length)];if(r<.8)live.set(id,make(id));else live.delete(id);}
   compare(state,[...live.values()],P,D,"v"+Math.floor(i/57));transitionChecks++;
  }
 });
 test("full 1,221-dimensional state at 256-row cap with correction and retraction",()=>{
  const P=37,D=32,state=new ExactGroupedState(P,D);
  const rows=Array.from({length:256},(_,i)=>row("r"+i,"g"+Math.floor(i/7),Array.from({length:P},(_,p)=>p===0?Math.exp(Math.sqrt(32)*Math.sin(i+1)):Math.exp(-8*(1+Math.cos(i+p))/2)/36),Array.from({length:D},(_,j)=>Math.sin((i+1)*(j+1)))));
  compare(state,rows,P,D,"full");fullShapeChecks++;
  const amended=rows.map((r,i)=>i===5?{...r,group:"moved",u:r.u.map(v=>-v)}:r);compare(state,amended,P,D,"full");fullShapeChecks++;
  compare(state,amended.slice(1).reverse(),P,D,"full");fullShapeChecks++;
  rejects(()=>state.update(rows.concat(row("overflow","g",[...rows[0].a],[...rows[0].u])),"full"));
 });
 test("bounded two-rounding summands and single rounding final comparison",()=>{
  // Exact real ideal for normal fractional examples; compare using BigInt in delta^2/k units.
  const p=[.1,.2,.3,.4],u=[.9,-.7,.2,-.1],k=4n;
  const ideal=p.reduce((s,a,i)=>s+units(a)*units(u[i]),0n);
  const got=exactSum(p.map((a,i)=>(a/Number(k))*u[i])),diff=ideal-got*k*(1n<<1074n),abs=diff<0n?-diff:diff;
  const absTerms=p.reduce((s,a,i)=>{const z=units(a)*units(u[i]);return s+(z<0n?-z:z);},0n);
  // gamma_2 <= 3u, normal terms here; check |error| <= 3u * sum |a*u|/k.
  check(abs*(1n<<53n)<=3n*absTerms,"term-rounding bound");
 });
 test("reject malformed inputs without mutating accepted state",()=>{
  const s=new ExactGroupedState(1,1),r=row("a","g",[1],[1]),a=s.update([r],"v");
  rejects(()=>s.update([r,r],"v"));rejects(()=>s.update([{...r,a:[Infinity]}],"v"));rejects(()=>s.update([{...r,u:[1.1]}],"v"));rejects(()=>s.update([{...r,a:[301]}],"v"));
  check(eql(a.exact,s.update([r],"v").exact),"failed update mutation");
 });
 const gamma3=3*U/(1-3*U);
 return {passed:tests.filter(x=>x.status==="PASS").length,failed:tests.filter(x=>x.status==="FAIL").length,tests,transitionChecks,fullShapeChecks,maxOrdinaryError,maxOracleBitLength,normalWorstCaseAggregateBound:gamma3*MAX_ROWS*MAX_A,scope:"Exact sum of rounded binary64 contribution terms; bounded aggregate rounding analysis only. Not exact real neural arithmetic, speed, full-network precision, or model learning."};
}
export {units,roundUnits};
if(process.argv[1]&&import.meta.url===pathToFileURL(process.argv[1]).href){const result=run();console.log(JSON.stringify(result,null,2));if(result.failed)process.exitCode=1;}
