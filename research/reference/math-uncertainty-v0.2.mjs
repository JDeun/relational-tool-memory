import {pathToFileURL} from "node:url";
// M3-G06 statistical estimand and missing-outcome bounds. No model fitting.
const C=5,MINP=1e-4;
function check(v,m){if(!v)throw Error(m);}

function finite(v){return Number.isFinite(v);}

function groupRows(rows){
 check(Array.isArray(rows)&&rows.length>0,"empty sample");
 const groups=new Map(),ids=new Set();
 for(const r of rows){
  check(typeof r.id==="string"&&r.id.length>0&&!ids.has(r.id),"invalid/duplicate row id");ids.add(r.id);
  check(typeof r.group==="string"&&r.group.length>0,"unknown group");
  check(r.y===null||Number.isInteger(r.y)&&r.y>=0&&r.y<C,"label");
  check(Array.isArray(r.p)&&r.p.length===C&&r.p.every(x=>finite(x)&&x>=MINP-1e-15)&&Math.abs(r.p.reduce((a,b)=>a+b,0)-1)<1e-12,"probability");
  check(typeof r.ready==="boolean","ready mask");
  if(!groups.has(r.group))groups.set(r.group,[]);groups.get(r.group).push(r);
 }
 return [...groups.entries()].sort(([a],[b])=>a<b?-1:a>b?1:0).map(([k,v])=>[k,v.slice().sort((a,b)=>a.id<b.id?-1:a.id>b.id?1:0)]);
}

function winner(p){let k=0;for(let i=1;i<C;i++)if(p[i]>p[k])k=i;return k;}

function accept(r,t){return r.ready&&t!==null&&r.p[winner(r.p)]>=t;}

function partial(rows,t){
 check(t===null||finite(t)&&t>=0&&t<=1,"threshold");
 const groups=groupRows(rows),G=groups.length,counts=Array(C).fill(0);
 let missing=0,accepted=0,err=0,acceptedMissing=0,known=0,nllObs=0,nllLo=0,nllHi=0,brierObs=0,brierLo=0,brierHi=0,acceptedGroups=0;
 for(const [,g] of groups){
  const w=1/g.length;let ag=0;
  for(const r of g){
   const a=accept(r,t),k=winner(r.p),loss=r.p.map(p=>-Math.log(p)),brier=r.p.map((_,y)=>r.p.reduce((s,p,i)=>s+(p-Number(i===y))**2,0));
   if(a){accepted+=w;ag+=w;}
   if(r.y===null){missing+=w;if(a)acceptedMissing+=w;nllLo+=w*Math.min(...loss);nllHi+=w*Math.max(...loss);brierLo+=w*Math.min(...brier);brierHi+=w*Math.max(...brier);}
   else{counts[r.y]+=w;known+=w;if(a&&k!==r.y)err+=w;nllObs+=w*loss[r.y];nllLo+=w*loss[r.y];nllHi+=w*loss[r.y];brierObs+=w*brier[r.y];brierLo+=w*brier[r.y];brierHi+=w*brier[r.y];}
  }
  if(ag>0)acceptedGroups++;
 }
 const clamp=x=>Math.max(0,Math.min(1,x));
 return {G,counts,known,missing,coverage:clamp(accepted/G),accepted,acceptedGroups,acceptedMissing,errorKnown:err,
 observedConditional:known?counts.map(x=>x/known):null,
 fullClassBounds:counts.map(x=>[clamp(x/G),clamp((x+missing)/G)]),
 fullSelectiveRisk:accepted?[clamp(err/accepted),clamp((err+acceptedMissing)/accepted)]:null,
 observedSelectiveRisk:accepted>acceptedMissing?clamp(err/(accepted-acceptedMissing)):null,
 observedNLL:known?nllObs/known:null,fullNLLBounds:[nllLo/G,nllHi/G],
 observedBrier:known?brierObs/known:null,fullBrierBounds:[brierLo/G,brierHi/G]};
}

function certifyGrid(rows,grid,{alpha=.05,riskTarget=.2,minAcceptedGroups=1}={}){
 check(finite(alpha)&&alpha>0&&alpha<1&&finite(riskTarget)&&riskTarget>=0&&riskTarget<1&&Number.isSafeInteger(minAcceptedGroups)&&minAcceptedGroups>0,"certification config");
 check(Array.isArray(grid)&&grid.length>0&&grid.every(t=>finite(t)&&t>=0&&t<=1)&&new Set(grid).size===grid.length,"fixed distinct thresholds");
 check(rows.every(r=>r.split==="validation"),"validation only");
 const groups=groupRows(rows),G=groups.length,M=grid.length;
 const radius=Math.sqrt(Math.log(2*M/alpha)/(2*G));
 const results=grid.map(t=>{
  const v=partial(rows,t),lower=Math.max(0,v.coverage-radius),upper=Math.min(1,(v.errorKnown+v.acceptedMissing)/G+radius);
  const riskUpper=lower>0?Math.min(1,upper/lower):null;
  return {threshold:t,coverage:v.coverage,acceptedGroups:v.acceptedGroups,empiricalRiskBounds:v.fullSelectiveRisk,coverageLower:lower,riskUpper,eligible:v.acceptedGroups>=minAcceptedGroups&&riskUpper!==null&&riskUpper<=riskTarget};
 });
 const best=results.filter(r=>r.eligible).sort((a,b)=>b.coverage-a.coverage||a.riskUpper-b.riskUpper||b.threshold-a.threshold)[0]??null;
 return {alpha,riskTarget,M,G,radius,threshold:best?.threshold??null,selected:best,candidates:results,scope:"Conditional on fixed predictor/grid and IID fully captured independent groups, missing labels worst-case; no target-shift or adaptive-training guarantee."};
}

function near(a,b,t=1e-12){return Math.abs(a-b)<=t;}

function run(){
 const tests=[];const test=(name,fn)=>{try{fn();tests.push({name,status:"PASS"});}catch(e){tests.push({name,status:"FAIL",error:String(e)});}};
 const rejects=f=>{let b=false;try{f();}catch{b=true;}check(b,"expected rejection");};
 const row=(id,group,y,p=[.6,.1,.1,.1,.1],ready=true)=>({id,group,y,p,ready,split:"validation"});
 const base=[row("a","g1",0),row("b","g1",null,[.1,.6,.1,.1,.1]),row("c","g2",1),row("d","g3",null,[.1,.1,.6,.1,.1],false),row("e","g3",null)];
 let completions=0,certCases=0;
 test("sharp partial-identification bounds equal exhaustive missing-label completions",()=>{
  const a=partial(base,.5),missing=base.map((r,i)=>r.y===null?i:-1).filter(i=>i>=0),min=Array(C+3).fill(Infinity),max=Array(C+3).fill(-Infinity);
  for(let j=0;j<C**missing.length;j++){
   const rows=base.map(x=>({...x}));let v=j;for(const k of missing){rows[k].y=v%C;v=Math.floor(v/C);}
   const b=partial(rows,.5),s=b.fullClassBounds.map(v=>v[0]).concat(b.fullSelectiveRisk[0],b.fullNLLBounds[0],b.fullBrierBounds[0]);
   s.forEach((x,k)=>{min[k]=Math.min(min[k],x);max[k]=Math.max(max[k],x);});completions++;
  }
  const expected=a.fullClassBounds.concat([a.fullSelectiveRisk,a.fullNLLBounds,a.fullBrierBounds]);
  for(let k=0;k<expected.length;k++)check(near(min[k],expected[k][0])&&near(max[k],expected[k][1]),"not sharp "+k);
 });
 test("group-uniform target differs from raw-call target and full-group replication is invariant",()=>{
  const rows=[row("a","g1",0),row("b","g1",0),row("c","g1",0),row("d","g2",1)],a=partial(rows,.5);
  check(near(a.fullClassBounds[0][0],.5),"group law");const b=partial(rows.concat(rows.filter(r=>r.group==="g1").map(r=>({...r,id:r.id+"2"}))),.5);check(near(b.fullClassBounds[0][0],.5)&&near(a.observedNLL,b.observedNLL),"replication");
 });
 test("observed-only zero error does not imply full selective risk is zero",()=>{
  const a=partial([row("a","g1",0),row("b","g2",null)],.5);
  check(a.observedSelectiveRisk===0&&near(a.fullSelectiveRisk[0],0)&&near(a.fullSelectiveRisk[1],.5),"risk missing");
 });
 test("all missing and zero accepted report undefined observed estimates and risk",()=>{
  const a=partial([row("a","g1",null)],.5),b=partial([row("a","g1",null)],null);
  check(a.observedConditional===null&&a.observedNLL===null&&a.observedBrier===null&&a.fullSelectiveRisk[1]===1,"missing");
  check(b.fullSelectiveRisk===null&&b.observedSelectiveRisk===null&&b.coverage===0,"reject all");
 });
 test("probability floor bounds NLL; reject-all does not hide scoring losses",()=>{
  const r=[row("a","g1",4,[.9996,.0001,.0001,.0001,.0001]),row("b","g2",null)];const a=partial(r,.5),b=partial(r,null);
  check(near(a.fullNLLBounds[0],b.fullNLLBounds[0])&&near(a.fullNLLBounds[1],b.fullNLLBounds[1])&&a.fullNLLBounds[1]<=Math.log(1e4)+1e-12,"loss floor");
 });
 test("fixed-grid group-ratio confidence bound handles multiple queries per group",()=>{
  const rows=Array.from({length:1000},(_,i)=>row("x"+i,"g"+Math.floor(i/2),0,[.8,.05,.05,.05,.05]));
  const a=certifyGrid(rows,[.5,.9],{riskTarget:.1,minAcceptedGroups:100});
  check(a.G===500&&a.threshold===.5&&a.selected.riskUpper<.1&&a.candidates[1].riskUpper===null,"ratio");
  check(near(a.radius,Math.sqrt(Math.log(4/.05)/1000)),"radius");
 });
 test("small validation sample cannot certify merely because it has zero errors",()=>{
  const a=certifyGrid([row("a","g1",0),row("b","g2",0)],[.5,.7],{riskTarget:.1});check(a.threshold===null,"small sample");
 });
 test("worst-case missing risk prevents optimistic certification",()=>{
  const rows=Array.from({length:500},(_,i)=>row("x"+i,"g"+i,i%2?null:0,[.8,.05,.05,.05,.05]));
  check(certifyGrid(rows,[.5],{riskTarget:.2}).threshold===null,"missing risk");
 });
 test("reject invalid labels, repeated IDs, test-split threshold tuning and invalid grids",()=>{
  rejects(()=>partial([row("a","g",8)],.5));rejects(()=>partial([row("a","g",0),row("a","h",0)],.5));
  rejects(()=>certifyGrid([{...row("a","g",0),split:"test"}],[.5]));rejects(()=>certifyGrid(base,[.5,.5]));
 });
 test("finite multinomial enumeration of one fixed selector risk bound",()=>{
  // All one-row groups IID: accepted correct, accepted incorrect, rejected.
  // For each n and discrete probabilities enumerate every count triple, not a Monte Carlo.
  let largest=0;const alpha=.1;
  function fact(n){let x=1;for(let i=2;i<=n;i++)x*=i;return x;}
  for(const n of [4,8,16,24])for(const a of [.2,.5,.8,1])for(const risk of [0,.1,.4,.8,1]){
   const p=[a*(1-risk),a*risk,1-a],radius=Math.sqrt(Math.log(2/alpha)/(2*n));let failure=0,total=0;
   for(let good=0;good<=n;good++)for(let bad=0;bad<=n-good;bad++){
    const rej=n-good-bad,prob=fact(n)/(fact(good)*fact(bad)*fact(rej))*p[0]**good*p[1]**bad*p[2]**rej;
    total+=prob;const lo=(good+bad)/n-radius,hi=bad/n+radius;
    if(lo>0&&risk>Math.min(1,hi/lo)+1e-12)failure+=prob;
   }
   check(near(total,1,1e-10)&&failure<=alpha+1e-12,"finite confidence check");largest=Math.max(largest,failure);certCases++;
  }
  return largest;
 });
 const demo=partial([row("a","g1",0),row("b","g2",null)],.5);
 return {passed:tests.filter(x=>x.status==="PASS").length,failed:tests.filter(x=>x.status==="FAIL").length,tests,missingCompletions:completions,confidenceEnumerations:certCases,example:{observedRisk:demo.observedSelectiveRisk,fullRisk:demo.fullSelectiveRisk},scope:"Exact finite-label completion checks and finite multinomial checks of conditional bounds. Not RTM calibration, training or efficacy."};
}
export {partial,certifyGrid};
if(process.argv[1]&&import.meta.url===pathToFileURL(process.argv[1]).href){const result=run();console.log(JSON.stringify(result,null,2));if(result.failed)process.exitCode=1;}
