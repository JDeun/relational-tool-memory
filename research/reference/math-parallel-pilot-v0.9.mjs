import {pathToFileURL} from "node:url";
import * as D from './math-parallel-pilot-v0.8.mjs';
function check(x,m){if(!x)throw Error(m);}

function kl(p,q){return p.reduce((s,x,i)=>s+x*Math.log(x/q[i]),0);}

function tv(p,q){return p.reduce((s,x,i)=>s+Math.abs(x-q[i]),0)/2;}

function score(p,rows,old,candidate,probes,{lambda=.001,maxTV=.00001,maxKL=.00001,minGain=1e-10}={}){
 check(probes.length>0&&[lambda,maxTV,maxKL,minGain].every(x=>Number.isFinite(x)&&x>=0),"policy");
 const ids=new Set();let total=0,loss0=0,loss1=0,worstTV=0,worstKL=0;
 for(const q of probes){
 check(typeof q.id==="string"&&!ids.has(q.id)&&Number.isFinite(q.weight)&&q.weight>0&&(q.y===null||Number.isInteger(q.y)&&q.y>=0&&q.y<5),"probe");ids.add(q.id);
 const a=D.relationGraph(p,{...q,y:null},rows,old,false).p,b=D.relationGraph(p,{...q,y:null},rows,candidate,false).p;
 worstTV=Math.max(worstTV,tv(a,b));worstKL=Math.max(worstKL,kl(a,b));
 if(q.y!==null){total+=q.weight;loss0-=q.weight*Math.log(a[q.y]);loss1-=q.weight*Math.log(b[q.y]);}
 }
 const gain=total>0?(loss0-loss1)/total+lambda*(old.slots.length-candidate.slots.length):null;
 return {gain,worstTV,worstKL,knownWeight:total,accepted:gain!==null&&gain>=minGain&&worstTV<=maxTV&&worstKL<=maxKL};
}

function run(){
 const tests=[],metrics={};const test=(name,f)=>{try{f();tests.push({name,status:"PASS"});}catch(e){tests.push({name,status:"FAIL",error:String(e)});}};
 const p=D.theta(),a=D.synthetic("a",0),b=D.synthetic("b",0,{y:4}),rows=[a,b],old={next:3,slots:[{id:1,members:["a"]},{id:2,members:["b"]}]},merged=D.evolve(old,D.observations(p,rows).z),probes=[{id:"probe",x:a.x,y:0,weight:1,p0:Array(5).fill(.2)}];
 test("actual same-center merge rejected by predictive retention despite complexity gain",()=>{const r=score(p,rows,old,merged,probes);check(r.gain>0&&!r.accepted&&r.worstTV>1e-5,"merge guard");metrics.strict=r;});
 test("looser fixed tolerance permits same candidate, not semantic equivalence",()=>{const r=score(p,rows,old,merged,probes,{maxTV:.01,maxKL:.01});check(r.accepted,"loose");metrics.loose=r;});
 test("missing labels cannot justify structure by complexity alone",()=>{const r=score(p,rows,old,merged,probes.map(q=>({...q,y:null})));check(!r.accepted&&r.gain===null,"missing");});
 test("identity cannot claim positive gain",()=>{const r=score(p,rows,old,old,probes);check(!r.accepted&&r.gain===0&&r.worstTV===0,"identity");});
 test("bounded utility change and Pinsker on actual distributions",()=>{const q=probes[0],x=D.relationGraph(p,q,rows,old,false).p,y=D.relationGraph(p,q,rows,merged,false).p,t=tv(x,y),k=kl(x,y);check(t*t<=k/2+1e-15,"Pinsker");for(let mask=0;mask<32;mask++){let delta=x.reduce((s,v,i)=>s+(v-y[i])*((mask>>i)&1),0);check(Math.abs(delta)<=t+1e-15,"utility");}metrics.utility={tv:t,kl:k,vertices:32};});
 test("finite probes cannot certify unseen inputs: two distributions agree on probe but differ elsewhere",()=>{const a=[.8,.05,.05,.05,.05],b=[.05,.05,.05,.05,.8];check(tv(a,a)===0&&tv(a,b)>.7,"unseen");});
 return {passed:tests.filter(t=>t.status==="PASS").length,failed:tests.filter(t=>t.status==="FAIL").length,tests,metrics,scope:"Fixed structure proposal scoring witness; no authoritative probe registry, fitting, or semantic discovery."};
}
export {score,run};
if(process.argv[1]&&import.meta.url===pathToFileURL(process.argv[1]).href){const r=run();console.log(JSON.stringify(r,null,2));if(r.failed)process.exitCode=1;}
