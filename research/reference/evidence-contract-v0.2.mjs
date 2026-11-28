import { pathToFileURL } from "node:url";
// RTM M2/M3 contract witness (not production, not learned model).
// Synthetic observed vectors, frozen assignments and uniform group weights.
// Execute with Node.js: node research/reference/evidence-contract-v0.2.mjs

function invariant(ok,message){if(!ok)throw new Error(message);}

function clone(x){return JSON.parse(JSON.stringify(x));}

function canonical(x){
  if(x===null||typeof x==="boolean"||typeof x==="string")return JSON.stringify(x);
  if(typeof x==="number"){invariant(Number.isFinite(x),"non-finite value");return JSON.stringify(x);}
  if(Array.isArray(x))return "["+x.map(canonical).join(",")+"]";
  invariant(x&&typeof x==="object","invalid JSON");
  return "{"+Object.keys(x).sort().map(k=>JSON.stringify(k)+":"+canonical(x[k])).join(",")+"}";
}

function isId(x){return typeof x==="string"&&x.length>0;}

function scopeKey(s){invariant(s&&typeof s==="object","missing scope");const v=["tool","version","environment","function"].map(k=>s[k]);invariant(v.every(x=>isId(x)&&x!=="unknown"),"unknown scope");return canonical(v);}

function recordKey(r){return canonical([r.kind,r.entity]);}

function validateRecord(r,t){
  invariant(r&&["observation","assessment","declaration","hypothesis"].includes(r.kind)&&isId(r.entity)&&isId(r.revision),"record identity");
  if(r.kind==="observation"){
    invariant(Number.isSafeInteger(r.observedAt)&&r.observedAt<=t,"observation not yet available");
    invariant(Number.isSafeInteger(r.validFrom)&&(r.validTo===null||Number.isSafeInteger(r.validTo)&&r.validFrom<r.validTo),"valid interval");
    invariant(isId(r.group)&&r.group!=="unknown","group missing");
    invariant(r.scope&&["tool","version","environment","function"].every(k=>isId(r.scope[k])),"scope missing");
    invariant(Array.isArray(r.value)&&r.value.length>0&&r.value.every(Number.isFinite),"invalid observed vector");
    invariant(Array.isArray(r.assignment)&&r.assignment.length>0&&r.assignment.every(v=>Number.isFinite(v)&&v>=0)&&r.assignment.reduce((a,b)=>a+b,0)<=1+1e-12,"invalid assignment");
  }else if(r.kind==="assessment"){
    invariant(isId(r.targetRevision),"assessment target missing");
  }
  canonical(r);
}

function replay(events,cutoff){
  invariant(Number.isSafeInteger(cutoff)&&cutoff>=0,"bad cutoff");
  const active=new Map(), archive=new Map(), entities=new Set(), receipts=new Map(), applied=[];
  let lastSeq=0,lastAt=-Infinity;
  for(const ev of events){
    invariant(Number.isSafeInteger(ev.seq)&&ev.seq>=1,"bad seq");
    if(ev.seq>cutoff)break;
    invariant(isId(ev.id),"event id");
    const fingerprint=canonical({op:ev.op,record:ev.record??null,target:ev.target??null,reason:ev.reason??null});
    if(receipts.has(ev.id)){
      const old=receipts.get(ev.id);
      invariant(old.fingerprint===fingerprint&&old.seq===ev.seq&&old.at===ev.at,"conflicting event retry");
      continue;
    }
    invariant(ev.seq===lastSeq+1&&Number.isSafeInteger(ev.at)&&ev.at>=lastAt,"non-prefix log");
    invariant(["ADD","CORRECT","RETRACT"].includes(ev.op),"bad operation");
    const r=ev.record;
    if(ev.op==="ADD"){
      validateRecord(r,ev.at);
      invariant(!entities.has(recordKey(r))&&!archive.has(r.revision),"entity/revision reuse");
      if(r.kind==="assessment"){const target=archive.get(r.targetRevision);invariant(target?.kind==="observation"&&active.get(recordKey(target))?.revision===target.revision,"assessment must target active observation revision");}
      active.set(recordKey(r),clone(r));archive.set(r.revision,clone(r));entities.add(recordKey(r));
    }else{
      invariant(isId(ev.target)&&isId(ev.reason),"revision target and reason required");
      const target=archive.get(ev.target);
      invariant(target&&active.get(recordKey(target))?.revision===ev.target,"stale or unknown target");
      if(ev.op==="CORRECT"){
        validateRecord(r,ev.at);
        invariant(recordKey(r)===recordKey(target)&&!archive.has(r.revision),"correction identity/revision");
        if(r.kind==="assessment"){
          invariant(r.targetRevision===target.targetRevision,"assessment target is immutable");
          const raw=archive.get(r.targetRevision);invariant(raw?.kind==="observation"&&active.get(recordKey(raw))?.revision===raw.revision,"assessment target inactive");
        }
        active.set(recordKey(r),clone(r));archive.set(r.revision,clone(r));
      }else{
        invariant(r===undefined||r===null,"retract cannot contain replacement");
        active.delete(recordKey(target));
      }
    }
    lastSeq=ev.seq;lastAt=ev.at;receipts.set(ev.id,{fingerprint,seq:ev.seq,at:ev.at});applied.push(clone(ev));
  }
  invariant(lastSeq===cutoff,"cutoff not present");
  return {active,archive,applied,seq:lastSeq,at:lastAt};
}

function eligible(snapshot,q,policy){
  invariant(Number.isSafeInteger(q.time)&&snapshot.at<=q.time,"future snapshot");
  invariant(policy&&isId(policy.version)&&["exact","transfer"].includes(policy.mode)&&Array.isArray(policy.bridges),"bad policy");
  invariant(Number.isSafeInteger(policy.availableAt)&&policy.availableAt<=q.time,"future policy");
  const dst=scopeKey(q.scope);
  const allow=new Set(policy.mode==="transfer"?policy.bridges.filter(b=>scopeKey(b.to)===dst).map(b=>scopeKey(b.from)):[]);
  const out=[];
  for(const r of snapshot.active.values()){
    if(r.kind!=="observation")continue;
    if(r.observedAt>q.time||r.validFrom>q.time||(r.validTo!==null&&q.time>=r.validTo))continue;
    if(["tool","version","environment","function"].some(k=>r.scope[k]==="unknown"))continue;
    const k=scopeKey(r.scope);
    if(k===dst||allow.has(k))out.push(r);
  }
  return out.sort((a,b)=>a.revision<b.revision?-1:a.revision>b.revision?1:0);
}

function splitGroups(rows){const g=new Map();for(const r of rows){if(!g.has(r.group))g.set(r.group,[]);g.get(r.group).push(r);}return g;}

function zeros(P,D){return Array.from({length:P},()=>Array(D+1).fill(0));}

function groupContribution(rows,P,D){
  const a=zeros(P,D);if(!rows.length)return a;
  for(const r of rows){
    invariant(r.value.length===D&&r.assignment.length===P,"dimension mismatch");
    for(let j=0;j<P;j++){const w=r.assignment[j]/rows.length;for(let k=0;k<D;k++)a[j][k]+=w*r.value[k];a[j][D]+=w;}
  }
  return a;
}

function aggregate(rows,P,D){
  invariant(Number.isInteger(P)&&P>0&&Number.isInteger(D)&&D>0,"bad dimensions");
  const s=zeros(P,D);
  const g=splitGroups(rows);
  for(const key of [...g.keys()].sort()){
    const v=groupContribution(g.get(key),P,D);
    for(let j=0;j<P;j++)for(let k=0;k<=D;k++)s[j][k]+=v[j][k];
  }
  return s;
}

function directOracle(rows,P,D){
  const s=zeros(P,D),g=splitGroups(rows);
  for(const r of rows){invariant(r.value.length===D&&r.assignment.length===P,"dimension mismatch");
    const count=g.get(r.group).length;
    for(let j=0;j<P;j++){const w=r.assignment[j]/count;for(let k=0;k<D;k++)s[j][k]+=w*r.value[k];s[j][D]+=w;}
  }return s;
}

function deltaUpdate(oldRows,newRows,old,P,D){
  const x=splitGroups(oldRows),y=splitGroups(newRows),out=clone(old),changed=[];
  const keys=[...new Set([...x.keys(),...y.keys()])].sort();
  for(const key of keys){
    const a=x.get(key)??[],b=y.get(key)??[];
    if(canonical(a)===canonical(b))continue;
    changed.push(key);
    const before=groupContribution(a,P,D),after=groupContribution(b,P,D);
    for(let j=0;j<P;j++)for(let k=0;k<=D;k++)out[j][k]+=after[j][k]-before[j][k];
  }
  // Rebuild near-zero slots rather than treating cancellation residue as evidence.
  for(let j=0;j<P;j++)if(out[j][D]<1e-12){
    const fresh=aggregate(newRows,P,D);
    out[j]=fresh[j];
  }
  return {state:out,changed};
}

function close(a,b,tol=1e-10){return a.length===b.length&&a.every((r,j)=>r.length===b[j].length&&r.every((v,k)=>Math.abs(v-b[j][k])<=tol*(1+Math.abs(b[j][k]))));}

function runTests(){
  const tests=[];let failed=0;
  const test=(name,fn)=>{try{fn();tests.push({name,status:"PASS"});}catch(e){failed++;tests.push({name,status:"FAIL",error:String(e)});}};
  const check=(ok,m)=>invariant(ok,m);
  const rejects=(fn)=>{let thrown=false;try{fn();}catch{thrown=true;}check(thrown,"expected rejection");};
  const sc=(tool="A",version="1",environment="E",func="convert")=>({tool,version,environment,function:func});
  const rec=(id,val,opts={})=>({kind:"observation",entity:id,revision:id+"r1",observedAt:0,validFrom:0,validTo:null,scope:sc(),group:id,value:[val],assignment:[1],...opts});
  const add=(seq,r,at=seq)=>({id:"e"+seq,seq,at,op:"ADD",record:r});
  const correct=(seq,target,r,at=seq)=>({id:"e"+seq,seq,at,op:"CORRECT",target,record:r,reason:"test correction"});
  const retract=(seq,target,at=seq)=>({id:"e"+seq,seq,at,op:"RETRACT",target,reason:"test retraction"});
  const q=(time=100,scope=sc())=>({time,scope});
  const pol=(bridges=[],mode="exact",availableAt=0)=>({version:"p1",mode,availableAt,bridges});
  const get=(es,n,query=q(),p=pol())=>eligible(replay(es,n),query,p);
  const a=rec("a",0),b=rec("b",1),retry=rec("b2",1,{group:"b"});
  test("empty prefix and no memory",{call:undefined} instanceof Function?()=>{}:()=>check(close(aggregate(get([],0),1,1),[[0,0]]),"empty"));
  test("same receipt idempotent",()=>{const e=add(1,a);check(replay([e,e],1).active.size===1,"retry duplicated");});
  test("receipt conflict rejected",()=>rejects(()=>replay([add(1,a),add(1,b)],1)));
  test("entity reuse rejected",()=>rejects(()=>replay([add(1,a),add(2,{...a,revision:"r2"})],2)));
  test("revision reuse rejected",()=>rejects(()=>replay([add(1,a),add(2,{...b,revision:a.revision})],2)));
  test("unknown retract rejected",()=>rejects(()=>replay([retract(1,"absent")],1)));
  test("stale correction rejected",()=>rejects(()=>replay([add(1,a),correct(2,a.revision,{...a,revision:"a2"}),correct(3,a.revision,{...a,revision:"a3"})],3)));
  test("retraction does not erase archive",()=>{const s=replay([add(1,a),retract(2,a.revision)],2);check(s.archive.has(a.revision)&&!s.active.size,"archive lost");});
  test("retracted entity cannot be silently revived",()=>rejects(()=>replay([add(1,a),retract(2,a.revision),add(3,{...a,revision:"a2"})],3)));
  test("no retroactive correction",()=>{const es=[add(1,a,10),correct(2,a.revision,{...a,revision:"a2",value:[1]},20)];check(get(es,1,q(15))[0].value[0]===0&&get(es,2,q(20))[0].value[0]===1,"future correction");rejects(()=>get(es,2,q(15)));});
  test("same timestamp seq distinguishes snapshots",()=>{const es=[add(1,a,10),add(2,b,10)];check(get(es,1,q(10)).length===1&&get(es,2,q(10)).length===2,"same timestamp");});
  test("missing seq rejected",()=>rejects(()=>replay([add(2,a)],2)));
  test("nonmonotone commit time rejected",()=>rejects(()=>replay([add(1,a,10),add(2,b,9)],2)));
  test("unobserved future record rejected",()=>rejects(()=>replay([add(1,rec("f",1,{observedAt:2}),1)],1)));
  test("scope leakage blocked in both read and relation",()=>{const es=[add(1,a),add(2,rec("v2",1,{scope:sc("A","2")}))];const rows=get(es,2,q(10,sc("A","2")));check(rows.length===1&&close(aggregate(rows,1,1),[[1,1]]),"v1 leaked");});
  test("environment mismatch denied",()=>{const rows=get([add(1,a)],1,q(10,sc("A","1","other")));check(!rows.length,"env leaked");});
  test("unknown scope not wildcard",()=>{const rows=get([add(1,rec("u",1,{scope:sc("A","unknown")}))],1);check(!rows.length,"unknown admitted");});
  test("validity upper endpoint exclusive",()=>{const es=[add(1,rec("v",1,{validFrom:5,validTo:10}))];check(get(es,1,q(4)).length===0&&get(es,1,q(5)).length===1&&get(es,1,q(9)).length===1&&get(es,1,q(10)).length===0,"bad interval");});
  test("explicit directed transfer only",()=>{const t=sc("B","1"),p=pol([{from:sc(),to:t}],"transfer");check(get([add(1,a)],1,q(10,t),p).length===1&&get([add(1,a)],1,q(10,t),pol()).length===0,"bridge");const rb=rec("rb",1,{scope:t});check(!get([add(1,rb)],1,q(10),p).length,"reverse bridge");});
  test("future scope policy denied",()=>rejects(()=>get([add(1,a)],1,q(5),pol([],"exact",6))));
  test("hypothesis declaration assessment not observation",()=>{const es=[add(1,a),add(2,{kind:"hypothesis",entity:"h",revision:"h1",statement:"key expired"}),add(3,{kind:"declaration",entity:"d",revision:"d1",statement:"network works"}),add(4,{kind:"assessment",entity:"as",revision:"as1",targetRevision:a.revision,label:"incorrect"})];check(get(es,4).length===1,"non-observation leaked");});
  test("assessment cannot refer to future or stale raw revision",()=>{const as={kind:"assessment",entity:"as",revision:"as1",targetRevision:a.revision};rejects(()=>replay([add(1,as)],1));rejects(()=>replay([add(1,a),retract(2,a.revision),add(3,as)],3));});
  test("new evidence leaves prior observation",()=>{const es=[add(1,a),add(2,b)];check(get(es,2).length===2,"ADD removed prior");});
  test("group mass stable under homogeneous retry",()=>{const base=get([add(1,b)],1),rows=get([add(1,b),add(2,retry)],2);check(close(aggregate(base,1,1),aggregate(rows,1,1)),"duplicate group mass");});
  test("group count is not independent observation count",()=>{const rows=get([add(1,b),add(2,retry),add(3,a)],3);check(close(aggregate(rows,1,1),[[1,2]]),"group mass");});
  test("dynamic group correction recomputes survivors",()=>{const a2=rec("a2",1,{group:"a"}),es=[add(1,a),add(2,a2),retract(3,a.revision)];const before=get(es,2),after=get(es,3);const inc=deltaUpdate(before,after,aggregate(before,1,1),1,1);check(close(inc.state,[[1,1]])&&inc.changed.length===1,"wrong group delta");});
  test("correction moves group and scope",()=>{const es=[add(1,a),add(2,b),correct(3,a.revision,{...a,revision:"a2",group:"b",scope:sc("A","2")})];const x=get(es,2),y=get(es,3);check(close(deltaUpdate(x,y,aggregate(x,1,1),1,1).state,aggregate(y,1,1)),"scope move");});
  test("empty after last withdrawal",()=>{const es=[add(1,b),retract(2,b.revision)];const x=get(es,1),y=get(es,2);check(close(deltaUpdate(x,y,aggregate(x,1,1),1,1).state,[[0,0]]),"not empty");});
  test("fractional slots multidimensional",()=>{const rows=[rec("a",0,{value:[1,-2],assignment:[0.25,0.75]}),rec("b",0,{value:[4,8],assignment:[0.5,0.5]})];check(close(aggregate(rows,2,2),[[2.25,3.5,0.75],[2.75,2.5,1.25]]),"slot vector");});
  test("negative assignment rejected",()=>rejects(()=>replay([add(1,rec("x",1,{assignment:[-1]}))],1)));
  test("nonfinite vector rejected",()=>rejects(()=>replay([add(1,rec("x",1,{value:[Infinity]}))],1)));
  let randomizedTransitions=0,maxAbsError=0;
  test("seeded randomized add/correct/retract, scope changes, independent full recomputation",()=>{
    let seed=0xA57C1;const rand=()=>{seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed/4294967296;};
    for(let trial=0;trial<40;trial++){
      const es=[],live=new Map();let n=0,seq=0;const P=3,D=2,policy=pol();let prev=[],state=zeros(P,D);
      for(let k=0;k<50;k++){
        seq++;const keys=[...live.keys()];const choice=rand();
        const make=(id,rev)=>rec(id,0,{revision:rev,scope:sc("A",rand()<0.5?"1":"2"),group:"g"+Math.floor(rand()*8),value:[rand()*4-2,rand()*4-2],assignment:[0.1,0.2,0.7]});
        if(!keys.length||choice<0.5){const id="x"+(++n),r=make(id,id+"r"+seq);live.set(id,r);es.push(add(seq,r));}
        else {const id=keys[Math.floor(rand()*keys.length)],old=live.get(id);if(choice<0.78){const r=make(id,id+"r"+seq);live.set(id,r);es.push(correct(seq,old.revision,r));}else{live.delete(id);es.push(retract(seq,old.revision));}}
        const rows=get(es,seq,q(100,sc("A",k%3===0?"2":"1")),policy);
        const incremental=deltaUpdate(prev,rows,state,P,D).state;
        const oracle=directOracle(rows,P,D);
        check(close(incremental,oracle),"randomized mismatch "+trial+"/"+k);
        check(close(aggregate(rows,P,D),oracle),"full grouped mismatch");
        for(let j=0;j<P;j++)for(let d=0;d<=D;d++)maxAbsError=Math.max(maxAbsError,Math.abs(incremental[j][d]-oracle[j][d]));
        prev=rows;state=incremental;randomizedTransitions++;
      }
    }
  });
  return {passed:tests.length-failed,failed,randomizedTransitions,maxAbsError,tolerance:"1e-10 * (1 + abs(reference))",tests};
}


export { replay, aggregate, deltaUpdate, close, canonical, runTests };
if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const result=runTests();
  console.log(JSON.stringify(result,null,2));
  if(result.failed)process.exitCode=1;
}
