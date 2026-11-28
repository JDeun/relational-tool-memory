import {pathToFileURL} from "node:url";
function check(x,m){if(!x)throw Error(m);}

function assess(rows,mode,{lambda=.001,retain=.01,minGain=.0001}={}){
 check(["compress","form","revise"].includes(mode)&&rows.length>0&&[lambda,retain,minGain].every(x=>Number.isFinite(x)&&x>=0),"policy");
 let lo=0,hi=0,m=0,known=0,drift=0,protectedCount=0;const ids=new Set();
 for(const r of rows){
 check(typeof r.id==="string"&&!ids.has(r.id)&&["affected","protected"].includes(r.scope)&&Number.isFinite(r.w)&&r.w>0&&(r.y===null||Number.isInteger(r.y)&&r.y>=0&&r.y<5),"row");ids.add(r.id);
 for(const p of [r.old,r.new])check(p.length===5&&p.every(x=>Number.isFinite(x)&&x>=.0001)&&Math.abs(p.reduce((a,b)=>a+b,0)-1)<1e-12,"simplex");
 const tv=r.old.reduce((s,x,i)=>s+Math.abs(x-r.new[i]),0)/2;
 if(mode==="compress"||r.scope==="protected"){drift=Math.max(drift,tv);protectedCount++;}
 if(mode==="compress"||r.scope==="affected"){
 const d=r.old.map((x,i)=>Math.log(r.new[i]/x));lo+=r.w*(r.y===null?Math.min(...d):d[r.y]);hi+=r.w*(r.y===null?Math.max(...d):d[r.y]);m+=r.w;if(r.y!==null)known+=r.w;
 }}
 return {lower:m?lo/m:null,upper:m?hi/m:null,drift,known,protectedCount,eligible:m>0&&known>0&&protectedCount>0&&drift<=retain};
}

function decide(rows,mode,oldCount,newCount,cfg={}){
 check([oldCount,newCount].every(x=>Number.isInteger(x)&&x>=0&&x<=36),"count");
 const r=assess(rows,mode,cfg),penalty=(cfg.lambda??.001)*(oldCount-newCount),gain=r.lower===null?null:r.lower+penalty;
 return {...r,gain,accepted:r.eligible&&gain>=(cfg.minGain??.0001)&&(mode!=="compress"||newCount<oldCount)&&(mode==="compress"||r.lower>=(cfg.minGain??.0001))};
}

function run(){
 const a=[.8,.05,.05,.05,.05],b=[.05,.05,.05,.05,.8],rows=[{id:"affected",scope:"affected",w:1,y:4,old:a,new:b},{id:"protected",scope:"protected",w:1,y:0,old:a,new:a}];
 const tests=[],metrics={};function test(name,f){try{f();tests.push({name,status:"PASS"});}catch(e){tests.push({name,status:"FAIL",error:String(e)});}}
 test("revision allowed while global retention rejects",()=>{metrics.revision=decide(rows,"revise",2,2);metrics.compression=decide(rows,"compress",2,1);check(metrics.revision.accepted&&!metrics.compression.accepted,"locality");});
 test("unrelated drift rejects even large affected gain",()=>check(!decide([rows[0],{...rows[1],new:b}],"revise",2,2).accepted,"retention"));
 test("missing labels use sharp finite completion bounds",()=>{const r=[...rows,{...rows[0],id:"missing",y:null,w:2}];const v=decide(r,"revise",2,2);const all=Array.from({length:5},(_,y)=>decide(r.map(x=>x.y===null?{...x,y}:x),"revise",2,2).lower);check(Math.abs(v.lower-Math.min(...all))<1e-12&&Math.abs(v.upper-Math.max(...all))<1e-12&&!v.accepted,"bounds");metrics.missing=v;});
 test("formation cannot pass by complexity alone",()=>check(!decide(rows.map(x=>({...x,new:x.old})),"form",3,1).accepted,"gain"));
 test("empty protected set and all missing reject",()=>{check(!decide([rows[0]],"revise",2,2).accepted,"no protection");check(!decide(rows.map(x=>({...x,y:null})),"revise",2,2).accepted,"no label");});
 test("compression permits identical predictions with smaller structure",()=>check(decide(rows.map(x=>({...x,new:x.old})),"compress",2,1).accepted,"compress"));
 return {passed:tests.filter(x=>x.status==="PASS").length,failed:tests.filter(x=>x.status==="FAIL").length,tests,metrics,scope:"Constructed distribution-level witness, not actual neural lifecycle integration."};
}
export {assess,decide,run};
if(process.argv[1]&&import.meta.url===pathToFileURL(process.argv[1]).href){const r=run();console.log(JSON.stringify(r,null,2));if(r.failed)process.exitCode=1;}
