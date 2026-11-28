// Independent public-API regression tests with hand-calculated expectations.
import assert from "node:assert/strict";
import test from "node:test";
import { Ledger } from "./integrated-memory-v0.1.mjs";

const r=id=>({namespace:"reg",id});
const descriptor={operation:"lookup",inputUnit:"id",outputUnit:"scalar",protocol:"rpc",schemaClass:"one"};
const context={auth:"valid",network:"online",inputBand:"small",actionShape:"one"};
function setup(){
 const l=new Ledger();
 const register=(kind,id,payload)=>l.append({namespace:"reg",receipt:"register-"+id,at:0,op:"ADD",kind,id,revision:id,payload});
 register("descriptor","v1",{toolNamespace:"tools",tool:"service",version:"1",environment:"lab",descriptor});
 register("policy","exact",{mode:"exact",allowedOperations:[]});
 register("prior","base",{p:[.2,.2,.2,.2,.2],strength:1});
 return l;
}
function append(l,id,status,group,at=1){
 return l.append({namespace:"s",receipt:"add-"+id,at,op:"ADD",kind:"observation",id,revision:id+"1",payload:{descriptorRef:r("v1"),captureSeq:l.size,decisionAt:at,observedAt:at,validFrom:0,validTo:null,group,episode:"ep-"+id,context,observedStatus:status}});
}
function query(l,time=10){return {namespace:"eval",queryId:"q",time,cutoff:l.size,descriptorRef:r("v1"),policyRef:r("exact"),priorRef:r("base"),context};}
function near(a,b){assert.ok(Math.abs(a-b)<1e-12,`${a} != ${b}`);}
test("independent oracle for mixed-group counts, correction and withdrawal",()=>{
 const l=setup();
 append(l,"x","OK","g");
 append(l,"y","AUTH_REJECTED","g");
 append(l,"z",null,"h");
 const old=query(l);
 const first=l.predict(old);
 near(first.p[0],.35);near(first.p[2],.35);near(first.knownMass,1);near(first.missingMass,1);
 l.append({namespace:"s",receipt:"fix-y",at:2,op:"CORRECT",kind:"observation",id:"y",targetRevision:"y1",revision:"y2",payload:{observedStatus:"OK"},reason:"correct capture"});
 near(l.predict(query(l)).p[0],.6);
 l.append({namespace:"s",receipt:"withdraw-x",at:3,op:"RETRACT",kind:"observation",id:"x",targetRevision:"x1",reason:"invalid record"});
 near(l.predict(query(l)).p[0],.6);
 near(l.compare(old,query(l)).maxProbabilityError,0);
 assert.deepEqual(l.predict(old),first);
});
test("failed append leaves previous prediction and sequence intact",()=>{
 const l=setup();append(l,"x","OK","g");
 const before=query(l),prediction=l.predict(before),size=l.size;
 assert.throws(()=>l.append({namespace:"s",receipt:"bad",at:2,op:"CORRECT",kind:"observation",id:"x",targetRevision:"x1",revision:"x2",payload:{captureSeq:0},reason:"bad mutation"}));
 assert.equal(l.size,size);assert.deepEqual(l.predict(before),prediction);
});
test("future metadata and forged feature fields are rejected",()=>{
 const l=setup();const old=query(l);
 l.append({namespace:"reg",receipt:"later",at:0,op:"ADD",kind:"prior",id:"future",revision:"future",payload:{p:[.6,.1,.1,.1,.1],strength:1}});
 assert.throws(()=>l.predict({...old,priorRef:r("future")}));
 assert.throws(()=>l.predict({...query(l),context:{...context,label:"success"}}));
});
test("mixed-snapshot ranking is refused and reject-all cannot select",()=>{
 const l=setup(),old=query(l);append(l,"x","OK","g");
 assert.throws(()=>l.rank([old,query(l)],[1,0,0,0,0],{threshold:0,minMass:0,maxMissing:1}));
 assert.equal(l.rank([query(l)],[1,0,0,0,0],{threshold:null,minMass:0,maxMissing:1}).winner,null);
});
