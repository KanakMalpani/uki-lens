import assert from "node:assert/strict";
import {spawnSync} from "node:child_process";
import {mkdtempSync,readFileSync,readdirSync,rmSync,writeFileSync} from "node:fs";
import {join} from "node:path";
import {tmpdir} from "node:os";
import test from "node:test";
import {fileURLToPath} from "node:url";

const script=fileURLToPath(new URL("../hosted/gpu-routes.mjs",import.meta.url));
const site="https://shop.vercel.app", instance="a".repeat(32), secret="b".repeat(64);
const base="https://test-only.trycloudflare.com/"+secret;
function setup(t) {
  const dir=mkdtempSync(join(tmpdir(),"beyond-lens-handoff-"));
  t.after(()=>rmSync(dir,{recursive:true,force:true}));
  const stage=join(dir,"output");
  const save=entry=>writeFileSync(join(dir,"route.json"),JSON.stringify({site,base,instance,until:null,...entry}));
  save({});
  function run(target=stage, returned=instance) {
    const mock='globalThis.fetch=async(url)=>({ok:url==='+JSON.stringify((target==="--verify"?site:base)+"/api/catalog")+
      ',json:async()=>({gpu_instance:'+JSON.stringify(returned)+',picks:["1"],samples:[]})});';
    const args=["--import","data:text/javascript,"+encodeURIComponent(mock),script,target,dir];
    if(target!=="--verify") args.push("--check");
    const result=spawnSync(process.execPath,args,{encoding:"utf8",windowsHide:true});
    assert.doesNotMatch(result.stdout+result.stderr,new RegExp(secret));
    return result;
  }
  return {dir,stage,save,run,read:name=>readFileSync(join(stage,name),"utf8")};
}

test("manual GPU handoff routes all features without adding a countdown or client secret",t=>{
  const {stage,run,read}=setup(t);
  const r=run();
  assert.equal(r.status,0,r.stderr);
  const paths=["catalog","health","frame/:pid","temple/:pid","try","profile-turn","action"];
  const {rewrites}=JSON.parse(read("vercel.json"));
  assert.deepEqual(rewrites.map(x=>x.destination),paths.map(p=>base+"/api/"+p));
  assert.deepEqual(rewrites.map(x=>x.source),paths.map(p=>"/api/"+p));
  for(const file of readdirSync(stage).filter(x=>x!=="vercel.json")) {
    assert.doesNotMatch(read(file),/Live until|temporary GPU demo has ended|trycloudflare\.com/);
    assert.ok(!read(file).includes(secret));
  }
  assert.equal(run("--verify").status,0);
  assert.notEqual(run("--verify","wrong-host").status,0);
  assert.notEqual(run().status,0);
});

test("a timed session retains its expiry guards, including the new profile form",t=>{
  const {save,run,read}=setup(t);
  const until=Date.now()+120000;
  save({until});
  const r=run();
  assert.equal(r.status,0,r.stderr);
  assert.match(read("index.html"),/Live until/);
  for(const file of ["app.js","deep-turns.js"]) assert.ok(read(file).includes("Date.now() >= "+until));
});

test("rejects expired, missing, untrusted, stale and stopped routes before staging",t=>{
  const {dir,save,run}=setup(t);
  for(const bad of [{until:1},{until:undefined},{base:"https://other.example/"+secret},
                    {base:base+"?suffix"},{site:site+"/path"},{instance:""}]) {
    save(bad);
    assert.notEqual(run().status,0);
  }
  save({});
  assert.notEqual(run(undefined,"different").status,0);
  writeFileSync(join(dir,"stop"),"");
  assert.notEqual(run().status,0);
  assert.deepEqual(readdirSync(dir).sort(),["route.json","stop"]);
});
