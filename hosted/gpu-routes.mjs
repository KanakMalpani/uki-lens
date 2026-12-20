import {existsSync,readdirSync,readFileSync,writeFileSync} from 'node:fs';
import {join,relative,resolve,sep} from 'node:path';
import {execFileSync} from 'node:child_process';
import {fileURLToPath} from 'node:url';
const [stage,state,option]=process.argv.slice(2);
if (process.argv.length>5 || (option && option!=='--check')) throw Error('Unknown GPU route option');
if (!stage || !state || existsSync(join(state,'stop'))) throw Error('Expected a staging directory and a live GPU state directory.');
let route;
try {
 route=JSON.parse(readFileSync(join(state,'route.json'),'utf8'));
} catch {
 throw Error('Missing or invalid private route file.');
}
const {site,base,until,instance}=route ?? {};
if(typeof base!=='string' || typeof site!=='string' ||
 !/^https:\/\/[a-z0-9-]+\.trycloudflare\.com\/[a-f0-9]{64}$/.test(base) ||
 !/^https:\/\/[a-z0-9-]+\.vercel\.app$/.test(site) ||
 (until!==null && (!Number.isSafeInteger(until) || until<=Date.now() || until>8.64e15)))throw Error('No active route');
// Probe a catalogue only, never a shopper's photo. Don't log URLs or
// network exceptions, which may contain the bearer path.
async function check(origin) {
 if(typeof instance!=='string' || !/^[a-f0-9]{32}$/.test(instance)) throw Error('Missing GPU launch ID');
 let data;
 try {
  const response=await fetch(origin+'/api/catalog',{redirect:'error',signal:AbortSignal.timeout(15000),
    headers:{Origin:site,'Cache-Control':'no-cache'}});
  if (response.ok) data=await response.json();
 } catch {}
 if(!data || data.gpu_instance!==instance || !data.picks?.length || data.samples?.length!==0)
  throw Error('Requested GPU session could not be verified. Check the host and deployment.');
 console.log('Verified GPU launch '+instance+' with '+data.picks.length+' frames.');
}
if(stage==='--verify') {
 await check(site);
 process.exit(0);
}
const inside=relative(resolve(stage),resolve(state));
if (!inside || (inside!=='..' && !inside.startsWith('..'+sep) && !/^[a-z]:/i.test(inside)))
 throw Error('Keep private route credentials outside the deployment directory.');
if (option==='--check') await check(base);
if(!existsSync(stage) || !readdirSync(stage).length) {
 execFileSync(process.execPath,[fileURLToPath(new URL('./gpu-build.mjs',import.meta.url)),stage],{windowsHide:true});
}
const allowed=['app.js','deep-turns.css','deep-turns.js','index.html','style.css','temples.css','temples.js','vercel.json'];
if (readdirSync(stage).sort().join('|')!==allowed.join('|')) throw Error('Use only a clean GPU storefront stage.');
const path=join(stage,'vercel.json');
const cfg=JSON.parse(readFileSync(path,'utf8'));
if (cfg.rewrites || !Array.isArray(cfg.headers)) throw Error('Use a fresh GPU storefront build for each switch.');
cfg.rewrites=['catalog','health','frame/:pid','temple/:pid','try','profile-turn','action'].map(p=>({
 source:'/api/'+p,destination:base+'/api/'+p,respectOriginCacheControl:true
}));
const app=join(stage,'app.js');
const deep=join(stage,'deep-turns.js');
function guard(js,entry,expired='throw Error("This temporary GPU demo has ended.");') {
 if (!js.includes(entry)) throw Error('Missing deadline entry '+entry);
 if (until === null) return js;
 return js.replace(entry,entry+'\n'+entry.match(/^ */)[0]+'  if (Date.now() >= '+until+') '+expired);
}
const js=guard(readFileSync(app,'utf8'),'async function request(url, options) {');
const profile=guard(readFileSync(deep,'utf8'),'  async function generate(row) {');
const catalogue=guard(js,'function loadCatalogue() {',
 '{ $("all").disabled = true; $("status").textContent = "This temporary GPU demo has ended."; return; }');
const label=until===null ? 'GPU demo' : 'Live until '+new Date(until).toLocaleTimeString("en-IN",{hour:"numeric",minute:"2-digit",timeZone:"Asia/Kolkata"})+' IST';
const doc=join(stage,'index.html');
const html=readFileSync(doc,'utf8')
 .replace('<strong>Temporary demo</strong>', '<strong>'+label+'</strong>')
 .replace('<title>', '<link rel="icon" href="data:,"><title>');
writeFileSync(doc,html);
writeFileSync(app,catalogue);
writeFileSync(deep,profile);
writeFileSync(path,JSON.stringify(cfg,null,2)+'\n');
