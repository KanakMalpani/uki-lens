// node hosted/gpu-build.mjs <empty-staging-dir>
// Package only the GPU storefront. Gateway routes are supplied separately.
import {mkdirSync, readdirSync, readFileSync, writeFileSync} from "node:fs";
import {join, resolve} from "node:path";
import {Script} from "node:vm";

if (process.argv.length !== 3 || !process.argv[2].trim()) {
  throw new Error("Usage: node hosted/gpu-build.mjs <empty-staging-dir>");
}
const stage = resolve(process.argv[2]);
mkdirSync(stage, {recursive:true});
if (readdirSync(stage).length) throw new Error("Use an empty staging directory.");
const read = name => readFileSync(new URL("../web/" + name, import.meta.url), "utf8").replaceAll("\r\n","\n");

// Fail at build time if a change to the local UI invalidates a hosted adaptation.
function adapt(name, changes) {
  let text = read(name);
  for (const [from, to] of changes) {
    const next = text.replace(from, () => to);
    if (text === next) throw new Error(name + " changed. Check the hosted replacement for " + from);
    text = next;
  }
  return text;
}

const disclosure = "Try on frames sends your selected photos through Vercel and Cloudflare to the demo operator’s GPU computer. Wider turns resends your selfie. Each new 60° preview sends all three photos.";
const offline = "The temporary demo host may be offline. Please try again later.";
const html = adapt("index.html", [
  ['name="referrer" content="same-origin"', 'name="referrer" content="no-referrer"'],
  ['<script src="/app.js" defer></script>', `<link rel="stylesheet" href="/temples.css">
  <link rel="stylesheet" href="/deep-turns.css">
  <script src="/app.js" defer></script>
  <script src="/temples.js" defer></script>
  <script src="/deep-turns.js" defer></script>`],
  [/<p id="startHelp">[\s\S]*?<\/p>/, '<p id="startHelp">Enable JavaScript and refresh to start this temporary demo.</p>'],
  [/ *<strong id="sampleName"[^\n]*\n/, ""],
  [/ *<div id="practice" hidden>[\s\S]*?<\/div>\n/, ""],
  ["Your photos stay on this device.", "Preview on this device. Try-on sends photos to a remote GPU."],
  ['<div class="runRow">', '<p id="remoteNotice"><strong>Temporary demo</strong> · ' + disclosure +
    ' Use only photos you have permission to share.</p>\n        <div class="runRow">'],
  ['id="run" disabled', 'id="run" aria-describedby="remoteNotice" disabled'],
  ["Private session", "Demo session"],
  ["Private demo", "Temporary demo"],
  ["Newest first · Includes practice and monitor requests. Photos and IDs omitted. Local runs incur no cloud charge.",
    "Only activity from this browser is shown. Cost estimates cover processing on the GPU host."],
]);

// Both try-on and profile requests use slot names instead of device filenames.
function appendPhoto(body, key) {
  const file = photos[key].file;
  const extension = file.type === "image/png" ? "png" : file.type === "image/webp" ? "webp" : "jpg";
  body.append(key, file, key + "." + extension);
}

// This function is included in the browser script. Only a one-frame, explicitly
// requested inspection may omit the action session. Never promote it to a cart.
function validTryReport(url, data) {
  const query = new URLSearchParams(url.slice(url.indexOf("?")+1));
  const ids = (query.get("ids") || "").split(",");
  const wide = query.get("wide") === "true";
  if (!Array.isArray(data.trace) || !Array.isArray(data.results) || !ids[0] ||
      data.results.length !== ids.length || data.profile !== query.get("profile")) return false;
  if (wide) {
    if (ids.length !== 1 || data.wide !== true || data.mode !== "single" || "session" in data) return false;
  } else if (query.has("wide") || (data.wide ?? false) !== false ||
             typeof data.session !== "string" || !data.session.trim()) return false;
  return data.results.every((row,i) => {
    if (row?.pid !== ids[i] || typeof row.passed !== "boolean") return false;
    if (!row.passed) return true;
    const angles = data.face?.angles, details = data.temples?.[row.pid]?.details;
    return Array.isArray(row.images) && row.images.length === 3 &&
      row.images.every(img => typeof img === "string" && img.length > 0) &&
      Array.isArray(angles) && angles.length === 3 && angles.every(Number.isFinite) &&
      Array.isArray(details) && details.length === 2;
  });
}

const js = adapt("app.js", [
  // Remove the practice workflow even if a development backend returns sample IDs.
  ["picks, sample, report", "picks, report"],
  ["!photos.front && !sample", "!photos.front"],
  [/^  \$\("sampleName"\).*\n/gm, ""],
  ["!(url || sample)", "!url"],
  ["choose(photo, practice)", "choose(photo)"],
  ["  sample = practice;\n", ""],
  ['  if (multi) sample = null;\n  else discard', '  if (!multi) discard'],
  [/^  \$\("practice"\).*\n/gm, ""],
  [/^\$\("(?:use|samples)"\).*\n/gm, ""],
  [/^  for \(const s of catalog\.samples\).*\n/m, ""],
  ['    sample = null;\n', ""],
  [/\+ profile \+\n +\(sample .*?\);/, "+ profile;"],
  ['body.append(key, photos[key].file);', 'appendPhoto(body, key);'],
  ["30000 : 12000", "75000 : 15000"],
  ["{...options,signal:controller.signal}", '{...options,signal:controller.signal,mode:"same-origin",redirect:"error",cache:"no-store"}'],
  ["const data = await res.json();", `const data = await res.json();
    if (!data || typeof data !== "object" || Array.isArray(data)) throw Error("${offline}");
    if (res.ok && url.startsWith("/api/try?") && !validTryReport(url, data)) throw Error("${offline}");`],
  ["The local server took too long. Please retry.", "The demo GPU timed out. Please retry."],
  ["    throw error;\n  } finally", `    if (error instanceof TypeError || error instanceof SyntaxError) throw Error("${offline}");
    throw error;
  } finally`],
  ["Catalogue unavailable. Check the local server and retry.", offline],
  ["on HTTPS or localhost", "on HTTPS"],
  ["Private session", "Demo session"],
  ["Your try-on runs on this device. Only use photos you have permission to use.", disclosure],
  ["Local run, no cloud charge.", "Estimated GPU processing cost."],
  // The public gateway exposes only this visitor's activity.
  ["const runs = data.recent.map", "const runs = (data.recent ?? []).map"],
  ["Object.entries(data.retakes)", "Object.entries(data.retakes ?? {})"],
  [/    \$\("requests"\).textContent = data.requests;[\s\S]*?const s = data.summary;/, `    const s = data.summary ?? data;
    const count = (id, value) => { $(id).textContent = value ?? "—"; };
    count("requests", data.requests ?? s.requests);
    count("completed", data.completed_sets ?? s.completed_sets);
    count("rejected", data.rejected_sets ?? s.rejected_sets);
    count("allowed", data.allowed_actions);
    count("denied", data.denied_actions);`],
  [/    const memory = data.product_memory;[\s\S]*?    \$\("recentSummary"\)/, '    $("recentSummary")'],
  ['"No requests yet."', 's.requests ? "Summary only" : "No requests yet."'],
  ["Server totals · Updated", "This browser · Updated"],
  ["Diagnostics are available only on the host device.", "Session diagnostics unavailable."],
]) + "\n" + validTryReport.toString() + "\n" + appendPhoto.toString() + "\n";
const temples = adapt("temples.js", [
  [/^\/\/ Loaded only by the local preview, after app.js\..*\n\/\/ .*\n/m, ""],
  ['      if (sample) query.set("sample",sample);\n', ""],
  ['<button id="wideView">', '<button id="wideView" aria-describedby="wideNotice">'],
  ['    <div class="templeModes"', '    <p id="wideNotice"></p>\n    <div class="templeModes"'],
  ['    $("wideView").hidden = report.mode !== "single";',
    `    $("wideView").hidden = report.mode !== "single";
    $("wideNotice").textContent = (report.mode === "three"
      ? "Each new 60° profile sends all three photos again"
      : "Each new Wider turns preview sends your front photo again") +
      " through Vercel and Cloudflare to the demo GPU.";`],
]);
const deep = adapt("deep-turns.js", [
  ['See both sides of the frame and the fit around your ears.',
    'Each new preview sends all three photos through Vercel and Cloudflare to the demo host.'],
  [/^\/\/ Optional loopback preview\..*\n/m, ""],
  ['body.append(slot, photos[slot].file);', 'appendPhoto(body, slot);'],
  ['button.id = "deep60";', 'button.id = "deep60";\n  button.setAttribute("aria-describedby", "wideNotice");'],
  ['if (data?.target !== target ||', 'if (data?.target !== target || "session" in data ||'],
]);
if (/localhost|127\.0\.0\.1|loopback|Local run|local server|\bsamples?\b|stay on this device/i.test(html + js + temples + deep)) {
  throw new Error("Found a local-only reference in the hosted storefront.");
}
new Script(js, {filename:"app.js"});
new Script(temples, {filename:"temples.js"});
new Script(deep, {filename:"deep-turns.js"});
const css = read("style.css") + `
#remoteNotice { margin:14px 0 0; padding:12px 16px; color:var(--ink); background:#f2f5f2;
  border-left:3px solid #126555; font-size:15px; line-height:1.5 }
.privacy svg { flex-shrink:0 }
`;
const headers = {
  "Cache-Control":"private, no-store",
  "Permissions-Policy":"camera=(self), microphone=(), geolocation=()",
  "Referrer-Policy":"no-referrer",
  "X-Content-Type-Options":"nosniff",
  "X-Frame-Options":"DENY",
  "Cross-Origin-Resource-Policy":"same-origin",
  "Content-Security-Policy":[
    "default-src 'none'", "script-src 'self'", "style-src 'self'", "connect-src 'self'",
    "img-src 'self' data: blob:", "font-src 'self' data:", "media-src 'self' blob:",
    "object-src 'none'", "base-uri 'none'", "frame-ancestors 'none'", "form-action 'none'",
  ].join("; "),
};
const config = {headers:[{source:"/(.*)", headers:Object.entries(headers).map(([key,value]) => ({key,value}))}]};
for (const [name, content] of Object.entries({
  "index.html":html, "style.css":css, "app.js":js, "vercel.json":JSON.stringify(config,null,2) + "\n",
  "temples.js":temples, "temples.css":read("temples.css"),
  "deep-turns.js":deep, "deep-turns.css":read("deep-turns.css"),
})) writeFileSync(join(stage,name), content, {flag:"wx"});
