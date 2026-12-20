// Build locally with no tunnel, external requests or deployment.
import assert from "node:assert/strict";
import {execFileSync} from "node:child_process";
import {mkdtempSync, readdirSync, readFileSync, rmdirSync, unlinkSync} from "node:fs";
import {tmpdir} from "node:os";
import {join} from "node:path";
import test from "node:test";
import {fileURLToPath} from "node:url";

test("hosted GPU build includes the profile preview without local practice references", t => {
  const stage = mkdtempSync(join(tmpdir(), "tryon-gpu-build-"));
  t.after(() => {
    for (const name of readdirSync(stage)) unlinkSync(join(stage, name));
    rmdirSync(stage);
  });
  const build = fileURLToPath(new URL("../hosted/gpu-build.mjs", import.meta.url));
  execFileSync(process.execPath, [build, stage], {windowsHide:true});
  const files = readdirSync(stage).sort();
  assert.deepEqual(files, [
    "app.js", "deep-turns.css", "deep-turns.js", "index.html",
    "style.css", "temples.css", "temples.js", "vercel.json",
  ]);
  const read = name => readFileSync(join(stage, name), "utf8");
  const html = read("index.html");
  assert.match(html, /href="\/deep-turns\.css"/);
  assert.match(html, /src="\/app\.js"[\s\S]*src="\/temples\.js"[\s\S]*src="\/deep-turns\.js"/);
  assert.match(read("deep-turns.js"), /\/api\/profile-turn\?/);
  assert.match(read("deep-turns.js"), /openProfile60/);
  assert.match(read("deep-turns.js"), /Each new preview sends all three photos/);
  assert.match(read("deep-turns.js"), /data\.mode !== "three"/);
  assert.match(read("deep-turns.js"), /for \(const slot of slots\) appendPhoto\(body, slot\)/);
  assert.doesNotMatch(read("deep-turns.js"), /body = photos\.front/);
  assert.doesNotMatch(read("temples.js"), /60° profile preview sends your front photo/);
  assert.match(read("deep-turns.css"), /#openProfile60/);
  // Both dialog modes use the same uncropped portrait, including mobile.
  assert.match(read("deep-turns.js"), /className = "templePortrait deepPortrait"/);
  const portrait = read("temples.css").match(/\.templePortrait\s*\{([^}]+)\}/)[1];
  assert.match(portrait, /object-fit:\s*contain/);
  assert.match(portrait, /object-position:\s*center\s*;/);
  assert.match(portrait, /background:\s*white/);
  assert.doesNotMatch(read("temples.css") + read("deep-turns.css"), /object-fit:\s*cover/);
  for (const name of files) {
    const content = read(name);
    assert.doesNotMatch(content, /localhost|127\.0\.0\.1|\[::1\]|\/api\/samples?\b/i, name);
    if (/\.(html|js)$/.test(name)) assert.doesNotMatch(content, /\bsamples?\b|sampleName/i, name);
  }
});
