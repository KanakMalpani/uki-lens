// Static allowlist. Never publish the checkout, photos, product files or local traces.
import { copyFile, lstat, mkdir, readdir, readFile, writeFile } from "node:fs/promises";
import { createHash } from "node:crypto";
import { fileURLToPath } from "node:url";
process.chdir(fileURLToPath(new URL(".", import.meta.url)));
const vision = "node_modules/@mediapipe/tasks-vision";
const pages=["index.html","studio.css","preview.mjs","frames.mjs"];
const runtime=["vision_bundle.mjs","wasm/vision_wasm_internal.js","wasm/vision_wasm_internal.wasm",
  "wasm/vision_wasm_nosimd_internal.js","wasm/vision_wasm_nosimd_internal.wasm"];
const allowed=new Set([...pages,...runtime,"fonts.css","vercel.json","LICENSE-Apache-2.0.txt","face_landmarker.task"]);
// Never sweep an old staging directory into a static deployment.
for (const dir of ["","wasm/"]) {
  const target="dist/"+dir;
  await mkdir(target,{recursive:true});
  if (!(await lstat(target.slice(0,-1))).isDirectory()) throw Error("Expected a regular output directory");
  for (const item of await readdir(target,{withFileTypes:true})) {
    if (!dir && item.name==="wasm" && item.isDirectory()) continue;
    if (!item.isFile() || !allowed.has(dir+item.name)) {
      throw Error("Unexpected file in dist. Inspect the output directory before publishing.");
    }
  }
}
for (const file of pages) {
  await copyFile(file,"dist/"+file);
}
// An exported stage needs the response headers, without another build.
const {headers}=JSON.parse(await readFile("vercel.json","utf8"));
await writeFile("dist/vercel.json", JSON.stringify({headers},null,2));
for (const file of runtime) {
  await copyFile(vision+"/"+file,"dist/"+file);
}
await copyFile("../LICENSE-Apache-2.0.txt","dist/LICENSE-Apache-2.0.txt");
// Reuse only the storefront's open-licensed typefaces, including the complete notice.
const css = await readFile("../web/style.css","utf8");
const fonts = css.split(/\r?\n/).filter(s=>s.startsWith("@font-face")).join("\n");
const notice = css.match(/\/\* Copyright 2022 The Gantari[\s\S]*?\*\//);
if (!notice || !fonts || fonts.includes("data:image")) throw Error("Check storefront font licence");
await writeFile("dist/fonts.css", fonts+"\n"+notice[0]);
const url = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task";
const bytes = process.env.FACE_TASK ? await readFile(process.env.FACE_TASK) :
  Buffer.from(await (await fetch(url)).arrayBuffer());
if (createHash("sha256").update(bytes).digest("hex") !== "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff")
  throw Error("Unexpected face landmarker download");
await writeFile("dist/face_landmarker.task",bytes);
