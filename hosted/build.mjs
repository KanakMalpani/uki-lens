// Static allowlist. Never publish the checkout, photos, product files or local traces.
import { copyFile, mkdir, readFile, writeFile } from "node:fs/promises";
import { createHash } from "node:crypto";
import { fileURLToPath } from "node:url";
process.chdir(fileURLToPath(new URL(".", import.meta.url)));
const vision = "node_modules/@mediapipe/tasks-vision";
await mkdir("dist/wasm",{recursive:true});
for (const file of ["index.html","studio.css","preview.mjs","frames.mjs","vercel.json"]) {
  await copyFile(file,"dist/"+file);
}
for (const file of ["vision_bundle.mjs","wasm/vision_wasm_internal.js","wasm/vision_wasm_internal.wasm",
  "wasm/vision_wasm_nosimd_internal.js","wasm/vision_wasm_nosimd_internal.wasm"]) {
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
