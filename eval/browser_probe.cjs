// Verify the checked-out build before or after deployment. Use synthetic photos.
// node eval/browser_probe.cjs front.png right.png left.png [--live]
// Set PLAYWRIGHT to an installed Playwright package, BROWSER_CHANNEL to e.g. chrome.
"use strict";
const assert=require("node:assert/strict");
const fs=require("node:fs");
const path=require("node:path");
const {chromium}=require(process.env.PLAYWRIGHT || "playwright");
const args=process.argv.slice(2);
const live=args[3]==="--live";
const origin=live?"https://uki-lens.vercel.app":"http://127.0.0.1:8999";
const dist=path.resolve(__dirname,"../hosted/dist");
const types={".html":"text/html",".css":"text/css",".js":"application/javascript",
  ".mjs":"application/javascript",".wasm":"application/wasm",".task":"application/octet-stream"};
const assets=new Set(["index.html","fonts.css","studio.css","frames.mjs","preview.mjs",
  "vision_bundle.mjs","face_landmarker.task","wasm/vision_wasm_internal.js",
  "wasm/vision_wasm_internal.wasm","wasm/vision_wasm_nosimd_internal.js",
  "wasm/vision_wasm_nosimd_internal.wasm"]);
const report={live,passed:false,stage:"setup",views:[],unexpectedRequests:0,scriptErrors:0};

async function run(browser) {
  const ctx=await browser.newContext({serviceWorkers:"block"});
  // Pin every executable and model file to the local build before giving the
  // browser any input. No uploads, external traffic or arbitrary query strings.
  await ctx.route("**/*",async route=>{
    const request=route.request(), url=new URL(request.url());
    const name=url.pathname.slice(1)||"index.html";
    if (url.origin!==origin || request.method()!=="GET" || url.search || !assets.has(name)) {
      report.unexpectedRequests++;
      return route.abort();
    }
    try {
      const body=fs.readFileSync(path.join(dist,name));
      if (live) {
        const response=await route.fetch({maxRedirects:0});
        assert.equal(response.status(),200);
        assert.ok(body.equals(await response.body()));
        return await route.fulfill({response});
      }
      return await route.fulfill({body,contentType:types[path.extname(name)]});
    } catch {
      report.assetFailure=name;
      return route.abort();
    }
  });
  const page=await ctx.newPage();
  page.setDefaultTimeout(20000);
  page.on("pageerror",()=>{report.scriptErrors++;});
  report.stage="load";
  await page.goto(origin);
  await page.waitForSelector("#frames button");
  const upload=async file=>{
    await page.locator("#photo").setInputFiles(file);
    await page.waitForFunction(()=>!document.querySelector("#choose").disabled);
  };
  for (let i=0;i<3;i++) {
    report.stage=["front","right","left"][i];
    await page.locator(".slots button").nth(i).click();
    const start=performance.now();
    await upload(args[i]);
    await page.waitForSelector("#result");
    await page.evaluate(()=>new Promise(done=>requestAnimationFrame(()=>requestAnimationFrame(()=>done()))));
    const ms=Math.round(performance.now()-start);
    const count=await page.evaluate(()=>{
      const images=[...document.querySelectorAll("#frames canvas")];
      // Distinct rendered pixels in the upper face, ignoring button labels.
      const samples=images.map(c=>c.getContext("2d").getImageData(50,80,300,170).data);
      return samples.filter((a,i)=>samples.slice(0,i).every(b=>{
        let changed=0;
        for(let j=0;j<a.length;j+=4) if(Math.abs(a[j]-b[j])>8 && ++changed>=100) return true;
        return false;
      })).length;
    });
    report.views.push({slot:report.stage,ms,distinct:count});
    assert.equal(count,10);
    assert.ok(ms<20000);
  }
  report.stage="replacement";
  await upload(args[0]);
  assert.match(await page.innerText("#status"),/already in/);
  report.stage="three views";
  await page.click("#triplet");
  assert.equal(await page.locator("#strip canvas").count(),3);
  await page.click("#closeReview");
  report.stage="preference";
  await page.locator("#frames button").nth(2).click();
  assert.equal(await page.evaluate(()=>localStorage.length),0);
  await page.click("#remember");
  await page.reload();
  await page.waitForSelector("#frames button");
  assert.equal(await page.locator("#frames button").nth(2).getAttribute("aria-pressed"),"true");
  assert.ok(await page.isHidden("#result"));
  assert.equal(await page.locator(".slots .added").count(),0);
  await page.click("#forget");
  assert.equal(await page.evaluate(()=>localStorage.length),0);
  report.stage="privacy";
  assert.equal(report.unexpectedRequests+report.scriptErrors,0);
  assert.ok(!report.assetFailure);
  report.passed=true;
  report.stage="complete";
}

(async()=>{
  assert.ok(args.length===(live?4:3));
  const browser=await chromium.launch({channel:process.env.BROWSER_CHANNEL,headless:true});
  try { await run(browser); } finally { await browser.close(); }
})().catch(()=>{process.exitCode=1;}).finally(()=>console.log(JSON.stringify(report)));
