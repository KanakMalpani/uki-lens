// Optional local-only acceptance test. Requires the preview GPU server and Playwright.
// node eval/temple_smoke.cjs authorized-synthetic.png first-pid second-pid
// Uses synthetic inputs only. No screenshots, downloads, session IDs or portraits are saved.
"use strict";
const assert = require("node:assert/strict");
const {chromium} = require(process.env.PLAYWRIGHT || "playwright");
const [photo, first, second] = process.argv.slice(2);
const origin = "http://127.0.0.1:8776";
let step = "start";
const mark = name => { step = name; console.log("Checking", name); };

async function exercise(browser) {
  const context = await browser.newContext({
    viewport:{width:1440,height:900}, acceptDownloads:false, serviceWorkers:"block"
  });
  const errors = [], actions = [], jobs = [];
  let denials = 0;
  await context.routeWebSocket("**/*", socket => { errors.push("WebSocket"); socket.close(); });
  await context.route("**/*", route => {
    const request = route.request(), url = new URL(request.url());
    if (url.origin !== origin) { errors.push("external request"); return route.abort(); }
    if (url.pathname === "/api/action") actions.push(request.postDataJSON());
    if (url.pathname === "/api/try") jobs.push(url.searchParams);
    return route.continue();
  });
  const page = await context.newPage();
  // A multipart job can exceed Chrome's DevTools response cache. Observe
  // the browser's actual response before eviction without changing the request.
  await page.addInitScript(() => {
    const send = window.fetch;
    window.fetch = async (...args) => {
      const response = await send(...args);
      if (new URL(response.url).pathname === "/api/try") window.jobReport = response.clone().json();
      return response;
    };
  });
  page.setDefaultTimeout(10000);
  page.on("pageerror", error => errors.push(error.name));
  page.on("response", res => {
    if (res.status() >= 400) errors.push("HTTP " + res.status());
  });
  const el = s => page.locator(s);
  const click = s => el(s).click();
  const see = s => el(s).waitFor();
  const escape = () => page.keyboard.press("Escape");
  async function upload(file) {
    const [chooser] = await Promise.all([page.waitForEvent("filechooser"),click("#photo")]);
    await chooser.setFiles(file);
    await see("#controls:enabled");
    await see("#preview");
    await el("#preview").evaluate(img => img.decode());
  }
  async function run(trigger, pids, wide = false) {
    await page.evaluate(() => { window.jobReport = null; });
    const started = Date.now();
    const [res] = await Promise.all([
      page.waitForResponse(r => new URL(r.url()).pathname === "/api/try",{timeout:35000}),
      click(trigger)
    ]);
    assert.equal(res.status(),200);
    const query = new URL(res.url()).searchParams;
    assert.equal(query.get("ids"),pids.join(","));
    assert.equal(query.get("wide") === "true",wide);
    assert.equal(query.has("sample"),false);
    await page.waitForFunction(() => window.jobReport !== null);
    const data = await page.evaluate(() => window.jobReport);
    assert.deepEqual(data.results.map(row => row.pid),pids);
    if (wide) assert.ok(data.wide && !data.session,"inspection cannot mint an action session");
    else assert.ok(data.session,"the original session must be available");
    const delivered = data.results.filter(row => row.passed);
    for (const row of delivered) {
      assert.equal(row.images.length,3);
      assert.equal(row.views.length,3);
    }
    console.log({wide, requested:pids.length, delivered:delivered.length, retake:data.retake?.code,
      responseMs:Date.now()-started, processingSeconds:data.total_seconds, batchPaise:data.total_paise,
      yaw:data.face?.angles});
    return data;
  }
  async function deny(report,pid,action,consent=false) {
    // Check the real server gate directly, independently of button visibility.
    const res = await context.request.post(origin+"/api/action", {
      data:{session:report.session,pid,action,consent}, maxRedirects:0
    });
    assert.equal(res.status(),403,action+" must be refused");
    assert.ok((await res.json()).detail);
    denials++;
  }
  async function checkServerCart(report,row,expected) {
    // A permitted read gives the actual sandbox state after a denied write.
    assert.ok(row.evidence.eligible_actions.includes("size"));
    const result = await context.request.post(origin+"/api/action", {
      data:{session:report.session,pid:row.pid,action:"size"}, maxRedirects:0
    });
    assert.equal(result.status(),200);
    assert.deepEqual((await result.json()).cart,expected);
  }
  async function checkCart(report,row) {
    const before = actions.length;
    const review = !!row.evidence.cart_review;
    if (review) {
      await deny(report,row.pid,"cart");
      await checkServerCart(report,row,[]);
      await click("#cart");
      await see("#review");
      assert.equal(await el("#reviewPhotos img").count(),3);
      await escape();
      assert.equal(actions.length,before);
      assert.ok(await el("#basketCount").isHidden());
      await click("#cart");
      await click("#approve");
    } else {
      await click("#cart");
      assert.ok(await el("#review").isHidden());
    }
    await see("#basketCount");
    await checkServerCart(report,row,[row.pid]);
    const expected = review ? [["review",true],["cart",false]] : [["cart",false]];
    assert.deepEqual(actions.slice(before).map(a => [a.action,a.consent]),expected);
    for (const item of actions.slice(before)) {
      assert.ok(item.session === report.session && item.pid === row.pid,"cart scope");
    }
    await click("#basket");
    assert.equal(await el("#drawerBody li").count(),1);
    assert.ok((await el("#drawerBody li").innerText()).includes(row.pid));
    await escape();
    return review;
  }
  async function checkDownload(report,pid) {
    const before = actions.length;
    await deny(report,pid,"download");
    await click("#save");
    await escape();
    assert.equal(actions.length,before);
    await click("#save");
    await el("#choice").selectOption({index:1});
    const [file] = await Promise.all([page.waitForEvent("download"),click("#download")]);
    assert.equal(file.suggestedFilename(),pid+"-right.jpg");
    assert.equal(actions.length,before+1);
    const item = actions.at(-1);
    assert.ok(item.session === report.session && item.pid === pid &&
      item.action === "download" && item.consent,"consented original session");
  }
  async function portraits(row) {
    await see("#accepted #inspectTemples");
    const src = await el("#portraits img").evaluateAll(async images => {
      await Promise.all(images.map(img => img.decode()));
      return images.map(img => img.src);
    });
    assert.ok(row.images.every((v,i) => src[i] === "data:image/jpeg;base64,"+v),
      "the accepted portraits belong to the selected product");
  }
  async function layout() {
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth+1));
    assert.ok(await el("#templeDialog").evaluate(dialog =>
      dialog.scrollWidth <= dialog.clientWidth+1 && dialog.getBoundingClientRect().width <= innerWidth+1));
  }
  async function details(report,pid) {
    const info = report.temples[pid];
    await see(report.wide ? "#wideView[aria-pressed=true]" : "#standardView[aria-pressed=true]");
    if (report.wide) await el("#templeNote").filter({hasText:"Extra preview"}).waitFor();
    assert.ok((await el("#templeHeading").innerText()).includes(pid));
    const row = report.results.find(item => item.pid === pid);
    const portraits = el("#templePhotos .templePortrait:visible");
    assert.ok(await portraits.evaluateAll(async (list,expected) => {
      await Promise.all(list.map(img => img.decode()));
      return list.length === 2 && list.every((img,i) =>
        img.src === "data:image/jpeg;base64,"+expected[i] && img.naturalWidth === 512);
    },row.images.slice(1)),"the two visible turns must match the selected response");
    assert.ok(info.photo);
    assert.equal(info.details.length,2);
    assert.ok(info.details.every(Boolean));
    assert.notEqual(info.details[0],info.details[1]);
    const images = el("#templeDialog .templeDetail img:visible");
    await images.nth(1).waitFor();
    assert.ok(await images.evaluateAll(async (list,expected) => {
      await Promise.all(list.map(img => img.decode()));
      return list.length === 2 && list.every((img,i) => img.src === "data:image/jpeg;base64,"+expected[i]);
    },info.details),"the two close-ups must match this product and turn request");
    await layout();
  }
  async function inspect(report,row) {
    await portraits(row);
    const before = actions.length;
    await click("#inspectTemples");
    await see("#templeDialog");
    await layout();
    for (const selector of ["#standardView","#wideView","#productView"]) await see(selector);
    await details(report,row.pid);
    const wide = await run("#wideView",[row.pid],true);
    assert.ok(wide.results[0].passed);
    for (const i of [1,2]) assert.ok(Math.abs(wide.face.angles[i]) >= Math.abs(report.face.angles[i])+2);
    await details(wide,row.pid);
    await click("#productView");
    const photo = el('#templeDialog img[src$="/api/temple/'+row.pid+'"]');
    await photo.waitFor();
    await photo.evaluate(img => img.decode());
    assert.equal(await el("#templePhotos img").count(),1);
    await layout();
    await click("#standardView");
    await details(report,row.pid);
    const jobsBefore = jobs.length;
    await click("#closeTemple");
    await el("#templePhotos img").first().waitFor({state:"detached"});
    await click("#inspectTemples");
    await details(report,row.pid);
    await click("#wideView");
    await details(wide,row.pid);
    assert.equal(jobs.length,jobsBefore,"reopening the same product must reuse its checked wider turns");
    await escape();
    assert.ok(await el("#templeDialog").isHidden());
    assert.equal(actions.length,before);
    assert.equal(report.results.length,2);
    await portraits(row);
  }

  mark("two selected products from one unmodified synthetic portrait");
  await page.goto(origin,{waitUntil:"domcontentloaded"});
  await see("#grid button:first-child");
  await click("#clear");
  for (const pid of [first,second]) {
    await el("#search").fill("#"+pid);
    await click('#grid [data-pid="'+pid+'"]');
  }
  await upload(photo);
  const original = await run("#run",[first,second]);
  assert.equal(original.mode,"single");
  assert.ok(original.results.every(row => row.passed));
  const [a,b] = original.results;
  mark("standard, wide and product views");
  await inspect(original,a);
  mark("mobile switch and independent product inspection");
  await page.setViewportSize({width:375,height:840});
  await el("#switcher button").nth(1).click();
  await inspect(original,b);
  assert.equal(jobs.length,3);
  mark("permission gates and original cart after inspection");
  assert.ok(await el("#basketCount").isHidden());
  await checkDownload(original,b.pid);
  await checkServerCart(original,b,[]);
  await checkCart(original,b);
  await el("#switcher button").first().click();
  await portraits(a);
  assert.equal(await el("#basketCount").innerText(),"1");
  await click("#edit");
  await see("#setup");
  assert.ok(await el("#basketCount").isHidden());
  mark("duplicate turn rejected before any action");
  await click("#three");
  for (const slot of ["#left","#right"]) { await click(slot); await upload(photo); }
  const duplicate = await run("#run",[first,second]);
  assert.equal(duplicate.retake.code,"duplicate");
  assert.equal(duplicate.retake.slot,"right");
  assert.ok(duplicate.results.every(row => !row.passed && !row.images?.length));
  await deny(duplicate,first,"cart");
  await deny(duplicate,second,"download",true);
  await see("#recovery");
  await click("#retry");
  assert.equal(await el("#right").getAttribute("aria-pressed"),"true");
  await click("#one");
  mark("recovery and real review decision");
  // Feed the clear-lens preview back through the real obstruction check.
  const fixture = {name:"synthetic.jpg",mimeType:"image/jpeg",buffer:Buffer.from(b.images[0],"base64")};
  await upload(fixture);
  const retry = await run("#run",[first,second]);
  if (retry.retake) {
    await deny(retry,first,"cart");
    console.log("Existing glasses blocked. No human approval demonstrated.");
  } else {
    const row = retry.results.find(item => item.passed);
    assert.ok(row,"at least one recovered item");
    await portraits(row);
    if (await checkCart(retry,row)) {
      await deny(retry,row.pid,"review",true);
      const other = retry.results.find(item => item.pid !== row.pid);
      if (!other.passed || other.evidence.cart_review) await deny(retry,other.pid,"cart");
      console.log("Review required, dismissal, explicit approval and scoped cart verified");
    } else console.log("No review requested for this synthetic input.");
    await click("#retake");
    assert.ok(await el("#run").isDisabled());
  }
  assert.deepEqual(errors,[]);
  console.log("Temple smoke passed", {jobs:jobs.length, denials});
}

(async () => {
  assert.ok(photo && /^\d+$/.test(first) && /^\d+$/.test(second) && first !== second);
  const browser = await chromium.launch({
    channel:"chrome",headless:true,args:["--disable-background-networking","--use-fake-device-for-media-stream"]
  });
  try { await exercise(browser); }
  finally { await browser.close(); }
})().catch(error => {
  console.error("Failed at",step,error.name,error.stack?.match(/temple_smoke\.cjs:\d+/g));
  process.exitCode = 1;
});
