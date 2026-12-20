// Optional browser QA. PLAYWRIGHT may point to an existing Playwright installation.
// node eval/storefront_smoke.cjs front.jpg left.jpg right.jpg
// Uses the loopback demo only. The server counts these requests in diagnostics.
"use strict";
const assert = require("node:assert/strict");
const {chromium} = require(process.env.PLAYWRIGHT || "playwright");
const [front, left, right] = process.argv.slice(2);
const origin = "http://127.0.0.1:8765";
let step = "launch";
const check = name => { step = name; console.log("Checking", name); };

async function smoke(browser) {
  const context = await browser.newContext({
    viewport:{width:1440,height:900}, acceptDownloads:false, serviceWorkers:"block"
  });
  const errors = [];
  await context.route("**/*", route => {
    if (new URL(route.request().url()).origin === origin) return route.continue();
    errors.push("external request");
    return route.abort();
  });
  const page = await context.newPage();
  page.setDefaultTimeout(6500);
  page.on("pageerror", () => errors.push("script exception"));
  page.on("console", msg => { if (msg.type() === "error") errors.push("console error"); });
  page.on("response", r => { if (r.status() >= 400) errors.push("HTTP " + r.status()); });
  const el = selector => page.locator(selector);
  const click = selector => el(selector).click();
  const visible = selector => el(selector).waitFor();
  const text = selector => el(selector).innerText();
  const close = selector => el(selector + " button").first().click();
  async function choose(file, selector = "#photo") {
    const [chooser] = await Promise.all([page.waitForEvent("filechooser"), click(selector)]);
    assert.equal(chooser.isMultiple(), false);
    await chooser.setFiles(file);
    await visible("#preview");
    await visible("#controls:enabled");
    assert.ok(await el("#preview").evaluate(image => image.naturalWidth > 0));
  }
  async function layout(width) {
    await page.setViewportSize({width,height:850});
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
  }
  async function submit(count, profile, mode, retake = false) {
    const [response] = await Promise.all([
      page.waitForResponse(r => new URL(r.url()).pathname === "/api/try",{timeout:35000}),
      click("#run")
    ]);
    assert.ok(response.ok());
    assert.equal(new URL(response.url()).searchParams.get("profile"), profile);
    assert.equal(response.request().headers()["content-type"].startsWith("multipart/"), mode === "three");
    if (retake) {
      await visible("#recovery");
      assert.match(await text("#advice"), /already used|different view/);
      return;
    }
    await el("#results").waitFor({timeout:16000});
    assert.equal(await el("#switcher button").count(),count);
    assert.equal(await el("#portraits button").count(),3);
    const failed = await el("#switcher button").filter({hasText:"Failed"}).count();
    console.log("Delivered", count - failed, "of", count);
    assert.equal(failed,0,"A test product did not deliver all three views");
  }

  check("launch and header controls");
  const [catalogue] = await Promise.all([
    page.waitForResponse(r => r.url() === origin + "/api/catalog"),
    page.goto(origin, {waitUntil:"domcontentloaded"})
  ]);
  const {frames,samples} = await catalogue.json();
  await visible("#grid button:first-child");
  assert.equal(await el("#grid button").count(), frames.length);
  assert.equal(await el("#categories a").count(),5);
  for (const link of await el("#categories a").all()) {
    const target = new URL(await link.getAttribute("href"));
    assert.equal(target.origin,"https://www.lenskart.com");
    assert.ok(target.pathname.length>1);
    assert.equal(await link.getAttribute("target"),"_blank");
  }
  for (const name of ["profile","shortlist","basket"]) {
    await click("#"+name);
    await visible("#drawer");
    await close("#drawer");
  }
  await click("#shortlist");
  await click("#drawerBody button");
  assert.ok(await el("#search").evaluate(input => input === document.activeElement));
  await click("#find");
  await el("#search").fill("#"+frames[0].pid);
  await visible("#grid button:first-child");
  await click("#clear");
  await click("#grid button:first-child");
  assert.equal(await text("#savedCount"),"1");
  await el("#search").fill("");
  if (samples.length) {
    await el("#samples").selectOption({index:samples.length - 1});
    await click("#use");
    await visible("#sampleName");
    await click("#remove");
  }

  check("native chooser and intercepted picker fallback");
  await choose(front);
  await click("#remove");
  // Simulate a host that intercepts the native chooser. Exercise the alternative
  // picker with a generated image without opening an operating system dialog.
  await page.evaluate(() => {
    window.showOpenFilePicker = async () => [{getFile:async () => {
      const canvas = document.createElement("canvas");
      canvas.width = canvas.height = 240;
      const blob = await new Promise(resolve => canvas.toBlob(resolve));
      return new File([blob],"test.png",{type:"image/png"});
    }}];
  });
  await Promise.all([page.waitForEvent("filechooser"),click("#photo")]);
  await click("#browseSystem");
  await visible("#preview");
  await click("#remove");

  check("camera denied and device picker");
  await page.evaluate(() => {
    navigator.mediaDevices.getUserMedia = async () => { throw new DOMException("test","NotAllowedError"); };
  });
  await click("#camera");
  await visible("#fallback");
  await choose(front,"#devicePhoto");
  await click("#remove");
  await page.evaluate(() => {
    // The built-in fake camera can return a 2x2 placeholder in headless Chrome.
    navigator.mediaDevices.getUserMedia = async () => {
      const canvas = document.createElement("canvas");
      canvas.width = canvas.height = 2;
      setTimeout(() => { canvas.width = 640; canvas.height = 480; }, 350);
      const stream = canvas.captureStream(10);
      const tick = () => {
        if (stream.active) {
          canvas.getContext("2d").fillRect(0,0,640,480);
          requestAnimationFrame(tick);
        }
      };
      tick();
      return stream;
    };
  });
  check("synthetic camera capture, shutdown and cancellation");
  await click("#camera");
  await click("#capture:enabled");
  await visible("#preview");
  assert.ok(await el("#feed").evaluate(video => video.srcObject === null));
  await click("#camera");
  await close("#live");
  await click("#remove");

  check("desktop ten-frame single selfie");
  await choose(front);
  await click("#all");
  await el("#renderProfile").selectOption("economy");
  await submit(Math.min(frames.length,10),"economy","single");
  await layout(1440);
  check("frame switcher and portrait zoom");
  for (const button of await el("#switcher button").all()) {
    await button.click();
    assert.equal(await button.getAttribute("aria-pressed"),"true");
  }
  await el("#switcher button").first().click();
  for (const portrait of await el("#portraits button").all()) {
    await portrait.click();
    await click("#magnify");
    await visible("#magnify.enlarged");
    await click("#magnify");
    await close("#zoom");
  }
  check("consent, browser download event and size");
  await click("#save");
  await close("#consent");
  await click("#save");
  await el("#choice").selectOption({index:1});
  const [download] = await Promise.all([page.waitForEvent("download"),click("#download")]);
  assert.ok(download.suggestedFilename().endsWith("-right.jpg"));
  if (await el("#size").isVisible()) {
    await click("#size");
    await visible("#size:enabled");
    assert.match(await text("#feedback"),/mm/);
    console.log("Verified size action");
  }
  check("cart and details");
  await click("#cart");
  if (await el("#review").isVisible()) {
    await close("#review");
    await click("#cart");
    await click("#approve");
    console.log("Verified review");
  }
  await visible("#basketCount");
  await click("#basket");
  await visible("#drawerBody li");
  await close("#drawer");
  await click("#results summary");
  await visible("#trace table");
  await click("#edit");
  await visible("#preview");
  assert.ok(await el("#basketCount").isHidden());

  check("tablet and mobile navigation");
  await layout(768);
  await layout(375);
  await click("#menu");
  assert.equal(await el("#drawer nav a").count(), await el("#categories a").count());
  await close("#drawer");
  await click("#clear");
  await click("#grid button:first-child");
  await el("#renderProfile").selectOption("standard");
  await click("#one");
  await click("#three");
  await click("#front");
  await click("#left");
  await choose(left);
  await click("#right");
  await choose(front);
  check("duplicate recovery");
  await submit(1,"standard","three",true);
  await click("#retry");
  assert.equal(await el("#right").getAttribute("aria-pressed"),"true");
  await choose(right);
  check("mobile three-photo submission and retake");
  await submit(1,"standard","three");
  await layout(375);
  await click("#retake");
  await visible("#setup");
  assert.ok(await el("#run").isDisabled());
  check("diagnostics and refresh");
  await click("#diagnostics summary");
  await visible("#healthData");
  await click("#refreshHealth");
  await visible("#refreshHealth:enabled");
  assert.ok(Number(await text("#requests")) >= 3);
  check("simulated manual review and approval");
  // The local catalogue does not guarantee a review-gated result. Exercise
  // its dialog separately, with generated placeholders and no server writes.
  const image = await page.evaluate(() => document.createElement("canvas").toDataURL("image/jpeg").split(",")[1]);
  const pid = await el("#grid [aria-pressed=true]").getAttribute("data-pid");
  const actions = [];
  await page.route("**/api/try?*", route => route.fulfill({json:{
    mode:"single", trace:[], session:"simulated",
    results:[{pid,passed:true,images:[image,image,image],evidence:{cart_review:"Confirm the subject"}}]
  }}));
  await page.route("**/api/action", route => {
    const {action,consent} = route.request().postDataJSON();
    actions.push([action,consent]);
    return route.fulfill({json:{cart:action === "cart" ? [pid] : []}});
  });
  await click("#one");
  if (samples.length) await click("#use");
  else await choose(front);
  await click("#run");
  await click("#cart");
  await close("#review");
  assert.equal(actions.length,0);
  await click("#cart");
  await click("#approve");
  await visible("#basketCount");
  assert.deepEqual(actions,[["review",true],["cart",false]]);
  assert.deepEqual(errors,[]);
  console.log("Storefront smoke passed");
}

(async () => {
  if (!(front && left && right)) throw Error("Supply front, left and right test images");
  const browser = await chromium.launch({
    channel:"chrome", headless:true, args:["--use-fake-device-for-media-stream","--disable-background-networking"]
  });
  try { await smoke(browser); }
  finally { await browser.close(); }
})().catch(error => {
  // Suppress request data, file paths, session IDs and product IDs in logs.
  console.error("Failed at",step,error.name,error.stack?.match(/storefront_smoke\.cjs:\d+/g));
  process.exitCode = 1;
});
