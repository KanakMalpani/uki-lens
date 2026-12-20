// node --test tests/web.test.mjs — no camera, server, GPU or real photos required.
import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import test from "node:test";
import vm from "node:vm";

const source = readFileSync(new URL("../web/app.js", import.meta.url), "utf8");
const html = readFileSync(new URL("../web/index.html", import.meta.url), "utf8");

// Exercise the page's real handlers with a small DOM stand-in and controlled responses.
async function page(catalog, browser = {}) {
  const ids = {}, downloads = [], requests = [];
  class Element {
    constructor(tag) { this.tag = tag; }
    value = "";
    hidden = false;
    disabled = false;
    open = false;
    className = "";
    classList = {
      toggle:(name, force = this.className !== name) => Boolean(this.className = force ? name : ""),
      remove:name => { if (this.className === name) this.className = ""; }
    };
    children = [];
    dataset = {};
    selectedIndex = 0;
    get firstChild() { return this.children[0]; }
    get length() { return this.children.length; }
    get selectedOptions() { return [this.children[this.selectedIndex]]; }
    append(...items) {
      this.children.push(...items);
      for (const item of items) if (item.id) ids[item.id] = item;
    }
    before(item) { if (item.id) ids[item.id] = item; }
    set innerHTML(markup) {
      for (const [,tag,id] of markup.matchAll(/<(\w+)\b[^>]*\bid="([^"]+)"/g)) {
        this.append(Object.assign(new Element(tag), {id}));
      }
    }
    replaceChildren(...items) { this.children = []; this.append(...items); }
    add(item) { this.append(item); this.value = this.selectedOptions[0].value; }
    querySelector(tag) { return this[tag] ??= new Element(tag); }
    querySelectorAll(selector) {
      if (selector === ".templeModes button") return ["standardView","wideView","deep60","productView"].map(id => ids[id]);
      return this.children.filter(item => item.dataset.pid);
    }
    setAttribute(key, value) { this[key] = String(value); }
    getAttribute(key) { return this[key]; }
    removeAttribute(key) { delete this[key]; }
    addEventListener(name, fn) { this["on" + name] = fn; }
    cloneNode() { return Object.assign(new Element(this.tag), {id:this.id}); }
    getBoundingClientRect() { return {left:0,top:0,width:200,height:250,right:200,bottom:250}; }
    getContext() { return {drawImage() {}}; }
    toBlob(save, type) { save(new Blob(["camera"], {type})); }
    focus() { state.document.activeElement = this; }
    scrollIntoView() { state.scrolledTo = this; }
    showModal() { this.open = true; }
    close() { this.open = false; this.onclose?.(); }
    click(event = {detail:0}) {
      if (this.tag === "a") downloads.push([this.download, this.href]);
      else if (!this.disabled) return this.onclick?.(event);
    }
    insertRow() { return {insertCell: () => ({})}; }
  }
  for (const [markup,tag,id] of html.matchAll(/<(\w+)\b[^>]*\bid="([^"]+)"[^>]*>/g)) {
    ids[id] = Object.assign(new Element(tag), {id, disabled:/\sdisabled\b/.test(markup), hidden:/\shidden\b/.test(markup)});
  }
  const state = {
    document: {
      body:new Element("body"),
      getElementById: id => ids[id], createElement: tag => new Element(tag),
      querySelectorAll: () => Object.values(ids).filter(el => el.tag === "dialog" && el !== ids.live),
      addEventListener(name,fn) { this[name] = fn; },
      querySelector: selector => selector === "dialog[open]" && Object.values(ids).find(el => el.tag === "dialog" && el.open)
    },
    window: {addEventListener(name,fn) { this[name] = fn; }, scrollTo() {}, ...browser}, navigator: {},
    Option: class {constructor(text,value) { this.text = text; this.value = value; }},
    Image: class {naturalWidth = 480; naturalHeight = 640; async decode() {}},
    URL, URLSearchParams, File, FormData, AbortController, DOMException, setTimeout, clearTimeout, setInterval, clearInterval,
    async fetch(path, options) {
      if (path === "/api/catalog") return catalog ? catalog() : Response.json({frames:[{pid:"1"},{pid:"2"}],picks:["1","2"],samples:[{id:"0",label:"Sample"}]});
      requests.push([path, options.body]);
      if (path.startsWith("/api/profile-turn?")) return state.profileTurn();
      if (path.startsWith("/api/try?")) return state.tryOn ? state.tryOn() : Response.json(state.result);
      if (path === "/api/health") return state.health();
      return state.action(JSON.parse(options.body));
    },
    action: () => Response.json({cart:[]}),
    result: {session:"session",mode:"single",trace:[],results:["1","2"].map(pid => ({
      pid, passed:true, images:["A","B","C"].map(v => pid+v), evidence:{eligible_actions:[]}
    }))}
  };
  vm.runInNewContext(source, state);
  await new Promise(resolve => setImmediate(resolve));
  return {ids, state, requests, downloads};
}

async function previewPage() {
  const context = await page();
  const {state} = context;
  for (const name of ["temples.js","deep-turns.js"]) {
    vm.runInContext(readFileSync(new URL("../web/" + name, import.meta.url), "utf8"), state);
  }
  state.preview = {pid:"1",mode:"three",target:60,complete:true,
    front:{image:"F",yaw:1,source:"supplied"},
    views:[{image:"R",detail:"R-detail",yaw:-59},{image:"L",detail:"L-detail",yaw:58}]};
  state.profileTurn = () => Response.json(state.preview);
  return context;
}

async function uploadViews(ids, slots = ["front", "left", "right"]) {
  for (const key of slots) {
    ids[key].click();
    ids.photo.files = [new File([key], key + ".jpg", {type:"image/jpeg"})];
    await ids.photo.onchange();
  }
}

test("direct 60° preview requires three photos and leaves the action session to standard try-on", async () => {
  const {ids, state, requests} = await previewPage();
  assert.equal(ids.one["aria-pressed"], "true");
  assert.match(ids.profileGuide.textContent, /60°.*three photos.*left and right/);
  await ids.preview60.click();
  assert.equal(ids.three["aria-pressed"], "true");
  assert.equal(ids.preview60.disabled, true);
  assert.equal(requests.length, 0);
  await uploadViews(ids);
  ids.all.click();
  assert.ok(ids.preview60.disabled && !ids.run.disabled);
  ids.grid.children[1].click();
  const pending = ids.preview60.click();
  assert.ok(ids.controls.disabled);
  await ids.preview60.click();
  await pending;
  assert.equal(ids.controls.disabled, false);
  assert.equal(requests.length, 1);
  assert.equal(requests[0][0], "/api/profile-turn?ids=1&target=60&complete=1");
  assert.deepEqual([...requests[0][1].keys()], ["front", "left", "right"]);
  assert.ok(ids.templeDialog.open && ids.results.hidden && !ids.setup.hidden);
  const modes = ids.templeDialog.querySelector(".templeModes");
  assert.ok(modes.hidden);
  const [focus, front, right, left] = ids.templePhotos.children;
  assert.deepEqual([front,right,left].map(fig => fig.children[1].src.split(",")[1]), ["F","R","L"]);
  assert.deepEqual([right,left].map(fig => fig.children[2].firstChild.src.split(",")[1]), ["R-detail","L-detail"]);
  focus.children.find(b => b.textContent === "Left only").click();
  assert.ok(front.hidden && right.hidden && !left.hidden);
  ids.closeTemple.click();
  await ids.preview60.click();
  assert.equal(requests.length, 1);
  ids.closeTemple.click();
  state.result.mode = "three";
  state.result.face = {angles:[0,-22,22]};
  state.result.temples = {"1":{details:["RD","LD"]}};
  await ids.run.click();
  ids.inspectTemples.click();
  assert.ok(!modes.hidden && ids.templeDialog.open);
  assert.equal(ids.templePhotos.children.length, 2);
  assert.equal(ids.templePhotos.className, "");
  await ids.deep60.click();
  assert.equal(ids.templePhotos.children.length, 3);
  assert.equal(ids.templePhotos.children[1].children[1].src, "data:image/jpeg;base64,R");
  assert.equal(requests.length, 2);
  ids.closeTemple.click();
  await ids.cart.click();
  assert.equal(requests[1][0], "/api/try?ids=1&profile=standard");
  assert.equal(JSON.parse(requests[2][1]).session, "session");
});

test("a camera selfie is kept when adding side photos and cannot request 60° alone", async () => {
  const {ids,state,requests} = await previewPage();
  const track = {stop() {}};
  state.navigator.mediaDevices = {async getUserMedia() {
    return {getTracks:() => [track], getVideoTracks:() => [track]};
  }};
  Object.assign(ids.feed,{play:async () => {},videoWidth:640,videoHeight:480,readyState:4});
  await ids.camera.click();
  ids.capture.click();
  await new Promise(resolve => setImmediate(resolve));
  await ids.preview60.click();
  assert.equal(requests.length, 0);
  assert.equal(ids.left["aria-pressed"], "true");
  assert.ok(ids.preview60.disabled && ids.run.disabled);
  await uploadViews(ids, ["left", "right"]);
  await ids.preview60.click();
  assert.ok(ids.templeDialog.open && ids.results.hidden && !ids.live.open);
  assert.equal(requests.length, 1);
  assert.equal(requests[0][0], "/api/profile-turn?ids=1&target=60&complete=1");
  assert.equal(requests[0][1].get("front").name, "front.jpg");
});

test("one-photo results offer a three-photo guide from both profile buttons without uploading", async () => {
  const {ids,state,requests} = await previewPage();
  await uploadViews(ids, ["front"]);
  state.result.face = {angles:[0,-22,22]};
  state.result.temples = {"1":{details:["RD","LD"]}};
  await ids.run.click();
  assert.equal(requests[0][0], "/api/try?ids=1&profile=standard");
  assert.equal(requests[0][1].name, "front.jpg");
  ids.openProfile60.click();
  assert.ok(ids.templeDialog.open && !ids.wideView.hidden);
  assert.match(ids.templePhotos.firstChild.children[1].textContent, /three photos/);
  ids.standardView.click();
  assert.equal(ids.templePhotos.children.length, 2);
  await ids.deep60.click();
  ids.templePhotos.firstChild.children[2].click();
  assert.ok(!ids.templeDialog.open && ids.results.hidden && !ids.setup.hidden);
  assert.equal(ids.three["aria-pressed"], "true");
  assert.equal(ids.left["aria-pressed"], "true");
  assert.ok(ids.preview60.disabled);
  assert.equal(requests.length, 1);
});

test("practice, incomplete uploads and switching to one photo never submit a profile", async () => {
  const {ids,requests} = await previewPage();
  ids.use.click();
  await ids.preview60.click();
  assert.equal(ids.front["aria-pressed"], "true");
  assert.ok(ids.practice.hidden && ids.sampleName.hidden && ids.preview60.disabled);
  await uploadViews(ids, ["front","right"]);
  await ids.preview60.onclick();
  await uploadViews(ids, ["left"]);
  assert.equal(ids.preview60.disabled, false);
  ids.one.click();
  assert.equal(ids.run.disabled, false);
  await ids.preview60.click();
  assert.ok(ids.preview60.disabled && ids.run.disabled);
  assert.equal(ids.left["aria-pressed"], "true");
  assert.equal(requests.length, 0);
  const reload = await previewPage();
  assert.ok(reload.ids.run.disabled && reload.ids.slots.hidden);
  await reload.ids.preview60.click();
  assert.ok(reload.ids.preview60.disabled && reload.ids.run.disabled);
  assert.equal(reload.requests.length, 0);
});

test("three-photo result inspection sends all three and refuses a single-photo response", async () => {
  const {ids, state, requests} = await previewPage();
  ids.three.click();
  await uploadViews(ids);
  state.result.mode = "three";
  state.result.face = {angles:[0,-22,22]};
  state.result.temples = {"1":{details:["RD","LD"]}};
  await ids.run.click();
  ids.inspectTemples.click();
  state.preview.mode = "single";
  await ids.deep60.click();
  assert.match(ids.angleStatus.textContent, /verify/);
  state.preview.mode = "three";
  await ids.deep60.click();
  assert.equal(ids.templePhotos.children[1].children[1].src, "data:image/jpeg;base64,R");
  assert.equal(requests.length, 3);
  for (const [url, body] of requests.slice(1)) {
    assert.equal(url, "/api/profile-turn?ids=1&target=60");
    assert.deepEqual([...body.keys()], ["front", "left", "right"]);
  }
});

test("three-photo previews retake only the requested slot and refresh after a side changes", async () => {
  const {ids, state, requests} = await previewPage();
  ids.three.click();
  for (const slot of ["front","left","right"]) {
    assert.ok(ids.preview60.disabled);
    ids[slot].click();
    ids.photo.files = [new File([slot],slot+".jpg",{type:"image/jpeg"})];
    await ids.photo.onchange();
  }
  state.preview.mode = "three";
  const success = state.profileTurn;
  state.profileTurn = () => Response.json({code:"align_front",slot:"front",detail:"Face the camera."},{status:400});
  await ids.preview60.click();
  assert.ok(ids.recovery.open && !ids.controls.disabled && !ids.templeDialog.open);
  assert.equal(ids.front["aria-pressed"], "true");
  ids.retry.click();
  state.profileTurn = success;
  ids.photo.files = [new File(["new"],"new.jpg",{type:"image/jpeg"})];
  await ids.photo.onchange();
  await ids.preview60.click();
  assert.deepEqual([...requests[1][1].values()].map(f => f.name), ["new.jpg","left.jpg","right.jpg"]);
  ids.closeTemple.click();
  ids.left.click();
  ids.photo.files = [new File(["other"],"other.jpg",{type:"image/jpeg"})];
  await ids.photo.onchange();
  await ids.preview60.click();
  assert.equal(requests[2][1].get("left").name, "other.jpg");
  assert.ok(requests.every(([path]) => path === "/api/profile-turn?ids=1&target=60&complete=1"));
});

test("direct preview rejects mismatched results and labels partial turns without a silent fallback", async () => {
  const {ids, state, requests} = await previewPage();
  ids.three.click();
  await uploadViews(ids);
  state.preview.views[0] = {image:null,warning:"Hidden hinge"};
  await ids.preview60.click();
  assert.match(ids.status.textContent,/verify/);
  assert.ok(!ids.templeDialog.open && !ids.controls.disabled);
  state.preview.complete = false;
  await ids.preview60.click();
  assert.match(ids.templePhotos.firstChild.textContent,/right unavailable.*Hidden hinge/);
  assert.equal(ids.templePhotos.children.filter(el => el.tag === "figure").length, 2);
  assert.equal(requests.length, 2);
  assert.ok(requests.every(([url, body]) => url.endsWith("&complete=1") && body instanceof FormData));
});

test("profile selection runs only the chosen frames, independently of the private session menu", async () => {
  const names = [...html.matchAll(/\bid="([^"]+)"/g)].map(match => match[1]);
  assert.equal(new Set(names).size, names.length);
  const {ids, state, requests} = await page();
  ids.use.click();
  ids.renderProfile.value = "economy";
  state.result.profile = "economy";
  state.result.loaded_per_delivered_paise = 5.512;
  await ids.run.click();
  assert.equal(requests[0][0], "/api/try?ids=1&profile=economy&sample=0");
  assert.match(ids.trace.children[0].textContent, /Economy.*5\.51 paise/);
});

test("upload survives a catalogue retry, an unreadable file and a cancelled file picker", async () => {
  let fail = true;
  const {ids, state, requests} = await page(() => {
    if (fail) throw new Error("offline");
    return Response.json({frames:[{pid:"1"}],picks:["1"],samples:[]});
  });
  assert.equal(ids.controls.disabled, false);
  const first = new File(["synthetic"], "photo.png", {type:"image/png"});
  ids.photo.files = [first];
  await ids.photo.onchange();
  assert.ok(ids.run.disabled);
  fail = false;
  ids.grid.children[0].click();
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(ids.run.disabled, false);
  state.Image.prototype.decode = async () => { throw Error(); };
  ids.photo.files = [new File(["invalid"], "bad.png", {type:"image/png"})];
  await ids.photo.onchange();
  assert.match(ids.photoError.textContent, /Could not open/);
  ids.photo.files = [];
  await ids.photo.onchange();
  await ids.run.click();
  assert.equal(requests[0][1], first);
});

test("drop and paste respect the active photo slot and preserve it on a multiple drop", async () => {
  const {ids,requests,state} = await page();
  const photo = new File(["synthetic"], "image.png", {type:"image/png"});
  const drop = files => ids.photoArea.ondrop({dataTransfer:{files},preventDefault() {}});
  await drop([photo]);
  await drop([photo,photo]);
  assert.match(ids.photoError.textContent,/one photo/);
  const copy = new File(["new"], "copied.png", {type:"image/png"});
  state.document.paste({clipboardData:{files:[copy]},preventDefault() {}});
  await new Promise(resolve => setImmediate(resolve));
  await ids.run.click();
  assert.equal(requests[0][1],copy);
});

test("camera denial offers the native picker, and a successful shot stops the stream", async () => {
  const {ids, state, requests} = await page();
  state.navigator.mediaDevices = {async getUserMedia() { throw {name:"NotAllowedError"}; }};
  await ids.camera.click();
  assert.equal(ids.live.open, false);
  assert.equal(ids.fallback.hidden, false);
  ids.devicePhoto.files = [new File(["fallback"], "phone.jpg", {type:"image/jpeg"})];
  await ids.devicePhoto.onchange();
  assert.equal(ids.run.disabled, false);
  let stopped = 0;
  const track = {stop() { stopped++; }};
  state.navigator.mediaDevices.getUserMedia = async () => ({
    getTracks:() => [track], getVideoTracks:() => [track]
  });
  Object.assign(ids.feed, {play:async () => {}, videoWidth:640, videoHeight:480, readyState:4});
  await ids.camera.click();
  assert.equal(ids.capture.disabled, false);
  ids.capture.click();
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(stopped, 1);
  assert.equal(ids.live.open, false);
  assert.equal(ids.feed.srcObject, null);
  await ids.run.click();
  assert.equal(requests[0][1].name, "front.jpg");
});

test("a 2×2 placeholder never enables capture before a 640×480 frame arrives", async () => {
  const {ids,state} = await page();
  const track = {stop() {}};
  state.navigator.mediaDevices = {async getUserMedia() {
    return {getTracks:() => [track], getVideoTracks:() => [track]};
  }};
  Object.assign(ids.feed,{play:async () => {},videoWidth:2,videoHeight:2,readyState:4});
  const pending = ids.camera.click();
  await new Promise(resolve => setImmediate(resolve));
  assert.ok(ids.live.open && ids.capture.disabled);
  Object.assign(ids.feed, {videoWidth:640,videoHeight:480});
  await pending;
  assert.equal(ids.capture.disabled,false);
  ids.capture.click();
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(ids.preview.hidden,false);
  assert.equal(ids.feed.srcObject,null);
});

test("cancelling before permission arrives releases the late camera stream", async () => {
  const {ids, state} = await page();
  let grant, stopped = 0;
  state.navigator.mediaDevices = {getUserMedia:() => new Promise(resolve => { grant = resolve; })};
  const opening = ids.camera.click();
  ids.live.querySelector("button").click();
  grant({getTracks:() => [{stop() { stopped++; }}]});
  await opening;
  assert.equal(stopped, 1);
  assert.equal(ids.live.open, false);
  assert.equal(ids.feed.srcObject, null);
  assert.ok(ids.run.disabled);
});

test("a front retake preserves both turns and rejects invalid replacements", async () => {
  const {ids, requests, state} = await page();
  const upload = file => { ids.photo.files = [file]; return ids.photo.onchange(); };
  const photo = name => new File(["synthetic"], name + ".jpg", {type:"image/jpeg"});
  ids.three.click();
  for (const name of ["front", "left", "right"]) {
    ids[name].click();
    await upload(photo(name));
  }
  ids.front.click();
  ids.remove.click();
  assert.ok(ids.run.disabled);
  await upload(photo("new"));
  await upload({size:15_000_001});
  assert.match(ids.photoError.textContent, /15 MB/);
  assert.equal(ids.run.disabled, false);
  state.result.retake = {slot:"right",code:"wrong_side"};
  state.result.results = [];
  await ids.run.click();
  const body = requests[0][1];
  assert.deepEqual([...body.values()].map(f => f.name), ["new.jpg","left.jpg","right.jpg"]);
  assert.equal(ids.right["aria-pressed"], "true");
  assert.ok(ids.recovery.open);
});

test("dismissing pending review cannot add a frame to the cart", async () => {
  const {ids, state, requests} = await page();
  ids.use.click();
  state.result.results[0].evidence.cart_review = "Check the views";
  await ids.run.click();
  assert.match(requests[0][0], /sample=0/);
  await ids.cart.click();
  let finish;
  state.action = () => new Promise(resolve => { finish = resolve; });
  const pending = ids.approve.click();
  ids.review.close();
  ids.cart.click();
  finish(Response.json({cart:[]}));
  await pending;
  assert.deepEqual(requests.slice(1).map(([,body]) => JSON.parse(body).action), ["review"]);
  assert.equal(ids.review.open, false);
  assert.equal(ids.cart.disabled, false);
});

test("approved review updates an open cart and a late size response cannot empty it", async () => {
  const {ids, state, requests} = await page();
  ids.use.click();
  ids.search.value = "# 2";
  ids.search.oninput();
  assert.equal(ids.grid.children.length, 1);
  ids.grid.children[0].click();
  state.result.results[0].evidence = {cart_review:"Confirm the views",eligible_actions:["review","size"]};
  state.result.results[0].fit = {source:"catalog",width_mm:138,band:"Medium"};
  await ids.run.click();
  assert.match(requests[0][0], /ids=1,2/);
  let finishSize, finishCart;
  state.action = ({action}) => {
    if (action === "size") return new Promise(resolve => { finishSize = resolve; });
    if (action === "cart") return new Promise(resolve => { finishCart = resolve; });
    return Response.json({cart:[]});
  };
  const pending = ids.size.click();
  await ids.cart.click();
  assert.ok(ids.review.open);
  await ids.approve.click();
  ids.basket.click();
  finishCart(Response.json({cart:["1"]}));
  await new Promise(resolve => setImmediate(resolve));
  finishSize(Response.json({cart:[]}));
  await pending;
  assert.deepEqual(requests.slice(1).map(([,body]) => JSON.parse(body).action), ["size","review","cart"]);
  assert.equal(ids.basketCount.textContent, 1);
  assert.equal(ids.drawerBody.firstChild.tag, "ul");
});

test("download uses the consented frame and view even if another frame is selected", async () => {
  const {ids, requests, downloads, state} = await page();
  ids.use.click();
  ids.all.click();
  await ids.run.click();
  ids.save.click();
  ids.choice.selectedIndex = 2;
  let finish;
  state.action = () => new Promise(resolve => { finish = resolve; });
  const pending = ids.download.click();
  ids.switcher.children[1].click();
  finish(Response.json({cart:[]}));
  await pending;
  assert.deepEqual(JSON.parse(requests[1][1]), {session:"session",pid:"1",action:"download",consent:true});
  assert.deepEqual(downloads, [["1-left.jpg","data:image/jpeg;base64,1C"]]);
});

test("every named button has a handler and both photo inputs are wired", async () => {
  const {ids} = await page();
  for (const el of Object.values(ids)) {
    if (el.tag === "button") assert.equal(typeof el.onclick, "function", el.id);
    if (el.tag === "dialog") assert.equal(typeof el.querySelector("button").onclick, "function", el.id);
  }
  for (const name of ["photo","devicePhoto"]) assert.equal(typeof ids[name].onchange, "function");
  assert.equal(ids.startHelp.hidden, true);
  assert.equal(ids.controls.disabled, false);
});

test("header drawers close with the close button or backdrop, and both search routes focus the picker", async () => {
  const {ids, state} = await page();
  for (const [id,title] of [["menu","Shop Lenskart"], ["profile","Private session"], ["basket","Demo cart"]]) {
    ids[id].click();
    assert.ok(ids.drawer.open);
    assert.equal(ids.drawerTitle.textContent, title);
    if (id === "menu") assert.equal(ids.drawerBody.firstChild.tag, "nav");
    ids.drawer.querySelector("button").click();
    assert.equal(ids.drawer.open, false);
  }
  ids.shortlist.click();
  assert.equal(ids.drawerBody.firstChild.children.length, 1);
  ids.drawerBody.children.at(-1).click();
  assert.equal(ids.drawer.open, false);
  assert.equal(state.document.activeElement, ids.search);
  ids.profile.click();
  ids.drawer.onclick({target:ids.drawer,clientX:-5,clientY:75});
  assert.equal(ids.drawer.open, false);
  ids.use.click();
  await ids.run.click();
  ids.find.click();
  assert.equal(ids.results.hidden, true);
  assert.equal(state.scrolledTo, ids.picker);
  assert.equal(state.document.activeElement, ids.search);
  assert.equal(ids.run.disabled, false);
});

test("frame search, clear, ten-pick cap and deselection stay in sync", async () => {
  const {ids} = await page(() => Response.json({
    frames:Array.from({length:11}, (_,i) => ({pid:String(i+1)})), picks:["3"], samples:[{id:"0",label:"Sample"}]
  }));
  ids.use.click();
  assert.equal(ids.grid.firstChild.dataset.pid, "3");
  ids.clear.click();
  assert.ok(ids.run.disabled && ids.savedCount.hidden);
  ids.search.value = "not a PID";
  ids.search.oninput();
  assert.match(ids.grid.firstChild.textContent, /No frames/);
  ids.all.click();
  assert.equal(ids.search.value, "");
  assert.equal(ids.grid.children.length, 11);
  ids.grid.children[10].click();
  assert.match(ids.status.textContent, /limit is 10/);
  assert.equal(ids.grid.children[10]["aria-pressed"], "false");
  ids.grid.firstChild.click();
  assert.equal(ids.savedCount.textContent, 9);
  ids.grid.children[10].click();
  assert.equal(ids.grid.children[10]["aria-pressed"], "true");
  assert.equal(ids.savedCount.textContent, 10);
});

test("switching capture mode clears practice input and side uploads, and retake resets the front", async () => {
  const {ids,requests} = await page();
  ids.use.click();
  assert.equal(ids.sampleName.hidden, false);
  ids.three.click();
  assert.ok(ids.run.disabled && ids.practice.hidden && ids.sampleName.hidden);
  for (const name of ["front","left","right"]) {
    ids[name].click();
    ids.photo.files = [new File(["synthetic"], name+".jpg", {type:"image/jpeg"})];
    await ids.photo.onchange();
  }
  ids.one.click();
  ids.three.click();
  assert.ok(ids.run.disabled);
  assert.match(ids.status.textContent, /left/);
  ids.one.click();
  await ids.run.click();
  assert.equal(requests[0][0], "/api/try?ids=1&profile=standard");
  assert.equal(requests[0][1].name, "front.jpg");
  ids.retake.click();
  assert.ok(ids.results.hidden && ids.run.disabled && ids.preview.hidden && ids.remove.hidden);
  assert.equal(ids.portraits.children.length, 0);
  assert.equal(ids.switcher.children.length, 0);
});

test("file validation rejects empty, unsupported, undersized and oversized photos", async () => {
  const {ids,state} = await page();
  const upload = file => { ids.photo.files = [file]; return ids.photo.onchange(); };
  await upload(new File([], "empty.jpg"));
  assert.match(ids.photoError.textContent,/nonempty/);
  await upload(new File(["test"], "bad.txt", {type:"text/plain"}));
  assert.match(ids.photoError.textContent,/JPG/);
  for (const [w,h] of [[127,1024], [6000,5000]]) {
    state.Image = class {naturalWidth = w; naturalHeight = h; async decode() {}};
    await upload(new File(["test"], "large.png",{type:"image/png"}));
    assert.match(ids.photoError.textContent, /24 megapixels/);
    assert.equal(ids.controls.disabled, false);
    assert.ok(ids.run.disabled);
  }
});

test("paste ignores text, search, dialogs, results and a busy photo form", async () => {
  const {ids,state} = await page();
  const photo = new File(["test"], "pasted.png", {type:"image/png"});
  const paste = (target, files = [photo]) => state.document.paste({target,clipboardData:{files},preventDefault() {}});
  paste(ids.search);
  paste(ids.setup, []);
  ids.profile.click();
  paste(ids.setup);
  ids.drawer.close();
  ids.controls.disabled = true;
  paste(ids.setup);
  ids.controls.disabled = false;
  ids.setup.hidden = true;
  paste(ids.setup);
  await new Promise(resolve => setImmediate(resolve));
  assert.ok(ids.preview.hidden && ids.run.disabled);
});

test("camera unavailable, interrupted and backgrounded leave the page reusable", async () => {
  const {ids,state} = await page();
  await ids.camera.click();
  assert.equal(ids.fallback.hidden, false);
  let stopped = 0;
  const track = {stop() { stopped++; }};
  state.navigator.mediaDevices = {async getUserMedia() {return {getTracks:() => [track],getVideoTracks:() => [track]};}};
  Object.assign(ids.feed, {play:async () => {},videoWidth:640,videoHeight:480,readyState:4});
  for (const release of [() => track.onended(), () => {
    state.document.hidden = true;
    state.document.visibilitychange();
    state.document.hidden = false;
  }, () => state.window.pagehide()]) {
    await ids.camera.click();
    assert.ok(ids.live.open);
    release();
    assert.equal(ids.live.open, false);
    assert.equal(ids.feed.srcObject, null);
  }
  assert.equal(stopped, 3);
  assert.equal(ids.controls.disabled, false);
});

test("HTTP recovery prompts, retry and busy failures release the form", async () => {
  const {ids,state} = await page();
  ids.use.click();
  state.tryOn = () => Response.json({detail:"Move closer",slot:"front",code:"too_far"},{status:400});
  await ids.run.click();
  assert.ok(ids.recovery.open);
  assert.match(ids.advice.textContent,/Move closer/);
  ids.retry.click();
  assert.equal(ids.recovery.open, false);
  assert.equal(state.document.activeElement, ids.camera);
  state.tryOn = () => Response.json({detail:"Studio busy"},{status:503});
  await ids.run.click();
  assert.match(ids.status.textContent,/Studio busy/);
  assert.equal(ids.controls.disabled, false);
  assert.equal(ids.controls["aria-busy"], undefined);
  assert.equal(ids.run.disabled, false);
});

test("portrait zoom, keyboard magnification, consent cancellation and failed frames", async () => {
  const {ids,state,requests,downloads} = await page();
  ids.use.click();
  ids.all.click();
  state.result.results[0] = {pid:"1",passed:false,reason:"Blocked"};
  await ids.run.click();
  assert.equal(ids.current.textContent, "Frame #2");
  assert.ok(ids.size.hidden);
  ids.portraits.children[1].click();
  assert.ok(ids.zoom.open);
  assert.equal(ids.large.src, "data:image/jpeg;base64,2B");
  ids.magnify.click();
  assert.equal(ids.magnify.className, "enlarged");
  assert.equal(ids.magnify.scrollLeft, 100);
  ids.magnify.click();
  assert.equal(ids.magnify.className, "");
  ids.zoom.querySelector("button").click();
  ids.save.click();
  assert.equal(ids.choice.selectedIndex, 1);
  ids.consent.querySelector("button").click();
  assert.equal(requests.length, 1);
  assert.equal(downloads.length, 0);
  ids.switcher.firstChild.click();
  assert.ok(ids.accepted.hidden);
  assert.equal(ids.portraits.children.length, 0);
  assert.equal(ids.reason.textContent, "Blocked");
});

test("diagnostics refresh recovers from denied access and presents live counts", async () => {
  const {ids,state} = await page();
  state.health = () => Response.json({detail:"Local only"}, {status:403});
  ids.diagnostics.open = true;
  ids.diagnostics.ontoggle();
  await new Promise(resolve => setImmediate(resolve));
  assert.ok(ids.healthData.hidden);
  assert.match(ids.healthStatus.textContent, /host device/);
  state.health = () => Response.json({
    requests:2, completed_sets:1, rejected_sets:1, allowed_actions:1, denied_actions:0,
    retakes:{too_far:1}, recent:[{mode:"three",requested:1,passed:0,seconds:1,reason:"too_far"}]
  });
  await ids.refreshHealth.click();
  assert.equal(ids.healthData.hidden,false);
  assert.equal(ids.requests.textContent,2);
  assert.match(ids.retakeCounts.textContent,/too far/);
  assert.equal(ids.recentRuns.children.length,1);
});

test("changing frames keeps the photo but discards late actions from the previous session", async () => {
  const {ids,state,downloads} = await page();
  ids.use.click();
  await ids.run.click();
  const releases = [];
  state.action = () => new Promise(resolve => releases.push(resolve));
  const add = ids.cart.click();
  ids.save.click();
  const save = ids.download.click();
  ids.edit.click();
  assert.equal(ids.run.disabled, false);
  assert.equal(state.document.activeElement, ids.search);
  ids.all.click();
  state.result.session = "another";
  await ids.run.click();
  for (const finish of releases) finish(Response.json({cart:["1"]}));
  await Promise.all([add,save]);
  assert.ok(ids.basketCount.hidden);
  assert.equal(downloads.length, 0);
  assert.equal(ids.feedback.textContent, "");
  assert.equal(ids.cart.disabled, false);
  assert.equal(ids.download.disabled, false);
});

test("review rejection and expired consent never authorize a cart or a download", async () => {
  const {ids,state,requests,downloads} = await page();
  ids.use.click();
  state.result.results[0].evidence.cart_review = "Check the views";
  await ids.run.click();
  state.action = () => Response.json({detail:"Expired session"},{status:403});
  await ids.cart.click();
  await ids.approve.click();
  assert.equal(ids.review.open, false);
  assert.equal(ids.reviewPhotos.children.length, 0);
  assert.match(ids.feedback.textContent, /Expired/);
  await ids.cart.click();
  assert.equal(ids.review.open, true);
  ids.review.querySelector("button").click();
  ids.save.click();
  await ids.download.click();
  assert.equal(downloads.length, 0);
  assert.deepEqual(requests.slice(1).map(([,body]) => JSON.parse(body).action), ["review","download"]);
});

test("the active side receives a drop and ignores a concurrent paste during decode", async () => {
  const {ids,state,requests} = await page();
  ids.three.click();
  for (const name of ["front","right"]) {
    ids[name].click();
    ids.photo.files = [new File(["test"], name+".png",{type:"image/png"})];
    await ids.photo.onchange();
  }
  ids.left.click();
  let finish;
  state.Image.prototype.decode = () => new Promise(resolve => { finish = resolve; });
  const file = new File(["test"], "side.png",{type:"image/png"});
  const dropped = ids.photoArea.ondrop({dataTransfer:{files:[file]},preventDefault() {}});
  assert.equal(ids.controls.disabled, true);
  state.document.paste({clipboardData:{files:[new File(["test"], "other.png")]},preventDefault() {}});
  finish();
  await dropped;
  assert.equal(ids.controls.disabled, false);
  await ids.run.click();
  assert.equal(requests[0][1].get("left").name,"side.png");
});

test("system picker loads one local file and cancelling a replacement keeps it selected", async () => {
  const original = new File(["test"], "picked.jpg", {type:"image/jpeg"});
  let openings = 0;
  const {ids,requests} = await page(undefined, {async showOpenFilePicker() {
    if (++openings === 2) throw new DOMException("Cancelled", "AbortError");
    return [{getFile:async () => original}];
  }});
  await ids.browseSystem.click();
  await ids.browseSystem.click();
  assert.equal(openings, 2);
  assert.equal(ids.run.disabled, false);
  assert.equal(ids.controls.disabled, false);
  await ids.run.click();
  assert.equal(requests[0][1],original);
});

test("an unsupported system picker preserves an existing photo", async () => {
  const {ids,requests} = await page();
  const original = new File(["test"], "existing.jpg", {type:"image/jpeg"});
  ids.photo.files = [original];
  await ids.photo.onchange();
  await ids.browseSystem.click();
  assert.equal(ids.controls.disabled, false);
  await ids.run.click();
  assert.equal(requests[0][1],original);
});

test("a stalled decode times out, releases the header and keeps the original photo", async () => {
  const {ids,state,requests} = await page();
  const original = new File(["test"], "original.png", {type:"image/png"});
  ids.photo.files = [original];
  await ids.photo.onchange();
  let expire;
  state.setTimeout = callback => { expire = callback; };
  state.Image.prototype.decode = () => new Promise(() => {});
  ids.photo.files = [new File(["test"], "stalled.png", {type:"image/png"})];
  const pending = ids.photo.onchange();
  const busy = ids.controls.disabled && ids.find.disabled && ids.shortlist.disabled;
  expire();
  await pending;
  assert.ok(busy);
  assert.ok(ids.photoError.textContent);
  assert.equal(ids.controls.disabled || ids.find.disabled || ids.shortlist.disabled, false);
  await ids.run.click();
  assert.equal(requests[0][1], original);
});

test("a stalled submission is aborted and the user can retry", async () => {
  const {ids,state} = await page();
  ids.use.click();
  const fetch = state.fetch;
  let expire;
  state.setTimeout = callback => { expire = callback; };
  state.fetch = (path,{signal}) => new Promise((resolve,reject) => {
    signal.addEventListener("abort", () => reject(signal.reason));
  });
  const pending = ids.run.click();
  const busy = ids.controls.disabled && ids.find.disabled && ids.shortlist.disabled;
  expire();
  await pending;
  assert.ok(busy);
  assert.equal(ids.controls.disabled || ids.find.disabled || ids.shortlist.disabled || ids.run.disabled, false);
  state.fetch = fetch;
  await ids.run.click();
  assert.equal(ids.results.hidden, false);
});
