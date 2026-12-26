// Exercise the static preview without a camera, network, model or personal photos.
import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import test from "node:test";
import vm from "node:vm";
import * as frames from "../hosted/frames.mjs";

const source=readFileSync(new URL("../hosted/preview.mjs",import.meta.url),"utf8")
  .replace(/import\s*\{[^}]+\}\s*from\s*["']\.\/frames\.mjs["'];/,"")
  .replace('import("./vision_bundle.mjs")',"vision");

function mesh() {
  const points=Array.from({length:478},()=>({x:.5,y:.45,z:0}));
  for (const [i,x] of [[234,.2],[454,.8],[468,.36],[473,.64],[127,.2],[356,.8]]) points[i].x=x;
  return points;
}

function preview(storage) {
  class Element {
    children=[];
    classList={toggle:(name,value)=>{ this[name]=value; }};
    append(...items) { this.children.push(...items); }
    replaceChildren(...items) { this.children=items; }
    click() { this.onclick(); }
    focus() { this.focused=true; }
    setAttribute(name,value) { this[name]=value; }
    getContext() { return {
      drawImage:source=>{ this.image=source.image; },
      getImageData:()=>({data:[this.image]})
    }; }
    getBoundingClientRect() { return {top:0}; }
    showModal() { this.open=true; }
    close() { this.open=false; }
    async play() {}
  }
  const elements=new Map();
  const get=name=>{
    if (!elements.has(name)) elements.set(name,new Element());
    return elements.get(name);
  };
  const slots=[new Element(),new Element(),new Element()];
  const camera={};
  const page={localStorage:storage,addEventListener(name,callback) { this[name]=callback; }};
  const model={
    faces:[mesh()],loads:0,closes:0,
    detect() { return {faceLandmarks:this.faces}; },
    close() { this.closes++; }
  };
  const state={
    ...frames, drawFrame(canvas,design) { canvas.design=design.name; },
    document:{querySelector:get,querySelectorAll:()=>slots,createElement:()=>new Element(),
      addEventListener(name,callback) { this[name]=callback; }},
    window:page,navigator:{mediaDevices:camera},setTimeout,clearTimeout,console:{error(){}},
    vision:{
      FilesetResolver:{forVisionTasks:async()=>({})},
      FaceLandmarker:{createFromOptions:async()=>{ model.loads++; return model; }}
    },
    createImageBitmap:async file=>({width:640,height:480,image:file.image,close(){}})
  };
  vm.runInNewContext(source,state);
  function upload(image,options={}) {
    get("#photo").files=[{image,type:"image/jpeg",size:200,...options}];
    return get("#photo").onchange();
  }
  return {get,slots,model,page,camera,state,upload};
}

test("all ten thumbnails share one face detection per view and reset when removed",async()=>{
  const {get,slots,model,upload}=preview();
  let detections=0;
  model.detect=()=>{ detections++; return {faceLandmarks:model.faces}; };
  const buttons=get("#frames").children;
  assert.equal(buttons.length,10);
  await upload("front");
  for (const [i,button] of buttons.entries()) {
    assert.equal(button.children[0].image,"front");
    assert.equal(button.children[0].design,frames.designs[i].name);
    button.click();
    assert.equal(get("#result").design,frames.designs[i].name);
  }
  assert.equal(detections,1);
  slots[2].click();
  await upload("left");
  assert.ok(buttons.every(b=>b.children[0].image==="left"));
  slots[0].click();
  assert.ok(buttons.every(b=>b.children[0].image==="front"));
  get("#reset").click();
  assert.ok(buttons.every(b=>b.children[0].height===184));
  assert.equal(detections,2);
});

test("an identical photo in another slot cannot replace a valid side",async()=>{
  const {get,slots,upload}=preview();
  await upload("a");
  slots[1].click();
  await upload("b");
  await upload("a");
  assert.match(get("#status").textContent,/already in/);
  assert.equal(get("#result").image,"b");
  slots[2].click();
  await upload("b");
  assert.equal(get("#result").hidden,true);
  assert.match(get("#tripletLabel").textContent,/left/);
});

test("only a chosen design can persist and it can be forgotten without restoring photos",async()=>{
  const saved=new Map();
  const storage={getItem:k=>saved.get(k),setItem:(k,v)=>saved.set(k,v),removeItem:k=>saved.delete(k)};
  const first=preview(storage);
  await first.upload("private");
  first.get("#frames").children[2].click();
  assert.equal(saved.size,0);
  first.get("#remember").click();
  first.page.pagehide();
  assert.deepEqual([...saved.values()],[frames.designs[2].name]);
  const second=preview(storage);
  assert.equal(second.get("#sample").design,frames.designs[2].name);
  assert.equal(second.get("#result").hidden,true);
  second.get("#preference").children[1].click();
  assert.equal(saved.size,0);
  const blocked=preview();
  await blocked.upload("test");
  blocked.get("#remember").click();
  assert.match(blocked.get("#preference").textContent,/blocked/);
  assert.equal(blocked.get("#result").image,"test");
});

test("Beyond Lens keeps a remembered frame across the rename and respects Forget",()=>{
  const oldKey="uki.preferred-design.v1", newKey="beyond-lens.preferred-design.v1";
  const choice=frames.designs[3].name;
  const saved=new Map([[oldKey,choice]]);
  const storage={getItem:k=>saved.get(k),setItem:(k,v)=>saved.set(k,v),removeItem:k=>saved.delete(k)};
  const first=preview(storage);
  assert.equal(first.get("#sample").design,choice);
  assert.deepEqual([...saved],[[newKey,choice]]);
  saved.set(oldKey,frames.designs[1].name);
  const next=preview(storage);
  assert.equal(next.get("#sample").design,choice);
  next.get("#remember").click();
  assert.equal(saved.size,0);
  assert.equal(preview(storage).get("#sample").design,frames.designs[0].name);
});

test("a full storage quota does not lose the previous choice or block Forget",()=>{
  const oldKey="uki.preferred-design.v1", choice=frames.designs[2].name;
  const saved=new Map([[oldKey,choice]]);
  const page=preview({
    getItem:k=>saved.get(k),
    setItem(){ throw new Error("Quota exceeded"); },
    removeItem:k=>saved.delete(k)
  });
  assert.equal(page.get("#sample").design,choice);
  assert.equal(saved.get(oldKey),choice);
  page.get("#remember").click();
  assert.equal(saved.size,0);
});

test("saved JPEG names identify Beyond Lens, the frame and the selected view",async()=>{
  const {get,slots,state,upload}=preview();
  slots[1].click();
  await upload("right");
  const link={click(){ this.clicked=true; }};
  state.document.createElement=tag=>{ assert.equal(tag,"a"); return link; };
  get("#result").toDataURL=()=>"data:image/jpeg;base64,AA==";
  get("#save").click();
  assert.equal(link.download,"Beyond-Lens-"+frames.designs[0].name+"-right.jpg");
  assert.equal(link.clicked,true);
});

test("bad replacements keep the selected design and the last good photo for each angle",async()=>{
  const {get,slots,model,upload,state}=preview();
  await upload("front");
  get("#frames").children[1].onclick();
  slots[1].onclick();
  await upload("right");
  await upload("large",{size:15000001});
  assert.match(get("#status").textContent,/15 MB/);
  state.createImageBitmap=async()=>{ throw Error("decode"); };
  await upload("corrupt");
  assert.match(get("#status").textContent,/open this image/);
  assert.equal(get("#result").image,"right");
  assert.equal(get("#choose").disabled,false);
  slots[0].onclick();
  assert.equal(get("#result").image,"front");
  assert.equal(get("#result").design,frames.designs[1].name);
  get("#compare").onclick();
  assert.equal(get("#save").disabled,true);
  get("#reset").onclick();
  assert.equal(get("#result").hidden,true);
  assert.equal(model.loads,1);
  slots[1].onclick();
  assert.equal(get("#result").image,"right");
  assert.equal(get("#save").disabled,false);
});

test("invalid landmarks and detection failures cannot silently replace an accepted photo",async()=>{
  const {get,model,upload}=preview();
  await upload("accepted");
  const broken=mesh();
  broken[6].x=NaN;
  for (const faces of [[],[mesh(),mesh()],[broken],[[]]]) {
    model.faces=faces;
    await upload("bad");
    assert.equal(get("#status").error,true);
    assert.equal(get("#result").image,"accepted");
  }
  const detect=model.detect;
  model.detect=()=>{ throw Error("invalid state"); };
  await upload("failed");
  assert.equal(model.closes,1);
  assert.match(get("#status").textContent,/retry/);
  model.faces=[mesh()];
  model.detect=detect;
  await upload("retry");
  assert.equal(model.loads,2);
  assert.equal(get("#result").image,"retry");
  assert.equal(get("#status").error,false);
});

test("both 60 degree turns allow foreshortening while tiny frontal faces require a retake",async()=>{
  const {get,slots,model,upload}=preview();
  for (const side of [-1,1]) {
    slots[side===1?1:2].onclick();
    const points=mesh();
    points[468].x=.47;
    points[473].x=.53;
    points[234].x=.42;
    points[454].x=.58;
    model.faces=[points];
    await upload("small front");
    assert.equal(get("#status").error,true);
    points[454].z=side*.16*Math.sqrt(3);
    await upload("turned"+side);
    assert.equal(get("#result").image,"turned"+side);
    assert.equal(get("#status").error,false);
  }
});

test("the three-photo review uses the selected frame, reports actual turns and clears on exit",async()=>{
  const {get,model,upload,page}=preview();
  const add=get("#triplet"), strip=get("#strip");
  for(const [i,side] of ["front","right","left"].entries()) {
    add.click();
    assert.equal(get("#choose").focused,true);
    assert.match(get("#status").textContent,new RegExp(side));
    const points=mesh();
    points[454].z=.6*[0,-Math.sqrt(3),.5][i];
    model.faces=[points];
    await upload(side);
  }
  get("#frames").children[2].click();
  add.click();
  assert.equal(get("#review").open,true);
  assert.deepEqual(strip.children.map(f=>f.children[0].image),["front","right","left"]);
  assert.ok(strip.children.every(f=>f.children[0].design===frames.designs[2].name));
  assert.match(get("#angleNote").textContent,/Your left is short/);
  assert.doesNotMatch(get("#angleNote").textContent,/Your right/);
  get("#closeReview").click();
  get("#review").onclose();
  assert.equal(strip.children.length,0);
  add.click();
  page.pagehide();
  assert.equal(strip.children.length,0);
  assert.equal(get("#review").open,false);
  assert.match(get("#tripletLabel").textContent,/front/);
});

test("mirrored profile poses expose opposite temples at a consistent scale",()=>{
  const canvas={width:600,height:480};
  const turns=[-1,1].map(sign=>{
    const points=mesh();
    points[454].x=.65; points[234].x=.35;
    points[454].z=sign*.3*Math.sqrt(3);
    const fit=frames.placement(canvas,points,136);
    assert.ok(Math.abs(fit.yaw-60*sign)<1e-6);
    assert.ok(Math.abs(fit.compression-.5)<1e-6);
    assert.ok(sign>0 ? fit.ear[0]<120 : fit.ear[0]>480);
    return fit;
  });
  assert.equal(turns[0].scale,turns[1].scale);
  assert.equal(turns[0].skew,-turns[1].skew);
  assert.ok(Math.abs(turns[0].ear[0]+turns[1].ear[0]-canvas.width)<1e-6);
  const face=mesh();
  face[6].y+=.035;
  const fit=frames.placement(canvas,face,136);
  assert.equal(fit.y,face[468].y*canvas.height);
  assert.equal(fit.x,face[6].x*canvas.width);
});

test("a model that finishes loading after navigation cannot restore the old photo",async()=>{
  const {get,state,model,page,upload}=preview();
  const loading=Promise.withResolvers(), started=Promise.withResolvers();
  state.vision.FaceLandmarker.createFromOptions=()=>{ started.resolve(); return loading.promise; };
  const old=upload("private");
  await started.promise;
  page.pagehide();
  loading.resolve(model);
  await old;
  assert.equal(model.closes,1);
  assert.equal(get("#result").hidden,true);
  assert.equal(get("#choose").disabled,false);
});

test("history navigation clears all slots and ignores a late file decode",async()=>{
  const {get,slots,page,state,upload,model}=preview();
  for (const [i,slot] of slots.entries()) { slot.onclick(); await upload("private"+i); }
  const pending=Promise.withResolvers();
  state.createImageBitmap=()=>pending.promise;
  const old=upload("late");
  page.pagehide();
  assert.equal(model.closes,1);
  let closed=false;
  pending.resolve({width:640,height:480,close(){ closed=true; }});
  await old;
  assert.equal(closed,true);
  for (const slot of slots) {
    slot.onclick();
    assert.equal(slot.added,false);
    assert.equal(get("#result").hidden,true);
    assert.equal(get("#result").width,1);
  }
});

test("denial, disconnection and late camera permission leave no live tracks",async()=>{
  const {get,camera,state}=preview();
  const start=get("#camera").onclick;
  camera.getUserMedia=async()=>{ throw {name:"NotAllowedError"}; };
  await start();
  assert.match(get("#status").textContent,/Allow camera/);
  assert.equal(get("dialog").open,false);
  let stops=0;
  const stream=new EventTarget();
  stream.getTracks=()=>[{stop(){ stops++; }}];
  Object.assign(get("video"),{videoWidth:640,videoHeight:480,readyState:4});
  camera.getUserMedia=async()=>stream;
  await start();
  assert.equal(get("#snap").disabled,false);
  stream.dispatchEvent(new Event("inactive"));
  assert.equal(get("#snap").disabled,true);
  assert.match(get("#status").textContent,/disconnected/);
  assert.equal(get("dialog").open,false);
  const opening=start();
  get("#cancel").onclick();
  await opening;
  assert.equal(stops,2);
  assert.equal(get("video").srcObject,null);
  await start();
  state.document.hidden=true;
  state.document.visibilitychange();
  assert.equal(stops,3);
  assert.equal(get("dialog").open,false);
  assert.equal(get("video").srcObject,null);
});
