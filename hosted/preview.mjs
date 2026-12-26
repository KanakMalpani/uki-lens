import { designs, drawFrame, placement } from "./frames.mjs";

const get = selector => document.querySelector(selector);
const slots = [...document.querySelectorAll(".slots button")];
const result=get("#result"), sample=get("#sample"), photo=get("#photo");
const dialog=get("dialog"), video=get("video");
const photos=[null,null,null];
const review=get("#review"), strip=get("#strip");
const labels=["Front","Your right","Your left"];
const help=[
  "Face the camera with both eyes visible.",
  "Turn to your right. Aim for 55–65° and keep your ear in view.",
  "Turn to your left. Aim for 55–65° and keep your ear in view."
];
let slot=0, selected=0, comparing=false, model, requestId=0, session=0;
const preferenceKey="beyond-lens.preferred-design.v1";
const legacyPreferenceKey="uki.preferred-design.v1";
let preferred=-1, galleryPhoto;
try {
  const storage=window.localStorage;
  const saved=storage.getItem(preferenceKey);
  const legacy=storage.getItem(legacyPreferenceKey);
  preferred=designs.findIndex(d=>d.name===(saved ?? legacy));
  if (preferred>=0) selected=preferred;
  // Migrate only a recognised design name. A failed write leaves the old choice intact.
  if (legacy!=null) {
    if (saved==null && preferred>=0) storage.setItem(preferenceKey,designs[preferred].name);
    storage.removeItem(legacyPreferenceKey);
  }
} catch { /* Storage is optional in private browsing. */ }

function showPreference() {
  const note=get("#preference");
  note.replaceChildren();
  if (preferred>=0) {
    const forget=document.createElement("button");
    forget.id="forget";
    forget.textContent="Forget";
    forget.onclick=()=>remember(-1);
    note.append(designs[preferred].name+" is remembered on this device. ",forget);
  }
  get("#remember").setAttribute("aria-pressed",String(preferred===selected));
  get("#remember").textContent=preferred===selected?"Forget frame":"Remember frame";
}
function remember(index) {
  try {
    if (index<0) window.localStorage.removeItem(preferenceKey);
    else window.localStorage.setItem(preferenceKey,designs[index].name);
    window.localStorage.removeItem(legacyPreferenceKey);
    preferred=index;
    showPreference();
  } catch {
    get("#preference").textContent="Your browser blocked this setting. You can still try on frames.";
  }
}
get("#remember").onclick=()=>remember(preferred===selected?-1:selected);

// One landmark pass per photo. Crop a single square for the comparison grid,
// then project each design in that crop's coordinate system, including depth.
function gallery(current) {
  if (current===galleryPhoto) return;
  let crop,mesh;
  if (current) {
    const {canvas,points}=current, {width:w,height:h}=canvas;
    const {scale,x,y}=placement(canvas,points,136);
    const side=Math.min(w,h,scale*550);
    const left=Math.max(0,Math.min(w-side,x-side*.5));
    const top=Math.max(0,Math.min(h-side,y-side*.42));
    crop=document.createElement("canvas");
    crop.width=crop.height=400;
    crop.getContext("2d").drawImage(canvas,left,top,side,side,0,0,400,400);
    mesh=points.map(p=>({x:(p.x*w-left)/side,y:(p.y*h-top)/side,z:p.z*w/side}));
  }
  [...get("#frames").children].forEach((button,i)=>{
    const thumb=button.children[0];
    thumb.width=crop?400:440;
    thumb.height=crop?400:184;
    if (crop) thumb.getContext("2d").drawImage(crop,0,0);
    drawFrame(thumb,designs[i],mesh);
    button.setAttribute("aria-label",[designs[i].name,designs[i].shape,designs[i].finish,
      current?labels[slot]:"frame only"].join(", "));
  });
  galleryPhoto=current;
}

function photoSample(canvas) {
  // Keep this small pixel sample in the same transient slot as its source.
  const probe=document.createElement("canvas");
  probe.width=probe.height=32;
  const ctx=probe.getContext("2d");
  ctx.drawImage(canvas,0,0,32,32);
  return ctx.getImageData(0,0,32,32).data;
}

function message(text="JPEG, PNG or WebP · Up to 15 MB", error=false) {
  get("#status").textContent=text;
  get("#status").classList.toggle("error",error);
}

function paint() {
  const design=designs[selected], current=photos[slot];
  gallery(current);
  get("#selection").hidden=!current;
  get("#activeDesign").textContent=design.name+" · "+design.finish;
  get("#activeView").textContent=labels[slot]+" · "+design.mm+" mm design width · Fit estimated";
  showPreference();
  slots.forEach((item,i)=>{
    item.setAttribute("aria-pressed",String(i===slot));
    item.classList.toggle("added", Boolean(photos[i]));
  });
  [...get("#frames").children].forEach((item,i)=>item.setAttribute("aria-pressed",String(i===selected)));
  sample.hidden=!!current;
  result.hidden=!current;
  get(".art").classList.toggle("live",!!current);
  get(".actions").hidden=!current;
  get("#hint").textContent=help[slot];
  get("#choose span").textContent=current?"Replace photo":"Upload photo";
  get("#compare").textContent=comparing?"Show frame":"View original";
  get("#compare").setAttribute("aria-pressed",String(comparing));
  const missing=photos.findIndex(item=>!item);
  get("#tripletLabel").textContent=missing<0?"Compare all three photos":
    ["Add a front photo","Add your right photo","Add your left photo"][missing];
  if (current) {
    const {yaw}=placement(current.canvas,current.points,design.mm);
    get("#hint").textContent="Estimated turn "+Math.abs(yaw).toFixed(1)+"° · "+
      (slot===0 ? (Math.abs(yaw)>15?"Look straight ahead for the front.":"Front view") :
      (slot===1?-yaw:yaw)<0 ? "Check the direction of this side." :
      Math.abs(yaw)<55 ? "Turn further for a 60° view." :
      Math.abs(yaw)>65 ? "Turn back slightly for a 60° view." : "Within the 55–65° range");
  }
  if (!current) {
    result.width=result.height=1;
    get("#count").textContent="Design "+String(selected+1).padStart(2,"0")+" / 10";
    get("#design").textContent=design.shape;
    get("#name").textContent=design.name;
    get("#finish").textContent=design.finish;
    drawFrame(sample,design);
    return;
  }
  result.width=current.canvas.width;
  result.height=current.canvas.height;
  result.getContext("2d").drawImage(current.canvas,0,0);
  if (!comparing) drawFrame(result,design,current.points);
  get("#save").disabled=comparing;
}

for (const [i,design] of designs.entries()) {
  const button=document.createElement("button");
  const thumb=document.createElement("canvas");
  button.append(thumb,design.name);
  button.onclick=()=>{
    selected=i;
    comparing=false;
    paint();
    if (get(".art").getBoundingClientRect().top<0) get(".stage").scrollIntoView({block:"start"});
  };
  get("#frames").append(button);
}
slots.forEach((button,i)=>button.onclick=()=>{
  slot=i;
  comparing=false;
  paint();
  message();
});
get("#compare").onclick=()=>{ comparing=!comparing; paint(); };
get("#reset").onclick=()=>{ photos[slot]=null; comparing=false; message(); paint(); };
get("#save").onclick=()=>{
  if (!photos[slot] || comparing || get("#choose").disabled) return;
  const file=document.createElement("a");
  file.download="Beyond-Lens-"+designs[selected].name+"-"+["front","right","left"][slot]+".jpg";
  file.href=result.toDataURL("image/jpeg",.95);
  file.click();
};
get("#choose").onclick=()=>photo.click();
get("#triplet").onclick=()=>{
  const missing=photos.findIndex(item=>!item);
  if (missing>=0) {
    slots[missing].click();
    get("#choose").focus();
    message("Upload or capture the "+["front","right","left"][missing]+" view. All three stay on this device.");
    return;
  }
  const design=designs[selected];
  get("#reviewTitle").textContent=design.name+" · Three angles";
  strip.replaceChildren();
  const feedback=[];
  photos.forEach(({canvas,points},i)=>{
    const figure=document.createElement("figure"), caption=document.createElement("figcaption");
    const shown=document.createElement("canvas");
    shown.width=canvas.width;
    shown.height=canvas.height;
    shown.getContext("2d").drawImage(canvas,0,0);
    drawFrame(shown,design,points);
    const {yaw}=placement(canvas,points,design.mm);
    const turn=i===1?-yaw:yaw;
    caption.textContent=labels[i]+" · "+Math.abs(yaw).toFixed(1)+"°";
    if (!i && Math.abs(turn)>15) feedback.push("Look straight ahead for the front.");
    if (i && (turn<55 || turn>65)) feedback.push(labels[i]+(turn<0?" faces the opposite direction.":turn<55?" is short of 55°.":" exceeds 65°."));
    figure.append(shown,caption);
    strip.append(figure);
  });
  get("#angleNote").textContent=(feedback.join(" ") || "Both sides are within 55–65°.")+
    " All angles are estimates from your photos.";
  review.showModal();
  review.scrollTop=0;
};
get("#closeReview").onclick=()=>review.close();
review.onclose=()=>strip.replaceChildren();

async function loadModel() {
  const {FaceLandmarker,FilesetResolver}=await import("./vision_bundle.mjs");
  const files=await FilesetResolver.forVisionTasks("/wasm");
  return FaceLandmarker.createFromOptions(files,{
    baseOptions:{modelAssetPath:"/face_landmarker.task",delegate:"CPU"},
    runningMode:"IMAGE",numFaces:2,minFaceDetectionConfidence:.45,minFacePresenceConfidence:.45
  });
}

function busy(value) {
  for (const button of [...slots,get("#camera"),get("#choose"),get("#reset"),get("#triplet")]) button.disabled=value;
  get("#save").disabled=value||comparing||!photos[slot];
}

function releaseModel(instance) {
  try { instance?.close(); } catch { /* A failed detector may already be closed. */ }
}

function usableLandmarks(points,canvas) {
  // The renderer uses the bridge, cheeks, temples and pupils. A partial mesh
  // must not replace a good photo with an empty or misaligned preview.
  if (![6,127,234,356,454,468,473].every(i=>
    Number.isFinite(points?.[i]?.x) && Number.isFinite(points[i].y))) return false;
  if (![234,454].every(i=>Number.isFinite(points[i].z))) return false;
  if (![6,468,473].every(i=>[points[i].x,points[i].y].every(n=>n>=0 && n<=1))) return false;
  const distance=(a,b)=>Math.hypot((points[a].x-points[b].x)*canvas.width,
    (points[a].y-points[b].y)*canvas.height);
  const pupils=distance(468,473), cheeks=distance(234,454);
  // At a 60° turn pupil separation projects to about half its frontal width.
  // Bound the depth correction so a near-profile cannot pass on depth alone.
  const depth=(points[234].z-points[454].z)*canvas.width;
  const projection=Math.max(.5,cheeks/Math.hypot(cheeks,depth));
  return cheeks>pupils && pupils>=Math.min(canvas.width,canvas.height)*.10*projection;
}

async function fit(source) {
  const active=session;
  busy(true);
  try {
    const width=source.videoWidth||source.width,height=source.videoHeight||source.height;
    if (Math.min(width,height)<128 || width*height>24000000) {
      return message("Use a photo at least 128 pixels wide and tall, up to 24 megapixels.",true);
    }
    const canvas=document.createElement("canvas");
    const ratio=Math.min(1,1600/Math.max(width,height));
    canvas.width=Math.round(width*ratio);
    canvas.height=Math.round(height*ratio);
    canvas.getContext("2d").drawImage(source,0,0,canvas.width,canvas.height);
    const samplePixels=photoSample(canvas);
    const duplicate=photos.findIndex((item,i)=>i!==slot && item &&
      item.samplePixels.every((value,j)=>value===samplePixels[j]));
    if (duplicate>=0) {
      return message("This photo is already in “"+labels[duplicate]+"”. Choose a different angle for this view.",true);
    }
    message(model?"Fitting your frame…":"Loading the face model for this device…");
    if (!model) {
      const loaded=await loadModel();
      if (active!==session) return releaseModel(loaded);
      model=loaded;
    }
    const faces=model.detect(canvas).faceLandmarks;
    if (!faces.length) return message("No face found. Try a brighter photo with both eyes visible.",true);
    if (faces.length!==1) return message("Choose a photo with only one face.",true);
    const points=faces[0];
    if (!usableLandmarks(points,canvas)) {
      return message("Move closer and keep both eyes and the bridge of your nose in view.",true);
    }
    photos[slot]={canvas,points,samplePixels};
    comparing=false;
    paint();
    message("Photo ready. Choose another frame below to compare.");
  } catch (error) {
    if (active!==session) return;
    releaseModel(model);
    model=undefined;
    console.error("Browser model unavailable",error.name);
    message("Couldn’t run the face model. Check your connection and retry in a recent browser.",true);
  } finally {
    if (active===session) busy(false);
  }
}

photo.onchange=async()=>{
  const file=photo.files[0];
  photo.value="";
  if (!file) return;
  if (!["image/jpeg","image/png","image/webp"].includes(file.type)||file.size>15000000) {
    return message("Choose a JPEG, PNG or WebP file up to 15 MB.",true);
  }
  const active=session;
  busy(true);
  let bitmap;
  try {
    bitmap=await createImageBitmap(file);
    if (active===session) await fit(bitmap);
  } catch {
    if (active===session) message("Can’t open this image. Try another JPEG, PNG or WebP file.",true);
  } finally {
    bitmap?.close();
    if (active===session) busy(false);
  }
};

function stopCamera() {
  requestId++;
  get("#snap").disabled=true;
  video.srcObject?.getTracks().forEach(track=>track.stop());
  video.srcObject=null;
  dialog.close();
}
get("#cancel").onclick=stopCamera;
dialog.oncancel=stopCamera;
document.addEventListener("visibilitychange",()=>{
  if (document.hidden && dialog.open) stopCamera();
});
window.addEventListener("pagehide",()=>{
  // A page restored from browser history can retain its JS heap and canvases.
  session++;
  stopCamera();
  if (review.open) review.close();
  strip.replaceChildren();
  releaseModel(model);
  model=undefined;
  photos.fill(null);
  photo.value="";
  comparing=false;
  busy(false);
  paint();
  message();
});
get("#camera").onclick=async()=>{
  if (!navigator.mediaDevices?.getUserMedia) return message("Camera unavailable. Upload a photo instead.",true);
  const id=++requestId;
  get("#snap").disabled=true;
  dialog.showModal();
  const timer=setTimeout(()=>{
    if (id!==requestId) return;
    stopCamera();
    message("Camera timed out. Check site permissions or upload a photo.",true);
  },25000);
  try {
    const stream=await navigator.mediaDevices.getUserMedia({video:{facingMode:"user"},audio:false});
    if (id!==requestId) return stream.getTracks().forEach(track=>track.stop());
    video.srcObject=stream;
    stream.addEventListener("inactive",()=>{
      if (id!==requestId) return;
      stopCamera();
      message("Camera disconnected. Reconnect it and retry, or upload a photo.",true);
    },{once:true});
    await video.play();
    // A video can start playing with a temporary 2 x 2 frame before the first real image.
    while (id===requestId && (video.readyState<2 || Math.min(video.videoWidth,video.videoHeight)<128)) {
      await new Promise(resolve=>setTimeout(resolve,80));
    }
    if (id===requestId) get("#snap").disabled=false;
  } catch (error) {
    if (id===requestId) {
      stopCamera();
      message(error.name==="NotAllowedError"?"Allow camera access in your browser or upload a photo.":
        "Couldn’t start the camera. Close other camera apps and retry, or upload a photo.",true);
    }
  } finally {
    clearTimeout(timer);
  }
};
get("#snap").onclick=()=>{
  // Copy the unmirrored frame before closing every camera track.
  const pending=fit(video);
  stopCamera();
  return pending;
};
paint();
