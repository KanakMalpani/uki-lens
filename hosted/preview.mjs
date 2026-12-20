import { designs, drawFrame } from "./frames.mjs";

const get = selector => document.querySelector(selector);
const slots = [...document.querySelectorAll(".slots button")];
const result=get("#result"), sample=get("#sample"), photo=get("#photo");
const dialog=get("dialog"), video=get("video");
const photos=[null,null,null];
const help=[
  "Face the camera with both eyes visible.",
  "Turn a little to your right. Keep both eyes visible.",
  "Turn a little to your left. Keep both eyes visible."
];
let slot=0, selected=0, comparing=false, model, requestId=0;

function message(text="JPEG, PNG or WebP · Up to 15 MB", error=false) {
  get("#status").textContent=text;
  get("#status").classList.toggle("error",error);
}

function paint() {
  const design=designs[selected], current=photos[slot];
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
  thumb.width=440;
  thumb.height=184;
  drawFrame(thumb,design);
  button.append(thumb,design.name);
  button.setAttribute("aria-label",design.name+", "+design.shape+", "+design.finish);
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
  const file=document.createElement("a");
  file.download="Uki-"+designs[selected].name+"-"+["front","right","left"][slot]+".jpg";
  file.href=result.toDataURL("image/jpeg",.95);
  file.click();
};
get("#choose").onclick=()=>photo.click();

async function loadModel() {
  const {FaceLandmarker,FilesetResolver}=await import("./vision_bundle.mjs");
  const files=await FilesetResolver.forVisionTasks("/wasm");
  return FaceLandmarker.createFromOptions(files,{
    baseOptions:{modelAssetPath:"/face_landmarker.task",delegate:"CPU"},
    runningMode:"IMAGE",numFaces:2,minFaceDetectionConfidence:.45,minFacePresenceConfidence:.45
  });
}

function busy(value) {
  for (const button of [...slots,get("#camera"),get("#choose"),get("#reset")]) button.disabled=value;
}

async function fit(source) {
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
    message(model?"Fitting your frame…":"Loading the face model for this device…");
    model ??= await loadModel();
    const faces=model.detect(canvas).faceLandmarks;
    if (!faces.length) return message("No face found. Try a brighter photo with both eyes visible.",true);
    if (faces.length!==1) return message("Choose a photo with only one face.",true);
    const points=faces[0];
    if (Math.abs(points[468].x-points[473].x)*canvas.width<Math.min(canvas.width,canvas.height)*.10) {
      return message("Move closer to the camera or crop around your face.",true);
    }
    photos[slot]={canvas,points};
    comparing=false;
    paint();
    message("Photo ready. Choose another frame below to compare.");
  } catch (error) {
    console.error("Browser model unavailable",error.name);
    message("Couldn’t run the face model. Check your connection and retry in a recent browser.",true);
  } finally {
    busy(false);
  }
}

photo.onchange=async()=>{
  const file=photo.files[0];
  photo.value="";
  if (!file) return;
  if (!["image/jpeg","image/png","image/webp"].includes(file.type)||file.size>15000000) {
    return message("Choose a JPEG, PNG or WebP file up to 15 MB.",true);
  }
  busy(true);
  let bitmap;
  try {
    bitmap=await createImageBitmap(file);
    await fit(bitmap);
  } catch {
    message("Can’t open this image. Try another JPEG, PNG or WebP file.",true);
  } finally {
    bitmap?.close();
    busy(false);
  }
};

function stopCamera() {
  requestId++;
  video.srcObject?.getTracks().forEach(track=>track.stop());
  video.srcObject=null;
  dialog.close();
}
get("#cancel").onclick=stopCamera;
dialog.oncancel=stopCamera;
window.addEventListener("pagehide",stopCamera);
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
