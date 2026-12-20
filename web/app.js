"use strict";
const $ = id => document.getElementById(id);
const views = ["Front", "Wearer’s right", "Wearer’s left"];
const selected = new Set();
let frames, picks, sample, report, active;
const node = (tag, text) => {
  const el = document.createElement(tag);
  if (text !== undefined) el.textContent = text;
  return el;
};
async function request(url, options) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), url.startsWith("/api/try?") ? 30000 : 12000);
  try {
    const res = await fetch(url, {...options,signal:controller.signal});
    const data = await res.json();
    if (!res.ok) {
      const error = Error(data.detail || "Please retry.");
      error.status = res.status;
      if (res.status === 400 && data.slot) error.issue = data;
      throw error;
    }
    return data;
  } catch (error) {
    if (controller.signal.aborted) throw Error("The local server took too long. Please retry.");
    throw error;
  } finally {
    clearTimeout(timer);
  }
}
function lockInputs(busy) {
  for (const name of ["controls","find","shortlist"]) $(name).disabled = busy;
}
function thumb(pid) {
  const img = node("img");
  img.loading = "lazy";
  img.alt = "";
  img.src = "/api/frame/" + pid;
  return img;
}
function sync(message) {
  for (const button of $("grid").querySelectorAll("[data-pid]")) {
    button.setAttribute("aria-pressed", selected.has(button.dataset.pid));
  }
  $("count").textContent = selected.size + " / 10 selected";
  $("savedCount").textContent = selected.size;
  $("savedCount").hidden = !selected.size;
  const missing = multi ? slots.find(key => !photos[key]) : !photos.front && !sample;
  $("run").disabled = !!missing || !selected.size;
  const preview = $("preview60");
  if (preview) {
    preview.disabled = multi && (!!missing || selected.size !== 1);
    preview.textContent = !multi ? "Add photos for 60°" : missing ? "Add all 3 photos for 60°"
      : selected.size === 1 ? "Preview 60° turns" : "Select one frame for 60°";
    preview.setAttribute("aria-haspopup", multi ? "dialog" : "false");
    preview.setAttribute("aria-controls", multi ? "templeDialog" : "slots");
  }
  if (frames) $("status").textContent = message || (missing ? multi ? "Add your " + missing + " photo." : "Add a front selfie to begin."
    : !selected.size ? "Select at least one frame." : "Ready for three views per frame.");
}
function catalogueLabel(label, kind) {
  if (!label) return "";
  if (kind === "band") return "Frame band · " + label;
  if (kind === "age") return "Age label · " + label;
  return "Catalogue label · " + label;
}
function draw() {
  if (!frames) return;
  const query = $("search").value.trim().replace(/^#\s*/, "");
  const matches = frames.filter(f => f.pid.includes(query));
  const grid = $("grid");
  grid.replaceChildren();
  grid.scrollTop = 0;
  if (!matches.length) grid.append(node("p", "No frames found. Try a different frame ID."));
  for (const {pid, width, label, label_kind} of matches) {
    const b = node("button");
    b.dataset.pid = pid;
    b.append(thumb(pid), node("strong", "#" + pid), node("span", width ? width + " mm" : "Width unknown"));
    if (label) b.append(node("span", catalogueLabel(label, label_kind)));
    b.onclick = () => {
      if (selected.has(pid)) selected.delete(pid);
      else if (selected.size < 10) selected.add(pid);
      else return sync("Deselect a frame first. The limit is 10.");
      sync();
    };
    grid.append(b);
  }
  sync();
}
$("search").oninput = draw;
$("clear").onclick = () => { selected.clear(); sync(); };
$("all").onclick = () => {
  selected.clear();
  picks.forEach(id => selected.add(id));
  $("search").value = "";
  draw();
};
const poses = {
  front: "Face straight ahead, within 15° of centre.",
  left: "Turn slightly to your left. In the saved photo your nose points right →",
  right: "Turn slightly to your right. In the saved photo your nose points left ←"
};
const slots = Object.keys(poses);
const photos = {};
let multi = false, slot = "front";
for (const name of slots) {
  const button = node("button");
  button.id = name;
  button.onclick = () => selectSlot(name);
  $("slots").append(button);
}
function selectSlot(name) {
  slot = name;
  resetPicker();
  $("photoError").textContent = "";
  $("fallback").hidden = true;
  $("pose").textContent = multi && name === "front" ? "Look straight into the camera." : poses[name];
  for (const key of slots) {
    $(key).setAttribute("aria-pressed", key === name);
    $(key).textContent = key[0].toUpperCase() + key.slice(1) + (photos[key] ? " ✓" : "");
  }
  const url = photos[name]?.url;
  $("photoStatus").textContent = url ? "Your " + name + " photo is ready." : "";
  $("preview").hidden = !url;
  if (url) $("preview").src = url;
  else $("preview").removeAttribute("src");
  $("campaign").hidden = !!url;
  $("sampleName").hidden = !sample;
  $("sampleName").textContent = sample ? $("samples").selectedOptions[0].text : "";
  $("camera").querySelector("span").textContent = "Open camera";
  $("upload").querySelector("span").textContent = url ? "Replace photo" : "Upload photo";
  $("remove").hidden = !(url || sample);
  sync();
}
function discard(...names) {
  for (const name of names) {
    if (photos[name]) URL.revokeObjectURL(photos[name].url);
    delete photos[name];
  }
}
function choose(photo, practice) {
  discard(slot);
  if (photo) photos[slot] = photo;
  sample = practice;
  selectSlot(slot);
}
function mode(three) {
  multi = three;
  $("lead").textContent = multi
    ? "Try frames from three angles using your own front, left and right photos."
    : "Try frames with one selfie. We’ll estimate the two side views.";
  if (multi) sample = null;
  else discard("left", "right");
  $("one").setAttribute("aria-pressed", !multi);
  $("three").setAttribute("aria-pressed", multi);
  $("practice").hidden = multi || !$("samples").length;
  $("slots").hidden = !multi;
  selectSlot("front");
}
$("one").onclick = () => mode(false);
$("three").onclick = () => mode(true);
$("remove").onclick = () => choose();
function resetPicker() {
  clearTimeout(pickerWait);
  $("pickerHelp").hidden = $("browseSystem").hidden = true;
}
let pickerWait;
function offerPicker() {
  $("pickerHelp").hidden = false;
  $("browseSystem").hidden = typeof window.showOpenFilePicker !== "function";
}
async function acceptPhoto(file) {
  resetPicker();
  const error = $("photoError");
  if (photos[slot]) $("photoStatus").textContent = "Your previous " + slot + " photo is still selected.";
  if (!file?.size || file.size > 15_000_000) {
    error.textContent = "Choose a nonempty photo up to 15 MB.";
    return;
  }
  if (file.type && !["image/jpeg","image/png","image/webp"].includes(file.type)) {
    error.textContent = "Choose a JPG, PNG or WebP photo.";
    return;
  }
  // Keep the current photo until its replacement can actually be displayed.
  lockInputs(true);
  error.textContent = "";
  let url, timeout;
  try {
    url = URL.createObjectURL(file);
    const image = new Image();
    image.src = url;
    await Promise.race([image.decode(), new Promise((_,reject) => {
      timeout = setTimeout(() => reject(Error("decode timeout")),12000);
    })]);
    const {naturalWidth:w, naturalHeight:h} = image;
    if (Math.min(w,h) < 128 || w*h > 24_000_000) {
      error.textContent = "Use a photo at least 128 pixels on each side and up to 24 megapixels.";
      return;
    }
    choose({file, url});
  } catch {
    error.textContent = "Could not open this photo. Choose a valid JPG, PNG or WebP.";
  } finally {
    clearTimeout(timeout);
    if (url && photos[slot]?.url !== url) URL.revokeObjectURL(url);
    lockInputs(false);
  }
}
for (const input of [$("photo"),$("devicePhoto")]) {
  // Leave the file input's trusted default click intact. An embedded browser
  // may swallow it, in which case expose another path without losing the slot.
  input.onclick = () => {
    resetPicker();
    pickerWait = setTimeout(offerPicker,1100);
  };
  input.oncancel = resetPicker;
}
$("browseSystem").onclick = async () => {
  const target = slot;
  if (!window.showOpenFilePicker) return offerPicker();
  try {
    const [handle] = await window.showOpenFilePicker({
      multiple:false,
      types:[{description:"Photos",accept:{"image/jpeg":[".jpg",".jpeg"],"image/png":[".png"],"image/webp":[".webp"]}}]
    });
    const file = await handle.getFile();
    if (target === slot && !$("controls").disabled && !$("setup").hidden) await acceptPhoto(file);
  } catch (error) {
    if (error.name !== "AbortError") offerPicker();
  }
};
for (const input of [$("photo"), $("devicePhoto")]) input.onchange = () => {
  const file = input.files[0];
  input.value = "";
  if (file) return acceptPhoto(file);
};
// File pickers may be intercepted by an embedded browser. Accept only a
// deliberate paste/drop into setup, never clipboard text or remote URLs.
function receiveFiles(event, files) {
  if (!files?.length) return;
  event.preventDefault();
  if ($("setup").hidden || $("controls").disabled || document.querySelector("dialog[open]")) return;
  if (files.length !== 1) {
    $("photoError").textContent = "Choose one photo for your " + slot + " view.";
    return;
  }
  return acceptPhoto(files[0]);
}
$("photoArea").ondragover = event => {
  if (event.dataTransfer?.types.includes("Files")) event.preventDefault();
};
$("photoArea").ondrop = event => receiveFiles(event, event.dataTransfer?.files);
document.addEventListener("paste", event => {
  if (event.target !== $("search")) receiveFiles(event, event.clipboardData?.files);
});
$("use").onclick = () => choose(null, $("samples").value);
$("samples").onchange = () => { if (sample) $("use").click(); };

const live = $("live"), feed = $("feed");
let cameraSession = 0, cameraTimer;
function cameraReady() {
  return feed.readyState >= 2 && feed.videoWidth >= 128 && feed.videoHeight >= 128;
}
function stopCamera() {
  clearTimeout(cameraTimer);
  cameraSession++;
  feed.srcObject?.getTracks().forEach(track => track.stop());
  feed.srcObject = null;
  if (live.open) live.close();
}
function cameraFailure(error) {
  stopCamera();
  $("fallback").hidden = false;
  $("browseSystem").hidden = typeof window.showOpenFilePicker !== "function";
  $("photoError").textContent = error?.name === "NotAllowedError"
    ? "Allow camera access in your browser’s site settings and retry, or upload a photo."
    : "Camera unavailable. Check your camera or upload a photo.";
}
live.querySelector("button").onclick = stopCamera;
live.oncancel = stopCamera;
window.addEventListener("pagehide", stopCamera);
document.addEventListener("visibilitychange", () => {
  if (document.hidden && live.open) stopCamera();
});
$("camera").onclick = async () => {
  resetPicker();
  if (!navigator.mediaDevices?.getUserMedia || !live.showModal) {
    $("photoError").textContent = "Camera requires a supported browser on HTTPS or localhost. You can upload a photo here.";
    $("fallback").hidden = false;
    return;
  }
  const session = ++cameraSession;
  $("fallback").hidden = true;
  $("photoError").textContent = "";
  $("cameraTitle").textContent = slot === "front" ? "Align your face" : "Turn slightly to your " + slot;
  $("faceGuide").hidden = true;
  $("cameraHint").textContent = "Waiting for camera access…";
  $("capture").disabled = true;
  try {
    live.showModal();
    const stream = await navigator.mediaDevices.getUserMedia({
      video: {facingMode:"user", width:{ideal:1920}, height:{ideal:1080}}, audio:false
    });
    if (session !== cameraSession) return stream.getTracks().forEach(track => track.stop());
    feed.srcObject = stream;
    stream.getVideoTracks()[0].onended = () => { if (session === cameraSession) cameraFailure(); };
    $("cameraHint").textContent = "Waiting for a clear camera frame…";
    cameraTimer = setTimeout(() => {
      if (session === cameraSession) cameraFailure();
    }, 10000);
    await feed.play();
    // Some devices briefly publish a 2×2 placeholder after play resolves.
    while (session === cameraSession && !cameraReady()) {
      await new Promise(resolve => setTimeout(resolve,80));
    }
    if (session !== cameraSession) return;
    clearTimeout(cameraTimer);
    $("faceGuide").hidden = slot !== "front";
    $("cameraHint").textContent = slot === "front"
      ? $("pose").textContent + " Line up your eyes with the side marks. Only the preview is mirrored."
      : "Move close and keep both eyes visible. Only the live preview is mirrored.";
    $("capture").disabled = false;
  } catch (error) {
    if (session === cameraSession) cameraFailure(error);
  }
};
$("capture").onclick = () => {
  if (!cameraReady()) return cameraFailure();
  const session = cameraSession;
  $("capture").disabled = true;
  try {
    const canvas = node("canvas");
    canvas.width = feed.videoWidth;
    canvas.height = feed.videoHeight;
    canvas.getContext("2d").drawImage(feed, 0, 0);
    canvas.toBlob(blob => {
      if (session !== cameraSession) return;
      if (!blob) return cameraFailure();
      stopCamera();
      acceptPhoto(new File([blob], slot + ".jpg", {type:blob.type}));
    }, "image/jpeg", .95);
  } catch { cameraFailure(); }
};

function recover(issue) {
  const failed = issue === report?.retake && report.trace;
  $("failureDetails").hidden = !failed;
  $("failureDetails").open = false;
  $("failureTrace").textContent = failed ? JSON.stringify({
    slot:issue.slot, check:issue.code, stages:failed, seconds:report.total_seconds, paise:report.total_paise
  }, null, 2) : "";
  selectSlot(multi && slots.includes(issue.slot) ? issue.slot : "front");
  $("retryTitle").textContent = "Retake the " + slot + " photo";
  const advice = issue.message || issue.detail || poses[slot];
  $("advice").textContent = issue.code === "too_far"
    ? "Move closer so your face fills the frame. Keep your forehead and chin in view. " + poses[slot]
    : advice;
  $("recovery").showModal();
}
$("retry").onclick = () => {
  $("recovery").close();
  $("camera").focus();
  $("camera").scrollIntoView({block:"center"});
};
async function init() {
  const catalog = await request("/api/catalog");
  if (catalog.default_profile === "economy") $("renderProfile").value = "economy";
  frames = catalog.frames;
  picks = [...new Set([...catalog.picks, ...frames.map(f => f.pid)])].slice(0,10);
  const priority = new Map(picks.map((id,i) => [id,i]));
  frames.sort((a,b) => (priority.get(a.pid) ?? 10) - (priority.get(b.pid) ?? 10));
  if (picks.length) selected.add(picks[0]);
  $("all").textContent = "Use all " + picks.length;
  for (const s of catalog.samples) $("samples").add(new Option(s.label, s.id));
  $("practice").hidden = multi || !catalog.samples.length;
  $("all").disabled = false;
  draw();
}
function loadCatalogue() {
  $("all").disabled = true;
  $("grid").replaceChildren();
  $("status").textContent = "Loading catalogue…";
  init().catch(() => {
    $("status").textContent = "Catalogue unavailable. Check the local server and retry.";
    const retry = node("button", "Retry catalogue");
    retry.onclick = loadCatalogue;
    $("grid").replaceChildren(retry);
  });
}
lockInputs(false);
$("startHelp").hidden = true;
mode(false);
loadCatalogue();

const diagnostics = $("diagnostics");
async function refreshHealth() {
  const button = $("refreshHealth"), status = $("healthStatus");
  if (button.disabled) return;
  button.disabled = true;
  status.textContent = "Loading diagnostics…";
  try {
    const data = await request("/api/health", {cache:"no-store"});
    const runs = data.recent.map(run => {
      const item = node("li");
      item.append(node("strong", run.mode === "three" ? "Three photos" : "One photo"),
        node("span", run.passed + " / " + run.requested + " sets passed"),
        node("span", run.seconds + " s"), node("span", run.paise == null ? "Unpriced" : run.paise + " paise projected"));
      if (run.reason) {
        const reason = node("span", run.reason === "busy" ? "Studio busy" :
          run.reason === "product_check" ? "Product check failed" : "Retake · " + run.reason.replaceAll("_", " "));
        reason.className = "runReason";
        item.append(reason);
      }
      return item;
    });
    const reasons = Object.entries(data.retakes).map(([reason, count]) => reason.replaceAll("_", " ") + " × " + count);
    $("retakeCounts").textContent = reasons.length ? "Retakes · " + reasons.join(" · ") : "";
    $("requests").textContent = data.requests;
    $("completed").textContent = data.completed_sets;
    $("rejected").textContent = data.rejected_sets;
    $("allowed").textContent = data.allowed_actions;
    $("denied").textContent = data.denied_actions;
    const s = data.summary;
    const stats = [];
    if (s?.requests) {
      stats.push("Last " + s.requests + " requests");
      if (s.accepted_rate != null) stats.push(s.completed_sets + "/" + s.requested_sets + " sets passed");
      if (s.engine_requests) stats.push("Batch including queue · median " + s.p50_seconds.toFixed(2) +
        " s · p95 " + s.p95_seconds.toFixed(2) + " s");
      if (s.paise_per_completed_set != null) stats.push(s.paise_per_completed_set.toFixed(2) +
        " marginal paise per completed set including failed attempts across all profiles");
      if (s.budget_checked_sets) stats.push(s.budget_violations + "/" + s.budget_checked_sets + " sets over budget");
    }
    const memory = data.product_memory;
    if (memory) stats.push(memory.available ? "Product checks · " + memory.pending + " pending · " +
      memory.rechecks + " rechecked · " + memory.recovered + " recovered" : "Product history unavailable");
    $("recentSummary").textContent = stats.join(" · ");
    $("recentRuns").replaceChildren(...(runs.length ? runs : [node("li", "No requests yet.")]));
    $("healthData").hidden = false;
    status.textContent = "Server totals · Updated " + new Date().toLocaleTimeString();
  } catch (error) {
    $("healthData").hidden = true;
    status.textContent = error.status === 403 ? "Diagnostics are available only on the host device." : "Diagnostics unavailable. Refresh to retry.";
  } finally {
    button.disabled = false;
  }
}
diagnostics.ontoggle = () => { if (diagnostics.open) refreshHealth(); };
$("refreshHealth").onclick = refreshHealth;

$("run").onclick = async () => {
  lockInputs(true);
  $("controls").setAttribute("aria-busy", "true");
  const start = Date.now();
  const tick = () => { $("status").textContent = "Generating and checking portraits · " + Math.floor((Date.now()-start)/1000) + " s"; };
  tick();
  const timer = setInterval(tick, 1000);
  try {
    const profile = $("renderProfile").value === "economy" ? "economy" : "standard";
    const url = "/api/try?ids=" + [...selected].join(",") + "&profile=" + profile +
      (sample ? "&sample=" + encodeURIComponent(sample) : "");
    let body = photos.front?.file || null;
    if (multi) {
      body = new FormData();
      for (const key of slots) body.append(key, photos[key].file);
    }
    report = await request(url, {method:"POST", body});
    if (report.retake && !report.results.some(row => row.passed)) return recover(report.retake);
    $("switcher").replaceChildren();
    for (const row of report.results) {
      const b = node("button");
      b.append(thumb(row.pid), node("span", "#" + row.pid + (row.passed ? "" : " · Failed")));
      b.onclick = () => show(row);
      $("switcher").append(b);
    }
    show(report.results.find(r => r.passed) || report.results[0]);
    $("setup").hidden = true;
    $("results").hidden = false;
    $("title").focus();
    window.scrollTo(0,0);
  } catch(e) {
    if (e.issue) recover(e.issue);
    else sync("Try-on failed. " + e.message);
  } finally {
    clearInterval(timer);
    $("controls").removeAttribute("aria-busy");
    lockInputs(false);
  }
};
function edit(retake) {
  $("results").hidden = true;
  $("setup").hidden = false;
  $("portraits").replaceChildren();
  $("switcher").replaceChildren();
  $("large").removeAttribute("src");
  $("trace").replaceChildren();
  report = active = null;
  updateBasket([]);
  if (retake) {
    discard(...slots);
    sample = null;
    selectSlot("front");
  }
  sync();
  window.scrollTo(0,0);
  $(retake ? "photo" : "search").focus({preventScroll:true});
  if (!retake) $("picker").scrollIntoView({block:"start"});
}
$("edit").onclick = () => edit(false);
$("retake").onclick = () => edit(true);
function sizeSummary(fit) {
  const parts = [fit.source === "catalog" ? "Catalogue width " + fit.width_mm + " mm" : "Frame width estimated"];
  if (fit.temple_length_mm != null) parts.push("Catalogue temple length " + fit.temple_length_mm + " mm");
  if (fit.band) parts.push(catalogueLabel(fit.band, "band"));
  else if (fit.catalogue_label) parts.push(catalogueLabel(fit.catalogue_label, fit.label_kind === "age" ? "age" : "unknown"));
  if (!fit.band) parts.push("No confirmed frame band");
  if (fit.face_estimate_mm != null) parts.push("Estimated face width " + Math.round(fit.face_estimate_mm) + " mm");
  parts.push("Physical fit unverified");
  return parts.join(" · ");
}
function show(row) {
  active = row;
  $("choice").selectedIndex = 0;
  [...$("switcher").children].forEach((b,i) => b.setAttribute("aria-pressed", report.results[i] === row));
  $("current").textContent = "Frame #" + row.pid;
  $("cart").textContent = row.evidence?.cart_review && !row.reviewed ? "Review for demo cart" : "Add to demo cart";
  $("viewSource").textContent = (report.mode === "three" ? "Your three photos" : "Side views generated from your selfie")
    + (report.face?.front_source === "generated" ? " · Front view generated" : "")
    + (report.face?.frame_recovery ? " · Existing glasses removed. Covered details are estimated." : "")
    + " · Select a portrait to inspect the temples.";
  $("feedback").textContent = "";
  $("sizeInfo").textContent = row.passed && row.fit ? sizeSummary(row.fit) : "";
  $("size").hidden = !row.evidence?.eligible_actions?.includes("size");
  $("reason").textContent = row.reason;
  $("accepted").hidden = !row.passed;
  $("portraits").replaceChildren();
  if (row.passed) views.forEach((label,i) => {
    const b = node("button");
    const img = node("img");
    img.src = "data:image/jpeg;base64," + row.images[i];
    img.alt = "";
    b.append(img, node("span", label + " ↗"));
    b.onclick = () => {
      $("angle").textContent = label;
      $("large").src = img.src;
      $("magnify").className = "";
      $("choice").selectedIndex = i;
      $("zoom").showModal();
    };
    $("portraits").append(b);
  });
  const {images, ...checks} = row;
  const table = node("table");
  for (const values of [["Stage","PID","Seconds","Paise"], ...report.trace.map(t =>
    [t.stage + (t.overlap ? " (overlaps " + t.overlap.join(", ") + ")" : ""),t.pid || "Shared",t.seconds,t.paise])]) {
    const tr = table.insertRow();
    values.forEach(v => tr.insertCell().textContent = v);
  }
  const delivered = report.results.filter(r => r.passed).length;
  const unit = report.loaded_per_delivered_paise;
  $("trace").replaceChildren(
    node("p", (report.profile === "economy" ? "Economy" : "Standard") + " · " + delivered + " of " +
      report.results.length + " three-view sets delivered" + (unit == null ? "." :
        " · " + unit.toFixed(2) + " paise per delivered set at 60% utilisation, including failed attempts in this batch.")),
    node("p", "Batch · " + report.total_seconds + " s · " + report.total_paise + " marginal paise estimated at $" +
      report.projected_usd_per_hour + "/h and ₹" + report.inr_per_usd + "/USD. Local run, no cloud charge."),
    table, node("h3","Input and selected frame checks"),
    node("pre",JSON.stringify({hardware:report.hardware, face:report.face, ...checks}, null, 2)));
}
for (const d of document.querySelectorAll("dialog:not(#live)")) d.querySelector("button").onclick = () => d.close();
$("magnify").onclick = e => {
  const box = $("magnify");
  const rect = box.getBoundingClientRect();
  const x = e.detail ? e.clientX - rect.left : rect.width / 2;
  const y = e.detail ? e.clientY - rect.top : rect.height / 2;
  if (box.classList.toggle("enlarged")) {
    box.scrollLeft = x * 2 - rect.width / 2;
    box.scrollTop = y * 2 - rect.height / 2;
  }
};
views.forEach(v => $("choice").add(new Option(v)));
$("save").onclick = () => $("consent").showModal();
$("review").onclose = () => {
  if (!$("review").open) $("reviewPhotos").replaceChildren();
};
$("approve").onclick = async () => {
  const row = active;
  // A dismissed review must not complete against a newly opened dialog.
  $("approve").disabled = $("cart").disabled = true;
  try {
    await request("/api/action", {method:"POST", headers:{"Content-Type":"application/json"},
      body:JSON.stringify({session:report.session,pid:row.pid,action:"review",consent:true})});
    row.reviewed = true;
    if (row !== active) return;
    $("cart").textContent = "Add to demo cart";
    if (!$("review").open) return;
    $("review").close();
  } catch (e) {
    if (row !== active) return;
    $("review").close();
    $("feedback").textContent = e.message;
    return;
  } finally { $("approve").disabled = $("cart").disabled = false; }
  $("cart").click();
};
for (const action of ["cart","size","download"]) {
  $(action).onclick = async () => {
    const row = active, submitted = report;
    if (action === "cart" && row.evidence?.cart_review && !row.reviewed) {
      $("reviewReason").textContent = row.evidence.cart_review;
      $("reviewPhotos").replaceChildren(...row.images.map((url,i) => {
        const img = node("img");
        img.alt = views[i];
        img.src = "data:image/jpeg;base64," + url;
        return img;
      }));
      $("review").showModal();
      return;
    }
    const i = $("choice").selectedIndex;
    $(action).disabled = true;
    if (action === "download") $("consent").close();
    try {
      const result = await request("/api/action", {method:"POST", headers:{"Content-Type":"application/json"},
        body:JSON.stringify({session:report.session,pid:row.pid,action,consent:action === "download"})});
      if (report !== submitted) return;
      if (action === "download") {
        const a = node("a");
        a.download = row.pid + "-" + ["front","right","left"][i] + ".jpg";
        a.href = "data:image/jpeg;base64," + row.images[i];
        a.click();
      }
      if (action === "cart") updateBasket(result.cart);
      if (row !== active) return;
      $("feedback").textContent = action === "download" ? "Download requested · " + views[i] :
        action === "cart" ? "Demo cart · " + result.cart.join(", ") :
        "Catalogue frame band · " + row.fit.band + " · " + row.fit.width_mm + " mm wide · Physical fit unverified";
    } catch(e) {
      if (row === active) $("feedback").textContent = e.message;
    } finally { $(action).disabled = false; }
  };
}

// Match the store navigation while keeping the try-on session local.
const drawer = $("drawer");
let cartIds = [];
function updateBasket(ids) {
  cartIds = ids;
  $("basketCount").textContent = ids.length;
  $("basketCount").hidden = !ids.length;
  if (drawer.open && $("drawerTitle").textContent === "Demo cart") showBasket();
}
function openDrawer(title, ...content) {
  $("drawerTitle").textContent = title;
  $("drawerBody").replaceChildren(...content);
  if (!drawer.open) drawer.showModal();
}
function frameList(ids) {
  const list = node("ul");
  for (const pid of ids) {
    const item = node("li");
    item.append(thumb(pid), node("strong", "Frame #" + pid));
    list.append(item);
  }
  return list;
}
function findFrame() {
  if ($("controls").disabled) return;
  drawer.close();
  if (active) edit(false);
  $("picker").scrollIntoView({block:"start"});
  $("search").focus({preventScroll:true});
}
$("find").onclick = findFrame;
$("shortlist").onclick = () => {
  const change = node("button", "Choose frames");
  change.className = "primary";
  change.disabled = $("controls").disabled;
  change.onclick = findFrame;
  openDrawer("Your selection", selected.size ? frameList(selected)
    : node("p", "Select up to ten frames to try on."), change);
};
function showBasket() {
  openDrawer("Demo cart",
    cartIds.length ? frameList(cartIds) : node("p", "Your demo cart is empty."),
    node("p", "Items are for this try-on only. Changing frames or retaking your photos starts a new cart. No orders are placed."));
}
$("basket").onclick = showBasket;
$("profile").onclick = () => openDrawer("Private session",
  node("p", "Your try-on runs on this device. Only use photos you have permission to use."),
  ...($("profileGuide") ? [node("p", $("profileGuide").textContent)] : []),
  node("p", "One photo generates two estimated side views. Three photos use your own angles. Previews show appearance and cannot guarantee a physical fit."),
  node("p", "Use JPEG, PNG or WebP up to 15 MB and 24 megapixels. Reload to clear the page."));
$("menu").onclick = () => {
  const links = $("categories").cloneNode(true);
  links.removeAttribute("id");
  openDrawer("Shop Lenskart", links);
};
drawer.addEventListener("click", event => {
  if (event.target !== drawer) return;
  const rect = drawer.getBoundingClientRect();
  if (event.clientX < rect.left || event.clientX > rect.right ||
      event.clientY < rect.top || event.clientY > rect.bottom) drawer.close();
});
