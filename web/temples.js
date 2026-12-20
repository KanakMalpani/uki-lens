"use strict";
// Loaded only by the local preview, after app.js. Keep inspections independent
// from the accepted result, its action permissions and its cart.
(() => {
  const launch = node("button","Inspect temples");
  launch.id = "inspectTemples";
  launch.type = "button";
  $("size").before(launch);
  const dialog = node("dialog");
  dialog.id = "templeDialog";
  dialog.setAttribute("aria-labelledby","templeHeading");
  dialog.innerHTML = `
    <div class="row">
      <h2 id="templeHeading">Temple detail</h2>
      <button id="closeTemple" aria-label="Close temple detail" autofocus>×</button>
    </div>
    <div class="templeModes" role="group" aria-label="Viewing angle">
      <button id="standardView">Original turns</button>
      <button id="wideView">Wider turns</button>
      <button id="productView">Frame only</button>
    </div>
    <p id="angleStatus" role="status"></p>
    <div id="templePhotos"></div>
    <p id="templeNote"></p>`;
  document.body.append(dialog);
  const photosBox = $("templePhotos"), status = $("angleStatus"), note = $("templeNote");
  const cache = new WeakMap();
  let version = 0;
  function select(id) {
    for (const b of dialog.querySelectorAll(".templeModes button")) {
      b.setAttribute("aria-pressed", b.id === id ? "true" : "false");
    }
    status.textContent = note.textContent = "";
    return ++version;
  }
  dialog.selectTempleMode = select;
  function photo(src,alt) {
    const image = node("img");
    image.alt = alt;
    image.src = "data:image/jpeg;base64," + src;
    return image;
  }
  function turns(data,row) {
    const info = data.temples[row.pid];
    const own = data.mode === "three";
    select(data.wide ? "wideView" : "standardView");
    photosBox.replaceChildren();
    for (const i of [1,2]) {
      const fig = node("figure");
      const label = views[i] + " · " + Math.round(Math.abs(data.face.angles[i])) + "°";
      const portrait = photo(row.images[i],label + " wearing frame " + row.pid);
      portrait.className = "templePortrait";
      fig.append(node("figcaption",label),portrait);
      if (info.details[i-1]) {
        const detail = node("div");
        detail.className = "templeDetail";
        detail.append(photo(info.details[i-1],views[i] + " hinge and arm close-up"));
        fig.append(detail);
      } else {
        fig.append(node("p","The hinge is hidden at this angle."));
      }
      photosBox.append(fig);
    }
    note.textContent = (own ? "Your own angles." : "Angles estimated from one photo.") +
      (info.panel ? " Perforated panel from this frame’s side photo, mirrored for the opposite side." :
        " Ear contact and hidden details are estimates.");
    if (data.wide) note.textContent += " Extra preview · " + data.total_seconds.toFixed(2) +
      " s · " + data.total_paise.toFixed(2) + " paise estimated compute.";
  }
  $("standardView").onclick = () => turns(report,active);
  $("wideView").onclick = async () => {
    const current = active, original = report;
    if (!current?.passed || original.mode !== "single") return;
    const ticket = select("wideView");
    status.textContent = "Checking both wider turns…";
    // Share pending requests as well as successful previews. A new try-on
    // produces new row objects, even for the same catalogue selection.
    let task = cache.get(current);
    if (!task) {
      const query = new URLSearchParams({ids:current.pid,wide:"true",profile:original.profile});
      if (sample) query.set("sample",sample);
      task = request("/api/try?" + query,{method:"POST",body:photos.front?.file || null});
      cache.set(current,task);
    }
    try {
      const result = await task;
      const row = result.results[0];
      if (!result.wide || row?.pid !== current.pid || !row.passed || !result.temples?.[row.pid] ||
          [1,2].some(i => Math.abs(result.face.angles[i]) < Math.abs(original.face.angles[i])+2)) {
        throw Error("No verified wider pair");
      }
      if (ticket === version && current === active && dialog.open) turns(result,row);
    } catch {
      cache.delete(current);
      if (ticket !== version || current !== active || !dialog.open) return;
      turns(original,current);
      status.textContent = "Couldn’t verify both wider turns. Showing the original angles.";
    }
  };
  $("productView").onclick = () => {
    const ticket = select("productView");
    const img = node("img");
    img.className = "templeProduct";
    img.alt = "Catalogue side view of frame " + active.pid;
    img.onerror = () => {
      if (ticket === version) {
        photosBox.replaceChildren();
        status.textContent = "Side photograph unavailable for this frame.";
      }
    };
    img.src = "/api/temple/" + encodeURIComponent(active.pid);
    photosBox.replaceChildren(img);
    note.textContent = "Catalogue photograph · Frame " + active.pid;
  };
  launch.onclick = () => {
    if (!active?.passed || !report?.temples?.[active.pid]) return;
    $("templeHeading").textContent = "Temple detail · " + active.pid;
    $("wideView").hidden = report.mode !== "single";
    $("productView").hidden = !report.temples[active.pid].photo;
    turns(report,active);
    dialog.showModal();
    dialog.scrollTop = 0;
  };
  $("closeTemple").onclick = () => dialog.close();
  dialog.onclose = () => {
    version++;
    dialog.querySelector(".templeModes").hidden = false;
    photosBox.classList.remove("threePortraits");
    photosBox.replaceChildren();
  };
})();
