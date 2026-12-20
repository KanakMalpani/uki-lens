"use strict";
// Optional loopback preview. Loaded after app.js and temples.js.
(() => {
  const dialog = $("templeDialog"), target = 60;
  const box = $("templePhotos"), status = $("angleStatus");
  const cache = new WeakMap();
  const previews = new WeakMap();
  let latest = 0;

  const guidance = "60° previews need three photos. Face forward, then turn 20–30° to your left and right.";
  const guide = node("p", guidance);
  guide.id = "profileGuide";
  $("slots").before(guide);

  function addPhotos() {
    if (dialog.open) dialog.close();
    if (active) edit(false);
    mode(true);
    selectSlot(slots.find(key => !photos[key]?.file) || "front");
    $(slot).focus({preventScroll:true});
    guide.scrollIntoView({block:"center"});
  }

  function ready() {
    return multi && slots.every(key => photos[key]?.file);
  }

  async function generate(row) {
    if (!ready()) throw Error(guidance);
    // A complete preview also covers later inspection from the standard
    // results. Retaking any photo invalidates it, even for the same PID.
    const front = photos.front;
    const key = [row.pid, ...slots.map(slot => photos[slot].url)].join("|");
    const prior = previews.get(front);
    if (prior?.key === key) return prior.result;
    const query = new URLSearchParams({ids:row.pid, target});
    if (row.direct) query.set("complete", "1");
    const body = new FormData();
    for (const slot of slots) body.append(slot, photos[slot].file);
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 95000);
    try {
      const response = await fetch("/api/profile-turn?" + query, {
        method:"POST", body, signal:controller.signal, mode:"same-origin", redirect:"error", cache:"no-store"
      });
      const data = await response.json();
      if (!response.ok) {
        const error = Error(typeof data?.detail === "string" ? data.detail : "Preview unavailable.");
        error.alignFront = data?.code === "align_front";
        if (response.status === 400 && data?.slot) error.issue = data;
        throw error;
      }
      const hasImage = view => typeof view?.image === "string" && !!view.image;
      if (data?.target !== target || data.pid !== row.pid || data.mode !== "three" ||
          !Array.isArray(data.views) || data.views.length !== 2 ||
          !data.views.some(hasImage) || data.views.some(v => v?.image != null && !hasImage(v)) ||
          (row.direct && (!hasImage(data.front) || data.complete !== data.views.every(hasImage)))) {
        throw Error("Couldn’t verify the requested preview.");
      }
      if (front && row.direct && data.complete) previews.set(front, {key, result:data});
      return data;
    } catch (error) {
      if (controller.signal.aborted) throw Error("The preview timed out. Please retry.");
      if (error instanceof TypeError || error instanceof SyntaxError) throw Error("Preview unavailable. Please retry.");
      throw error;
    } finally {
      clearTimeout(timer);
    }
  }

  function jpeg(src, alt) {
    const image = node("img");
    image.alt = alt;
    image.src = "data:image/jpeg;base64," + src;
    return image;
  }

  function focusControls(figures, labels) {
    const group = node("div");
    group.className = "deepFocus";
    group.setAttribute("role", "group");
    group.setAttribute("aria-label", "Show viewing angle");
    const choices = labels.map((label, index) => [label, index]);
    choices.splice(1, 0, [labels.length === 3 ? "All" : "Both", -1]);
    for (const [label, index] of choices) {
      const choice = node("button", label);
      choice.type = "button";
      choice.setAttribute("aria-pressed", index === -1);
      choice.onclick = () => {
        for (const item of group.children) item.setAttribute("aria-pressed", item === choice);
        figures.forEach((fig, i) => {
          fig.hidden = index !== -1 && index !== i;
          fig.classList.toggle("deepSolo", index === i);
        });
      };
      group.append(choice);
    }
    return group;
  }

  function render(data, direct = false) {
    const figures = [], labels = [];
    let missing;
    const portraits = direct ? [data.front, ...data.views] : data.views;
    portraits.forEach((view, i) => {
      const index = direct ? i : i + 1;
      const side = views[index];
      if (!view?.image) {
        missing = node("p", side + " unavailable. " + (view?.warning || "Couldn’t verify this turn."));
        missing.className = "deepWarning";
        missing.setAttribute("role", "status");
        return;
      }
      const fig = node("figure");
      const angle = Number.isFinite(view.yaw) ? Math.abs(view.yaw).toFixed(1) + "°" : "Angle unavailable";
      const source = view.source === "supplied" ? "Your photo" : "Generated";
      const label = side + " · " + angle + " · " + source;
      const portrait = jpeg(view.image, label + " wearing frame " + data.pid);
      portrait.className = "templePortrait deepPortrait";
      fig.append(node("figcaption", label), portrait);
      if (index && view.detail) {
        const detail = node("div");
        detail.className = "templeDetail";
        detail.append(jpeg(view.detail, side + " hinge and arm close-up"));
        fig.append(detail);
      } else if (index) fig.append(node("p", "No hinge close-up at this angle."));
      figures.push(fig);
      labels.push(["Front", "Right only", "Left only"][index]);
    });
    if (figures.length === 1) figures[0].className = "deepSolo";
    box.classList.toggle("threePortraits", figures.length === 3);
    box.replaceChildren();
    if (missing) box.append(missing);
    if (figures.length > 1) box.append(focusControls(figures, labels));
    box.append(...figures);
    status.textContent = "";
    $("templeNote").textContent = (data.review_required ? "Check the edited areas against your photos. " : "") +
      "Angles, lens fit and ear position are estimates. The far eye may be hidden.";
  }

  // A preview has no action session. Keep setup and the accepted results separate.
  const direct = node("button");
  direct.type = "button";
  direct.id = "preview60";
  direct.setAttribute("aria-describedby", $("remoteNotice") ? "profileGuide remoteNotice" : "profileGuide");
  $("run").before(direct);
  sync();
  direct.onclick = async () => {
    if ($("controls").disabled || $("setup").hidden) return;
    if (!multi) return addPhotos();
    if (!ready() || selected.size !== 1) return;
    const [pid] = selected;
    lockInputs(true);
    $("controls").setAttribute("aria-busy", "true");
    $("status").textContent = "Checking the front and both 60° turns…";
    try {
      const result = await generate({pid, direct:true});
      dialog.selectTempleMode("");
      dialog.querySelector(".templeModes").hidden = true;
      if ($("wideNotice")) $("wideNotice").textContent = "";
      $("templeHeading").textContent = "60° preview · Frame #" + pid;
      render(result, true);
      dialog.showModal();
      dialog.scrollTop = 0;
      sync();
    } catch (error) {
      if (error.issue) recover(error.issue);
      else sync(error.message);
    } finally {
      $("controls").removeAttribute("aria-busy");
      lockInputs(false);
    }
  };

  function photoGuide(needsThree = false) {
    status.textContent = "";
    const panel = node("div");
    panel.className = "alignFront";
    const heading = node("h3", needsThree ? "Add photos for 60° profiles" : "Align your face for side profiles");
    const advice = needsThree ? guidance : "Face the camera with both eyes visible. Keep your head within 15° of straight ahead.";
    const replace = node("button", needsThree ? (photos.front ? "Add side photos" : "Add three photos") : "Change front photo");
    replace.type = "button";
    replace.onclick = () => {
      if (needsThree) return addPhotos();
      dialog.close();
      edit(false);
      selectSlot("front");
      $("photoError").textContent = advice;
      $("camera").focus({preventScroll:true});
      $("camera").scrollIntoView({block:"center"});
    };
    panel.append(heading, node("p", advice), replace);
    box.replaceChildren(panel);
    $("templeNote").textContent = needsThree ? "Changing photos starts a new try-on and clears the demo cart."
      : "Your two side photos will stay selected.";
    replace.focus({preventScroll:true});
  }

  async function inspect() {
    const row = active, original = report;
    if (!dialog.open || !row?.passed || !original?.temples?.[row.pid]) return;
    // Share the modal's selection logic so a pending Wider turns or product
    // photo callback cannot replace this view. Never change the accepted row.
    dialog.selectTempleMode(button.id);
    const ticket = ++latest;
    const current = () => ticket === latest && dialog.open && row === active &&
      original === report && button.getAttribute("aria-pressed") === "true";
    dialog.scrollTop = 0;
    // Check the uploaded pose before sending photos again. The first
    // displayed portrait may already have been straightened.
    if (original.mode !== "three" || !ready()) return photoGuide(true);
    if (Number.isFinite(original.face?.yaw) && Math.abs(original.face.yaw) > 15) return photoGuide();
    status.textContent = "Checking 60° profiles…";
    if (!cache.has(row)) cache.set(row, generate(row));
    const task = cache.get(row);
    try {
      const result = await task;
      if (current()) render(result);
    } catch (error) {
      if (cache.get(row) === task) cache.delete(row);
      if (!current()) return;
      if (error.alignFront) return photoGuide();
      $("standardView").click();
      status.textContent = error.message + " Showing the original turns.";
    }
  }

  const button = node("button", "60° profile");
  button.type = "button";
  button.id = "deep60";
  button.setAttribute("aria-pressed", "false");
  button.onclick = inspect;
  $("productView").before(button);

  // Keep the entry point inside the accepted result. Reuse the dialog
  // and the same per-frame request cache as the angle tab.
  const bar = node("div");
  bar.className = "profileEntry";
  const launch = node("button");
  launch.id = "openProfile60";
  launch.type = "button";
  launch.setAttribute("aria-haspopup", "dialog");
  launch.setAttribute("aria-controls", dialog.id);
  launch.setAttribute("aria-describedby", "profileHint60");
  const arrow = node("span", "↗");
  arrow.setAttribute("aria-hidden", "true");
  launch.append(node("strong", "60°"), node("span", "View side profiles"), arrow);
  const hint = node("p", "Requires front, left and right photos. See both sides of the frame and the fit around your ears.");
  hint.id = "profileHint60";
  bar.append(launch, hint);
  $("portraits").before(bar);
  launch.onclick = () => {
    $("inspectTemples").click();
    if (dialog.open) button.click();
  };
})();
