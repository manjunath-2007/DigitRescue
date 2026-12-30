"use strict";

(() => {
  const $ = id => document.getElementById(id);
  const form = $("restore-form");
  const fileInput = $("digit-file-input");
  const damage = $("damage-type-select");
  const synthetic = $("synthetic-damage-checkbox");
  const run = $("run-restore-btn");
  const preview = $("upload-preview-img");
  const drop = $("dropzone");
  const results = $("results-section");
  const recent = [];
  let mode = "single";
  let files = [];
  let generation = 0;
  let previewUrl;
  let pending = false;

  function message(text = "") {
    $("error-banner").textContent = text;
    $("error-banner").hidden = !text;
  }

  function resetResults() {
    results.hidden = true;
    message();
  }

  function updateRun() {
    run.disabled = !files.length || pending;
    run.textContent = files.length > 1 ? "Restore " + files.length + " images →" :
      mode === "single" ? "Restore digit →" : "Restore number →";
  }

  function setMode(value) {
    mode = value;
    $("number-help").hidden = mode === "single";
    if ($("row-sample")) $("row-sample").hidden = mode !== "number";
    document.querySelector(".presets")?.toggleAttribute("hidden", mode === "number");
    for (const id of ["single", "number"]) $(id).setAttribute("aria-pressed", String(mode === id));
    updateRun();
    resetResults();
  }
  for (const id of ["single", "number"]) $(id).onclick = () => { generation++; setMode(id); };

  function settings() {
    $("filter-description").textContent = "OpenCV uses " + damage.selectedOptions[0].dataset.filter + ".";
    $("strength-panel").hidden = !synthetic.checked;
    $("level").textContent = $("strength").value + "%";
    resetResults();
  }
  damage.onchange = synthetic.onchange = $("strength").oninput = settings;
  settings();

  function chip(container, label, action) {
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = label;
    button.onclick = action;
    container.append(button);
    return button;
  }

  function selectFiles(selection) {
    resetResults();
    if (selection.length > 10) return message("Choose up to 10 images at once.");
    for (const file of selection) {
      if (!/\.(png|jpe?g)$/i.test(file.name) || (file.type && !/^image\/(png|p?jpeg)$/i.test(file.type)))
        return message(file.name + " needs to be a PNG or JPEG.");
      if (!file.size || file.size > 5 * 1024 * 1024)
        return message(file.name + " is empty or larger than 5 MB.");
    }
    const id = ++generation;
    files = Array.from(selection);
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    preview.removeAttribute("src");
    $("dropzone-empty").hidden = !!files.length;
    $("upload-preview-wrap").hidden = !files.length;
    $("queue").replaceChildren();
    pending = false;
    updateRun();
    if (!files.length) return;
    if (files.length > 1) {
      files.forEach((f, i) => {
        const remove = chip($("queue"), f.name + " ×", () => selectFiles(files.filter((_, j) => j !== i)));
        remove.setAttribute("aria-label", "Remove " + f.name);
      });
    }
    const first = files[0];
    $("selected-file-name").textContent = files.length > 1 ? files.length + " images selected" : first.name;
    previewUrl = URL.createObjectURL(first);
    preview.src = previewUrl;
    preview.decode().then(() => {
      if (id !== generation) return;
      preview.classList.toggle("pixel-art", preview.naturalWidth <= 64);
      if (files.length === 1) $("selected-file-name").textContent +=
        " · " + preview.naturalWidth + " × " + preview.naturalHeight + " px";
    }).catch(() => {
      if (id !== generation || files.length > 1) return;
      selectFiles([]);
      message("Could not preview this image. Try a different PNG or JPEG.");
    });
  }

  fileInput.onclick = () => { fileInput.value = ""; };
  fileInput.onchange = () => { if (fileInput.files.length) selectFiles(fileInput.files); };
  $("change-image-btn").onclick = () => fileInput.click();
  $("remove-image-btn").onclick = () => selectFiles([]);
  drop.onclick = e => { if (!e.target.closest("button,input,label")) fileInput.click(); };
  drop.onkeydown = e => {
    if (e.target === drop && ["Enter", " "].includes(e.key)) {
      e.preventDefault();
      fileInput.click();
    }
  };
  drop.ondragover = e => { e.preventDefault(); drop.classList.add("is-dragover"); };
  drop.ondragleave = () => drop.classList.remove("is-dragover");
  drop.ondrop = e => {
    e.preventDefault();
    drop.classList.remove("is-dragover");
    if (e.dataTransfer.files.length) selectFiles(e.dataTransfer.files);
  };

  async function loadSample(button) {
    const id = ++generation;
    pending = true;
    updateRun();
    try {
      const response = await fetch(button.querySelector("img").src);
      if (!response.ok) throw Error();
      const blob = await response.blob();
      if (id !== generation) return;
      damage.value = button.dataset.sample;
      synthetic.checked = false;
      settings();
      selectFiles([new File([blob], button.dataset.sample + ".png", {type: "image/png"})]);
    } catch {
      if (id === generation) message("Could not load that sample. Choose another image.");
    } finally {
      pending = false;
      updateRun();
    }
  }

  // Only the selected frame leaves the device, and only when Restore is pressed.
  const camera = $("camera-dialog");
  const video = $("camera-feed");
  function stopCamera() {
    video.srcObject?.getTracks().forEach(t => t.stop());
    video.srcObject = null;
  }
  camera.onclose = stopCamera;
  window.addEventListener("pagehide", stopCamera);
  document.addEventListener("visibilitychange", () => {
    if (document.hidden && camera.open) camera.close();
  });
  $("close-camera").onclick = () => camera.close();
  $("camera").onclick = async () => {
    camera.showModal();
    $("capture").disabled = true;
    $("camera-status").textContent = "Waiting for camera permission…";
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: {ideal: "environment"} }, audio: false
      });
      if (!camera.open) return stream.getTracks().forEach(t => t.stop());
      video.srcObject = stream;
      await video.play();
      $("camera-status").textContent = "";
      $("capture").disabled = false;
    } catch {
      stopCamera();
      $("camera-status").textContent = "Camera unavailable. Check permissions and HTTPS, or choose a photo.";
    }
  };
  $("native-camera").onclick = () => {
    camera.close();
    $("take-photo").value = "";
    $("take-photo").click();
  };
  $("take-photo").onchange = async e => {
    const file = e.target.files[0];
    if (!file) return;
    try {
      const bitmap = await createImageBitmap(file);
      captureFrame(bitmap, bitmap.width, bitmap.height);
      bitmap.close();
    } catch { message("Cannot read this photo. Choose a JPEG or PNG."); }
  };
  function captureFrame(source, width, height) {
    const canvas = document.createElement("canvas");
    const scale = Math.min(1, 1600 / Math.max(width, height));
    canvas.width = Math.max(1, Math.round(scale * width));
    canvas.height = Math.max(1, Math.round(scale * height));
    canvas.getContext("2d").drawImage(source, 0, 0, canvas.width, canvas.height);
    saveCanvas(canvas, "photo.jpg", "image/jpeg");
  }
  $("capture").onclick = () => {
    captureFrame(video, video.videoWidth, video.videoHeight);
    stopCamera();
    camera.close();
  };
  function saveCanvas(canvas, name, type) {
    const id = ++generation;
    canvas.toBlob(blob => {
      if (id !== generation) return;
      if (!blob) return message("Could not save this image. Please try again.");
      selectFiles([new File([blob], name, {type})]);
    }, type, 0.92);
  }

  // Redraw vector strokes so undo and redo also work across erasing and clearing.
  const pad = $("pad");
  const pen = pad.getContext("2d", {willReadFrequently: true});
  let strokes, cursor, activeStroke;
  function paint(stroke) {
    if (stroke.clear) {
      pen.fillStyle = "black";
      pen.fillRect(0, 0, pad.width, pad.height);
      return;
    }
    pen.lineCap = pen.lineJoin = "round";
    pen.lineWidth = stroke.width;
    pen.strokeStyle = stroke.color;
    pen.beginPath();
    const [x, y] = stroke.points[0];
    pen.moveTo(x, y);
    pen.lineTo(x + 0.1, y);
    for (const p of stroke.points) pen.lineTo(...p);
    pen.stroke();
  }
  function redraw() {
    paint({clear: true});
    strokes.slice(0, cursor).forEach(paint);
    $("undo").disabled = cursor === 0;
    $("redo").disabled = cursor === strokes.length;
    $("keep").disabled = !pen.getImageData(0, 0, pad.width, pad.height).data.some((v, i) => i % 4 === 0 && v);
  }
  function addStroke(stroke) {
    strokes.splice(cursor, Infinity, stroke);
    cursor++;
    redraw();
  }
  function openPad() {
    const number = mode === "number";
    $("drawing").classList.toggle("wide", number);
    $("draw-title").textContent = number ? "Draw a number" : "Draw one digit";
    $("pad-hint").textContent = number ? $("number-help").textContent : "Leave a margin around the digit.";
    $("keep").textContent = number ? "Use number" : "Use digit";
    pad.width = number ? 840 : 280;
    $("brush").value = number ? 18 : 26;
    $("rubber").setAttribute("aria-pressed", "false");
    strokes = [];
    cursor = 0;
    activeStroke = null;
    redraw();
    $("drawing").showModal();
  }
  $("draw").onclick = openPad;
  $("cancel-draw").onclick = () => $("drawing").close();
  $("erase").onclick = () => addStroke({clear:true});
  $("undo").onclick = () => { cursor--; redraw(); };
  $("redo").onclick = () => { cursor++; redraw(); };
  $("rubber").onclick = e => {
    const button = e.currentTarget;
    button.setAttribute("aria-pressed", String(button.getAttribute("aria-pressed") !== "true"));
  };
  function point(e) {
    const box = pad.getBoundingClientRect();
    return [(e.clientX - box.left) * pad.width / box.width, (e.clientY - box.top) * pad.height / box.height];
  }
  pad.onpointerdown = e => {
    if (!e.isPrimary || e.button !== 0) return;
    pad.setPointerCapture(e.pointerId);
    activeStroke = {
      points: [point(e)], width: Number($("brush").value),
      color: $("rubber").getAttribute("aria-pressed") === "true" ? "black" : "white"
    };
    addStroke(activeStroke);
  };
  pad.onpointermove = e => {
    if (!activeStroke || !pad.hasPointerCapture(e.pointerId)) return;
    activeStroke.points.push(point(e));
    paint(activeStroke);
  };
  pad.onlostpointercapture = () => { activeStroke = null; redraw(); };
  $("keep").onclick = () => {
    saveCanvas(pad, "handwriting.png", "image/png");
    $("drawing").close();
  };

  $("row-sample")?.addEventListener("click", async () => {
    const id = ++generation;
    const images = [...$("row-sample").querySelectorAll("img")];
    try {
      await Promise.all(images.map(img => img.decode()));
      if (generation !== id) return;
      const row = document.createElement("canvas");
      row.height = images[0].naturalHeight;
      row.width = row.height * images.length;
      images.forEach((img, i) => row.getContext("2d").drawImage(img, i * row.height, 0));
      synthetic.checked = false;
      settings();
      saveCanvas(row, "sample-number.png", "image/png");
    } catch { message("Could not load the sample number."); }
  });

  const query = new URLSearchParams(location.search);
  document.querySelectorAll("[data-sample]").forEach(button => {
    button.onclick = () => loadSample(button);
    if (query.get("sample") === button.dataset.sample) loadSample(button);
  });
  if (query.get("draw") === "1") openPad();
  function renderStageCard(prefix, data) {
    $("img-" + prefix).src = data.image;
    $("digit-" + prefix).textContent = String(data.digit);
    $("conf-" + prefix).textContent = data.confidence.toFixed(2);

    const listEl = $("top3-" + prefix);
    listEl.innerHTML = "";
    data.top3.forEach((entry) => {
      const li = document.createElement("li");
      li.className = "top3-item";

      const label = document.createElement("span");
      label.textContent = "Digit " + entry.digit;

      const track = document.createElement("div");
      track.className = "top3-bar-track";
      const fill = document.createElement("div");
      fill.className = "top3-bar-fill";
      fill.style.width = Math.max(0, Math.min(100, entry.probability)) + "%";
      track.appendChild(fill);

      const prob = document.createElement("span");
      prob.className = "top3-prob";
      prob.textContent = entry.probability.toFixed(1) + "%";

      li.appendChild(label);
      li.appendChild(track);
      li.appendChild(prob);
      listEl.appendChild(li);
    });
  }

  $("split").oninput = () => {
    $("split").parentElement.style.setProperty("--split", $("split").value + "%");
  };

  function inspect(items, position) {
    const item = items[position];
    for (const key of ["original", "preprocessed", "restored"]) renderStageCard(key, item[key]);
    $("before").src = item.original.image;
    $("after").src = item.restored.image;
    $("change").textContent = "Read as " + item.original.digit + " → " + item.restored.digit;
    $("position-label").textContent = items.length === 1 ? "Before and after" :
      "Position " + (position+1) + " of " + items.length;
    Array.from($("digits").children).forEach((btn, i) => btn.setAttribute("aria-pressed", String(position === i)));
  }

  function display(entry) {
    const {data, name} = entry;
    const items = data.digits || [data];
    $("results-heading").textContent = data.prediction;
    $("pipeline-summary").textContent = [name, data.damage_label, data.synthetic_damage_applied ?
      data.strength + "% added damage" : "No added damage"].join(" · ");
    $("download-restored-btn").href = data.download_url;
    $("download-report").href = data.report_url;
    $("positions").hidden = items.length === 1;
    $("digits").replaceChildren();
    items.forEach((item, i) => {
      const btn = chip($("digits"), String(item.restored.digit), () => inspect(items, i));
      btn.setAttribute("aria-label", "Position " + (i+1) + ", digit " + item.restored.digit);
    });
    $("split").value = 50;
    $("split").oninput();
    inspect(items, 0);
    results.hidden = false;
    $("results-heading").focus({preventScroll: true});
    results.scrollIntoView({block:"start", behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "instant" : "smooth"});
  }

  function refreshHistory() {
    $("history").hidden = !recent.length;
    $("recent").replaceChildren();
    for (const entry of recent) {
      const button = chip($("recent"), entry.name + " · " + entry.data.prediction, () => display(entry));
      const thumb = document.createElement("img");
      thumb.alt = "";
      thumb.src = (entry.data.digits || [entry.data])[0].restored.image;
      button.prepend(thumb);
    }
  }
  $("clear-history").onclick = () => {
    recent.length = 0;
    refreshHistory();
    results.hidden = true;
    $("digits").replaceChildren();
    results.querySelectorAll("img").forEach(img => img.removeAttribute("src"));
    results.querySelectorAll("a").forEach(a => a.removeAttribute("href"));
  };

  async function restore(file) {
    const body = new FormData();
    body.append("image", file);
    body.append("mode", mode);
    body.append("damage_type", damage.value);
    body.append("add_synthetic_damage", String(synthetic.checked));
    body.append("strength", $("strength").value);
    const response = await fetch("/api/restore", {method:"POST", body, signal:AbortSignal.timeout(90000)});
    const data = await response.json().catch(() => null);
    if (!response.ok || !data?.prediction) throw Error(data?.error || "Server unavailable. Please retry.");
    return {data, name:file.name};
  }

  form.onsubmit = async event => {
    event.preventDefault();
    if (run.disabled || form.inert) return;
    form.inert = $("history").inert = true;
    run.disabled = true;
    resetResults();
    $("loading-banner").hidden = false;
    const completed = [], failed = [];
    try {
      for (const [i, file] of files.entries()) {
        $("progress").textContent = "Restoring " + (i+1) + " of " + files.length + " · " + file.name;
        try { completed.push(await restore(file)); }
        catch (err) { failed.push(file.name + " — " + err.message); }
      }
      recent.unshift(...completed);
      recent.splice(10);
      refreshHistory();
      if (failed.length) message(failed.join(" · "));
      if (completed.length) {
        display(completed[0]);
        if (files.length > 1 || failed.length) {
          (failed.length ? $("error-banner") : $("history")).scrollIntoView({block:"start"});
        }
      }
    } finally {
      form.inert = $("history").inert = false;
      $("loading-banner").hidden = true;
      updateRun();
    }
  };
})();
