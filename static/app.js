/* RipGuard AI Frontend SPA — zero external dependencies */

const state = {
  activeTab: "live",
  beachId: "goa_calangute",
  beaches: [],
  oceanData: null,
  soundEnabled: true,
  lastSirenTs: 0,
  stream: null,
  ws: null,
  sendTimer: null,
  inFlight: false,
  lastImageResult: null,
};

const TAB_TITLES = {
  live: ["Live Beach Monitor", "Real-time rip-channel segmentation, optical drift flow & swimmer safety alerts"],
  analyze: ["Analyze Beach Media", "Upload images or videos for hybrid CV + oceanographic rip-current diagnostics"],
  ocean: ["Oceanographic Risk Engine", "Live Open-Meteo marine forecasts, physics features & what-if surf simulator"],
  alerts: ["Alerts & Configuration", "Lifeguard SOS log, fusion weights, webhook/Telegram hooks & model status"],
};

const $ = (id) => document.getElementById(id);

function levelColor(level) {
  return {
    SAFE: "#22c55e",
    LOW: "#22c55e",
    CAUTION: "#f59e0b",
    MODERATE: "#f59e0b",
    HIGH: "#f97316",
    CRITICAL: "#ef4444",
    EXTREME: "#ef4444",
  }[level] || "#00d4ff";
}

function showToast(msg, level = "INFO") {
  const wrap = $("toast-container");
  const el = document.createElement("div");
  el.className = `toast ${level}`;
  el.textContent = msg;
  wrap.appendChild(el);
  setTimeout(() => el.remove(), 4500);
}

function playSiren(level) {
  if (!state.soundEnabled) return;
  const now = Date.now();
  if (now - state.lastSirenTs < 5500) return;
  state.lastSirenTs = now;
  try {
    const ctx = new (window.AudioContext || window.webkitAudioContext)();
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = "triangle";
    osc.frequency.setValueAtTime(level === "CRITICAL" ? 880 : 620, ctx.currentTime);
    osc.frequency.linearRampToValueAtTime(level === "CRITICAL" ? 560 : 480, ctx.currentTime + 0.35);
    gain.gain.setValueAtTime(0.08, ctx.currentTime);
    gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + 0.45);
    osc.connect(gain);
    gain.connect(ctx.destination);
    osc.start();
    osc.stop(ctx.currentTime + 0.46);
  } catch {}
}

function setGlobalStatus(level, score) {
  const chip = $("global-status-chip");
  chip.className = `status-chip ${level}`;
  $("global-status-text").textContent = score != null ? `${level} • ${Math.round(score)}` : level;
}

/* ---------- Navigation ---------- */
document.querySelectorAll(".nav-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    const tab = btn.dataset.tab;
    state.activeTab = tab;
    document.querySelectorAll(".nav-btn").forEach((b) => b.classList.toggle("active", b === btn));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === `tab-${tab}`));
    const [t, s] = TAB_TITLES[tab];
    $("page-title").textContent = t;
    $("page-subtitle").textContent = s;
    if (tab === "ocean") fetchOcean();
    if (tab === "alerts") { fetchAlerts(); fetchStatus(); }
  });
});

/* ---------- Status & Beaches ---------- */
async function fetchStatus() {
  const res = await fetch("/api/status");
  const data = await res.json();
  const modeShort = data.vision.mode === "yolo_seg" ? "YOLO-Seg Active" : "Physics-CV Mode";
  $("sidebar-model-pill").textContent = modeShort;
  $("live-mode-tag").textContent = data.vision.mode === "yolo_seg" ? "YOLO-SEG" : "PHYSICS CV";

  // Populate settings form
  const s = data.settings;
  $("set-vw").value = s.vision_weight; $("set-vw-val").textContent = s.vision_weight.toFixed(2);
  $("set-ow").value = s.ocean_weight; $("set-ow-val").textContent = s.ocean_weight.toFixed(2);
  $("set-conf").value = s.rip_conf_threshold; $("set-conf-val").textContent = s.rip_conf_threshold.toFixed(2);
  $("set-webhook").value = s.webhook_url || "";
  $("set-tg-token").value = s.telegram_bot_token || "";
  $("set-tg-chat").value = s.telegram_chat_id || "";

  // Model status card
  const kv = [
    ["Vision Engine", data.vision.label],
    ["Ultralytics Installed", data.vision.ultralytics_installed ? "Yes" : "No (optional for YOLO)"],
    ["rip_seg.pt Present", data.vision.rip_model_found ? "Loaded" : "Missing (drop in models/)"],
    ["Ocean Risk Model", data.ocean_model.type],
    ["Active Beach", data.active_beach.name],
  ];
  $("model-status-details").innerHTML = kv.map(([k, v]) => `<div class="kv-row"><span>${k}</span><strong>${v}</strong></div>`).join("");
}

function renderBeachSelect(beaches, activeId) {
  state.beaches = beaches;
  state.beachId = activeId;
  const groups = {};
  for (const b of beaches) {
    const r = b.region || "Other Beaches";
    if (!groups[r]) groups[r] = [];
    groups[r].push(b);
  }
  const sel = $("beach-select");
  sel.innerHTML = Object.entries(groups)
    .map(([region, items]) => {
      const opts = items
        .map((b) => `<option value="${b.id}" ${b.id === activeId ? "selected" : ""}>${b.name}</option>`)
        .join("");
      return `<optgroup label="${region}">${opts}</optgroup>`;
    })
    .join("");
  renderSavedCustomList();
}

function renderSavedCustomList() {
  const wrap = $("saved-custom-list");
  if (!wrap) return;
  const customs = state.beaches.filter((b) => b.is_custom);
  if (!customs.length) {
    wrap.innerHTML = `<div class="muted">No custom beaches saved yet. Search above or enter coordinates to save one!</div>`;
    return;
  }
  wrap.innerHTML = customs
    .map((b) => `
      <div class="saved-item">
        <div>
          <strong>${b.name}</strong>
          <small>${Number(b.lat).toFixed(4)}, ${Number(b.lon).toFixed(4)} • Facing ${Math.round(b.shore_normal_deg)}°</small>
        </div>
        <div class="btn-row">
          <button class="btn accent small" onclick="selectCustomBeach('${b.id}')">Use</button>
          <button class="btn ghost small" onclick="removeCustomBeach('${b.id}')">Delete</button>
        </div>
      </div>`)
    .join("");
}

window.selectCustomBeach = async function (beachId) {
  state.beachId = beachId;
  $("beach-select").value = beachId;
  await fetch("/api/settings", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ active_beach_id: beachId }),
  });
  closeBeachModal();
  fetchOcean();
  showToast("Beach selected.", "INFO");
};

window.removeCustomBeach = async function (beachId) {
  const res = await fetch(`/api/beaches/custom/${encodeURIComponent(beachId)}`, { method: "DELETE" });
  const data = await res.json();
  if (data.ok) {
    renderBeachSelect(data.beaches, data.active_beach_id);
    fetchOcean();
    showToast("Custom beach removed.", "INFO");
  }
};

function openBeachModal() {
  $("beach-modal").classList.remove("hidden");
  $("beach-search-input").focus();
  renderSavedCustomList();
}
function closeBeachModal() {
  $("beach-modal").classList.add("hidden");
}

async function fetchBeaches() {
  const res = await fetch("/api/beaches");
  const data = await res.json();
  renderBeachSelect(data.beaches, data.active_beach_id);
  $("beach-select").addEventListener("change", async () => {
    state.beachId = $("beach-select").value;
    await fetch("/api/settings", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ active_beach_id: state.beachId }),
    });
    fetchOcean();
  });
}

async function searchWorldwideBeaches() {
  const q = $("beach-search-input").value.trim();
  const statusEl = $("beach-search-status");
  const resEl = $("beach-search-results");
  if (q.length < 2) {
    statusEl.textContent = "Type at least 2 characters to search.";
    return;
  }
  statusEl.textContent = `Searching "${q}"...`;
  resEl.innerHTML = "";
  try {
    const res = await fetch(`/api/beaches/search?q=${encodeURIComponent(q)}`);
    const data = await res.json();
    const list = data.results || [];
    if (!list.length) {
      statusEl.textContent = data.error || "No locations found. Try a nearby coastal city name (e.g., Goa, Puri, Miami).";
      return;
    }
    statusEl.textContent = `Found ${list.length} location(s). Click "Save & Use" to add to your dropdown:`;
    resEl.innerHTML = list.map((item, idx) => `
      <div class="search-item">
        <div>
          <strong>${item.name}</strong>
          <small>${item.lat.toFixed(4)}, ${item.lon.toFixed(4)} • Default facing ${Math.round(item.suggested_shore_deg)}°</small>
        </div>
        <div class="btn-row">
          <button class="btn primary small" data-sidx="${idx}">Save &amp; Use</button>
          <button class="btn ghost small" data-fidx="${idx}">Edit Coords</button>
        </div>
      </div>`).join("");

    resEl.querySelectorAll("[data-sidx]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const it = list[Number(btn.dataset.sidx)];
        await saveCustomBeachRecord(it.name, it.lat, it.lon, it.suggested_shore_deg);
      });
    });
    resEl.querySelectorAll("[data-fidx]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const it = list[Number(btn.dataset.fidx)];
        $("custom-beach-name").value = it.name;
        $("custom-beach-lat").value = it.lat;
        $("custom-beach-lon").value = it.lon;
        $("custom-beach-msg").textContent = "Loaded above — adjust facing angle & click Save.";
      });
    });
  } catch (err) {
    statusEl.textContent = `Search failed: ${err.message}`;
  }
}

async function saveCustomBeachRecord(name, lat, lon, shoreDeg) {
  const res = await fetch("/api/beaches/custom", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ name, lat, lon, shore_normal_deg: shoreDeg, set_active: true }),
  });
  const data = await res.json();
  if (!res.ok) {
    $("custom-beach-msg").textContent = data.error || "Could not save beach.";
    showToast(data.error || "Could not save beach.", "HIGH");
    return;
  }
  renderBeachSelect(data.beaches, data.active_beach_id);
  closeBeachModal();
  fetchOcean();
  showToast(`Added & selected: ${data.beach.name}`, "INFO");
}

function useMyLocationGPS() {
  if (!navigator.geolocation) {
    showToast("GPS geolocation is not supported in this browser.", "HIGH");
    return;
  }
  showToast("Requesting GPS location...", "INFO");
  navigator.geolocation.getCurrentPosition(
    async (pos) => {
      const lat = Number(pos.coords.latitude.toFixed(5));
      const lon = Number(pos.coords.longitude.toFixed(5));
      // Pre-fill custom form so user can save if they want
      $("custom-beach-name").value = `My Location (${lat.toFixed(2)}, ${lon.toFixed(2)})`;
      $("custom-beach-lat").value = lat;
      $("custom-beach-lon").value = lon;
      try {
        const res = await fetch(`/api/ocean?lat=${lat}&lon=${lon}`);
        const data = await res.json();
        closeBeachModal();
        // Switch to Ocean Risk tab visually without overwriting the GPS payload
        document.querySelectorAll(".nav-btn").forEach((b) => b.classList.toggle("active", b.dataset.tab === "ocean"));
        document.querySelectorAll(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === "tab-ocean"));
        $("page-title").textContent = TAB_TITLES.ocean[0];
        $("page-subtitle").textContent = TAB_TITLES.ocean[1];
        renderOceanPayload(data);
        showToast(`Loaded live marine forecast for GPS (${lat.toFixed(3)}, ${lon.toFixed(3)}). Click "+ Beach" to save it!`, "INFO");
      } catch (err) {
        showToast(`GPS forecast error: ${err.message}`, "HIGH");
      }
    },
    (err) => showToast(`GPS denied/unavailable: ${err.message}`, "HIGH"),
    { enableHighAccuracy: false, timeout: 10000 }
  );
}

$("open-beach-modal-btn").addEventListener("click", openBeachModal);
$("close-beach-modal-btn").addEventListener("click", closeBeachModal);
$("beach-modal").addEventListener("click", (e) => { if (e.target.id === "beach-modal") closeBeachModal(); });
document.addEventListener("keydown", (e) => { if (e.key === "Escape") closeBeachModal(); });
$("beach-search-btn").addEventListener("click", searchWorldwideBeaches);
$("beach-search-input").addEventListener("keydown", (e) => { if (e.key === "Enter") searchWorldwideBeaches(); });
$("use-gps-btn").addEventListener("click", useMyLocationGPS);
$("modal-gps-btn").addEventListener("click", useMyLocationGPS);
$("save-custom-beach-btn").addEventListener("click", async () => {
  const name = $("custom-beach-name").value.trim();
  const lat = Number($("custom-beach-lat").value);
  const lon = Number($("custom-beach-lon").value);
  const facing = Number($("custom-beach-facing").value);
  if (!name || Number.isNaN(lat) || Number.isNaN(lon)) {
    $("custom-beach-msg").textContent = "Enter beach name, latitude, and longitude.";
    return;
  }
  await saveCustomBeachRecord(name, lat, lon, facing);
});

/* ---------- Live Camera + WebSocket ---------- */
function updateLiveGauge(score, level) {
  const arc = $("live-gauge-arc");
  const circ = 465;
  const pct = Math.max(0, Math.min(100, score)) / 100;
  arc.style.strokeDashoffset = String(circ * (1 - pct));
  arc.style.stroke = levelColor(level);
  $("live-risk-score").textContent = Math.round(score);
  $("live-risk-level").textContent = level;
  $("live-risk-level").style.color = levelColor(level);
  setGlobalStatus(level, score);
}

async function startCamera() {
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: { ideal: "environment" }, width: { ideal: 640 }, height: { ideal: 400 } },
      audio: false,
    });
    state.stream = stream;
    const video = $("live-video");
    video.srcObject = stream;
    await video.play();

    $("live-placeholder").classList.add("hidden");
    $("live-output").classList.remove("hidden");
    $("live-hud-pill").classList.remove("hidden");
    $("start-cam-btn").classList.add("hidden");
    $("stop-cam-btn").classList.remove("hidden");

    const proto = location.protocol === "https:" ? "wss" : "ws";
    const ws = new WebSocket(`${proto}://${location.host}/ws/live`);
    state.ws = ws;

    ws.onmessage = (evt) => {
      state.inFlight = false;
      const msg = JSON.parse(evt.data);
      $("live-output").src = msg.annotated_frame;
      $("live-fps").textContent = Math.round(msg.inference_ms);
      $("live-mode-tag").textContent = msg.mode === "yolo_seg" ? "YOLO-SEG" : "PHYSICS CV";

      const f = msg.fusion;
      updateLiveGauge(f.composite_risk, f.alert_level);
      $("live-cv-score").textContent = f.components.visual_score;
      $("live-ocean-score").textContent = f.components.ocean_score;
      $("live-rip-count").textContent = msg.rip_count;
      $("live-swimmers-in-rip").textContent = msg.swimmers_in_rip;
      $("live-advisory").textContent = f.recommended_action;
      $("live-reasons").innerHTML = f.reasons.map((r) => `<li>${r}</li>`).join("");

      if (msg.alert_created) {
        showToast(`${msg.alert_created.level}: ${msg.alert_created.message}`, msg.alert_created.level);
        playSiren(msg.alert_created.level);
        fetchAlerts();
      }
    };

    ws.onclose = () => stopCamera();

    const canvas = $("capture-canvas");
    const ctx = canvas.getContext("2d");
    state.sendTimer = setInterval(() => {
      if (!state.ws || state.ws.readyState !== 1 || state.inFlight) return;
      if (video.videoWidth === 0) return;
      const scale = Math.min(1, 640 / video.videoWidth);
      canvas.width = Math.round(video.videoWidth * scale);
      canvas.height = Math.round(video.videoHeight * scale);
      ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
      const dataUrl = canvas.toDataURL("image/jpeg", 0.72);
      state.inFlight = true;
      state.ws.send(JSON.stringify({
        frame: dataUrl,
        options: {
          show_masks: $("live-mask").checked,
          show_heatmap: $("live-heatmap").checked,
          show_boxes: $("live-boxes").checked,
          show_flow: $("live-flow").checked,
          beach_id: state.beachId,
        },
      }));
    }, 260);
  } catch (err) {
    showToast(`Camera access error: ${err.message}`, "HIGH");
  }
}

function stopCamera() {
  if (state.sendTimer) { clearInterval(state.sendTimer); state.sendTimer = null; }
  if (state.ws) { try { state.ws.close(); } catch {} state.ws = null; }
  if (state.stream) { state.stream.getTracks().forEach((t) => t.stop()); state.stream = null; }
  state.inFlight = false;
  $("live-output").classList.add("hidden");
  $("live-hud-pill").classList.add("hidden");
  $("live-placeholder").classList.remove("hidden");
  $("start-cam-btn").classList.remove("hidden");
  $("stop-cam-btn").classList.add("hidden");
}

$("start-cam-btn").addEventListener("click", startCamera);
$("stop-cam-btn").addEventListener("click", stopCamera);
$("sound-toggle-btn").addEventListener("click", () => {
  state.soundEnabled = !state.soundEnabled;
  $("sound-toggle-btn").textContent = `Audio: ${state.soundEnabled ? "ON" : "OFF"}`;
});

/* ---------- Analyze Media (Image & Video) ---------- */
const dropzone = $("media-dropzone");
const mediaInput = $("media-input");
$("browse-media-btn").addEventListener("click", () => mediaInput.click());
mediaInput.addEventListener("change", () => {
  if (mediaInput.files && mediaInput.files[0]) handleMediaFile(mediaInput.files[0]);
});
dropzone.addEventListener("dragover", (e) => { e.preventDefault(); dropzone.classList.add("dragover"); });
dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
dropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropzone.classList.remove("dragover");
  if (e.dataTransfer.files && e.dataTransfer.files[0]) handleMediaFile(e.dataTransfer.files[0]);
});

$("try-sample-btn").addEventListener("click", async () => {
  const res = await fetch("/api/sample-image");
  const data = await res.json();
  const blob = await (await fetch(data.image)).blob();
  const file = new File([blob], "sample_rip_beach.jpg", { type: "image/jpeg" });
  handleMediaFile(file);
});

async function handleMediaFile(file) {
  $("image-results").classList.add("hidden");
  $("video-results").classList.add("hidden");
  $("analyze-loading").classList.remove("hidden");
  const isVideo = file.type.startsWith("video/");
  $("analyze-loading-text").textContent = isVideo
    ? "Sampling video frames, computing Farneback optical flow & hybrid risk timeline..."
    : "Segmenting rip channels, generating heatmap & fusing ocean forecast...";

  const form = new FormData();
  form.append("file", file);
  form.append("beach_id", state.beachId);

  try {
    const endpoint = isVideo ? "/api/analyze/video" : "/api/analyze/image";
    const res = await fetch(endpoint, { method: "POST", body: form });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Analysis failed");
    if (isVideo) renderVideoResults(data);
    else renderImageResults(data);
    fetchAlerts();
  } catch (err) {
    showToast(err.message, "HIGH");
  } finally {
    $("analyze-loading").classList.add("hidden");
  }
}

function renderImageResults(data) {
  state.lastImageResult = data;
  $("image-results").classList.remove("hidden");
  document.querySelectorAll(".layer-tabs .pill-btn").forEach((b) => b.classList.toggle("active", b.dataset.layer === "combined"));
  $("img-result-preview").src = data.annotated_image;
  $("download-img-btn").href = data.annotated_image;
  $("img-meta-line").textContent = `Engine: ${data.detection.mode.toUpperCase()} • ${data.detection.inference_ms} ms`;

  const f = data.fusion;
  const chip = $("img-level-chip");
  chip.className = `status-chip ${f.alert_level}`;
  chip.textContent = f.alert_level;
  setGlobalStatus(f.alert_level, f.composite_risk);

  $("img-composite-score").textContent = Math.round(f.composite_risk);
  $("img-composite-score").style.color = levelColor(f.alert_level);
  $("img-visual-score").textContent = data.detection.visual_score;
  $("img-ocean-score").textContent = data.ocean.score;
  $("img-coverage").textContent = `${data.detection.mask_coverage_pct}%`;
  $("img-rip-count").textContent = data.detection.rip_count;
  $("img-swimmer-rip").textContent = data.detection.swimmers_in_rip;
  $("img-advisory").textContent = f.recommended_action;
  $("img-reasons").innerHTML = f.reasons.map((r) => `<li>${r}</li>`).join("");

  if (data.alert_created) {
    showToast(`${data.alert_created.level} alert logged!`, data.alert_created.level);
    playSiren(data.alert_created.level);
  }
}

document.querySelectorAll(".layer-tabs .pill-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    if (!state.lastImageResult) return;
    document.querySelectorAll(".layer-tabs .pill-btn").forEach((b) => b.classList.toggle("active", b === btn));
    const map = {
      combined: state.lastImageResult.annotated_image,
      mask: state.lastImageResult.mask_image,
      heatmap: state.lastImageResult.heatmap_image,
      original: state.lastImageResult.original_image,
    };
    $("img-result-preview").src = map[btn.dataset.layer];
  });
});

function renderVideoResults(data) {
  $("video-results").classList.remove("hidden");
  const s = data.summary;
  const chip = $("vid-level-chip");
  chip.className = `status-chip ${s.peak_alert_level}`;
  chip.textContent = s.peak_alert_level;
  setGlobalStatus(s.peak_alert_level, s.peak_composite_risk);

  $("vid-peak-img").src = data.peak_frame.annotated_image;
  $("vid-peak-risk").textContent = Math.round(s.peak_composite_risk);
  $("vid-avg-risk").textContent = Math.round(s.avg_composite_risk);
  $("vid-avg-flow").textContent = Math.round(s.avg_flow_strength);
  $("vid-peak-time").textContent = `${data.peak_frame.time_s}s`;
  $("vid-meta-line").textContent = `${data.video_meta.sampled_frames} sampled • ${data.video_meta.duration_s}s`;
  $("vid-advisory").textContent = data.peak_frame.fusion.recommended_action;

  renderLineChart(
    "vid-timeline-chart",
    data.timeline.map((t) => `${t.time_s}s`),
    [
      { name: "Composite Risk", color: "#ef4444", values: data.timeline.map((t) => t.composite_risk) },
      { name: "Optical Flow", color: "#00d4ff", values: data.timeline.map((t) => t.flow_strength) },
    ],
    100
  );
}

/* ---------- Ocean Risk ---------- */
function renderOceanPayload(data) {
  state.oceanData = data;
  $("ocean-beach-name").textContent = data.beach_name;
  $("ocean-source-label").textContent = data.warning || `Live feed: ${data.source} (${data.lat.toFixed(2)}, ${data.lon.toFixed(2)})`;

  const r = data.risk;
  const raw = data.raw_current;
  $("o-risk-score").textContent = Math.round(r.score);
  $("o-risk-score").style.color = levelColor(r.level);
  $("o-risk-level").textContent = r.level;
  $("o-wave-h").textContent = raw.wave_height_m != null ? Number(raw.wave_height_m).toFixed(2) : "--";
  $("o-wave-p").textContent = raw.wave_period_s != null ? Number(raw.wave_period_s).toFixed(1) : "--";
  $("o-swell-h").textContent = raw.swell_wave_height_m != null ? Number(raw.swell_wave_height_m).toFixed(2) : "--";
  $("o-wind-s").textContent = raw.wind_speed_ms != null ? Number(raw.wind_speed_ms).toFixed(1) : "--";
  $("o-flux").textContent = Number(r.features.wave_energy_flux).toFixed(1);
  $("o-model-tag").textContent = r.model_used.toUpperCase().replace(/_/g, " ");
  $("ocean-advisory").textContent = r.advisory;

  const maxPts = Math.max(1, ...Object.values(r.contributions));
  $("ocean-contrib-bars").innerHTML = Object.entries(r.contributions)
    .map(([k, v]) => `
      <div>
        <div class="bar-item-top"><span>${k}</span><strong>+${v.toFixed(1)}</strong></div>
        <div class="bar-track"><div class="bar-fill" style="width:${Math.min(100, (v / maxPts) * 100)}%"></div></div>
      </div>`)
    .join("");

  renderLineChart(
    "ocean-forecast-chart",
    data.forecast_24h.map((p) => (p.time.includes("T") ? p.time.split("T")[1] : p.time)),
    [{ name: "Rip Risk (0-100)", color: "#f97316", values: data.forecast_24h.map((p) => p.risk_score) }],
    100
  );
}

async function fetchOcean() {
  try {
    const res = await fetch(`/api/ocean?beach_id=${encodeURIComponent(state.beachId)}`);
    const data = await res.json();
    renderOceanPayload(data);
  } catch (err) {
    showToast(`Ocean API error: ${err.message}`, "HIGH");
  }
}

$("refresh-ocean-btn").addEventListener("click", fetchOcean);

["wh", "wp", "ws", "tide"].forEach((k) => {
  $(`sim-${k}`).addEventListener("input", () => {
    const units = { wh: " m", wp: " s", ws: " m/s", tide: "" };
    $(`sim-${k}-val`).textContent = $(`sim-${k}`).value + units[k];
  });
});

$("sim-run-btn").addEventListener("click", async () => {
  const res = await fetch("/api/ocean/simulate", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      wave_height_m: Number($("sim-wh").value),
      wave_period_s: Number($("sim-wp").value),
      wind_speed_ms: Number($("sim-ws").value),
      tide_stage: Number($("sim-tide").value),
    }),
  });
  const data = await res.json();
  const r = data.risk;
  $("sim-result").innerHTML = `<strong style="color:${levelColor(r.level)}">${r.level} (${Math.round(r.score)}/100)</strong> — ${r.advisory}`;
});

/* ---------- Reusable SVG Line Chart ---------- */
function renderLineChart(containerId, labels, seriesList, yMax = 100) {
  const W = 620, H = 210, padL = 36, padR = 14, padT = 18, padB = 28;
  const innerW = W - padL - padR, innerH = H - padT - padB;
  const n = Math.max(2, labels.length);
  const xAt = (i) => padL + (i / (n - 1)) * innerW;
  const yAt = (v) => padT + innerH - (Math.max(0, Math.min(yMax, v)) / yMax) * innerH;

  const grid = [0, 25, 50, 75, 100]
    .map((v) => `<line x1="${padL}" y1="${yAt(v)}" x2="${W - padR}" y2="${yAt(v)}" stroke="rgba(255,255,255,0.08)" />
                 <text x="${padL - 6}" y="${yAt(v) + 4}" text-anchor="end" fill="#8ea9c4" font-size="10">${v}</text>`)
    .join("");

  const step = Math.max(1, Math.floor(labels.length / 6));
  const xLabels = labels
    .map((lbl, i) => (i % step === 0 || i === labels.length - 1)
      ? `<text x="${xAt(i)}" y="${H - 8}" text-anchor="middle" fill="#8ea9c4" font-size="10">${lbl}</text>`
      : "")
    .join("");

  const lines = seriesList
    .map((s) => {
      const pts = s.values.map((v, i) => `${xAt(i).toFixed(1)},${yAt(v).toFixed(1)}`).join(" ");
      return `<polyline fill="none" stroke="${s.color}" stroke-width="2.4" stroke-linejoin="round" points="${pts}" />`;
    })
    .join("");

  const legend = seriesList
    .map((s, idx) => `<g transform="translate(${padL + idx * 140}, 10)">
      <rect width="10" height="4" rx="2" fill="${s.color}" y="-5"/>
      <text x="14" y="0" fill="#cfe0f2" font-size="10">${s.name}</text>
    </g>`)
    .join("");

  $(containerId).innerHTML = `<svg viewBox="0 0 ${W} ${H}">${grid}${lines}${xLabels}${legend}</svg>`;
}

/* ---------- Alerts & SOS ---------- */
async function fetchAlerts() {
  const res = await fetch("/api/alerts");
  const data = await res.json();
  const list = data.alerts || [];
  const unread = list.filter((a) => !a.acknowledged).length;
  const badge = $("alert-badge");
  badge.textContent = String(unread);
  badge.classList.toggle("hidden", unread === 0);

  if (!list.length) {
    $("alerts-tbody").innerHTML = `<tr><td colspan="5" class="muted center-text">No alerts recorded yet.</td></tr>`;
    return;
  }
  $("alerts-tbody").innerHTML = list.map((a) => {
    const dt = new Date(a.created_at * 1000).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
    return `<tr>
      <td>${dt}</td>
      <td><span class="status-chip ${a.level}">${a.level}</span></td>
      <td><strong>${Math.round(a.composite_risk)}</strong></td>
      <td>${a.beach}<br><span class="muted">${a.source}</span></td>
      <td>${a.acknowledged
        ? `<span class="muted">Ack</span>`
        : `<button class="btn ghost small" onclick="ackAlert(${a.id})">Ack</button>`}</td>
    </tr>`;
  }).join("");
}

window.ackAlert = async function (id) {
  await fetch(`/api/alerts/${id}/ack`, { method: "POST" });
  fetchAlerts();
};

async function triggerSOS() {
  if (!confirm("Dispatch CRITICAL SOS lifeguard alert right now?")) return;
  const res = await fetch("/api/alerts/sos", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ beach_id: state.beachId }),
  });
  const data = await res.json();
  if (data.ok) {
    playSiren("CRITICAL");
    showToast("CRITICAL SOS dispatched to Alert Center!", "CRITICAL");
    fetchAlerts();
  }
}

$("sidebar-sos-btn").addEventListener("click", triggerSOS);
$("topbar-sos-btn").addEventListener("click", triggerSOS);
$("clear-alerts-btn").addEventListener("click", async () => {
  await fetch("/api/alerts", { method: "DELETE" });
  fetchAlerts();
});

$("reload-models-btn").addEventListener("click", async () => {
  await fetch("/api/models/reload", { method: "POST" });
  await fetchStatus();
  showToast("Models reloaded.", "INFO");
});

/* ---------- Settings Sliders ---------- */
[["set-vw", "set-vw-val"], ["set-ow", "set-ow-val"], ["set-conf", "set-conf-val"]].forEach(([inp, lbl]) => {
  $(inp).addEventListener("input", () => { $(lbl).textContent = Number($(inp).value).toFixed(2); });
});

$("save-settings-btn").addEventListener("click", async () => {
  await fetch("/api/settings", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      vision_weight: Number($("set-vw").value),
      ocean_weight: Number($("set-ow").value),
      rip_conf_threshold: Number($("set-conf").value),
      webhook_url: $("set-webhook").value.trim(),
      telegram_bot_token: $("set-tg-token").value.trim(),
      telegram_chat_id: $("set-tg-chat").value.trim(),
    }),
  });
  $("settings-save-msg").textContent = "Settings saved successfully.";
  showToast("Configuration updated.", "INFO");
});

/* ---------- Boot ---------- */
(async function init() {
  await fetchBeaches();
  await fetchStatus();
  await fetchOcean();
  await fetchAlerts();
})();
