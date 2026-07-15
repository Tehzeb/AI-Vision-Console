/* =====================================================================
   AI VISION CONSOLE — app.js
   Vanilla JS, no build step — open with any static server / FastAPI.
   ===================================================================== */

const API = {
  health: "/api/health",
  ocr: "/api/ocr",
  detect: "/api/detect",
  digit: "/api/digit",
  tts: "/api/tts",
};

/* ----------------------------- Toasts ----------------------------- */
function toast(message, type = "info") {
  const stack = document.getElementById("toastStack");
  const el = document.createElement("div");
  el.className = `toast ${type}`;
  el.textContent = message;
  stack.appendChild(el);
  setTimeout(() => {
    el.style.transition = "opacity .3s, transform .3s";
    el.style.opacity = "0";
    el.style.transform = "translateX(20px)";
    setTimeout(() => el.remove(), 300);
  }, 4200);
}

/* ----------------------------- Theme ----------------------------- */
const themeToggle = document.getElementById("themeToggle");
const themeKnob = document.getElementById("themeKnob");

function applyTheme(theme) {
  document.documentElement.setAttribute("data-theme", theme);
  themeKnob.textContent = theme === "dark" ? "☾" : "☀";
  localStorage.setItem("aivc-theme", theme);
}

(function initTheme() {
  const saved = localStorage.getItem("aivc-theme");
  const prefersLight = window.matchMedia("(prefers-color-scheme: light)").matches;
  applyTheme(saved || (prefersLight ? "light" : "dark"));
})();

themeToggle.addEventListener("click", () => {
  const current = document.documentElement.getAttribute("data-theme");
  applyTheme(current === "dark" ? "light" : "dark");
});

/* ----------------------------- Navigation ----------------------------- */
const navItems = document.querySelectorAll(".nav-item[data-panel]");
const panels = document.querySelectorAll(".panel");
const topbarModuleName = document.getElementById("topbarModuleName");
const MODULE_NAMES = {
  "panel-ocr": "Text Recognition (OCR)",
  "panel-detect": "Object Recognition (YOLOv8)",
  "panel-digit": "Digit Recognition (Custom CNN)",
  "panel-about": "Architecture & About",
};

navItems.forEach((btn) => {
  btn.addEventListener("click", () => {
    navItems.forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    const target = btn.dataset.panel;
    panels.forEach((p) => p.classList.toggle("active", p.id === target));
    topbarModuleName.textContent = MODULE_NAMES[target] || "";
  });
});

/* ----------------------------- Health check ----------------------------- */
async function checkHealth() {
  const dot = document.getElementById("backendDot");
  const text = document.getElementById("backendStatusText");
  const digitDot = document.getElementById("digitDot");
  const digitText = document.getElementById("digitStatusText");
  const ocrDot = document.getElementById("ocrDot");
  const ocrText = document.getElementById("ocrStatusText");
  const detectDot = document.getElementById("detectDotStatus");
  const detectText = document.getElementById("detectStatusText");

  try {
    const res = await fetch(API.health);
    if (!res.ok) throw new Error("bad status");
    const data = await res.json();
    dot.className = "status-dot online";
    text.textContent = "backend online";

    if (data.digit_model_trained) {
      digitDot.className = "status-dot online";
      digitText.textContent = "digit model ready";
    } else {
      digitDot.className = "status-dot offline";
      digitText.textContent = "digit model untrained";
    }

    if (data.ocr_ready) {
      ocrDot.className = "status-dot online";
      ocrText.textContent = "OCR ready";
    } else {
      ocrDot.className = "status-dot offline";
      ocrText.textContent = "OCR loading…";
    }

    if (data.detection_ready) {
      detectDot.className = "status-dot online";
      detectText.textContent = "detector ready";
    } else {
      detectDot.className = "status-dot offline";
      detectText.textContent = "detector loading…";
    }
  } catch (e) {
    dot.className = "status-dot offline";
    text.textContent = "backend offline";
    digitDot.className = "status-dot offline";
    digitText.textContent = "digit model unknown";
    ocrDot.className = "status-dot offline";
    ocrText.textContent = "OCR unknown";
    detectDot.className = "status-dot offline";
    detectText.textContent = "detector unknown";
  }
}
checkHealth();
// poll faster right after launch (models are warming up), then settle down
let healthPolls = 0;
const healthInterval = setInterval(() => {
  checkHealth();
  healthPolls++;
  if (healthPolls === 10) {
    clearInterval(healthInterval);
    setInterval(checkHealth, 15000);
  }
}, 3000);

/* ============================================================
   Reusable image dropzone (used by OCR + Object Detection tabs)
   ============================================================ */
function setupDropzone({ dzId, inputId, runBtnId, resetBtnId, onFile }) {
  const dz = document.getElementById(dzId);
  const input = document.getElementById(inputId);
  const runBtn = document.getElementById(runBtnId);
  const resetBtn = document.getElementById(resetBtnId);
  let currentFile = null;

  const originalContent = dz.innerHTML;

  function renderPreview(file) {
    const url = URL.createObjectURL(file);
    dz.innerHTML = `
      <div class="preview-wrap">
        <img src="${url}" alt="preview" />
        <div class="reticle"><span class="tl"></span><span class="tr"></span><span class="bl"></span><span class="br"></span></div>
        <div class="scanline"></div>
      </div>`;
    runBtn.disabled = false;
  }

  function reset() {
    currentFile = null;
    dz.innerHTML = originalContent;
    bindInput();
    runBtn.disabled = true;
  }

  function bindInput() {
    const freshInput = dz.querySelector(`#${inputId}`) || document.getElementById(inputId);
    if (freshInput) {
      freshInput.addEventListener("change", (e) => {
        if (e.target.files && e.target.files[0]) handleFile(e.target.files[0]);
      });
    }
  }

  function handleFile(file) {
    if (!file.type.startsWith("image/")) {
      toast("Please choose an image file.", "error");
      return;
    }
    currentFile = file;
    renderPreview(file);
    onFile && onFile(file);
  }

  dz.addEventListener("click", (e) => {
    // don't hijack clicks after preview is showing (no input to click)
    if (!dz.querySelector("input")) return;
  });

  dz.addEventListener("dragover", (e) => { e.preventDefault(); dz.classList.add("drag-over"); });
  dz.addEventListener("dragleave", () => dz.classList.remove("drag-over"));
  dz.addEventListener("drop", (e) => {
    e.preventDefault();
    dz.classList.remove("drag-over");
    if (e.dataTransfer.files && e.dataTransfer.files[0]) handleFile(e.dataTransfer.files[0]);
  });

  bindInput();
  if (resetBtn) resetBtn.addEventListener("click", reset);

  return {
    getFile: () => currentFile,
    setScanning: (on) => dz.classList.toggle("scanning", on),
  };
}

/* ----------------------------- helper: POST image ----------------------------- */
async function postImage(url, file, extraFields = {}) {
  const fd = new FormData();
  fd.append("file", file);
  Object.entries(extraFields).forEach(([k, v]) => fd.append(k, v));
  const t0 = performance.now();
  const res = await fetch(url, { method: "POST", body: fd });
  const ms = Math.round(performance.now() - t0);
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || "Request failed");
  }
  return { data: await res.json(), ms };
}

/* ----------------------------- confidence slider ----------------------------- */
const confSlider = document.getElementById("confSlider");
const confSliderVal = document.getElementById("confSliderVal");
confSlider.addEventListener("input", () => {
  confSliderVal.textContent = parseFloat(confSlider.value).toFixed(2);
});

/* ----------------------------- quality toggle ----------------------------- */
let selectedQuality = "balanced";
const qualityButtons = document.querySelectorAll("#qualityToggle .q-opt");
qualityButtons.forEach((btn) => {
  btn.addEventListener("click", () => {
    qualityButtons.forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    selectedQuality = btn.dataset.q;
    if (selectedQuality === "accurate") {
      toast("Accurate mode may download a larger model on first use, and runs slower.", "info");
    }
  });
});

/* ============================================================
   OCR PANEL
   ============================================================ */
const ocrDz = setupDropzone({ dzId: "dzOcr", inputId: "fileOcr", runBtnId: "runOcr", resetBtnId: "resetOcr" });

document.getElementById("runOcr").addEventListener("click", async () => {
  const file = ocrDz.getFile();
  if (!file) return;
  const btn = document.getElementById("runOcr");
  btn.classList.add("loading"); btn.disabled = true;
  ocrDz.setScanning(true);

  try {
    const { data, ms } = await postImage(API.ocr, file);
    document.getElementById("ocrTiming").textContent = `${ms}ms`;
    document.getElementById("ocrResultEmpty").style.display = "none";
    document.getElementById("ocrResultBody").style.display = "block";
    document.getElementById("ocrCount").textContent = data.count;
    document.getElementById("ocrWords").textContent = data.full_text.split(/\s+/).filter(Boolean).length;
    document.getElementById("ocrText").textContent = data.full_text || "";
    window._lastOcrText = data.full_text || "";
    toast(`Detected ${data.count} text region(s).`, "success");
  } catch (e) {
    toast(e.message, "error");
  } finally {
    btn.classList.remove("loading"); btn.disabled = false;
    ocrDz.setScanning(false);
  }
});

document.getElementById("copyOcr").addEventListener("click", async () => {
  const text = window._lastOcrText || "";
  if (!text) { toast("No text to copy yet.", "error"); return; }
  await navigator.clipboard.writeText(text);
  toast("Copied to clipboard.", "success");
});

document.getElementById("speakOcr").addEventListener("click", async () => {
  const text = window._lastOcrText || "";
  if (!text) { toast("No text to read yet.", "error"); return; }
  const speakBtn = document.getElementById("speakOcr");
  speakBtn.disabled = true;
  try {
    const fd = new FormData();
    fd.append("text", text);
    const res = await fetch(API.tts, { method: "POST", body: fd });
    if (!res.ok) throw new Error("Speech synthesis failed.");
    const blob = await res.blob();
    const audio = document.getElementById("ttsAudio");
    audio.src = URL.createObjectURL(blob);
    audio.play();
  } catch (e) {
    toast(e.message, "error");
  } finally {
    speakBtn.disabled = false;
  }
});

/* ============================================================
   OBJECT DETECTION PANEL
   ============================================================ */
const detectDz = setupDropzone({ dzId: "dzDetect", inputId: "fileDetect", runBtnId: "runDetect", resetBtnId: "resetDetect" });

document.getElementById("runDetect").addEventListener("click", async () => {
  const file = detectDz.getFile();
  if (!file) return;
  const btn = document.getElementById("runDetect");
  btn.classList.add("loading"); btn.disabled = true;
  detectDz.setScanning(true);

  try {
    const { data, ms } = await postImage(API.detect, file, {
      confidence: confSlider.value,
      quality: selectedQuality,
    });
    document.getElementById("detectTiming").textContent = `${ms}ms (${data.quality_used})`;
    document.getElementById("detectResultEmpty").style.display = "none";
    document.getElementById("detectResultBody").style.display = "block";
    document.getElementById("detectCount").textContent = data.count;
    document.getElementById("detectClasses").textContent = Object.keys(data.tally || {}).length;

    // swap preview image for the annotated (boxed) version
    const img = document.querySelector("#dzDetect .preview-wrap img");
    if (img && data.annotated_image) img.src = data.annotated_image;

    const list = document.getElementById("detectList");
    list.innerHTML = "";
    (data.detections || [])
      .slice()
      .sort((a, b) => b.confidence - a.confidence)
      .forEach((d, i) => {
        const row = document.createElement("div");
        row.className = "detect-item";
        row.style.animationDelay = `${i * 40}ms`;
        row.innerHTML = `
          <span class="label">${d.label}</span>
          <div class="conf-track"><div class="conf-fill"></div></div>
          <span class="conf-val mono">${(d.confidence * 100).toFixed(1)}%</span>`;
        list.appendChild(row);
        requestAnimationFrame(() => {
          row.querySelector(".conf-fill").style.width = `${d.confidence * 100}%`;
        });
      });

    if (data.count === 0) {
      list.innerHTML = `<div class="result-empty"><div class="t1">No objects confidently detected.</div></div>`;
    }
    toast(`Detected ${data.count} object(s).`, "success");
  } catch (e) {
    toast(e.message, "error");
  } finally {
    btn.classList.remove("loading"); btn.disabled = false;
    detectDz.setScanning(false);
  }
});

/* ============================================================
   DIGIT RECOGNITION PANEL (canvas draw + upload)
   ============================================================ */
const canvas = document.getElementById("digitCanvas");
const ctx = canvas.getContext("2d");
let drawing = false;
let hasDrawing = false;

function initCanvas() {
  ctx.fillStyle = "#000";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.lineWidth = 16;
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  ctx.strokeStyle = "#fff";
}
initCanvas();

function getPos(e) {
  const rect = canvas.getBoundingClientRect();
  const point = e.touches ? e.touches[0] : e;
  return {
    x: ((point.clientX - rect.left) / rect.width) * canvas.width,
    y: ((point.clientY - rect.top) / rect.height) * canvas.height,
  };
}

function startDraw(e) {
  drawing = true; hasDrawing = true;
  const p = getPos(e);
  ctx.beginPath();
  ctx.moveTo(p.x, p.y);
  e.preventDefault();
}
function moveDraw(e) {
  if (!drawing) return;
  const p = getPos(e);
  ctx.lineTo(p.x, p.y);
  ctx.stroke();
  e.preventDefault();
}
function endDraw() { drawing = false; }

canvas.addEventListener("mousedown", startDraw);
canvas.addEventListener("mousemove", moveDraw);
window.addEventListener("mouseup", endDraw);
canvas.addEventListener("touchstart", startDraw, { passive: false });
canvas.addEventListener("touchmove", moveDraw, { passive: false });
canvas.addEventListener("touchend", endDraw);

document.getElementById("clearCanvas").addEventListener("click", () => {
  initCanvas();
  hasDrawing = false;
});

let uploadedDigitFile = null;
document.getElementById("fileDigit").addEventListener("change", (e) => {
  const file = e.target.files[0];
  if (!file) return;
  uploadedDigitFile = file;
  hasDrawing = false;
  const img = new Image();
  img.onload = () => {
    ctx.fillStyle = "#000";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    // fit image into canvas preserving aspect ratio
    const scale = Math.min(canvas.width / img.width, canvas.height / img.height);
    const w = img.width * scale, h = img.height * scale;
    ctx.drawImage(img, (canvas.width - w) / 2, (canvas.height - h) / 2, w, h);
  };
  img.src = URL.createObjectURL(file);
  toast("Image loaded onto the pad.", "success");
});

function renderDigitBars(probabilities) {
  const wrap = document.getElementById("digitBars");
  wrap.innerHTML = "";
  const top = probabilities[0].digit;
  const sorted = [...probabilities].sort((a, b) => a.digit - b.digit);
  sorted.forEach((p) => {
    const col = document.createElement("div");
    col.className = "digit-bar-col";
    const isTop = p.digit === top;
    col.innerHTML = `
      <div class="digit-bar ${isTop ? "top" : ""}" style="height:2%"></div>
      <div class="digit-bar-label ${isTop ? "top" : ""}">${p.digit}</div>`;
    wrap.appendChild(col);
    requestAnimationFrame(() => {
      col.querySelector(".digit-bar").style.height = `${Math.max(2, p.probability * 100)}%`;
    });
  });
}

document.getElementById("runDigit").addEventListener("click", async () => {
  if (!hasDrawing && !uploadedDigitFile) {
    toast("Draw a digit or upload an image first.", "error");
    return;
  }
  const btn = document.getElementById("runDigit");
  btn.classList.add("loading"); btn.disabled = true;

  try {
    let file;
    if (uploadedDigitFile && !hasDrawing) {
      file = uploadedDigitFile;
    } else {
      const blob = await new Promise((resolve) => canvas.toBlob(resolve, "image/png"));
      file = new File([blob], "digit.png", { type: "image/png" });
    }

    const { data, ms } = await postImage(API.digit, file);
    document.getElementById("digitTiming").textContent = `${ms}ms`;
    document.getElementById("digitResultEmpty").style.display = "none";
    document.getElementById("digitResultBody").style.display = "block";
    document.getElementById("digitPredicted").textContent = data.predicted_digit;
    document.getElementById("digitConfidence").textContent = `${(data.confidence * 100).toFixed(1)}%`;
    renderDigitBars(data.probabilities);
  } catch (e) {
    if (e.message && e.message.toLowerCase().includes("not found")) {
      toast("Digit model isn't trained yet — run train_digit_model.py first.", "error");
    } else {
      toast(e.message, "error");
    }
  } finally {
    btn.classList.remove("loading"); btn.disabled = false;
  }
});

/* ============================================================
   Subtle 3D tilt on hover for "tilt" cards (elite touch, cheap perf)
   ============================================================ */
document.querySelectorAll(".tilt").forEach((card) => {
  card.style.perspective = "800px";
  card.addEventListener("mousemove", (e) => {
    const r = card.getBoundingClientRect();
    const px = (e.clientX - r.left) / r.width - 0.5;
    const py = (e.clientY - r.top) / r.height - 0.5;
    card.style.transform = `rotateY(${px * 4}deg) rotateX(${-py * 4}deg)`;
  });
  card.addEventListener("mouseleave", () => {
    card.style.transform = "rotateY(0deg) rotateX(0deg)";
  });
});
