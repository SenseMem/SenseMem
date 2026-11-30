const $ = (id) => document.getElementById(id);

const wsDot = $("ws-dot");
const modelPill = $("model-pill");
const embedPill = $("embed-pill");
const livePill = $("live-pill");
const settlePill = $("settle-pill");
const vadBadge = $("vad-badge");
const camVideo = $("cam-video");
const camPlaceholder = $("cam-placeholder");
const captureCanvas = $("capture-canvas");
const visionSummary = $("vision-summary");
const visionLatency = $("vision-latency");
const motionLabel = $("motion-label");
const audioMeter = $("audio-meter");
const motionMeter = $("motion-meter");
const btnStartAv = $("btn-start-av");
const btnSnap = $("btn-snap");
const btnTts = $("btn-tts");
const btnCompact = $("btn-compact");
const memFilter = $("mem-filter");
const interimBox = $("interim-box");
const interimText = $("interim-text");
const chatLog = $("chat-log");
const textForm = $("text-form");
const textInput = $("text-input");

const recallTrigger = $("recall-trigger");
const recallLatency = $("recall-latency");
const recallCache = $("recall-cache");
const recallCount = $("recall-count");
const recallQuery = $("recall-query");
const recallList = $("recall-list");
const memCount = $("mem-count");
const memList = $("mem-list");

let ws = null;
let mediaStream = null;
let audioCtx = null;
let analyser = null;
let speechRec = null;
let frameTimer = null;
let vadTimer = null;
let prevLuma = null;
let avActive = false;
let isSpeaking = false;
let ttsEnabled = true;
let cachedMemories = [];
const activeTurnNodes = new Map();

const TRIGGER_LABELS = {
  visual_prewarm: "视觉预热 (开口前)",
  vad_start: "起音触发 (VAD)",
  mid_speech: "边说边查 (Mid-Speech)",
  final: "最终确认 (Final)",
  manual: "手动检索",
};

function sendWs(payload) {
  if (ws && ws.readyState === WebSocket.OPEN) {
    ws.send(JSON.stringify(payload));
  }
}

function connectWs() {
  const proto = location.protocol === "https:" ? "wss:" : "ws:";
  ws = new WebSocket(`${proto}//${location.host}/ws/live`);
  ws.onopen = () => {
    wsDot.classList.add("online");
  };
  ws.onclose = () => {
    wsDot.classList.remove("online");
    setTimeout(connectWs, 1500);
  };
  ws.onmessage = (event) => {
    const msg = JSON.parse(event.data);
    handleServerMessage(msg);
  };
}

async function loadConfig() {
  try {
    const res = await fetch("/api/config");
    const data = await res.json();
    modelPill.textContent = `模型: ${data.chat_model}`;
    embedPill.textContent = `检索: ${data.embedding_mode}`;
  } catch {
    modelPill.textContent = "配置加载失败";
  }
}

function handleServerMessage(msg) {
  if (msg.type === "vision_state") {
    visionSummary.textContent = msg.summary || "摄像头观察中...";
    visionLatency.textContent = `视觉分析：${msg.vision_ms} ms`;
    if (!isSpeaking) {
      vadBadge.textContent = "PRE-WARMED";
      vadBadge.className = "vad-badge warm";
    }
    return;
  }

  if (msg.type === "recall") {
    renderRecall(msg);
    return;
  }

  if (msg.type === "memory_state") {
    renderMemoryState(msg);
    return;
  }

  if (msg.type === "assistant_start") {
    appendUserMessage(msg.user_text);
    const node = createAssistantMessage(msg.turn_id, msg.recall_ms, msg.cache_hit);
    activeTurnNodes.set(msg.turn_id, node);
    return;
  }

  if (msg.type === "assistant_delta") {
    const node = activeTurnNodes.get(msg.turn_id);
    if (node) {
      node.body.textContent += msg.delta;
      chatLog.scrollTop = chatLog.scrollHeight;
    }
    return;
  }

  if (msg.type === "assistant_done") {
    activeTurnNodes.delete(msg.turn_id);
    if (ttsEnabled && msg.text && "speechSynthesis" in window) {
      window.speechSynthesis.cancel();
      const utt = new SpeechSynthesisUtterance(msg.text);
      utt.lang = "zh-CN";
      window.speechSynthesis.speak(utt);
    }
    return;
  }
}

function renderRecall(msg) {
  recallTrigger.textContent = TRIGGER_LABELS[msg.trigger] || msg.trigger;
  recallTrigger.className = msg.cache_hit ? "trigger-badge hit" : "trigger-badge";
  recallLatency.textContent = `${msg.latency_ms} ms`;
  recallCache.textContent = msg.cache_hit ? "0ms 缓存命中" : "实时检索";
  const hits = msg.hits || [];
  recallCount.textContent = String(hits.length);
  recallQuery.textContent = msg.query || "--";
  renderCardList(recallList, hits, "暂无相关记忆命中");
}

function renderMemoryState(msg) {
  livePill.textContent = `LiveWindow: ${msg.live_chunks} chunks`;
  settlePill.textContent = `异步沉降队列: ${msg.pending_captures}`;
  cachedMemories = msg.memories || [];
  renderFilteredMemories();
}

function renderFilteredMemories() {
  const filter = memFilter.value;
  const items =
    filter === "all"
      ? cachedMemories
      : cachedMemories.filter((item) => item.source === filter);
  memCount.textContent = String(items.length);
  renderCardList(memList, items, "暂无持久化记忆");
}

function renderCardList(container, items, emptyText) {
  container.innerHTML = "";
  if (!items.length) {
    const empty = document.createElement("div");
    empty.className = "empty-tip";
    empty.textContent = emptyText;
    container.appendChild(empty);
    return;
  }
  for (const item of items) {
    const card = document.createElement("div");
    card.className = `mem-card${item.is_live ? " is-live" : ""}`;
    if (item.asset_url) {
      const img = document.createElement("img");
      img.className = "mem-thumb";
      img.src = item.asset_url;
      img.alt = "原图证据";
      card.appendChild(img);
    }
    const body = document.createElement("div");
    body.className = "mem-body";

    const text = document.createElement("div");
    text.className = "mem-text";
    text.textContent = item.content;
    body.appendChild(text);

    const tags = document.createElement("div");
    tags.className = "mem-tags";
    if (item.is_live) {
      tags.appendChild(makeChip("LIVE 热窗", "chip chip-live"));
    }
    if (item.memory_type) {
      tags.appendChild(makeChip(item.memory_type, "chip"));
    }
    if (typeof item.score === "number") {
      tags.appendChild(makeChip(`score ${item.score.toFixed(2)}`, "chip"));
    }
    if (item.source) {
      tags.appendChild(makeChip(item.source, "chip"));
    }
    body.appendChild(tags);
    card.appendChild(body);
    container.appendChild(card);
  }
}

function makeChip(text, cls) {
  const span = document.createElement("span");
  span.className = cls;
  span.textContent = text;
  return span;
}

function clearChatPlaceholder() {
  const tip = chatLog.querySelector(".empty-tip");
  if (tip) tip.remove();
}

function appendUserMessage(text) {
  clearChatPlaceholder();
  const div = document.createElement("div");
  div.className = "msg msg-user";
  div.textContent = text;
  chatLog.appendChild(div);
  chatLog.scrollTop = chatLog.scrollHeight;
}

function createAssistantMessage(turnId, recallMs, cacheHit) {
  clearChatPlaceholder();
  const div = document.createElement("div");
  div.className = "msg msg-assistant";
  div.dataset.turnId = turnId;
  const meta = document.createElement("div");
  meta.className = "msg-meta";
  meta.textContent = cacheHit
    ? "⚡ 0ms 复用预取记忆"
    : `🔎 召回耗时 ${recallMs} ms`;
  const body = document.createElement("div");
  div.appendChild(meta);
  div.appendChild(body);
  chatLog.appendChild(div);
  chatLog.scrollTop = chatLog.scrollHeight;
  return { root: div, body };
}

// ---------------- Audio + Video Capture & Local VAD ----------------

async function toggleAv() {
  if (avActive) {
    stopAv();
    return;
  }
  try {
    mediaStream = await navigator.mediaDevices.getUserMedia({
      video: { width: 640, height: 360, facingMode: "user" },
      audio: { echoCancellation: true, noiseSuppression: true },
    });
  } catch (err) {
    alert(`无法打开摄像头/麦克风：${err.message}`);
    return;
  }

  avActive = true;
  camVideo.srcObject = mediaStream;
  camPlaceholder.hidden = true;
  btnStartAv.textContent = "停止音视频";
  btnSnap.disabled = false;

  startLocalVad(mediaStream);
  startSpeechRecognition();
  frameTimer = setInterval(() => captureAndSendFrame(false), 1200);
  setTimeout(() => captureAndSendFrame(true), 600);
}

function stopAv() {
  avActive = false;
  if (frameTimer) clearInterval(frameTimer);
  if (vadTimer) clearInterval(vadTimer);
  frameTimer = null;
  vadTimer = null;
  if (speechRec) {
    try {
      speechRec.onend = null;
      speechRec.stop();
    } catch {}
    speechRec = null;
  }
  if (audioCtx) {
    audioCtx.close();
    audioCtx = null;
  }
  if (mediaStream) {
    mediaStream.getTracks().forEach((t) => t.stop());
    mediaStream = null;
  }
  camVideo.srcObject = null;
  camPlaceholder.hidden = false;
  btnStartAv.textContent = "开启音视频";
  btnSnap.disabled = true;
  vadBadge.textContent = "IDLE";
  vadBadge.className = "vad-badge";
  audioMeter.style.width = "0%";
  motionMeter.style.width = "0%";
}

function captureAndSendFrame(force) {
  if (!avActive || camVideo.readyState < 2) return;
  const w = 320;
  const h = 180;
  captureCanvas.width = w;
  captureCanvas.height = h;
  const ctx = captureCanvas.getContext("2d", { willReadFrequently: true });
  ctx.drawImage(camVideo, 0, 0, w, h);

  const imgData = ctx.getImageData(0, 0, w, h).data;
  const luma = new Uint8Array(w * h);
  let diffSum = 0;
  for (let i = 0, p = 0; i < luma.length; i++, p += 4) {
    const y = (imgData[p] * 77 + imgData[p + 1] * 150 + imgData[p + 2] * 29) >> 8;
    luma[i] = y;
    if (prevLuma) diffSum += Math.abs(y - prevLuma[i]);
  }
  const motion = prevLuma ? diffSum / (luma.length * 255) : 1.0;
  prevLuma = luma;

  const pct = Math.min(100, Math.round(motion * 400));
  motionMeter.style.width = `${pct}%`;
  motionLabel.textContent = `画面变化：${pct}%`;

  const jpeg = captureCanvas.toDataURL("image/jpeg", 0.72);
  sendWs({ type: "video_frame", jpeg, motion, force });
}

function startLocalVad(stream) {
  audioCtx = new AudioContext();
  const source = audioCtx.createMediaStreamSource(stream);
  analyser = audioCtx.createAnalyser();
  analyser.fftSize = 512;
  source.connect(analyser);
  const buf = new Uint8Array(analyser.fftSize);
  let silentFrames = 0;

  vadTimer = setInterval(() => {
    analyser.getByteTimeDomainData(buf);
    let sum = 0;
    for (let i = 0; i < buf.length; i++) {
      const v = (buf[i] - 128) / 128;
      sum += v * v;
    }
    const rms = Math.sqrt(sum / buf.length);
    const pct = Math.min(100, Math.round(rms * 380));
    audioMeter.style.width = `${pct}%`;

    if (rms > 0.045) {
      silentFrames = 0;
      if (!isSpeaking) {
        isSpeaking = true;
        vadBadge.textContent = "SPEAKING";
        vadBadge.className = "vad-badge speaking";
        if ("speechSynthesis" in window) window.speechSynthesis.cancel();
        sendWs({ type: "vad_start" });
      }
    } else if (isSpeaking) {
      silentFrames++;
      if (silentFrames > 14) {
        isSpeaking = false;
        vadBadge.textContent = "PRE-WARMED";
        vadBadge.className = "vad-badge warm";
      }
    }
  }, 80);
}

function startSpeechRecognition() {
  const SpeechRec = window.SpeechRecognition || window.webkitSpeechRecognition;
  if (!SpeechRec) return;
  speechRec = new SpeechRec();
  speechRec.lang = "zh-CN";
  speechRec.continuous = true;
  speechRec.interimResults = true;

  speechRec.onresult = (event) => {
    let interim = "";
    for (let i = event.resultIndex; i < event.results.length; i++) {
      const res = event.results[i];
      const text = res[0].transcript.trim();
      if (!text) continue;
      if (res.isFinal) {
        interimBox.hidden = true;
        interimText.textContent = "";
        sendWs({ type: "speech_final", text });
      } else {
        interim += text;
      }
    }
    if (interim) {
      interimBox.hidden = false;
      interimText.textContent = interim;
      sendWs({ type: "speech_partial", text: interim });
    }
  };

  speechRec.onend = () => {
    if (avActive) {
      try {
        speechRec.start();
      } catch {}
    }
  };
  try {
    speechRec.start();
  } catch {}
}

// ---------------- UI Interactions ----------------

btnStartAv.addEventListener("click", toggleAv);
btnSnap.addEventListener("click", () => captureAndSendFrame(true));
btnTts.addEventListener("click", () => {
  ttsEnabled = !ttsEnabled;
  btnTts.textContent = `语音播报: ${ttsEnabled ? "开" : "关"}`;
  if (!ttsEnabled && "speechSynthesis" in window) {
    window.speechSynthesis.cancel();
  }
});

memFilter.addEventListener("change", renderFilteredMemories);

btnCompact.addEventListener("click", async () => {
  btnCompact.disabled = true;
  try {
    await fetch("/api/compact", { method: "POST" });
  } finally {
    btnCompact.disabled = false;
  }
});

textInput.addEventListener("input", () => {
  const val = textInput.value.trim();
  if (val.length >= 2) {
    vadBadge.textContent = "SPEAKING";
    vadBadge.className = "vad-badge speaking";
    sendWs({ type: "speech_partial", text: val });
  }
});

textForm.addEventListener("submit", (e) => {
  e.preventDefault();
  const val = textInput.value.trim();
  if (!val) return;
  textInput.value = "";
  vadBadge.textContent = "PRE-WARMED";
  vadBadge.className = "vad-badge warm";
  sendWs({ type: "speech_final", text: val });
});

loadConfig();
connectWs();
