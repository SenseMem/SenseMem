const $ = (id) => document.getElementById(id);

const wsDot = $("ws-dot");
const modelPill = $("model-pill");
const embedPill = $("embed-pill");
const streamPill = $("stream-pill");
const livePill = $("live-pill");
const settlePill = $("settle-pill");
const vadBadge = $("vad-badge");
const camVideo = $("cam-video");
const camPlaceholder = $("cam-placeholder");
const recIndicator = $("rec-indicator");
const recLabel = $("rec-label");
const captureCanvas = $("capture-canvas");
const visionSummary = $("vision-summary");
const visionLatency = $("vision-latency");
const motionLabel = $("motion-label");
const audioMeter = $("audio-meter");
const motionMeter = $("motion-meter");
const btnStartAv = $("btn-start-av");
const btnFlushClip = $("btn-flush-clip");
const btnTts = $("btn-tts");
const btnCompact = $("btn-compact");
const btnClear = $("btn-clear");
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

const zoomDialog = $("zoom-dialog");
const zoomMeta = $("zoom-meta");
const zoomFrames = $("zoom-frames");
const btnCloseZoom = $("btn-close-zoom");

const CLIP_MS = 3000;

let ws = null;
let mediaStream = null;
let audioCtx = null;
let analyser = null;
let speechRec = null;
let speechRecorder = null;
let speechAudioChunks = [];
let recorder = null;
let clipTimer = null;
let motionTimer = null;
let vadTimer = null;
let prevLuma = null;
let clipPeakMotion = 0.0;
let clipForceNext = false;
let clipStartedAt = 0;
let avActive = false;
let isSpeaking = false;
let ttsEnabled = true;
let cachedMemories = [];
const activeTurnNodes = new Map();

const TRIGGER_LABELS = {
  video_prewarm: "视频流预热 (开口前)",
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
  if (msg.type === "stream_stats") {
    const track = msg.has_audio ? "音+视" : "视频";
    streamPill.textContent = `${track}流: ${msg.clip_count} 段 (${msg.clip_kb} KB)`;
    return;
  }

  if (msg.type === "vision_state") {
    visionSummary.textContent = msg.summary || "连续视频流观察中...";
    visionLatency.textContent = `视频理解：${msg.vision_ms} ms`;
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
  if (typeof msg.clip_count === "number" && msg.clip_count > 0) {
    streamPill.textContent = `视频流: ${msg.clip_count} 段`;
  }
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
  renderCardList(memList, items, "暂无持久化视频记忆");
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
      if (item.asset_media_type && item.asset_media_type.startsWith("video/")) {
        const vid = document.createElement("video");
        vid.className = "mem-thumb";
        vid.src = item.asset_url;
        vid.controls = true;
        vid.muted = true;
        vid.playsInline = true;
        vid.preload = "metadata";
        card.appendChild(vid);
      } else {
        const img = document.createElement("img");
        img.className = "mem-thumb";
        img.src = item.asset_url;
        img.alt = "原图证据";
        card.appendChild(img);
      }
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
    if (
      item.id &&
      (item.is_live || (item.asset_media_type && item.asset_media_type.startsWith("video/")))
    ) {
      const zoomBtn = document.createElement("button");
      zoomBtn.className = "btn-zoom";
      zoomBtn.textContent = "🔍 Zoom-In 拆帧";
      zoomBtn.addEventListener("click", () => openZoomIn(item.id, item.content));
      tags.appendChild(zoomBtn);
    }
    body.appendChild(tags);
    card.appendChild(body);
    container.appendChild(card);
  }
}

async function openZoomIn(eventId, label) {
  zoomMeta.textContent = `正在对 ${eventId} 执行 SenseMem PyAV 高帧率抽帧...`;
  zoomFrames.innerHTML = "";
  zoomDialog.showModal();
  try {
    const res = await fetch(`/api/events/${encodeURIComponent(eventId)}/zoom`, {
      method: "POST",
    });
    if (!res.ok) {
      zoomMeta.textContent = `拆帧失败 (${res.status})`;
      return;
    }
    const data = await res.json();
    const frames = data.frames || [];
    zoomMeta.textContent = `${label.slice(0, 48)} · Tier: ${data.retention_tier} · 共 ${frames.length} 帧`;
    if (!frames.length) {
      zoomFrames.innerHTML = '<div class="empty-tip">该事件没有可拆帧的视频轨道</div>';
      return;
    }
    for (const url of frames) {
      const img = document.createElement("img");
      img.src = url;
      img.alt = "Zoom-In 关键帧";
      zoomFrames.appendChild(img);
    }
  } catch (err) {
    zoomMeta.textContent = `拆帧出错: ${err.message}`;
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

// ---------------- Continuous Video Stream (MediaRecorder) + Local VAD ----------------

function pickSupportedVideoMime() {
  const candidates = [
    "video/mp4;codecs=avc1.42E01E,mp4a.40.2",
    "video/mp4",
    "video/webm;codecs=vp8,opus",
    "video/webm",
  ];
  for (const mime of candidates) {
    if (typeof MediaRecorder !== "undefined" && MediaRecorder.isTypeSupported(mime)) {
      return mime;
    }
  }
  return "";
}

async function toggleAv() {
  if (avActive) {
    stopAv();
    return;
  }
  if (!window.isSecureContext || !navigator.mediaDevices?.getUserMedia) {
    alert(
      "浏览器禁止在非 HTTPS 的远程 IP 页面调用摄像头/麦克风。\n\n" +
        "请在 Mac 终端使用 SSH 端口转发：\n" +
        `ssh -L ${location.port || 8787}:127.0.0.1:${location.port || 8787} <user>@<server>\n` +
        `然后用 http://localhost:${location.port || 8787} 打开即可。`,
    );
    return;
  }
  try {
    mediaStream = await navigator.mediaDevices.getUserMedia({
      video: { width: 480, height: 270, frameRate: 15, facingMode: "user" },
      audio: { echoCancellation: true, noiseSuppression: true },
    });
  } catch (err) {
    alert(`无法打开摄像头/麦克风：${err.message}`);
    return;
  }

  avActive = true;
  camVideo.srcObject = mediaStream;
  camPlaceholder.hidden = true;
  recIndicator.hidden = false;
  btnStartAv.textContent = "停止音视频流";
  btnFlushClip.disabled = false;

  startLocalVad(mediaStream);
  startSpeechRecognition();
  startMotionSampler();
  startNextVideoClip(true);
}

function startNextVideoClip(forceFirst) {
  if (!avActive || !mediaStream) return;
  const mime = pickSupportedVideoMime();
  const options = mime
    ? { mimeType: mime, videoBitsPerSecond: 450_000, audioBitsPerSecond: 64_000 }
    : { videoBitsPerSecond: 450_000 };

  let rec;
  try {
    rec = new MediaRecorder(mediaStream, options);
  } catch {
    rec = new MediaRecorder(mediaStream);
  }
  recorder = rec;
  const chunks = [];
  clipStartedAt = performance.now();
  clipPeakMotion = 0.0;
  if (forceFirst) clipForceNext = true;

  recLabel.textContent = `REC ${mime.includes("mp4") ? "MP4" : "WebM"} 连续流`;

  rec.ondataavailable = (ev) => {
    if (ev.data && ev.data.size > 0) chunks.push(ev.data);
  };

  rec.onstop = () => {
    const durationMs = Math.max(500, Math.round(performance.now() - clipStartedAt));
    const motion = clipPeakMotion;
    const force = clipForceNext;
    clipForceNext = false;

    if (chunks.length > 0) {
      const blob = new Blob(chunks, { type: rec.mimeType || mime || "video/webm" });
      const reader = new FileReader();
      reader.onloadend = () => {
        if (typeof reader.result === "string") {
          sendWs({
            type: "video_clip",
            data: reader.result,
            media_type: blob.type || "video/webm",
            duration_ms: durationMs,
            motion,
            force,
          });
        }
      };
      reader.readAsDataURL(blob);
    }

    if (avActive) {
      startNextVideoClip(false);
    }
  };

  rec.start();
  if (clipTimer) clearTimeout(clipTimer);
  clipTimer = setTimeout(() => {
    if (rec.state === "recording") rec.stop();
  }, CLIP_MS);
}

function flushCurrentClipNow() {
  if (!avActive || !recorder || recorder.state !== "recording") return;
  clipForceNext = true;
  if (clipTimer) clearTimeout(clipTimer);
  recorder.stop();
}

function stopAv() {
  avActive = false;
  if (clipTimer) clearTimeout(clipTimer);
  if (motionTimer) clearInterval(motionTimer);
  if (vadTimer) clearInterval(vadTimer);
  clipTimer = null;
  motionTimer = null;
  vadTimer = null;
  if (recorder && recorder.state !== "inactive") {
    try {
      recorder.onstop = null;
      recorder.stop();
    } catch {}
  }
  recorder = null;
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
  recIndicator.hidden = true;
  btnStartAv.textContent = "开启音视频流";
  btnFlushClip.disabled = true;
  vadBadge.textContent = "IDLE";
  vadBadge.className = "vad-badge";
  audioMeter.style.width = "0%";
  motionMeter.style.width = "0%";
}

function startMotionSampler() {
  motionTimer = setInterval(() => {
    if (!avActive || camVideo.readyState < 2) return;
    const w = 160;
    const h = 90;
    captureCanvas.width = w;
    captureCanvas.height = h;
    const ctx = captureCanvas.getContext("2d", { willReadFrequently: true });
    ctx.drawImage(camVideo, 0, 0, w, h);
    const data = ctx.getImageData(0, 0, w, h).data;
    const luma = new Uint8Array(w * h);
    let diffSum = 0;
    for (let i = 0, p = 0; i < luma.length; i++, p += 4) {
      const y = (data[p] * 77 + data[p + 1] * 150 + data[p + 2] * 29) >> 8;
      luma[i] = y;
      if (prevLuma && prevLuma.length === luma.length) {
        diffSum += Math.abs(y - prevLuma[i]);
      }
    }
    const motion = prevLuma && prevLuma.length === luma.length ? diffSum / (luma.length * 255) : 0;
    prevLuma = luma;
    if (motion > clipPeakMotion) clipPeakMotion = motion;
    const pct = Math.min(100, Math.round(motion * 500));
    motionMeter.style.width = `${pct}%`;
    motionLabel.textContent = `动作变化：${pct}%`;
  }, 350);
}

function startSpeechAudioCapture() {
  if (!mediaStream) return;
  const audioTracks = mediaStream.getAudioTracks();
  if (!audioTracks.length) return;
  speechAudioChunks = [];
  const audioOnly = new MediaStream(audioTracks);
  try {
    speechRecorder = new MediaRecorder(audioOnly);
  } catch {
    speechRecorder = null;
    return;
  }
  speechRecorder.ondataavailable = (ev) => {
    if (ev.data && ev.data.size > 0) speechAudioChunks.push(ev.data);
  };
  speechRecorder.start();
}

function takeSpeechAudioDataUrl() {
  return new Promise((resolve) => {
    const rec = speechRecorder;
    speechRecorder = null;
    if (!rec || rec.state === "inactive") {
      resolve(null);
      return;
    }
    rec.onstop = () => {
      if (!speechAudioChunks.length) {
        resolve(null);
        return;
      }
      const mime = rec.mimeType || "audio/webm";
      const blob = new Blob(speechAudioChunks, { type: mime });
      speechAudioChunks = [];
      const reader = new FileReader();
      reader.onloadend = () =>
        resolve(typeof reader.result === "string" ? { data: reader.result, mime } : null);
      reader.readAsDataURL(blob);
    };
    try {
      rec.stop();
    } catch {
      resolve(null);
    }
  });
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
        startSpeechAudioCapture();
        sendWs({ type: "vad_start" });
      }
    } else if (isSpeaking) {
      silentFrames++;
      if (silentFrames > 14) {
        isSpeaking = false;
        vadBadge.textContent = "PRE-WARMED";
        vadBadge.className = "vad-badge warm";
        // If browser has no SpeechRecognition, send raw speech audio directly for native audio recall!
        if (!speechRec) {
          takeSpeechAudioDataUrl().then((captured) => {
            if (captured) {
              sendWs({
                type: "speech_final",
                text: "",
                audio: captured.data,
                audio_mime: captured.mime,
              });
            }
          });
        }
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
        takeSpeechAudioDataUrl().then((captured) => {
          sendWs({
            type: "speech_final",
            text,
            audio: captured ? captured.data : null,
            audio_mime: captured ? captured.mime : "audio/webm",
          });
        });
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
btnFlushClip.addEventListener("click", flushCurrentClipNow);
btnTts.addEventListener("click", () => {
  ttsEnabled = !ttsEnabled;
  btnTts.textContent = `语音播报: ${ttsEnabled ? "开" : "关"}`;
  if (!ttsEnabled && "speechSynthesis" in window) {
    window.speechSynthesis.cancel();
  }
});

btnCloseZoom.addEventListener("click", () => zoomDialog.close());
memFilter.addEventListener("change", renderFilteredMemories);

btnCompact.addEventListener("click", async () => {
  btnCompact.disabled = true;
  try {
    await fetch("/api/compact", { method: "POST" });
  } finally {
    btnCompact.disabled = false;
  }
});

btnClear.addEventListener("click", async () => {
  btnClear.disabled = true;
  try {
    await fetch("/api/memories", { method: "DELETE" });
  } finally {
    btnClear.disabled = false;
  }
});

let inputDebounce = null;
textInput.addEventListener("input", () => {
  const val = textInput.value.trim();
  if (inputDebounce) clearTimeout(inputDebounce);
  if (val.length >= 2) {
    vadBadge.textContent = "SPEAKING";
    vadBadge.className = "vad-badge speaking";
    inputDebounce = setTimeout(() => {
      sendWs({ type: "speech_partial", text: val });
    }, 120);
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
