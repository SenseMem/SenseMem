(() => {
  'use strict';

  const $ = (id) => document.getElementById(id);

  const els = {
    scenarioSelect: $('scenarioSelect'),
    liveKeyForm: $('liveKeyForm'),
    apiKeyInput: $('apiKeyInput'),
    startBtn: $('startBtn'),
    resetBtn: $('resetBtn'),
    scenarioDesc: $('scenarioDesc'),
    cameraVideo: $('cameraVideo'),
    sceneCanvas: $('sceneCanvas'),
    frameLabel: $('frameLabel'),
    frameDetail: $('frameDetail'),
    statPhase: $('statPhase'),
    statUnits: $('statUnits'),
    statSpans: $('statSpans'),
    statLatency: $('statLatency'),
    statBudget: $('statBudget'),
    spokenStream: $('spokenStream'),
    nonSpokenStream: $('nonSpokenStream'),
    kvCounter: $('kvCounter'),
    kvFill: $('kvFill'),
    kvLowMark: $('kvLowMark'),
    kvEvictions: $('kvEvictions'),
    kvPaged: $('kvPaged'),
    kvBackfill: $('kvBackfill'),
    pageoutList: $('pageoutList'),
    spansList: $('spansList'),
    zoomDrawer: $('zoomDrawer'),
    zoomBody: $('zoomBody'),
    closeZoomBtn: $('closeZoomBtn'),
    claimsBody: $('claimsBody'),
    gateSent: $('gateSent'),
    gateDeferred: $('gateDeferred'),
    gateFlushed: $('gateFlushed'),
    gateSuppressed: $('gateSuppressed'),
    gateList: $('gateList'),
    doaCanvas: $('doaCanvas'),
    rosterList: $('rosterList'),
  };

  const state = {
    mode: 'simulator',
    running: false,
    ws: null,
    scenarios: [],
    gateLog: [],
    kvMax: 420,
    kvLow: 200,
    currentUnit: 0,
    currentPhase: 'idle',
    activeSpokenEl: null,
    mediaStream: null,
    captureCtx: null,
    playbackCtx: null,
    processor: null,
    captureCanvas: null,
    lastFrameB64: '',
    rawChunks: [],
    rawCount: 0,
    nextPlayAt: 0,
  };

  function clearChildren(node) {
    while (node.firstChild) node.removeChild(node.firstChild);
  }

  function removeEmptyNote(container) {
    const note = container.querySelector('.empty-note');
    if (note) note.remove();
  }

  function setPhase(phase) {
    state.currentPhase = phase;
    els.statPhase.textContent = phase;
    els.statPhase.className = `stat-value phase-${phase}`;
  }

  function drawSceneFrame(unitIndex, phase, label, detail) {
    const canvas = els.sceneCanvas;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    const w = canvas.width;
    const h = canvas.height;
    ctx.fillStyle = '#0f172a';
    ctx.fillRect(0, 0, w, h);

    // Subtle grid lines
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.14)';
    ctx.lineWidth = 1;
    for (let x = 0; x < w; x += 64) {
      ctx.beginPath();
      ctx.moveTo(x, 0);
      ctx.lineTo(x, h);
      ctx.stroke();
    }
    for (let y = 0; y < h; y += 64) {
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(w, y);
      ctx.stroke();
    }

    // Active waveform bars representing 1s PCM unit
    const barCount = 36;
    const gap = w / (barCount + 4);
    const activeAmp = phase === 'speaking' ? 56 : phase === 'listening' ? 32 : 12;
    ctx.fillStyle = phase === 'speaking' ? '#60a5fa' : '#34d399';
    for (let i = 0; i < barCount; i += 1) {
      const wave = Math.abs(Math.sin((unitIndex + 1) * 0.9 + i * 0.42));
      const bh = Math.max(6, Math.round(activeAmp * wave));
      ctx.fillRect(gap * (i + 2), h * 0.56 - bh / 2, Math.max(4, gap * 0.5), bh);
    }

    ctx.fillStyle = '#f8fafc';
    ctx.font = '600 18px "Plus Jakarta Sans", sans-serif';
    ctx.fillText(label || `Unit ${unitIndex}`, 24, 42);
    ctx.fillStyle = '#cbd5e1';
    ctx.font = '400 14px "Plus Jakarta Sans", sans-serif';
    ctx.fillText((detail || '').slice(0, 82), 24, 68);
    ctx.fillStyle = '#94a3b8';
    ctx.font = '500 12px "JetBrains Mono", monospace';
    ctx.fillText(`channel: omni 16kHz f32 + 1fps jpeg | phase: ${phase}`, 24, h - 22);
  }

  function appendSpoken(text, isEnd) {
    removeEmptyNote(els.spokenStream);
    if (!state.activeSpokenEl) {
      const entry = document.createElement('div');
      entry.className = 'stream-entry';
      const meta = document.createElement('span');
      meta.className = 'entry-meta';
      meta.textContent = `Unit ${state.currentUnit}`;
      const body = document.createElement('div');
      entry.appendChild(meta);
      entry.appendChild(body);
      els.spokenStream.appendChild(entry);
      state.activeSpokenEl = body;
    }
    if (text) state.activeSpokenEl.textContent += text;
    if (isEnd) state.activeSpokenEl = null;
    els.spokenStream.scrollTop = els.spokenStream.scrollHeight;
  }

  function appendNonSpoken(label, text, kindClass) {
    removeEmptyNote(els.nonSpokenStream);
    const entry = document.createElement('div');
    entry.className = 'stream-entry';
    const meta = document.createElement('span');
    meta.className = 'entry-meta';
    meta.textContent = label;
    entry.appendChild(meta);
    if (kindClass === 'code') {
      const pre = document.createElement('pre');
      pre.className = 'entry-code';
      pre.textContent = text;
      entry.appendChild(pre);
    } else {
      const body = document.createElement('div');
      body.className = kindClass || '';
      body.textContent = text;
      entry.appendChild(body);
    }
    els.nonSpokenStream.appendChild(entry);
    els.nonSpokenStream.scrollTop = els.nonSpokenStream.scrollHeight;
  }

  function renderDoaRadar(roster, clusters) {
    const safeRoster = Array.isArray(roster) ? roster : [];
    const safeClusters = Array.isArray(clusters) ? clusters : [];
    const canvas = els.doaCanvas;
    if (canvas) {
      const ctx = canvas.getContext('2d');
      if (ctx) {
        const w = canvas.width;
        const h = canvas.height;
        const cx = w / 2;
        const cy = h / 2;
        const r = Math.min(cx, cy) - 18;
        ctx.clearRect(0, 0, w, h);
        ctx.fillStyle = '#0f172a';
        ctx.fillRect(0, 0, w, h);
        ctx.strokeStyle = 'rgba(148, 163, 184, 0.35)';
        ctx.beginPath();
        ctx.arc(cx, cy, r, 0, Math.PI * 2);
        ctx.stroke();
        // 90 deg forward camera FoV wedge
        ctx.fillStyle = 'rgba(56, 189, 248, 0.14)';
        ctx.beginPath();
        ctx.moveTo(cx, cy);
        ctx.arc(cx, cy, r, -Math.PI * 0.75, -Math.PI * 0.25);
        ctx.closePath();
        ctx.fill();
        safeRoster.forEach((item) => {
          if (typeof item.azimuth_deg !== 'number') return;
          const rad = (-90 - item.azimuth_deg) * (Math.PI / 180);
          const px = cx + Math.cos(rad) * (r * 0.72);
          const py = cy + Math.sin(rad) * (r * 0.72);
          ctx.fillStyle = item.in_fov ? '#22c55e' : '#f59e0b';
          ctx.beginPath();
          ctx.arc(px, py, 6, 0, Math.PI * 2);
          ctx.fill();
          ctx.fillStyle = '#f8fafc';
          ctx.font = '11px sans-serif';
          ctx.fillText(item.display_name || item.entity_id, px + 8, py + 4);
        });
      }
    }
    const list = els.rosterList;
    if (!list) return;
    clearChildren(list);
    if (!safeRoster.length && !safeClusters.length) {
      const p = document.createElement('p');
      p.className = 'empty-note';
      p.textContent = 'Run the Who-is-Who DoA lab to inspect live azimuth bindings.';
      list.appendChild(p);
      return;
    }
    safeRoster.forEach((item) => {
      const row = document.createElement('div');
      row.className = 'digest-item';
      const label = item.display_name || item.entity_id;
      const az = typeof item.azimuth_deg === 'number' ? `${item.azimuth_deg} deg` : 'n/a';
      row.textContent = `${label} | ${az} | ${item.in_fov ? 'in-FoV' : 'off-screen'} | p=${item.posterior}`;
      list.appendChild(row);
    });
    if (!safeRoster.length && safeClusters.length) {
      safeClusters.forEach((cluster) => {
        const row = document.createElement('div');
        row.className = 'digest-item';
        const cid = cluster.cluster_id || cluster.entity_id || 'cluster';
        const members = Array.isArray(cluster.members) ? cluster.members.join(', ') : '';
        row.textContent = members ? `${cid}: ${members}` : String(cid);
        list.appendChild(row);
      });
    }
  }

  function renderSnapshot(snapshot) {
    if (!snapshot) return;
    const metrics = snapshot.metrics;
    if (metrics) {
      setPhase(metrics.phase || 'idle');
      els.statUnits.textContent = String(metrics.units_ingested || 0);
      els.statSpans.textContent = String(metrics.spans_sealed || 0);
      els.statLatency.textContent = `${Math.round(metrics.p95_tool_latency_ms || 0)} ms`;
      els.statBudget.textContent = String(metrics.non_spoken_budget_hits || 0);

      const used = metrics.estimated_kv_tokens || 0;
      const pct = Math.min(100, Math.round((used / Math.max(1, state.kvMax)) * 100));
      const lowPct = Math.min(100, Math.round((state.kvLow / Math.max(1, state.kvMax)) * 100));
      els.kvCounter.textContent = `${used} tokens (evict > ${state.kvMax})`;
      els.kvFill.style.width = `${pct}%`;
      els.kvLowMark.style.left = `${lowPct}%`;
      els.kvEvictions.textContent = String(metrics.kv_evictions_triggered || 0);
      els.kvPaged.textContent = String(metrics.evicted_spans_paged || 0);
      els.kvBackfill.textContent = String(metrics.backfill_steps_executed || 0);
      els.gateSent.textContent = String(metrics.proactive_events_sent || 0);
      els.gateDeferred.textContent = String(metrics.proactive_events_deferred || 0);
      els.gateFlushed.textContent = String(metrics.proactive_events_flushed || 0);
      els.gateSuppressed.textContent = String(metrics.proactive_events_suppressed || 0);
    }

    renderPageouts(snapshot.pageout_log || []);
    renderDoaRadar(snapshot.roster || [], snapshot.clusters || []);
    renderSpans(snapshot.spans || []);
    renderClaims(snapshot.claims || []);
    state.gateLog = (snapshot.gate_log || []).slice(-40);
    renderGateLog(state.gateLog);
  }

  function renderPageouts(items) {
    if (!items.length) return;
    clearChildren(els.pageoutList);
    items.slice().reverse().forEach((item) => {
      const pre = document.createElement('pre');
      pre.className = 'digest-item';
      pre.textContent = item.content || '';
      els.pageoutList.appendChild(pre);
    });
  }

  function renderSpans(spans) {
    if (!spans.length) return;
    clearChildren(els.spansList);
    spans.slice().reverse().forEach((span) => {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'span-row';
      const top = document.createElement('div');
      top.className = 'span-row-top';
      const idEl = document.createElement('span');
      idEl.className = 'span-id';
      idEl.textContent = span.span_id;
      const metaEl = document.createElement('span');
      metaEl.className = 'muted-text tabular';
      metaEl.textContent = `units ${span.unit_start}..${span.unit_end}${span.evicted ? ', paged' : ''}`;
      top.appendChild(idEl);
      top.appendChild(metaEl);

      const summary = document.createElement('span');
      summary.className = 'span-summary';
      summary.textContent = span.summary || '';
      btn.appendChild(top);
      btn.appendChild(summary);
      btn.addEventListener('click', () => inspectSpan(span.span_id));
      els.spansList.appendChild(btn);
    });
  }

  async function inspectSpan(spanId) {
    els.zoomDrawer.classList.remove('hidden');
    clearChildren(els.zoomBody);
    const loading = document.createElement('p');
    loading.className = 'empty-note';
    loading.textContent = 'Running lazy_read_time zoom plugins...';
    els.zoomBody.appendChild(loading);
    try {
      const res = await fetch(`/api/spans/${encodeURIComponent(spanId)}/zoom`, { method: 'POST' });
      const data = await res.json();
      clearChildren(els.zoomBody);
      const idLine = document.createElement('div');
      idLine.className = 'mono-ref';
      idLine.textContent = `span_id: ${data.span_id || spanId}`;
      els.zoomBody.appendChild(idLine);

      const chLine = document.createElement('div');
      chLine.textContent = `Channels: ${JSON.stringify(data.channels || {})}`;
      els.zoomBody.appendChild(chLine);

      if (data.derived_views && data.derived_views.length) {
        data.derived_views.forEach((v) => {
          const pre = document.createElement('pre');
          pre.className = 'entry-code';
          pre.textContent = `[${v.plugin_id}:${v.kind}] ${v.text}`;
          els.zoomBody.appendChild(pre);
        });
      }
      const clLine = document.createElement('div');
      clLine.className = 'muted-text';
      clLine.textContent = `Claims linked: ${(data.claims || []).length} | Lazy plugins run: ${data.lazy_plugin_count || 0}`;
      els.zoomBody.appendChild(clLine);
    } catch (err) {
      clearChildren(els.zoomBody);
      const eLine = document.createElement('p');
      eLine.className = 'empty-note';
      eLine.textContent = `Zoom failed: ${err}`;
      els.zoomBody.appendChild(eLine);
    }
  }

  function renderClaims(claims) {
    if (!claims.length) return;
    clearChildren(els.claimsBody);
    claims.forEach((c) => {
      const tr = document.createElement('tr');
      const statusTd = document.createElement('td');
      statusTd.className = `status-cell status-${c.status}`;
      statusTd.textContent = c.status;

      const valTd = document.createElement('td');
      valTd.textContent = `${c.predicate}: ${c.object_value}`;

      const refTd = document.createElement('td');
      refTd.className = 'mono-ref';
      const rawRef = (c.evidence_refs || [])[0] || c.claim_id;
      refTd.textContent = rawRef.length > 16 ? `${rawRef.slice(0, 14)}…` : rawRef;
      refTd.title = rawRef;

      tr.appendChild(statusTd);
      tr.appendChild(valTd);
      tr.appendChild(refTd);
      els.claimsBody.appendChild(tr);
    });
  }

  function renderGateLog(entries) {
    if (!entries.length) return;
    clearChildren(els.gateList);
    entries.slice().reverse().forEach((e) => {
      const row = document.createElement('div');
      row.className = 'gate-row';
      const left = document.createElement('span');
      left.textContent = `${e.kind} (${e.event_id}) · ${e.reason}`;
      const right = document.createElement('span');
      right.className = e.allowed ? 'gate-allowed' : e.deferred ? 'gate-deferred' : 'gate-suppressed';
      const label = e.allowed ? 'allowed' : e.deferred ? 'deferred' : 'suppressed';
      right.textContent = `${label} · ${Number(e.salience || 0).toFixed(2)}`;
      row.appendChild(left);
      row.appendChild(right);
      els.gateList.appendChild(row);
    });
  }

  function handleWsMessage(msg) {
    const kind = msg.kind;
    if (kind === 'session_started') {
      state.kvMax = msg.kv_max_tokens || 420;
      state.kvLow = msg.kv_low_tokens || 200;
      setPhase('listening');
      if (msg.mode === 'live') startLiveCapture();
      return;
    }
    if (kind === 'unit_frame') {
      state.currentUnit = msg.unit_index || 0;
      els.frameLabel.textContent = msg.label || `Unit ${state.currentUnit}`;
      els.frameDetail.textContent = msg.detail || '';
      drawSceneFrame(state.currentUnit, state.currentPhase, msg.label, msg.detail);
      return;
    }
    if (kind === 'spoken_delta') {
      setPhase('speaking');
      appendSpoken(msg.text || '', false);
      if (msg.audio_base64) playPcm24k(msg.audio_base64, msg.sample_rate || 24000);
      return;
    }
    if (kind === 'spoken_end') {
      appendSpoken('', true);
      if (msg.reason === 'turn_eos' || msg.reason === 'listen') setPhase('listening');
      return;
    }
    if (kind === 'think_end' && msg.full_text) {
      appendNonSpoken(`Think, unit ${msg.unit_index ?? state.currentUnit}`, msg.full_text, 'entry-think');
      return;
    }
    if (kind === 'tool_done') {
      appendNonSpoken(
        `Tool call: ${msg.name} (${msg.tool_call_id})`,
        msg.arguments_raw || '{}',
        'code'
      );
      return;
    }
    if (kind === 'tool_result_sent') {
      appendNonSpoken(`Tool result (${msg.tool_call_id})`, msg.content || '{}', 'code');
      return;
    }
    if (kind === 'non_spoken_end' && msg.reason === 'budget_reached') {
      appendNonSpoken('Non-spoken budget', 'budget_reached for this unit; speech continues.', 'entry-warn');
      return;
    }
    if (kind === 'standalone_event_sent') {
      appendNonSpoken('Standalone event injected', msg.content || '', 'code');
      return;
    }
    if (kind === 'gate_decision' && msg.entry) {
      state.gateLog.push(msg.entry);
      if (state.gateLog.length > 40) state.gateLog = state.gateLog.slice(-40);
      renderGateLog(state.gateLog);
      return;
    }
    if (kind === 'state_snapshot') {
      renderSnapshot(msg.snapshot);
      return;
    }
    if (kind === 'error') {
      appendNonSpoken('Error', msg.message || 'Session error', 'entry-warn');
      stopSession();
      return;
    }
    if (kind === 'scenario_complete') {
      stopSession(true);
    }
  }

  function resetViews() {
    clearChildren(els.spokenStream);
    clearChildren(els.nonSpokenStream);
    state.activeSpokenEl = null;
    state.gateLog = [];
    els.zoomDrawer.classList.add('hidden');
  }

  async function resetAll() {
    if (state.running) stopSession(false);
    try {
      await fetch('/api/session/reset', { method: 'POST' });
    } catch {
      /* ignore reset network error */
    }
    resetViews();
    const setEmpty = (container, text) => {
      clearChildren(container);
      const p = document.createElement('p');
      p.className = 'empty-note';
      p.textContent = text;
      container.appendChild(p);
    };
    setEmpty(els.spokenStream, 'Spoken responses appear here as units stream.');
    setEmpty(
      els.nonSpokenStream,
      'Internal thinking and async tool calls run here without blocking speech.'
    );
    setEmpty(els.pageoutList, 'No KV-PageOut digests emitted yet.');
    setEmpty(els.spansList, 'Sealed spans appear after units flush to EvidenceAxis.');
    setEmpty(els.gateList, 'Gate evaluations appear when alerts or KV page-outs arrive.');
    clearChildren(els.claimsBody);
    const tr = document.createElement('tr');
    const td = document.createElement('td');
    td.colSpan = 3;
    td.className = 'empty-cell';
    td.textContent = 'No claims recorded yet.';
    tr.appendChild(td);
    els.claimsBody.appendChild(tr);
    renderDoaRadar([], []);
    state.currentUnit = 0;
    setPhase('idle');
    els.statUnits.textContent = '0';
    els.statSpans.textContent = '0';
    els.statLatency.textContent = '0 ms';
    els.statBudget.textContent = '0';
    els.kvCounter.textContent = `0 tokens (evict > ${state.kvMax})`;
    els.kvFill.style.width = '0%';
    els.kvEvictions.textContent = '0';
    els.kvPaged.textContent = '0';
    els.kvBackfill.textContent = '0';
    els.gateSent.textContent = '0';
    els.gateDeferred.textContent = '0';
    els.gateFlushed.textContent = '0';
    els.gateSuppressed.textContent = '0';
    els.frameLabel.textContent = 'Idle, unit 0';
    els.frameDetail.textContent = 'Select a scenario and start the session.';
    drawSceneFrame(0, 'idle', 'Idle, unit 0', 'Select a scenario and click Start session.');
  }

  function startSession() {
    if (state.running) {
      stopSession(false);
      return;
    }
    resetViews();
    const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
    const ws = new WebSocket(`${proto}//${location.host}/ws/studio`);
    state.ws = ws;
    state.running = true;
    els.startBtn.textContent = 'Stop session';
    els.startBtn.classList.add('running');

    ws.onopen = () => {
      const startPayload = {
        mode: state.mode,
        scenario_id: els.scenarioSelect.value,
        pace_s: 0.65,
        o5_mode: 'omni',
      };
      if (state.mode === 'live' && els.apiKeyInput.value.trim()) {
        startPayload.api_key = els.apiKeyInput.value.trim();
      }
      ws.send(JSON.stringify(startPayload));
    };
    ws.onmessage = (ev) => {
      try {
        handleWsMessage(JSON.parse(ev.data));
      } catch {
        /* ignore malformed frame */
      }
    };
    ws.onclose = () => {
      if (state.running) stopSession(false);
    };
  }

  function stopSession(completed) {
    state.running = false;
    els.startBtn.textContent = 'Start session';
    els.startBtn.classList.remove('running');
    if (state.ws) {
      try {
        if (state.ws.readyState === WebSocket.OPEN) {
          state.ws.send(JSON.stringify({ type: 'stop' }));
        }
        state.ws.close();
      } catch {
        /* ignore */
      }
      state.ws = null;
    }
    stopLiveCapture();
    if (completed) {
      setPhase('closed');
      els.frameDetail.textContent = 'Scenario finished. Click any sealed span to run lazy OCR zoom.';
      drawSceneFrame(
        state.currentUnit,
        'closed',
        els.frameLabel.textContent,
        'Scenario complete. Inspect spans, claims, and gate decisions.'
      );
    }
  }

  async function startLiveCapture() {
    if (!navigator.mediaDevices?.getUserMedia) {
      appendNonSpoken('Live media', 'Microphone and camera require HTTPS or localhost.', 'entry-warn');
      return;
    }
    try {
      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      state.captureCtx = new AudioCtx({ latencyHint: 'interactive' });
      state.playbackCtx = new AudioCtx({ latencyHint: 'interactive' });
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: { channelCount: { ideal: 1 }, sampleRate: { ideal: 16000 }, echoCancellation: true },
        video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: 'user' },
      });
      state.mediaStream = stream;
      els.cameraVideo.srcObject = stream;
      els.cameraVideo.classList.remove('hidden');
      els.sceneCanvas.classList.add('hidden');
      await els.cameraVideo.play().catch(() => {});

      const inputRate = Math.round(state.captureCtx.sampleRate || 16000);
      const source = state.captureCtx.createMediaStreamSource(stream);
      const processor = state.captureCtx.createScriptProcessor(4096, 1, 1);
      const mute = state.captureCtx.createGain();
      mute.gain.value = 0;
      processor.onaudioprocess = (ev) => {
        if (!state.running || state.ws?.readyState !== WebSocket.OPEN) return;
        const ch = ev.inputBuffer.getChannelData(0);
        state.rawChunks.push(new Float32Array(ch));
        state.rawCount += ch.length;
        while (state.rawCount >= inputRate) {
          const samples = resample16k(takeSamples(inputRate), inputRate);
          const audioB64 = encodeFloat32(samples);
          const frameB64 = captureCameraFrame();
          state.ws.send(JSON.stringify({ type: 'unit', audio_base64: audioB64, video_frame_base64: frameB64 }));
        }
      };
      source.connect(processor);
      processor.connect(mute);
      mute.connect(state.captureCtx.destination);
      state.processor = processor;
    } catch (err) {
      appendNonSpoken('Live media', String(err), 'entry-warn');
      stopSession(false);
    }
  }

  function stopLiveCapture() {
    if (state.processor) {
      state.processor.onaudioprocess = null;
      try { state.processor.disconnect(); } catch { /* ignore */ }
      state.processor = null;
    }
    if (state.mediaStream) {
      state.mediaStream.getTracks().forEach((t) => t.stop());
      state.mediaStream = null;
    }
    if (state.captureCtx) {
      state.captureCtx.close().catch(() => {});
      state.captureCtx = null;
    }
    if (state.playbackCtx) {
      state.playbackCtx.close().catch(() => {});
      state.playbackCtx = null;
    }
    els.cameraVideo.classList.add('hidden');
    els.sceneCanvas.classList.remove('hidden');
    state.rawChunks = [];
    state.rawCount = 0;
  }

  function captureCameraFrame() {
    const v = els.cameraVideo;
    if (v.readyState < 2 || !v.videoWidth) return state.lastFrameB64;
    if (!state.captureCanvas) state.captureCanvas = document.createElement('canvas');
    state.captureCanvas.width = 640;
    state.captureCanvas.height = 480;
    const ctx = state.captureCanvas.getContext('2d', { alpha: false });
    if (!ctx) return state.lastFrameB64;
    ctx.drawImage(v, 0, 0, 640, 480);
    const dataUrl = state.captureCanvas.toDataURL('image/jpeg', 0.72);
    state.lastFrameB64 = dataUrl.slice(dataUrl.indexOf(',') + 1);
    return state.lastFrameB64;
  }

  function playPcm24k(base64, rate) {
    const ctx = state.playbackCtx;
    if (!ctx) return;
    const binary = atob(base64);
    const len = binary.length - (binary.length % 4);
    const bytes = new Uint8Array(len);
    for (let i = 0; i < len; i += 1) bytes[i] = binary.charCodeAt(i);
    const view = new DataView(bytes.buffer);
    const samples = new Float32Array(len / 4);
    for (let i = 0; i < samples.length; i += 1) samples[i] = view.getFloat32(i * 4, true);
    const buf = ctx.createBuffer(1, samples.length, rate);
    buf.getChannelData(0).set(samples);
    const src = ctx.createBufferSource();
    src.buffer = buf;
    src.connect(ctx.destination);
    const startAt = Math.max(ctx.currentTime + 0.03, state.nextPlayAt);
    state.nextPlayAt = startAt + buf.duration;
    src.start(startAt);
  }

  function takeSamples(count) {
    const out = new Float32Array(count);
    let off = 0;
    while (off < count && state.rawChunks.length) {
      const head = state.rawChunks[0];
      const need = count - off;
      if (head.length <= need) {
        out.set(head, off);
        off += head.length;
        state.rawChunks.shift();
      } else {
        out.set(head.subarray(0, need), off);
        state.rawChunks[0] = head.subarray(need);
        off += need;
      }
    }
    state.rawCount = Math.max(0, state.rawCount - count);
    return out;
  }

  function resample16k(input, inputRate) {
    if (inputRate === 16000) return input;
    const outLen = Math.max(1, Math.round((input.length * 16000) / inputRate));
    const out = new Float32Array(outLen);
    const ratio = inputRate / 16000;
    for (let i = 0; i < outLen; i += 1) {
      const pos = i * ratio;
      const idx = Math.min(input.length - 1, Math.floor(pos));
      const nxt = Math.min(input.length - 1, idx + 1);
      out[i] = input[idx] + (input[nxt] - input[idx]) * (pos - idx);
    }
    return out;
  }

  function encodeFloat32(samples) {
    const buf = new ArrayBuffer(samples.length * 4);
    const view = new DataView(buf);
    for (let i = 0; i < samples.length; i += 1) {
      view.setFloat32(i * 4, Math.max(-1, Math.min(1, samples[i])), true);
    }
    const bytes = new Uint8Array(buf);
    let bin = '';
    for (let i = 0; i < bytes.length; i += 0x8000) {
      bin += String.fromCharCode.apply(null, bytes.subarray(i, i + 0x8000));
    }
    return btoa(bin);
  }

  function wireControls() {
    document.querySelectorAll('.seg-btn').forEach((btn) => {
      btn.addEventListener('click', () => {
        if (state.running) stopSession(false);
        state.mode = btn.dataset.mode || 'simulator';
        document.querySelectorAll('.seg-btn').forEach((b) => {
          const active = b === btn;
          b.classList.toggle('active', active);
          b.setAttribute('aria-selected', String(active));
        });
        const isLive = state.mode === 'live';
        els.scenarioSelect.classList.toggle('hidden', isLive);
        els.liveKeyForm.classList.toggle('hidden', !isLive);
      });
    });

    document.querySelectorAll('.tab-btn').forEach((btn) => {
      btn.addEventListener('click', () => {
        const target = btn.dataset.tab;
        document.querySelectorAll('.tab-btn').forEach((b) => {
          const active = b === btn;
          b.classList.toggle('active', active);
          b.setAttribute('aria-selected', String(active));
        });
        document.querySelectorAll('.tab-panel').forEach((p) => {
          p.classList.toggle('active', p.id === `tab-${target}`);
        });
      });
    });

    els.scenarioSelect.addEventListener('change', () => {
      const found = state.scenarios.find((s) => s.id === els.scenarioSelect.value);
      if (found) {
        els.scenarioDesc.textContent = found.description;
        state.kvMax = found.kv_context_max_tokens;
        state.kvLow = found.kv_context_low_tokens;
        els.kvCounter.textContent = `0 tokens (evict > ${state.kvMax})`;
      }
    });

    els.startBtn.addEventListener('click', startSession);
    if (els.resetBtn) els.resetBtn.addEventListener('click', resetAll);
    els.closeZoomBtn.addEventListener('click', () => els.zoomDrawer.classList.add('hidden'));
  }

  async function init() {
    wireControls();
    drawSceneFrame(0, 'idle', 'Idle, unit 0', 'Select a scenario and click Start session.');
    try {
      const res = await fetch('/api/scenarios');
      const data = await res.json();
      state.scenarios = data.scenarios || [];
      if (state.scenarios.length) {
        const previous = els.scenarioSelect.value;
        clearChildren(els.scenarioSelect);
        state.scenarios.forEach((sc) => {
          const opt = document.createElement('option');
          opt.value = sc.id;
          opt.textContent = sc.title || sc.id;
          els.scenarioSelect.appendChild(opt);
        });
        const selected =
          state.scenarios.find((s) => s.id === previous) || state.scenarios[0];
        els.scenarioSelect.value = selected.id;
        els.scenarioDesc.textContent = selected.description;
        state.kvMax = selected.kv_context_max_tokens;
        state.kvLow = selected.kv_context_low_tokens;
        els.kvCounter.textContent = `0 tokens (evict > ${state.kvMax})`;
      }
    } catch {
      /* ignore initial fetch error */
    }
  }

  init();
})();
