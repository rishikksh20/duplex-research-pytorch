import { decodePCM, encodePCM, StreamingResampler } from "./audio-utils.js";

const $ = (id) => document.getElementById(id);
const labels = { asr_first_partial_ms: "ASR first partial", llm_first_text_ms: "LLM first text",
  tts_first_pcm_ms: "TTS first PCM", turn_to_playback_ack_ms: "Turn to playback ACK",
  rule_compute_ms: "Rule compute" };
const scenarioNames = { basic: "Basic question", correction: "Correction during output",
  backchannel: "Listener acknowledgement", hesitation: "Pause within a thought" };
let profile, socket, context, playbackNode, captureNode, mediaStream, microphoneSource, mutedSink;
let generation = 0, microphoneSequence = 0, microphoneSample = 0;
let startedAt = 0, clockTimer, running = false, latestMetrics = {}, eventOrigin = null;
let currentDraft = "", currentDraftGeneration = null, lastTranscript = "";
let resampler, pendingAcks = new Map();
const levels = { user: Array(100).fill(0), assistant: Array(100).fill(0) };

function status(message, active = false) {
  $("status").textContent = message;
  $("status-dot").classList.toggle("active", active);
}
function showError(error) {
  $("error").hidden = false;
  $("error").textContent = error instanceof Error ? error.message : String(error);
}
function text(id, value, placeholder = false) {
  $(id).textContent = value;
  $(id).classList.toggle("placeholder", placeholder);
}
function send(message) {
  if (socket?.readyState === WebSocket.OPEN) socket.send(JSON.stringify(message));
}
function updateControls() {
  $("start").disabled = running || !profile;
  $("stop").disabled = !running;
  $("interrupt").disabled = !running;
  for (const id of ["source", "scenario", "silence"]) $(id).disabled = running;
  $("scenario-field").hidden = $("source").value !== "scenario";
}
function drawWave(channel, level) {
  levels[channel].push(Math.min(1, level * 5));
  levels[channel].shift();
  const canvas = $(`${channel}-wave`), scale = window.devicePixelRatio || 1;
  const width = canvas.clientWidth, height = canvas.clientHeight;
  canvas.width = Math.round(width * scale); canvas.height = Math.round(height * scale);
  const ctx = canvas.getContext("2d");
  ctx.scale(scale, scale); ctx.clearRect(0, 0, width, height);
  ctx.strokeStyle = "#26364b"; ctx.beginPath(); ctx.moveTo(0, height/2);
  ctx.lineTo(width, height/2); ctx.stroke();
  ctx.fillStyle = channel === "user" ? "#82b7ff" : "#71dfc7";
  const step = width / levels[channel].length;
  levels[channel].forEach((value, i) => {
    const bar = Math.max(1, value * height * 0.95);
    ctx.fillRect(i * step, (height-bar)/2, Math.max(1, step-2), bar);
  });
  $(`${channel}-level`).textContent = `${level.toFixed(3)} RMS`;
}
function formatMs(value) { return `${value.toFixed(value >= 100 ? 0 : 1)} ms`; }
function updateMetrics(metrics) {
  latestMetrics = metrics;
  for (const [key, id] of [["asr_first_partial_ms", "asr"], ["llm_first_text_ms", "llm"],
    ["tts_first_pcm_ms", "tts"], ["turn_to_playback_ack_ms", "playback"]]) {
    $(`metric-${id}`).textContent = metrics[key] ? formatMs(metrics[key].latest) : "—";
  }
  const body = $("latency-table"); body.replaceChildren();
  for (const [key, metric] of Object.entries(metrics)) {
    const row = document.createElement("tr");
    for (const value of [labels[key] || key, formatMs(metric.p50), formatMs(metric.p95)]) {
      const cell = document.createElement("td"); cell.textContent = value; row.append(cell);
    }
    body.append(row);
  }
  $("download").disabled = !Object.keys(metrics).length;
}
function showHistory(history) {
  const played = history.filter((entry) => entry.role === "assistant").map((entry) => entry.content);
  if (played.length) text("played", played.join(" "));
}
function eventDetail(event) {
  if (event.kind === "asr") return event.event.text || event.event.kind;
  if (event.kind === "action") return `${event.floor} · ${event.generation} · ${event.emission}`;
  return event.text || event.reason || event.provider || event.error || `generation ${event.generation_id ?? "—"}`;
}
function appendEvent(event) {
  eventOrigin ??= event.observed_ns;
  const list = $("events"); list.querySelector(".empty")?.remove();
  const item = document.createElement("li");
  for (const [className, value] of [["event-time", `${((event.observed_ns-eventOrigin)/1e9).toFixed(2)}s`],
    ["event-kind", event.kind.replaceAll("_", " ")], ["event-detail", eventDetail(event)]]) {
    const span = document.createElement("span"); span.className = className;
    span.textContent = value; item.append(span);
  }
  list.prepend(item);
  while (list.children.length > 100) list.lastElementChild.remove();
  if (event.kind === "draft") {
    if (currentDraftGeneration !== event.generation_id) currentDraft = "";
    currentDraftGeneration = event.generation_id;
    currentDraft += event.text; text("draft", currentDraft);
  } else if (event.kind === "asr" && event.event.kind === "word") {
    lastTranscript = `${lastTranscript} ${event.event.text}`.trim(); text("transcript", lastTranscript);
  } else if (event.kind === "response_complete") {
    lastTranscript = "";
  } else if (event.kind === "action") {
    $("rule-action").textContent = `Rule: ${event.floor} / ${event.generation} / ${event.emission}`;
  }
}
function snapshot(message) {
  const state = message.state;
  if (state.transcript) text("transcript", state.transcript);
  $("generation").textContent = `gen ${state.gen_id}`;
  $("queue").textContent = `${state.queued_ms} ms`;
  $("asr-badge").textContent = running ? "STREAMING" : "WAITING";
  $("llm-badge").textContent = state.generating ? "DRAFTING" : "IDLE";
  $("tts-badge").textContent = state.paused ? "PAUSED" : state.playing ? "PLAYING" : "IDLE";
  showHistory(state.history); updateMetrics(message.metrics);
  drawWave("user", state.user_rms); drawWave("assistant", state.assistant_rms);
}

function acknowledgeRendered(message) {
  let resolve;
  const promise = new Promise((done) => { resolve = done; });
  const renderedTime = message.render_frame / context.sampleRate;
  const stamp = context.getOutputTimestamp?.();
  const target = stamp?.performanceTime > 0
    ? stamp.performanceTime + (renderedTime - stamp.contextTime) * 1000
    : performance.now() + (renderedTime - context.currentTime + (context.outputLatency || context.baseLatency || 0)) * 1000;
  const timer = setTimeout(() => {
    send({ type: "played", gen_id: message.gen_id, seq: message.seq });
    pendingAcks.delete(message.seq); resolve();
  }, Math.max(0, target - performance.now()));
  pendingAcks.set(message.seq, { gen: message.gen_id, promise, resolve, timer });
}

async function prepareAudio(microphone) {
  if (!window.isSecureContext) throw new Error("Microphone/audio worklets require localhost or HTTPS.");
  const AudioContextClass = window.AudioContext || window.webkitAudioContext;
  if (!AudioContextClass) throw new Error("This browser does not support Web Audio.");
  context = new AudioContextClass();
  await context.resume();
  if (!context.audioWorklet) throw new Error("This browser does not support audio worklets.");
  await context.audioWorklet.addModule("/static/playback-worklet.js");
  playbackNode = new AudioWorkletNode(context, "duplex-playback", {
    outputChannelCount: [1], processorOptions: { maxMs: profile.audio_max_ms },
  });
  playbackNode.connect(context.destination);
  playbackNode.port.onmessage = async ({ data }) => {
    if (data.type === "played") acknowledgeRendered(data);
    else if (data.type === "flushed") {
      await Promise.all([...pendingAcks.values()].filter((ack) => ack.gen < data.gen_id).map((ack) => ack.promise));
      send(data);
    } else if (data.type === "error") {
      showError(data.message); stopSession();
    }
  };
  resampler = new StreamingResampler(24000, context.sampleRate);
  if (microphone) {
    mediaStream = await navigator.mediaDevices.getUserMedia({ audio: {
      channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true,
    }});
    await context.audioWorklet.addModule("/static/capture-worklet.js");
    captureNode = new AudioWorkletNode(context, "duplex-capture", {
      processorOptions: { frameMs: profile.frame_ms }, outputChannelCount: [1],
    });
    // Connect to the graph only after the server's ready message.
    microphoneSource = context.createMediaStreamSource(mediaStream);
    mutedSink = context.createGain(); mutedSink.gain.value = 0;
    captureNode.connect(mutedSink).connect(context.destination);
    captureNode.port.onmessage = ({ data }) => {
      if (socket?.readyState !== WebSocket.OPEN || !running) return;
      if (socket.bufferedAmount > 1024 * 1024) {
        showError("Microphone transport is overloaded; session stopped instead of dropping frames.");
        stopSession(); return;
      }
      send({ type: "mic", version: 1, seq: microphoneSequence++, capture_sample: microphoneSample,
        pcm: encodePCM(data) });
      microphoneSample += data.length;
    };
  }
}

async function cleanupAudio() {
  for (const node of [captureNode, playbackNode]) {
    if (node) { node.port.onmessage = null; node.port.close(); }
  }
  microphoneSource?.disconnect(); captureNode?.disconnect(); mutedSink?.disconnect();
  playbackNode?.disconnect(); mediaStream?.getTracks().forEach((track) => track.stop());
  for (const ack of pendingAcks.values()) { clearTimeout(ack.timer); ack.resolve(); }
  pendingAcks.clear();
  if (context && context.state !== "closed") await context.close();
  context = null; microphoneSource = captureNode = mutedSink = playbackNode = mediaStream = null;
  clearInterval(clockTimer); running = false;
  $("mic-state").textContent = "Inactive";
  $("asr-badge").textContent = "STOPPED";
  $("llm-badge").textContent = $("tts-badge").textContent = "IDLE";
  drawWave("user", 0); drawWave("assistant", 0); updateControls();
}

async function startSession() {
  $("error").hidden = true; running = true; updateControls();
  currentDraft = ""; currentDraftGeneration = null; lastTranscript = "";
  latestMetrics = {}; pendingAcks.clear(); generation = 0;
  microphoneSequence = microphoneSample = 0; eventOrigin = null;
  $("events").replaceChildren(); $("clock").textContent = "00:00";
  text("transcript", "Waiting for streaming ASR…", true);
  text("draft", "Waiting for a meaningful transcript…", true);
  text("played", "Waiting for acknowledged playback…", true);
  updateMetrics({}); status("Preparing browser audio…");
  try {
    const microphone = $("source").value === "microphone";
    await prepareAudio(microphone);
    const scheme = location.protocol === "https:" ? "wss" : "ws";
    socket = new WebSocket(`${scheme}://${location.host}/ws`);
    socket.onopen = () => send({ type: "start", version: 1, mode: $("source").value,
      scenario: $("scenario").value, sample_rate: context.sampleRate,
      silence_ms: Number($("silence").value) });
    socket.onmessage = ({ data }) => {
      try {
        const message = JSON.parse(data);
        if (message.type === "status") status(message.message);
        else if (message.type === "ready") {
          startedAt = performance.now();
          status(microphone ? "Listening · speak naturally" : "Running scripted scenario", true);
          $("mic-state").textContent = microphone ? "Active throughout output" : "Scripted input";
          $("trace").textContent = message.trace;
          if (microphone) microphoneSource.connect(captureNode);
          clockTimer = setInterval(() => {
            const seconds = Math.floor((performance.now()-startedAt)/1000);
            $("clock").textContent = `${String(Math.floor(seconds/60)).padStart(2,"0")}:${String(seconds%60).padStart(2,"0")}`;
          }, 250);
        } else if (message.type === "audio") {
          if (message.gen_id !== generation) return;
          const pcm = resampler.process(decodePCM(message.pcm), message.last);
          playbackNode.port.postMessage({ ...message, pcm }, [pcm.buffer]);
        } else if (message.type === "control") {
          if (message.action === "flush") { generation = message.gen_id; resampler.reset(); }
          playbackNode.port.postMessage(message);
        } else if (message.type === "snapshot") snapshot(message);
        else if (message.type === "event") appendEvent(message.event);
        else if (message.type === "complete") {
          showHistory(message.history); updateMetrics(message.metrics); status("Scenario complete");
          $("trace").textContent = message.trace;
        } else if (message.type === "error") { showError(message.message); status("Session failed"); }
      } catch (error) { showError(error); stopSession(); }
    };
    socket.onerror = () => { showError("WebSocket connection failed. Check the local Python server."); };
    socket.onclose = async () => {
      if (!$("error").hidden) status("Session failed");
      else if ($("status").textContent !== "Scenario complete") status("Session stopped");
      await cleanupAudio();
    };
  } catch (error) { showError(error); status("Unable to start"); await cleanupAudio(); }
}
function stopSession() {
  microphoneSource?.disconnect();
  playbackNode?.port.postMessage({ action: "pause", gen_id: generation });
  send({ type: "stop" }); status("Stopping session…");
  if (!socket || socket.readyState !== WebSocket.OPEN) {
    socket?.close(); cleanupAudio();
  }
}

$("start").addEventListener("click", startSession);
$("stop").addEventListener("click", stopSession);
$("interrupt").addEventListener("click", () => send({ type: "interrupt" }));
$("source").addEventListener("change", updateControls);
$("silence").addEventListener("input", () => { $("silence-value").textContent = `${$("silence").value} ms`; });
$("download").addEventListener("click", () => {
  const blob = new Blob([JSON.stringify({ mode: profile.mode, metrics: latestMetrics,
    trace: $("trace").textContent, note: "Playback ACK is a client rendering estimate including return network time." }, null, 2)],
    { type: "application/json" });
  const link = document.createElement("a"); link.href = URL.createObjectURL(blob);
  link.download = "duplex-session.json"; link.click(); setTimeout(() => URL.revokeObjectURL(link.href), 1000);
});
window.addEventListener("pagehide", () => { send({ type: "stop" }); socket?.close(); mediaStream?.getTracks().forEach((track) => track.stop()); });

try {
  const response = await fetch("/api/status");
  if (!response.ok) throw new Error("Could not load the server profile.");
  profile = await response.json();
  for (const name of ["asr", "llm", "tts"]) {
    const model = profile.models[name];
    $(`${name}-model`).textContent = model.provider === "mock" ? "Mock · scripted fixture" : `${model.id || model.provider} · ${model.provider}`;
  }
  $("source").options[0].disabled = !profile.scenario_available;
  $("source").options[1].disabled = !profile.microphone_available;
  $("source").value = profile.scenario_available ? "scenario" : "microphone";
  $("scenario").replaceChildren(...profile.scenarios.map((name) => {
    const option = document.createElement("option"); option.value = name;
    option.textContent = scenarioNames[name] || name; return option;
  }));
  $("scenario").value = "basic";
  $("silence").value = profile.silence_ms;
  $("silence-value").textContent = `${profile.silence_ms} ms`;
  $("profile").textContent = profile.mode === "mock" ? "MOCK · SCRIPTED TEXT + TONES"
    : profile.mode === "mixed" ? "MIXED · SOME MOCK SPECIALISTS" : "CONFIGURED REAL SPECIALISTS";
  $("mode-note").textContent = profile.mode === "mock"
    ? "Mock mode uses scripted ASR text and tone output. It tests streaming, cancellation and timing without downloading weights; it does not test speech recognition or voice quality."
    : profile.mode === "mixed"
      ? "This profile mixes real and mock specialists. Check the model labels before interpreting timings or speech output."
      : "Live microphone mode uses the server’s configured ASR, LLM and TTS. Browser echo cancellation is best effort; headphones are recommended for reliable interruption tests.";
  status("Ready to start"); updateControls();
} catch (error) { showError(error); status("Server unavailable"); }
drawWave("user", 0); drawWave("assistant", 0);
