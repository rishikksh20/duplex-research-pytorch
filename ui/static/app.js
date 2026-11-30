import { decodePCM, encodePCM, StreamingResampler } from "./audio-utils.js";
import { browserOS, microphoneConstraints, microphoneError } from "./microphone.js";
import { createPlaybackReceipt } from "./playback-acks.js";
import { AudioTimeline } from "./audio-timeline.js";

const $ = (id) => document.getElementById(id);
const labels = { asr_first_partial_ms: "ASR first text", llm_first_text_ms: "LLM first text",
  tts_first_pcm_ms: "TTS first PCM", turn_to_playback_ack_ms: "Turn to playback ACK",
  rule_compute_ms: "Rule compute", playback_gap_ms: "Within-phrase playback gap" };
const scenarioNames = { basic: "Basic question", correction: "Correction during output",
  backchannel: "Listener acknowledgement", hesitation: "Pause within a thought" };
let profile, socket, context, playbackNode, captureNode, mediaStream, microphoneSource, mutedSink;
let generation = 0, microphoneSequence = 0, microphoneSample = 0;
let startedAt = 0, clockTimer, running = false, latestMetrics = {}, eventOrigin = null;
let currentDraft = "", currentDraftGeneration = null;
let resampler, pendingAcks = new Map();
let checkingMicrophone = false, audioEpoch = 0;
let sessionTimer;
let separateConsumption = false;
let lastPlaybackAck = Promise.resolve();
let modelOptions, preparedId, preparedModels, preparing = false, initialModels;
const components = ["asr", "llm", "tts"];
const timelines = { user: new AudioTimeline(), assistant: new AudioTimeline() };
let visualFrame = null, timelineTime = performance.now();
let sessionReady = false, outputPaused = false, requestedOutputPause = null;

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
function supportsDevice(name, device) {
  const model = modelOptions?.models[name].find((item) => item.id === $(`${name}-choice`).value);
  return model?.devices?.includes(device) ?? true;
}
function updateControls() {
  const busy = running || checkingMicrophone || preparing;
  const microphone = $("source").value === "microphone";
  const unavailable = profile?.interactive && microphone && (!modelOptions || components.some(
    (name) => !modelOptions.devices[$(`${name}-device`).value]?.available
      || !supportsDevice(name, $(`${name}-device`).value)));
  $("start").disabled = busy || !profile || unavailable || (microphone && !profile.microphone_available);
  $("stop").disabled = !busy;
  $("interrupt").disabled = !running || socket?.readyState !== WebSocket.OPEN;
  $("pause").disabled = !sessionReady || requestedOutputPause !== null;
  $("pause").setAttribute("aria-pressed", String(outputPaused));
  $("pause").setAttribute("aria-label", outputPaused ? "Resume assistant output" : "Pause assistant output");
  $("pause").title = outputPaused ? "Resume assistant output" : "Pause assistant output; microphone keeps listening";
  $("pause-label").textContent = outputPaused ? "Resume" : "Pause";
  $("check-microphone").disabled = busy || !profile;
  for (const id of ["source", "scenario", "silence", "microphone-device", "session-duration"]) $(id).disabled = busy;
  for (const name of components) for (const suffix of ["choice", "device"]) $(`${name}-${suffix}`).disabled = busy;
  if (modelOptions) for (const name of components) for (const option of $(`${name}-device`).options) {
    const supported = supportsDevice(name, option.value);
    option.disabled = !modelOptions.devices[option.value].available || !supported;
    option.title = supported ? modelOptions.devices[option.value].reason : "This model supports CPU/CUDA in this demo.";
  }
  $("prepare-models").disabled = busy || unavailable;
  $("model-picker").hidden = !profile?.interactive || !microphone;
  $("scenario-field").hidden = $("source").value !== "scenario";
  $("input-help").textContent = microphone ? profile?.microphone_available
    ? "Uses your selected local models." : profile?.microphone_reason || "Loading profile…"
    : "Scripted text and tones, without model downloads.";
  if (profile?.interactive) $("asr-note").textContent = $("asr-choice").value === "nemotron-0.6b"
    ? "Streaming words · no semantic VAD or word alignment."
    : "Phrase buffered · no semantic VAD or word alignment.";
}

function modelSelection() {
  return Object.fromEntries(components.map((name) => [name, {
    model: $(`${name}-choice`).value, device: $(`${name}-device`).value,
  }]));
}
function showModels() {
  for (const name of components) {
    const model = profile.models[name];
    $(`${name}-model`).textContent = model.provider === "mock" ? "Mock · scripted fixture"
      : `${model.id || model.provider} · ${model.device}`;
  }
}
async function setupModelPicker() {
  const response = await fetch("/api/models");
  if (!response.ok) throw new Error("Could not load model/device choices.");
  modelOptions = await response.json();
  let saved;
  try { saved = JSON.parse(localStorage.getItem("duplex-model-selection")); } catch { saved = null; }
  for (const name of components) {
    const choice = $(`${name}-choice`), device = $(`${name}-device`);
    choice.replaceChildren(...modelOptions.models[name].map((model) => new Option(model.label, model.id)));
    device.replaceChildren(...Object.entries(modelOptions.devices).map(([id, info]) => {
      const label = id === "mlx" ? "MLX · Apple Silicon" : id.toUpperCase();
      const option = new Option(info.available ? label : `${label} · unavailable`, id);
      option.disabled = !info.available; option.title = info.reason; return option;
    }));
    const selected = saved?.[name] || modelOptions.defaults[name];
    if (!modelOptions.models[name].some((item) => item.id === selected.model)
      || !modelOptions.devices[selected.device]) {
      throw new Error("Saved model choices are no longer supported. Clear this site's saved data and choose again.");
    }
    choice.value = selected.model; device.value = selected.device;
    // An unavailable saved GPU stays selected until the user explicitly changes it.
    const changed = () => {
      preparedId = null;
      try { localStorage.setItem("duplex-model-selection", JSON.stringify(modelSelection())); } catch { /* Storage is optional. */ }
      $("model-setup-status").textContent = "Selected models will be prepared on Start. Existing downloads are reused.";
      if (!supportsDevice(name, device.value)) {
        $("model-setup-status").textContent = "This model supports CPU/CUDA in this demo. Choose a supported device.";
      }
      updateControls();
    };
    choice.addEventListener("change", changed); device.addEventListener("change", changed);
  }
  $("model-setup-status").textContent = "Models download on first use and stay cached.";
}
async function prepareModels(epoch) {
  if (preparedId) { profile.models = preparedModels; showModels(); return; }
  preparing = true; updateControls();
  try {
    const response = await fetch("/api/models/prepare", {method: "POST",
      headers: {"Content-Type": "application/json"}, body: JSON.stringify(modelSelection())});
    let job = await response.json();
    if (!response.ok) throw new Error(job.detail || "Could not prepare selected models.");
    while (job.state === "preparing") {
      if (epoch !== audioEpoch) return;
      $("model-setup-status").textContent = job.message; status(job.message);
      await new Promise((resolve) => setTimeout(resolve, 500));
      const poll = await fetch(`/api/models/preparation/${job.id}`);
      job = await poll.json();
      if (!poll.ok) throw new Error(job.detail || "Model preparation expired.");
    }
    if (epoch !== audioEpoch) return;
    if (job.state !== "ready") throw new Error(job.message);
    preparedId = job.id; preparedModels = job.models; profile.models = job.models;
    $("model-setup-status").textContent = job.message; showModels();
  } finally { preparing = false; updateControls(); }
}
function drawWave(channel, level) {
  timelines[channel].observe(level, performance.now());
  $(`${channel}-level`).textContent = level > 0.004 ? "Active" : "Quiet";
}
function paintWave(channel, now) {
  const canvas = $(`${channel}-wave`), scale = window.devicePixelRatio || 1;
  const width = canvas.clientWidth, height = canvas.clientHeight;
  if (!width || !height) return;
  canvas.width = Math.round(width * scale); canvas.height = Math.round(height * scale);
  const ctx = canvas.getContext("2d");
  ctx.scale(scale, scale); ctx.clearRect(0, 0, width, height);
  ctx.strokeStyle = "#f0edf5"; ctx.lineWidth = 1;
  for (let i = 0; i < 5; i++) {
    const x = .5 + (width - 1) * i / 4;
    ctx.beginPath(); ctx.moveTo(x, 5); ctx.lineTo(x, height - 5); ctx.stroke();
  }
  ctx.beginPath(); ctx.moveTo(0, height/2); ctx.lineTo(width, height/2); ctx.stroke();
  ctx.fillStyle = channel === "user" ? "#88a5c8" : "#b29bd9";
  const values = timelines[channel].values(now), step = width / values.length;
  values.forEach((value, i) => {
    const bar = Math.max(2, Math.min(1, value * 5) * (height - 12));
    ctx.beginPath();
    ctx.roundRect(i * step, (height-bar)/2, Math.max(1, step-2), bar, 1.5);
    ctx.fill();
  });
}
function renderActivity(now = timelineTime) {
  timelineTime = now;
  paintWave("user", now); paintWave("assistant", now);
}
function animateActivity() {
  if (visualFrame !== null) return;
  const frame = (now) => {
    visualFrame = null;
    renderActivity(now);
    if (running || checkingMicrophone) visualFrame = requestAnimationFrame(frame);
  };
  visualFrame = requestAnimationFrame(frame);
}
function assistantVisual(state = "idle", hint) {
  const captions = { idle: ["Ready when you are", "Start a session to begin."],
    listening: ["Listening", "Take your time. I’m here."],
    thinking: ["Putting a thought together", "Preparing a response."],
    speaking: ["Speaking", "You can still speak or interrupt."],
    paused: ["Taking a pause", "Listening continues while the assistant waits."] };
  if ($("assistant-visual").dataset.state !== state) $("assistant-visual").dataset.state = state;
  if ($("assistant-state").textContent !== captions[state][0]) $("assistant-state").textContent = captions[state][0];
  const description = hint || captions[state][1];
  if ($("assistant-hint").textContent !== description) $("assistant-hint").textContent = description;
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
function showHistory(history, pendingUser = "") {
  const user = history.filter((entry) => entry.role === "user" && entry.content).map((entry) => entry.content);
  if (pendingUser) user.push(pendingUser);
  if (user.length) text("transcript", user.join("\n\n"));
  const played = history.filter((entry) => entry.role === "assistant" && !entry.interrupted && entry.content).map((entry) => entry.content);
  if (played.length) text("played", played.join(" "));
}
function eventDetail(event) {
  if (event.kind === "asr") return event.event.text || event.event.kind;
  if (event.kind === "action") return `${event.floor} · ${event.generation} · ${event.emission}`;
  if (event.kind === "interruption") return "Assistant output stopped";
  if (event.kind === "awaiting_asr") return "Waiting for the new utterance";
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
  } else if (event.kind === "action") {
    $("rule-action").textContent = `Rule: ${event.floor} / ${event.generation} / ${event.emission}`;
  } else if (event.kind === "model_ready" && ["asr", "llm", "tts"].includes(event.provider)) {
    const model = profile.models[event.provider];
    if (model.provider !== "mock") {
      const details = event.runtime_details || {};
      const device = event.capabilities?.device || model.device;
      $(`${event.provider}-model`).textContent = `${model.id || model.provider} · ${device}${details.dtype ? ` · ${details.dtype}` : ""}${event.provider === "asr" && model.provider === "kyutai_rust" ? " (worker setting)" : " (loaded)"}`;
    }
  }
}
function snapshot(message) {
  const state = message.state;
  const wasPaused = outputPaused;
  outputPaused = state.output_paused === true;
  if (requestedOutputPause === outputPaused) requestedOutputPause = null;
  if (wasPaused !== outputPaused) status(outputPaused ? "Assistant paused · still listening"
    : $("source").value === "microphone" ? "Listening · speak naturally" : "Running scripted scenario", true);
  $("generation").textContent = `gen ${state.gen_id}`;
  $("queue").textContent = `${state.queued_ms} ms`;
  $("asr-badge").textContent = running ? state.waiting_for_asr ? "RECOGNIZING" : "STREAMING" : "WAITING";
  $("llm-badge").textContent = state.generating ? "DRAFTING" : "IDLE";
  $("tts-badge").textContent = outputPaused || state.paused ? "PAUSED" : state.playing ? "PLAYING" : "IDLE";
  assistantVisual(outputPaused || state.paused ? "paused" : state.playing && state.assistant_rms > .001
    ? "speaking" : state.generating ? "thinking" : "listening",
    state.waiting_for_asr ? "Listening for your correction." : undefined);
  showHistory(state.history, state.pending_user_text); updateMetrics(message.metrics);
  drawWave("user", state.user_rms); drawWave("assistant", state.assistant_rms);
  updateControls();
}

function acknowledgeRendered(message) {
  const receipt = createPlaybackReceipt(message, context, send,
    () => pendingAcks.delete(message.seq), { separateConsumption, previous: lastPlaybackAck });
  lastPlaybackAck = receipt.promise;
  pendingAcks.set(message.seq, receipt);
}

async function refreshMicrophones() {
  if (!navigator.mediaDevices?.enumerateDevices) return;
  const selected = $("microphone-device").value;
  const devices = (await navigator.mediaDevices.enumerateDevices()).filter((item) => item.kind === "audioinput");
  $("microphone-device").replaceChildren(new Option("Default microphone", ""),
    ...devices.filter((item) => item.deviceId && item.deviceId !== "default").map((item, index) =>
      new Option(item.label || `Microphone ${index + 1}`, item.deviceId)));
  if ([...$("microphone-device").options].some((option) => option.value === selected)) {
    $("microphone-device").value = selected;
  }
}

async function prepareAudio(microphone, epoch) {
  const ensureActive = () => {
    if (epoch !== audioEpoch) throw new DOMException("Audio setup cancelled", "AbortError");
  };
  if (!window.isSecureContext) throw new Error("Microphone/audio worklets require localhost or HTTPS.");
  const AudioContextClass = window.AudioContext || window.webkitAudioContext;
  if (!AudioContextClass) throw new Error("This browser does not support Web Audio.");
  if (microphone && !navigator.mediaDevices?.getUserMedia) {
    throw new Error("Microphone capture is unavailable. Open this page on localhost in a browser with microphone support.");
  }
  context = new AudioContextClass();
  // Request permission and unlock audio directly from the click (including Safari).
  const resume = context.resume();
  const stream = microphone ? navigator.mediaDevices.getUserMedia(
    microphoneConstraints($("microphone-device").value)).then((result) => {
      if (epoch !== audioEpoch) {
        result.getTracks().forEach((track) => track.stop());
        throw new DOMException("Microphone request cancelled", "AbortError");
      }
      mediaStream = result;
      return result;
    }) : Promise.resolve(null);
  await Promise.all([resume, stream]);
  ensureActive();
  if (!context.audioWorklet) throw new Error("This browser does not support audio worklets.");
  await context.audioWorklet.addModule("/static/playback-worklet.js");
  ensureActive();
  playbackNode = new AudioWorkletNode(context, "duplex-playback", {
    outputChannelCount: [1], processorOptions: { maxMs: profile.audio_max_ms },
  });
  playbackNode.connect(context.destination);
  playbackNode.port.onmessage = async ({ data }) => {
    if (epoch !== audioEpoch) return;
    if (data.type === "played") acknowledgeRendered(data);
    else if (data.type === "flushed") {
      await Promise.all([...pendingAcks.values()].filter((ack) => ack.gen < data.gen_id).map((ack) => ack.promise));
      if (epoch === audioEpoch) send(data);
    } else if (data.type === "error") {
      showError(data.message); stopSession();
    }
  };
  resampler = new StreamingResampler(24000, context.sampleRate);
  if (microphone) {
    await context.audioWorklet.addModule("/static/capture-worklet.js");
    ensureActive();
    captureNode = new AudioWorkletNode(context, "duplex-capture", {
      processorOptions: { frameMs: profile.frame_ms }, outputChannelCount: [1],
    });
    // Connect to the graph only after the server's ready message.
    microphoneSource = context.createMediaStreamSource(mediaStream);
    mutedSink = context.createGain(); mutedSink.gain.value = 0;
    captureNode.connect(mutedSink).connect(context.destination);
    const track = mediaStream.getAudioTracks()[0];
    if (!track || track.readyState !== "live") throw new Error("The microphone is not active. Check the input device and retry.");
    track.onended = () => { showError("Microphone disconnected. Reconnect it and start a new session."); stopSession(); };
    $("microphone-check").textContent = `${track.label || "Microphone"} · ${context.sampleRate} Hz · ${checkingMicrophone ? "local check only; no recognition or upload" : "ready for capture"}`;
    refreshMicrophones().catch(showError);
    captureNode.port.onmessage = ({ data }) => {
      if (epoch !== audioEpoch) return;
      const rms = Math.sqrt(data.reduce((sum, value) => sum + value * value, 0) / data.length);
      drawWave("user", rms);
      if (checkingMicrophone) return;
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
  ++audioEpoch;
  for (const node of [captureNode, playbackNode]) {
    if (node) { node.port.onmessage = null; node.port.close(); }
  }
  microphoneSource?.disconnect(); captureNode?.disconnect(); mutedSink?.disconnect();
  playbackNode?.disconnect(); mediaStream?.getTracks().forEach((track) => { track.onended = null; track.stop(); });
  for (const ack of pendingAcks.values()) ack.cancel();
  pendingAcks.clear();
  lastPlaybackAck = Promise.resolve();
  const closingContext = context;
  context = null; microphoneSource = captureNode = mutedSink = playbackNode = mediaStream = null;
  clearInterval(clockTimer); clearTimeout(sessionTimer); running = checkingMicrophone = preparing = false;
  sessionReady = outputPaused = false; requestedOutputPause = null;
  if (visualFrame !== null) cancelAnimationFrame(visualFrame);
  visualFrame = null;
  renderActivity(performance.now()); assistantVisual();
  $("mic-state").textContent = "Inactive";
  $("asr-badge").textContent = "STOPPED";
  $("llm-badge").textContent = $("tts-badge").textContent = "IDLE";
  drawWave("user", 0); drawWave("assistant", 0); updateControls();
  $("microphone-check").textContent = "Microphone released. Local check sends no audio to the server.";
  if (closingContext && closingContext.state !== "closed") await closingContext.close();
}

async function checkMicrophone() {
  $("error").hidden = true;
  checkingMicrophone = true;
  animateActivity();
  const epoch = ++audioEpoch;
  updateControls(); status("Requesting microphone access…");
  try {
    await prepareAudio(true, epoch);
    if (epoch !== audioEpoch) return;
    microphoneSource.connect(captureNode);
    $("mic-state").textContent = "Local check · no recognition";
    status("Microphone check · speak and watch the input level", true);
  } catch (error) {
    if (epoch !== audioEpoch) return;
    showError(microphoneError(error)); status("Microphone check failed");
    await cleanupAudio();
  }
}

async function startSession() {
  $("error").hidden = true; running = true; updateControls();
  const epoch = ++audioEpoch;
  sessionReady = outputPaused = false; requestedOutputPause = null;
  currentDraft = ""; currentDraftGeneration = null;
  timelines.user.reset(); timelines.assistant.reset(); animateActivity();
  latestMetrics = {}; pendingAcks.clear(); generation = 0;
  microphoneSequence = microphoneSample = 0; eventOrigin = null;
  $("events").replaceChildren(); $("clock").textContent = "00:00";
  text("transcript", "Your words will appear here.", true);
  text("draft", "Waiting for a meaningful transcript…", true);
  text("played", "The assistant’s spoken words will appear here.", true);
  updateMetrics({}); status("Preparing browser audio…");
  try {
    const microphone = $("source").value === "microphone";
    if (profile.interactive && microphone) {
      await prepareModels(epoch);
      if (epoch !== audioEpoch) return;
    } else if (profile.interactive) {
      profile.models = initialModels; showModels();
    }
    await prepareAudio(microphone, epoch);
    if (epoch !== audioEpoch) return;
    const scheme = location.protocol === "https:" ? "wss" : "ws";
    socket = new WebSocket(`${scheme}://${location.host}/ws`);
    socket.onopen = () => { updateControls(); send({ type: "start", version: 1, mode: $("source").value,
      scenario: $("scenario").value, sample_rate: context.sampleRate,
      silence_ms: Number($("silence").value),
      prepared_id: profile.interactive && microphone ? preparedId : null }); };
    socket.onmessage = ({ data }) => {
      if (epoch !== audioEpoch) return;
      try {
        const message = JSON.parse(data);
        if (message.type === "status") status(message.message);
        else if (message.type === "ready") {
          sessionReady = true; updateControls(); assistantVisual("listening");
          separateConsumption = message.playback_consumption === true;
          if (profile.interactive) {
            profile.mode = microphone ? "real" : "mock";
            $("profile").textContent = microphone ? "Local models" : "Mock · text + tones";
          }
          startedAt = performance.now();
          status(microphone ? "Listening · speak naturally" : "Running scripted scenario", true);
          $("mic-state").textContent = microphone ? "Active throughout output" : "Scripted input";
          $("trace").textContent = message.trace;
          if (microphone) microphoneSource.connect(captureNode);
          const limit = Number($("session-duration").value);
          if (limit) sessionTimer = setTimeout(stopSession, limit * 1000);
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
        } else if (message.type === "error") {
          if (profile.interactive && microphone) preparedId = null;
          showError(message.message); status("Session failed");
        }
      } catch (error) { showError(error); stopSession(); }
    };
    socket.onerror = () => {
      if (epoch === audioEpoch) showError("WebSocket connection failed. Check the local Python server.");
    };
    socket.onclose = async () => {
      if (epoch !== audioEpoch) return;
      if (!$("error").hidden) status("Session failed");
      else if ($("status").textContent !== "Scenario complete") status("Session stopped");
      await cleanupAudio();
    };
  } catch (error) {
    if (epoch !== audioEpoch) return;
    showError(microphoneError(error)); status("Unable to start"); await cleanupAudio();
  }
}
function stopSession() {
  if (preparing) $("model-setup-status").textContent = "Setup stopped on this page. Any download already running continues into the reusable server cache.";
  microphoneSource?.disconnect();
  playbackNode?.port.postMessage({ action: "pause", gen_id: generation });
  send({ type: "stop" }); socket?.close();
  status("Session stopped"); cleanupAudio().catch(showError);
}

$("start").addEventListener("click", startSession);
$("prepare-models").addEventListener("click", async () => {
  $("error").hidden = true;
  const epoch = ++audioEpoch;
  try { await prepareModels(epoch); if (epoch === audioEpoch) status("Models cached · ready to start"); }
  catch (error) { showError(error); status("Model setup failed"); }
});
$("check-microphone").addEventListener("click", checkMicrophone);
$("stop").addEventListener("click", stopSession);
$("pause").addEventListener("click", () => {
  if (!sessionReady || requestedOutputPause !== null) return;
  requestedOutputPause = !outputPaused;
  send({ type: requestedOutputPause ? "pause" : "resume" });
  updateControls();
});
$("interrupt").addEventListener("click", () => send({ type: "interrupt" }));
$("source").addEventListener("change", updateControls);
$("silence").addEventListener("input", () => { $("silence-value").textContent = `${$("silence").value} ms`; });
$("download").addEventListener("click", () => {
  const blob = new Blob([JSON.stringify({ mode: profile.mode, models: profile.models, metrics: latestMetrics,
    trace: $("trace").textContent, note: "Playback ACK is a client rendering estimate including return network time." }, null, 2)],
    { type: "application/json" });
  const link = document.createElement("a"); link.href = URL.createObjectURL(blob);
  link.download = "duplex-session.json"; link.click(); setTimeout(() => URL.revokeObjectURL(link.href), 1000);
});
window.addEventListener("pagehide", () => { send({ type: "stop" }); socket?.close(); cleanupAudio(); });
window.addEventListener("resize", () => renderActivity());

try {
  const response = await fetch("/api/status");
  if (!response.ok) throw new Error("Could not load the server profile.");
  profile = await response.json();
  initialModels = profile.models;
  showModels();
  if (profile.interactive) await setupModelPicker();
  $("source").options[0].disabled = !profile.scenario_available;
  $("source").value = profile.interactive ? "microphone" : profile.scenario_available ? "scenario" : "microphone";
  $("server-os").textContent = `Server: ${profile.host.os} ${profile.host.version} · ${profile.host.architecture}`;
  $("browser-os").textContent = `Browser: ${browserOS()}`;
  $("platform-note").textContent = profile.interactive
    ? `Choose CPU, CUDA or MLX separately for each model. Unavailable devices are disabled. ${modelOptions.note}`
    : profile.host.issues.length ? profile.host.issues.join(" ")
    : `Recommended device overlay: ${profile.host.recommended_overlay}. CUDA: ${profile.host.accelerators.cuda_available ? "available in server PyTorch" : "unavailable in server PyTorch"}. ASR device is configured in the external worker; model readiness is checked at session start.`;
  $("launch-command").textContent = profile.launch_command;
  $("setup-guide").open = !profile.interactive && (!profile.microphone_available || profile.host.issues.length > 0);
  refreshMicrophones().catch(() => {});
  $("scenario").replaceChildren(...profile.scenarios.map((name) => {
    const option = document.createElement("option"); option.value = name;
    option.textContent = scenarioNames[name] || name; return option;
  }));
  $("scenario").value = "basic";
  $("silence").value = profile.silence_ms;
  $("silence-value").textContent = `${profile.silence_ms} ms`;
  $("profile").textContent = profile.interactive ? "Local models" : profile.mode === "mock" ? "Mock · text + tones"
    : profile.mode === "mixed" ? "Mixed · includes mocks" : "Local models";
  $("mode-note").textContent = profile.interactive
    ? ""
    : profile.mode === "mock"
    ? "Mock scenario · scripted words and tones, not recognized or synthesized speech."
    : profile.mode === "mixed"
      ? "This profile mixes real and mock specialists. Check the model labels before interpreting timings or speech output."
      : "";
  status("Ready to start"); updateControls();
} catch (error) { showError(error); status("Server unavailable"); }
drawWave("user", 0); drawWave("assistant", 0);
renderActivity(performance.now());
