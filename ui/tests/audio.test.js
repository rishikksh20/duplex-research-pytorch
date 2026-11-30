import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import vm from "node:vm";
import { encodePCM, decodePCM, StreamingResampler } from "../static/audio-utils.js";
import { browserOS, microphoneConstraints, microphoneError } from "../static/microphone.js";
import { createPlaybackReceipt } from "../static/playback-acks.js";
import { AudioTimeline } from "../static/audio-timeline.js";

test("audio tracks use elapsed time and leave missing intervals silent", () => {
  const timeline = new AudioTimeline();
  timeline.observe(.3, 0);
  timeline.observe(.1, 20);
  assert.equal(timeline.values(0).at(-1), .3);
  const delayed = timeline.values(800);
  assert.equal(delayed.at(-11), .3);
  assert.ok(delayed.slice(-10).every((value) => value === 0));
  assert.ok(timeline.values(8000).every((value) => value === 0));
});

test("audio history stays bounded across long captures and resets between sessions", () => {
  const timeline = new AudioTimeline();
  for (let index = 0; index < 10000; index++) timeline.observe(.2, index * 20);
  assert.equal(timeline.slots.length, 100);
  assert.ok(timeline.values(199980).every((value) => value === .2));
  timeline.reset();
  assert.ok(timeline.values(199980).every((value) => value === 0));
});

test("buffer credits are returned before delayed output confirmation", async () => {
  const messages = [], timers = [];
  const receipt = createPlaybackReceipt({gen_id: 3, seq: 1, render_start_frame: 0, render_frame: 480},
    {sampleRate: 24000, currentTime: 0, outputLatency: 0.25},
    (message) => messages.push(message), () => {},
    {now: () => 1000, setTimer: (callback, delay) => {timers.push({callback, delay});return 1;}});
  assert.deepEqual(messages.map((message) => message.type), ["consumed"]);
  assert.equal(timers[0].delay, 270);
  timers[0].callback(); await receipt.promise;
  assert.deepEqual(messages.map((message) => message.type), ["consumed", "played"]);
});

test("jittered output timers preserve confirmation order and cleanup cancels waiting ACKs", async () => {
  const messages = [], timers = [];
  const context = {sampleRate: 24000, currentTime: 0, outputLatency: 0.25};
  const options = {now: () => 1000, setTimer: (callback) => {timers.push(callback);return 1;}, clearTimer: () => {}};
  const first = createPlaybackReceipt({gen_id: 1, seq: 1, render_frame: 480}, context,
    (message) => messages.push(message), () => {}, options);
  const second = createPlaybackReceipt({gen_id: 1, seq: 2, render_frame: 960}, context,
    (message) => messages.push(message), () => {}, {...options, previous: first.promise});
  timers[1](); await Promise.resolve();
  assert.equal(messages.filter((item) => item.type === "played").length, 0);
  timers[0](); await second.promise;
  assert.deepEqual(messages.filter((item) => item.type === "played").map((item) => item.seq), [1, 2]);
  let unblock;
  const third = createPlaybackReceipt({gen_id: 1, seq: 3, render_frame: 1440}, context,
    (message) => messages.push(message), () => {}, {...options, previous: new Promise((resolve) => {unblock = resolve;})});
  timers[2](); third.cancel(); unblock(); await third.promise; await Promise.resolve();
  assert.equal(messages.filter((item) => item.type === "played").length, 2);
});

test("legacy servers receive only the combined played acknowledgement", async () => {
  const messages = []; let timer;
  const receipt = createPlaybackReceipt({gen_id: 1, seq: 1, render_frame: 480},
    {sampleRate: 24000, currentTime: 0}, (message) => messages.push(message), () => {},
    {now: () => 0, setTimer: (callback) => {timer = callback;}, separateConsumption: false});
  assert.equal(messages.length, 0); timer(); await receipt.promise;
  assert.deepEqual(messages.map((item) => item.type), ["played"]);
});

test("OS detection distinguishes desktop macOS from iPad and other browser hosts", () => {
  assert.equal(browserOS({ userAgentData: { platform: "macOS" } }), "macOS");
  assert.equal(browserOS({ platform: "MacIntel", maxTouchPoints: 0 }), "macOS");
  assert.equal(browserOS({ platform: "MacIntel", maxTouchPoints: 5 }), "iOS / iPadOS");
  assert.equal(browserOS({ platform: "Win32" }), "Windows");
  assert.equal(browserOS({ platform: "Linux", userAgent: "Android" }), "Android");
  assert.equal(browserOS({ platform: "Linux" }), "Linux");
});

test("microphone requests honor the selected input and give actionable permission errors", () => {
  assert.equal(microphoneConstraints("").audio.deviceId, undefined);
  assert.deepEqual(microphoneConstraints("usb-mic").audio.deviceId, { exact: "usb-mic" });
  assert.equal(microphoneConstraints("").audio.echoCancellation, true);
  assert.match(microphoneError({ name: "NotAllowedError" }, "macOS"), /System Settings/);
  assert.match(microphoneError({ name: "NotAllowedError" }, "Windows"), /privacy settings/);
  assert.match(microphoneError({ name: "NotFoundError" }), /No microphone/);
  assert.match(microphoneError({ name: "OverconstrainedError" }), /Default microphone/);
});

test("float32 protocol uses little endian and preserves audio", () => {
  const pcm = Float32Array.from([0, 0.2, -0.8, 1]);
  assert.deepEqual(decodePCM(encodePCM(pcm)), pcm);
  assert.throws(() => decodePCM(btoa("bad")));
});

test("stream resampling stays continuous across packet boundaries", () => {
  const data = Float32Array.from({ length: 4800 }, (_, index) => Math.sin(index * 0.02));
  const stream = new StreamingResampler(24000, 48000);
  const pieces = [];
  for (let start = 0; start < data.length; start += 480) {
    pieces.push(...stream.process(data.slice(start, start + 480), start + 480 === data.length));
  }
  const expected = new StreamingResampler(24000, 48000).process(data, true);
  assert.equal(pieces.length, 9600);
  assert.deepEqual(Float32Array.from(pieces), expected);
});

function worklet(name) {
  let Processor;
  const sandbox = { sampleRate: 24000, currentFrame: 0, Float32Array,
    AudioWorkletProcessor: class { constructor() { this.port = { postMessage: (data) => this.messages.push(data) }; this.messages = []; } },
    registerProcessor: (_, Type) => { Processor = Type; } };
  vm.createContext(sandbox);
  vm.runInContext(fs.readFileSync(new URL(`../static/${name}-worklet.js`, import.meta.url), "utf8"), sandbox);
  return new Processor({ processorOptions: { frameMs: 20, maxMs: 240 } });
}

test("capture never gates on assistant output and emits exact frames", () => {
  const capture = worklet("capture");
  for (let i = 0; i < 15; i++) capture.process([[new Float32Array(128).fill(0.1)]]);
  assert.equal(capture.messages.length, 4);
  assert.ok(capture.messages.every((frame) => frame.length === 480));
});

test("playback ACK follows rendering, pause retains data, flush rejects stale audio", () => {
  const sink = worklet("playback");
  sink.port.onmessage({ data: { type: "audio", gen_id: 0, seq: 1, pcm: new Float32Array(480).fill(0.5) } });
  assert.equal(sink.messages.length, 0);
  sink.port.onmessage({ data: { action: "pause", gen_id: 0 } });
  const out = new Float32Array(128);
  sink.process([], [[out]]);
  assert.ok(out.every((sample) => sample === 0));
  sink.port.onmessage({ data: { action: "resume", gen_id: 0 } });
  for (let i = 0; i < 4; i++) sink.process([], [[out]]);
  assert.equal(sink.messages[0].type, "played");
  assert.equal(sink.messages[0].seq, 1);
  sink.port.onmessage({ data: { action: "flush", gen_id: 1 } });
  sink.port.onmessage({ data: { type: "audio", gen_id: 0, seq: 2, pcm: new Float32Array(480).fill(1) } });
  sink.process([], [[out]]);
  assert.ok(out.every((sample) => sample === 0));
  assert.equal(sink.messages.at(-1).type, "flushed");
});
