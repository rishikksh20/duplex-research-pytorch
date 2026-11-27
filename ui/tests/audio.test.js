import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import vm from "node:vm";
import { encodePCM, decodePCM, StreamingResampler } from "../static/audio-utils.js";
import { browserOS, microphoneConstraints, microphoneError } from "../static/microphone.js";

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
