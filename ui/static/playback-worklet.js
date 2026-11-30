class DuplexPlayback extends AudioWorkletProcessor {
  constructor(options) {
    super();
    this.queue = [];
    this.offset = 0;
    this.gen = 0;
    this.paused = false;
    this.gain = this.targetGain = 1;
    this.fadeRemaining = 0;
    this.gainStep = 0;
    this.queuedFrames = 0;
    this.maxFrames = Math.ceil(sampleRate * options.processorOptions.maxMs / 1000) + 256;
    this.port.onmessage = ({ data }) => {
      if (data.action === "flush") {
        this.gen = data.gen_id;
        this.queue = [];
        this.offset = 0;
        this.queuedFrames = 0;
        this.paused = false;
        this.gain = this.targetGain = 1;
        this.fadeRemaining = 0;
        this.port.postMessage({ type: "flushed", gen_id: this.gen });
      } else if (["pause", "resume"].includes(data.action) && data.gen_id === this.gen) {
        const target = data.action === "pause" ? 0 : 1;
        const milliseconds = Number.isFinite(data.fade_ms) ? Math.max(0, Math.min(80, data.fade_ms)) : 0;
        this.targetGain = target;
        this.fadeRemaining = Math.round(sampleRate * milliseconds / 1000);
        this.gainStep = this.fadeRemaining ? (target - this.gain) / this.fadeRemaining : 0;
        if (!this.fadeRemaining) this.gain = target;
        this.paused = !this.fadeRemaining && target === 0;
      } else if (data.type === "audio" && data.gen_id === this.gen) {
        if (this.queuedFrames + data.pcm.length > this.maxFrames) {
          this.port.postMessage({ type: "error", message: "Browser playback queue exceeded its limit" });
          return;
        }
        this.queue.push(data);
        this.queuedFrames += data.pcm.length;
      }
    };
  }
  process(inputs, outputs) {
    const output = outputs[0]?.[0];
    if (!output) return true;
    output.fill(0);
    if (this.paused) return true;
    let position = 0;
    while (position < output.length && this.queue.length && !this.paused) {
      const packet = this.queue[0];
      if (this.offset === 0) packet.renderStartFrame = currentFrame + position;
      let count = Math.min(output.length - position, packet.pcm.length - this.offset);
      if (this.fadeRemaining) {
        count = Math.min(count, this.fadeRemaining);
        for (let i = 0; i < count; i++) {
          this.gain += this.gainStep;
          output[position + i] = packet.pcm[this.offset + i] * this.gain;
        }
        this.fadeRemaining -= count;
        if (!this.fadeRemaining) {
          this.gain = this.targetGain;
          this.paused = this.targetGain === 0;
        }
      } else {
        output.set(packet.pcm.subarray(this.offset, this.offset + count), position);
      }
      this.offset += count;
      position += count;
      this.queuedFrames -= count;
      if (this.offset === packet.pcm.length) {
        this.queue.shift();
        this.offset = 0;
        this.port.postMessage({ type: "played", gen_id: packet.gen_id, seq: packet.seq,
          render_start_frame: packet.renderStartFrame, render_frame: currentFrame + position });
      }
    }
    if (!this.queue.length && this.targetGain === 0) {
      this.gain = 0; this.fadeRemaining = 0; this.paused = true;
    }
    return true;
  }
}
registerProcessor("duplex-playback", DuplexPlayback);
