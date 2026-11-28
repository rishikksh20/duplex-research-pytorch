class DuplexPlayback extends AudioWorkletProcessor {
  constructor(options) {
    super();
    this.queue = [];
    this.offset = 0;
    this.gen = 0;
    this.paused = false;
    this.queuedFrames = 0;
    this.maxFrames = Math.ceil(sampleRate * options.processorOptions.maxMs / 1000) + 256;
    this.port.onmessage = ({ data }) => {
      if (data.action === "flush") {
        this.gen = data.gen_id;
        this.queue = [];
        this.offset = 0;
        this.queuedFrames = 0;
        this.paused = false;
        this.port.postMessage({ type: "flushed", gen_id: this.gen });
      } else if (data.action === "pause" && data.gen_id === this.gen) {
        this.paused = true;
      } else if (data.action === "resume" && data.gen_id === this.gen) {
        this.paused = false;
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
    while (position < output.length && this.queue.length) {
      const packet = this.queue[0];
      if (this.offset === 0) packet.renderStartFrame = currentFrame + position;
      const count = Math.min(output.length - position, packet.pcm.length - this.offset);
      output.set(packet.pcm.subarray(this.offset, this.offset + count), position);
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
    return true;
  }
}
registerProcessor("duplex-playback", DuplexPlayback);
