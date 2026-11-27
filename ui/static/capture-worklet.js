class DuplexCapture extends AudioWorkletProcessor {
  constructor(options) {
    super();
    this.size = Math.round(sampleRate * options.processorOptions.frameMs / 1000);
    this.buffer = new Float32Array(this.size);
    this.offset = 0;
  }
  process(inputs) {
    const channel = inputs[0]?.[0];
    if (!channel) return true;
    for (const sample of channel) {
      this.buffer[this.offset++] = sample;
      if (this.offset === this.size) {
        this.port.postMessage(this.buffer, [this.buffer.buffer]);
        this.buffer = new Float32Array(this.size);
        this.offset = 0;
      }
    }
    return true;
  }
}
registerProcessor("duplex-capture", DuplexCapture);
