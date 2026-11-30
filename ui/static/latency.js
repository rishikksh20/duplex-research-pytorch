// Bounded timestamps only: no microphone samples or recordings are retained.
export class ResponseLatency {
  constructor(capacity = 6000) { this.capacity = capacity; this.reset(); }
  reset() {
    this.frames = new Array(this.capacity);
    this.position = 0;
    this.seen = new Set();
    this.latest = null;
  }
  capture(sample, samples, rate, now) {
    this.frames[this.position++ % this.capacity] = {sample, samples, rate, now};
  }
  at(wireSample, wireRate) {
    if (!Number.isFinite(wireSample)) return null;
    for (let index = 0; index < Math.min(this.position, this.capacity); index++) {
      const frame = this.frames[(this.position - 1 - index) % this.capacity];
      const sample = wireSample * frame.rate / wireRate;
      if (sample > frame.sample && sample <= frame.sample + frame.samples) {
        return frame.now - (frame.sample + frame.samples - sample) / frame.rate * 1000;
      }
    }
    return null;
  }
  receive(message, now) {
    if (this.seen.has(message.gen_id)) return null;
    const timing = message.input_timing;
    if (!timing) return null;
    const end = this.at(timing.end_sample, message.sample_rate);
    if (end === null || end > now) return null;
    this.seen.add(message.gen_id);
    if (this.seen.size > 64) this.seen.delete(this.seen.values().next().value);
    const start = this.at(timing.start_sample + 1, message.sample_rate);
    this.latest = {generation_id: message.gen_id, end_to_audio_ms: now - end,
      start_to_audio_ms: start === null ? null : now - start};
    return this.latest;
  }
}
