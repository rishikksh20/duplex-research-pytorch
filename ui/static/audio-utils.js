export function encodePCM(pcm) {
  const bytes = new Uint8Array(pcm.length * 4);
  const view = new DataView(bytes.buffer);
  pcm.forEach((sample, index) => view.setFloat32(index * 4, sample, true));
  let binary = "";
  for (const byte of bytes) binary += String.fromCharCode(byte);
  return btoa(binary);
}

export function decodePCM(encoded) {
  const raw = atob(encoded);
  if (raw.length % 4) throw new Error("Invalid float32 audio payload");
  const bytes = Uint8Array.from(raw, (value) => value.charCodeAt(0));
  const view = new DataView(bytes.buffer);
  const result = new Float32Array(raw.length / 4);
  for (let i = 0; i < result.length; i++) result[i] = view.getFloat32(i * 4, true);
  return result;
}

export class StreamingResampler {
  constructor(sourceRate, targetRate) {
    this.step = sourceRate / targetRate;
    this.reset();
  }
  reset() { this.pending = new Float32Array(0); this.position = 0; }
  process(chunk, final = false) {
    const data = new Float32Array(this.pending.length + chunk.length);
    data.set(this.pending);
    data.set(chunk, this.pending.length);
    const output = [];
    while (this.position < data.length && (final || this.position + 1 < data.length)) {
      const left = Math.floor(this.position);
      const right = Math.min(left + 1, data.length - 1);
      const fraction = this.position - left;
      output.push(data[left] * (1 - fraction) + data[right] * fraction);
      this.position += this.step;
    }
    const consumed = Math.min(Math.floor(this.position), Math.max(0, data.length - 1));
    this.pending = data.slice(consumed);
    this.position -= consumed;
    if (final) this.reset();
    return Float32Array.from(output);
  }
}
