// A bounded, time-based energy history. Empty intervals stay silent.
export class AudioTimeline {
  constructor(durationMs = 8000, bins = 100) {
    this.bins = bins;
    this.stepMs = durationMs / bins;
    this.reset();
  }

  reset() {
    this.slots = Array.from({ length: this.bins }, () => ({ index: -1, level: 0 }));
  }

  observe(level, nowMs) {
    const index = Math.floor(nowMs / this.stepMs);
    const slot = this.slots[index % this.bins];
    const value = Number.isFinite(level) ? Math.max(0, Math.min(1, level)) : 0;
    if (slot.index !== index) { slot.index = index; slot.level = value; }
    else slot.level = Math.max(slot.level, value);
  }

  values(nowMs) {
    const last = Math.floor(nowMs / this.stepMs);
    return Array.from({ length: this.bins }, (_, offset) => {
      const index = last - this.bins + 1 + offset;
      if (index < 0) return 0;
      const slot = this.slots[index % this.bins];
      return slot.index === index ? slot.level : 0;
    });
  }
}
