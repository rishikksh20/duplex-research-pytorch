// The complete append-only journal lives in events.jsonl. This bounded view
// survives prompt-window eviction and replaces partial receipts by stable ID.
export class SessionHistory {
  constructor(capacity = 2048, characters = 1024 * 1024) {
    this.capacity = capacity; this.characters = characters; this.reset();
  }
  reset() { this.entries = new Map(); this.version = 0; this.omitted = 0; this.size = 0; this.floor = 0; }
  merge(entries) {
    for (const entry of entries) {
      const id = entry.entry_id;
      if (!Number.isInteger(id) || id <= this.floor) continue;
      const previous = this.entries.get(id);
      if (JSON.stringify(previous) === JSON.stringify(entry)) continue;
      this.size += (entry.content?.length || 0) - (previous?.content?.length || 0);
      this.entries.set(id, {...entry}); this.version++;
    }
    while (this.entries.size > this.capacity || this.size > this.characters) {
      const id = Math.min(...this.entries.keys());
      this.size -= this.entries.get(id).content?.length || 0;
      this.entries.delete(id); this.floor = Math.max(this.floor, id); this.omitted++;
    }
  }
  ordered() {
    return [...this.entries.values()].sort((a, b) => a.generation_id - b.generation_id || a.entry_id - b.entry_id);
  }
}
