// Worklet consumption returns buffer credit immediately. History confirmation
// still waits for the output timestamp; these are deliberately separate signals.
export function createPlaybackReceipt(message, context, send, complete = () => {},
  { now = () => performance.now(), setTimer = setTimeout, clearTimer = clearTimeout,
    separateConsumption = true, previous = Promise.resolve() } = {}) {
  if (separateConsumption) send({ type: "consumed", gen_id: message.gen_id, seq: message.seq,
    render_start_frame: message.render_start_frame, render_frame: message.render_frame,
    render_sample_rate: context.sampleRate });
  let resolve;
  let cancelled = false;
  const promise = new Promise((done) => { resolve = done; });
  const renderedTime = message.render_frame / context.sampleRate;
  const stamp = context.getOutputTimestamp?.();
  const target = stamp?.performanceTime > 0
    ? stamp.performanceTime + (renderedTime - stamp.contextTime) * 1000
    : now() + (renderedTime - context.currentTime + (context.outputLatency || context.baseLatency || 0)) * 1000;
  const timer = setTimer(async () => {
    // Output timestamp estimates can jitter. Keep physical confirmations in
    // packet order even when a later packet's timer expires first.
    await previous;
    if (!cancelled) {
      send({ type: "played", gen_id: message.gen_id, seq: message.seq });
      complete();
    }
    resolve();
  }, Math.max(0, target - now()));
  return { gen: message.gen_id, promise, resolve, timer,
    cancel: () => { cancelled = true; clearTimer(timer); resolve(); } };
}
