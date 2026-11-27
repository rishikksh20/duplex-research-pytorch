// Browser detection is for permission guidance, never server device selection.
export function browserOS(nav = navigator) {
  const value = `${nav.userAgentData?.platform || nav.platform || ""} ${nav.userAgent || ""}`;
  if (/Android/i.test(value)) return "Android";
  if (/iPhone|iPad|iPod/i.test(value) || (/Mac/i.test(value) && nav.maxTouchPoints > 1)) return "iOS / iPadOS";
  if (/Mac/i.test(value)) return "macOS";
  if (/Win/i.test(value)) return "Windows";
  if (/Linux/i.test(value)) return "Linux";
  return "Unknown OS";
}

export function microphoneConstraints(deviceId) {
  return { audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true,
    autoGainControl: true, ...(deviceId ? { deviceId: { exact: deviceId } } : {}) } };
}

export function microphoneError(error, os = browserOS()) {
  if (["NotAllowedError", "PermissionDeniedError", "SecurityError"].includes(error.name)) {
    return "Microphone access was blocked. Allow it in this site's browser permissions. " +
      (os === "macOS"
        ? "Also enable your browser in System Settings → Privacy & Security → Microphone, then retry."
        : "Check your operating system's microphone privacy settings, then retry.");
  }
  if (["NotFoundError", "DevicesNotFoundError"].includes(error.name)) {
    return "No microphone was found. Connect or enable an input device, then retry.";
  }
  if (["NotReadableError", "TrackStartError"].includes(error.name)) {
    return "The microphone could not be opened. Check the selected input and close other apps using it.";
  }
  if (error.name === "OverconstrainedError") {
    return "The selected microphone is unavailable. Select Default microphone and retry.";
  }
  return error.message || String(error);
}
