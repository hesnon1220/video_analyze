export type BatchLimits = {
  maxCount: number;
  maxBytes: number;
  maxDurationSec: number;
};

export type BatchMedia = {
  file: File;
  duration: number;
};

export function planBatches(items: BatchMedia[], limits: BatchLimits): BatchMedia[][] {
  const maxCount = Math.max(1, limits.maxCount);
  const maxBytes = Math.max(1, limits.maxBytes);
  const maxDuration = Math.max(0, limits.maxDurationSec);
  const batches: BatchMedia[][] = [];
  let current: BatchMedia[] = [];
  let currentBytes = 0;
  let currentDuration = 0;

  const flush = () => {
    if (!current.length) return;
    batches.push(current);
    current = [];
    currentBytes = 0;
    currentDuration = 0;
  };

  for (const item of items) {
    const size = Math.max(0, item.file.size);
    const duration = Math.max(0, item.duration || 0);
    const overflow =
      current.length > 0 &&
      (current.length >= maxCount ||
        currentBytes + size > maxBytes ||
        (maxDuration > 0 && duration > 0 && currentDuration + duration > maxDuration));
    if (overflow) flush();
    current.push(item);
    currentBytes += size;
    currentDuration += duration;
  }
  flush();
  return batches;
}

export function readVideoDuration(file: File, signal?: AbortSignal): Promise<number> {
  return new Promise((resolve) => {
    if (signal?.aborted) {
      resolve(0);
      return;
    }
    const url = URL.createObjectURL(file);
    const video = document.createElement("video");
    video.preload = "metadata";
    video.muted = true;
    video.playsInline = true;
    let settled = false;

    const finish = (value: number) => {
      if (settled) return;
      settled = true;
      window.clearTimeout(timer);
      signal?.removeEventListener("abort", onAbort);
      video.onloadedmetadata = null;
      video.ondurationchange = null;
      video.onerror = null;
      video.removeAttribute("src");
      video.load();
      window.setTimeout(() => URL.revokeObjectURL(url), 250);
      resolve(Number.isFinite(value) && value > 0 ? value : 0);
    };

    const onAbort = () => finish(0);
    const readDuration = () => {
      if (Number.isFinite(video.duration) && video.duration > 0) {
        finish(video.duration);
      }
    };

    const timer = window.setTimeout(() => finish(0), 8000);
    signal?.addEventListener("abort", onAbort);
    video.onloadedmetadata = readDuration;
    video.ondurationchange = readDuration;
    video.onerror = () => finish(0);
    video.src = url;
  });
}

export function formatDuration(seconds: number): string {
  if (!seconds) return "長度待確認";
  const total = Math.round(seconds);
  const minutes = Math.floor(total / 60);
  const remain = total % 60;
  return `${minutes} 分 ${remain} 秒`;
}
