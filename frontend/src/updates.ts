import { useSyncExternalStore } from "react";
import { UpdateAction, UpdateMode, UpdateStatus, fetchUpdates, isDesktop, runUpdate, setUpdateMode } from "./api";
import { flushSaves } from "./workflow";

// One poller shared by the notice bar and the settings page.
let latest: UpdateStatus | null = null;
let timer: number | undefined;
let hurriedUntil = 0;
const listeners = new Set<() => void>();

function publish(next: UpdateStatus) {
  latest = next;
  listeners.forEach((listener) => listener());
}

function schedule() {
  window.clearTimeout(timer);
  if (!listeners.size || latest?.restarting || (latest && !latest.supported)) return;
  const active = !latest || latest.pending || latest.state === "checking" || latest.state === "downloading";
  const delay = active || Date.now() < hurriedUntil ? 1000 : 15000;
  timer = window.setTimeout(refresh, delay);
}

async function refresh() {
  try {
    const next = await fetchUpdates();
    if (!latest?.restarting) publish(next);
  } catch {
    // The backend may be restarting; keep what was shown.
  }
  schedule();
}

function subscribe(listener: () => void) {
  if (!isDesktop()) return () => undefined;
  listeners.add(listener);
  if (listeners.size === 1) void refresh();
  return () => {
    listeners.delete(listener);
    if (!listeners.size) window.clearTimeout(timer);
  };
}

export const useUpdates = () => useSyncExternalStore(subscribe, () => latest);

async function change(request: Promise<UpdateStatus>) {
  const next = await request;
  // The launcher picks commands up within a moment.
  hurriedUntil = Date.now() + 5000;
  publish(next);
  schedule();
  return next;
}

export async function updateAction(action: UpdateAction) {
  if (action === "apply" || action === "rollback") await flushSaves();
  return change(runUpdate(action));
}
export const changeUpdateMode = (mode: UpdateMode) => change(setUpdateMode(mode));
