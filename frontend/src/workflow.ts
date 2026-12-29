import { ReactNode, createElement } from "react";

type Saver = () => Promise<boolean | void>;
const savers = new Set<Saver>();
let status = "";
const listeners = new Set<() => void>();

export function registerSaver(saver: Saver): () => void {
  savers.add(saver);
  return () => {
    savers.delete(saver);
  };
}

export function hasSavers(): boolean {
  return savers.size > 0;
}

export async function flushSaves(): Promise<void> {
  for (const saver of Array.from(savers)) {
    const result = await saver();
    if (result === false) throw new Error("保存失敗，請修正問題後再切換頁面。");
  }
}

export function setSaveStatus(next: string) {
  if (status === next) return;
  status = next;
  listeners.forEach((listener) => listener());
}

export function getSaveStatus(): string {
  return status;
}

export function subscribeSaveStatus(listener: () => void): () => void {
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
  };
}

export function rememberRenderOrigin(projectId: string, step: string) {
  window.sessionStorage.setItem(`amv.render-origin.${projectId}`, step);
}

export function takeRenderOrigin(projectId: string): string {
  const key = `amv.render-origin.${projectId}`;
  const value = window.sessionStorage.getItem(key) || "";
  window.sessionStorage.removeItem(key);
  return value;
}

export function WorkflowFooter({
  back,
  info,
  children,
}: {
  back?: ReactNode;
  info?: ReactNode;
  children?: ReactNode;
}) {
  return createElement(
    "footer",
    { className: "workflow-footer", "data-testid": "workflow-footer" },
    createElement("div", { className: "workflow-back" }, back),
    createElement("div", { className: "workflow-info" }, info),
    createElement("div", { className: "workflow-next" }, children),
  );
}
