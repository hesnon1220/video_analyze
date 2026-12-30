import { useState } from "react";
import { AnalysisPayload } from "./api";

const DISMISSED_KEY = "amv.analysis-notes.dismissed";

export function textList(value: unknown): string[] {
  return Array.isArray(value) ? value.filter((item): item is string => typeof item === "string" && item.trim() !== "") : [];
}

function readDismissed(): string[] {
  try {
    return textList(JSON.parse(window.localStorage.getItem(DISMISSED_KEY) || "[]"));
  } catch {
    return [];
  }
}

export function AnalysisNotes({ notes, dismissKey }: { notes?: unknown; dismissKey?: string }) {
  const items = textList(notes);
  const signature = dismissKey ? `${dismissKey}:${items.join("\n")}` : "";
  const [dismissed, setDismissed] = useState<string[]>(() => (dismissKey ? readDismissed() : []));
  if (!items.length || (signature && dismissed.includes(signature))) return null;

  function dismiss() {
    const next = [...readDismissed().filter((item) => item !== signature), signature].slice(-50);
    setDismissed(next);
    try {
      window.localStorage.setItem(DISMISSED_KEY, JSON.stringify(next));
    } catch {
      // Stays hidden until the page reloads.
    }
  }

  return (
    <div className="project-notice analysis-notes" role="status" data-testid="analysis-notes">
      <div>
        <strong>分析提醒</strong>
        <ul>
          {items.map((item, index) => (
            <li key={index}>{item}</li>
          ))}
        </ul>
      </div>
      {signature ? (
        <button type="button" className="secondary" onClick={dismiss}>
          知道了
        </button>
      ) : null}
    </div>
  );
}

export function SceneTags({ tags }: { tags?: unknown }) {
  const items = textList(tags);
  if (!items.length) return null;
  return (
    <ul className="scene-tags" aria-label="鏡頭標籤" data-testid="scene-tags">
      {items.map((item, index) => (
        <li key={index}>{item}</li>
      ))}
    </ul>
  );
}

const METHOD_LABELS: Record<string, string> = {
  transnet: "TransNetV2",
  histogram: "直方圖加幀差",
  beat_this: "Beat This!",
  librosa: "librosa",
  ppocr: "PP-OCRv6",
  siglip: "SigLIP 2",
  vlm: "視覺語言模型",
  heuristic: "規則判斷",
  rules: "規則判斷",
};

function methodText(values: (string | undefined)[]): string {
  const labels = values.map((value) => (value && METHOD_LABELS[value]) || "").filter(Boolean);
  return Array.from(new Set(labels)).join("、");
}

export function AnalysisMethods({ analysis }: { analysis: AnalysisPayload }) {
  const videos = analysis.videos || [];
  const parts = [
    ["鏡頭切割", methodText(videos.map((video) => video.scene_method))],
    ["拍點偵測", methodText([analysis.beat_source])],
    ["文字偵測", methodText(videos.map((video) => video.text_method))],
    ["鏡頭描述", methodText(videos.map((video) => video.caption_source))],
  ]
    .filter(([, value]) => value)
    .map(([label, value]) => `${label}：${value}`);
  if (!parts.length) return null;
  return (
    <p className="meta" data-testid="analysis-methods">
      {parts.join(" · ")}
    </p>
  );
}
