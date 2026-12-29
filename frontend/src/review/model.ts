import { ReviewClip, ReviewEdit, ReviewMark, ReviewPayload } from "../api";
import { CutSegment } from "../projects";

export type Section = { start: number; end: number; label: string };
export type Lyric = {
  start: number;
  end: number;
  text: string;
  x?: number;
  y?: number;
  id?: string;
  words?: { text: string; reading?: string; start: number; end: number; confidence?: number }[];
  translation?: string;
  source?: string;
  confidence?: number;
  locked?: boolean;
};
export type Doc = {
  cuts: CutSegment[];
  clips: ReviewClip[];
  beats: number[];
  sections: Section[];
  lyrics: Lyric[];
};
export type Clip = ReviewClip & { segment_id?: string | null };
export type TrackId = "sections" | "cuts" | "clips" | "transitions" | "lyrics" | "beats" | "music";
export type Selection =
  | { kind: "cut"; id: string; boundary?: number }
  | { kind: "clip"; index: number }
  | { kind: "section"; index: number }
  | { kind: "lyric"; index: number }
  | { kind: "beat"; time: number }
  | { kind: "transition"; index: number }
  | null;

export const MIN_CUT = 0.8;
export const LABEL_WIDTH = 142;

export const TRACKS: { id: TrackId; label: string }[] = [
  { id: "sections", label: "歌曲段落" },
  { id: "cuts", label: "畫面切點" },
  { id: "clips", label: "畫面" },
  { id: "transitions", label: "轉場" },
  { id: "lyrics", label: "歌詞" },
  { id: "beats", label: "拍點" },
  { id: "music", label: "音樂" },
];

export const SECTION_LABELS: Record<string, string> = {
  intro: "前奏",
  verse: "主歌",
  chorus: "副歌",
  bridge: "橋段",
  inst: "間奏",
  outro: "尾奏",
};

export const PURPOSES: Record<string, string> = {
  normal: "一般畫面",
  bridge: "橋段",
  insert: "高速穿插",
};

export const MARK_OPTIONS: { id: ReviewMark; label: string }[] = [
  { id: "keep", label: "保留" },
  { id: "replace", label: "換鏡" },
  { id: "timing", label: "切點" },
  { id: "lyric", label: "歌詞" },
  { id: "note", label: "註解" },
];

export const TRANSITIONS = [
  { id: "cut", label: "硬切" },
  { id: "fade", label: "淡化" },
  { id: "flash", label: "閃白" },
  { id: "dissolve", label: "交叉淡化" },
];

export const EMPTY_DOC: Doc = { cuts: [], clips: [], beats: [], sections: [], lyrics: [] };

export const round = (value: number) => Number(value.toFixed(3));
export const clamp = (value: number, min: number, max: number) => Math.max(min, Math.min(max, value));

export function bounded(value: number, min: number, max: number, fallback: number): number {
  if (!Number.isFinite(value) || min > max + 1e-9) return fallback;
  const result = clamp(value, min, max);
  const rounded = round(result);
  if (rounded < min - 1e-9 || rounded > max + 1e-9) return result;
  return rounded;
}

export function timeToX(time: number, duration: number, width: number): number {
  return duration > 0 ? (time / duration) * width : 0;
}

export function timecode(value: number, fps: number): string {
  const safe = Math.max(0, Number.isFinite(value) ? value : 0);
  const rate = fps > 0 ? fps : 30;
  const totalFrames = Math.floor(safe * rate + 1e-5);
  const nominal = Math.max(1, Math.round(rate));
  const frames = totalFrames % nominal;
  const totalSeconds = Math.floor(totalFrames / nominal);
  const pad = (n: number) => String(n).padStart(2, "0");
  return `${pad(Math.floor(totalSeconds / 60))}:${pad(totalSeconds % 60)}:${pad(frames)}`;
}

export function uniqueTimes(values: number[]): number[] {
  return Array.from(new Set(values.map((item) => round(Number(item))))).sort((a, b) => a - b);
}

export function sectionLabel(label?: string): string {
  return SECTION_LABELS[label || ""] || "段落";
}

export function transitionLabel(value?: string): string {
  return TRANSITIONS.find((item) => item.id === (value || "cut"))?.label || "硬切";
}

export function sourceEnd(clip: ReviewClip): number {
  return round(Number(clip.source_start || 0) + Number(clip.source_duration || 0));
}

export function marksPayload(clips: ReviewClip[]) {
  return clips.map((clip, index) => ({
    index: Number(clip.index ?? index),
    marks: (clip.marks || []) as ReviewMark[],
    comment: clip.comment || "",
    locked: Boolean(clip.locked),
  }));
}

export function collectEdits(original: ReviewClip[], current: ReviewClip[]): ReviewEdit[] {
  const edits: ReviewEdit[] = [];
  current.forEach((clip, index) => {
    const base = original[index];
    if (!base) return;
    const item: ReviewEdit = { index };
    let changed = false;
    if (Number(clip.timeline_end) !== Number(base.timeline_end)) {
      item.timeline_end = Number(clip.timeline_end);
      changed = true;
    }
    if (clip.video_id !== base.video_id || Number(clip.scene_id) !== Number(base.scene_id)) {
      item.video_id = clip.video_id;
      item.scene_id = clip.scene_id;
      changed = true;
    }
    if (
      Number(clip.source_start) !== Number(base.source_start) ||
      Number(clip.source_duration) !== Number(base.source_duration)
    ) {
      item.source_start = Number(clip.source_start);
      item.source_duration = Number(clip.source_duration);
      changed = true;
    }
    if ((clip.transition || "cut") !== (base.transition || "cut")) {
      item.transition = clip.transition || "cut";
      changed = true;
    }
    if (changed) edits.push(item);
  });
  return edits;
}

export function docFromReview(payload: ReviewPayload, cuts?: CutSegment[]): Doc {
  const duration = Number(payload.duration || 0);
  const clips = payload.clips || [];
  const sections = (payload.sections || []).map((item) => ({
    start: Number(item.start || 0),
    end: Number(item.end || item.start || 0),
    label: item.label || "verse",
  }));
  if (!sections.length && duration) sections.push({ start: 0, end: duration, label: "verse" });
  return {
    cuts:
      cuts ||
      clips.map((clip, index) => ({
        id: (clip as Clip).segment_id || `seg_${String(index + 1).padStart(3, "0")}`,
        start: Number(clip.timeline_start || 0),
        end: Number(clip.timeline_end || 0),
        origin: "auto",
        locked: Boolean(clip.locked),
        preferred_video_id: null,
        preferred_scene_id: null,
        note: "",
        purpose: "normal",
      })),
    clips,
    beats: uniqueTimes(payload.beat_times || []),
    sections,
    lyrics: (payload.lyrics || [])
      .map((item): Lyric => ({
        ...Object.fromEntries(
          ["id", "words", "translation", "source", "confidence", "locked"]
            .filter((key) => (item as unknown as Record<string, unknown>)[key] !== undefined)
            .map((key) => [key, (item as unknown as Record<string, unknown>)[key]]),
        ),
        start: Number(item.start || 0),
        end: Number(item.end || item.start || 0),
        text: item.text || "",
        ...(item.x != null && item.y != null ? { x: Number(item.x), y: Number(item.y) } : {}),
      }))
      .sort((a, b) => a.start - b.start || a.end - b.end),
  };
}

export function clipsForCut(doc: Doc, cut: CutSegment): number[] {
  const exact: number[] = [];
  doc.clips.forEach((clip, index) => {
    if ((clip as Clip).segment_id === cut.id) exact.push(index);
  });
  if (exact.length) return exact;
  const middle = (cut.start + cut.end) / 2;
  const index = doc.clips.findIndex(
    (clip) => middle >= Number(clip.timeline_start || 0) && middle < Number(clip.timeline_end || 0),
  );
  return index >= 0 ? [index] : [];
}

export function cutAt(cuts: CutSegment[], time: number): number {
  if (!cuts.length) return -1;
  const index = cuts.findIndex((cut) => time >= cut.start && time < cut.end);
  if (index >= 0) return index;
  return time >= cuts[cuts.length - 1].end ? cuts.length - 1 : 0;
}

export function cutForClip(doc: Doc, index: number): number {
  const clip = doc.clips[index] as Clip | undefined;
  if (!clip) return -1;
  if (clip.segment_id) {
    const exact = doc.cuts.findIndex((cut) => cut.id === clip.segment_id);
    if (exact >= 0) return exact;
  }
  return cutAt(doc.cuts, (Number(clip.timeline_start || 0) + Number(clip.timeline_end || 0)) / 2);
}

export function cutLocked(doc: Doc, index: number): boolean {
  const cut = doc.cuts[index];
  if (!cut) return true;
  if (cut.locked) return true;
  return doc.clips.some((clip) => (clip as Clip).segment_id === cut.id && clip.locked);
}

export function cutBounds(cuts: CutSegment[], boundary: number): [number, number] | null {
  if (boundary <= 0 || boundary >= cuts.length) return null;
  const left = cuts[boundary - 1];
  const right = cuts[boundary];
  return [
    Math.min(left.start + MIN_CUT, left.end),
    Math.max(right.end - MIN_CUT, right.start),
  ];
}

export function moveCut(doc: Doc, boundary: number, time: number): Doc {
  const limits = cutBounds(doc.cuts, boundary);
  if (!limits || cutLocked(doc, boundary - 1) || cutLocked(doc, boundary)) return doc;
  const left = doc.cuts[boundary - 1];
  const next = bounded(time, limits[0], limits[1], left.end);
  if (next === left.end) return doc;
  return {
    ...doc,
    cuts: doc.cuts.map((cut, index) => {
      if (index === boundary - 1) return { ...cut, end: next, origin: "manual" };
      if (index === boundary) return { ...cut, start: next, origin: "manual" };
      return cut;
    }),
  };
}

export function newCutId(cuts: CutSegment[]): string {
  let n = cuts.length + 1;
  const ids = new Set(cuts.map((cut) => cut.id));
  while (ids.has(`seg_${String(n).padStart(3, "0")}`)) n += 1;
  return `seg_${String(n).padStart(3, "0")}`;
}

export type Anchor = { time: number; label: string };

export function snapTime(
  time: number,
  anchors: Anchor[],
  enabled: boolean,
  pixelsPerSecond: number,
): { time: number; anchor: Anchor | null } {
  if (!enabled) return { time: round(time), anchor: null };
  const threshold = 8 / Math.max(pixelsPerSecond, 0.001);
  let best: Anchor | null = null;
  let distance = Infinity;
  for (const anchor of anchors) {
    const d = Math.abs(anchor.time - time);
    if (d < distance) {
      distance = d;
      best = anchor;
    }
  }
  if (best && distance <= threshold) return { time: best.time, anchor: best };
  return { time: round(time), anchor: null };
}

export function same(a: unknown, b: unknown): boolean {
  return a === b || JSON.stringify(a) === JSON.stringify(b);
}

export class EditorError extends Error {
  status: number;
  detail: unknown;
  constructor(message: string, status: number, detail: unknown) {
    super(message);
    this.status = status;
    this.detail = detail;
  }
}

export async function request<T>(url: string, method = "GET", body?: unknown, keepalive = false): Promise<T> {
  const init: RequestInit = { method, credentials: "same-origin" };
  if (body !== undefined) {
    init.headers = { "Content-Type": "application/json" };
    init.body = JSON.stringify(body);
  }
  if (keepalive && typeof init.body === "string" && init.body.length < 60000) init.keepalive = true;
  const response = await fetch(url, init);
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) {
    const detail = payload?.detail;
    let message = `請求失敗（${response.status}）`;
    if (typeof detail === "string") message = detail;
    else if (Array.isArray(detail)) message = detail.map((item: any) => item.msg || String(item)).join("；");
    else if (detail && typeof detail === "object") message = detail.message || JSON.stringify(detail);
    throw new EditorError(message, response.status, detail);
  }
  return payload as T;
}

export function errorText(error: unknown, fallback: string): string {
  return error instanceof Error ? error.message : fallback;
}
