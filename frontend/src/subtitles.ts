import { Project, projectBase } from "./projects";

export type SubtitleWord = {
  text: string;
  reading?: string;
  start: number;
  end: number;
  confidence?: number;
};

export type SubtitleLine = {
  id?: string;
  start: number;
  end: number;
  text: string;
  translation?: string;
  words?: SubtitleWord[];
  source?: string;
  confidence?: number;
  locked?: boolean;
  x?: number;
  y?: number;
};

export type SubtitleAlign = "left" | "center" | "right";

export type SubtitleRow = {
  // Horizontal anchor: left edge, center, or right edge, depending on alignment.
  x: number | null;
  y: number | null;
  align: SubtitleAlign | null;
};

export type SubtitleSettings = {
  align?: SubtitleAlign;
  rows?: SubtitleRow[];
  size: number;
  margin: number;
  layout: "single" | "double" | "bilingual";
  early: boolean;
  font: string;
  color: string;
  highlight_color: string;
  outline_color: string;
  outline: number;
  shadow: number;
  bold: boolean;
  karaoke: boolean;
  annotation: "none" | "hiragana" | "romaji" | "pinyin" | "zhuyin";
  language: "auto" | "ja" | "zh" | "en" | "ko";
  x: number | null;
  y: number | null;
  auto_generate: boolean;
  title: string;
  artist: string;
  reading_dict: Record<string, string>;
};

export type SubtitleEvent = {
  index: number;
  start: number;
  end: number;
  row: number;
  fade: number;
  x: number;
  y: number;
  size: number;
  line_height?: number;
  lines: string[];
  align?: SubtitleAlign;
  anchor_x?: number;
  ruby: string;
  ruby_parts?: { row: number; start: number; end: number; text: string }[];
  ruby_size: number;
  ruby_y: number;
  translation: string[];
  translation_size: number;
  translation_y: number;
  translation_x?: number;
  translation_align?: SubtitleAlign;
  translation_anchor_x?: number;
};

export function subtitleRows(settings: SubtitleSettings): SubtitleRow[] {
  return [0, 1].map((index) => ({
    x: settings.rows?.[index]?.x ?? null,
    y: settings.rows?.[index]?.y ?? null,
    align: settings.rows?.[index]?.align ?? null,
  }));
}

export type LyricCandidate = {
  id: string;
  title?: string;
  artist?: string;
  duration?: number;
  source?: string;
  url?: string;
  synced?: boolean;
  text?: string;
  album?: string;
  version?: string;
  instrumental?: boolean;
  readings?: Record<string, Record<string, string>>;
};

export type SubtitleTask = {
  id?: string;
  status?: "running" | "succeeded" | "failed" | "cancelled" | "applied";
  progress?: number;
  message?: string;
  mode?: string;
  lyrics?: SubtitleLine[];
  source?: string;
  language?: string;
  warnings?: string[];
  candidates?: LyricCandidate[];
  title?: string;
  artist?: string;
};

export type SubtitleData = {
  settings: SubtitleSettings;
  lyrics: SubtitleLine[];
  version: string;
  duration: number;
  width: number;
  height: number;
  fonts: string[];
  events: SubtitleEvent[];
  task: SubtitleTask;
  can_undo: boolean;
  has_clean_video: boolean;
  has_film: boolean;
  film_container: string;
  audio_name: string;
  subtitle_output: string;
};

export const LAYOUT_LABELS: Record<string, string> = {
  single: "單排",
  double: "雙排交替",
  bilingual: "原文與翻譯",
};

export const OUTPUT_LABELS: Record<string, string> = {
  burn: "燒錄到影片",
  embed: "封裝為字幕軌",
  none: "不加入影片",
};

export const SOURCE_LABELS: Record<string, string> = {
  web: "網路歌詞",
  lrclib: "LRCLIB",
  netease: "網易雲音樂",
  kugou: "酷狗音樂",
  qqmusic: "QQ 音樂",
  vocadb: "VocaDB",
  utanet: "歌ネット",
  jlyric: "J-Lyric",
  utaten: "UtaTen",
  lyricsovh: "lyrics.ovh",
  asr: "語音辨識",
  import: "匯入",
  manual: "手動修改",
  user: "使用者提供",
  provided: "使用者提供",
};

export const VERSION_LABELS: Record<string, string> = {
  original: "",
  instrumental: "無人聲版",
  tv: "電視版",
  live: "現場版",
  cover: "翻唱",
  remix: "混音版",
  acoustic: "不插電版",
};

export function lyricSearchLink(term: string): string {
  const word = /[\u3040-\u30ff\u4e00-\u9fff]/.test(term) ? "歌詞" : "lyrics";
  return `https://www.google.com/search?q=${encodeURIComponent(`${term} ${word}`.trim())}`;
}

export function subtitleUrl(project: Project, suffix = "", params: Record<string, string> = {}): string {
  const query = new URLSearchParams(params);
  if (project.active_job_id) query.set("job_id", project.active_job_id);
  const text = query.toString();
  return `${projectBase(project.id)}/subtitles${suffix}${text ? `?${text}` : ""}`;
}

export function newId(): string {
  return `lyr_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 8)}`;
}

export function roundTime(value: number): number {
  return Math.round(value * 1000) / 1000;
}

export function distribute(text: string, start: number, end: number): SubtitleWord[] {
  const chars = Array.from(text);
  return chars.map((char, index) => ({
    text: char,
    reading: "",
    start: roundTime(start + ((end - start) * index) / Math.max(1, chars.length)),
    end: roundTime(start + ((end - start) * (index + 1)) / Math.max(1, chars.length)),
  }));
}

export function retime(line: SubtitleLine, start: number, end: number): SubtitleLine {
  const oldLength = line.end - line.start;
  const ratio = oldLength > 0 ? (end - start) / oldLength : 1;
  const map = (value: number) => roundTime(Math.max(start, Math.min(end, start + (value - line.start) * ratio)));
  return {
    ...line,
    start: roundTime(start),
    end: roundTime(end),
    ...(line.words ? { words: line.words.map((word) => ({ ...word, start: map(word.start), end: map(word.end) })) } : {}),
  };
}

export function clock(value: number): string {
  const safe = Math.max(0, Number(value) || 0);
  const minutes = Math.floor(safe / 60);
  return `${String(minutes).padStart(2, "0")}:${(safe - minutes * 60).toFixed(1).padStart(4, "0")}`;
}

export function fontFamily(font: string): string {
  return `"${font}", "Noto Sans CJK TC", "Noto Sans JP", "Microsoft JhengHei", sans-serif`;
}
