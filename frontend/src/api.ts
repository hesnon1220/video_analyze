export type JobRecord = {
  id: string;
  status: "uploading" | "queued" | "running" | "succeeded" | "failed";
  progress: number;
  message: string;
  error: string | null;
  cancel_requested?: boolean;
  render_only?: boolean;
  created_at?: string;
  inputs?: {
    style?: string;
    beats_per_cut?: number;
    use_character?: boolean;
    use_vocals?: boolean;
    review_render?: boolean;
  };
  result: null | {
    output: string;
    export_dir?: string;
    bpm?: number;
    hold_beats?: number;
    insert_beats?: number;
    hold_target_sec?: number;
    clip_count?: number;
    duration?: number;
    lyric_count?: number;
    style?: string;
    analysis_source?: string;
    vocals_isolated?: boolean;
    lyric_alignment?: string;
    beat_source?: string;
    structure_source?: string;
    section_count?: number;
    director_source?: string;
    has_subtitles?: boolean;
    subtitle_size?: number;
    analysis_notes?: string[];
  };
};

export type StyleOption = {
  id: string;
  label: string;
  beats_per_cut: number;
};

export type FeatureMode = "auto" | "on" | "off";
export type FeatureName = "text_detect" | "beat_this" | "transnet" | "semantic";

export type PlatformSettings = {
  llm: {
    base_url: string;
    model: string;
    api_key_set: boolean;
    director_mode: "rules" | "llm_mcp";
    max_tool_steps: number;
  };
  rhythm: { beats_per_cut: number };
  editing: {
    style: string;
    min_clip_length: number;
    max_clip_length: number;
    hold_min_sec: number;
    hold_target_sec: number;
    hold_max_sec: number;
    insert_beats: number;
    insert_group: number;
    insert_mode: string;
    allow_reuse: boolean;
    holds_locked: boolean;
  };
  oped: { enabled: boolean };
  render: {
    width: number;
    height: number;
    fps: string;
    video_codec: string;
    audio_codec: string;
    container: string;
    crf: number;
    preset: string;
    crossfade_sec: number;
    crossfade_handle_sec: number;
    end_card_sec: number;
    end_card_text: string;
    burn_subtitles: boolean;
    subtitle_size: number;
    subtitle_margin: number;
  };
  refine: {
    enabled: boolean;
    max_rounds: number;
    min_delta: number;
    weights: { rhythm: number; continuity: number; color: number; spectrum: number };
  };
  timeline_qa: {
    enabled: boolean;
    flash_max_frames: number;
    beat_tolerance_sec: number;
  };
  tools?: string[];
  // Missing on older backends.
  features?: Partial<Record<FeatureName, FeatureMode>>;
  features_auto?: Partial<Record<FeatureName, boolean>>;
  resources: {
    cpu_threads: number;
    enable_gpu: boolean;
    logical_cpus: number;
    quota: number;
    cpu_percent: number;
    worker_threads: number;
    gpu_available: boolean;
    gpu_enabled: boolean;
  };
};

export type LlmTestResult = {
  ok: boolean;
  detail: string;
  latency_ms?: number;
  method?: string;
  model?: string;
};

export type HealthPayload = {
  status: string;
  ffmpeg: boolean;
  auth_required?: boolean;
  capabilities?: {
    yolo?: boolean;
    demucs?: boolean;
    cuda?: boolean;
    character_fallback?: boolean;
    vocal_band?: boolean;
    // Whether the next analysis will use each model.
    text_detect?: boolean;
    transnet?: boolean;
    beat_this?: boolean;
    semantic?: boolean;
    songformer?: boolean;
    shot_caption_fallback?: boolean;
    structure_fallback?: boolean;
  };
  limits?: {
    max_videos?: number;
    max_upload_mb?: number;
    max_videos_per_batch?: number;
    max_batch_upload_mb?: number;
    max_batch_duration_sec?: number;
    max_job_upload_mb?: number;
  };
  resources?: {
    logical_cpus?: number;
    quota?: number;
    worker_threads?: number;
    cpu_percent?: number;
    enable_gpu?: boolean;
    gpu_available?: boolean;
    gpu_enabled?: boolean;
  };
};

export type SessionPayload = {
  auth_required: boolean;
  authenticated: boolean;
};

export type ReviewMark = "keep" | "replace" | "timing" | "lyric" | "note";

export type ReviewClip = {
  index?: number;
  timeline_start?: number;
  timeline_end?: number;
  video_id?: string;
  scene_id?: number;
  source_start?: number;
  source_duration?: number;
  playback_rate?: number;
  transition?: string;
  section?: string;
  caption?: string;
  lyric?: string;
  hold_beats?: number | null;
  marks?: ReviewMark[];
  comment?: string;
  locked?: boolean;
  scene_start?: number;
  scene_end?: number;
  origin_scene_start?: number;
  origin_scene_end?: number;
};

export type ReviewPayload = {
  job_id: string;
  bpm?: number;
  duration?: number;
  beat_interval?: number | null;
  beat_times?: number[];
  auto_beat_times?: number[];
  manual_beat_times?: number[];
  removed_beat_times?: number[];
  onset_times?: number[];
  sections?: { start?: number; end?: number; label?: string }[];
  clips?: ReviewClip[];
  lyrics?: { start?: number; end?: number; text?: string; x?: number; y?: number }[];
  marks_updated_at?: string | null;
  unused_scene_count?: number;
  scene_overrides?: { video_id: string; scene_id: number; start_time: number; end_time: number }[];
};

export type ReviewCandidate = {
  video_id: string;
  scene_id: number;
  duration: number;
  caption?: string;
  shot_scale?: string;
};

export type ReviewEdit = {
  index: number;
  timeline_end?: number;
  video_id?: string;
  scene_id?: number;
  source_start?: number;
  source_duration?: number;
  source_end?: number;
  transition?: string;
};

export type AnalysisPayload = {
  bpm?: number;
  duration?: number;
  analysis_source?: string;
  vocals_isolated?: boolean;
  lyric_alignment?: string;
  beat_source?: string;
  structure_source?: string;
  sections?: { start?: number; end?: number; label?: string }[];
  notes?: string[];
  videos?: {
    id?: string;
    scene_count?: number;
    character_method?: string;
    scene_method?: string;
    caption_source?: string;
    text_method?: "ppocr" | "rules" | "none";
    content_start?: number;
    content_end?: number;
  }[];
  scenes?: {
    video_id?: string;
    id?: number;
    start_time?: number;
    end_time?: number;
    shot_scale?: string;
    mood?: string;
    motion?: number;
    caption?: string;
    scene_method?: string;
    tags?: string[];
  }[];
  clips?: {
    index?: number;
    timeline_start?: number;
    timeline_end?: number;
    video_id?: string;
    scene_id?: number;
    section?: string;
    caption?: string;
    lyric?: string;
  }[];
  lyrics?: { start?: number; end?: number; text?: string }[];
  refine?: {
    total?: number;
    rhythm?: number;
    continuity?: number;
    color?: number | null;
    spectrum?: number | null;
    flash_count?: number;
    rounds?: number;
    converged?: boolean;
  } | null;
  timeline_qa?: {
    flash_count?: number;
    offbeat_planned?: number;
    offbeat_detected?: number;
    missed_cuts?: number;
    missed_onsets?: number;
    flash_islands?: { start?: number; end?: number; frames?: number; kind?: string }[];
  } | null;
};

function detailMessage(detail: unknown, fallback: string): string {
  if (typeof detail === "string" && detail.trim()) return detail;
  if (detail && typeof detail === "object" && !Array.isArray(detail)) {
    const message = (detail as { message?: unknown }).message;
    if (typeof message === "string" && message.trim()) return message;
  }
  if (Array.isArray(detail)) {
    const parts = detail
      .map((item) => (item && typeof item === "object" && "msg" in item ? String(item.msg) : ""))
      .filter(Boolean);
    if (parts.length) return parts.join("；");
  }
  return fallback;
}

async function readError(response: Response, fallback: string): Promise<string> {
  const payload = await response.json().catch(() => ({}));
  return detailMessage(payload.detail, fallback);
}

async function apiFetch(input: string, init: RequestInit = {}): Promise<Response> {
  return fetch(input, {
    ...init,
    credentials: "same-origin",
  });
}

export async function fetchHealth(): Promise<HealthPayload> {
  const response = await apiFetch("/api/health");
  if (!response.ok) {
    throw new Error("後端尚未就緒");
  }
  return response.json();
}

export async function fetchSession(): Promise<SessionPayload> {
  const response = await apiFetch("/api/session");
  if (!response.ok) {
    throw new Error("讀取登入狀態失敗");
  }
  return response.json();
}

export async function login(token: string): Promise<void> {
  const response = await apiFetch("/api/login", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ token }),
  });
  if (!response.ok) {
    throw new Error(await readError(response, "登入失敗"));
  }
}

export async function fetchSettings(): Promise<PlatformSettings> {
  const response = await apiFetch("/api/settings");
  if (!response.ok) {
    throw new Error("讀取設定失敗");
  }
  return response.json();
}

export async function saveSettings(payload: Record<string, unknown>): Promise<PlatformSettings> {
  const response = await apiFetch("/api/settings", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!response.ok) {
    throw new Error(await readError(response, "儲存設定失敗"));
  }
  return response.json();
}

export async function resetSettings(): Promise<PlatformSettings> {
  const response = await apiFetch("/api/settings/reset", { method: "POST" });
  if (!response.ok) {
    throw new Error(await readError(response, "重設設定失敗"));
  }
  return response.json();
}

export async function testLlmConnection(payload: {
  base_url?: string;
  model?: string;
  api_key?: string;
}): Promise<LlmTestResult> {
  const response = await apiFetch("/api/settings/llm/test", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!response.ok) {
    throw new Error(await readError(response, "測試連線失敗"));
  }
  return response.json();
}

export type StorageStatus = {
  path: string;
  default_path: string;
  is_default: boolean;
  free: number;
  total: number;
  can_change: boolean;
  can_pick: boolean;
  headless: boolean;
  error: string;
};

export type StorageTarget = { path: string; free: number; unchanged: boolean };

export const isDesktop = () => document.querySelector('meta[name="autoamv-desktop"]') !== null;

async function storageCall<T>(suffix: string, fallback: string, body?: object): Promise<T> {
  const response = await apiFetch(
    `/api/desktop/storage${suffix}`,
    body ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) } : {},
  );
  if (!response.ok) throw new Error(await readError(response, fallback));
  return response.json();
}

export const fetchStorage = () => storageCall<StorageStatus>("", "讀取存放位置失敗");
export const pickStorage = () => storageCall<{ path: string }>("/pick", "無法開啟資料夾選擇視窗", {});
export const checkStorage = (path: string) => storageCall<StorageTarget>("/check", "無法使用這個位置", { path });
export const moveStorage = (path: string) => storageCall<{ path: string }>("", "無法變更存放位置", { path });

export type UpdateMode = "auto" | "notify" | "manual";
export type UpdateAction = "check" | "download" | "apply" | "rollback" | "resume" | "clean" | "dismiss";

export type UpdateStatus = {
  supported: boolean;
  current: string;
  mode: UpdateMode;
  state: "idle" | "checking" | "available" | "downloading" | "ready" | "error";
  launcher: string;
  prerelease: boolean;
  checked_at: string;
  offer: { version: string; notes: string; published_at: string; size: number; automatic: boolean; skipped: boolean } | null;
  done: number;
  total: number;
  step: string;
  error: string;
  deferred: boolean;
  applies_on_start: boolean;
  previous: string;
  can_rollback: boolean;
  restores_backup: boolean;
  paused: boolean;
  paused_major: number;
  notice: { kind: "installed" | "updated" | "rolledback" | "failed" | "deferred"; text: string; at: string } | null;
  busy: boolean;
  headless: boolean;
  pending: boolean;
  restarting?: boolean;
};

async function updateCall(suffix: string, body?: object): Promise<UpdateStatus> {
  const response = await apiFetch(
    `/api/desktop/updates${suffix}`,
    body ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) } : {},
  );
  if (!response.ok) throw new Error(await readError(response, "無法處理更新"));
  return response.json();
}

export const fetchUpdates = () => updateCall("");
export const setUpdateMode = (mode: UpdateMode) => updateCall("/mode", { mode });
export const runUpdate = (action: UpdateAction) => updateCall(`/${action}`, {});

export type ErrorReportStatus = {
  configured: boolean;
  enabled: boolean;
  destination: string;
  pending: number;
  last: Record<string, unknown> | null;
};

export async function fetchErrorReports(): Promise<ErrorReportStatus> {
  const response = await apiFetch("/api/error-reports");
  if (!response.ok) throw new Error("讀取錯誤回報設定失敗");
  return response.json();
}

export async function setErrorReports(enabled: boolean): Promise<ErrorReportStatus> {
  const response = await apiFetch("/api/error-reports/settings", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ enabled }),
  });
  if (!response.ok) throw new Error(await readError(response, "無法變更錯誤回報設定"));
  return response.json();
}

export async function fetchStyles(): Promise<StyleOption[]> {
  const response = await apiFetch("/api/styles");
  if (!response.ok) {
    throw new Error("讀取風格失敗");
  }
  const payload = await response.json();
  return payload.styles || [];
}

export async function fetchJobs(): Promise<JobRecord[]> {
  const response = await apiFetch("/api/jobs");
  if (!response.ok) {
    throw new Error("讀取工作列表失敗");
  }
  const payload = await response.json();
  return payload.jobs || [];
}

function postForm(url: string, form: FormData, fallback: string, onUpload?: (percent: number) => void): Promise<JobRecord> {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", url);
    xhr.withCredentials = true;
    xhr.upload.onprogress = (event) => {
      if (event.lengthComputable && onUpload) {
        onUpload(Math.max(1, Math.round((event.loaded / event.total) * 100)));
      }
    };
    xhr.onload = () => {
      let payload: { detail?: unknown } & Partial<JobRecord> = {};
      try {
        payload = JSON.parse(xhr.responseText || "{}");
      } catch {
        payload = {};
      }
      if (xhr.status >= 200 && xhr.status < 300 && payload.id) {
        resolve(payload as JobRecord);
        return;
      }
      reject(new Error(detailMessage(payload.detail, fallback)));
    };
    xhr.onerror = () => reject(new Error("上傳中斷，請確認後端仍在執行後再試一次。"));
    xhr.send(form);
  });
}

export function createJob(form: FormData, onUpload?: (percent: number) => void): Promise<JobRecord> {
  return postForm("/api/jobs", form, "建立工作失敗", onUpload);
}

export function appendJobVideos(
  jobId: string,
  form: FormData,
  onUpload?: (percent: number) => void,
): Promise<JobRecord> {
  return postForm(`/api/jobs/${jobId}/videos`, form, "續傳素材失敗", onUpload);
}

export async function startJob(jobId: string): Promise<JobRecord> {
  const response = await apiFetch(`/api/jobs/${jobId}/start`, { method: "POST" });
  if (!response.ok) {
    throw new Error(await readError(response, "開始剪輯失敗"));
  }
  return response.json();
}

export async function fetchJob(jobId: string): Promise<JobRecord> {
  let lastError: Error | null = null;
  for (let attempt = 0; attempt < 3; attempt += 1) {
    const response = await apiFetch(`/api/jobs/${jobId}`);
    if (response.ok) {
      return response.json();
    }
    lastError = new Error(await readError(response, "讀取工作狀態失敗"));
    if (response.status !== 500 && response.status !== 503) {
      throw lastError;
    }
    await new Promise((resolve) => window.setTimeout(resolve, 120 * (attempt + 1)));
  }
  throw lastError ?? new Error("讀取工作狀態失敗");
}

export async function fetchAnalysis(jobId: string): Promise<AnalysisPayload> {
  const response = await apiFetch(`/api/jobs/${jobId}/analysis`);
  if (!response.ok) {
    throw new Error("讀取分析結果失敗");
  }
  return response.json();
}

export async function fetchReview(jobId: string): Promise<ReviewPayload> {
  const response = await apiFetch(`/api/jobs/${jobId}/review`);
  if (!response.ok) {
    throw new Error(await readError(response, "讀取審核資料失敗"));
  }
  return response.json();
}

export async function saveReviewMarks(
  jobId: string,
  clips: { index: number; marks: ReviewMark[]; comment: string; locked: boolean }[],
): Promise<ReviewPayload> {
  const response = await apiFetch(`/api/jobs/${jobId}/review`, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ clips }),
  });
  if (!response.ok) {
    throw new Error(await readError(response, "保存標記失敗"));
  }
  return response.json();
}

export async function fetchReviewCandidates(
  jobId: string,
  index: number,
): Promise<{ index: number; need: number; candidates: ReviewCandidate[] }> {
  const response = await apiFetch(`/api/jobs/${jobId}/review/candidates?index=${index}`);
  if (!response.ok) {
    throw new Error(await readError(response, "讀取可換鏡頭失敗"));
  }
  return response.json();
}

export async function previewReview(jobId: string, clips: ReviewEdit[]): Promise<{ ok: boolean; clips: ReviewClip[] }> {
  const response = await apiFetch(`/api/jobs/${jobId}/review/preview`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ clips }),
  });
  if (!response.ok) {
    throw new Error(await readError(response, "剪輯表驗證失敗"));
  }
  return response.json();
}

export async function saveReviewScenes(
  jobId: string,
  clips: { index: number; source_start: number; source_end: number }[],
): Promise<ReviewPayload> {
  const response = await apiFetch(`/api/jobs/${jobId}/review/scenes`, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ clips }),
  });
  if (!response.ok) {
    throw new Error(await readError(response, "保存來源裁切失敗"));
  }
  return response.json();
}

export async function saveReviewBeats(jobId: string, beatTimes: number[]): Promise<ReviewPayload> {
  const response = await apiFetch(`/api/jobs/${jobId}/review/beats`, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ beat_times: beatTimes }),
  });
  if (!response.ok) {
    throw new Error(await readError(response, "保存拍點失敗"));
  }
  return response.json();
}

export async function saveReviewLyrics(
  jobId: string,
  lyrics: { start: number; end: number; text: string; x?: number; y?: number }[],
): Promise<ReviewPayload> {
  const response = await apiFetch(`/api/jobs/${jobId}/review/lyrics`, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ lyrics }),
  });
  if (!response.ok) {
    throw new Error(await readError(response, "保存歌詞失敗"));
  }
  return response.json();
}

export async function saveReviewSections(
  jobId: string,
  sections: { start: number; end: number; label: string }[],
): Promise<ReviewPayload> {
  const response = await apiFetch(`/api/jobs/${jobId}/review/sections`, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ sections }),
  });
  if (!response.ok) {
    throw new Error(await readError(response, "保存段落失敗"));
  }
  return response.json();
}

export async function replanReview(jobId: string): Promise<JobRecord> {
  const response = await apiFetch(`/api/jobs/${jobId}/review/replan`, { method: "POST" });
  if (!response.ok) {
    throw new Error(await readError(response, "重排剪輯表失敗"));
  }
  return response.json();
}

export async function renderReview(jobId: string, clips: ReviewEdit[]): Promise<JobRecord> {
  const response = await apiFetch(`/api/jobs/${jobId}/review/render`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ clips }),
  });
  if (!response.ok) {
    throw new Error(await readError(response, "重渲染失敗"));
  }
  return response.json();
}

export async function retryJob(jobId: string): Promise<JobRecord> {
  const response = await apiFetch(`/api/jobs/${jobId}/retry`, { method: "POST" });
  if (!response.ok) {
    throw new Error(await readError(response, "重試失敗"));
  }
  return response.json();
}

export function downloadUrl(jobId: string): string {
  return `/api/jobs/${jobId}/download`;
}

export function subtitleUrl(jobId: string): string {
  return `/api/jobs/${jobId}/subtitles`;
}

export function timelineChartUrl(jobId: string, chart = "color_spectrum_compare.png"): string {
  return `/api/jobs/${jobId}/timeline/${chart}`;
}

export async function updateSubtitles(
  jobId: string,
  size: number,
  margin: number,
  burn: boolean,
): Promise<void> {
  const response = await apiFetch(`/api/jobs/${jobId}/subtitles`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ size, margin, burn }),
  });
  if (!response.ok) {
    throw new Error(await readError(response, "更新字幕失敗"));
  }
}
