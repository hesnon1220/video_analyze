export type JobRecord = {
  id: string;
  status: "queued" | "running" | "succeeded" | "failed";
  progress: number;
  message: string;
  error: string | null;
  created_at?: string;
  inputs?: {
    style?: string;
    beats_per_cut?: number;
    use_character?: boolean;
    use_vocals?: boolean;
  };
  result: null | {
    output: string;
    bpm?: number;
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
  };
};

export type StyleOption = {
  id: string;
  label: string;
  beats_per_cut: number;
};

export type HealthPayload = {
  status: string;
  ffmpeg: boolean;
  auth_required?: boolean;
  capabilities?: {
    yolo?: boolean;
    demucs?: boolean;
    character_fallback?: boolean;
    vocal_band?: boolean;
    transnet?: boolean;
    beat_this?: boolean;
    songformer?: boolean;
    shot_caption_fallback?: boolean;
    structure_fallback?: boolean;
  };
};

export type SessionPayload = {
  auth_required: boolean;
  authenticated: boolean;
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
  videos?: {
    id?: string;
    scene_count?: number;
    character_method?: string;
    scene_method?: string;
    caption_source?: string;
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

async function readError(response: Response, fallback: string): Promise<string> {
  const payload = await response.json().catch(() => ({}));
  return payload.detail || fallback;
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

export async function createJob(form: FormData): Promise<JobRecord> {
  const response = await apiFetch("/api/jobs", { method: "POST", body: form });
  if (!response.ok) {
    throw new Error(await readError(response, "建立工作失敗"));
  }
  return response.json();
}

export async function fetchJob(jobId: string): Promise<JobRecord> {
  const response = await apiFetch(`/api/jobs/${jobId}`);
  if (!response.ok) {
    throw new Error("讀取工作狀態失敗");
  }
  return response.json();
}

export async function fetchAnalysis(jobId: string): Promise<AnalysisPayload> {
  const response = await apiFetch(`/api/jobs/${jobId}/analysis`);
  if (!response.ok) {
    throw new Error("讀取分析結果失敗");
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
