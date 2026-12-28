import { JobRecord } from "./api";

export type ProjectStatus = "draft" | "in_progress" | "review" | "completed" | "failed" | "archived" | "trashed";

export type ProjectInput = {
  name: string;
  original_name?: string;
  bytes?: number;
  duration?: number;
};

export type ProjectSettings = {
  beats_per_cut?: number;
  use_character?: boolean;
  use_vocals?: boolean;
  params?: {
    rhythm?: Record<string, any>;
    editing?: Record<string, any>;
    oped?: Record<string, any>;
    render?: Record<string, any>;
    refine?: Record<string, any>;
    timeline_qa?: Record<string, any>;
    [key: string]: any;
  };
};

export type EditorState = {
  zoom?: number;
  snapping?: boolean;
  hidden_tracks?: string[];
  locked_tracks?: string[];
  [key: string]: any;
};

export type Project = {
  id: string;
  name: string;
  status: ProjectStatus;
  previous_status?: ProjectStatus | null;
  edit_mode: string;
  active_job_id: string | null;
  job_ids: string[];
  inputs: { videos: ProjectInput[]; audio: ProjectInput | null; lyrics: ProjectInput | null };
  settings: ProjectSettings;
  editor_state: EditorState;
  revision: number;
  created_at: string;
  updated_at: string;
  job: JobRecord | null;
  jobs?: JobRecord[];
  has_materials: boolean;
  has_plan: boolean;
  has_film: boolean;
  cover_url?: string | null;
  analysis_only?: boolean;
  render_pending?: boolean;
  film_job_id?: string | null;
  history?: { at: string; action: string; message: string; job_id?: string | null }[];
};

export type CutSegment = {
  id: string;
  start: number;
  end: number;
  origin: "auto" | "manual" | string;
  locked: boolean;
  preferred_video_id?: string | null;
  preferred_scene_id?: number | null;
  note?: string;
  purpose?: string;
};

export type CutsPayload = {
  revision: number;
  duration: number;
  pending: boolean;
  segments: CutSegment[];
};

export type MaterialStatus = "available" | "preferred" | "excluded";

export type Material = {
  video_id: string;
  scene_id: number;
  video_name: string;
  video_duration: number;
  fps: number;
  original_start: number;
  original_end: number;
  tail_trimmed?: boolean;
  start_time: number;
  end_time: number;
  status: MaterialStatus;
  parts?: { start_time: number; end_time: number }[];
  note?: string;
  caption?: string;
  shot_scale?: string;
  character_score?: number;
  used: number[];
  affected?: boolean;
  thumbnail_url?: string;
};

export type MaterialsPayload = {
  revision: number;
  pending: boolean;
  materials: Material[];
};

export const PROJECT_STATUS_LABELS: Record<string, string> = {
  draft: "草稿",
  in_progress: "進行中",
  review: "待審核",
  completed: "已完成",
  failed: "失敗",
  archived: "已封存",
  trashed: "回收桶",
};

export function projectBase(id: string): string {
  return `/api/projects/${encodeURIComponent(id)}`;
}

export function thumbnailUrl(projectId: string, videoId?: string, sceneId?: number): string {
  return `${projectBase(projectId)}/materials/${encodeURIComponent(videoId || "")}/${sceneId ?? 0}/thumbnail`;
}

export function mediaUrl(projectId: string, videoId: string): string {
  return `${projectBase(projectId)}/media/${encodeURIComponent(videoId)}`;
}

export async function projectRequest<T>(url: string, method = "GET", body?: unknown): Promise<T> {
  const init: RequestInit = { method, credentials: "same-origin" };
  if (body !== undefined) {
    init.headers = { "Content-Type": "application/json" };
    init.body = JSON.stringify(body);
  }
  const response = await fetch(url, init);
  if (!response.ok) {
    const payload = await response.json().catch(() => ({}));
    const detail = payload?.detail;
    let message = `請求失敗（${response.status}）`;
    if (typeof detail === "string") message = detail;
    else if (Array.isArray(detail)) message = detail.map((item: any) => item.msg || String(item)).join("；");
    else if (detail && typeof detail === "object") message = detail.message || JSON.stringify(detail);
    throw new Error(message);
  }
  return response.json();
}

export async function listProjects(): Promise<Project[]> {
  const payload = await projectRequest<{ projects: Project[] }>("/api/projects");
  return payload.projects || [];
}

export function getProject(id: string): Promise<Project> {
  return projectRequest<Project>(projectBase(id));
}

export function patchProject(id: string, changes: Record<string, unknown>): Promise<Project> {
  return projectRequest<Project>(projectBase(id), "PATCH", changes);
}

export function isActiveJob(job?: JobRecord | null): boolean {
  return Boolean(job && (job.status === "uploading" || job.status === "queued" || job.status === "running"));
}

export function isReadOnly(project?: Project | null): boolean {
  return Boolean(project && (project.status === "archived" || project.status === "trashed"));
}

export function uploadProjectInput(
  id: string,
  kind: "videos" | "audio" | "lyrics",
  file: File,
  onProgress?: (percent: number) => void,
): Promise<Project> {
  return new Promise((resolve, reject) => {
    const form = new FormData();
    form.append(kind, file);
    const xhr = new XMLHttpRequest();
    xhr.open("POST", `${projectBase(id)}/inputs`);
    xhr.withCredentials = true;
    xhr.upload.onprogress = (event) => {
      if (event.lengthComputable && onProgress) onProgress(Math.round((event.loaded / event.total) * 100));
    };
    xhr.onload = () => {
      let payload: any = {};
      try {
        payload = JSON.parse(xhr.responseText || "{}");
      } catch {
        payload = {};
      }
      if (xhr.status >= 200 && xhr.status < 300 && payload.id) {
        resolve(payload as Project);
      } else {
        reject(new Error(typeof payload.detail === "string" ? payload.detail : `上傳 ${file.name} 失敗`));
      }
    };
    xhr.onerror = () => reject(new Error("上傳中斷，請確認後端仍在執行後再試一次。"));
    xhr.send(form);
  });
}

export function formatTime(value: number): string {
  const safe = Math.max(0, Number(value) || 0);
  const minutes = Math.floor(safe / 60);
  const seconds = safe - minutes * 60;
  return `${String(minutes).padStart(2, "0")}:${seconds.toFixed(2).padStart(5, "0")}`;
}
