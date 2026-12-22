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
  };
  result: null | {
    output: string;
    bpm?: number;
    clip_count?: number;
    duration?: number;
    lyric_count?: number;
    style?: string;
  };
};

export type StyleOption = {
  id: string;
  label: string;
  beats_per_cut: number;
};

async function readError(response: Response, fallback: string): Promise<string> {
  const payload = await response.json().catch(() => ({}));
  return payload.detail || fallback;
}

export async function fetchHealth(): Promise<{ status: string; ffmpeg: boolean }> {
  const response = await fetch("/api/health");
  if (!response.ok) {
    throw new Error("後端尚未就緒");
  }
  return response.json();
}

export async function fetchStyles(): Promise<StyleOption[]> {
  const response = await fetch("/api/styles");
  if (!response.ok) {
    throw new Error("讀取風格失敗");
  }
  const payload = await response.json();
  return payload.styles || [];
}

export async function fetchJobs(): Promise<JobRecord[]> {
  const response = await fetch("/api/jobs");
  if (!response.ok) {
    throw new Error("讀取工作列表失敗");
  }
  const payload = await response.json();
  return payload.jobs || [];
}

export async function createJob(form: FormData): Promise<JobRecord> {
  const response = await fetch("/api/jobs", { method: "POST", body: form });
  if (!response.ok) {
    throw new Error(await readError(response, "建立工作失敗"));
  }
  return response.json();
}

export async function fetchJob(jobId: string): Promise<JobRecord> {
  const response = await fetch(`/api/jobs/${jobId}`);
  if (!response.ok) {
    throw new Error("讀取工作狀態失敗");
  }
  return response.json();
}

export async function retryJob(jobId: string): Promise<JobRecord> {
  const response = await fetch(`/api/jobs/${jobId}/retry`, { method: "POST" });
  if (!response.ok) {
    throw new Error(await readError(response, "重試失敗"));
  }
  return response.json();
}

export function downloadUrl(jobId: string): string {
  return `/api/jobs/${jobId}/download`;
}
