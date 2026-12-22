export type JobRecord = {
  id: string;
  status: "queued" | "running" | "succeeded" | "failed";
  progress: number;
  message: string;
  error: string | null;
  result: null | {
    output: string;
    bpm?: number;
    clip_count?: number;
    duration?: number;
  };
};

export async function fetchHealth(): Promise<{ status: string; ffmpeg: boolean }> {
  const response = await fetch("/api/health");
  if (!response.ok) {
    throw new Error("後端尚未就緒");
  }
  return response.json();
}

export async function createJob(form: FormData): Promise<JobRecord> {
  const response = await fetch("/api/jobs", { method: "POST", body: form });
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(payload.detail || "建立工作失敗");
  }
  return payload;
}

export async function fetchJob(jobId: string): Promise<JobRecord> {
  const response = await fetch(`/api/jobs/${jobId}`);
  if (!response.ok) {
    throw new Error("讀取工作狀態失敗");
  }
  return response.json();
}

export function downloadUrl(jobId: string): string {
  return `/api/jobs/${jobId}/download`;
}
