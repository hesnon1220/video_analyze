import { useEffect, useState } from "react";
import {
  AnalysisPayload,
  JobRecord,
  downloadUrl,
  fetchAnalysis,
  retryJob,
  subtitleUrl,
  timelineChartUrl,
  updateSubtitles,
} from "./api";
import { PROJECT_STATUS_LABELS, Project, isActiveJob, isReadOnly, projectBase, projectRequest } from "./projects";
import { dateText, errorText } from "./ProjectsPage";
import OutputSettings from "./OutputSettings";

export type ProjectStep = "studio" | "processing" | "materials" | "review" | "export";

const STEPS = [
  { at: 0, label: "上傳與排隊" },
  { at: 4, label: "分離人聲" },
  { at: 8, label: "分析節奏與畫面" },
  { at: 58, label: "解析歌詞" },
  { at: 62, label: "產生剪輯表" },
  { at: 66, label: "調整成片" },
  { at: 74, label: "合成成片" },
  { at: 90, label: "檢查成片" },
  { at: 100, label: "完成" },
];

export function jobLabel(job?: JobRecord | null): string {
  if (!job) return "尚未開始";
  if (job.status === "uploading") return "接收素材";
  if (job.status === "queued") return "排隊中";
  if (job.status === "running") return "處理中";
  if (job.status === "succeeded") return "完成";
  if ((job.status as string) === "analyzed") return "分析完成";
  if ((job.status as string) === "cancelled") return "已取消";
  return "失敗";
}

export function explainError(raw?: string | null): string {
  const text = (raw || "").trim();
  if (!text) return "處理失敗，後端沒有留下說明。";
  const lowered = text.toLowerCase();
  if (lowered.includes("too small")) return "有檔案太小，可能沒選到完整影片，或上傳中斷。";
  if (lowered.includes("exceeds upload")) return "有檔案超過單檔上傳上限。";
  if (lowered.includes("no story scenes")) return "去掉片頭片尾或過場後，沒有可用的劇情鏡頭。";
  if (lowered.includes("does not match")) return "檔案內容和副檔名不一致。";
  return text;
}

type WorkflowProps = {
  project: Project;
  onChange: (project: Project) => void;
  onRefresh: () => Promise<void>;
  go: (step: ProjectStep) => void;
};

export function ProcessingPage({ project, onChange, onRefresh, go }: WorkflowProps) {
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const job = project.job;

  async function run(action: () => Promise<unknown>) {
    setBusy(true);
    setError("");
    try {
      await action();
      await onRefresh();
    } catch (err) {
      setError(errorText(err));
    } finally {
      setBusy(false);
    }
  }

  const analyzed = !isActiveJob(job) && (Boolean(project.analysis_only) || (job?.status as string) === "analyzed");
  return (
    <section className="panel" data-testid="project-processing">
      <h2 className="page-title">自動剪輯</h2>
      {!job ? (
        <>
          <p className="placeholder">這個專案還沒有開始剪輯。</p>
          <button type="button" className="pm-inline" onClick={() => go("studio")}>
            前往工作室
          </button>
        </>
      ) : (
        <div className="process-panel" data-testid="job-progress">
          <div className="meter">
            <div style={{ width: `${job.progress}%` }} />
          </div>
          <p className="message">
            {jobLabel(job)} · {job.message} · {job.progress}%
          </p>
          <ol className="process-steps">
            {STEPS.map((step) => {
              const current = job.progress >= step.at;
              const active =
                isActiveJob(job) &&
                job.progress >= step.at &&
                (STEPS.find((item) => item.at > step.at)?.at ?? 101) > job.progress;
              return (
                <li key={step.label} className={active ? "active" : current ? "done" : ""}>
                  {step.label}
                </li>
              );
            })}
          </ol>
          {job.error ? (
            <p className="error" data-testid="job-error">
              {explainError(job.error)}
            </p>
          ) : null}
          <div className="pm-actions">
            {isActiveJob(job) ? (
              <button
                type="button"
                className="secondary"
                disabled={busy}
                onClick={() => {
                  if (window.confirm("確定取消這個專案目前的處理？")) {
                    void run(async () => onChange(await projectRequest<Project>(`${projectBase(project.id)}/cancel`, "POST")));
                  }
                }}
              >
                取消處理
              </button>
            ) : null}
            {!isActiveJob(job) &&
            (job.status === "failed" || (job.status as string) === "cancelled" || Boolean(job.error)) ? (
              <button
                type="button"
                data-testid="processing-retry"
                disabled={busy || isReadOnly(project)}
                onClick={() =>
                  void run(async () => {
                    if (project.has_plan && !project.analysis_only) {
                      onChange(
                        await projectRequest<Project>(`${projectBase(project.id)}/render`, "POST", {
                          apply_pending: true,
                        }),
                      );
                    } else {
                      await retryJob(job.id);
                    }
                  })
                }
              >
                {project.has_plan && !project.analysis_only ? "依目前剪輯重新剪切與渲染" : "重試"}
              </button>
            ) : null}
            {analyzed ? (
              <button
                type="button"
                disabled={busy || isReadOnly(project)}
                onClick={() =>
                  void run(async () =>
                    onChange(await projectRequest<Project>(`${projectBase(project.id)}/start`, "POST", { mode: "continue" })),
                  )
                }
              >
                繼續編排並生成
              </button>
            ) : null}
            {!isActiveJob(job) && project.has_materials ? (
              <button type="button" className="secondary" onClick={() => go("materials")}>
                前往素材調整
              </button>
            ) : null}
            {!isActiveJob(job) && project.has_plan ? (
              <button type="button" onClick={() => go("review")}>
                前往人工審核
              </button>
            ) : null}
          </div>
        </div>
      )}
      {error ? <p className="error">{error}</p> : null}
    </section>
  );
}

export function ExportPage({ project, onChange, onRefresh, go }: WorkflowProps) {
  const job = project.job;
  const [analysis, setAnalysis] = useState<AnalysisPayload | null>(null);
  const [subtitleSize, setSubtitleSize] = useState(56);
  const [subtitleMargin, setSubtitleMargin] = useState(48);
  const [burn, setBurn] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [message, setMessage] = useState("");
  const [version, setVersion] = useState(0);
  const readOnly = isReadOnly(project) || isActiveJob(job);

  useEffect(() => {
    let cancelled = false;
    setAnalysis(null);
    if (job?.id && project.has_plan) {
      fetchAnalysis(job.id)
        .then((payload) => {
          if (!cancelled) setAnalysis(payload);
        })
        .catch(() => undefined);
    }
    return () => {
      cancelled = true;
    };
  }, [job?.id, job?.status, project.has_plan]);

  async function run(action: () => Promise<void>) {
    setBusy(true);
    setError("");
    setMessage("");
    try {
      await action();
    } catch (err) {
      setError(errorText(err));
    } finally {
      setBusy(false);
    }
  }

  const filmReady = Boolean(job && project.has_film);
  const url = job ? downloadUrl(job.id) : "";

  return (
    <section className="panel export-page" data-testid="export-page">
      <div className="pm-heading">
        <div>
          <h2 className="page-title">輸出設定</h2>
          <p className="placeholder">設定這個專案的影片格式與畫質，輸出後可檢查並下載成片與字幕。</p>
        </div>
        <div className="pm-actions">
          {project.status === "completed" ? (
            <button
              type="button"
              className="secondary"
              disabled={busy}
              onClick={() =>
                void run(async () => {
                  onChange(await projectRequest<Project>(`${projectBase(project.id)}/status`, "POST", { status: "in_progress" }));
                })
              }
            >
              改回進行中
            </button>
          ) : (
            <button
              type="button"
              disabled={readOnly || busy || !filmReady}
              onClick={() =>
                void run(async () => {
                  onChange(await projectRequest<Project>(`${projectBase(project.id)}/status`, "POST", { status: "completed" }));
                  setMessage("專案已標示為完成。");
                })
              }
            >
              標示為已完成
            </button>
          )}
        </div>
      </div>
      {job?.error ? <p className="error">{explainError(job.error)}</p> : null}
      {project.render_pending && project.has_film ? (
        <p className="message">目前的剪輯或輸出設定尚未渲染，下方是上一份成片。</p>
      ) : null}
      <OutputSettings project={project} onChange={onChange} onRefresh={onRefresh} onStarted={() => go("processing")} />
      {error ? <p className="error">{error}</p> : null}
      {message ? <p className="message">{message}</p> : null}
      {filmReady && job ? (
        <>
          <video className="export-video" src={`${url}?v=${encodeURIComponent(project.updated_at)}-${version}`} controls />
          <div className="pm-actions export-downloads">
            {project.render_pending ? (
              <button type="button" disabled data-testid="export-download-pending">
                請先重新渲染再下載成片
              </button>
            ) : job.status === "succeeded" ? (
              <>
                <a className="download" href={url}>
                  下載成片
                </a>
                {job.result?.has_subtitles || job.result?.lyric_count ? (
                  <a className="download secondary-link" href={subtitleUrl(job.id)}>
                    下載字幕檔
                  </a>
                ) : null}
              </>
            ) : (
              <a className="download" href={`${projectBase(project.id)}/film`}>
                下載成片
              </a>
            )}
          </div>
          {job.result?.lyric_count && job.status === "succeeded" ? (
            <details className="export-details">
              <summary>調整字幕</summary>
              <div className="subtitle-block">
                <label className="slider">
                  <span>字幕大小 {subtitleSize}</span>
                  <input type="range" min={24} max={84} value={subtitleSize} onChange={(event) => setSubtitleSize(Number(event.target.value))} />
                </label>
                <label className="slider">
                  <span>字幕邊距 {subtitleMargin}</span>
                  <input type="range" min={16} max={96} value={subtitleMargin} onChange={(event) => setSubtitleMargin(Number(event.target.value))} />
                </label>
                <label className="toggle">
                  <input type="checkbox" checked={burn} onChange={(event) => setBurn(event.target.checked)} />
                  <span>同時燒進成片</span>
                </label>
                <button
                  type="button"
                  className="secondary pm-inline"
                  disabled={readOnly || busy}
                  onClick={() =>
                    void run(async () => {
                      await updateSubtitles(job.id, subtitleSize, subtitleMargin, burn);
                      setVersion((value) => value + 1);
                      setMessage("字幕已更新。");
                    })
                  }
                >
                  重出字幕
                </button>
              </div>
            </details>
          ) : null}
        </>
      ) : (
        <p className="placeholder">這個專案還沒有成片。</p>
      )}

      <details className="export-details">
        <summary>詳細資訊</summary>
        {job ? (
          <>
            <p className="meta">
              專案狀態 {PROJECT_STATUS_LABELS[project.status] || project.status}
              {job.result?.bpm ? ` · BPM ${job.result.bpm}` : ""}
              {job.result?.clip_count ? ` · ${job.result.clip_count} 個片段` : ""}
              {job.result?.duration ? ` · ${Number(job.result.duration).toFixed(1)} 秒` : ""}
            </p>
            <p className="meta" data-testid="export-path">
              成片位置 output/exports/{job.id}/{job.result?.output || "film.mp4"}
            </p>
            {analysis?.timeline_qa && job.status === "succeeded" ? (
              <img className="qa-chart" src={timelineChartUrl(job.id)} alt="色彩分布與音譜對照" />
            ) : null}
          </>
        ) : null}
      </details>
    </section>
  );
}

export function ProgressPage({
  projects,
  onOpen,
  onRefresh,
}: {
  projects: Project[];
  onOpen: (project: Project, step?: ProjectStep) => void;
  onRefresh: () => Promise<void>;
}) {
  const [error, setError] = useState("");
  const active = projects.filter((project) => isActiveJob(project.job));
  const failed = projects.filter(
    (project) => project.job?.status === "failed" && project.status !== "trashed" && project.status !== "archived",
  );

  async function run(action: () => Promise<unknown>) {
    setError("");
    try {
      await action();
      await onRefresh();
    } catch (err) {
      setError(errorText(err));
    }
  }

  return (
    <section data-testid="progress-page">
      <h2 className="page-title">工作進度</h2>
      <p className="placeholder">列出所有排隊與處理中的專案。</p>
      {error ? <p className="error">{error}</p> : null}
      <div className="pm-list">
        {active.map((project) => (
          <article className="panel pm-row" key={project.id}>
            <div className="pm-row-main">
              <strong>{project.name}</strong>
              <p className="message">
                {jobLabel(project.job)} · {project.job?.message} · {project.job?.progress}%
              </p>
              <div className="meter">
                <div style={{ width: `${project.job?.progress || 0}%` }} />
              </div>
            </div>
            <div className="pm-actions">
              <button type="button" className="secondary" onClick={() => onOpen(project, "processing")}>
                開啟專案
              </button>
              <button
                type="button"
                className="secondary"
                onClick={() => {
                  if (window.confirm(`確定取消「${project.name}」目前的處理？`)) {
                    void run(() => projectRequest(`${projectBase(project.id)}/cancel`, "POST"));
                  }
                }}
              >
                取消
              </button>
            </div>
          </article>
        ))}
        {!active.length ? <div className="panel pm-empty">目前沒有處理中的工作。</div> : null}
      </div>
      {failed.length ? (
        <>
          <details className="export-details">
          <summary className="pm-subtitle">處理失敗（{failed.length}）</summary>
          <div className="pm-list">
            {failed.map((project) => (
              <article className="panel pm-row" key={project.id}>
                <div className="pm-row-main">
                  <strong>{project.name}</strong>
                  <p className="error">{explainError(project.job?.error)}</p>
                </div>
                <div className="pm-actions">
                  <button type="button" className="secondary" onClick={() => onOpen(project, "processing")}>
                    開啟專案
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      if (project.job) void run(() => retryJob(project.job!.id));
                    }}
                  >
                    重試
                  </button>
                </div>
              </article>
            ))}
          </div>
          </details>
        </>
      ) : null}
    </section>
  );
}

type HistoryEntry = {
  key: string;
  project: Project;
  at: string;
  message: string;
  job?: JobRecord;
};

export function HistoryPage({
  projects,
  onOpen,
}: {
  projects: Project[];
  onOpen: (project: Project, step?: ProjectStep) => void;
}) {
  const [query, setQuery] = useState("");
  const [limit, setLimit] = useState(50);
  const entries: HistoryEntry[] = [];
  projects
    .filter((project) => project.status !== "trashed")
    .forEach((project) => {
      const jobs = project.jobs?.length ? project.jobs : project.job ? [project.job] : [];
      const history = project.history || [];
      if (history.length) {
        history.forEach((item, index) => {
          entries.push({
            key: `${project.id}-h-${index}`,
            project,
            at: item.at,
            message: item.message || item.action,
            job: jobs.find((job) => job.id === item.job_id),
          });
        });
      } else {
        jobs.forEach((job) => {
          entries.push({
            key: `${project.id}-${job.id}`,
            project,
            at: job.created_at || project.updated_at,
            message: job.message,
            job,
          });
        });
      }
    });
  entries.sort((a, b) => String(b.at || "").localeCompare(String(a.at || "")));
  const text = query.trim().toLowerCase();
  const visible = entries.filter(
    (entry) => !text || `${entry.project.name} ${entry.message}`.toLowerCase().includes(text),
  );

  return (
    <section data-testid="history-page">
      <div className="pm-heading">
        <div>
          <h2 className="page-title">工作紀錄</h2>
          <p className="placeholder">各專案歷次生成、重新編排與渲染的紀錄。</p>
        </div>
        <input className="pm-history-search" aria-label="搜尋紀錄" placeholder="搜尋專案或紀錄" value={query} onChange={(event) => setQuery(event.target.value)} />
      </div>
      <div className="panel pm-table-wrap">
        <table className="pm-table">
          <thead>
            <tr>
              <th>時間</th>
              <th>專案</th>
              <th>內容</th>
              <th>操作</th>
            </tr>
          </thead>
          <tbody>
            {visible.slice(0, limit).map((entry) => (
              <tr key={entry.key}>
                <td>{dateText(entry.at)}</td>
                <td>{entry.project.name}</td>
                <td>{entry.message}</td>
                <td>
                  <div className="pm-actions">
                    <button type="button" className="secondary" onClick={() => onOpen(entry.project)}>
                      開啟專案
                    </button>
                    {entry.job?.status === "succeeded" && entry.job.result && (entry.job.result as { has_export?: boolean }).has_export !== false ? (
                      <a className="pm-link" href={downloadUrl(entry.job.id)}>
                        下載成片
                      </a>
                    ) : null}
                  </div>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
        {!visible.length ? <p className="placeholder pm-empty">還沒有工作紀錄。</p> : null}
        {visible.length > limit ? (
          <div className="pm-actions" style={{ marginTop: 12 }}>
            <button type="button" className="secondary" onClick={() => setLimit((value) => value + 50)}>
              顯示更多（還有 {visible.length - limit} 筆）
            </button>
          </div>
        ) : null}
      </div>
    </section>
  );
}
