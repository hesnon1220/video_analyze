import { useEffect, useState } from "react";
import {
  AnalysisPayload,
  JobRecord,
  downloadUrl,
  fetchAnalysis,
  retryJob,
  subtitleUrl,
  timelineChartUrl,
} from "./api";
import { PROJECT_STATUS_LABELS, Project, isActiveJob, isReadOnly, projectBase, projectRequest } from "./projects";
import { dateText, errorText } from "./ProjectsPage";
import OutputSettings from "./OutputSettings";
import { AnalysisMethods, AnalysisNotes } from "./AnalysisNotes";
import FilmPreview, { renderedSubtitleMode } from "./FilmPreview";
import { OUTPUT_LABELS, subtitleUrl as projectSubtitleUrl } from "./subtitles";
import { WorkflowFooter } from "./workflow";

export type ProjectStep = "studio" | "processing" | "materials" | "review" | "subtitles" | "export" | "confirm";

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

// Rendering a saved edit skips analysis. The backend composes between 10 and 90.
const RENDER_STEPS = [
  { at: 0, label: "準備剪輯" },
  { at: 10, label: "合成成片" },
  { at: 90, label: "檢查成片" },
  { at: 100, label: "完成" },
];

function isCancelling(job?: JobRecord | null): boolean {
  return isActiveJob(job) && Boolean(job?.cancel_requested);
}

export function jobLabel(job?: JobRecord | null): string {
  if (!job) return "尚未開始";
  if (isCancelling(job)) return "取消中";
  if (job.status === "uploading") return "接收素材";
  if (job.status === "queued") return "排隊中";
  if (job.status === "running") return "處理中";
  if (job.status === "succeeded") return "完成";
  if ((job.status as string) === "analyzed") return "分析完成";
  if ((job.status as string) === "cancelled") return "已取消";
  return "失敗";
}

function jobStatusText(job?: JobRecord | null): string {
  const message = isCancelling(job) ? "正在停止處理，請稍候" : job?.message;
  return `${jobLabel(job)} · ${message} · ${job?.progress}%`;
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
  const renderOnly = job?.inputs?.review_render || (job?.render_only && !isActiveJob(job));
  const steps = renderOnly ? RENDER_STEPS : STEPS;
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
            {jobStatusText(job)}
          </p>
          <ol className="process-steps">
            {steps.map((step) => {
              const current = job.progress >= step.at;
              const active =
                isActiveJob(job) &&
                job.progress >= step.at &&
                (steps.find((item) => item.at > step.at)?.at ?? 101) > job.progress;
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
                disabled={busy || isCancelling(job)}
                onClick={() => {
                  if (window.confirm("確定取消這個專案目前的處理？")) {
                    void run(async () => onChange(await projectRequest<Project>(`${projectBase(project.id)}/cancel`, "POST")));
                  }
                }}
              >
                {isCancelling(job) ? "取消中…" : "取消處理"}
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
                {project.has_plan && !project.analysis_only ? "重新渲染成片" : "重試"}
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

function previousFilm(project: Project): string {
  return `${projectBase(project.id)}/film?job_id=${encodeURIComponent(project.active_job_id || "")}`;
}

function downloadName(project: Project): string {
  const output = String(project.job?.result?.output || "film.mp4");
  const ext = output.includes(".") ? output.split(".").pop() : "mp4";
  return `${project.name || "film"}.${ext}`;
}

export function ExportPage({ project, onChange, onRefresh, go }: WorkflowProps) {
  const job = project.job;
  const [analysis, setAnalysis] = useState<AnalysisPayload | null>(null);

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

  const filmReady = Boolean(job && project.has_film);

  return (
    <section className="panel export-page" data-testid="export-page">
      <div className="pm-heading">
        <div>
          <h2 className="page-title">輸出設定</h2>
          <p className="placeholder">選擇影片格式、畫質與字幕輸出方式。需要調整畫面或字幕時，可返回前面的步驟。</p>
        </div>
      </div>
      {job?.error ? <p className="error">{explainError(job.error)}</p> : null}
      <OutputSettings project={project} onChange={onChange} onRefresh={onRefresh} onStarted={() => go("processing")} go={go} />

      <details className="export-details">
        <summary>詳細資訊與目前成片</summary>
        {filmReady && job ? (
          <>
            <FilmPreview project={project} />
            <div className="pm-actions export-downloads">
              {project.render_pending ? (
                <a className="download secondary-link" href={previousFilm(project)} download={downloadName(project)}>
                  下載上一版成片
                </a>
              ) : (
                <a className="download secondary-link" href={job.status === "succeeded" ? downloadUrl(job.id) : previousFilm(project)}>
                  下載成片
                </a>
              )}
            </div>
          </>
        ) : (
          <p className="placeholder">這個專案還沒有成片。</p>
        )}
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
            {analysis ? <AnalysisMethods analysis={analysis} /> : null}
            <AnalysisNotes notes={analysis?.notes?.length ? analysis.notes : job.result?.analysis_notes} />
            {analysis?.timeline_qa && job.status === "succeeded" ? (
              <img className="qa-chart" src={timelineChartUrl(job.id)} alt="色彩分布與音譜對照" />
            ) : null}
          </>
        ) : null}
      </details>
    </section>
  );
}

export function ConfirmPage({ project, onChange, go }: WorkflowProps) {
  const job = project.job;
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const pending = Boolean(project.render_pending || (project as Project & { inputs_changed?: boolean }).inputs_changed);
  const ready = Boolean(job && project.has_film && !pending && !isActiveJob(job));
  const completed = project.status === "completed";
  const render = project.settings?.params?.render || {};
  const output = String(job?.result?.output || "film.mp4");
  const container = output.split(".").pop()?.toUpperCase() || "MP4";
  const mode = renderedSubtitleMode(project);
  const hasSubtitles = Boolean(job?.result?.has_subtitles || job?.result?.lyric_count);

  async function complete() {
    setBusy(true);
    setError("");
    try {
      onChange(await projectRequest<Project>(`${projectBase(project.id)}/status`, "POST", { status: "completed" }));
    } catch (err) {
      setError(errorText(err));
    } finally {
      setBusy(false);
    }
  }

  async function resume() {
    setBusy(true);
    setError("");
    try {
      if (completed) {
        onChange(await projectRequest<Project>(`${projectBase(project.id)}/status`, "POST", { status: "in_progress" }));
      }
      go("review");
    } catch (err) {
      setError(errorText(err));
    } finally {
      setBusy(false);
    }
  }

  const download = job ? (job.status === "succeeded" ? downloadUrl(job.id) : previousFilm(project)) : "";

  return (
    <section className="panel export-page" data-testid="confirm-page">
      <div className="pm-heading">
        <div>
          <h2 className="page-title">確認輸出</h2>
          <p className="placeholder">檢查最新成片與字幕。確認無誤後，可下載成片並將專案標示為完成。</p>
        </div>
      </div>
      {error ? <p className="error">{error}</p> : null}
      {job?.error ? <p className="error">{explainError(job.error)}</p> : null}
      {!project.has_film ? <p className="placeholder">這個專案還沒有成片，請返回輸出設定開始渲染。</p> : null}
      {project.has_film && pending ? (
        <p className="message">有修改尚未渲染。請返回輸出設定重新渲染，確認最新成片後再輸出。</p>
      ) : null}
      {project.has_film ? (
        <>
          <div className="confirm-meta" data-testid="confirm-meta">
            <span>格式：{container}</span>
            <span>解析度：{render.width || "—"}×{render.height || "—"}</span>
            <span>字幕：{hasSubtitles ? OUTPUT_LABELS[mode] || mode : "沒有字幕"}</span>
            {job?.result?.duration ? <span>長度：{Number(job.result.duration).toFixed(1)} 秒</span> : null}
          </div>
          <FilmPreview project={project} />
        </>
      ) : null}
      <div className="pm-actions export-downloads">
        {ready ? (
          <a className="download" href={download}>下載成片</a>
        ) : project.has_film ? (
          <a className="download secondary-link" href={previousFilm(project)} download={downloadName(project)}>下載上一版成片</a>
        ) : null}
        {hasSubtitles ? (
          <>
            <a className="download secondary-link" href={ready && job?.status === "succeeded" ? subtitleUrl(job.id) : projectSubtitleUrl(project, "/download", { format: "ass" })}>
              下載 ASS 字幕
            </a>
            <a className="download secondary-link" href={projectSubtitleUrl(project, "/download", { format: "srt" })}>下載 SRT 字幕</a>
          </>
        ) : null}
        {!completed ? (
          <button
            type="button"
            className="secondary"
            data-testid="confirm-complete"
            disabled={!ready || busy || isReadOnly(project)}
            onClick={() => void complete()}
          >
            確認並完成
          </button>
        ) : (
          <span className="save-state">專案已完成</span>
        )}
      </div>
      <WorkflowFooter
        back={
          <>
            <button type="button" className="secondary" onClick={() => go("export")}>返回輸出設定</button>
            <button type="button" className="secondary" disabled={busy || !project.has_plan || isReadOnly(project)} onClick={() => void resume()}>
              返回繼續調整
            </button>
          </>
        }
        info={ready ? (completed ? "可下載成片，或返回繼續調整。" : "下載不會自動將專案標示為完成。") : "請先產生最新成片。"}
      >
        {ready ? (
          <a className="download workflow-primary" data-testid="confirm-download" href={download}>下載成片</a>
        ) : (
          <button type="button" className="workflow-primary" onClick={() => go("export")}>前往輸出設定</button>
        )}
      </WorkflowFooter>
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
                {jobStatusText(project.job)}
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
                disabled={isCancelling(project.job)}
                onClick={() => {
                  if (window.confirm(`確定取消「${project.name}」目前的處理？`)) {
                    void run(() => projectRequest(`${projectBase(project.id)}/cancel`, "POST"));
                  }
                }}
              >
                {isCancelling(project.job) ? "取消中…" : "取消"}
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
