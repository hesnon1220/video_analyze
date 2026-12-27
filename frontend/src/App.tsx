import { FormEvent, useEffect, useMemo, useState } from "react";
import ReviewPage from "./ReviewPage";
import SettingsPage from "./SettingsPage";
import { formatDuration, planBatches, readVideoDuration } from "./batches";
import {
  AnalysisPayload,
  JobRecord,
  PlatformSettings,
  StyleOption,
  appendJobVideos,
  createJob,
  fetchSettings,
  startJob,
  downloadUrl,
  subtitleUrl,
  timelineChartUrl,
  updateSubtitles,
  fetchAnalysis,
  fetchHealth,
  fetchJob,
  fetchJobs,
  fetchSession,
  fetchStyles,
  HealthPayload,
  login,
  retryJob,
} from "./api";

function fileLabel(files: File[]): string {
  if (!files.length) return "尚未選擇";
  if (files.length === 1) return files[0].name;
  return `${files.length} 個檔案`;
}

function formatSize(bytes: number): string {
  if (bytes >= 1024 * 1024 * 1024) return `${(bytes / (1024 * 1024 * 1024)).toFixed(1)} GB`;
  return `${Math.max(1, Math.round(bytes / (1024 * 1024)))} MB`;
}

function statusLabel(status: JobRecord["status"]): string {
  if (status === "uploading") return "接收素材";
  if (status === "queued") return "排隊中";
  if (status === "running") return "處理中";
  if (status === "succeeded") return "完成";
  return "失敗";
}

function explainError(raw?: string | null): string {
  const text = (raw || "").trim();
  if (!text) return "處理失敗，後端沒有留下說明。";
  const lowered = text.toLowerCase();
  if (lowered.includes("too small")) return "有檔案太小，可能沒選到完整影片，或上傳中斷。";
  if (text.includes("影片數量超過上限")) return "選取的影片數量超過上限。請減少檔案後再送出。";
  if (lowered.includes("exceeds upload")) return "有檔案超過單檔上傳上限。";
  if (lowered.includes("no story scenes")) return "去掉片頭片尾或過場後，沒有可用的劇情鏡頭。";
  if (lowered.includes("does not match")) return "檔案內容和副檔名不一致。";
  return text;
}

const PROCESS_STEPS = [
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

const SECTION_LABELS: Record<string, string> = {
  intro: "前奏",
  verse: "主歌",
  chorus: "副歌",
  bridge: "橋段",
  inst: "間奏",
  outro: "尾奏",
};

function _sectionLabel(label?: string): string {
  return SECTION_LABELS[label || ""] || "段落";
}

const FALLBACK_STYLES: StyleOption[] = [
  { id: "balanced", label: "均衡", beats_per_cut: 0 },
  { id: "fast", label: "快切", beats_per_cut: 0 },
  { id: "dense", label: "密剪", beats_per_cut: 0 },
  { id: "lyrical", label: "抒情", beats_per_cut: 0 },
  { id: "character", label: "角色向", beats_per_cut: 0 },
];

export default function App() {
  const [videos, setVideos] = useState<File[]>([]);
  const [audio, setAudio] = useState<File | null>(null);
  const [lyrics, setLyrics] = useState<File | null>(null);
  const [beatsPerCut, setBeatsPerCut] = useState(0);
  const [style, setStyle] = useState("balanced");
  const [styles, setStyles] = useState<StyleOption[]>(FALLBACK_STYLES);
  const [useCharacter, setUseCharacter] = useState(true);
  const [useVocals, setUseVocals] = useState(false);
  const [job, setJob] = useState<JobRecord | null>(null);
  const [analysis, setAnalysis] = useState<AnalysisPayload | null>(null);
  const [history, setHistory] = useState<JobRecord[]>([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [healthPayload, setHealthPayload] = useState<HealthPayload | null>(null);
  const [backendState, setBackendState] = useState("檢查中");
  const [sidebarCollapsed, setSidebarCollapsed] = useState(() => window.localStorage.getItem("amv.sidebar.collapsed") === "1");
  const [authRequired, setAuthRequired] = useState(false);
  const [authenticated, setAuthenticated] = useState(true);
  const [tokenInput, setTokenInput] = useState("");
  const [subtitleSize, setSubtitleSize] = useState(56);
  const [subtitleMargin, setSubtitleMargin] = useState(48);
  const [burnSubtitles, setBurnSubtitles] = useState(false);
  const [page, setPage] = useState<"studio" | "jobs" | "review" | "settings">("studio");
  const [platform, setPlatform] = useState<PlatformSettings | null>(null);
  const [maxVideos, setMaxVideos] = useState(48);
  const [maxUploadMb, setMaxUploadMb] = useState(2048);
  const [maxBatchVideos, setMaxBatchVideos] = useState(4);
  const [maxBatchMb, setMaxBatchMb] = useState(800);
  const [maxBatchDuration, setMaxBatchDuration] = useState(3000);
  const [videoDurations, setVideoDurations] = useState<number[]>([]);
  const [probing, setProbing] = useState(false);
  const [uploadPercent, setUploadPercent] = useState<number | null>(null);
  const [uploadNote, setUploadNote] = useState("正在上傳素材");

  async function refreshHistory(): Promise<JobRecord[]> {
    try {
      const jobs = await fetchJobs();
      setHistory(jobs);
      return jobs;
    } catch {
      setHistory([]);
      return [];
    }
  }

  function attachActiveJob(jobs: JobRecord[]) {
    const active = jobs.find(
      (item) => item.status === "uploading" || item.status === "queued" || item.status === "running",
    );
    if (!active) return;
    setJob(active);
    setBusy(true);
    setPage("jobs");
  }

  async function loadAnalysis(jobId: string) {
    try {
      setAnalysis(await fetchAnalysis(jobId));
    } catch {
      setAnalysis(null);
    }
  }

  useEffect(() => {
    fetchHealth()
      .then((payload) => {
        setHealthPayload(payload);
        setBackendState("已就緒");
        setAuthRequired(Boolean(payload.auth_required));
        setMaxVideos(payload.limits?.max_videos || 48);
        setMaxUploadMb(payload.limits?.max_upload_mb || 2048);
        setMaxBatchVideos(payload.limits?.max_videos_per_batch || 4);
        setMaxBatchMb(payload.limits?.max_batch_upload_mb || 800);
        setMaxBatchDuration(payload.limits?.max_batch_duration_sec || 3000);
        if (payload.capabilities?.demucs) setUseVocals(true);
      })
      .catch(() => {
        setHealthPayload(null);
        setBackendState("重新連線中");
      });
    fetchSession()
      .then((payload) => {
        setAuthRequired(payload.auth_required);
        setAuthenticated(payload.authenticated);
        if (payload.authenticated) {
          fetchStyles()
            .then(setStyles)
            .catch(() => setStyles(FALLBACK_STYLES));
          refreshHistory().then(attachActiveJob);
          fetchSettings()
            .then((payload) => {
              setPlatform(payload);
              setBeatsPerCut(payload.rhythm.beats_per_cut);
            })
            .catch(() => setPlatform(null));
        }
      })
      .catch(() => setAuthenticated(false));
  }, []);

  useEffect(() => {
    const timer = window.setInterval(() => {
      fetchHealth()
        .then((payload) => {
          setHealthPayload(payload);
          setBackendState("已就緒");
        })
        .catch(() => {
          setHealthPayload(null);
          setBackendState("重新連線中");
        });
    }, 3000);
    return () => window.clearInterval(timer);
  }, []);

  useEffect(() => {
    if (!job || job.status === "succeeded" || job.status === "failed") return;
    const timer = window.setInterval(async () => {
      try {
        const next = await fetchJob(job.id);
        setJob(next);
        setError((current) => (current.includes("重新連線") ? "" : current));
        if (next.status === "succeeded" || next.status === "failed") {
          setBusy(false);
          refreshHistory();
          if (next.status === "succeeded") {
            loadAnalysis(next.id);
          }
        }
      } catch {
        setBackendState("重新連線中");
        setError("後端暫時中斷，正在重新連線。恢復後會繼續這次工作。");
      }
    }, 1200);
    return () => window.clearInterval(timer);
  }, [job]);

  useEffect(() => {
    let cancelled = false;
    if (!videos.length) {
      setVideoDurations([]);
      setProbing(false);
      return;
    }
    setProbing(true);
    const controller = new AbortController();
    Promise.all(videos.map((file) => readVideoDuration(file, controller.signal)))
      .then((durations) => {
        if (!cancelled) setVideoDurations(durations);
      })
      .finally(() => {
        if (!cancelled) setProbing(false);
      });
    return () => {
      cancelled = true;
      controller.abort();
    };
  }, [videos]);

  const selectedBytes = videos.reduce((sum, file) => sum + file.size, 0) + (audio?.size || 0) + (lyrics?.size || 0);
  const overVideoLimit = videos.length > maxVideos;
  const plannedBatches = planBatches(
    videos.map((file, index) => ({ file, duration: videoDurations[index] || 0 })),
    {
      maxCount: maxBatchVideos,
      maxBytes: maxBatchMb * 1024 * 1024,
      maxDurationSec: maxBatchDuration,
    },
  );
  const canSubmit = videos.length > 0 && !!audio && !busy && !overVideoLimit && !probing;
  const previewUrl = useMemo(
    () => (job?.status === "succeeded" ? downloadUrl(job.id) : ""),
    [job],
  );
  const timelineDuration = analysis?.duration || job?.result?.duration || 0;

  function applyStyle(next: StyleOption) {
    setStyle(next.id);
    setBeatsPerCut(next.beats_per_cut);
    if (next.id === "character") {
      setUseCharacter(true);
    }
  }

  async function onLogin(event: FormEvent) {
    event.preventDefault();
    setError("");
    try {
      await login(tokenInput);
      setAuthenticated(true);
      setTokenInput("");
      fetchStyles()
        .then(setStyles)
        .catch(() => setStyles(FALLBACK_STYLES));
      refreshHistory().then(attachActiveJob);
      fetchSettings()
        .then((payload) => {
          setPlatform(payload);
          setBeatsPerCut(payload.rhythm.beats_per_cut);
        })
        .catch(() => setPlatform(null));
    } catch (err) {
      setAuthenticated(false);
      setError(err instanceof Error ? err.message : "登入失敗");
    }
  }

  async function onSubmit(event: FormEvent) {
    event.preventDefault();
    if (!canSubmit || !audio) return;
    setBusy(true);
    setError("");
    setJob(null);
    setAnalysis(null);
    setUploadPercent(0);
    const batches = plannedBatches.length ? plannedBatches : [videos.map((file) => ({ file, duration: 0 }))];
    const totalBytes = Math.max(
      1,
      batches.reduce((sum, batch) => sum + batch.reduce((inner, item) => inner + item.file.size, 0), 0) +
        audio.size +
        (lyrics?.size || 0),
    );
    let uploadedBytes = 0;
    const trackUpload = (batchBytes: number, batchIndex: number, batchCount: number) => (percent: number) => {
      const loaded = uploadedBytes + Math.round((batchBytes * percent) / 100);
      setUploadPercent(Math.max(1, Math.min(99, Math.round((loaded / totalBytes) * 100))));
      setUploadNote(`正在上傳第 ${batchIndex}/${batchCount} 批`);
    };
    const fillCommon = (form: FormData) => {
      form.append("audio", audio);
      if (lyrics) form.append("lyrics", lyrics);
      form.append("beats_per_cut", String(beatsPerCut));
      form.append("style", style);
      form.append("use_character", useCharacter ? "true" : "false");
      form.append("use_vocals", useVocals ? "true" : "false");
      if (platform) {
        form.append(
          "params",
          JSON.stringify({
            rhythm: { beats_per_cut: beatsPerCut },
            editing: {
              allow_reuse: platform.editing.allow_reuse,
            },
            oped: platform.oped,
            render: {
              width: platform.render.width,
              height: platform.render.height,
              fps: platform.render.fps,
              video_codec: platform.render.video_codec,
              audio_codec: platform.render.audio_codec,
              container: platform.render.container,
              crf: platform.render.crf,
              preset: platform.render.preset,
              crossfade_sec: platform.render.crossfade_sec,
              end_card_sec: platform.render.end_card_sec,
              end_card_text: platform.render.end_card_text,
            },
            refine: { enabled: platform.refine.enabled, max_rounds: platform.refine.max_rounds },
            timeline_qa: { enabled: platform.timeline_qa.enabled },
          }),
        );
      }
    };
    try {
      const staged = batches.length > 1;
      const first = new FormData();
      batches[0].forEach((item) => first.append("videos", item.file));
      fillCommon(first);
      if (staged) first.append("defer_start", "true");
      setUploadNote(staged ? `正在上傳第 1/${batches.length} 批` : "正在上傳素材");
      let created = await createJob(
        first,
        trackUpload(
          batches[0].reduce((sum, item) => sum + item.file.size, 0) + audio.size + (lyrics?.size || 0),
          1,
          batches.length,
        ),
      );
      uploadedBytes += batches[0].reduce((sum, item) => sum + item.file.size, 0) + audio.size + (lyrics?.size || 0);
      if (staged) {
        setJob(created);
        for (let index = 1; index < batches.length; index += 1) {
          const next = new FormData();
          batches[index].forEach((item) => next.append("videos", item.file));
          const batchBytes = batches[index].reduce((sum, item) => sum + item.file.size, 0);
          created = await appendJobVideos(created.id, next, trackUpload(batchBytes, index + 1, batches.length));
          uploadedBytes += batchBytes;
          setJob(created);
        }
        setUploadNote("素材已收齊，開始排隊");
        created = await startJob(created.id);
      }
      setUploadPercent(null);
      setJob(created);
      setPage("jobs");
      refreshHistory();
    } catch (err) {
      setBusy(false);
      setUploadPercent(null);
      setError(explainError(err instanceof Error ? err.message : "建立工作失敗"));
    }
  }

  async function onRetry() {
    if (!job) return;
    setBusy(true);
    setError("");
    setAnalysis(null);
    try {
      const next = await retryJob(job.id);
      setJob(next);
    } catch (err) {
      setBusy(false);
      setError(explainError(err instanceof Error ? err.message : "重試失敗"));
    }
  }

  async function openHistory(item: JobRecord) {
    setError("");
    setJob(item);
    setPage("jobs");
    setBusy(item.status === "uploading" || item.status === "queued" || item.status === "running");
    if (item.status === "succeeded") {
      loadAnalysis(item.id);
    } else {
      setAnalysis(null);
    }
  }

  const navItems = [
    { id: "studio" as const, label: "工作室", short: "工", testId: "nav-studio" },
    { id: "jobs" as const, label: "工作進度", short: "進", testId: "nav-jobs" },
    { id: "review" as const, label: "人工審核", short: "審", testId: "nav-review" },
    { id: "settings" as const, label: "設定", short: "設", testId: "nav-settings" },
  ];
  const caps = healthPayload?.capabilities || {};
  const resources = healthPayload?.resources || {};
  const statusRows = [
    { label: "後端", value: backendState },
    { label: "FFmpeg", value: healthPayload ? (healthPayload.ffmpeg ? "可用" : "找不到") : "—" },
    { label: "YOLO", value: caps.yolo ? "可用" : "改用畫面中心" },
    { label: "Demucs", value: caps.demucs ? "可用" : "改用語音頻帶" },
    {
      label: "GPU",
      value: resources.gpu_enabled ? "運算開啟" : caps.cuda ? "可用未開" : "無 CUDA",
    },
    { label: "處理緒", value: resources.worker_threads ? `${resources.worker_threads} 緒` : "自動" },
    { label: "鏡頭切割", value: caps.transnet ? "TransNetV2" : "直方圖加幀差" },
    { label: "拍點", value: caps.beat_this ? "Beat This!" : "librosa" },
    { label: "段落", value: caps.songformer ? "SongFormer" : "能量與人聲曲線" },
  ];

  function toggleSidebar() {
    setSidebarCollapsed((current) => {
      const next = !current;
      window.localStorage.setItem("amv.sidebar.collapsed", next ? "1" : "0");
      return next;
    });
  }

  return (
    <div className={sidebarCollapsed ? "shell collapsed" : "shell"}>
      <aside className={sidebarCollapsed ? "sidebar collapsed" : "sidebar"}>
        <div className="sidebar-brand">
          <p className="eyebrow">AUTO AMV STUDIO</p>
          <h1>自動剪歌姬</h1>
          <button type="button" className="sidebar-toggle" data-testid="sidebar-toggle" onClick={toggleSidebar}>
            {sidebarCollapsed ? "展開" : "收起"}
          </button>
        </div>
        {authenticated ? (
          <nav className="sidebar-nav" aria-label="主要分頁">
            {navItems.map((item) => (
              <button
                key={item.id}
                type="button"
                data-testid={item.testId}
                className={page === item.id ? "active" : ""}
                title={item.label}
                onClick={() => {
                  if (page === "review" && item.id !== "review") {
                    const dirty = document.querySelector("[data-review-dirty='1']");
                    if (dirty && !window.confirm("審核頁還有未保存的修改，確定離開？")) return;
                  }
                  setPage(item.id);
                }}
              >
                {sidebarCollapsed ? item.short : item.label}
              </button>
            ))}
          </nav>
        ) : null}
        <div className="sidebar-foot">
          {sidebarCollapsed ? (
            <div className="status-pill" data-testid="status-summary">
              {backendState}
            </div>
          ) : (
            <ul className="status-list" data-testid="status-list">
              {statusRows.map((item) => (
                <li key={item.label}>
                  <span>{item.label}</span>
                  <strong>{item.value}</strong>
                </li>
              ))}
            </ul>
          )}
        </div>
      </aside>
      <div className="page">
      {authRequired && !authenticated ? (
        <form className="panel login-panel" onSubmit={onLogin}>
          <h2>需要存取權杖</h2>
          <p className="placeholder">這個站點已開啟防護。請輸入部署時設定的存取權杖。</p>
          <label className="slider">
            <span>存取權杖</span>
            <input
              type="password"
              value={tokenInput}
              onChange={(event) => setTokenInput(event.target.value)}
              autoComplete="current-password"
            />
          </label>
          <button type="submit" disabled={!tokenInput.trim()}>
            進入工作室
          </button>
          {error ? <p className="error">{error}</p> : null}
        </form>
      ) : page === "settings" ? (
        <SettingsPage
          onSaved={(payload) => {
            setPlatform(payload);
            setBeatsPerCut(payload.rhythm.beats_per_cut);
          }}
        />
      ) : page === "review" ? (
        <ReviewPage
          jobs={history}
          selectedId={job?.status === "succeeded" ? job.id : undefined}
          onSelect={(item) => {
            setJob(item);
            loadAnalysis(item.id);
          }}
          onRenderStart={(next) => {
            setJob(next);
            setBusy(true);
            setPage("jobs");
            refreshHistory();
          }}
        />
      ) : page === "studio" ? (
        <form className="panel" onSubmit={onSubmit}>
          <h2 className="page-title">工作室</h2>
          <p className="lead">放入音樂與影片，系統會依拍點挑選畫面，並輸出可改字級的字幕檔。</p>
          <label className="drop">
            <span>影片素材</span>
            <strong>{fileLabel(videos)}</strong>
            <input
              type="file"
              accept="video/mp4,video/quicktime,video/x-matroska,video/webm,video/x-msvideo"
              multiple
              onChange={(event) => {
                const next = Array.from(event.target.files || []);
                setVideos(next);
                if (next.length > maxVideos) {
                  setError(`一次最多 ${maxVideos} 部影片，這次選了 ${next.length} 部`);
                } else if (error.includes("一次最多")) {
                  setError("");
                }
              }}
            />
          </label>
          <p className="limit-note" data-testid="batch-plan">
            已選 {videos.length} 部，上限 {maxVideos} 部
            {videos.length ? ` · ${formatSize(selectedBytes)}` : ""}
            {` · 單檔上限 ${maxUploadMb} MB`}
            {videos.length
              ? probing
                ? " · 正在讀取影片長度"
                : plannedBatches.length > 1
                  ? ` · 將拆成 ${plannedBatches.length} 批`
                  : " · 這批可一次處理"
              : ""}
          </p>
          {plannedBatches.length > 1 ? (
            <ol className="batch-list">
              {plannedBatches.map((batch, index) => {
                const bytes = batch.reduce((sum, item) => sum + item.file.size, 0);
                const duration = batch.reduce((sum, item) => sum + (item.duration || 0), 0);
                return (
                  <li key={`batch-${index}`}>
                    第 {index + 1} 批 · {batch.length} 部 · {formatSize(bytes)} · {formatDuration(duration)}
                  </li>
                );
              })}
            </ol>
          ) : null}

          <label className="drop">
            <span>音樂</span>
            <strong>{audio ? audio.name : "尚未選擇"}</strong>
            <input
              type="file"
              accept="audio/mpeg,audio/wav,audio/flac,audio/mp4,audio/ogg"
              onChange={(event) => setAudio(event.target.files?.[0] || null)}
            />
          </label>

          <label className="drop">
            <span>歌詞（JSON / LRC / TXT）</span>
            <strong>{lyrics ? lyrics.name : "可先略過"}</strong>
            <input
              type="file"
              accept=".json,.lrc,.txt"
              onChange={(event) => setLyrics(event.target.files?.[0] || null)}
            />
          </label>

          <div className="style-block">
            <span>剪輯風格</span>
            <div className="style-row">
              {styles.map((item) => (
                <button
                  key={item.id}
                  type="button"
                  className={item.id === style ? "style-chip active" : "style-chip"}
                  onClick={() => applyStyle(item)}
                >
                  {item.label}
                </button>
              ))}
            </div>
          </div>

          <label className="slider">
            <span>{beatsPerCut > 0 ? `一般停留每 ${beatsPerCut} 拍` : "依歌曲拍點自動決定停留"}</span>
            <input
              type="range"
              min={0}
              max={12}
              value={beatsPerCut}
              onChange={(event) => setBeatsPerCut(Number(event.target.value))}
            />
          </label>

          {platform ? (
            <div className="param-summary" data-testid="studio-params">
              <span>停留會依這首歌的 BPM 對齊整拍</span>
              <span>疊化 {platform.render.crossfade_sec.toFixed(1)} 秒</span>
              <span data-testid="studio-output">
                {platform.render.width}×{platform.render.height} · {platform.render.fps === "source" ? "來源幀率" : `${platform.render.fps} fps`} ·{" "}
                {platform.render.container.toUpperCase()} · CRF {platform.render.crf}
              </span>
              <span>{platform.llm.director_mode === "llm_mcp" ? "LLM MCP 導演" : "規則導演"}</span>
              <span>{platform.llm.api_key_set ? "LLM 已設定" : "LLM 未設定，使用規則"}</span>
            </div>
          ) : null}

          <div className="toggle-block">
            <label className="toggle">
              <input
                type="checkbox"
                checked={useCharacter}
                onChange={(event) => setUseCharacter(event.target.checked)}
              />
              <span>角色選鏡</span>
            </label>
            <label className="toggle">
              <input
                type="checkbox"
                checked={useVocals}
                onChange={(event) => setUseVocals(event.target.checked)}
              />
              <span>嘗試分離人聲</span>
            </label>
          </div>

          <button type="submit" disabled={!canSubmit}>
            {busy ? "剪輯中…" : "開始自動剪輯"}
          </button>
          {error ? <p className="error">{error}</p> : null}
        </form>
      ) : (
        <section className="panel preview">
          <h2>工作進度</h2>
          <div className="process-panel" data-testid="job-progress">
          {uploadPercent !== null ? (
            <>
              <div className="meter">
                <div style={{ width: `${uploadPercent}%` }} />
              </div>
              <p className="message">
                {uploadNote} · {uploadPercent}%
              </p>
              <ol className="process-steps">
                {PROCESS_STEPS.map((step, index) => (
                  <li key={step.label} className={index === 0 ? "active" : ""}>
                    {step.label}
                  </li>
                ))}
              </ol>
            </>
          ) : job ? (
            <>
              <div className="meter">
                <div style={{ width: `${job.progress}%` }} />
              </div>
              <p className="message">
                {statusLabel(job.status)} · {job.message} · {job.progress}%
              </p>
              <ol className="process-steps">
                {PROCESS_STEPS.map((step) => {
                  const current = job.progress >= step.at;
                  const active =
                    job.status !== "succeeded" &&
                    job.status !== "failed" &&
                    job.progress >= step.at &&
                    (PROCESS_STEPS.find((item) => item.at > step.at)?.at ?? 101) > job.progress;
                  return (
                    <li key={step.label} className={active ? "active" : current ? "done" : ""}>
                      {step.label}
                    </li>
                  );
                })}
              </ol>
              {job.result ? (
                <p className="meta">
                  BPM {job.result.bpm ?? "-"}
                  {job.result.hold_beats ? ` · 停留 ${job.result.hold_beats} 拍` : ""}
                  {job.result.insert_beats ? ` · 穿插 ${job.result.insert_beats} 拍` : ""}
                  {` · ${job.result.clip_count ?? 0} 個片段`}
                  {job.result.lyric_count ? ` · ${job.result.lyric_count} 句歌詞` : ""}
                  {job.result.analysis_source === "vocals" ? " · 人聲節奏" : ""}
                  {job.result.lyric_alignment === "vocal" ? " · 歌詞已依人聲對齊" : ""}
                  {job.result.section_count ? ` · ${job.result.section_count} 個段落` : ""}
                  {job.result.beat_source ? ` · 拍點 ${job.result.beat_source}` : ""}
                  {job.result.director_source === "llm_mcp" || job.result.director_source === "llm"
                    ? " · LLM MCP 導演"
                    : job.result.director_source
                      ? " · 規則導演"
                      : ""}
                </p>
              ) : null}
              {analysis?.sections?.length ? (
                <div className="section-row" aria-label="歌曲段落">
                  {analysis.sections.map((section, index) => (
                    <span key={`${section.label ?? "section"}-${index}`} className={`section-chip ${section.label || ""}`}>
                      {_sectionLabel(section.label)} {Number(section.start || 0).toFixed(1)}s
                    </span>
                  ))}
                </div>
              ) : null}
              {analysis?.clips?.length ? (
                <div className="timeline" aria-label="剪輯時間軸">
                  {analysis.clips.map((clip, index) => {
                    const start = Number(clip.timeline_start || 0);
                    const end = Number(clip.timeline_end || start);
                    const width = timelineDuration ? Math.max(((end - start) / timelineDuration) * 100, 2) : 8;
                    const title = [
                      `${start.toFixed(1)}s - ${end.toFixed(1)}s`,
                      clip.section ? _sectionLabel(clip.section) : "",
                      clip.caption || "",
                      clip.lyric || "",
                    ]
                      .filter(Boolean)
                      .join(" · ");
                    return (
                      <span
                        key={`${clip.index ?? index}-${start}`}
                        className={clip.section || ""}
                        style={{ width: `${width}%` }}
                        title={title}
                      />
                    );
                  })}
                </div>
              ) : null}
              {analysis?.refine ? (
                <p className="meta">
                  適配 {Number(analysis.refine.total || 0).toFixed(3)} · 節奏{" "}
                  {Number(analysis.refine.rhythm || 0).toFixed(2)} · 銜接{" "}
                  {Number(analysis.refine.continuity || 0).toFixed(2)} · 調整 {analysis.refine.rounds ?? 0} 輪
                </p>
              ) : null}
              {analysis?.timeline_qa ? (
                <div className="qa-block">
                  <p className="meta">
                    閃畫面 {analysis.timeline_qa.flash_count ?? 0} · 錯拍 {analysis.timeline_qa.offbeat_planned ?? 0} ·
                    漏切 {analysis.timeline_qa.missed_cuts ?? 0}
                  </p>
                  {job ? (
                    <img
                      className="qa-chart"
                      src={timelineChartUrl(job.id)}
                      alt="色彩分布與音譜對照"
                    />
                  ) : null}
                </div>
              ) : null}
              {analysis?.scenes?.length ? (
                <p className="meta">
                  鏡頭 {analysis.scenes.length} · {analysis.videos?.[0]?.scene_method || "histogram"} ·
                  描述 {analysis.videos?.[0]?.caption_source || "heuristic"}
                  {analysis.videos?.[0]?.content_start != null
                    ? ` · 正片 ${analysis.videos[0].content_start}s–${analysis.videos[0].content_end}s`
                    : ""}
                  {analysis.scenes[0]?.caption ? ` · ${analysis.scenes[0].caption}` : ""}
                </p>
              ) : null}
              {job.status === "failed" ? (
                <p className="error" data-testid="job-error">
                  {explainError(job.error)}
                </p>
              ) : null}
              {previewUrl ? (
                <>
                  <video src={previewUrl} controls />
                  <a className="download" href={previewUrl}>
                    下載成片
                  </a>
                  {job.status === "succeeded" ? (
                    <p className="meta" data-testid="export-path">
                      成片位置 output/exports/{job.id}/{job.result?.output || "film.mp4"}
                    </p>
                  ) : null}
                  {job.result?.lyric_count ? (
                    <div className="subtitle-block">
                      <a className="download secondary-link" href={subtitleUrl(job.id)}>
                        下載字幕檔
                      </a>
                      <label className="slider">
                        <span>字幕大小 {subtitleSize}</span>
                        <input
                          type="range"
                          min={24}
                          max={84}
                          value={subtitleSize}
                          onChange={(event) => setSubtitleSize(Number(event.target.value))}
                        />
                      </label>
                      <label className="slider">
                        <span>字幕邊距 {subtitleMargin}</span>
                        <input
                          type="range"
                          min={16}
                          max={96}
                          value={subtitleMargin}
                          onChange={(event) => setSubtitleMargin(Number(event.target.value))}
                        />
                      </label>
                      <label className="toggle">
                        <input
                          type="checkbox"
                          checked={burnSubtitles}
                          onChange={(event) => setBurnSubtitles(event.target.checked)}
                        />
                        <span>同時燒進成片</span>
                      </label>
                      <button
                        type="button"
                        className="secondary"
                        disabled={busy}
                        onClick={async () => {
                          setBusy(true);
                          setError("");
                          try {
                            await updateSubtitles(job.id, subtitleSize, subtitleMargin, burnSubtitles);
                          } catch (err) {
                            setError(err instanceof Error ? err.message : "更新字幕失敗");
                          } finally {
                            setBusy(false);
                          }
                        }}
                      >
                        重出字幕
                      </button>
                    </div>
                  ) : null}
                </>
              ) : null}
              {job.status === "failed" || job.status === "succeeded" ? (
                <button type="button" className="secondary" onClick={onRetry} disabled={busy}>
                  用同一批素材重跑
                </button>
              ) : null}
            </>
          ) : (
            <p className="placeholder">目前沒有處理中的工作。送出後這裡會顯示上傳與剪輯進度；失敗時也會寫明原因。</p>
          )}
          {error && !job && uploadPercent === null ? (
            <p className="error" data-testid="job-error">
              {explainError(error)}
            </p>
          ) : null}
          </div>

          <div className="history">
            <h3>最近工作</h3>
            {history.length ? (
              history.slice(0, 12).map((item) => (
                <button key={item.id} type="button" className="history-item" onClick={() => openHistory(item)}>
                  <span>{item.id.slice(0, 8)}</span>
                  <span>{statusLabel(item.status)}</span>
                  {item.status === "failed" ? <small>{explainError(item.error || item.message)}</small> : null}
                </button>
              ))
            ) : (
              <p className="placeholder">還沒有工作紀錄。</p>
            )}
          </div>
        </section>
      )}
      </div>
    </div>
  );
}
