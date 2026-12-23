import { FormEvent, useEffect, useMemo, useState } from "react";
import {
  AnalysisPayload,
  JobRecord,
  StyleOption,
  createJob,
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
  login,
  retryJob,
} from "./api";

function fileLabel(files: File[]): string {
  if (!files.length) return "尚未選擇";
  if (files.length === 1) return files[0].name;
  return `${files.length} 個檔案`;
}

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
  const [health, setHealth] = useState("檢查後端中…");
  const [capabilityNote, setCapabilityNote] = useState("角色選鏡可用畫面中心特徵；人聲分析預設用語音頻帶。");
  const [authRequired, setAuthRequired] = useState(false);
  const [authenticated, setAuthenticated] = useState(true);
  const [tokenInput, setTokenInput] = useState("");
  const [subtitleSize, setSubtitleSize] = useState(56);
  const [subtitleMargin, setSubtitleMargin] = useState(48);
  const [burnSubtitles, setBurnSubtitles] = useState(false);

  async function refreshHistory() {
    try {
      setHistory(await fetchJobs());
    } catch {
      setHistory([]);
    }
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
        setHealth(payload.ffmpeg ? "後端與 FFmpeg 已就緒" : "後端已啟動，但找不到 FFmpeg");
        setAuthRequired(Boolean(payload.auth_required));
        const caps = payload.capabilities || {};
        const yolo = caps.yolo ? "YOLO 可用" : "YOLO 未安裝，改用畫面中心特徵";
        const demucs = caps.demucs ? "Demucs 可用" : "Demucs 未安裝，改用語音頻帶";
        const shots = caps.transnet ? "TransNetV2 可用" : "鏡頭切割改用直方圖加幀差";
        const beats = caps.beat_this ? "Beat This! 可用" : "拍點改用 librosa";
        const structure = caps.songformer ? "SongFormer 可用" : "段落改用能量與人聲曲線";
        setCapabilityNote(`${yolo} · ${demucs} · ${shots} · ${beats} · ${structure}`);
      })
      .catch(() => setHealth("後端未連線"));
    fetchSession()
      .then((payload) => {
        setAuthRequired(payload.auth_required);
        setAuthenticated(payload.authenticated);
        if (payload.authenticated) {
          fetchStyles()
            .then(setStyles)
            .catch(() => setStyles(FALLBACK_STYLES));
          refreshHistory();
        }
      })
      .catch(() => setAuthenticated(false));
  }, []);

  useEffect(() => {
    if (!job || job.status === "succeeded" || job.status === "failed") return;
    const timer = window.setInterval(async () => {
      try {
        const next = await fetchJob(job.id);
        setJob(next);
        if (next.status === "succeeded" || next.status === "failed") {
          setBusy(false);
          refreshHistory();
          if (next.status === "succeeded") {
            loadAnalysis(next.id);
          }
        }
      } catch (err) {
        setError(err instanceof Error ? err.message : "輪詢失敗");
        setBusy(false);
      }
    }, 1200);
    return () => window.clearInterval(timer);
  }, [job]);

  const canSubmit = videos.length > 0 && !!audio && !busy;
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
      refreshHistory();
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
    const form = new FormData();
    videos.forEach((file) => form.append("videos", file));
    form.append("audio", audio);
    if (lyrics) form.append("lyrics", lyrics);
    form.append("beats_per_cut", String(beatsPerCut));
    form.append("style", style);
    form.append("use_character", useCharacter ? "true" : "false");
    form.append("use_vocals", useVocals ? "true" : "false");
    try {
      const created = await createJob(form);
      setJob(created);
      refreshHistory();
    } catch (err) {
      setBusy(false);
      setError(err instanceof Error ? err.message : "建立工作失敗");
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
      setError(err instanceof Error ? err.message : "重試失敗");
    }
  }

  async function openHistory(item: JobRecord) {
    setError("");
    setJob(item);
    setBusy(item.status === "queued" || item.status === "running");
    if (item.status === "succeeded") {
      loadAnalysis(item.id);
    } else {
      setAnalysis(null);
    }
  }

  return (
    <div className="page">
      <header className="hero">
        <p className="eyebrow">AUTO AMV STUDIO</p>
        <h1>自動剪歌姬</h1>
        <p className="lead">放入音樂與影片，系統會依拍點挑選畫面，並輸出可改字級的字幕檔。</p>
        <div className="status-pill">{health}</div>
        <p className="capability">{capabilityNote}</p>
      </header>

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
      ) : (
      <main className="layout">
        <form className="panel" onSubmit={onSubmit}>
          <label className="drop">
            <span>影片素材</span>
            <strong>{fileLabel(videos)}</strong>
            <input
              type="file"
              accept="video/mp4,video/quicktime,video/x-matroska,video/webm,video/x-msvideo"
              multiple
              onChange={(event) => setVideos(Array.from(event.target.files || []))}
            />
          </label>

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

        <section className="panel preview">
          <h2>工作進度</h2>
          {job ? (
            <>
              <div className="meter">
                <div style={{ width: `${job.progress}%` }} />
              </div>
              <p className="message">
                {job.message} · {job.progress}%
              </p>
              {job.result ? (
                <p className="meta">
                  BPM {job.result.bpm ?? "-"} · {job.result.clip_count ?? 0} 個片段
                  {job.result.lyric_count ? ` · ${job.result.lyric_count} 句歌詞` : ""}
                  {job.result.analysis_source === "vocals" ? " · 人聲節奏" : ""}
                  {job.result.lyric_alignment === "vocal" ? " · 歌詞已依人聲對齊" : ""}
                  {job.result.section_count ? ` · ${job.result.section_count} 個段落` : ""}
                  {job.result.beat_source ? ` · 拍點 ${job.result.beat_source}` : ""}
                  {job.result.director_source === "llm" ? " · LLM 導演" : job.result.director_source ? " · 規則導演" : ""}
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
              {job.status === "failed" ? <p className="error">{job.error}</p> : null}
              {previewUrl ? (
                <>
                  <video src={previewUrl} controls />
                  <a className="download" href={previewUrl}>
                    下載成片
                  </a>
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
            <p className="placeholder">成片會顯示在這裡。可選擇風格、上傳歌詞，完成後直接預覽。</p>
          )}

          <div className="history">
            <h3>最近工作</h3>
            {history.length ? (
              history.slice(0, 6).map((item) => (
                <button key={item.id} type="button" className="history-item" onClick={() => openHistory(item)}>
                  <span>{item.id.slice(0, 8)}</span>
                  <span>{item.status}</span>
                </button>
              ))
            ) : (
              <p className="placeholder">還沒有工作紀錄。</p>
            )}
          </div>
        </section>
      </main>
      )}
    </div>
  );
}
