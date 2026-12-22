import { FormEvent, useEffect, useMemo, useState } from "react";
import {
  JobRecord,
  StyleOption,
  createJob,
  downloadUrl,
  fetchHealth,
  fetchJob,
  fetchJobs,
  fetchStyles,
  retryJob,
} from "./api";

function fileLabel(files: File[]): string {
  if (!files.length) return "尚未選擇";
  if (files.length === 1) return files[0].name;
  return `${files.length} 個檔案`;
}

const FALLBACK_STYLES: StyleOption[] = [
  { id: "balanced", label: "均衡", beats_per_cut: 4 },
  { id: "fast", label: "快切", beats_per_cut: 2 },
  { id: "lyrical", label: "抒情", beats_per_cut: 8 },
  { id: "character", label: "角色向", beats_per_cut: 4 },
];

export default function App() {
  const [videos, setVideos] = useState<File[]>([]);
  const [audio, setAudio] = useState<File | null>(null);
  const [lyrics, setLyrics] = useState<File | null>(null);
  const [beatsPerCut, setBeatsPerCut] = useState(4);
  const [style, setStyle] = useState("balanced");
  const [styles, setStyles] = useState<StyleOption[]>(FALLBACK_STYLES);
  const [job, setJob] = useState<JobRecord | null>(null);
  const [history, setHistory] = useState<JobRecord[]>([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [health, setHealth] = useState("檢查後端中…");

  async function refreshHistory() {
    try {
      setHistory(await fetchJobs());
    } catch {
      setHistory([]);
    }
  }

  useEffect(() => {
    fetchHealth()
      .then((payload) => {
        setHealth(payload.ffmpeg ? "後端與 FFmpeg 已就緒" : "後端已啟動，但找不到 FFmpeg");
      })
      .catch(() => setHealth("後端未連線"));
    fetchStyles()
      .then(setStyles)
      .catch(() => setStyles(FALLBACK_STYLES));
    refreshHistory();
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

  function applyStyle(next: StyleOption) {
    setStyle(next.id);
    setBeatsPerCut(next.beats_per_cut);
  }

  async function onSubmit(event: FormEvent) {
    event.preventDefault();
    if (!canSubmit || !audio) return;
    setBusy(true);
    setError("");
    setJob(null);
    const form = new FormData();
    videos.forEach((file) => form.append("videos", file));
    form.append("audio", audio);
    if (lyrics) form.append("lyrics", lyrics);
    form.append("beats_per_cut", String(beatsPerCut));
    form.append("style", style);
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
  }

  return (
    <div className="page">
      <header className="hero">
        <p className="eyebrow">AUTO AMV STUDIO</p>
        <h1>自動剪歌姬</h1>
        <p className="lead">放入音樂與影片，系統會依拍點挑選畫面，並可燒錄歌詞字幕。</p>
        <div className="status-pill">{health}</div>
      </header>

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
            <span>每 {beatsPerCut} 拍切一次</span>
            <input
              type="range"
              min={1}
              max={8}
              value={beatsPerCut}
              onChange={(event) => setBeatsPerCut(Number(event.target.value))}
            />
          </label>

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
                </p>
              ) : null}
              {job.status === "failed" ? <p className="error">{job.error}</p> : null}
              {previewUrl ? (
                <>
                  <video src={previewUrl} controls />
                  <a className="download" href={previewUrl}>
                    下載成片
                  </a>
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
    </div>
  );
}
