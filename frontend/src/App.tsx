import { FormEvent, useEffect, useMemo, useState } from "react";
import { JobRecord, createJob, downloadUrl, fetchHealth, fetchJob } from "./api";

function fileLabel(files: File[]): string {
  if (!files.length) return "尚未選擇";
  if (files.length === 1) return files[0].name;
  return `${files.length} 個檔案`;
}

export default function App() {
  const [videos, setVideos] = useState<File[]>([]);
  const [audio, setAudio] = useState<File | null>(null);
  const [lyrics, setLyrics] = useState<File | null>(null);
  const [beatsPerCut, setBeatsPerCut] = useState(4);
  const [job, setJob] = useState<JobRecord | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [health, setHealth] = useState("檢查後端中…");

  useEffect(() => {
    fetchHealth()
      .then((payload) => {
        setHealth(payload.ffmpeg ? "後端與 FFmpeg 已就緒" : "後端已啟動，但找不到 FFmpeg");
      })
      .catch(() => setHealth("後端未連線"));
  }, []);

  useEffect(() => {
    if (!job || job.status === "succeeded" || job.status === "failed") return;
    const timer = window.setInterval(async () => {
      try {
        const next = await fetchJob(job.id);
        setJob(next);
        if (next.status === "succeeded" || next.status === "failed") {
          setBusy(false);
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
    try {
      const created = await createJob(form);
      setJob(created);
    } catch (err) {
      setBusy(false);
      setError(err instanceof Error ? err.message : "建立工作失敗");
    }
  }

  return (
    <div className="page">
      <header className="hero">
        <p className="eyebrow">AUTO AMV STUDIO</p>
        <h1>自動剪歌姬</h1>
        <p className="lead">放入音樂與影片，系統會依拍點挑選畫面並輸出對拍剪輯。</p>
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
            <span>歌詞（可選，後續版本會用於字幕）</span>
            <strong>{lyrics ? lyrics.name : "可先略過"}</strong>
            <input
              type="file"
              accept=".json,.lrc,.txt"
              onChange={(event) => setLyrics(event.target.files?.[0] || null)}
            />
          </label>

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
              {job.result?.bpm ? (
                <p className="meta">
                  BPM {job.result.bpm} · {job.result.clip_count} 個片段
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
            </>
          ) : (
            <p className="placeholder">成片會顯示在這裡。基礎流程會先完成對拍與畫面拼接。</p>
          )}
        </section>
      </main>
    </div>
  );
}
