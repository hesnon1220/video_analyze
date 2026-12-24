import { useEffect, useMemo, useState } from "react";
import { AnalysisPayload, JobRecord, downloadUrl, fetchAnalysis } from "./api";

type Props = {
  jobs: JobRecord[];
  selectedId?: string;
  onSelect: (job: JobRecord) => void;
};

const SECTION_LABELS: Record<string, string> = {
  intro: "前奏",
  verse: "主歌",
  chorus: "副歌",
  bridge: "橋段",
  inst: "間奏",
  outro: "尾奏",
};

function sectionLabel(label?: string): string {
  return SECTION_LABELS[label || ""] || "段落";
}

export default function ReviewPage({ jobs, selectedId, onSelect }: Props) {
  const finished = jobs.filter((item) => item.status === "succeeded");
  const selected = finished.find((item) => item.id === selectedId) || finished[0] || null;
  const [analysis, setAnalysis] = useState<AnalysisPayload | null>(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    if (!selected) {
      setAnalysis(null);
      return;
    }
    let cancelled = false;
    setLoading(true);
    fetchAnalysis(selected.id)
      .then((payload) => {
        if (!cancelled) {
          setAnalysis(payload);
          setError("");
        }
      })
      .catch((err) => {
        if (!cancelled) {
          setAnalysis(null);
          setError(err instanceof Error ? err.message : "讀取分析結果失敗");
        }
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [selected?.id]);

  const duration = analysis?.duration || selected?.result?.duration || 0;
  const previewUrl = selected ? downloadUrl(selected.id) : "";
  const clips = analysis?.clips || [];
  const lyrics = analysis?.lyrics || [];

  const currentClip = useMemo(() => clips[0] || null, [clips]);

  return (
    <section data-testid="review-page">
      <h2 className="page-title">人工審核</h2>
      <p className="placeholder">
        先看成片時間軸、來源鏡頭與歌詞。切點調整、標記與註解會在下一階段開放，開發說明見文件。
      </p>
      <div className="review-layout">
        <aside className="panel">
          <h3>已完成成片</h3>
          {finished.length ? (
            <div className="history">
              {finished.map((item) => (
                <button
                  key={item.id}
                  type="button"
                  className={item.id === selected?.id ? "history-item style-chip active" : "history-item"}
                  onClick={() => onSelect(item)}
                >
                  <span>{item.id.slice(0, 8)}</span>
                  <span>{item.result?.clip_count ?? 0} 段</span>
                </button>
              ))}
            </div>
          ) : (
            <p className="placeholder">還沒有可審核的成片。</p>
          )}
        </aside>
        <div className="panel">
          {selected ? (
            <>
              <p className="meta">
                {selected.id.slice(0, 8)}
                {selected.result?.bpm ? ` · BPM ${selected.result.bpm}` : ""}
                {selected.result?.style ? ` · ${selected.result.style}` : ""}
                {duration ? ` · ${duration.toFixed(1)} 秒` : ""}
              </p>
              <video src={previewUrl} controls />
              {analysis?.sections?.length ? (
                <div className="section-row" aria-label="歌曲段落">
                  {analysis.sections.map((section, index) => (
                    <span key={`${section.label ?? "section"}-${index}`} className={`section-chip ${section.label || ""}`}>
                      {sectionLabel(section.label)} {Number(section.start || 0).toFixed(1)}s
                    </span>
                  ))}
                </div>
              ) : null}
              {clips.length ? (
                <div className="timeline" aria-label="剪輯時間軸">
                  {clips.map((clip, index) => {
                    const start = Number(clip.timeline_start || 0);
                    const end = Number(clip.timeline_end || start);
                    const width = duration ? Math.max(((end - start) / duration) * 100, 2) : 8;
                    return (
                      <span
                        key={`${clip.index ?? index}-${start}`}
                        className={clip.section || ""}
                        style={{ width: `${width}%` }}
                        title={`${start.toFixed(1)}s - ${end.toFixed(1)}s`}
                      />
                    );
                  })}
                </div>
              ) : null}
              {error ? <p className="error">{error}</p> : null}
              {loading ? <p className="placeholder">讀取剪輯表中…</p> : null}
              {clips.length ? (
                <div className="clip-table-wrap">
                <table className="clip-table">
                  <thead>
                    <tr>
                      <th>片段</th>
                      <th>時間</th>
                      <th>段落</th>
                      <th>來源</th>
                      <th>歌詞</th>
                    </tr>
                  </thead>
                  <tbody>
                    {clips.map((clip, index) => (
                      <tr key={`${clip.index ?? index}`}>
                        <td>{(clip.index ?? index) + 1}</td>
                        <td>
                          {Number(clip.timeline_start || 0).toFixed(1)}–{Number(clip.timeline_end || 0).toFixed(1)}
                        </td>
                        <td>{sectionLabel(clip.section)}</td>
                        <td>
                          {clip.video_id || "-"}
                          {clip.caption ? ` · ${clip.caption}` : ""}
                        </td>
                        <td>{clip.lyric || ""}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
                </div>
              ) : (
                <p className="placeholder">{currentClip ? "" : "這份工作還沒有可顯示的剪輯表。"}</p>
              )}
              {lyrics.length ? (
                <p className="meta">歌詞 {lyrics.length} 句，已對到時間軸。</p>
              ) : null}
            </>
          ) : (
            <p className="placeholder">完成一支成片後，就可以在這裡審核。</p>
          )}
        </div>
      </div>
    </section>
  );
}
