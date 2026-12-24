import { PointerEvent as ReactPointerEvent, useEffect, useMemo, useRef, useState } from "react";
import {
  JobRecord,
  ReviewCandidate,
  ReviewClip,
  ReviewEdit,
  ReviewMark,
  ReviewPayload,
  downloadUrl,
  fetchReview,
  fetchReviewCandidates,
  previewReview,
  renderReview,
  saveReviewMarks,
} from "./api";

type Props = {
  jobs: JobRecord[];
  selectedId?: string;
  onSelect: (job: JobRecord) => void;
  onRenderStart: (job: JobRecord) => void;
};

const SECTION_LABELS: Record<string, string> = {
  intro: "前奏",
  verse: "主歌",
  chorus: "副歌",
  bridge: "橋段",
  inst: "間奏",
  outro: "尾奏",
};

const MARK_OPTIONS: { id: ReviewMark; label: string }[] = [
  { id: "keep", label: "保留" },
  { id: "replace", label: "換鏡" },
  { id: "timing", label: "切點" },
  { id: "lyric", label: "歌詞" },
  { id: "note", label: "註解" },
];

function sectionLabel(label?: string): string {
  return SECTION_LABELS[label || ""] || "段落";
}

function clipIndex(clip: ReviewClip, fallback: number): number {
  return Number(clip.index ?? fallback);
}

function nearestAnchor(anchors: number[], stamp: number): number {
  if (!anchors.length) return stamp;
  return anchors.reduce((best, item) => (Math.abs(item - stamp) < Math.abs(best - stamp) ? item : best), anchors[0]);
}

function collectEdits(original: ReviewClip[], current: ReviewClip[]): ReviewEdit[] {
  const edits: ReviewEdit[] = [];
  current.forEach((clip, index) => {
    const base = original[index];
    if (!base) return;
    const item: ReviewEdit = { index };
    let changed = false;
    if (Number(clip.timeline_end) !== Number(base.timeline_end)) {
      item.timeline_end = Number(clip.timeline_end);
      changed = true;
    }
    if (clip.video_id !== base.video_id || Number(clip.scene_id) !== Number(base.scene_id)) {
      item.video_id = clip.video_id;
      item.scene_id = clip.scene_id;
      changed = true;
    }
    if (changed) edits.push(item);
  });
  return edits;
}

function marksPayload(clips: ReviewClip[]) {
  return clips.map((clip, index) => ({
    index: clipIndex(clip, index),
    marks: (clip.marks || []) as ReviewMark[],
    comment: clip.comment || "",
    locked: Boolean(clip.locked),
  }));
}

export default function ReviewPage({ jobs, selectedId, onSelect, onRenderStart }: Props) {
  const finished = jobs.filter((item) => item.status === "succeeded");
  const selected = finished.find((item) => item.id === selectedId) || finished[0] || null;
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const trackRef = useRef<HTMLDivElement | null>(null);
  const [review, setReview] = useState<ReviewPayload | null>(null);
  const [clips, setClips] = useState<ReviewClip[]>([]);
  const [originalClips, setOriginalClips] = useState<ReviewClip[]>([]);
  const [savedMarks, setSavedMarks] = useState("");
  const [selectedClip, setSelectedClip] = useState(0);
  const [playhead, setPlayhead] = useState(0);
  const [error, setError] = useState("");
  const [status, setStatus] = useState("");
  const [loading, setLoading] = useState(false);
  const [candidates, setCandidates] = useState<ReviewCandidate[]>([]);
  const [dragIndex, setDragIndex] = useState<number | null>(null);

  const duration = Number(review?.duration || selected?.result?.duration || 0);
  const previewUrl = selected ? `${downloadUrl(selected.id)}?job=${selected.id}` : "";
  const lyrics = review?.lyrics || [];
  const anchors = useMemo(
    () => [...(review?.beat_times || []), ...(review?.onset_times || [])].sort((a, b) => a - b),
    [review],
  );
  const marksDirty = JSON.stringify(marksPayload(clips)) !== savedMarks;
  const planDirty = collectEdits(originalClips, clips).length > 0;
  const dirty = marksDirty || planDirty;
  const current = clips[selectedClip] || null;

  useEffect(() => {
    if (!selected) {
      setReview(null);
      setClips([]);
      setOriginalClips([]);
      return;
    }
    let cancelled = false;
    setLoading(true);
    fetchReview(selected.id)
      .then((payload) => {
        if (cancelled) return;
        const nextClips = payload.clips || [];
        setReview(payload);
        setClips(nextClips);
        setOriginalClips(nextClips);
        setSavedMarks(JSON.stringify(marksPayload(nextClips)));
        setSelectedClip(0);
        setPlayhead(0);
        setError("");
        setStatus("");
      })
      .catch((err) => {
        if (!cancelled) {
          setReview(null);
          setClips([]);
          setError(err instanceof Error ? err.message : "讀取審核資料失敗");
        }
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [selected?.id]);

  useEffect(() => {
    const onLeave = (event: BeforeUnloadEvent) => {
      if (!dirty) return;
      event.preventDefault();
      event.returnValue = "";
    };
    window.addEventListener("beforeunload", onLeave);
    return () => window.removeEventListener("beforeunload", onLeave);
  }, [dirty]);

  useEffect(() => {
    if (!selected || current == null) {
      setCandidates([]);
      return;
    }
    let cancelled = false;
    fetchReviewCandidates(selected.id, selectedClip)
      .then((payload) => {
        if (!cancelled) setCandidates(payload.candidates || []);
      })
      .catch(() => {
        if (!cancelled) setCandidates([]);
      });
    return () => {
      cancelled = true;
    };
  }, [selected?.id, selectedClip, current?.timeline_end, current?.video_id, current?.scene_id]);

  function confirmLeave(): boolean {
    if (!dirty) return true;
    return window.confirm("審核頁還有未保存的修改，確定離開？");
  }

  function seekTo(stamp: number) {
    const next = Math.max(0, Math.min(duration || stamp, stamp));
    setPlayhead(next);
    if (videoRef.current) videoRef.current.currentTime = next;
  }

  function selectClip(index: number) {
    setSelectedClip(index);
    const clip = clips[index];
    if (clip) seekTo(Number(clip.timeline_start || 0));
  }

  function updateClip(index: number, patch: Partial<ReviewClip>) {
    setClips((items) => items.map((clip, clipIndexValue) => (clipIndexValue === index ? { ...clip, ...patch } : clip)));
  }

  function timelineTime(clientX: number): number {
    const track = trackRef.current;
    if (!track || !duration) return 0;
    const rect = track.getBoundingClientRect();
    const ratio = Math.max(0, Math.min(1, (clientX - rect.left + track.scrollLeft) / Math.max(track.scrollWidth, 1)));
    return ratio * duration;
  }

  function onTrackPointer(event: ReactPointerEvent<HTMLDivElement>) {
    if (dragIndex != null) return;
    seekTo(timelineTime(event.clientX));
  }

  function onHandleDown(event: ReactPointerEvent<HTMLElement>, index: number) {
    event.preventDefault();
    event.stopPropagation();
    if (index >= clips.length - 1 || clips[index]?.locked) return;
    setDragIndex(index);
    event.currentTarget.setPointerCapture(event.pointerId);
  }

  function onHandleMove(event: ReactPointerEvent<HTMLElement>) {
    if (dragIndex == null) return;
    const clip = clips[dragIndex];
    const next = clips[dragIndex + 1];
    if (!clip || !next) return;
    const raw = timelineTime(event.clientX);
    const snapped = nearestAnchor(anchors, raw);
    const start = Number(clip.timeline_start || 0);
    const nextEnd = Number(next.timeline_end || start);
    if (snapped < start + 0.8 || snapped > nextEnd - 0.8) return;
    setClips((items) =>
      items.map((item, index) => {
        if (index === dragIndex) {
          return { ...item, timeline_end: snapped, source_duration: snapped - start };
        }
        if (index === dragIndex + 1) {
          return {
            ...item,
            timeline_start: snapped,
            source_duration: Number(item.timeline_end || snapped) - snapped,
          };
        }
        return item;
      }),
    );
  }

  async function onHandleUp() {
    if (dragIndex == null || !selected) {
      setDragIndex(null);
      return;
    }
    setDragIndex(null);
    await previewCurrent(collectEdits(originalClips, clips));
  }

  async function previewCurrent(edits: ReviewEdit[]) {
    if (!selected) return;
    try {
      const payload = await previewReview(selected.id, edits);
      setClips((items) =>
        (payload.clips || []).map((clip, index) => ({
          ...clip,
          hold_beats:
            review?.beat_interval && clip.timeline_end != null && clip.timeline_start != null
              ? Number(((Number(clip.timeline_end) - Number(clip.timeline_start)) / review.beat_interval).toFixed(2))
              : items[index]?.hold_beats,
          marks: items[index]?.marks || [],
          comment: items[index]?.comment || "",
          locked: Boolean(items[index]?.locked),
        })),
      );
      setError("");
      setStatus("剪輯表已通過驗證，尚未重渲染。");
    } catch (err) {
      setError(err instanceof Error ? err.message : "剪輯表驗證失敗");
      setClips(originalClips.map((clip, index) => ({ ...clip, marks: clips[index]?.marks, comment: clips[index]?.comment, locked: clips[index]?.locked })));
    }
  }

  async function onSaveMarks() {
    if (!selected) return;
    try {
      const payload = await saveReviewMarks(selected.id, marksPayload(clips));
      const nextClips = (payload.clips || []).map((clip, index) => ({
        ...clips[index],
        ...clip,
      }));
      setReview(payload);
      setClips(nextClips);
      setOriginalClips((items) =>
        items.map((clip, index) => ({
          ...clip,
          marks: nextClips[index]?.marks,
          comment: nextClips[index]?.comment,
          locked: nextClips[index]?.locked,
        })),
      );
      setSavedMarks(JSON.stringify(marksPayload(nextClips)));
      setStatus("標記與註解已保存。");
      setError("");
    } catch (err) {
      setError(err instanceof Error ? err.message : "保存標記失敗");
    }
  }

  async function onPreview() {
    await previewCurrent(collectEdits(originalClips, clips));
  }

  async function onRender() {
    if (!selected) return;
    if (marksDirty) {
      setError("請先保存標記與註解，再重渲染。");
      return;
    }
    try {
      const job = await renderReview(selected.id, collectEdits(originalClips, clips));
      onRenderStart(job);
    } catch (err) {
      setError(err instanceof Error ? err.message : "重渲染失敗");
    }
  }

  async function onReplace(candidate: ReviewCandidate) {
    if (!current || current.locked) return;
    const next = clips.map((clip, index) =>
      index === selectedClip
        ? { ...clip, video_id: candidate.video_id, scene_id: candidate.scene_id, caption: candidate.caption || clip.caption }
        : clip,
    );
    setClips(next);
    await previewCurrent(collectEdits(originalClips, next));
  }

  const trackWidth = Math.max(720, Math.round(duration * 14));

  return (
    <section data-testid="review-page" data-review-dirty={dirty ? "1" : "0"}>
      <h2 className="page-title">人工審核</h2>
      <p className="placeholder">看成片、拍點與來源鏡頭。切點會吸回最近拍點，標記保存後可供後續調整讀取。</p>
      <div className="review-editor">
        <aside className="panel">
          <h3>已完成成片</h3>
          {finished.length ? (
            <div className="history">
              {finished.map((item) => (
                <button
                  key={item.id}
                  type="button"
                  className={item.id === selected?.id ? "history-item style-chip active" : "history-item"}
                  onClick={() => {
                    if (item.id !== selected?.id && !confirmLeave()) return;
                    onSelect(item);
                  }}
                >
                  <span>{item.id.slice(0, 8)}</span>
                  <span>{item.result?.clip_count ?? 0} 段</span>
                </button>
              ))}
            </div>
          ) : (
            <p className="placeholder">還沒有可審核的成片。</p>
          )}
          {selected ? (
            <p className="meta">
              {selected.id.slice(0, 8)}
              {review?.bpm ? ` · BPM ${review.bpm}` : ""}
              {duration ? ` · ${duration.toFixed(1)} 秒` : ""}
              {review?.unused_scene_count != null ? ` · 未用 ${review.unused_scene_count}` : ""}
            </p>
          ) : null}
        </aside>
        <div className="panel review-main">
          {selected ? (
            <>
              <video
                ref={videoRef}
                src={previewUrl}
                controls
                onTimeUpdate={(event) => setPlayhead(event.currentTarget.currentTime)}
              />
              {clips.length ? (
                <div
                  className="review-timeline"
                  data-testid="review-timeline"
                  ref={trackRef}
                  onPointerDown={onTrackPointer}
                >
                  <div className="review-track-inner" style={{ width: `${trackWidth}px` }}>
                    <div className="review-playhead" style={{ left: duration ? `${(playhead / duration) * 100}%` : "0%" }} />
                    <div className="review-track" aria-label="歌曲段落">
                      {(review?.sections || []).map((section, index) => {
                        const start = Number(section.start || 0);
                        const end = Number(section.end || start);
                        return (
                          <span
                            key={`${section.label}-${index}`}
                            className={`review-section ${section.label || ""}`}
                            style={{
                              left: duration ? `${(start / duration) * 100}%` : "0%",
                              width: duration ? `${Math.max(((end - start) / duration) * 100, 1)}%` : "8%",
                            }}
                          >
                            {sectionLabel(section.label)}
                          </span>
                        );
                      })}
                    </div>
                    <div className="review-track beats" aria-label="拍點">
                      {(review?.beat_times || []).map((beat) => (
                        <i
                          key={beat}
                          className="review-beat"
                          style={{ left: duration ? `${(beat / duration) * 100}%` : "0%" }}
                        />
                      ))}
                    </div>
                    <div className="review-track clips" aria-label="畫面片段">
                      {clips.map((clip, index) => {
                        const start = Number(clip.timeline_start || 0);
                        const end = Number(clip.timeline_end || start);
                        return (
                          <button
                            key={`${clipIndex(clip, index)}-${start}`}
                            type="button"
                            data-testid={`review-clip-${index}`}
                            className={[
                              "review-clip",
                              clip.section || "",
                              index === selectedClip ? "active" : "",
                              clip.locked ? "locked" : "",
                            ]
                              .filter(Boolean)
                              .join(" ")}
                            style={{
                              left: duration ? `${(start / duration) * 100}%` : "0%",
                              width: duration ? `${Math.max(((end - start) / duration) * 100, 0.8)}%` : "8%",
                            }}
                            onClick={(event) => {
                              event.stopPropagation();
                              selectClip(index);
                            }}
                          >
                            {index + 1}
                            {index < clips.length - 1 ? (
                              <span
                                className="review-handle"
                                onPointerDown={(event) => onHandleDown(event, index)}
                                onPointerMove={onHandleMove}
                                onPointerUp={onHandleUp}
                              />
                            ) : null}
                          </button>
                        );
                      })}
                    </div>
                    <div className="review-track lyrics" aria-label="歌詞">
                      {lyrics.map((line, index) => {
                        const start = Number(line.start || 0);
                        const end = Number(line.end || start);
                        return (
                          <span
                            key={`${line.text}-${index}`}
                            className="review-lyric"
                            style={{
                              left: duration ? `${(start / duration) * 100}%` : "0%",
                              width: duration ? `${Math.max(((end - start) / duration) * 100, 1.2)}%` : "8%",
                            }}
                            title={line.text || ""}
                          >
                            {line.text || ""}
                          </span>
                        );
                      })}
                    </div>
                  </div>
                </div>
              ) : null}
              {error ? <p className="error">{error}</p> : null}
              {status ? <p className="meta">{status}</p> : null}
              {loading ? <p className="placeholder">讀取剪輯表中…</p> : null}
              {clips.length ? (
                <div className="clip-table-wrap">
                  <table className="clip-table">
                    <thead>
                      <tr>
                        <th>片段</th>
                        <th>時間</th>
                        <th>拍數</th>
                        <th>段落</th>
                        <th>來源</th>
                        <th>歌詞</th>
                      </tr>
                    </thead>
                    <tbody>
                      {clips.map((clip, index) => (
                        <tr
                          key={`${clipIndex(clip, index)}`}
                          className={index === selectedClip ? "active" : ""}
                          onClick={() => selectClip(index)}
                        >
                          <td>{index + 1}</td>
                          <td>
                            {Number(clip.timeline_start || 0).toFixed(1)}–{Number(clip.timeline_end || 0).toFixed(1)}
                          </td>
                          <td>{clip.hold_beats ?? "-"}</td>
                          <td>{sectionLabel(clip.section)}</td>
                          <td>
                            {clip.video_id || "-"}/{clip.scene_id ?? "-"}
                            {clip.caption ? ` · ${clip.caption}` : ""}
                          </td>
                          <td>{clip.lyric || ""}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              ) : (
                <p className="placeholder">這份工作還沒有可顯示的剪輯表。</p>
              )}
            </>
          ) : (
            <p className="placeholder">完成一支成片後，就可以在這裡審核。</p>
          )}
        </div>
        <aside className="panel review-inspector" data-testid="review-inspector">
          <h3>片段屬性</h3>
          {current ? (
            <>
              <p className="meta">
                第 {selectedClip + 1} 段 · {Number(current.timeline_start || 0).toFixed(2)}–
                {Number(current.timeline_end || 0).toFixed(2)} 秒
                {current.hold_beats != null ? ` · ${current.hold_beats} 拍` : ""}
              </p>
              <p className="meta">
                {current.video_id}/{current.scene_id} · 來源 {Number(current.source_start || 0).toFixed(2)} 秒
                {current.transition ? ` · ${current.transition}` : ""}
              </p>
              <p className="placeholder">{current.caption || "沒有鏡頭描述"}</p>
              <p className="meta">{current.lyric || "這段沒有歌詞"}</p>
              <div className="review-marks">
                {MARK_OPTIONS.map((item) => {
                  const active = (current.marks || []).includes(item.id);
                  return (
                    <button
                      key={item.id}
                      type="button"
                      data-testid={`review-mark-${item.id}`}
                      className={active ? "style-chip active" : "style-chip"}
                      onClick={() => {
                        const marks = new Set(current.marks || []);
                        if (marks.has(item.id)) marks.delete(item.id);
                        else marks.add(item.id);
                        updateClip(selectedClip, { marks: Array.from(marks) as ReviewMark[] });
                      }}
                    >
                      {item.label}
                    </button>
                  );
                })}
              </div>
              <label className="review-field">
                註解
                <textarea
                  data-testid="review-comment"
                  maxLength={200}
                  value={current.comment || ""}
                  onChange={(event) => updateClip(selectedClip, { comment: event.target.value })}
                />
              </label>
              <label className="toggle">
                <input
                  data-testid="review-lock"
                  type="checkbox"
                  checked={Boolean(current.locked)}
                  onChange={(event) => updateClip(selectedClip, { locked: event.target.checked })}
                />
                鎖定這段，後續自動調整不要改
              </label>
              {selectedClip < clips.length - 1 ? (
                <label className="review-field">
                  結束時間
                  <input
                    data-testid="review-end"
                    type="number"
                    step="0.01"
                    value={Number(current.timeline_end || 0)}
                    disabled={Boolean(current.locked)}
                    onChange={(event) => {
                      const snapped = nearestAnchor(anchors, Number(event.target.value));
                      const start = Number(current.timeline_start || 0);
                      const nextEnd = Number(clips[selectedClip + 1]?.timeline_end || snapped);
                      if (snapped < start + 0.8 || snapped > nextEnd - 0.8) return;
                      setClips((items) =>
                        items.map((item, index) => {
                          if (index === selectedClip) {
                            return { ...item, timeline_end: snapped, source_duration: snapped - start };
                          }
                          if (index === selectedClip + 1) {
                            return {
                              ...item,
                              timeline_start: snapped,
                              source_duration: Number(item.timeline_end || snapped) - snapped,
                            };
                          }
                          return item;
                        }),
                      );
                    }}
                    onBlur={() => previewCurrent(collectEdits(originalClips, clips))}
                  />
                </label>
              ) : (
                <p className="placeholder">最後一段對齊歌曲結尾，不能單獨改長度。</p>
              )}
              <div className="review-actions">
                <button type="button" data-testid="review-save-marks" onClick={onSaveMarks}>
                  保存標記
                </button>
                <button type="button" data-testid="review-preview" onClick={onPreview}>
                  預覽驗證
                </button>
                <button type="button" data-testid="review-render" onClick={onRender}>
                  重渲染
                </button>
              </div>
              <h3>可換鏡頭</h3>
              {current.locked ? (
                <p className="placeholder">這段已鎖定，先解除鎖定才能換鏡。</p>
              ) : candidates.length ? (
                <div className="review-candidates">
                  {candidates.map((item) => (
                    <button
                      key={`${item.video_id}-${item.scene_id}`}
                      type="button"
                      className="history-item"
                      onClick={() => onReplace(item)}
                    >
                      <span>
                        {item.video_id}/{item.scene_id}
                      </span>
                      <span>{item.duration.toFixed(1)}s</span>
                    </button>
                  ))}
                </div>
              ) : (
                <p className="placeholder">沒有長度足夠、且尚未使用的來源鏡頭。</p>
              )}
            </>
          ) : (
            <p className="placeholder">選一段畫面後，就可以改標記、切點或來源。</p>
          )}
        </aside>
      </div>
    </section>
  );
}
