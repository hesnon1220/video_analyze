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
  replanReview,
  saveReviewBeats,
  saveReviewLyrics,
  saveReviewMarks,
  saveReviewScenes,
  saveReviewSections,
} from "./api";

type ReviewSection = { start: number; end: number; label: string };
type ReviewLyric = { start: number; end: number; text: string };
type PendingDrag =
  | { kind: "beat"; from: number }
  | { kind: "section"; index: number }
  | { kind: "clip"; index: number }
  | { kind: "lyric"; index: number; edge: "start" | "end" };
type DragSession = {
  pointerId: number;
  pending: PendingDrag;
  armed: boolean;
  timer: number;
  startX: number;
  startY: number;
};

const LONG_PRESS_MS = 350;
const LONG_PRESS_SLOP = 8;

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

const TRANSITIONS = [
  { id: "cut", label: "硬切" },
  { id: "fade", label: "淡化" },
  { id: "flash", label: "閃白" },
  { id: "dissolve", label: "交叉淡化" },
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

function clipReviewed(clip: ReviewClip): boolean {
  return Boolean((clip.marks || []).length || clip.comment || clip.locked);
}

function sourceEnd(clip: ReviewClip): number {
  return Number((Number(clip.source_start || 0) + Number(clip.source_duration || 0)).toFixed(3));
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
    if (Number(clip.source_start) !== Number(base.source_start) || Number(clip.source_duration) !== Number(base.source_duration)) {
      item.source_start = Number(clip.source_start);
      item.source_duration = Number(clip.source_duration);
      changed = true;
    }
    if ((clip.transition || "cut") !== (base.transition || "cut")) {
      item.transition = clip.transition || "cut";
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

function uniqueTimes(values: number[]): number[] {
  return Array.from(new Set(values.map((item) => Number(item.toFixed(3))))).sort((a, b) => a - b);
}

function normalizeSections(items: { start?: number; end?: number; label?: string }[] | undefined, duration: number): ReviewSection[] {
  const source = (items || []).map((item) => ({
    start: Number(item.start || 0),
    end: Number(item.end || item.start || 0),
    label: item.label || "verse",
  }));
  if (!source.length && duration) return [{ start: 0, end: duration, label: "verse" }];
  return source;
}

function sectionAt(sections: ReviewSection[], stamp: number): ReviewSection | null {
  if (!sections.length) return null;
  return sections.find((item) => stamp >= item.start && stamp < item.end) || sections[sections.length - 1];
}

function transitionLabel(value?: string): string {
  return TRANSITIONS.find((item) => item.id === (value || "cut"))?.label || "硬切";
}

function normalizeLyrics(items: { start?: number; end?: number; text?: string }[] | undefined): ReviewLyric[] {
  return (items || [])
    .map((item) => ({
      start: Number(item.start || 0),
      end: Number(item.end || item.start || 0),
      text: item.text || "",
    }))
    .sort((a, b) => a.start - b.start || a.end - b.end);
}

function lyricCaption(text: string, widthPx: number): string {
  if (!text) return "";
  if (widthPx < 16) return "...";
  return text;
}

export default function ReviewPage({ jobs, selectedId, onSelect, onRenderStart }: Props) {
  const finished = jobs.filter((item) => item.status === "succeeded");
  const selected = finished.find((item) => item.id === selectedId) || finished[0] || null;
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const trackRef = useRef<HTMLDivElement | null>(null);
  const timelineShellRef = useRef<HTMLDivElement | null>(null);
  const beatDragRef = useRef<number | null>(null);
  const dragSessionRef = useRef<DragSession | null>(null);
  const clipsRef = useRef<ReviewClip[]>([]);
  const originalClipsRef = useRef<ReviewClip[]>([]);
  const selectedJobRef = useRef<JobRecord | null>(null);
  const beatsStateRef = useRef<number[]>([]);
  const selectedBeatRef = useRef<number | null>(null);
  const applyHoldRef = useRef<(pending: PendingDrag, clientX: number) => void>(() => undefined);
  const finishHoldRef = useRef<(pending: PendingDrag) => void>(() => undefined);
  const [review, setReview] = useState<ReviewPayload | null>(null);
  const [clips, setClips] = useState<ReviewClip[]>([]);
  const [originalClips, setOriginalClips] = useState<ReviewClip[]>([]);
  const [savedMarks, setSavedMarks] = useState("");
  const [beats, setBeats] = useState<number[]>([]);
  const [savedBeats, setSavedBeats] = useState("");
  const [sections, setSections] = useState<ReviewSection[]>([]);
  const [savedSections, setSavedSections] = useState("");
  const [lyrics, setLyrics] = useState<ReviewLyric[]>([]);
  const [savedLyrics, setSavedLyrics] = useState("");
  const [beatEdit, setBeatEdit] = useState(false);
  const [selectedClip, setSelectedClip] = useState(0);
  const [selectedSection, setSelectedSection] = useState(0);
  const [selectedLyric, setSelectedLyric] = useState<number | null>(null);
  const [selectedBeat, setSelectedBeat] = useState<number | null>(null);
  const [lyricDrag, setLyricDrag] = useState<{ index: number; edge: "start" | "end" } | null>(null);
  const [beatDrag, setBeatDrag] = useState<number | null>(null);
  const [playhead, setPlayhead] = useState(0);
  const [error, setError] = useState("");
  const [status, setStatus] = useState("");
  const [loading, setLoading] = useState(false);
  const [candidates, setCandidates] = useState<ReviewCandidate[]>([]);
  const [dragIndex, setDragIndex] = useState<number | null>(null);
  const [sectionDrag, setSectionDrag] = useState<number | null>(null);
  const [zoom, setZoom] = useState(14);
  const [openTransition, setOpenTransition] = useState<number | null>(null);

  const duration = Number(review?.duration || selected?.result?.duration || 0);
  const previewUrl = selected ? `${downloadUrl(selected.id)}?job=${selected.id}` : "";
  const beatTimes = uniqueTimes(beats);
  const anchors = useMemo(
    () => [...beatTimes, ...(review?.onset_times || [])].sort((a, b) => a - b),
    [beatTimes, review],
  );
  clipsRef.current = clips;
  originalClipsRef.current = originalClips;
  selectedJobRef.current = selected;
  beatsStateRef.current = beats;
  selectedBeatRef.current = selectedBeat;
  const marksDirty = JSON.stringify(marksPayload(clips)) !== savedMarks;
  const planDirty = collectEdits(originalClips, clips).length > 0;
  const beatsDirty = JSON.stringify(uniqueTimes(beats)) !== savedBeats;
  const sectionsDirty = JSON.stringify(sections) !== savedSections;
  const lyricsDirty = JSON.stringify(lyrics) !== savedLyrics;
  const dirty = marksDirty || planDirty || beatsDirty || sectionsDirty || lyricsDirty;
  const current = clips[selectedClip] || null;
  const currentSection = sections[selectedSection] || null;
  const currentLyric = selectedLyric != null ? lyrics[selectedLyric] || null : null;

  function applyPayload(payload: ReviewPayload) {
    const nextClips = payload.clips || [];
    const nextBeats = uniqueTimes(payload.beat_times || []);
    const nextSections = normalizeSections(payload.sections, Number(payload.duration || 0));
    const nextLyrics = normalizeLyrics(payload.lyrics);
    setReview(payload);
    setClips(nextClips);
    setOriginalClips(nextClips);
    setSavedMarks(JSON.stringify(marksPayload(nextClips)));
    setBeats(nextBeats);
    setSavedBeats(JSON.stringify(nextBeats));
    setSections(nextSections);
    setSavedSections(JSON.stringify(nextSections));
    setLyrics(nextLyrics);
    setSavedLyrics(JSON.stringify(nextLyrics));
    setOpenTransition(null);
  }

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
        applyPayload(payload);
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
    if (!beatEdit) return;
    const onKey = (event: KeyboardEvent) => {
      const target = event.target as HTMLElement | null;
      const tag = target?.tagName || "";
      const typing = tag === "TEXTAREA" || tag === "SELECT" || (tag === "INPUT" && (target as HTMLInputElement).type !== "checkbox");
      if (typing) return;
      if (event.code === "Space") {
        event.preventDefault();
        event.stopPropagation();
        const stamp = Number((videoRef.current?.currentTime ?? playhead).toFixed(3));
        if (stamp <= 0.04 || (duration && stamp >= duration - 0.04)) return;
        setBeats((items) => uniqueTimes([...items, stamp]));
        setSelectedBeat(stamp);
        return;
      }
      if (selectedBeatRef.current == null) return;
      if (event.code !== "ArrowLeft" && event.code !== "ArrowRight") return;
      event.preventDefault();
      event.stopPropagation();
      const step = event.shiftKey ? 0.05 : 0.01;
      moveBeat(selectedBeatRef.current, selectedBeatRef.current + (event.code === "ArrowRight" ? step : -step));
    };
    window.addEventListener("keydown", onKey, true);
    return () => window.removeEventListener("keydown", onKey, true);
  }, [beatEdit, duration, playhead, selectedBeat]);

  useEffect(() => {
    const onMove = (event: PointerEvent) => {
      const session = dragSessionRef.current;
      if (!session || event.pointerId !== session.pointerId) return;
      if (!session.armed) {
        if (Math.hypot(event.clientX - session.startX, event.clientY - session.startY) > LONG_PRESS_SLOP) {
          window.clearTimeout(session.timer);
          dragSessionRef.current = null;
        }
        return;
      }
      event.preventDefault();
      applyHoldRef.current(session.pending, event.clientX);
    };
    const onUp = (event: PointerEvent) => {
      const session = dragSessionRef.current;
      if (!session || event.pointerId !== session.pointerId) return;
      window.clearTimeout(session.timer);
      const armed = session.armed;
      const pending = session.pending;
      dragSessionRef.current = null;
      if (armed) finishHoldRef.current(pending);
    };
    window.addEventListener("pointermove", onMove, { passive: false });
    window.addEventListener("pointerup", onUp);
    window.addEventListener("pointercancel", onUp);
    return () => {
      const session = dragSessionRef.current;
      if (session) window.clearTimeout(session.timer);
      window.removeEventListener("pointermove", onMove);
      window.removeEventListener("pointerup", onUp);
      window.removeEventListener("pointercancel", onUp);
    };
  }, []);

  useEffect(() => {
    const node = timelineShellRef.current;
    if (!node) return;
    const onWheel = (event: WheelEvent) => {
      if (Math.abs(event.deltaY) < Math.abs(event.deltaX)) return;
      event.preventDefault();
      const step = event.deltaY < 0 ? 2 : -2;
      setZoom((value) => Math.max(6, Math.min(80, value + step)));
    };
    node.addEventListener("wheel", onWheel, { passive: false });
    return () => node.removeEventListener("wheel", onWheel);
  }, [clips.length, selected?.id]);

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
    const total = Number(review?.duration || selected?.result?.duration || 0);
    if (!track || !total) return 0;
    const rect = track.getBoundingClientRect();
    const ratio = Math.max(0, Math.min(1, (clientX - rect.left + track.scrollLeft) / Math.max(track.scrollWidth, 1)));
    return ratio * total;
  }

  function onTrackPointer(event: ReactPointerEvent<HTMLDivElement>) {
    if (dragSessionRef.current || dragIndex != null || sectionDrag != null || lyricDrag != null || beatDrag != null) return;
    setOpenTransition(null);
    seekTo(timelineTime(event.clientX));
  }

  function cancelHold() {
    const session = dragSessionRef.current;
    if (!session) return;
    window.clearTimeout(session.timer);
    dragSessionRef.current = null;
  }

  function beginHold(event: ReactPointerEvent<HTMLElement>, pending: PendingDrag) {
    if (event.button !== 0) return;
    event.preventDefault();
    event.stopPropagation();
    cancelHold();
    const timer = window.setTimeout(() => {
      const session = dragSessionRef.current;
      if (!session || session.armed) return;
      session.armed = true;
      if (pending.kind === "beat") {
        beatDragRef.current = pending.from;
        setBeatDrag(pending.from);
      } else if (pending.kind === "section") {
        setSectionDrag(pending.index);
      } else if (pending.kind === "clip") {
        setDragIndex(pending.index);
      } else {
        setLyricDrag({ index: pending.index, edge: pending.edge });
      }
    }, LONG_PRESS_MS);
    dragSessionRef.current = {
      pointerId: event.pointerId,
      pending,
      armed: false,
      timer,
      startX: event.clientX,
      startY: event.clientY,
    };
  }

  function deleteBeat(stamp: number) {
    setBeats((items) => items.filter((item) => Math.abs(item - stamp) > 0.001));
    setSelectedBeat((currentStamp) => (currentStamp != null && Math.abs(currentStamp - stamp) < 0.001 ? null : currentStamp));
  }

  function moveBeat(from: number, to: number, sort = true) {
    const current = beatsStateRef.current;
    const stamp = current.some((item) => Math.abs(item - from) < 0.001) ? from : (selectedBeatRef.current ?? from);
    const others = uniqueTimes(current.filter((item) => Math.abs(item - stamp) > 0.001));
    const previous = [...others].reverse().find((item) => item < stamp - 0.001);
    const following = others.find((item) => item > stamp + 0.001);
    const min = Math.max(0.04, previous != null ? previous + 0.01 : 0.04);
    const max = Math.min((duration || to) - 0.04, following != null ? following - 0.01 : (duration || to) - 0.04);
    const low = Math.min(min, max);
    const high = Math.max(min, max);
    const next = Number(Math.max(low, Math.min(high, to)).toFixed(3));
    const moved = current.map((item) => (Math.abs(item - stamp) < 0.001 ? next : item));
    const stored = sort ? uniqueTimes(moved) : moved;
    beatsStateRef.current = stored;
    selectedBeatRef.current = next;
    setBeats(stored);
    setSelectedBeat(next);
    return next;
  }

  function moveSectionBoundary(index: number, stamp: number) {
    setSections((items) => {
      if (index <= 0 || index >= items.length) return items;
      const previous = items[index - 1];
      const currentSectionItem = items[index];
      const next = Math.max(previous.start + 0.4, Math.min(stamp, currentSectionItem.end - 0.4));
      return items.map((item, itemIndex) => {
        if (itemIndex === index - 1) return { ...item, end: Number(next.toFixed(3)) };
        if (itemIndex === index) return { ...item, start: Number(next.toFixed(3)) };
        return item;
      });
    });
  }

  function insertSection() {
    const stamp = Number(playhead.toFixed(3));
    const index = sections.findIndex((item) => stamp > item.start + 0.4 && stamp < item.end - 0.4);
    if (index < 0) {
      setError("播放頭太靠近段落邊界，請先移到區間中間再插入。");
      return;
    }
    const currentItem = sections[index];
    const next = [
      ...sections.slice(0, index),
      { ...currentItem, end: stamp },
      { start: stamp, end: currentItem.end, label: currentItem.label },
      ...sections.slice(index + 1),
    ];
    setSections(next);
    setSelectedSection(index + 1);
    setError("");
    setStatus("已插入新區間，可再改類型與範圍。");
  }

  function applyClipDrag(index: number, clientX: number) {
    const items = clipsRef.current;
    const clip = items[index];
    const next = items[index + 1];
    if (!clip || !next) return;
    const raw = timelineTime(clientX);
    const snapped = nearestAnchor(anchors, raw);
    const start = Number(clip.timeline_start || 0);
    const nextEnd = Number(next.timeline_end || start);
    const bounded = Math.max(start + 0.8, Math.min(nextEnd - 0.8, snapped));
    const moved = items.map((item, itemIndex) => {
      if (itemIndex === index) {
        return { ...item, timeline_end: bounded, source_duration: bounded - start };
      }
      if (itemIndex === index + 1) {
        return {
          ...item,
          timeline_start: bounded,
          source_duration: Number(item.timeline_end || bounded) - bounded,
        };
      }
      return item;
    });
    clipsRef.current = moved;
    setClips(moved);
  }

  applyHoldRef.current = (pending, clientX) => {
    if (pending.kind === "beat") {
      if (beatDragRef.current == null) return;
      const next = moveBeat(beatDragRef.current, timelineTime(clientX), false);
      beatDragRef.current = next;
      setBeatDrag(next);
      return;
    }
    if (pending.kind === "section") {
      moveSectionBoundary(pending.index, timelineTime(clientX));
      return;
    }
    if (pending.kind === "clip") {
      applyClipDrag(pending.index, clientX);
      return;
    }
    resizeLyric(pending.index, pending.edge, timelineTime(clientX));
  };

  finishHoldRef.current = (pending) => {
    if (pending.kind === "beat") {
      setBeats((items) => uniqueTimes(items));
      beatDragRef.current = null;
      setBeatDrag(null);
      return;
    }
    if (pending.kind === "section") {
      setSectionDrag(null);
      return;
    }
    if (pending.kind === "lyric") {
      setLyricDrag(null);
      return;
    }
    setDragIndex(null);
    if (selectedJobRef.current) {
      void previewCurrent(collectEdits(originalClipsRef.current, clipsRef.current));
    }
  };

  async function previewCurrent(edits: ReviewEdit[]) {
    if (!selected) return;
    try {
      const payload = await previewReview(selected.id, edits);
      setClips((items) =>
        (payload.clips || []).map((clip, index) => ({
          ...items[index],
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

  async function onSaveTrim() {
    if (!selected || !current) return;
    try {
      const payload = await saveReviewScenes(selected.id, [
        {
          index: selectedClip,
          source_start: Number(current.source_start || 0),
          source_end: sourceEnd(current),
        },
      ]);
      applyPayload({
        ...payload,
        clips: (payload.clips || []).map((clip, index) => ({
          ...clip,
          marks: clips[index]?.marks,
          comment: clips[index]?.comment,
          locked: clips[index]?.locked,
        })),
      });
      setStatus("來源頭尾已寫回，下一次編排會沿用這次裁切。");
      setError("");
    } catch (err) {
      setError(err instanceof Error ? err.message : "保存來源裁切失敗");
    }
  }

  async function onSaveBeats() {
    if (!selected) return;
    try {
      const payload = await saveReviewBeats(selected.id, uniqueTimes(beats));
      applyPayload(payload);
      setStatus("拍點已保存。");
      setError("");
    } catch (err) {
      setError(err instanceof Error ? err.message : "保存拍點失敗");
    }
  }

  function resizeLyric(index: number, edge: "start" | "end", stamp: number) {
    setLyrics((items) =>
      items.map((item, itemIndex) => {
        if (itemIndex !== index) return item;
        const previous = items[itemIndex - 1];
        const following = items[itemIndex + 1];
        if (edge === "start") {
          const min = previous ? Number(previous.end || previous.start || 0) : 0;
          const start = Math.max(min, Math.min(stamp, item.end - 0.2));
          return { ...item, start: Number(start.toFixed(3)) };
        }
        const max = following ? Number(following.start || duration || stamp) : duration || stamp;
        const end = Math.min(max, Math.max(stamp, item.start + 0.2));
        return { ...item, end: Number(end.toFixed(3)) };
      }),
    );
  }

  async function onSaveLyrics() {
    if (!selected) return;
    try {
      const payload = await saveReviewLyrics(selected.id, lyrics);
      applyPayload(payload);
      setStatus("歌詞範圍已保存。");
      setError("");
    } catch (err) {
      setError(err instanceof Error ? err.message : "保存歌詞失敗");
    }
  }

  async function onSaveSections() {
    if (!selected) return;
    try {
      const payload = await saveReviewSections(
        selected.id,
        sections.map((item) => ({
          start: Number(item.start),
          end: Number(item.end),
          label: item.label,
        })),
      );
      applyPayload(payload);
      setStatus("段落已保存，下一次編排會沿用這次範圍。");
      setError("");
    } catch (err) {
      setError(err instanceof Error ? err.message : "保存段落失敗");
    }
  }

  async function onPreview() {
    await previewCurrent(collectEdits(originalClips, clips));
  }

  async function onRender() {
    if (!selected) return;
    if (marksDirty || beatsDirty || sectionsDirty || lyricsDirty) {
      setError("請先保存標記、拍點、段落與歌詞，再重渲染。");
      return;
    }
    try {
      const job = await renderReview(selected.id, collectEdits(originalClips, clips));
      onRenderStart(job);
    } catch (err) {
      setError(err instanceof Error ? err.message : "重渲染失敗");
    }
  }

  async function onReplan() {
    if (!selected) return;
    if (dirty) {
      setError("請先保存標記、拍點、段落、歌詞與剪輯修改，再依新拍點重排。");
      return;
    }
    try {
      const job = await replanReview(selected.id);
      onRenderStart(job);
    } catch (err) {
      setError(err instanceof Error ? err.message : "重排失敗");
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

  function trimSource(field: "start" | "end", value: number) {
    if (!current) return;
    const originStart = Number(current.origin_scene_start ?? current.scene_start ?? 0);
    const originEnd = Number(current.origin_scene_end ?? current.scene_end ?? sourceEnd(current));
    let start = Number(current.source_start || 0);
    let end = sourceEnd(current);
    if (field === "start") start = value;
    else end = value;
    start = Math.max(originStart, Math.min(start, originEnd - 0.2));
    end = Math.min(originEnd, Math.max(end, start + 0.2));
    updateClip(selectedClip, { source_start: Number(start.toFixed(3)), source_duration: Number((end - start).toFixed(3)) });
  }

  const trackWidth = Math.max(720, Math.round(duration * zoom));
  const sourceMin = Number(current?.origin_scene_start ?? current?.scene_start ?? 0);
  const sourceMax = Number(current?.origin_scene_end ?? current?.scene_end ?? 0);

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
              <div className="review-toolbar">
                <div className="review-btn-group" data-testid="review-ops">
                  <span className="review-btn-label">操作</span>
                  <label className="toggle">
                    <input
                      data-testid="review-beat-edit"
                      type="checkbox"
                      checked={beatEdit}
                      onChange={(event) => {
                        setBeatEdit(event.target.checked);
                        if (!event.target.checked) {
                          cancelHold();
                          setSelectedBeat(null);
                          beatDragRef.current = null;
                          setBeatDrag(null);
                        }
                      }}
                    />
                    啟用編輯拍點
                  </label>
                  <div className="review-zoom" data-testid="review-zoom">
                    <button type="button" className="review-btn" data-testid="review-zoom-out" onClick={() => setZoom((value) => Math.max(6, value - 4))}>
                      縮小
                    </button>
                    <span>{zoom} px/秒</span>
                    <button type="button" className="review-btn" data-testid="review-zoom-in" onClick={() => setZoom((value) => Math.min(80, value + 4))}>
                      放大
                    </button>
                  </div>
                  <button type="button" className="review-btn" data-testid="review-insert-section" onClick={insertSection}>
                    插入新區間
                  </button>
                </div>
                <div className="review-btn-group" data-testid="review-followup">
                  <span className="review-btn-label">保存與後續</span>
                  <button type="button" className="review-btn" data-testid="review-save-beats" onClick={onSaveBeats}>
                    保存拍點
                  </button>
                  <button type="button" className="review-btn" data-testid="review-save-sections" onClick={onSaveSections}>
                    保存段落
                  </button>
                  <button type="button" className="review-btn" data-testid="review-save-lyrics" onClick={onSaveLyrics}>
                    保存歌詞
                  </button>
                  <button type="button" className="review-btn" data-testid="review-save-marks" onClick={onSaveMarks}>
                    保存標記
                  </button>
                  <button type="button" className="review-btn" data-testid="review-save-trim" onClick={onSaveTrim} disabled={!current}>
                    保存來源裁切
                  </button>
                  <button type="button" className="review-btn" data-testid="review-preview" onClick={onPreview}>
                    預覽驗證
                  </button>
                  <button type="button" className="review-btn" data-testid="review-replan" onClick={onReplan}>
                    依新拍點重排
                  </button>
                </div>
                <div className="review-btn-group" data-testid="review-finish">
                  <span className="review-btn-label">完成</span>
                  <button type="button" className="review-btn" data-testid="review-render" onClick={onRender}>
                    重渲染
                  </button>
                </div>
              </div>
              {clips.length ? (
                <div
                  className={
                    dragIndex != null || sectionDrag != null || lyricDrag != null || beatDrag != null
                      ? "review-timeline-shell dragging"
                      : "review-timeline-shell"
                  }
                  data-testid="review-timeline"
                  ref={timelineShellRef}
                >
                  <div className="review-track-labels" aria-hidden="true">
                    <span className="review-track-label">段落</span>
                    <span className="review-track-label beats">拍點</span>
                    <span className="review-track-label clips">畫面</span>
                    <span className="review-track-label transitions">轉場</span>
                    <span className="review-track-label lyrics">歌詞</span>
                  </div>
                  <div className="review-timeline" ref={trackRef} onPointerDown={onTrackPointer}>
                    <div className="review-track-inner" style={{ width: `${trackWidth}px` }}>
                      <div className="review-playhead" style={{ left: duration ? `${(playhead / duration) * 100}%` : "0%" }} />
                      <div className="review-track" aria-label="歌曲段落" data-testid="review-sections">
                        {sections.map((section, index) => {
                          const start = Number(section.start || 0);
                          const end = Number(section.end || start);
                          return (
                            <button
                              key={`${section.label}-${index}-${start}`}
                              type="button"
                              data-testid={`review-section-${index}`}
                              className={`review-section ${section.label || ""}${index === selectedSection ? " active" : ""}`}
                              style={{
                                left: duration ? `${(start / duration) * 100}%` : "0%",
                                width: duration ? `${Math.max(((end - start) / duration) * 100, 1)}%` : "8%",
                              }}
                              onClick={(event) => {
                                event.stopPropagation();
                                setSelectedSection(index);
                                seekTo(start);
                              }}
                            >
                              {sectionLabel(section.label)}
                              {index > 0 ? (
                                <span
                                  className="review-section-handle"
                                  onPointerDown={(event) => beginHold(event, { kind: "section", index })}
                                />
                              ) : null}
                            </button>
                          );
                        })}
                      </div>
                      <div className="review-track beats" aria-label="拍點" data-testid="review-beats">
                        {beatTimes.map((beat, index) =>
                          beatEdit ? (
                            <button
                              key={`beat-${index}`}
                              type="button"
                              data-testid={`review-beat-${beat}`}
                              className={
                                selectedBeat != null && Math.abs(selectedBeat - beat) < 0.001
                                  ? "review-beat editable active"
                                  : "review-beat editable"
                              }
                              style={{ left: duration ? `${(beat / duration) * 100}%` : "0%" }}
                              title="長按可拖曳位置，選取後可刪除"
                              onPointerDown={(event) => {
                                setSelectedBeat(beat);
                                beginHold(event, { kind: "beat", from: beat });
                              }}
                              onClick={(event) => event.stopPropagation()}
                            >
                              <span className="review-beat-line" />
                            </button>
                          ) : (
                            <i
                              key={`beat-${index}`}
                              data-testid={`review-beat-${beat}`}
                              className="review-beat"
                              style={{ left: duration ? `${(beat / duration) * 100}%` : "0%" }}
                            >
                              <span className="review-beat-line" />
                            </i>
                          ),
                        )}
                      </div>
                      <div className="review-track clips" aria-label="畫面片段">
                        {clips.map((clip, index) => {
                          const start = Number(clip.timeline_start || 0);
                          const end = Number(clip.timeline_end || start);
                          const label = sectionAt(sections, start)?.label || clip.section || "";
                          return (
                            <button
                              key={`${clipIndex(clip, index)}-${start}`}
                              type="button"
                              data-testid={`review-clip-${index}`}
                              className={[
                                "review-clip",
                                label,
                                clipReviewed(clip) ? "marked" : "",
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
                                  onPointerDown={(event) => {
                                    if (index >= clips.length - 1 || clips[index]?.locked) return;
                                    beginHold(event, { kind: "clip", index });
                                  }}
                                />
                              ) : null}
                            </button>
                          );
                        })}
                      </div>
                      <div className="review-track transitions" aria-label="轉場" data-testid="review-transitions">
                        {clips.slice(1).map((clip, index) => {
                          const stamp = Number(clip.timeline_start || 0);
                          const clipIndexValue = index + 1;
                          return (
                            <div
                              key={`transition-${clipIndexValue}`}
                              className="review-transition-slot"
                              style={{ left: duration ? `${(stamp / duration) * 100}%` : "0%" }}
                            >
                              <button
                                type="button"
                                data-testid={`review-transition-${clipIndexValue}`}
                                className={clip.transition && clip.transition !== "cut" ? "review-transition-mark active" : "review-transition-mark"}
                                title={transitionLabel(clip.transition)}
                                onPointerDown={(event) => event.stopPropagation()}
                                onClick={(event) => {
                                  event.stopPropagation();
                                  setOpenTransition((currentOpen) => (currentOpen === clipIndexValue ? null : clipIndexValue));
                                }}
                              >
                                |--|
                              </button>
                              {openTransition === clipIndexValue ? (
                                <select
                                  data-testid={`review-transition-menu-${clipIndexValue}`}
                                  className="review-transition-menu"
                                  value={clip.transition || "cut"}
                                  autoFocus
                                  onPointerDown={(event) => event.stopPropagation()}
                                  onChange={(event) => {
                                    updateClip(clipIndexValue, { transition: event.target.value });
                                    setOpenTransition(null);
                                  }}
                                  onBlur={() => setOpenTransition(null)}
                                >
                                  {TRANSITIONS.map((item) => (
                                    <option key={item.id} value={item.id}>
                                      {item.label}
                                    </option>
                                  ))}
                                </select>
                              ) : null}
                            </div>
                          );
                        })}
                      </div>
                      <div className="review-track lyrics" aria-label="歌詞" data-testid="review-lyrics">
                        {lyrics.map((line, index) => {
                          const start = Number(line.start || 0);
                          const end = Number(line.end || start);
                          const nextStart = Number(
                            lyrics.find((item, itemIndex) => itemIndex !== index && Number(item.start || 0) > start)?.start ??
                              duration ??
                              end,
                          );
                          const visualEnd = nextStart > start ? Math.min(end, nextStart) : end;
                          const widthPx = duration ? Math.max(((visualEnd - start) / duration) * trackWidth, 16) : 48;
                          return (
                            <button
                              key={`${line.text}-${index}`}
                              type="button"
                              data-testid={`review-lyric-${index}`}
                              className={index === selectedLyric ? "review-lyric active" : "review-lyric"}
                              style={{
                                left: duration ? `${(start / duration) * 100}%` : "0%",
                                width: duration ? `${Math.max(((visualEnd - start) / duration) * 100, 0.2)}%` : "8%",
                              }}
                              title={line.text || ""}
                              onClick={(event) => {
                                event.stopPropagation();
                                setSelectedLyric(index);
                                seekTo(start);
                              }}
                            >
                              {lyricCaption(line.text || "", widthPx)}
                              <span
                                className="review-lyric-handle start"
                                onPointerDown={(event) => {
                                  setSelectedLyric(index);
                                  beginHold(event, { kind: "lyric", index, edge: "start" });
                                }}
                              />
                              <span
                                className="review-lyric-handle end"
                                onPointerDown={(event) => {
                                  setSelectedLyric(index);
                                  beginHold(event, { kind: "lyric", index, edge: "end" });
                                }}
                              />
                            </button>
                          );
                        })}
                      </div>
                    </div>
                  </div>
                </div>
              ) : null}
              {beatEdit && selectedBeat != null ? (
                <div className="review-section-editor" data-testid="review-beat-editor">
                  <label className="review-field">
                    拍點時間
                    <input
                      data-testid="review-beat-time"
                      type="number"
                      step="0.01"
                      value={selectedBeat}
                      onChange={(event) => moveBeat(selectedBeat, Number(event.target.value))}
                    />
                  </label>
                  <div className="review-beat-nudge">
                    <button type="button" className="review-btn" data-testid="review-beat-nudge-left" onClick={() => moveBeat(selectedBeat, selectedBeat - 0.01)}>
                      左移
                    </button>
                    <button type="button" className="review-btn" data-testid="review-beat-nudge-right" onClick={() => moveBeat(selectedBeat, selectedBeat + 0.01)}>
                      右移
                    </button>
                    <button type="button" className="review-btn" data-testid="review-beat-delete" onClick={() => deleteBeat(selectedBeat)}>
                      刪除拍點
                    </button>
                  </div>
                </div>
              ) : null}
              {currentLyric ? (
                <div className="review-section-editor" data-testid="review-lyric-editor">
                  <label className="review-field">
                    歌詞
                    <input data-testid="review-lyric-text" type="text" value={currentLyric.text} readOnly />
                  </label>
                  <label className="review-field">
                    歌詞起點
                    <input
                      data-testid="review-lyric-start"
                      type="number"
                      step="0.01"
                      value={currentLyric.start}
                      onChange={(event) => selectedLyric != null && resizeLyric(selectedLyric, "start", Number(event.target.value))}
                    />
                  </label>
                  <label className="review-field">
                    歌詞終點
                    <input
                      data-testid="review-lyric-end"
                      type="number"
                      step="0.01"
                      value={currentLyric.end}
                      onChange={(event) => selectedLyric != null && resizeLyric(selectedLyric, "end", Number(event.target.value))}
                    />
                  </label>
                </div>
              ) : null}
              {currentSection ? (
                <div className="review-section-editor" data-testid="review-section-editor">
                  <label className="review-field">
                    段落類型
                    <select
                      data-testid="review-section-label"
                      value={currentSection.label}
                      onChange={(event) =>
                        setSections((items) =>
                          items.map((item, index) => (index === selectedSection ? { ...item, label: event.target.value } : item)),
                        )
                      }
                    >
                      {Object.entries(SECTION_LABELS).map(([id, label]) => (
                        <option key={id} value={id}>
                          {label}
                        </option>
                      ))}
                    </select>
                  </label>
                  <label className="review-field">
                    段落起點
                    <input
                      data-testid="review-section-start"
                      type="number"
                      step="0.01"
                      value={currentSection.start}
                      disabled={selectedSection === 0}
                      onChange={(event) => moveSectionBoundary(selectedSection, Number(event.target.value))}
                    />
                  </label>
                  <label className="review-field">
                    段落終點
                    <input
                      data-testid="review-section-end"
                      type="number"
                      step="0.01"
                      value={currentSection.end}
                      disabled={selectedSection >= sections.length - 1}
                      onChange={(event) => moveSectionBoundary(selectedSection + 1, Number(event.target.value))}
                    />
                  </label>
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
                        <th>變速</th>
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
                          <td>{sectionLabel(sectionAt(sections, Number(clip.timeline_start || 0))?.label || clip.section)}</td>
                          <td>
                            {clip.video_id || "-"}/{clip.scene_id ?? "-"}
                            {clip.caption ? ` · ${clip.caption}` : ""}
                          </td>
                          <td>{clip.playback_rate && clip.playback_rate !== 1 ? `${Math.round(clip.playback_rate * 100)}%` : "1x"}</td>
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
                {current.video_id}/{current.scene_id} · 來源 {Number(current.source_start || 0).toFixed(2)}–
                {sourceEnd(current).toFixed(2)} 秒
                {current.playback_rate ? ` · ${Math.round(Number(current.playback_rate) * 100)}%` : ""}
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
              <label className="review-field">
                來源起點
                <input
                  data-testid="review-source-start"
                  type="number"
                  step="0.01"
                  min={sourceMin}
                  max={sourceMax}
                  value={Number(current.source_start || 0)}
                  onChange={(event) => trimSource("start", Number(event.target.value))}
                />
              </label>
              <label className="review-field">
                來源終點
                <input
                  data-testid="review-source-end"
                  type="number"
                  step="0.01"
                  min={sourceMin}
                  max={sourceMax}
                  value={sourceEnd(current)}
                  onChange={(event) => trimSource("end", Number(event.target.value))}
                />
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
