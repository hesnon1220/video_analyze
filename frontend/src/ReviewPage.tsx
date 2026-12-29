import {
  CSSProperties,
  DragEvent as ReactDragEvent,
  MutableRefObject,
  PointerEvent as ReactPointerEvent,
  ReactNode,
  useCallback,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import {
  JobRecord,
  ReviewCandidate,
  ReviewClip,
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
import {
  CutSegment,
  CutsPayload,
  EditorState,
  Material,
  MaterialsPayload,
  Project,
  getProject,
  isActiveJob,
  mediaUrl,
  projectBase,
  thumbnailUrl,
} from "./projects";
import { NumberField, SHORTCUTS, Thumb, Waveform } from "./review/controls";
import { PreviewOverlay } from "./review/PreviewOverlay";
import {
  Anchor,
  Lyric,
  Clip,
  Doc,
  EMPTY_DOC,
  EditorError,
  LABEL_WIDTH,
  MARK_OPTIONS,
  MIN_CUT,
  PURPOSES,
  SECTION_LABELS,
  Selection,
  TRACKS,
  TRANSITIONS,
  TrackId,
  bounded,
  clamp,
  clipsForCut,
  collectEdits,
  cutAt,
  cutBounds,
  cutForClip,
  cutLocked,
  docFromReview,
  errorText,
  marksPayload,
  moveCut,
  newCutId,
  request,
  round,
  same,
  sectionLabel,
  snapTime,
  sourceEnd,
  timeToX,
  timecode,
  transitionLabel,
  uniqueTimes,
} from "./review/model";
import "./review-editor.css";
import { WorkflowFooter, registerSaver, setSaveStatus } from "./workflow";

type Props = {
  jobs: JobRecord[];
  selectedId?: string;
  onSelect: (job: JobRecord) => void;
  onRenderStart: (job: JobRecord) => void;
  projectId?: string;
  readOnly?: boolean;
  onOpenMaterial?: (videoId: string, sceneId: number) => void;
  onOpenSubtitles?: (index?: number) => void;
  initialEditorState?: EditorState;
  onEditorStateChange?: (state: EditorState) => void;
  fps?: number;
};

type DragTarget =
  | { kind: "cut"; boundary: number }
  | { kind: "beat"; time: number }
  | { kind: "section"; boundary: number }
  | { kind: "clip"; boundary: number }
  | { kind: "lyric"; index: number; edge: "start" | "end" | "move" };

type DragSession = {
  pointerId: number;
  target: DragTarget;
  touch: boolean;
  armed: boolean;
  moved: boolean;
  timer: number;
  startX: number;
  startY: number;
  original: number;
  before: Doc;
  beat: number;
};

const MATERIAL_MIME = "application/x-auto-amv-material";

type TimelineVisual = {
  video_id: string;
  scene_id: number;
  start: number;
  end: number;
  timeline_start: number;
  timeline_end: number;
  caption: string;
};

type FilmSegment = { id: string; start: number; end: number };

type RenderedSnapshot = {
  jobId: string;
  doc: Doc;
  awaitingRender?: boolean;
};

type RenderRestore = {
  jobId: string;
  filmTime: number;
  timelineTime: number;
  segments: FilmSegment[];
};

function readStored<T>(storage: "local" | "session", key: string): T | null {
  try {
    const raw = (storage === "local" ? window.localStorage : window.sessionStorage).getItem(key);
    return raw ? (JSON.parse(raw) as T) : null;
  } catch {
    return null;
  }
}

function writeStored(storage: "local" | "session", key: string, value: unknown) {
  try {
    const store = storage === "local" ? window.localStorage : window.sessionStorage;
    if (value == null) store.removeItem(key);
    else store.setItem(key, JSON.stringify(value));
  } catch {
    // Playback still works when browser storage is unavailable.
  }
}

function filmSegments(d: Doc): FilmSegment[] {
  if (d.cuts.length) {
    return d.cuts.map((cut) => ({ id: cut.id, start: Number(cut.start), end: Number(cut.end) }));
  }
  return d.clips.map((clip, index) => ({
    id: (clip as Clip).segment_id || `clip_${index}`,
    start: Number(clip.timeline_start || 0),
    end: Number(clip.timeline_end || 0),
  }));
}

// Match segment boundaries by id. Boundaries removed by merging or added by
// splitting are interpolated between the remaining corresponding boundaries.
function mapFilmTime(time: number, from: FilmSegment[], to: FilmSegment[]): number {
  if (!from.length || !to.length || !Number.isFinite(time)) return time;
  const source = from.find((segment, index) =>
    time >= segment.start && (time < segment.end || (index === from.length - 1 && time === segment.end)),
  );
  if (!source) return time;

  const targets = new Map(to.map((segment) => [segment.id, segment]));
  const anchors: { from: number; to: number }[] = [];
  const add = (a: number, b: number) => {
    const last = anchors[anchors.length - 1];
    if (last && (a <= last.from || b <= last.to)) return;
    anchors.push({ from: a, to: b });
  };
  add(from[0].start, to[0].start);
  let matched = 0;
  for (const segment of from) {
    const target = targets.get(segment.id);
    if (!target) continue;
    matched += 1;
    add(segment.start, target.start);
  }
  if (!matched) return time;
  add(from[from.length - 1].end, to[to.length - 1].end);

  if (!targets.has(source.id)) {
    // A split or merged segment still overlaps its original content. If nothing
    // overlaps and the segment disappeared, keep the original playback seconds.
    const overlaps = to.some((segment) => segment.start < source.end && segment.end > source.start);
    if (!overlaps) return time;
  }

  for (let index = 1; index < anchors.length; index += 1) {
    const left = anchors[index - 1];
    const right = anchors[index];
    if (time >= left.from && time <= right.from) {
      if (left.from === left.to && right.from === right.to) return time;
      const fraction = (time - left.from) / (right.from - left.from);
      return left.to + fraction * (right.to - left.to);
    }
  }
  return time;
}

const IGNORED_CLIP_FIELDS = new Set([
  "index",
  "caption",
  "lyric",
  "section",
  "hold_beats",
  "scene_start",
  "scene_end",
  "origin_scene_start",
  "origin_scene_end",
  "draft_head",
  "draft_tail",
  "draft_source",
  "manual_transition",
  "manual_source",
  "window_start",
  "window_end",
]);

function comparableClip(clip: ReviewClip): Record<string, unknown> {
  const result: Record<string, unknown> = {};
  for (const [key, value] of Object.entries(clip)) {
    if (IGNORED_CLIP_FIELDS.has(key) || value == null) continue;
    result[key] = value;
  }
  result.transition = clip.transition || "cut";
  result.marks = clip.marks || [];
  result.comment = clip.comment || "";
  result.locked = Boolean(clip.locked);
  return Object.fromEntries(Object.entries(result).sort(([a], [b]) => a.localeCompare(b)));
}

function comparableCut(cut: CutSegment) {
  return {
    id: cut.id,
    start: Number(cut.start),
    end: Number(cut.end),
    locked: Boolean(cut.locked),
    preferred_video_id: cut.preferred_video_id || null,
    preferred_scene_id: cut.preferred_scene_id ?? null,
    note: cut.note || "",
    purpose: cut.purpose || "normal",
  };
}

function compactSnapshot(d: Doc): Doc {
  return {
    cuts: d.cuts,
    clips: d.clips.map((clip) => comparableClip(clip) as ReviewClip),
    beats: d.beats,
    sections: d.sections,
    lyrics: d.lyrics,
  };
}

export default function ReviewPage(props: Props) {
  const { jobs, selectedId, projectId } = props;
  let selected: JobRecord | null = null;
  if (projectId !== undefined) {
    const owned = jobs.filter((job) => {
      const owner = (job as JobRecord & { project_id?: string | null }).project_id;
      return !owner || owner === projectId;
    });
    if (selectedId) selected = owned.find((job) => job.id === selectedId) || null;
    else if (owned.length === 1) selected = owned[0];
  } else {
    const finished = jobs.filter((job) => job.status === "succeeded");
    selected = finished.find((job) => job.id === selectedId) || finished[0] || null;
  }
  return <ReviewEditor key={`${projectId || "legacy"}:${selected?.id || "none"}`} {...props} selected={selected} />;
}

function ReviewEditor({
  jobs,
  selected,
  onSelect,
  onRenderStart,
  projectId,
  readOnly = false,
  onOpenMaterial,
  onOpenSubtitles,
  initialEditorState,
  onEditorStateChange,
  fps,
}: Props & { selected: JobRecord | null }) {
  const initial = useRef(initialEditorState || {}).current;
  const [review, setReview] = useState<ReviewPayload | null>(null);
  const [doc, setDoc] = useState<Doc>(EMPTY_DOC);
  const docRef = useRef<Doc>(EMPTY_DOC);
  const [saved, setSaved] = useState<Doc>(EMPTY_DOC);
  const savedRef = useRef<Doc>(EMPTY_DOC);
  const [cutsMeta, setCutsMeta] = useState<CutsPayload | null>(null);
  const cutsMetaRef = useRef<CutsPayload | null>(null);
  const [project, setProject] = useState<Project | null>(null);
  const [materials, setMaterials] = useState<Material[]>([]);
  const [materialsPending, setMaterialsPending] = useState(false);
  const [peaks, setPeaks] = useState<number[]>([]);
  const [selection, setSelection] = useState<Selection>(null);
  const [error, setError] = useState("");
  const [status, setStatus] = useState("");
  const [loading, setLoading] = useState(Boolean(selected));
  const [busy, setBusy] = useState(false);
  const busyRef = useRef(false);
  const [saveState, setSaveState] = useState<"saved" | "saving" | "failed">("saved");
  const [saveError, setSaveError] = useState("");
  const saveFailedRef = useRef(false);
  const savingRef = useRef<Promise<boolean> | null>(null);
  const revisionStaleRef = useRef(false);
  const [candidates, setCandidates] = useState<ReviewCandidate[]>([]);
  const [reloadCount, setReloadCount] = useState(0);
  const [failedCuts, setFailedCuts] = useState<string[]>([]);

  const [zoom, setZoom] = useState(() => (initial.zoom && initial.zoom > 0 ? Number(initial.zoom) : 40));
  const [fit, setFit] = useState(() => Boolean(initial.fit) || !initial.zoom);
  const [snapping, setSnapping] = useState(initial.snapping ?? true);
  const [follow, setFollow] = useState(initial.follow ?? true);
  const [hidden, setHidden] = useState<string[]>(initial.hidden_tracks || []);
  const [lockedTracks, setLockedTracks] = useState<string[]>(initial.locked_tracks || []);
  const [timelineHeight, setTimelineHeight] = useState<number>(Number(initial.timeline_height) || 326);
  const [previewHeight, setPreviewHeight] = useState<number | null>(
    initial.preview_height ? Number(initial.preview_height) : null,
  );
  const [viewport, setViewport] = useState({ width: 0, height: window.innerHeight });
  const [stageWidth, setStageWidth] = useState(0);
  const [aspect, setAspect] = useState(16 / 9);
  const [tool, setTool] = useState<"select" | "razor">("select");
  const [beatEdit, setBeatEdit] = useState(false);
  const [showMaterials, setShowMaterials] = useState(false);
  const [showInspector, setShowInspector] = useState(false);
  const [autoInspector, setAutoInspector] = useState(true);
  const [menuOpen, setMenuOpen] = useState(false);
  const [helpOpen, setHelpOpen] = useState(false);
  const [resetOpen, setResetOpen] = useState(false);
  const [materialSearch, setMaterialSearch] = useState("");
  const [materialFilter, setMaterialFilter] = useState<"used" | "all">("used");
  const [materialLimit, setMaterialLimit] = useState(40);
  const [sourcePreview, setSourcePreview] = useState<Material | null>(null);
  const [editedVisuals, setEditedVisuals] = useState(false);
  const [filmFallback, setFilmFallback] = useState(
    () => Boolean(projectId && selected && selected.status !== "succeeded" && selected.result),
  );
  const filmVersion = useRef(String(Date.now()));
  const snapshotKey = `amv.review.rendered.${projectId || "legacy"}.${selected?.id || "none"}`;
  const restoreKey = `amv.review.restore.${projectId || selected?.id || "none"}`;
  const [renderedSnapshot, setRenderedSnapshot] = useState<RenderedSnapshot | null>(null);
  const renderedSnapshotRef = useRef<RenderedSnapshot | null>(null);
  const [projectLoaded, setProjectLoaded] = useState(!projectId);
  const [filmDuration, setFilmDuration] = useState(0);
  const [, setFilmRevision] = useState(0);
  const [renderPolling, setRenderPolling] = useState(0);
  const sourceReturn = useRef<number | null>(null);
  const renderWatch = useRef(Boolean(selected && isActiveJob(selected)));
  const renderSyncing = useRef(false);
  const lastAcceptedRender = useRef(0);
  const pendingFilmRestore = useRef<{
    filmTime: number;
    timelineTime: number;
    segments: FilmSegment[];
    resume: boolean;
    rate: number;
  } | null>(null);
  const restoreOnMount = useRef<RenderRestore | null>(readStored<RenderRestore>("session", restoreKey));
  const timeMapping = useRef({
    toFilm: (time: number) => time,
    toTimeline: (time: number) => time,
  });
  const retryPlay = useRef(false);

  useEffect(() => {
    if (!filmFallback || !retryPlay.current) return;
    retryPlay.current = false;
    const video = videoRef.current;
    if (!video) return;
    void video.play().catch((err) => {
      if (mounted.current && !(err instanceof Error && err.name === "AbortError")) {
        setError("無法播放影片，請確認成片是否可用。");
      }
    });
  }, [filmFallback]);
  const [showGrid, setShowGrid] = useState(() => window.localStorage.getItem("amv.review.grid") === "1");
  const [lyricPreviewChoice, setLyricPreviewChoice] = useState<boolean | null>(null);
  const [allLyricPositions, setAllLyricPositions] = useState(true);
  const [openTransition, setOpenTransition] = useState<number | null>(null);
  const [playing, setPlaying] = useState(false);
  const [dragging, setDragging] = useState(false);
  const [dragInfo, setDragInfo] = useState<{ time: number; anchor: Anchor | null } | null>(null);
  const [scrollLeft, setScrollLeft] = useState(0);
  const [, setHistoryVersion] = useState(0);
  const past = useRef<Doc[]>([]);
  const future = useRef<Doc[]>([]);
  const groupRef = useRef<{ key: string; at: number } | null>(null);

  const videoRef = useRef<HTMLVideoElement | null>(null);
  const scrollRef = useRef<HTMLDivElement | null>(null);
  const [scrollNode, setScrollNode] = useState<HTMLDivElement | null>(null);
  const attachScroll = useCallback((node: HTMLDivElement | null) => {
    scrollRef.current = node;
    setScrollNode(node);
  }, []);
  const panRef = useRef(false);
  const contentRef = useRef<HTMLDivElement | null>(null);
  const playheadRef = useRef<HTMLDivElement | null>(null);
  const overviewPlayheadRef = useRef<HTMLDivElement | null>(null);
  const timeRef = useRef<HTMLSpanElement | null>(null);
  const stageRef = useRef<HTMLDivElement | null>(null);
  const previewRef = useRef<HTMLDivElement | null>(null);
  const menuRef = useRef<HTMLDivElement | null>(null);
  const currentTime = useRef(0);
  const dragRef = useRef<DragSession | null>(null);
  const suppressClick = useRef(false);
  const reverseRef = useRef(0);
  const scrubRef = useRef<number | null>(null);
  const mounted = useRef(true);
  const editorChanged = useRef(false);
  const zoomAnchor = useRef<{ time: number; offset: number } | null>(null);
  const previewVersion = useRef(0);
  const latest = useRef<any>(null);

  const duration = Number(review?.duration || cutsMeta?.duration || selected?.result?.duration || 0);
  const selectedInfo = selected as (JobRecord & { analysis_only?: boolean }) | null;
  const selectedResult = selected?.result as Record<string, any> | null | undefined;
  const previousFilmId =
    projectId && project && !project.has_film && project.film_job_id && project.film_job_id !== selected?.id
      ? project.film_job_id
      : null;
  const knownFilm = useRef(false);
  let hasFilm: boolean;
  if (!selected) hasFilm = false;
  else if (!projectId) hasFilm = true;
  else if (project) hasFilm = Boolean(project.has_film || project.film_job_id);
  else {
    hasFilm = !(
      selectedInfo?.analysis_only ||
      selectedResult?.analysis_only ||
      (selected.status !== "succeeded" && !selected.result)
    );
  }
  if (hasFilm) knownFilm.current = true;
  else if (knownFilm.current && selected && isActiveJob(selected)) hasFilm = true;
  const noFilm = Boolean(projectId && selected && !hasFilm);
  const frameRate = fps && fps > 0 ? fps : 30;
  const readOnlyRef = useRef(readOnly);
  readOnlyRef.current = readOnly;
  const blocked = readOnly || busy;
  const availableWidth = Math.max(200, viewport.width - LABEL_WIDTH);
  const fitZoom = duration > 0 ? availableWidth / duration : 40;
  const effectiveZoom = fit ? fitZoom : zoom;
  const trackWidth = duration > 0 ? Math.max(1, duration * effectiveZoom) : availableWidth;
  const { cuts, clips, beats, sections, lyrics } = doc;

  const cutsDirty = Boolean(projectId && cutsMeta && !same(cuts, saved.cuts));
  const beatsDirty = !same(beats, saved.beats);
  const sectionsDirty = !same(sections, saved.sections);
  const lyricsDirty = !same(lyrics, saved.lyrics);
  const marksDirty = !same(marksPayload(clips), marksPayload(saved.clips));
  const draftDirty = cutsDirty || beatsDirty || sectionsDirty || lyricsDirty || marksDirty;
  const planEdits = useMemo(() => collectEdits(saved.clips, clips), [saved.clips, clips]);
  const planDirty = planEdits.length > 0;
  const dirty = draftDirty || planDirty;
  const cutsPending = Boolean(cutsMeta?.pending || cutsDirty);

  const materialMap = useMemo(() => {
    const map = new Map<string, Material>();
    materials.forEach((item) => map.set(`${item.video_id}:${item.scene_id}`, item));
    return map;
  }, [materials]);

  function findMaterial(videoId?: string | null, sceneId?: number | null): Material | undefined {
    if (!videoId || sceneId == null) return undefined;
    return materialMap.get(`${videoId}:${sceneId}`);
  }

  function thumb(videoId?: string | null, sceneId?: number | null): string | undefined {
    if (!projectId || !videoId || sceneId == null) return undefined;
    return findMaterial(videoId, sceneId)?.thumbnail_url || thumbnailUrl(projectId, videoId, sceneId);
  }

  function clipVisual(index: number): TimelineVisual | null {
    const clip = clips[index] as Clip | undefined;
    if (!clip?.video_id || clip.scene_id == null) return null;
    const cutIndex = projectId ? cutForClip(doc, index) : -1;
    const cut = cutIndex >= 0 ? cuts[cutIndex] : undefined;
    const ownCut = cut && (!clip.segment_id || clip.segment_id === cut.id) ? cut : undefined;
    let videoId = clip.video_id;
    let sceneId = Number(clip.scene_id);
    let start = Number(clip.source_start || 0);
    let length = Number(clip.source_duration || 0);
    let caption = clip.caption;
    const timelineStart = ownCut ? ownCut.start : Number(clip.timeline_start || 0);
    const timelineEnd = ownCut ? ownCut.end : Number(clip.timeline_end || 0);
    const need = Math.max(0.04, timelineEnd - timelineStart);

    if (
      ownCut?.preferred_video_id &&
      ownCut.preferred_scene_id != null &&
      (ownCut.preferred_video_id !== videoId || Number(ownCut.preferred_scene_id) !== sceneId)
    ) {
      const replacement = findMaterial(ownCut.preferred_video_id, ownCut.preferred_scene_id);
      if (replacement) {
        videoId = replacement.video_id;
        sceneId = replacement.scene_id;
        const part = replacement.parts?.[0];
        const left = part ? part.start_time : replacement.start_time;
        const right = part ? part.end_time : replacement.end_time;
        length = Math.min(need, Math.max(0.04, right - left));
        start = left + Math.max(0, (right - left - length) / 2);
        caption = replacement.caption;
      }
    } else {
      const material = findMaterial(videoId, sceneId);
      if (material) {
        const ranges = material.parts?.length
          ? material.parts
          : [{ start_time: material.start_time, end_time: material.end_time }];
        const inside = ranges.some(
          (range) => start >= range.start_time - 0.05 && start + length <= range.end_time + 0.05,
        );
        if (!inside) {
          const range = ranges.reduce((best, item) => {
            const overlap = Math.max(0, Math.min(start + length, item.end_time) - Math.max(start, item.start_time));
            const bestOverlap = Math.max(0, Math.min(start + length, best.end_time) - Math.max(start, best.start_time));
            return overlap > bestOverlap ? item : best;
          }, ranges[0]);
          length = Math.min(Math.max(length, 0.04), Math.max(0.04, range.end_time - range.start_time));
          start = clamp(start, range.start_time, Math.max(range.start_time, range.end_time - length));
        }
      }
    }
    const material = findMaterial(videoId, sceneId);
    return {
      video_id: videoId,
      scene_id: sceneId,
      start,
      end: start + Math.max(length, 0.04),
      timeline_start: timelineStart,
      timeline_end: timelineEnd,
      caption: caption || material?.caption || "",
    };
  }

  function clipThumb(index: number, fraction = 0.5): string | undefined {
    const visual = clipVisual(index);
    if (!projectId || !visual || !selected) {
      const clip = clips[index];
      return thumb(clip?.video_id, clip?.scene_id);
    }
    const material = findMaterial(visual.video_id, visual.scene_id);
    let stamp = visual.start + (visual.end - visual.start) * fraction;
    if (material?.video_duration) stamp = Math.min(stamp, Math.max(0, material.video_duration - 0.05));
    return `${thumbnailUrl(projectId, visual.video_id, visual.scene_id)}?job_id=${encodeURIComponent(selected.id)}&time=${Math.max(0, stamp).toFixed(3)}`;
  }

  function materialName(videoId?: string | null, sceneId?: number | null): string {
    const material = findMaterial(videoId, sceneId);
    if (material) return material.video_name;
    if (!videoId) return "尚未填入畫面";
    const ids = Array.from(new Set(clips.map((clip) => clip.video_id).filter(Boolean)));
    const index = ids.indexOf(videoId);
    return index >= 0 ? `來源影片 ${index + 1}` : "來源影片";
  }

  const anchors = useMemo<Anchor[]>(() => {
    const result: Anchor[] = [];
    sections.forEach((section) => {
      result.push({ time: section.start, label: "歌曲段落" });
      result.push({ time: section.end, label: "歌曲段落" });
    });
    lyrics.forEach((line) => result.push({ time: line.start, label: "歌詞起點" }));
    beats.forEach((beat) => result.push({ time: beat, label: "拍點" }));
    return result;
  }, [sections, lyrics, beats]);

  function setCurrentDoc(next: Doc) {
    docRef.current = next;
    if (mounted.current) setDoc(next);
  }

  function setBaseline(next: Doc) {
    savedRef.current = next;
    if (mounted.current) setSaved(next);
  }

  function setCutsPayload(next: CutsPayload | null) {
    cutsMetaRef.current = next;
    if (mounted.current) setCutsMeta(next);
  }

  function canEdit(track?: TrackId): boolean {
    if (readOnlyRef.current || busyRef.current) return false;
    if (track && latest.current?.lockedTracks.includes(track)) return false;
    return true;
  }

  function historyChanged() {
    if (mounted.current) setHistoryVersion((value) => value + 1);
  }

  function pushHistory(before: Doc) {
    past.current.push(before);
    if (past.current.length > 100) past.current.shift();
    future.current = [];
    historyChanged();
  }

  function change(update: (current: Doc) => Doc, track?: TrackId, group?: string): boolean {
    if (!canEdit(track)) return false;
    const before = docRef.current;
    const next = update(before);
    if (next === before || same(next, before)) return false;
    const now = Date.now();
    const previousGroup = groupRef.current;
    if (!(group && previousGroup && previousGroup.key === group && now - previousGroup.at < 1200)) {
      pushHistory(before);
    }
    groupRef.current = group ? { key: group, at: now } : null;
    setCurrentDoc(next);
    setError("");
    return true;
  }

  function undo() {
    if (!canEdit() || dragRef.current) return;
    const previous = past.current.pop();
    if (!previous) return;
    future.current.push(docRef.current);
    groupRef.current = null;
    previewVersion.current += 1;
    setCurrentDoc(previous);
    historyChanged();
    repairSelection(previous);
  }

  function redo() {
    if (!canEdit() || dragRef.current) return;
    const next = future.current.pop();
    if (!next) return;
    past.current.push(docRef.current);
    groupRef.current = null;
    previewVersion.current += 1;
    setCurrentDoc(next);
    historyChanged();
    repairSelection(next);
  }

  function repairSelection(next: Doc) {
    setSelection((current) => {
      if (!current) return current;
      if (current.kind === "cut" && !next.cuts.some((cut) => cut.id === current.id)) return null;
      if ((current.kind === "clip" || current.kind === "transition") && !next.clips[current.index]) return null;
      if (current.kind === "section" && !next.sections[current.index]) return null;
      if (current.kind === "lyric" && !next.lyrics[current.index]) return null;
      if (current.kind === "beat" && !next.beats.includes(current.time)) return null;
      return current;
    });
  }

  async function loadAll(preserveTime = false): Promise<boolean> {
    if (!selected) return false;
    const jobId = selected.id;
    const [payload, cutPayload] = await Promise.all([
      fetchReview(jobId),
      projectId ? request<CutsPayload>(`${projectBase(projectId)}/cuts`) : Promise.resolve(null),
    ]);
    if (!mounted.current) return false;
    const next = docFromReview(payload, cutPayload?.segments);
    setReview(payload);
    setCutsPayload(cutPayload);
    setCurrentDoc(next);
    setBaseline(next);
    past.current = [];
    future.current = [];
    groupRef.current = null;
    historyChanged();
    saveFailedRef.current = false;
    revisionStaleRef.current = false;
    setSaveState("saved");
    setSaveError("");
    setOpenTransition(null);
    if (preserveTime) repairSelection(next);
    else {
      setSelection(null);
      currentTime.current = 0;
      const restored = restoreOnMount.current;
      if (restored && Number.isFinite(restored.filmTime)) {
        currentTime.current = mapFilmTime(restored.filmTime, restored.segments || [], filmSegments(next));
        pendingFilmRestore.current = {
          ...restored,
          timelineTime: currentTime.current,
          resume: false,
          rate: 1,
        };
      }
    }
    return true;
  }

  async function loadMaterials() {
    if (!projectId) return;
    try {
      const payload = await request<MaterialsPayload>(`${projectBase(projectId)}/materials`);
      if (!mounted.current) return;
      setMaterials(payload.materials || []);
      setMaterialsPending(Boolean(payload.pending));
    } catch (err) {
      if (mounted.current) setStatus(errorText(err, "讀取素材失敗"));
    }
  }

  useEffect(() => {
    mounted.current = true;
    let cancelled = false;
    if (!selected) {
      setLoading(false);
      return;
    }
    setLoading(true);
    loadAll()
      .catch((err) => {
        if (!cancelled) setError(errorText(err, "讀取審核資料失敗"));
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    if (projectId) {
      void loadMaterials();
      getProject(projectId)
        .then((value) => {
          if (!cancelled) {
            setProject(value);
            setProjectLoaded(true);
          }
        })
        .catch(() => {
          if (!cancelled) setProjectLoaded(true);
        });
      request<{ duration: number; peaks: number[] }>(`${projectBase(projectId)}/waveform`)
        .then((value) => {
          if (!cancelled) setPeaks(value.peaks || []);
        })
        .catch(() => {
          if (!cancelled) setPeaks([]);
        });
    }
    return () => {
      cancelled = true;
    };
    // The editor is keyed by project and job.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [selected?.id, projectId]);

  // ---------- Saving ----------

  async function refreshCutRevision(sent?: CutSegment[]) {
    if (!projectId) return;
    const payload = await request<CutsPayload>(`${projectBase(projectId)}/cuts`);
    if (sent) {
      const comparable = (items: CutSegment[]) =>
        items.map((item) => [
          item.id,
          round(Number(item.start)),
          round(Number(item.end)),
          Boolean(item.locked),
          item.preferred_video_id || null,
          item.preferred_scene_id ?? null,
        ]);
      if (!same(comparable(payload.segments), comparable(sent))) {
        throw new EditorError("畫面切點已在其他地方變更，請重新載入後再編輯。", 409, null);
      }
    }
    setCutsPayload(payload);
    revisionStaleRef.current = false;
  }

  async function saveAll(manual = false): Promise<boolean> {
    if (readOnlyRef.current) return !latest.current?.draftDirty;
    if (savingRef.current) {
      const ok = await savingRef.current;
      if (!ok) return false;
      return saveAll(manual);
    }
    if (!selected) return false;
    if (manual) saveFailedRef.current = false;

    const run = async (): Promise<boolean> => {
      try {
        while (true) {
          if (readOnlyRef.current) return false;
          const current = docRef.current;
          const base = savedRef.current;
          const meta = cutsMetaRef.current;
          const body: Record<string, any> = {};
          if (projectId && meta && !same(current.cuts, base.cuts)) {
            body.cuts = { revision: meta.revision, segments: current.cuts };
          }
          if (!same(current.beats, base.beats)) body.beats = { beat_times: uniqueTimes(current.beats) };
          if (!same(current.sections, base.sections)) body.sections = { sections: current.sections };
          if (!same(current.lyrics, base.lyrics)) body.lyrics = { lyrics: current.lyrics };
          if (!same(marksPayload(current.clips), marksPayload(base.clips))) {
            body.marks = { clips: marksPayload(current.clips) };
          }
          if (projectId) {
            const clipEdits = collectEdits(base.clips, current.clips);
            if (clipEdits.length) {
              body.clips = clipEdits;
              body.job_id = selected.id;
            }
          }
          if (!Object.keys(body).length) break;
          if (mounted.current) setSaveState("saving");

          const markSaved = (keys: string[]) => {
            const next = { ...savedRef.current };
            if (keys.includes("cuts")) next.cuts = current.cuts;
            if (keys.includes("beats")) next.beats = current.beats;
            if (keys.includes("sections")) next.sections = current.sections;
            if (keys.includes("lyrics")) next.lyrics = current.lyrics;
            if (keys.includes("clips")) {
              next.clips = current.clips.map((clip, index) => ({
                ...clip,
                marks: next.clips[index]?.marks || [],
                comment: next.clips[index]?.comment || "",
                locked: Boolean(next.clips[index]?.locked),
              }));
            }
            if (keys.includes("marks")) {
              next.clips = next.clips.map((clip, index) => ({
                ...clip,
                marks: current.clips[index]?.marks || [],
                comment: current.clips[index]?.comment || "",
                locked: Boolean(current.clips[index]?.locked),
              }));
            }
            setBaseline(next);
          };

          if (projectId) {
            if (revisionStaleRef.current && body.cuts) {
              await refreshCutRevision(base.cuts);
              body.cuts.revision = cutsMetaRef.current?.revision;
            }
            const url = `${projectBase(projectId)}/edits`;
            let response: { ok: boolean; cuts?: CutsPayload; revision?: number };
            try {
              response = await request(url, "PUT", body, !mounted.current);
            } catch (err) {
              // View preferences also advance the project revision. Retry only if
              // the stored cuts are still the ones this editor last saved.
              if (!(err instanceof EditorError) || err.status !== 409 || !body.cuts) throw err;
              await refreshCutRevision(base.cuts);
              body.cuts.revision = cutsMetaRef.current?.revision;
              response = await request(url, "PUT", body, !mounted.current);
            }
            markSaved(Object.keys(body));
            if (body.clips && mounted.current) setEditedVisuals(true);
            if (body.cuts) {
              if (response?.cuts && Array.isArray(response.cuts.segments)) {
                setCutsPayload(response.cuts);
              } else {
                revisionStaleRef.current = true;
                await refreshCutRevision(current.cuts);
              }
            } else if (response?.cuts && Array.isArray(response.cuts.segments)) {
              setCutsPayload(response.cuts);
            }
          } else {
            if (body.beats) {
              await saveReviewBeats(selected.id, body.beats.beat_times);
              markSaved(["beats"]);
            }
            if (body.sections) {
              await saveReviewSections(selected.id, body.sections.sections);
              markSaved(["sections"]);
            }
            if (body.lyrics) {
              await saveReviewLyrics(selected.id, body.lyrics.lyrics);
              markSaved(["lyrics"]);
            }
            if (body.marks) {
              await saveReviewMarks(selected.id, body.marks.clips);
              markSaved(["marks"]);
            }
          }
          if (dragRef.current?.moved) break;
        }
        saveFailedRef.current = false;
        if (mounted.current) {
          setSaveState("saved");
          setSaveError("");
          if (saveError) setFailedCuts([]);
        }
        return true;
      } catch (err) {
        saveFailedRef.current = true;
        if (mounted.current) {
          setSaveState("failed");
          setSaveError(errorText(err, "保存失敗"));
          locateErrorCuts(err);
        }
        return false;
      }
    };

    const promise = run();
    savingRef.current = promise;
    try {
      return await promise;
    } finally {
      if (savingRef.current === promise) savingRef.current = null;
    }
  }

  const autoSaveDirty = draftDirty || Boolean(projectId && planDirty);
  useEffect(() => {
    if (!autoSaveDirty || readOnly || busy || dragging || saveState === "failed" || loading) return;
    const timer = window.setTimeout(() => {
      if (!dragRef.current) void latest.current.saveAll(false);
    }, 900);
    return () => window.clearTimeout(timer);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [doc, saved, autoSaveDirty, readOnly, busy, dragging, saveState, loading]);

  useEffect(() => {
    const onLeave = (event: BeforeUnloadEvent) => {
      if (!latest.current?.dirty) return;
      event.preventDefault();
      event.returnValue = "";
    };
    window.addEventListener("beforeunload", onLeave);
    return () => window.removeEventListener("beforeunload", onLeave);
  }, []);

  useEffect(() => {
    mounted.current = true;
    const video = videoRef.current;
    return () => {
      mounted.current = false;
      video?.pause();
      videoRef.current?.pause();
      if (dragRef.current) window.clearTimeout(dragRef.current.timer);
      const state = latest.current;
      if (state?.autoSaveDirty && !readOnlyRef.current && !saveFailedRef.current) {
        void state.saveAll(false);
      }
    };
  }, []);

  const workflowSave = useRef<() => Promise<boolean>>(async () => true);
  workflowSave.current = async () => {
    if (!dirty && !savingRef.current) return true;
    if (readOnly) return !dirty;
    const ok = await saveAll(true);
    if (!ok) throw new Error("人工審核的修改尚未保存，請查看頁面上的錯誤說明。");
    return true;
  };
  useEffect(() => {
    if (!projectId) return;
    return registerSaver(() => workflowSave.current());
  }, [projectId]);
  useEffect(() => {
    if (!projectId) return;
    setSaveStatus(saveState === "failed" ? "保存失敗" : dirty || saveState === "saving" ? "保存中" : "已保存");
  }, [projectId, saveState, dirty]);
  useEffect(() => () => setSaveStatus(""), []);

  // ---------- Playback ----------

  function paintPlayhead(time: number, shouldFollow = false) {
    const state = latest.current;
    const total = Number(state?.duration || 0);
    const width = Number(state?.trackWidth || 0);
    const value = total > 0 ? clamp(time, 0, total) : Math.max(0, time);
    currentTime.current = value;
    const x = timeToX(value, total, width);
    if (playheadRef.current) playheadRef.current.style.transform = `translate3d(${x}px, 0, 0)`;
    if (overviewPlayheadRef.current) {
      const overview = overviewPlayheadRef.current.parentElement;
      const overviewWidth = overview?.clientWidth || 0;
      overviewPlayheadRef.current.style.transform = `translate3d(${timeToX(value, total, overviewWidth)}px, 0, 0)`;
    }
    if (timeRef.current) timeRef.current.textContent = timecode(value, state?.frameRate || 30);
    const scroller = scrollRef.current;
    if (shouldFollow && state?.follow && scroller && !panRef.current && !scrubRef.current && scrubRef.current !== 0) {
      const visible = scroller.clientWidth - LABEL_WIDTH;
      if (x > scroller.scrollLeft + visible - 36 || x < scroller.scrollLeft) {
        scroller.scrollLeft = Math.max(0, x - visible * 0.1);
      }
    }
  }

  function stopReverse() {
    reverseRef.current = 0;
  }

  function pause() {
    stopReverse();
    videoRef.current?.pause();
    setPlaying(false);
    const video = videoRef.current;
    paintPlayhead(
      video && video.readyState >= 1 && !pendingFilmRestore.current
        ? timeMapping.current.toTimeline(video.currentTime)
        : currentTime.current,
    );
  }

  function openSourcePreview(material: Material) {
    if (!sourcePreview) {
      const video = videoRef.current;
      sourceReturn.current =
        video && video.readyState >= 1 && !pendingFilmRestore.current
          ? video.currentTime
          : timeMapping.current.toFilm(currentTime.current);
    }
    pause();
    setSourcePreview(material);
  }

  function closeSourcePreview() {
    const savedTime = sourceReturn.current;
    sourceReturn.current = null;
    setSourcePreview(null);
    if (savedTime == null) return;
    const video = videoRef.current;
    if (video && video.readyState >= 1 && !pendingFilmRestore.current) {
      try {
        if (Math.abs(video.currentTime - savedTime) > 0.001) video.currentTime = savedTime;
      } catch {
        // Metadata may not be available yet.
      }
    }
    paintPlayhead(timeMapping.current.toTimeline(savedTime));
  }

  function play(rate = 1) {
    const video = videoRef.current;
    if (!video) return;
    stopReverse();
    setSourcePreview(null);
    const mediaEnd = Number.isFinite(video.duration) && video.duration > 0 ? video.duration : duration;
    if (video.ended || (video.currentTime >= mediaEnd - 0.03 && mediaEnd > 0)) video.currentTime = 0;
    video.playbackRate = rate;
    const report = () => {
      if (mounted.current) setError("無法播放影片，請確認成片是否可用。");
    };
    void video.play().catch((err) => {
      if (!mounted.current || (err instanceof Error && err.name === "AbortError")) return;
      if (err instanceof Error && err.name === "NotAllowedError") {
        report();
        return;
      }
      // Retry once with the project film endpoint before reporting a missing film.
      if (projectId && !filmFallback && !noFilm && !previousFilmId) {
        retryPlay.current = true;
        setFilmFallback(true);
        return;
      }
      report();
    });
  }

  function togglePlay() {
    const video = videoRef.current;
    if (!video) return;
    if (!video.paused || reverseRef.current) pause();
    else play(1);
  }

  function seekTo(time: number) {
    if (!Number.isFinite(time)) return;
    const next = clamp(time, 0, duration || Math.max(0, time));
    let filmTime = timeMapping.current.toFilm(next);
    const video = videoRef.current;
    if (video) {
      if (video.readyState >= 1 && Number.isFinite(video.duration) && video.duration > 0) {
        filmTime = Math.min(filmTime, video.duration);
      }
      try {
        video.currentTime = filmTime;
      } catch {
        // Metadata may not be available yet.
      }
    }
    if (pendingFilmRestore.current) {
      pendingFilmRestore.current = {
        ...pendingFilmRestore.current,
        filmTime,
        timelineTime: next,
        segments: [],
      };
    }
    if (sourcePreview) sourceReturn.current = filmTime;
    paintPlayhead(next);
  }

  useEffect(() => {
    const video = videoRef.current;
    if (!video) return;
    let raf = 0;
    let vfc = 0;
    let last = performance.now();
    const media = video as HTMLVideoElement & {
      requestVideoFrameCallback?: (callback: () => void) => number;
      cancelVideoFrameCallback?: (handle: number) => void;
    };

    const tick = (now: number) => {
      raf = 0;
      if (reverseRef.current) {
        const elapsed = Math.max(0, (now - last) / 1000);
        const next = Math.max(0, currentTime.current - elapsed * reverseRef.current);
        video.currentTime = timeMapping.current.toFilm(next);
        paintPlayhead(next, true);
        if (next <= 0) {
          reverseRef.current = 0;
          setPlaying(false);
        }
      } else if (!pendingFilmRestore.current) {
        paintPlayhead(timeMapping.current.toTimeline(video.currentTime), !video.paused);
      }
      last = now;
      if (!video.paused || reverseRef.current) raf = window.requestAnimationFrame(tick);
    };
    const start = () => {
      if (!raf) {
        last = performance.now();
        raf = window.requestAnimationFrame(tick);
      }
    };
    const onVideoFrame = () => {
      vfc = 0;
      if (!reverseRef.current && !pendingFilmRestore.current) {
        paintPlayhead(timeMapping.current.toTimeline(video.currentTime), !video.paused);
      }
      if (!video.paused && media.requestVideoFrameCallback) {
        vfc = media.requestVideoFrameCallback(onVideoFrame);
      }
    };
    const sync = () => {
      if (!reverseRef.current && !pendingFilmRestore.current) {
        paintPlayhead(timeMapping.current.toTimeline(video.currentTime));
      }
    };
    const onPlay = () => {
      setPlaying(true);
      start();
      if (media.requestVideoFrameCallback && !vfc) vfc = media.requestVideoFrameCallback(onVideoFrame);
    };
    const onPause = () => {
      if (!reverseRef.current) setPlaying(false);
      sync();
    };
    const onEnded = () => {
      setPlaying(false);
      sync();
    };
    const reverse = () => start();
    video.addEventListener("play", onPlay);
    video.addEventListener("playing", onPlay);
    video.addEventListener("pause", onPause);
    video.addEventListener("ended", onEnded);
    video.addEventListener("seeked", sync);
    video.addEventListener("timeupdate", sync);
    video.addEventListener("loadedmetadata", sync);
    video.addEventListener("review-reverse", reverse);
    if (!video.paused) onPlay();
    return () => {
      window.cancelAnimationFrame(raf);
      if (vfc && media.cancelVideoFrameCallback) media.cancelVideoFrameCallback(vfc);
      video.removeEventListener("play", onPlay);
      video.removeEventListener("playing", onPlay);
      video.removeEventListener("pause", onPause);
      video.removeEventListener("ended", onEnded);
      video.removeEventListener("seeked", sync);
      video.removeEventListener("timeupdate", sync);
      video.removeEventListener("loadedmetadata", sync);
      video.removeEventListener("review-reverse", reverse);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [selected?.id, Boolean(review)]);

  useLayoutEffect(() => {
    paintPlayhead(currentTime.current);
    const anchor = zoomAnchor.current;
    if (anchor && scrollRef.current) {
      scrollRef.current.scrollLeft = Math.max(0, timeToX(anchor.time, duration, trackWidth) - anchor.offset);
      zoomAnchor.current = null;
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [trackWidth, duration, review, hidden]);

  function reverse() {
    const video = videoRef.current;
    if (!video) return;
    setSourcePreview(null);
    const next = reverseRef.current ? Math.min(8, reverseRef.current * 2) : 1;
    reverseRef.current = next;
    video.pause();
    setPlaying(true);
    video.dispatchEvent(new Event("review-reverse"));
  }

  // ---------- Rendered film snapshot ----------

  function storeSnapshot(next: RenderedSnapshot | null) {
    renderedSnapshotRef.current = next;
    setRenderedSnapshot(next);
    writeStored("local", snapshotKey, next);
  }

  const activeFilmId = previousFilmId || selected?.id || "";

  useEffect(() => {
    if (!selected || !review || !projectLoaded || renderedSnapshotRef.current) return;
    if (!hasFilm) return;
    let snapshot: RenderedSnapshot | null = null;
    if (previousFilmId) {
      snapshot = readStored<RenderedSnapshot>(
        "local",
        `amv.review.rendered.${projectId}.${previousFilmId}`,
      );
    }
    if (!snapshot) snapshot = readStored<RenderedSnapshot>("local", snapshotKey);
    if (snapshot && (!snapshot.doc || !Array.isArray(snapshot.doc.cuts) || !Array.isArray(snapshot.doc.clips))) {
      snapshot = null;
    }
    if (snapshot && snapshot.jobId !== activeFilmId) snapshot = null;

    const job = project?.job || selected;
    const backendPending = Boolean(
      project?.render_pending || cutsMeta?.pending || materialsPending || previousFilmId,
    );
    const restored = restoreOnMount.current;
    const completedRender = Boolean(
      (snapshot?.awaitingRender || restored) &&
        job.status === "succeeded" &&
        !job.error &&
        !project?.render_pending,
    );

    if (!snapshot || completedRender) {
      snapshot = { jobId: activeFilmId, doc: compactSnapshot(savedRef.current) };
    } else if (!backendPending && !isActiveJob(job)) {
      // A clean server state means the current timeline was rendered, unless
      // only local annotation changes remain (the backend does not flag those).
      const currentDoc = compactSnapshot(savedRef.current);
      const withoutAnnotations = (d: Doc) => ({
        ...compactSnapshot(d),
        clips: d.clips.map((clip) => {
          const value = comparableClip(clip);
          delete value.marks;
          delete value.comment;
          delete value.locked;
          return value;
        }),
      });
      if (!same(withoutAnnotations(snapshot.doc), withoutAnnotations(currentDoc))) {
        snapshot = { jobId: activeFilmId, doc: currentDoc };
      }
    }

    if (snapshot.awaitingRender && !isActiveJob(job)) {
      snapshot = { ...snapshot, awaitingRender: false };
    }
    storeSnapshot(snapshot);

    if (restored) {
      // The restored film time refers to the film that was playing before rendering.
      const failed = Boolean(job.error) || job.status === "failed";
      const filmTime = failed || isActiveJob(job)
        ? restored.filmTime
        : mapFilmTime(restored.filmTime, restored.segments || [], filmSegments(snapshot.doc));
      const timeline = mapFilmTime(filmTime, filmSegments(snapshot.doc), filmSegments(docRef.current));
      pendingFilmRestore.current = {
        filmTime,
        timelineTime: timeline,
        segments: [],
        resume: false,
        rate: 1,
      };
      paintPlayhead(timeline);
      const video = videoRef.current;
      if (video && video.readyState >= 1) {
        try {
          video.currentTime = Number.isFinite(video.duration) ? Math.min(filmTime, video.duration) : filmTime;
        } catch {
          // Restore again when metadata becomes available.
        }
        pendingFilmRestore.current = null;
      }
      if (!isActiveJob(job)) {
        restoreOnMount.current = null;
        writeStored("session", restoreKey, null);
      }
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [review, projectLoaded, hasFilm, activeFilmId]);

  const renderedCuts = renderedSnapshot?.doc.cuts;
  const renderedClips = renderedSnapshot?.doc.clips;
  useMemo(() => {
    const rendered = renderedSnapshot && hasFilm ? filmSegments(renderedSnapshot.doc) : [];
    const edited = filmSegments(doc);
    const identical =
      !rendered.length ||
      same(
        rendered.map((segment) => [segment.start, segment.end]),
        edited.map((segment) => [segment.start, segment.end]),
      );
    timeMapping.current = identical
      ? { toFilm: (time: number) => time, toTimeline: (time: number) => time }
      : {
          toFilm: (time: number) => mapFilmTime(time, edited, rendered),
          toTimeline: (time: number) => mapFilmTime(time, rendered, edited),
        };
    return null;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [renderedSnapshot, renderedCuts, renderedClips, cuts, clips, hasFilm]);

  useLayoutEffect(() => {
    const video = videoRef.current;
    if (!video || video.readyState < 1 || pendingFilmRestore.current || reverseRef.current) return;
    // Reflect edited cut boundaries on the timeline without touching the playing film.
    paintPlayhead(timeMapping.current.toTimeline(video.currentTime));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [cuts, renderedSnapshot]);

  const pendingTimeline = useMemo(() => {
    const pendingCuts = new Set<string>();
    const pendingClips = new Set<number>();
    if (!renderedSnapshot || !hasFilm) return { pendingCuts, pendingClips, any: false };
    const base = renderedSnapshot.doc;
    const baseCuts = new Map(base.cuts.map((cut) => [cut.id, cut]));
    cuts.forEach((cut) => {
      const original = baseCuts.get(cut.id);
      if (!original || !same(comparableCut(original), comparableCut(cut))) pendingCuts.add(cut.id);
    });
    const baseClips = new Map<string, ReviewClip>();
    base.clips.forEach((clip, index) => {
      baseClips.set((clip as Clip).segment_id || `index_${index}`, clip);
    });
    clips.forEach((clip, index) => {
      const key = (clip as Clip).segment_id || `index_${index}`;
      const original = baseClips.get(key);
      if (!original || !same(comparableClip(original), comparableClip(clip))) pendingClips.add(index);
    });
    const any =
      pendingCuts.size > 0 ||
      pendingClips.size > 0 ||
      cuts.length !== base.cuts.length ||
      clips.length !== base.clips.length ||
      !same(beats, base.beats) ||
      !same(sections, base.sections) ||
      !same(lyrics, base.lyrics);
    return { pendingCuts, pendingClips, any };
  }, [renderedSnapshot, hasFilm, cuts, clips, beats, sections, lyrics]);

  const pendingRender = Boolean(
    hasFilm &&
      (project?.render_pending ||
        editedVisuals ||
        dirty ||
        cutsPending ||
        materialsPending ||
        previousFilmId ||
        pendingTimeline.any),
  );

  function currentFilmTime(): number {
    if (pendingFilmRestore.current) return pendingFilmRestore.current.filmTime;
    if (sourcePreview && sourceReturn.current != null) return sourceReturn.current;
    const video = videoRef.current;
    if (video && video.readyState >= 1) return video.currentTime;
    return timeMapping.current.toFilm(currentTime.current);
  }

  async function acceptRenderedFilm(updated: Project | null) {
    if (!selected || renderSyncing.current) return;
    renderSyncing.current = true;
    try {
      const [payload, cutPayload] = await Promise.all([
        fetchReview(selected.id),
        projectId ? request<CutsPayload>(`${projectBase(projectId)}/cuts`) : Promise.resolve(null),
      ]);
      if (!mounted.current) return;
      const next = docFromReview(payload, cutPayload?.segments);
      const video = videoRef.current;
      const filmTime = currentFilmTime();
      const previousSegments = renderedSnapshotRef.current
        ? filmSegments(renderedSnapshotRef.current.doc)
        : filmSegments(docRef.current);
      const resume = Boolean(video && !video.paused && !video.ended && !sourcePreview);
      const rate = video?.playbackRate || 1;
      const local = latest.current;
      const hasUnsaved = Boolean(local?.dirty || savingRef.current || dragRef.current);

      if (!hasUnsaved) {
        setReview(payload);
        setCutsPayload(cutPayload);
        setCurrentDoc(next);
        setBaseline(next);
        past.current = [];
        future.current = [];
        groupRef.current = null;
        historyChanged();
        repairSelection(next);
      }
      const nextFilmId = updated?.film_job_id || selected.id;
      const snapshot = { jobId: nextFilmId, doc: compactSnapshot(next) };
      storeSnapshot(snapshot);
      const mapped = mapFilmTime(filmTime, previousSegments, filmSegments(next));
      const timeline = mapFilmTime(
        mapped,
        filmSegments(next),
        filmSegments(hasUnsaved ? docRef.current : next),
      );
      pendingFilmRestore.current = {
        filmTime: mapped,
        timelineTime: timeline,
        segments: [],
        resume,
        rate,
      };
      if (sourcePreview) sourceReturn.current = mapped;
      stopReverse();
      paintPlayhead(timeline);
      if (updated) {
        setProject(updated);
      }
      setEditedVisuals(false);
      setMaterialsPending(false);
      setFilmFallback(false);
      lastAcceptedRender.current = Date.now();
      filmVersion.current = `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
      setFilmRevision((value) => value + 1);
      restoreOnMount.current = null;
      writeStored("session", restoreKey, null);
      void loadMaterials();
    } catch (err) {
      if (mounted.current) setError(errorText(err, "讀取新成片失敗"));
    } finally {
      renderSyncing.current = false;
    }
  }

  async function observeProject(updated: Project) {
    if (!mounted.current || !selected) return;
    const job = updated.job;
    if (!job || job.id !== selected.id) return;
    if (isActiveJob(job)) {
      renderWatch.current = true;
      return;
    }
    const wasActive = renderWatch.current;
    const awaiting = Boolean(renderedSnapshotRef.current?.awaitingRender || restoreOnMount.current);
    if (!wasActive && !awaiting) return;
    // The initial snapshot effect handles a restoration from a previous visit.
    if (restoreOnMount.current && !renderedSnapshotRef.current && hasFilm) return;
    renderWatch.current = false;

    if (job.status === "succeeded" && !job.error && (updated.has_film || updated.film_job_id)) {
      // A failed rerender keeps the previous film and reports an error.
      await acceptRenderedFilm(updated);
    } else {
      setProject(updated);
      if (renderedSnapshotRef.current?.awaitingRender) {
        storeSnapshot({ ...renderedSnapshotRef.current, awaitingRender: false });
      }
      restoreOnMount.current = null;
      writeStored("session", restoreKey, null);
    }
  }

  const observeRef = useRef(observeProject);
  observeRef.current = observeProject;
  const acceptRenderedFilmRef = useRef(acceptRenderedFilm);
  acceptRenderedFilmRef.current = acceptRenderedFilm;

  useEffect(() => {
    if (!selected) return;
    if (isActiveJob(selected)) {
      renderWatch.current = true;
    }
    if (!projectId) {
      if (!isActiveJob(selected) && renderWatch.current) {
        renderWatch.current = false;
        if (selected.status === "succeeded" && !selected.error) void acceptRenderedFilm(null);
      }
      return;
    }
    if (!renderWatch.current && !restoreOnMount.current && !renderedSnapshotRef.current?.awaitingRender) return;
    let cancelled = false;
    const poll = () => {
      void getProject(projectId)
        .then((value) => {
          if (!cancelled) return observeRef.current(value);
        })
        .catch(() => undefined);
    };
    poll();
    const timer = window.setInterval(() => {
      if (!renderWatch.current && !restoreOnMount.current && !renderedSnapshotRef.current?.awaitingRender) {
        window.clearInterval(timer);
        return;
      }
      poll();
    }, 1500);
    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [selected?.id, selected?.status, selected?.error, projectId, projectLoaded, renderedSnapshot?.awaitingRender, renderPolling]);

  // The parent already refreshes the project. Use its job data to detect a
  // render that finished between refreshes without adding idle polling.
  const parentJob = selected as (JobRecord & { render_pending?: boolean; analysis_only?: boolean }) | null;
  const parentRenderState = `${selected?.id || ""}:${parentJob?.render_pending ?? ""}:${parentJob?.analysis_only ?? ""}`;
  const previousParentRender = useRef<{ id: string; pending?: boolean; analysisOnly?: boolean } | null>(null);
  useEffect(() => {
    if (!projectId || !selected) return;
    const next = {
      id: selected.id,
      pending: parentJob?.render_pending,
      analysisOnly: parentJob?.analysis_only,
    };
    const before = previousParentRender.current;
    previousParentRender.current = next;
    if (!before || before.id !== next.id || renderWatch.current || renderSyncing.current) return;
    const completed =
      (before.pending === true && next.pending === false) ||
      (before.analysisOnly === true && next.analysisOnly === false);
    if (!completed || selected.status !== "succeeded" || selected.error) return;
    if (Date.now() - lastAcceptedRender.current < 12000) return;
    let cancelled = false;
    void getProject(projectId)
      .then((value) => {
        if (cancelled || !mounted.current || renderWatch.current || renderSyncing.current) return;
        if (value.job?.status === "succeeded" && !value.job.error && (value.has_film || value.film_job_id)) {
          return acceptRenderedFilmRef.current(value);
        }
      })
      .catch(() => undefined);
    return () => {
      cancelled = true;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [parentRenderState, projectId]);

  // ---------- Layout and preferences ----------

  useEffect(() => {
    const scroller = scrollRef.current;
    const stage = stageRef.current;
    const measure = () => {
      if (scroller) {
        const width = scroller.clientWidth;
        setViewport((old) =>
          old.width === width && old.height === window.innerHeight ? old : { width, height: window.innerHeight },
        );
      }
      if (stage) setStageWidth(stage.clientWidth);
    };
    measure();
    const observer = new ResizeObserver(measure);
    if (scroller) observer.observe(scroller);
    if (stage) observer.observe(stage);
    window.addEventListener("resize", measure);
    return () => {
      observer.disconnect();
      window.removeEventListener("resize", measure);
    };
  }, [review, selected?.id]);

  const editorState = useMemo<EditorState>(
    () => ({
      ...initial,
      zoom: Number(effectiveZoom.toFixed(3)),
      fit,
      snapping,
      follow,
      hidden_tracks: hidden,
      locked_tracks: lockedTracks,
      timeline_height: timelineHeight,
      preview_height: previewHeight,
    }),
    [initial, effectiveZoom, fit, snapping, follow, hidden, lockedTracks, timelineHeight, previewHeight],
  );
  const editorCallback = useRef(onEditorStateChange);
  editorCallback.current = onEditorStateChange;

  useEffect(() => {
    if (!editorChanged.current || readOnly) return;
    const timer = window.setTimeout(() => editorCallback.current?.(editorState), 400);
    return () => window.clearTimeout(timer);
  }, [editorState, readOnly]);

  function markViewChanged() {
    editorChanged.current = true;
  }

  function setZoomValue(value: number, clientX?: number) {
    if (!duration) return;
    markViewChanged();
    const min = Math.min(fitZoom, 2);
    const next = clamp(value, Math.max(0.1, min), 240);
    const scroller = scrollRef.current;
    if (scroller) {
      const rect = scroller.getBoundingClientRect();
      let offset: number;
      let time: number;
      if (clientX != null) {
        offset = clamp(clientX - rect.left - LABEL_WIDTH, 0, scroller.clientWidth - LABEL_WIDTH);
        time = ((scroller.scrollLeft + offset) / trackWidth) * duration;
      } else {
        time = currentTime.current;
        offset = timeToX(time, duration, trackWidth) - scroller.scrollLeft;
        if (offset < 0 || offset > scroller.clientWidth - LABEL_WIDTH) {
          offset = (scroller.clientWidth - LABEL_WIDTH) / 2;
        }
      }
      zoomAnchor.current = { time, offset };
    }
    setFit(false);
    setZoom(next);
  }

  function fitTimeline() {
    markViewChanged();
    setFit(true);
    zoomAnchor.current = null;
    if (scrollRef.current) scrollRef.current.scrollLeft = 0;
  }

  function toggleTrack(list: "hidden" | "locked", track: TrackId) {
    markViewChanged();
    const setter = list === "hidden" ? setHidden : setLockedTracks;
    setter((items) => (items.includes(track) ? items.filter((item) => item !== track) : [...items, track]));
  }

  const wheelZoom = useRef<number | null>(null);
  useEffect(() => {
    const node = scrollNode;
    if (!node) return;
    const onWheel = (event: WheelEvent) => {
      const state = latest.current;
      const unit = event.deltaMode === 1 ? 16 : event.deltaMode === 2 ? node.clientHeight : 1;
      const deltaX = event.deltaX * unit;
      const deltaY = event.deltaY * unit;
      if (event.shiftKey) {
        event.preventDefault();
        node.scrollLeft += deltaY || deltaX;
      } else if (event.altKey) {
        event.preventDefault();
        node.scrollTop += deltaY || deltaX;
      } else if (!event.ctrlKey && !event.metaKey && Math.abs(deltaX) > Math.abs(deltaY)) {
        event.preventDefault();
        node.scrollLeft += deltaX;
      } else {
        const delta = deltaY || (event.ctrlKey || event.metaKey ? deltaX : 0);
        if (!delta) return;
        event.preventDefault();
        const current = wheelZoom.current ?? state.effectiveZoom;
        const min = Math.max(0.1, Math.min(state.fitZoom, 2));
        const next = clamp(current * Math.exp(-clamp(delta, -300, 300) * 0.002), min, 240);
        if (Math.abs(next - current) < 0.000001) return;
        wheelZoom.current = next;
        state.setZoomValue(next, event.clientX);
      }
    };
    const onTouchMove = (event: TouchEvent) => {
      if ((dragRef.current?.touch && dragRef.current.armed) || panRef.current) event.preventDefault();
    };
    node.addEventListener("wheel", onWheel, { passive: false });
    node.addEventListener("touchmove", onTouchMove, { passive: false });
    return () => {
      node.removeEventListener("wheel", onWheel);
      node.removeEventListener("touchmove", onTouchMove);
    };
  }, [scrollNode]);

  useLayoutEffect(() => {
    wheelZoom.current = null;
  });

  useEffect(() => {
    const node = scrollNode;
    if (!node) return;
    type Pan = {
      pointerId: number;
      startX: number;
      startY: number;
      left: number;
      timer: number;
      active: boolean;
      moved: boolean;
      originalTime: number | null;
    };
    let pan: Pan | null = null;
    let suppressPanClick = false;
    let clickTimer = 0;

    const finish = () => {
      if (!pan) return;
      window.clearTimeout(pan.timer);
      if (pan.active) {
        suppressPanClick = true;
        window.clearTimeout(clickTimer);
        clickTimer = window.setTimeout(() => {
          suppressPanClick = false;
        }, 350);
      }
      pan = null;
      panRef.current = false;
      node.classList.remove("panning");
    };

    const down = (event: PointerEvent) => {
      suppressPanClick = false;
      if (pan) finish();
      const middle = event.button === 1;
      if (event.button !== 0 && !middle) return;
      const target = event.target as HTMLElement | null;
      if (!target?.closest(".re-lane")) return;
      if (target.closest(".re-label, .re-handle, .re-playhead, button, input, select, textarea")) return;
      if (latest.current?.tool === "razor" && target.closest(".re-cut, .re-clip")) return;
      const lyric = target.closest(".re-lyric");
      if (lyric && latest.current?.canEdit("lyrics")) return;

      const ruler = Boolean(target.closest(".re-row-ruler"));
      const session: Pan = {
        pointerId: event.pointerId,
        startX: event.clientX,
        startY: event.clientY,
        left: node.scrollLeft,
        timer: 0,
        active: false,
        moved: false,
        originalTime: ruler ? currentTime.current : null,
      };
      pan = session;
      const activate = () => {
        if (pan !== session) return;
        if (dragRef.current) {
          finish();
          return;
        }
        session.active = true;
        panRef.current = true;
        if (scrubRef.current === session.pointerId) {
          scrubRef.current = null;
          if (session.originalTime != null) latest.current.seekTo(session.originalTime);
        }
        node.classList.add("panning");
        window.getSelection()?.removeAllRanges();
      };
      if (middle) {
        event.preventDefault();
        activate();
      } else {
        session.timer = window.setTimeout(activate, 350);
      }
    };

    const move = (event: PointerEvent) => {
      if (!pan || event.pointerId !== pan.pointerId) return;
      if (event.pointerType === "mouse" && event.buttons === 0) {
        finish();
        return;
      }
      const dx = event.clientX - pan.startX;
      const dy = event.clientY - pan.startY;
      if (!pan.active) {
        if (Math.hypot(dx, dy) > 6) finish();
        return;
      }
      event.preventDefault();
      event.stopPropagation();
      if (Math.abs(dx) > 2) pan.moved = true;
      node.scrollLeft = Math.max(0, pan.left - dx);
    };
    const up = (event: PointerEvent) => {
      if (pan && event.pointerId === pan.pointerId) finish();
    };
    const click = (event: MouseEvent) => {
      if (!suppressPanClick) return;
      suppressPanClick = false;
      event.preventDefault();
      event.stopPropagation();
    };
    const dragStart = (event: DragEvent) => {
      if (pan) event.preventDefault();
    };
    const blur = () => finish();

    node.addEventListener("pointerdown", down, true);
    window.addEventListener("pointermove", move, { passive: false, capture: true });
    window.addEventListener("pointerup", up, true);
    window.addEventListener("pointercancel", up, true);
    node.addEventListener("click", click, true);
    node.addEventListener("dragstart", dragStart, true);
    window.addEventListener("blur", blur);
    return () => {
      finish();
      window.clearTimeout(clickTimer);
      node.removeEventListener("pointerdown", down, true);
      window.removeEventListener("pointermove", move, true);
      window.removeEventListener("pointerup", up, true);
      window.removeEventListener("pointercancel", up, true);
      node.removeEventListener("click", click, true);
      node.removeEventListener("dragstart", dragStart, true);
      window.removeEventListener("blur", blur);
    };
  }, [scrollNode]);

  useEffect(() => {
    if (!menuOpen) return;
    const close = (event: PointerEvent) => {
      if (menuRef.current && !menuRef.current.contains(event.target as Node)) setMenuOpen(false);
    };
    window.addEventListener("pointerdown", close);
    return () => window.removeEventListener("pointerdown", close);
  }, [menuOpen]);

  function beginResize(event: ReactPointerEvent<HTMLDivElement>) {
    if (event.button !== 0) return;
    event.preventDefault();
    const startY = event.clientY;
    const startTimeline = timelineHeight;
    const startPreview = renderedPreviewHeight;
    const pointerId = event.pointerId;
    markViewChanged();
    const move = (e: PointerEvent) => {
      if (e.pointerId !== pointerId) return;
      const delta = e.clientY - startY;
      setTimelineHeight(clamp(startTimeline - delta, 160, 760));
      setPreviewHeight(clamp(startPreview + delta, 240, 1200));
    };
    const up = (e: PointerEvent) => {
      if (e.pointerId !== pointerId) return;
      window.removeEventListener("pointermove", move);
      window.removeEventListener("pointerup", up);
      window.removeEventListener("pointercancel", up);
    };
    window.addEventListener("pointermove", move);
    window.addEventListener("pointerup", up);
    window.addEventListener("pointercancel", up);
  }

  // ---------- Selection and editing ----------

  function select(next: Selection, open = true) {
    setSelection(next);
    if (next && open && autoInspector) setShowInspector(true);
  }

  const selectedCutIndex =
    selection?.kind === "cut"
      ? cuts.findIndex((cut) => cut.id === selection.id)
      : selection?.kind === "clip" || selection?.kind === "transition"
        ? cutForClip(doc, selection.index)
        : -1;
  const selectedCut = selectedCutIndex >= 0 ? cuts[selectedCutIndex] : null;
  const selectedClipIndex =
    selection?.kind === "clip" || selection?.kind === "transition"
      ? selection.index
      : selection?.kind === "cut" && selectedCut
        ? (clipsForCut(doc, selectedCut)[0] ?? -1)
        : -1;
  const current = selectedClipIndex >= 0 ? clips[selectedClipIndex] || null : null;

  useEffect(() => {
    if (!selected || selectedClipIndex < 0 || !review) {
      setCandidates([]);
      return;
    }
    let cancelled = false;
    const timer = window.setTimeout(() => {
      fetchReviewCandidates(selected.id, selectedClipIndex)
        .then((payload) => {
          if (!cancelled) setCandidates(payload.candidates || []);
        })
        .catch(() => {
          if (!cancelled) setCandidates([]);
        });
    }, 150);
    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
  }, [selected?.id, selectedClipIndex, current?.timeline_end, current?.video_id, current?.scene_id, review, reloadCount]);

  function trackFor(target: DragTarget): TrackId {
    switch (target.kind) {
      case "cut":
        return "cuts";
      case "beat":
        return "beats";
      case "section":
        return "sections";
      case "clip":
        return "clips";
      case "lyric":
        return "lyrics";
    }
  }

  function timelineTime(clientX: number): number {
    const scroller = scrollRef.current;
    if (!scroller || !duration) return 0;
    const rect = scroller.getBoundingClientRect();
    const x = clientX - rect.left - scroller.clientLeft + scroller.scrollLeft - LABEL_WIDTH;
    return clamp(x / trackWidth, 0, 1) * duration;
  }

  function snap(time: number, alt = false, exclude?: (anchor: Anchor) => boolean) {
    const list = exclude ? anchors.filter((anchor) => !exclude(anchor)) : anchors;
    return snapTime(time, list, snapping && !alt, effectiveZoom);
  }

  function moveBeatIn(currentDoc: Doc, from: number, to: number): { doc: Doc; time: number } {
    const index = currentDoc.beats.findIndex((beat) => Math.abs(beat - from) < 0.0005);
    if (index < 0) return { doc: currentDoc, time: from };
    const sorted = uniqueTimes(currentDoc.beats);
    const position = sorted.indexOf(currentDoc.beats[index]);
    const previous = position > 0 ? sorted[position - 1] : undefined;
    const following = position >= 0 && position < sorted.length - 1 ? sorted[position + 1] : undefined;
    const original = currentDoc.beats[index];
    let min = Math.max(0.041, previous != null ? previous + 0.041 : 0.041);
    let max = Math.min(duration - 0.041, following != null ? following - 0.041 : duration - 0.041);
    // Existing imported beats may already be closer than the preferred spacing.
    if (previous != null && original - previous < 0.041) min = Math.max(0.041, previous + 0.001);
    if (following != null && following - original < 0.041) max = Math.min(duration - 0.041, following - 0.001);
    const next = bounded(to, min, max, original);
    if (next === original) return { doc: currentDoc, time: original };
    const updated = [...currentDoc.beats];
    updated[index] = next;
    updated.sort((a, b) => a - b);
    return { doc: { ...currentDoc, beats: updated }, time: next };
  }

  function moveSectionIn(currentDoc: Doc, boundary: number, time: number): Doc {
    const items = currentDoc.sections;
    if (boundary <= 0 || boundary >= items.length) return currentDoc;
    const left = items[boundary - 1];
    const right = items[boundary];
    const min = Math.min(left.start + 0.4, right.start);
    const max = Math.max(right.end - 0.4, right.start);
    const next = bounded(time, min, max, right.start);
    if (next === right.start) return currentDoc;
    return {
      ...currentDoc,
      sections: items.map((item, index) => {
        if (index === boundary - 1) return { ...item, end: next };
        if (index === boundary) return { ...item, start: next };
        return item;
      }),
    };
  }

  function resizeLyricIn(currentDoc: Doc, index: number, edge: "start" | "end", time: number): Doc {
    const item = currentDoc.lyrics[index];
    if (!item) return currentDoc;
    const previous = currentDoc.lyrics[index - 1];
    const following = currentDoc.lyrics[index + 1];
    let next: number;
    if (edge === "start") {
      const min = previous ? Math.min(previous.end, item.start) : 0;
      const max = Math.max(item.start, item.end - 0.2);
      next = bounded(time, min, max, item.start);
      if (next === item.start) return currentDoc;
    } else {
      const min = Math.min(item.end, item.start + 0.2);
      const max = following ? Math.max(following.start, item.end) : duration;
      next = bounded(time, min, max, item.end);
      if (next === item.end) return currentDoc;
    }
    return {
      ...currentDoc,
      lyrics: currentDoc.lyrics.map((line, i) => (i === index ? { ...line, [edge]: next } : line)),
    };
  }

  function moveLyricIn(currentDoc: Doc, index: number, time: number, base: Doc = currentDoc): Doc {
    const item = base.lyrics[index];
    if (!item || !currentDoc.lyrics[index]) return currentDoc;
    const previous = base.lyrics[index - 1];
    const following = base.lyrics[index + 1];
    const length = item.end - item.start;
    const min = Math.max(0, previous ? Math.min(previous.end, item.start) : 0);
    const max = Math.max(min, following ? Math.max(following.start, item.end) - length : duration - length);
    const start = bounded(time, min, max, item.start);
    const end = start === item.start ? item.end : round(start + length);
    const current = currentDoc.lyrics[index];
    if (current.start === start && current.end === end) return currentDoc;
    return {
      ...currentDoc,
      lyrics: currentDoc.lyrics.map((line, i) => (i === index ? { ...line, start, end } : line)),
    };
  }

  function moveClipIn(currentDoc: Doc, boundary: number, time: number): Doc {
    const items = currentDoc.clips;
    const left = items[boundary - 1];
    const right = items[boundary];
    if (!left || !right || left.locked || right.locked) return currentDoc;
    const start = Number(left.timeline_start || 0);
    const end = Number(right.timeline_end || 0);
    const original = Number(left.timeline_end || 0);
    const next = bounded(
      time,
      Math.min(start + MIN_CUT, original),
      Math.max(end - MIN_CUT, original),
      original,
    );
    if (next === original) return currentDoc;
    return {
      ...currentDoc,
      clips: items.map((clip, index) => {
        if (index === boundary - 1) {
          const rate = Number(clip.playback_rate || 1);
          return { ...clip, timeline_end: next, source_duration: round((next - start) * rate) };
        }
        if (index === boundary) {
          const rate = Number(clip.playback_rate || 1);
          return { ...clip, timeline_start: next, source_duration: round((end - rate * 0 - next) * rate) };
        }
        return clip;
      }),
    };
  }

  function originalTime(target: DragTarget, currentDoc: Doc): number {
    switch (target.kind) {
      case "cut":
        return currentDoc.cuts[target.boundary]?.start ?? 0;
      case "beat":
        return target.time;
      case "section":
        return currentDoc.sections[target.boundary]?.start ?? 0;
      case "clip":
        return Number(currentDoc.clips[target.boundary]?.timeline_start || 0);
      case "lyric":
        return currentDoc.lyrics[target.index]?.[target.edge === "move" ? "start" : target.edge] ?? 0;
    }
  }

  function beginDrag(event: ReactPointerEvent<HTMLElement>, target: DragTarget, chosen?: Selection) {
    if (event.button !== 0) return;
    event.stopPropagation();
    if (chosen !== undefined) select(chosen);
    const track = trackFor(target);
    if (!canEdit(track)) return;
    if (target.kind === "cut") {
      const d = docRef.current;
      if (!projectId || cutLocked(d, target.boundary - 1) || cutLocked(d, target.boundary)) return;
    }
    if (target.kind === "beat" && !beatEdit) return;
    if (dragRef.current) finishDrag(true);
    const touch = event.pointerType === "touch";
    if (!touch) event.preventDefault();
    (document.activeElement as HTMLElement | null)?.blur?.();
    const original = originalTime(target, docRef.current);
    const session: DragSession = {
      pointerId: event.pointerId,
      target,
      touch,
      armed: !touch,
      moved: false,
      timer: 0,
      startX: event.clientX,
      startY: event.clientY,
      original,
      before: docRef.current,
      beat: target.kind === "beat" ? target.time : 0,
    };
    if (touch) {
      session.timer = window.setTimeout(() => {
        if (dragRef.current !== session) return;
        session.armed = true;
        setDragging(true);
      }, 350);
    }
    dragRef.current = session;
  }

  function applyDrag(session: DragSession, clientX: number, alt: boolean) {
    const delta = ((clientX - session.startX) / trackWidth) * duration;
    const raw = clamp(session.original + delta, 0, duration);
    const d = docRef.current;
    const target = session.target;
    let snapped = snap(raw, alt);
    if (target.kind === "beat") {
      snapped = snap(raw, alt, (anchor) => anchor.label === "拍點");
    }
    let time = snapped.time;
    let next = d;
    let actual = time;
    if (target.kind === "cut") {
      next = moveCut(d, target.boundary, time);
      actual = next.cuts[target.boundary]?.start ?? time;
    } else if (target.kind === "beat") {
      const moved = moveBeatIn(d, session.beat, time);
      next = moved.doc;
      session.beat = moved.time;
      actual = moved.time;
      setSelection({ kind: "beat", time: moved.time });
    } else if (target.kind === "section") {
      next = moveSectionIn(d, target.boundary, time);
      actual = next.sections[target.boundary]?.start ?? time;
    } else if (target.kind === "clip") {
      next = moveClipIn(d, target.boundary, time);
      actual = Number(next.clips[target.boundary]?.timeline_start ?? time);
    } else if (target.edge === "move") {
      const index = target.index;
      const item = session.before.lyrics[index];
      if (item) {
        const candidates: Anchor[] = [];
        d.sections.forEach((section) => {
          candidates.push({ time: section.start, label: "歌曲段落" }, { time: section.end, label: "歌曲段落" });
        });
        d.cuts.forEach((cut) => candidates.push({ time: cut.start, label: "畫面切點" }));
        d.beats.forEach((beat) => candidates.push({ time: beat, label: "拍點" }));
        d.lyrics.forEach((line, i) => {
          if (i !== index) {
            candidates.push({ time: line.start, label: "歌詞起點" }, { time: line.end, label: "歌詞終點" });
          }
        });
        const enabled = snapping && !alt;
        const length = item.end - item.start;
        snapped = snapTime(raw, candidates, enabled, effectiveZoom);
        const endSnap = snapTime(raw + length, candidates, enabled, effectiveZoom);
        if (
          endSnap.anchor &&
          (!snapped.anchor || Math.abs(endSnap.time - raw - length) < Math.abs(snapped.time - raw))
        ) {
          snapped = { time: round(endSnap.time - length), anchor: null };
        }
        next = moveLyricIn(d, index, snapped.time, session.before);
      }
      actual = next.lyrics[index]?.start ?? time;
    } else {
      next = resizeLyricIn(d, target.index, target.edge, time);
      actual = next.lyrics[target.index]?.[target.edge] ?? time;
    }
    time = actual;
    setCurrentDoc(next);
    setDragInfo({
      time,
      anchor: snapped.anchor && Math.abs(snapped.anchor.time - actual) < 0.001 ? snapped.anchor : null,
    });
  }

  function finishDrag(cancel = false) {
    const session = dragRef.current;
    if (!session) return;
    window.clearTimeout(session.timer);
    dragRef.current = null;
    if (session.moved || (session.touch && session.armed)) {
      suppressClick.current = true;
      window.setTimeout(() => {
        suppressClick.current = false;
      }, 350);
    }
    if (session.moved) {
      if (cancel) {
        setCurrentDoc(session.before);
        if (session.target.kind === "beat") setSelection({ kind: "beat", time: session.target.time });
      } else if (!same(session.before, docRef.current)) {
        groupRef.current = null;
        pushHistory(session.before);
        if (session.target.kind === "clip") void validateClips();
      }
    }
    setDragging(false);
    setDragInfo(null);
  }

  useEffect(() => {
    const move = (event: PointerEvent) => {
      const state = latest.current;
      if (scrubRef.current === event.pointerId) {
        event.preventDefault();
        state.seekTo(state.timelineTime(event.clientX));
        return;
      }
      const session = dragRef.current;
      if (!session || event.pointerId !== session.pointerId) return;
      const distance = Math.hypot(event.clientX - session.startX, event.clientY - session.startY);
      if (!session.armed) {
        if (distance > 8) {
          window.clearTimeout(session.timer);
          dragRef.current = null;
        }
        return;
      }
      if (!session.moved && distance < 4) return;
      event.preventDefault();
      if (!session.moved) {
        session.moved = true;
        setDragging(true);
      }
      const scroller = scrollRef.current;
      if (scroller) {
        const rect = scroller.getBoundingClientRect();
        if (event.clientX > rect.right - 24) scroller.scrollLeft += 16;
        else if (event.clientX < rect.left + LABEL_WIDTH + 24 && scroller.scrollLeft > 0) scroller.scrollLeft -= 16;
      }
      state.applyDrag(session, event.clientX, event.altKey);
    };
    const up = (event: PointerEvent) => {
      if (scrubRef.current === event.pointerId) {
        latest.current.seekTo(latest.current.timelineTime(event.clientX));
        scrubRef.current = null;
      }
      const session = dragRef.current;
      if (!session || event.pointerId !== session.pointerId) return;
      latest.current.finishDrag(event.type === "pointercancel");
    };
    window.addEventListener("pointermove", move, { passive: false });
    window.addEventListener("pointerup", up);
    window.addEventListener("pointercancel", up);
    return () => {
      window.removeEventListener("pointermove", move);
      window.removeEventListener("pointerup", up);
      window.removeEventListener("pointercancel", up);
    };
  }, []);

  useEffect(() => {
    if (readOnly && dragRef.current) finishDrag(true);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [readOnly]);

  function beginScrub(event: ReactPointerEvent<HTMLElement>) {
    if (event.button !== 0) return;
    event.preventDefault();
    event.stopPropagation();
    scrubRef.current = event.pointerId;
    setOpenTransition(null);
    seekTo(timelineTime(event.clientX));
  }

  function splitAt(time: number, track: "cuts" | "sections" = "cuts", useSnap = false, alt = false) {
    const d = docRef.current;
    if (!canEdit(track)) return;
    if (track === "sections") {
      const stamp = round(time);
      const index = d.sections.findIndex((item) => stamp >= item.start + 0.4 && stamp <= item.end - 0.4);
      if (index < 0) {
        setError("播放線太靠近歌曲段落邊界，請移到區間中間再分割。");
        return;
      }
      const item = d.sections[index];
      change(
        (value) => ({
          ...value,
          sections: [
            ...value.sections.slice(0, index),
            { ...item, end: stamp },
            { ...item, start: stamp },
            ...value.sections.slice(index + 1),
          ],
        }),
        "sections",
      );
      select({ kind: "section", index: index + 1 });
      return;
    }
    if (!projectId) {
      setError("請從專案管理開啟此專案，才能新增或合併畫面切點。");
      return;
    }
    const index = cutAt(d.cuts, time);
    const cut = d.cuts[index];
    if (!cut) return;
    if (cutLocked(d, index)) {
      setError("這段已鎖定，請先解除鎖定。");
      return;
    }
    let stamp = round(time);
    if (useSnap) {
      const candidate = snap(time, alt).time;
      if (candidate - cut.start >= MIN_CUT && cut.end - candidate >= MIN_CUT) stamp = candidate;
    }
    if (stamp - cut.start < MIN_CUT - 1e-6 || cut.end - stamp < MIN_CUT - 1e-6) {
      setError("分割後每段至少需要 0.8 秒，請把播放線移到段落中間。");
      return;
    }
    const id = newCutId(d.cuts);
    const right: CutSegment = {
      ...cut,
      id,
      start: stamp,
      origin: "manual",
      locked: false,
      preferred_video_id: null,
      preferred_scene_id: null,
      note: "",
    };
    change(
      (value) => ({
        ...value,
        cuts: [
          ...value.cuts.slice(0, index),
          { ...cut, end: stamp, origin: "manual" },
          right,
          ...value.cuts.slice(index + 1),
        ],
      }),
      "cuts",
    );
    select({ kind: "cut", id });
  }

  function splitSelected() {
    if (selection?.kind === "section") splitAt(currentTime.current, "sections");
    else splitAt(currentTime.current, "cuts");
  }

  function removeBoundary(boundary: number) {
    if (!projectId || !canEdit("cuts")) return;
    const d = docRef.current;
    if (boundary <= 0 || boundary >= d.cuts.length) {
      setError("歌曲開頭與結尾的邊界不能刪除。");
      return;
    }
    if (cutLocked(d, boundary - 1) || cutLocked(d, boundary)) {
      setError("相鄰段落已鎖定，請先解除鎖定。");
      return;
    }
    const left = d.cuts[boundary - 1];
    const right = d.cuts[boundary];
    const merged: CutSegment = {
      ...left,
      end: right.end,
      origin: "manual",
      note: [left.note, right.note].filter(Boolean).join("\n").slice(0, 500),
      preferred_video_id: left.preferred_video_id || right.preferred_video_id || null,
      preferred_scene_id: left.preferred_video_id
        ? (left.preferred_scene_id ?? null)
        : (right.preferred_scene_id ?? null),
    };
    change(
      (value) => ({
        ...value,
        cuts: [...value.cuts.slice(0, boundary - 1), merged, ...value.cuts.slice(boundary + 1)],
      }),
      "cuts",
    );
    select({ kind: "cut", id: merged.id });
  }

  function mergeNext() {
    const index = selectedCutIndex >= 0 ? selectedCutIndex : cutAt(cuts, currentTime.current);
    if (index < 0) return;
    if (index >= cuts.length - 1) {
      setError("最後一段沒有可合併的後段。");
      return;
    }
    removeBoundary(index + 1);
  }

  function addBeat() {
    if (!canEdit("beats")) return;
    const stamp = round(
      videoRef.current && !videoRef.current.paused
        ? timeMapping.current.toTimeline(videoRef.current.currentTime)
        : currentTime.current,
    );
    if (stamp <= 0.04 || (duration && stamp >= duration - 0.04)) return;
    if (docRef.current.beats.some((beat) => Math.abs(beat - stamp) <= 0.04)) {
      setError("這個位置附近已經有拍點。");
      return;
    }
    change((value) => ({ ...value, beats: uniqueTimes([...value.beats, stamp]) }), "beats");
    setSelection({ kind: "beat", time: stamp });
    if (hidden.includes("beats")) {
      markViewChanged();
      setHidden((items) => items.filter((item) => item !== "beats"));
    }
  }

  function deleteSelected() {
    if (!canEdit() || !selection) return;
    if (selection.kind === "beat") {
      const time = selection.time;
      if (change((value) => ({ ...value, beats: value.beats.filter((beat) => Math.abs(beat - time) > 0.0005) }), "beats")) {
        setSelection(null);
      }
      return;
    }
    if (selection.kind === "cut") {
      const index = cuts.findIndex((cut) => cut.id === selection.id);
      if (index < 0) return;
      if (selection.boundary != null) removeBoundary(selection.boundary);
      else if (index > 0) removeBoundary(index);
      else if (cuts.length > 1) removeBoundary(1);
      return;
    }
    if (selection.kind === "section" && selection.index > 0) {
      const index = selection.index;
      change((value) => {
        const left = value.sections[index - 1];
        const right = value.sections[index];
        if (!left || !right) return value;
        return {
          ...value,
          sections: [
            ...value.sections.slice(0, index - 1),
            { ...left, end: right.end },
            ...value.sections.slice(index + 1),
          ],
        };
      }, "sections");
      setSelection({ kind: "section", index: index - 1 });
    }
  }

  function moveSelectedBeat(from: number, to: number, group?: string) {
    const moved = moveBeatIn(docRef.current, from, to);
    if (change(() => moved.doc, "beats", group)) setSelection({ kind: "beat", time: moved.time });
  }

  function nudge(direction: number, shift: boolean) {
    if (!selection || !canEdit()) return;
    const step = (shift ? 5 : 1) / frameRate;
    const delta = direction * step;
    if (selection.kind === "beat") {
      moveSelectedBeat(selection.time, selection.time + direction * (shift ? 0.05 : 0.01));
    } else if (selection.kind === "cut" && projectId) {
      const index = cuts.findIndex((cut) => cut.id === selection.id);
      const boundary = selection.boundary ?? (index < cuts.length - 1 ? index + 1 : index);
      if (boundary > 0 && boundary < cuts.length) {
        change((value) => moveCut(value, boundary, value.cuts[boundary].start + delta), "cuts");
      }
    } else if (selection.kind === "section" && selection.index > 0) {
      const index = selection.index;
      change((value) => moveSectionIn(value, index, value.sections[index].start + delta), "sections");
    } else if (selection.kind === "clip") {
      const index = selection.index;
      if (projectId) {
        const cutIndex = cutForClip(doc, index);
        if (cutIndex >= 0 && cutIndex < cuts.length - 1) {
          change((value) => moveCut(value, cutIndex + 1, value.cuts[cutIndex + 1].start + delta), "cuts");
        }
      } else if (index < clips.length - 1) {
        change((value) => moveClipIn(value, index + 1, Number(value.clips[index].timeline_end) + delta), "clips");
      }
    } else if (selection.kind === "lyric") {
      const index = selection.index;
      change((value) => resizeLyricIn(value, index, "end", value.lyrics[index].end + delta), "lyrics");
    }
  }

  function updateCut(id: string, patch: Partial<CutSegment>, group?: string) {
    change((value) => {
      const index = value.cuts.findIndex((cut) => cut.id === id);
      if (index < 0) return value;
      if (cutLocked(value, index) && !("locked" in patch)) return value;
      return {
        ...value,
        cuts: value.cuts.map((cut) => (cut.id === id ? { ...cut, ...patch, origin: "manual" } : cut)),
      };
    }, "cuts", group);
  }

  function setCutLock(id: string, locked: boolean) {
    change((value) => {
      const cut = value.cuts.find((item) => item.id === id);
      if (!cut) return value;
      const related = new Set(clipsForCut(value, cut));
      return {
        ...value,
        cuts: value.cuts.map((item) => (item.id === id ? { ...item, locked } : item)),
        clips: value.clips.map((clip, index) => (related.has(index) ? { ...clip, locked } : clip)),
      };
    }, "cuts");
  }

  function updateClip(index: number, patch: Partial<ReviewClip>, group?: string) {
    const track: TrackId = "transition" in patch ? "transitions" : "clips";
    change((value) => {
      const nextClips = value.clips.map((clip, i) => (i === index ? { ...clip, ...patch } : clip));
      let nextCuts = value.cuts;
      if ("locked" in patch && projectId) {
        const cutIndex = cutForClip(value, index);
        if (cutIndex >= 0) {
          nextCuts = value.cuts.map((cut, i) => (i === cutIndex ? { ...cut, locked: Boolean(patch.locked) } : cut));
        }
      }
      return { ...value, clips: nextClips, cuts: nextCuts };
    }, track, group);
  }

  function assignMaterial(cutId: string, material: Material | null) {
    if (!projectId) return;
    const index = docRef.current.cuts.findIndex((cut) => cut.id === cutId);
    if (index < 0) return;
    if (cutLocked(docRef.current, index)) {
      setError("這段已鎖定，請先解除鎖定。");
      return;
    }
    if (material?.status === "excluded") {
      setError("這個素材已排除，請先到素材調整恢復使用。");
      return;
    }
    updateCut(cutId, {
      preferred_video_id: material?.video_id ?? null,
      preferred_scene_id: material ? material.scene_id : null,
    });
  }

  async function validateClips(nextClips?: ReviewClip[]) {
    if (!selected || readOnlyRef.current) return;
    const snapshot = docRef.current;
    const candidateClips = nextClips || snapshot.clips;
    const version = ++previewVersion.current;
    try {
      const payload = await previewReview(selected.id, collectEdits(savedRef.current.clips, candidateClips));
      if (!mounted.current || version !== previewVersion.current) return;
      const now = docRef.current;
      if (now.clips === candidateClips && payload.clips) {
        const merged = payload.clips.map((clip, index) => ({
          ...now.clips[index],
          ...clip,
          hold_beats:
            review?.beat_interval && clip.timeline_end != null && clip.timeline_start != null
              ? Number(((Number(clip.timeline_end) - Number(clip.timeline_start)) / review.beat_interval).toFixed(2))
              : now.clips[index]?.hold_beats,
          marks: now.clips[index]?.marks || [],
          comment: now.clips[index]?.comment || "",
          locked: Boolean(now.clips[index]?.locked),
        }));
        // Keep the user's timeline values stable; adopt source details returned by validation.
        const stable = merged.map((clip, index) => ({
          ...clip,
          timeline_start: now.clips[index]?.timeline_start ?? clip.timeline_start,
          timeline_end: now.clips[index]?.timeline_end ?? clip.timeline_end,
        }));
        if (!same(stable, now.clips)) setCurrentDoc({ ...now, clips: stable });
      }
      setError("");
      setStatus(projectId ? "修改會先保存，重新渲染時會依需要重新尋找畫面。" : "剪輯表已通過驗證，尚未重渲染。");
    } catch (err) {
      if (!mounted.current || version !== previewVersion.current) return;
      setError(errorText(err, "剪輯表驗證失敗"));
      locateErrorCuts(err);
    }
  }

  async function replaceClip(index: number, candidate: { video_id: string; scene_id: number; caption?: string }) {
    if (!canEdit("clips")) return;
    const clip = docRef.current.clips[index];
    if (!clip || clip.locked) {
      setError("這段已鎖定，先解除鎖定才能換鏡。");
      return;
    }
    if (!selected) return;
    const before = docRef.current;
    const material = findMaterial(candidate.video_id, candidate.scene_id);
    if (material?.status === "excluded") {
      setError("這個素材已排除，請先到素材調整恢復使用。");
      return;
    }
    const nextClips = before.clips.map((item, i) =>
      i === index
        ? {
            ...item,
            video_id: candidate.video_id,
            scene_id: candidate.scene_id,
            caption: candidate.caption || item.caption,
          }
        : item,
    );
    try {
      const payload = await previewReview(selected.id, collectEdits(savedRef.current.clips, nextClips));
      if (!mounted.current || !canEdit("clips")) return;
      if (docRef.current !== before) {
        setError("換鏡期間剪輯內容已變更，請再試一次。");
        return;
      }
      const validated = payload.clips || [];
      change(
        (value) => ({
          ...value,
          clips: nextClips.map((item, i) =>
            i === index && validated[i]
              ? {
                  ...item,
                  source_start: validated[i].source_start,
                  source_duration: validated[i].source_duration,
                  playback_rate: validated[i].playback_rate,
                }
              : item,
          ),
          cuts: value.cuts.map((cut, cutIndex) =>
            cutIndex === cutForClip(value, index) && cut.preferred_video_id
              ? {
                  ...cut,
                  preferred_video_id: candidate.video_id,
                  preferred_scene_id: candidate.scene_id,
                  origin: "manual" as const,
                }
              : cut,
          ),
        }),
        "clips",
      );
      setStatus("已更換鏡頭，正在保存。");
    } catch (err) {
      if (mounted.current) {
        setError(errorText(err, "換鏡失敗"));
        locateErrorCuts(err);
      }
    }
  }

  function setOperationBusy(value: boolean) {
    busyRef.current = value;
    if (mounted.current) setBusy(value);
  }

  function errorCutIds(message: string, detail?: unknown): string[] {
    const found = new Set<string>();
    const d = docRef.current;
    const conflicts =
      detail && typeof detail === "object" && Array.isArray((detail as any).conflicts)
        ? ((detail as any).conflicts as { index?: number; segment_id?: string; start?: number }[])
        : [];
    for (const item of conflicts) {
      const exact = item.segment_id ? d.cuts.find((cut) => cut.id === item.segment_id) : undefined;
      if (exact) {
        found.add(exact.id);
      } else if (typeof item.index === "number" && d.clips[item.index]) {
        const index = cutForClip(d, item.index);
        if (index >= 0) found.add(d.cuts[index].id);
      }
    }
    if (!found.size) {
      for (const match of message.matchAll(/第\s*(\d+)\s*段/g)) {
        const index = Number(match[1]) - 1;
        if (d.clips[index]) {
          const cutIndex = cutForClip(d, index);
          if (cutIndex >= 0) found.add(d.cuts[cutIndex].id);
        } else if (d.cuts[index]) {
          found.add(d.cuts[index].id);
        }
      }
    }
    return Array.from(found);
  }

  function locateErrorCuts(err: unknown): string[] {
    const ids = errorCutIds(errorText(err, ""), err instanceof EditorError ? err.detail : null);
    if (mounted.current) setFailedCuts(ids);
    return ids;
  }

  function jumpToFailedCut(id: string) {
    const cut = docRef.current.cuts.find((item) => item.id === id);
    if (!cut) return;
    pause();
    select({ kind: "cut", id });
    setShowInspector(true);
    setSourcePreview(null);
    seekTo(cut.start);
    if (scrollRef.current && duration > 0) {
      scrollRef.current.scrollLeft = Math.max(0, timeToX(cut.start, duration, trackWidth) - 40);
    }
  }

  function errorLocations(message: string) {
    const ids = failedCuts.length ? failedCuts : errorCutIds(message);
    const items = cuts
      .map((cut, index) => ({ cut, index }))
      .filter(({ cut }) => ids.includes(cut.id));
    if (!items.length) return null;
    return (
      <div className="re-error-locations" data-testid="review-error-locations">
        <span>定位到：</span>
        {items.map(({ cut, index }) => (
          <button type="button" key={cut.id} onClick={() => jumpToFailedCut(cut.id)}>
            第 {index + 1} 段 · {timecode(cut.start, frameRate)}
          </button>
        ))}
      </div>
    );
  }

  function identifyFailedCuts(err: unknown): string[] {
    const found = new Set<string>(errorCutIds(errorText(err, ""), err instanceof EditorError ? err.detail : null));
    const d = docRef.current;
    const detail = err instanceof EditorError ? err.detail : null;
    const text = JSON.stringify(detail ?? "") + " " + errorText(err, "");
    d.cuts.forEach((cut) => {
      if (text.includes(cut.id)) found.add(cut.id);
    });
    if (!found.size) {
      d.cuts.forEach((cut) => {
        if (isCutPending(cut)) found.add(cut.id);
      });
    }
    return Array.from(found);
  }

  async function replan(mode: "cuts" | "materials" = "cuts") {
    if (!selected || !canEdit()) return;
    if (!projectId) {
      setOperationBusy(true);
      try {
        if (!(await saveAll(true))) return;
        if (collectEdits(savedRef.current.clips, docRef.current.clips).length) {
          setError("請先處理尚未渲染的畫面修改，再依新拍點重排。");
          return;
        }
        const job = await replanReview(selected.id);
        onRenderStart(job);
      } catch (err) {
        setError(errorText(err, "重排失敗"));
      } finally {
        setOperationBusy(false);
      }
      return;
    }
    setOperationBusy(true);
    setError("");
    try {
      if (!(await saveAll(true))) return;
      const result = await request<{ ok: boolean; cuts: CutsPayload; job: JobRecord | null }>(
        `${projectBase(projectId)}/replan`,
        "POST",
        { mode, render: false },
      );
      if (!mounted.current) return;
      setFailedCuts([]);
      if (result.job && isActiveJob(result.job)) {
        onRenderStart(result.job);
        return;
      }
      if (result.job && result.job.id !== selected.id) {
        onSelect(result.job);
      }
      await loadAll(true);
      await loadMaterials();
      setEditedVisuals(true);
      setReloadCount((value) => value + 1);
      setStatus("已依畫面切點重新編排，確認後可重渲染。");
    } catch (err) {
      if (mounted.current) {
        setError(errorText(err, "重新編排失敗"));
        let failed = identifyFailedCuts(err);
        if (projectId) {
          try {
            const payload = await request<CutsPayload & { conflicts?: { segment_id?: string }[] }>(
              `${projectBase(projectId)}/cuts`,
            );
            const conflicts = (payload.conflicts || [])
              .map((item) => item.segment_id)
              .filter((id): id is string => Boolean(id));
            if (conflicts.length) failed = conflicts;
          } catch {
            // Keep the original replanning error.
          }
        }
        if (mounted.current) setFailedCuts(failed);
      }
    } finally {
      setOperationBusy(false);
    }
  }

  async function resetCuts(keepManual: boolean) {
    if (!projectId || !canEdit("cuts")) return;
    setResetOpen(false);
    setOperationBusy(true);
    try {
      if (!(await saveAll(true))) return;
      const before = docRef.current;
      const payload = await request<CutsPayload>(`${projectBase(projectId)}/cuts/reset`, "POST", {
        keep_manual: keepManual,
      });
      if (!mounted.current) return;
      setCutsPayload(payload);
      pushHistory(before);
      setCurrentDoc({ ...docRef.current, cuts: payload.segments });
      setBaseline({ ...savedRef.current, cuts: payload.segments });
      setSelection(null);
      setError("");
      setStatus("已重新產生畫面切點，請按「依切點重新編排」填入畫面。");
    } catch (err) {
      if (mounted.current) setError(errorText(err, "重新產生切點失敗"));
    } finally {
      setOperationBusy(false);
    }
  }

  async function render() {
    if (!selected || !canEdit()) return;
    setOperationBusy(true);
    try {
      if (!(await saveAll(true))) return;
      const edits = collectEdits(savedRef.current.clips, docRef.current.clips);
      let job: JobRecord;
      if (projectId) {
        const updated = await request<Project>(`${projectBase(projectId)}/render`, "POST", {
          apply_pending: true,
          clips: edits,
          job_id: selected.id,
        });
        if (!updated.job) throw new Error("無法取得渲染工作");
        job = updated.job;
      } else {
        job = await renderReview(selected.id, edits);
      }
      const segments = renderedSnapshotRef.current
        ? filmSegments(renderedSnapshotRef.current.doc)
        : filmSegments(docRef.current);
      const restore: RenderRestore = {
        jobId: selected.id,
        filmTime: currentFilmTime(),
        timelineTime: currentTime.current,
        segments,
      };
      writeStored("session", restoreKey, restore);
      if (renderedSnapshotRef.current) {
        storeSnapshot({ ...renderedSnapshotRef.current, awaitingRender: true });
      }
      renderWatch.current = true;
      setRenderPolling((count) => count + 1);
      onRenderStart(job);
    } catch (err) {
      setError(errorText(err, "重渲染失敗"));
      locateErrorCuts(err);
    } finally {
      setOperationBusy(false);
    }
  }

  async function reloadDiscarding() {
    if (dirty && !window.confirm("重新載入會捨棄尚未保存的修改，確定繼續？")) return;
    setOperationBusy(true);
    try {
      if (savingRef.current) await savingRef.current;
      await loadAll(true);
      await loadMaterials();
      setError("");
    } catch (err) {
      setError(errorText(err, "讀取審核資料失敗"));
    } finally {
      setOperationBusy(false);
    }
  }

  async function openMaterial(videoId?: string | null, sceneId?: number | null) {
    if (!videoId || sceneId == null) return;
    if (!readOnlyRef.current && draftDirty) {
      if (!(await saveAll(true))) return;
    }
    if (onOpenMaterial) onOpenMaterial(videoId, sceneId);
    else if (projectId) {
      window.location.hash = `#/projects/${encodeURIComponent(projectId)}/materials`;
    }
  }

  function trimSource(field: "start" | "end", value: number) {
    if (!current || current.locked) return;
    const originStart = Number(current.origin_scene_start ?? current.scene_start ?? 0);
    const originEnd = Number(current.origin_scene_end ?? current.scene_end ?? sourceEnd(current));
    let start = Number(current.source_start || 0);
    let end = sourceEnd(current);
    if (field === "start") start = value;
    else end = value;
    start = Math.max(originStart, Math.min(start, originEnd - 0.2));
    end = Math.min(originEnd, Math.max(end, start + 0.2));
    updateClip(selectedClipIndex, {
      source_start: round(start),
      source_duration: round(end - start),
    });
  }

  async function saveLegacyTrim() {
    if (!selected || !current || !canEdit("clips")) return;
    setOperationBusy(true);
    try {
      if (!(await saveAll(true))) return;
      await saveReviewScenes(selected.id, [
        {
          index: selectedClipIndex,
          source_start: Number(current.source_start || 0),
          source_end: sourceEnd(current),
        },
      ]);
      await loadAll(true);
      setStatus("來源頭尾已寫回，下一次編排會沿用這次裁切。");
    } catch (err) {
      setError(errorText(err, "保存來源裁切失敗"));
    } finally {
      setOperationBusy(false);
    }
  }

  function isCutPending(cut: CutSegment): boolean {
    if (!projectId) return false;
    const matching = clips.filter((clip) => (clip as Clip).segment_id === cut.id);
    const pool = matching.length ? matching : clips;
    const aligned = pool.some(
      (clip) =>
        Math.abs(Number(clip.timeline_start || 0) - cut.start) < 0.035 &&
        Math.abs(Number(clip.timeline_end || 0) - cut.end) < 0.035,
    );
    if (!aligned) return true;
    if (cut.preferred_video_id) {
      const filled = pool.some(
        (clip) =>
          clip.video_id === cut.preferred_video_id &&
          Number(clip.scene_id) === Number(cut.preferred_scene_id) &&
          Math.abs(Number(clip.timeline_start || 0) - cut.start) < 0.035,
      );
      if (!filled) return true;
    }
    const previous = saved.cuts.find((item) => item.id === cut.id);
    return Boolean(previous && !same(previous, cut) && (previous.purpose !== cut.purpose));
  }

  // ---------- Keyboard ----------

  function jumpCut(direction: number) {
    const points = Array.from(new Set([0, ...cuts.map((cut) => cut.start), duration])).sort((a, b) => a - b);
    const now = currentTime.current;
    const next =
      direction > 0
        ? points.find((point) => point > now + 0.005)
        : [...points].reverse().find((point) => point < now - 0.005);
    if (next == null) return;
    setSourcePreview(null);
    seekTo(next);
    const index = cutAt(cuts, next);
    if (index >= 0) setSelection({ kind: "cut", id: cuts[index].id });
    paintPlayhead(next, true);
  }

  function onKeyDown(event: KeyboardEvent) {
    if (event.isComposing) return;
    const target = event.target as HTMLElement | null;
    const tag = target?.tagName || "";
    const inputType = tag === "INPUT" ? (target as HTMLInputElement).type : "";
    const typing =
      tag === "TEXTAREA" ||
      tag === "SELECT" ||
      Boolean(target?.isContentEditable) ||
      (tag === "INPUT" && !["checkbox", "radio", "button", "range"].includes(inputType));
    const ctrl = event.ctrlKey || event.metaKey;
    const key = event.key.toLowerCase();

    if (ctrl && key === "s") {
      event.preventDefault();
      if (!readOnlyRef.current) {
        if (typing) (target as HTMLElement).blur();
        window.setTimeout(() => void latest.current.saveAll(true), 0);
      }
      return;
    }
    if (event.key === "Escape") {
      if (dragRef.current) finishDrag(true);
      setHelpOpen(false);
      setResetOpen(false);
      setMenuOpen(false);
      setOpenTransition(null);
      return;
    }
    if (typing || helpOpen || resetOpen) return;
    if (inputType === "range" && event.key.startsWith("Arrow")) return;

    let handled = true;
    if (ctrl) {
      if (key === "z" && event.shiftKey) redo();
      else if (key === "z") undo();
      else if (key === "y") redo();
      else if (key === "k") splitSelected();
      else handled = false;
    } else if (event.altKey && (event.key === "ArrowLeft" || event.key === "ArrowRight")) {
      nudge(event.key === "ArrowRight" ? 1 : -1, event.shiftKey);
    } else if (event.altKey) {
      handled = false;
    } else if (event.code === "Space" || event.key === " ") {
      if (!event.repeat) togglePlay();
    } else if (key === "m" || event.code === "KeyM") {
      if (!event.repeat && !dragRef.current) {
        const video = videoRef.current;
        const stamp = video && !video.paused ? timeMapping.current.toTimeline(video.currentTime) : currentTime.current;
        splitAt(stamp, "cuts");
      }
    } else if (event.key === "ArrowLeft" || event.key === "ArrowRight") {
      const direction = event.key === "ArrowRight" ? 1 : -1;
      pause();
      const step = event.shiftKey ? 1 : 1 / frameRate;
      seekTo(currentTime.current + direction * step);
      paintPlayhead(currentTime.current, true);
    } else if (event.key === "ArrowUp" || event.key === "ArrowDown") {
      jumpCut(event.key === "ArrowDown" ? 1 : -1);
    } else if (event.key === "Delete" || event.key === "Backspace") {
      deleteSelected();
    } else if (key === "j") {
      reverse();
    } else if (key === "k") {
      pause();
      if (videoRef.current) videoRef.current.playbackRate = 1;
    } else if (key === "l") {
      const video = videoRef.current;
      const rate = video && !video.paused ? Math.min(4, video.playbackRate * 2) : 1;
      play(rate);
    } else if (key === "v") {
      setTool("select");
    } else if (key === "c") {
      if (!readOnly) setTool("razor");
    } else if (key === "b") {
      addBeat();
    } else if (key === "s") {
      markViewChanged();
      setSnapping((value) => !value);
    } else if (event.key === "\\" || event.code === "Backslash") {
      fitTimeline();
    } else {
      handled = false;
    }
    if (handled) {
      event.preventDefault();
      event.stopPropagation();
    }
  }

  useEffect(() => {
    const listener = (event: KeyboardEvent) => latest.current?.onKeyDown(event);
    window.addEventListener("keydown", listener);
    return () => window.removeEventListener("keydown", listener);
  }, []);

  // ---------- Rendering helpers ----------

  const defaultPreviewHeight =
    viewport.height >= 1000 ? 520 : viewport.height >= 850 ? 460 : Math.max(280, Math.min(420, viewport.height * 0.52));
  const desiredPreviewHeight = previewHeight ?? defaultPreviewHeight;
  const renderedPreviewHeight = stageWidth > 0 ? Math.min(desiredPreviewHeight, stageWidth / aspect) : desiredPreviewHeight;
  const renderedPreviewWidth = renderedPreviewHeight * aspect;

  const ticks = useMemo(() => {
    if (!duration) return [];
    const options = [1 / frameRate, 2 / frameRate, 5 / frameRate, 0.25, 0.5, 1, 2, 5, 10, 15, 30, 60, 120];
    const step = options.find((option) => option * effectiveZoom >= 80) || 120;
    const result: { time: number; major: boolean }[] = [];
    const minor = step / 5;
    const count = Math.ceil(duration / minor);
    for (let i = 0; i <= count && i < 5000; i += 1) {
      const time = i * minor;
      if (time <= duration + 1e-6) result.push({ time, major: i % 5 === 0 });
    }
    return result;
  }, [duration, effectiveZoom, frameRate]);

  function position(start: number, end?: number): CSSProperties {
    const style: CSSProperties = { left: `${duration ? (start / duration) * 100 : 0}%` };
    if (end != null) style.width = `${duration ? (Math.max(0, end - start) / duration) * 100 : 0}%`;
    return style;
  }

  function handle(
    target: DragTarget,
    edge: "start" | "end",
    chosen: Selection,
    disabled = false,
  ): ReactNode {
    if (readOnly) return null;
    const inactive = disabled || blocked || lockedTracks.includes(trackFor(target));
    return (
      <span
        className={`re-handle ${edge}${inactive ? " disabled" : ""}`}
        title={inactive ? "已鎖定" : "拖曳調整邊界，按住 Alt 暫停吸附"}
        onPointerDown={(event) => {
          event.stopPropagation();
          if (inactive) {
            if (chosen) select(chosen);
            return;
          }
          beginDrag(event, target, chosen);
        }}
        onClick={(event) => event.stopPropagation()}
      />
    );
  }

  function itemClick(next: Selection, time?: number) {
    if (suppressClick.current) {
      suppressClick.current = false;
      return;
    }
    select(next);
    if (time != null) {
      setSourcePreview(null);
      seekTo(time);
    }
  }

  function dropMaterial(event: ReactDragEvent<HTMLElement>, kind: "cut" | "clip", index: number) {
    event.preventDefault();
    event.stopPropagation();
    if (!canEdit()) return;
    try {
      const raw = event.dataTransfer.getData(MATERIAL_MIME);
      if (!raw) return;
      const data = JSON.parse(raw) as { video_id: string; scene_id: number };
      const material = findMaterial(data.video_id, data.scene_id);
      if (!material) return;
      if (kind === "cut") {
        const cut = docRef.current.cuts[index];
        if (cut) {
          assignMaterial(cut.id, material);
          select({ kind: "cut", id: cut.id });
        }
      } else {
        void replaceClip(index, material);
        select({ kind: "clip", index });
      }
    } catch {
      setError("無法讀取拖入的素材。");
    }
  }

  function dragOver(event: ReactDragEvent<HTMLElement>) {
    if (blocked) return;
    if (Array.from(event.dataTransfer.types).includes(MATERIAL_MIME)) {
      event.preventDefault();
      event.dataTransfer.dropEffect = "copy";
    }
  }

  function beatCount(cut: CutSegment): string {
    if (review?.beat_interval) return String(Number(((cut.end - cut.start) / review.beat_interval).toFixed(1)));
    if (review?.bpm) return String(Number((((cut.end - cut.start) * review.bpm) / 60).toFixed(1)));
    return String(beats.filter((beat) => beat >= cut.start && beat < cut.end).length);
  }

  latest.current = {
    duration,
    noFilm,
    trackWidth,
    frameRate,
    follow,
    lockedTracks,
    dirty,
    draftDirty,
    autoSaveDirty,
    saveAll,
    seekTo,
    timelineTime,
    applyDrag,
    finishDrag,
    onKeyDown,
    setZoomValue,
    effectiveZoom,
    fitZoom,
    tool,
    canEdit,
  };

  const filteredMaterials = useMemo(() => {
    const query = materialSearch.trim().toLowerCase();
    return materials.filter((material) => {
      if (materialFilter === "used" && !(material.used || []).length) return false;
      if (!query) return true;
      return [material.video_name, material.caption, material.shot_scale, material.note]
        .filter(Boolean)
        .join(" ")
        .toLowerCase()
        .includes(query);
    });
  }, [materials, materialSearch, materialFilter]);

  const title = project?.name || (projectId ? "人工審核" : "人工審核");
  const saveLabel =
    readOnly
      ? "唯讀"
      : saveState === "saving"
        ? "保存中"
        : saveState === "failed"
          ? "保存失敗"
          : autoSaveDirty
            ? "等待保存"
            : planDirty
              ? "尚未保存"
              : "已保存";

  function row(track: TrackId | "ruler", children: ReactNode, testId?: string) {
    if (track !== "ruler" && hidden.includes(track)) return null;
    const label = track === "ruler" ? "時間" : TRACKS.find((item) => item.id === track)?.label || "";
    const locked = track !== "ruler" && lockedTracks.includes(track);
    return (
      <div className={`re-row re-row-${track}${locked ? " track-locked" : ""}`} key={track}>
        <div className="re-label">
          <span>{label}</span>
          {track !== "ruler" ? (
            <span className="re-label-actions">
              <button
                type="button"
                className="re-icon"
                title={`隱藏${label}`}
                aria-label={`隱藏${label}`}
                onClick={() => toggleTrack("hidden", track)}
              >
                <svg viewBox="0 0 16 16" width="13" height="13" aria-hidden="true">
                  <path d="M1 8s2.5-4.5 7-4.5S15 8 15 8s-2.5 4.5-7 4.5S1 8 1 8z" fill="none" stroke="currentColor" />
                  <circle cx="8" cy="8" r="2" fill="currentColor" />
                </svg>
              </button>
              <button
                type="button"
                className={`re-icon${locked ? " active" : ""}`}
                title={locked ? `解除鎖定${label}` : `鎖定${label}`}
                aria-label={locked ? `解除鎖定${label}` : `鎖定${label}`}
                aria-pressed={locked}
                onClick={() => toggleTrack("locked", track)}
              >
                <svg viewBox="0 0 16 16" width="12" height="12" aria-hidden="true">
                  <rect x="3" y="7" width="10" height="7" rx="1" fill={locked ? "currentColor" : "none"} stroke="currentColor" />
                  <path d={locked ? "M5 7V5a3 3 0 0 1 6 0v2" : "M5 7V5a3 3 0 0 1 5.8-1"} fill="none" stroke="currentColor" />
                </svg>
              </button>
            </span>
          ) : null}
        </div>
        <div
          className="re-lane"
          style={{ width: trackWidth }}
          data-testid={testId}
          aria-label={label}
          onPointerDown={(event) => {
            if (track === "ruler") {
              beginScrub(event);
              return;
            }
            if (event.target === event.currentTarget && event.button === 0) {
              setOpenTransition(null);
              seekTo(timelineTime(event.clientX));
            }
          }}
        >
          {children}
        </div>
      </div>
    );
  }

  const visibleRange = {
    start: Math.max(0, ((scrollLeft - availableWidth) / trackWidth) * duration),
    end: Math.min(duration, ((scrollLeft + availableWidth * 2) / trackWidth) * duration),
  };

  function renderBeat(beat: number) {
    const active = selection?.kind === "beat" && Math.abs(selection.time - beat) < 0.0005;
    return (
      <button
        key={`beat-${beat}`}
        type="button"
        data-testid={`review-beat-${beat}`}
        className={`re-beat${beatEdit ? " editable" : ""}${active ? " active" : ""}`}
        style={position(beat)}
        title={`拍點 ${beat.toFixed(3)} 秒`}
        aria-label={`拍點 ${beat.toFixed(3)} 秒`}
        tabIndex={beatEdit ? 0 : -1}
        onPointerDown={(event) => {
          if (!beatEdit) {
            event.stopPropagation();
            beginScrub(event);
            return;
          }
          beginDrag(event, { kind: "beat", time: beat }, { kind: "beat", time: beat });
        }}
        onClick={(event) => event.stopPropagation()}
      >
        <span />
      </button>
    );
  }

  // Render only beats near the viewport when zoomed in; keep a generous margin.
  const visibleBeats =
    beats.length > 150 && viewport.width > 0
      ? beats.filter((beat) => beat >= visibleRange.start && beat <= visibleRange.end)
      : beats;

  const previewUrl = !selected
    ? ""
    : noFilm && projectId
      ? `${mediaUrl(projectId, "audio")}?job_id=${encodeURIComponent(selected.id)}`
      : previousFilmId && projectId
        ? `${projectBase(projectId)}/film?job_id=${encodeURIComponent(previousFilmId)}&v=${encodeURIComponent(filmVersion.current)}`
        : projectId && /\.(mkv|mov)$/i.test(String((selected.result as Record<string, any> | null | undefined)?.output || ""))
          ? `${projectBase(projectId)}/subtitles/preview-video?final=true&job_id=${encodeURIComponent(selected.id)}&v=${encodeURIComponent(filmVersion.current)}`
          : filmFallback && projectId
          ? `${projectBase(projectId)}/film?job_id=${encodeURIComponent(selected.id)}&v=${encodeURIComponent(filmVersion.current)}`
          : `${downloadUrl(selected.id)}?job=${selected.id}&v=${encodeURIComponent(filmVersion.current)}`;
  const showEditPreview = Boolean(noFilm && clips.length);
  const renderSettings: Record<string, any> = project?.settings?.params?.render || {};
  const burnedLyrics = Boolean(
    !showEditPreview &&
      ((selected?.result as Record<string, any> | null | undefined)?.burn_subtitles ?? renderSettings.burn_subtitles),
  );
  const showLyricPreview = lyricPreviewChoice ?? !burnedLyrics;

  function setLyricPosition(index: number, x: number, y: number) {
    change(
      (d) => ({
        ...d,
        lyrics: d.lyrics.map((item, i) =>
          allLyricPositions || i === index ? { ...item, x: Number(x.toFixed(4)), y: Number(y.toFixed(4)) } : item,
        ),
      }),
      "lyrics",
    );
  }

  function resetLyricPosition(line: Lyric): Lyric {
    const next = { ...line };
    delete next.x;
    delete next.y;
    return next;
  }

  async function fullscreen() {
    try {
      const node = previewRef.current;
      if (document.fullscreenElement) await document.exitFullscreen();
      else if (node?.requestFullscreen) await node.requestFullscreen();
      else if (videoRef.current?.requestFullscreen) await videoRef.current.requestFullscreen();
    } catch {
      setError("無法進入全螢幕。");
    }
  }

  function renderInspector() {
    if (!selection) return <p className="re-muted">選取時間軸上的片段，即可編輯屬性。</p>;

    if (selection.kind === "beat") {
      const time = selection.time;
      return (
        <div data-testid="review-beat-editor">
          <h3>拍點</h3>
          <fieldset disabled={blocked || lockedTracks.includes("beats")}>
            <NumberField
              label="拍點時間（秒）"
              testId="review-beat-time"
              value={time}
              onCommit={(value) => moveSelectedBeat(time, value)}
            />
            <div className="re-actions">
              <button type="button" data-testid="review-beat-nudge-left" onClick={() => moveSelectedBeat(time, time - 0.01)}>左移</button>
              <button type="button" data-testid="review-beat-nudge-right" onClick={() => moveSelectedBeat(time, time + 0.01)}>右移</button>
              <button type="button" data-testid="review-beat-delete" onClick={deleteSelected}>刪除拍點</button>
            </div>
          </fieldset>
        </div>
      );
    }

    if (selection.kind === "section") {
      const index = selection.index;
      const section = sections[index];
      if (!section) return null;
      return (
        <div data-testid="review-section-editor">
          <h3>歌曲段落</h3>
          <fieldset disabled={blocked || lockedTracks.includes("sections")}>
            <label className="re-field">
              <span>段落類型</span>
              <select
                data-testid="review-section-label"
                value={section.label}
                onChange={(event) => {
                  const label = event.target.value;
                  change(
                    (value) => ({
                      ...value,
                      sections: value.sections.map((item, i) => (i === index ? { ...item, label } : item)),
                    }),
                    "sections",
                  );
                }}
              >
                {Object.entries(SECTION_LABELS).map(([id, label]) => (
                  <option key={id} value={id}>{label}</option>
                ))}
              </select>
            </label>
            <div className="re-field-grid">
              <NumberField
                label="開始（秒）"
                testId="review-section-start"
                value={section.start}
                disabled={index === 0}
                onCommit={(value) => change((d) => moveSectionIn(d, index, value), "sections")}
              />
              <NumberField
                label="結束（秒）"
                testId="review-section-end"
                value={section.end}
                disabled={index >= sections.length - 1}
                onCommit={(value) => change((d) => moveSectionIn(d, index + 1, value), "sections")}
              />
            </div>
            <div className="re-actions">
              <button type="button" onClick={() => splitAt(currentTime.current, "sections")}>在播放線分割</button>
              {index > 0 ? <button type="button" onClick={deleteSelected}>與前段合併</button> : null}
            </div>
          </fieldset>
        </div>
      );
    }

    if (selection.kind === "lyric") {
      const index = selection.index;
      const line = lyrics[index];
      if (!line) return null;
      return (
        <div data-testid="review-lyric-editor">
          <h3>歌詞</h3>
          <label className="re-field">
            <span>歌詞</span>
            <input data-testid="review-lyric-text" type="text" value={line.text} readOnly />
          </label>
          <fieldset disabled={blocked || lockedTracks.includes("lyrics")}>
            <div className="re-field-grid">
              <NumberField
                label="歌詞起點（秒）"
                testId="review-lyric-start"
                value={line.start}
                onCommit={(value) => change((d) => resizeLyricIn(d, index, "start", value), "lyrics")}
              />
              <NumberField
                label="歌詞終點（秒）"
                testId="review-lyric-end"
                value={line.end}
                onCommit={(value) => change((d) => resizeLyricIn(d, index, "end", value), "lyrics")}
              />
            </div>
            <p className="re-muted">直接拖曳畫面上的歌詞，即可調整歌詞位置。</p>
            <label className="re-check">
              <input
                type="checkbox"
                data-testid="review-lyric-position-all"
                checked={allLyricPositions}
                onChange={(event) => setAllLyricPositions(event.target.checked)}
              />
              {project?.settings?.params?.subtitles?.layout === "double" ? "調整時套用到同一排的全部歌詞" : "調整時套用到全部歌詞"}
            </label>
            <div className="re-field-grid">
              <NumberField
                label="畫面水平位置（%）"
                testId="review-lyric-x"
                value={Number(((line.x ?? 0.5) * 100).toFixed(1))}
                onCommit={(value) => setLyricPosition(index, clamp(value, 0, 100) / 100, line.y ?? 0.89)}
              />
              <NumberField
                label="畫面垂直位置（%）"
                testId="review-lyric-y"
                value={Number(((line.y ?? 0.89) * 100).toFixed(1))}
                onCommit={(value) => setLyricPosition(index, line.x ?? 0.5, clamp(value, 0, 100) / 100)}
              />
            </div>
            <div className="re-actions">
              <button
                type="button"
                onClick={() => {
                  setSourcePreview(null);
                  setLyricPreviewChoice(true);
                  seekTo(line.start);
                }}
              >
                預覽這句歌詞
              </button>
              <button
                type="button"
                data-testid="review-lyric-position-reset"
                onClick={() =>
                  change(
                    (d) => ({
                      ...d,
                      lyrics: d.lyrics.map((item, i) =>
                        allLyricPositions || i === index ? resetLyricPosition(item) : item,
                      ),
                    }),
                    "lyrics",
                  )
                }
              >
                恢復預設位置
              </button>
            </div>
          </fieldset>
        </div>
      );
    }

    if (selection.kind === "transition") {
      const index = selection.index;
      const clip = clips[index];
      if (!clip) return null;
      return (
        <div>
          <h3>轉場</h3>
          <p className="re-muted">第 {index} 段與第 {index + 1} 段之間</p>
          <fieldset disabled={blocked || lockedTracks.includes("transitions") || Boolean(clip.locked)}>
            <label className="re-field">
              <span>轉場效果</span>
              <select value={clip.transition || "cut"} onChange={(event) => updateClip(index, { transition: event.target.value })}>
                {TRANSITIONS.map((item) => <option key={item.id} value={item.id}>{item.label}</option>)}
              </select>
            </label>
          </fieldset>
          <p className="re-muted">轉場修改會先保存。重新渲染時，若畫面不足，會自動重新尋找適合的畫面。</p>
        </div>
      );
    }

    const clip = current;
    const clipIndex = selectedClipIndex;
    const cut = selectedCut;
    const showCut = selection.kind === "cut";
    const lockedCut = cut ? cutLocked(doc, selectedCutIndex) : true;
    const assigned = cut ? findMaterial(cut.preferred_video_id, cut.preferred_scene_id) : undefined;

    return (
      <div>
        {!showCut && cut && failedCuts.includes(cut.id) ? (
          <p className="error">第 {selectedCutIndex + 1} 段需要調整，請換鏡、合併或調整素材。</p>
        ) : null}
        {showCut && cut ? (
          <div data-testid="review-cut-editor">
            <h3>畫面切點 · 第 {selectedCutIndex + 1} 段</h3>
            {isCutPending(cut) ? <p className="re-warning">待重新填入</p> : null}
            {failedCuts.includes(cut.id) ? <p className="error">這段需要調整，請換鏡、合併或調整素材。</p> : null}
            <fieldset disabled={blocked || !projectId || lockedTracks.includes("cuts")}>
              <div className="re-field-grid">
                <NumberField
                  label="開始（秒）"
                  testId="review-cut-start"
                  value={cut.start}
                  disabled={selectedCutIndex <= 0 || lockedCut || cutLocked(doc, selectedCutIndex - 1)}
                  onCommit={(value) => change((d) => moveCut(d, selectedCutIndex, value), "cuts")}
                />
                <NumberField
                  label="結束（秒）"
                  testId="review-cut-end"
                  value={cut.end}
                  disabled={selectedCutIndex >= cuts.length - 1 || lockedCut || cutLocked(doc, selectedCutIndex + 1)}
                  onCommit={(value) => change((d) => moveCut(d, selectedCutIndex + 1, value), "cuts")}
                />
                <NumberField
                  label="持續時間（秒）"
                  testId="review-cut-duration"
                  value={cut.end - cut.start}
                  disabled={cuts.length <= 1 || lockedCut}
                  onCommit={(value) => {
                    if (selectedCutIndex < cuts.length - 1) {
                      change((d) => moveCut(d, selectedCutIndex + 1, cut.start + value), "cuts");
                    } else if (selectedCutIndex > 0) {
                      change((d) => moveCut(d, selectedCutIndex, cut.end - value), "cuts");
                    }
                  }}
                />
              </div>
              <label className="re-field">
                <span>用途</span>
                <select
                  data-testid="review-cut-purpose"
                  value={cut.purpose || "normal"}
                  disabled={lockedCut}
                  onChange={(event) => updateCut(cut.id, { purpose: event.target.value })}
                >
                  {Object.entries(PURPOSES).map(([id, label]) => <option key={id} value={id}>{label}</option>)}
                  {cut.purpose && !PURPOSES[cut.purpose] ? <option value={cut.purpose}>{cut.purpose}</option> : null}
                </select>
              </label>
              <label className="re-field">
                <span>指定素材</span>
                <select
                  data-testid="review-cut-material"
                  value={cut.preferred_video_id ? JSON.stringify([cut.preferred_video_id, cut.preferred_scene_id]) : ""}
                  disabled={lockedCut}
                  onChange={(event) => {
                    if (!event.target.value) {
                      assignMaterial(cut.id, null);
                      return;
                    }
                    const [videoId, sceneId] = JSON.parse(event.target.value) as [string, number];
                    const material = findMaterial(videoId, sceneId);
                    if (material) assignMaterial(cut.id, material);
                  }}
                >
                  <option value="">自動挑選</option>
                  {materials.map((material, index) => (
                    <option
                      key={`${material.video_id}:${material.scene_id}`}
                      value={JSON.stringify([material.video_id, material.scene_id])}
                      disabled={material.status === "excluded"}
                    >
                      {material.video_name} · {material.start_time.toFixed(1)}–{material.end_time.toFixed(1)} 秒
                      {material.caption ? ` · ${material.caption.slice(0, 24)}` : ""}
                      {material.status === "excluded" ? "（已排除）" : ""}
                      {!material.video_name ? ` ${index + 1}` : ""}
                    </option>
                  ))}
                </select>
              </label>
              {assigned ? (
                <div className="re-assigned">
                  <Thumb src={thumb(assigned.video_id, assigned.scene_id)} />
                  <span>{assigned.video_name}</span>
                </div>
              ) : null}
              <label className="re-check">
                <input
                  type="checkbox"
                  data-testid="review-cut-lock"
                  checked={lockedCut}
                  onChange={(event) => setCutLock(cut.id, event.target.checked)}
                />
                鎖定這段，重排時保留切點與畫面
              </label>
              <label className="re-field">
                <span>切點備註</span>
                <textarea
                  value={cut.note || ""}
                  maxLength={500}
                  disabled={lockedCut}
                  onChange={(event) => updateCut(cut.id, { note: event.target.value }, `cut-note-${cut.id}`)}
                />
              </label>
              <div className="re-actions">
                <button type="button" disabled={selectedCutIndex >= cuts.length - 1 || lockedCut} onClick={() => removeBoundary(selectedCutIndex + 1)}>
                  與後段合併
                </button>
                <button type="button" disabled={selectedCutIndex <= 0 || lockedCut} onClick={() => removeBoundary(selectedCutIndex)}>
                  與前段合併
                </button>
              </div>
            </fieldset>
          </div>
        ) : null}

        {clip ? (
          <div className={showCut ? "re-inspector-section" : ""}>
            <h3>{showCut ? "目前畫面" : `畫面 · 第 ${clipIndex + 1} 段`}</h3>
            <div className="re-assigned">
              <Thumb src={clipThumb(clipIndex)} />
              <div>
                <strong>{materialName(clipVisual(clipIndex)?.video_id || clip.video_id, clipVisual(clipIndex)?.scene_id ?? clip.scene_id)}</strong>
                <p className="re-muted">
                  {Number(clip.timeline_start || 0).toFixed(2)}–{Number(clip.timeline_end || 0).toFixed(2)} 秒
                  {clip.playback_rate && clip.playback_rate !== 1 ? ` · ${Math.round(Number(clip.playback_rate) * 100)}%` : ""}
                </p>
              </div>
            </div>
            <p className="re-muted">{clip.caption || "沒有鏡頭描述"}</p>
            {clip.lyric ? <p className="re-muted">歌詞：{clip.lyric}</p> : null}

            {projectId ? (
              <div className="re-actions">
                <button
                  type="button"
                  data-testid="review-open-material"
                  disabled={!clip.video_id || clip.scene_id == null}
                  onClick={() => void openMaterial(clip.video_id, clip.scene_id)}
                >
                  前往素材調整
                </button>
                <button
                  type="button"
                  disabled={!findMaterial(clip.video_id, clip.scene_id)}
                  onClick={() => {
                    const material = findMaterial(clip.video_id, clip.scene_id);
                    if (material) openSourcePreview(material);
                  }}
                >
                  預覽來源
                </button>
              </div>
            ) : null}

            <fieldset disabled={blocked || lockedTracks.includes("clips")}>
              {!showCut ? (
                <>
                  {clipIndex < clips.length - 1 ? (
                    <NumberField
                      label="結束時間（秒）"
                      testId="review-end"
                      value={Number(clip.timeline_end || 0)}
                      disabled={Boolean(clip.locked)}
                      onCommit={(value) => {
                        if (projectId) {
                          const boundary = doc.cuts.findIndex(
                            (item, index) => index > 0 && Math.abs(item.start - Number(clip.timeline_end || 0)) < 0.035,
                          );
                          if (boundary > 0) {
                            change((d) => moveCut(d, boundary, value), "cuts");
                            return;
                          }
                        }
                        change((d) => moveClipIn(d, clipIndex + 1, value), "clips");
                      }}
                    />
                  ) : (
                    <p className="re-muted">最後一段對齊歌曲結尾。</p>
                  )}
                </>
              ) : null}

              <div className="re-actions">
                {MARK_OPTIONS.map((item) => {
                  const active = (clip.marks || []).includes(item.id);
                  return (
                    <button
                      key={item.id}
                      type="button"
                      data-testid={`review-mark-${item.id}`}
                      className={active ? "active" : ""}
                      aria-pressed={active}
                      onClick={() => {
                        const marks = new Set(clip.marks || []);
                        if (marks.has(item.id)) marks.delete(item.id);
                        else marks.add(item.id);
                        updateClip(clipIndex, { marks: Array.from(marks) as ReviewMark[] });
                      }}
                    >
                      {item.label}
                    </button>
                  );
                })}
              </div>
              <label className="re-field">
                <span>註解</span>
                <textarea
                  data-testid="review-comment"
                  maxLength={200}
                  value={clip.comment || ""}
                  onChange={(event) => updateClip(clipIndex, { comment: event.target.value }, `comment-${clipIndex}`)}
                />
              </label>
              {!showCut ? (
                <label className="re-check">
                  <input
                    data-testid="review-lock"
                    type="checkbox"
                    checked={Boolean(clip.locked)}
                    onChange={(event) => updateClip(clipIndex, { locked: event.target.checked })}
                  />
                  鎖定這段，後續自動調整不要改
                </label>
              ) : null}

              {!projectId ? (
                <>
                  <div className="re-field-grid">
                    <NumberField
                      label="來源起點（秒）"
                      testId="review-source-start"
                      value={Number(clip.source_start || 0)}
                      disabled={Boolean(clip.locked)}
                      onCommit={(value) => trimSource("start", value)}
                    />
                    <NumberField
                      label="來源終點（秒）"
                      testId="review-source-end"
                      value={sourceEnd(clip)}
                      disabled={Boolean(clip.locked)}
                      onCommit={(value) => trimSource("end", value)}
                    />
                  </div>
                  <button type="button" data-testid="review-save-trim" onClick={() => void saveLegacyTrim()}>
                    保存來源裁切
                  </button>
                </>
              ) : null}
            </fieldset>

            {clipIndex > 0 ? (
              <fieldset disabled={blocked || lockedTracks.includes("transitions") || Boolean(clip.locked)}>
                <label className="re-field">
                  <span>進入這段的轉場</span>
                  <select
                    value={clip.transition || "cut"}
                    onChange={(event) => updateClip(clipIndex, { transition: event.target.value })}
                  >
                    {TRANSITIONS.map((item) => <option key={item.id} value={item.id}>{item.label}</option>)}
                  </select>
                </label>
              </fieldset>
            ) : null}

            <h3 className="re-subheading">可換鏡頭</h3>
            {clip.locked ? (
              <p className="re-muted">這段已鎖定，先解除鎖定才能換鏡。</p>
            ) : candidates.length ? (
              <div className="re-candidates">
                {candidates.map((item) => (
                  <button
                    key={`${item.video_id}-${item.scene_id}`}
                    type="button"
                    className="re-candidate"
                    disabled={blocked || lockedTracks.includes("clips")}
                    onClick={() => void replaceClip(clipIndex, item)}
                  >
                    {projectId ? <Thumb src={thumb(item.video_id, item.scene_id)} /> : null}
                    <span>
                      {materialName(item.video_id, item.scene_id)}
                      <small>{item.caption || item.shot_scale || ""}</small>
                    </span>
                    <em>{item.duration.toFixed(1)} 秒</em>
                  </button>
                ))}
              </div>
            ) : (
              <p className="re-muted">沒有長度足夠、且尚未使用的來源鏡頭。</p>
            )}

            <details className="re-details">
              <summary>詳細資訊</summary>
              <dl>
                {projectId ? <><dt>專案 ID</dt><dd>{projectId}</dd></> : null}
                <dt>工作 ID</dt><dd>{selected?.id}</dd>
                {cut ? <><dt>切點 ID</dt><dd>{cut.id}</dd></> : null}
                <dt>來源影片 ID</dt><dd>{clip.video_id || "-"}</dd>
                <dt>鏡頭 ID</dt><dd>{clip.scene_id ?? "-"}</dd>
                <dt>來源範圍</dt>
                <dd>{Number(clip.source_start || 0).toFixed(2)}–{sourceEnd(clip).toFixed(2)} 秒</dd>
              </dl>
            </details>
          </div>
        ) : null}
      </div>
    );
  }

  const selectedPreviewVisual = selectedClipIndex >= 0 ? clipVisual(selectedClipIndex) : null;
  const selectedPreviewMaterial =
    (selectedCut?.preferred_video_id
      ? findMaterial(selectedCut.preferred_video_id, selectedCut.preferred_scene_id)
      : undefined) ||
    (selectedPreviewVisual
      ? findMaterial(selectedPreviewVisual.video_id, selectedPreviewVisual.scene_id)
      : undefined);

  const pendingMarker = (
    <span
      data-testid="review-pending-marker"
      aria-label="待重新渲染"
      title="待重新渲染"
      style={{
        position: "absolute",
        top: 3,
        right: 5,
        width: 7,
        height: 7,
        borderRadius: "50%",
        background: "#ffc857",
        boxShadow: "0 0 0 1px rgba(0, 0, 0, 0.65)",
        pointerEvents: "none",
        zIndex: 2,
      }}
    />
  );

  return (
    <section className="re-editor" data-testid="review-page" data-review-dirty={dirty ? "1" : "0"}>
      <header className="re-header">
        <div className="re-heading">
          <h2>{title}</h2>
          {project ? <span className="re-muted">人工審核</span> : null}
          {review?.bpm ? <span className="re-muted">BPM {Number(review.bpm).toFixed(1)}</span> : null}
          {pendingRender ? (
            <span
              className="re-warning"
              data-testid="review-render-pending"
              role="status"
              title="目前播放最近一次成功渲染的成片，修改會在重新渲染後套用。"
              style={{ fontSize: 12 }}
            >
              有修改尚未渲染
            </span>
          ) : null}
        </div>
        <div className="re-header-actions">
          <span className={`re-save-state ${saveState}`} data-testid="review-save-state" role="status">{saveLabel}</span>
          <div className="re-inline" data-testid="review-followup">
            <button
              type="button"
              data-testid="review-save"
              disabled={blocked || !review}
              onClick={() => void saveAll(true)}
              title="保存專案（Ctrl+S）"
            >
              保存
            </button>
          </div>
          {projectId ? (
            <button
              type="button"
              className="re-primary"
              data-testid="review-replan"
              disabled={blocked || !review}
              onClick={() => void replan("cuts")}
            >
              {busy ? "處理中…" : "依切點重新編排"}
            </button>
          ) : (
            <button type="button" data-testid="review-replan" disabled={blocked || !review} onClick={() => void replan()}>
              依新拍點重排
            </button>
          )}
          <div className="re-inline" data-testid="review-finish">
            <button type="button" data-testid="review-render" disabled={blocked || !review} onClick={() => void render()}>
              套用修改並重新渲染
            </button>
          </div>
          <div className="re-menu-wrap" ref={menuRef}>
            <button type="button" aria-label="更多操作" aria-expanded={menuOpen} onClick={() => setMenuOpen((value) => !value)}>
              ⋯
            </button>
            {menuOpen ? (
              <div className="re-menu">
                <button type="button" data-testid="review-preview" disabled={blocked || !review} onClick={() => { setMenuOpen(false); void validateClips(); }}>
                  預覽驗證
                </button>
                {projectId ? (
                  <>
                    <button type="button" disabled={blocked || !review || lockedTracks.includes("cuts")} onClick={() => { setMenuOpen(false); setResetOpen(true); }}>
                      依拍點重新產生切點
                    </button>
                    <button type="button" disabled={blocked || !review} onClick={() => { setMenuOpen(false); void replan("materials"); }}>
                      套用素材調整並重新編排
                    </button>
                  </>
                ) : null}
                <button type="button" disabled={!selected || busy} onClick={() => { setMenuOpen(false); void reloadDiscarding(); }}>
                  重新載入
                </button>
                <button type="button" onClick={() => { setMenuOpen(false); setHelpOpen(true); }}>
                  快捷鍵說明
                </button>
                <div className="re-menu-label">顯示軌道</div>
                {TRACKS.map((track) => (
                  <label className="re-check" key={track.id}>
                    <input
                      type="checkbox"
                      checked={!hidden.includes(track.id)}
                      onChange={() => toggleTrack("hidden", track.id)}
                    />
                    {track.label}
                  </label>
                ))}
                <details className="re-details">
                  <summary>詳細資訊</summary>
                  <dl>
                    {projectId ? <><dt>專案 ID</dt><dd>{projectId}</dd></> : null}
                    <dt>工作 ID</dt><dd>{selected?.id || "-"}</dd>
                    <dt>歌曲長度</dt><dd>{duration.toFixed(2)} 秒</dd>
                    <dt>拍點數</dt><dd>{beats.length}</dd>
                    <dt>畫面切點數</dt><dd>{cuts.length}</dd>
                    {review?.unused_scene_count != null ? <><dt>未使用鏡頭</dt><dd>{review.unused_scene_count}</dd></> : null}
                    <dt>幀率</dt><dd>{frameRate.toFixed(3)}</dd>
                  </dl>
                </details>
              </div>
            ) : null}
          </div>
        </div>
      </header>

      {error ? (
        <div className="re-message error re-error-with-locations" role="alert">
          <span>{error}</span>
          {errorLocations(error)}
          <button type="button" onClick={() => { setError(""); setFailedCuts([]); }} aria-label="關閉錯誤訊息">×</button>
        </div>
      ) : null}
      {saveState === "failed" ? (
        <div className="re-message error re-error-with-locations" role="alert">
          <span>保存失敗：{saveError}</span>
          {errorLocations(saveError)}
          <button type="button" disabled={readOnly} onClick={() => void saveAll(true)}>重試</button>
          <button type="button" onClick={() => void reloadDiscarding()}>重新載入</button>
        </div>
      ) : null}
      {status ? (
        <div className="re-status" role="status">
          {status}
          <button type="button" className="re-icon" aria-label="關閉訊息" onClick={() => setStatus("")}>×</button>
        </div>
      ) : null}
      {loading ? <p className="re-muted">讀取剪輯表中…</p> : null}

      {selected ? (
        <>
          <div className={`re-workspace${showMaterials ? " with-materials" : ""}${showInspector ? " with-inspector" : ""}`}>
            {showMaterials ? (
              <aside className="re-materials" aria-label="素材">
                <div className="re-panel-head">
                  <h3>{projectId ? "素材" : "已完成成片"}</h3>
                  <button type="button" onClick={() => setShowMaterials(false)} aria-label="收合素材欄">收合</button>
                </div>
                {projectId ? (
                  <>
                    <input
                      className="re-search"
                      type="search"
                      placeholder="搜尋影片或描述"
                      aria-label="搜尋素材"
                      value={materialSearch}
                      onChange={(event) => { setMaterialSearch(event.target.value); setMaterialLimit(40); }}
                    />
                    <select
                      className="re-search"
                      aria-label="素材篩選"
                      value={materialFilter}
                      onChange={(event) => { setMaterialFilter(event.target.value as "used" | "all"); setMaterialLimit(40); }}
                    >
                      <option value="used">使用中的素材</option>
                      <option value="all">全部素材</option>
                    </select>
                    <p className="re-muted re-small">拖曳素材到時間軸，或選取切點後指定素材。</p>
                    <div className="re-material-list">
                      {filteredMaterials.slice(0, materialLimit).map((material) => (
                        <div
                          key={`${material.video_id}:${material.scene_id}`}
                          className={`re-material${material.status === "excluded" ? " excluded" : ""}`}
                          draggable={!blocked && material.status !== "excluded"}
                          onDragStart={(event) => {
                            event.dataTransfer.setData(
                              MATERIAL_MIME,
                              JSON.stringify({ video_id: material.video_id, scene_id: material.scene_id }),
                            );
                            event.dataTransfer.effectAllowed = "copy";
                          }}
                        >
                          <button
                            type="button"
                            className="re-material-preview"
                            title="預覽來源鏡頭"
                            onClick={() => openSourcePreview(material)}
                          >
                            <Thumb src={thumb(material.video_id, material.scene_id)} />
                          </button>
                          <div className="re-material-info">
                            <strong title={material.video_name}>{material.video_name}</strong>
                            <span>{material.start_time.toFixed(1)}–{material.end_time.toFixed(1)} 秒</span>
                            {material.caption ? <span title={material.caption}>{material.caption}</span> : null}
                            <div className="re-actions">
                              <button
                                type="button"
                                disabled={blocked || !selectedCut || lockedCutFor(selectedCut) || material.status === "excluded"}
                                onClick={() => selectedCut && assignMaterial(selectedCut.id, material)}
                              >
                                指定給切點
                              </button>
                            </div>
                          </div>
                        </div>
                      ))}
                      {!filteredMaterials.length ? <p className="re-muted">沒有符合條件的素材。</p> : null}
                      {filteredMaterials.length > materialLimit ? (
                        <button type="button" onClick={() => setMaterialLimit((value) => value + 40)}>載入更多</button>
                      ) : null}
                    </div>
                  </>
                ) : (
                  <div className="re-material-list">
                    {jobs.filter((job) => job.status === "succeeded").map((job, index) => (
                      <button
                        type="button"
                        key={job.id}
                        className={job.id === selected.id ? "active" : ""}
                        onClick={() => {
                          if (job.id !== selected.id && dirty && !window.confirm("審核頁還有未保存的修改，確定離開？")) return;
                          onSelect(job);
                        }}
                      >
                        成片 {index + 1} · {job.result?.clip_count ?? 0} 段
                      </button>
                    ))}
                  </div>
                )}
              </aside>
            ) : (
              <button type="button" className="re-rail" onClick={() => setShowMaterials(true)} aria-label="展開素材欄" title="展開素材欄">
                <span>{projectId ? "素材" : "成片"}</span>
              </button>
            )}

            <div className="re-center">
              <div className="re-stage" ref={stageRef}>
                <div
                  className="re-preview"
                  ref={previewRef}
                  style={{ width: renderedPreviewWidth, height: renderedPreviewHeight }}
                >
                  <video
                    ref={videoRef}
                    src={previewUrl}
                    controls
                    playsInline
                    preload="metadata"
                    className={sourcePreview ? "re-video-hidden" : ""}
                    onLoadedMetadata={(event) => {
                      const video = event.currentTarget;
                      if (video.videoWidth && video.videoHeight) setAspect(video.videoWidth / video.videoHeight);
                      setFilmDuration(Number.isFinite(video.duration) ? video.duration : 0);
                      const restore = pendingFilmRestore.current;
                      if (restore) {
                        const target = restore.segments.length
                          ? mapFilmTime(
                              restore.filmTime,
                              restore.segments,
                              renderedSnapshotRef.current
                                ? filmSegments(renderedSnapshotRef.current.doc)
                                : filmSegments(docRef.current),
                            )
                          : restore.filmTime;
                        const boundedTime = Number.isFinite(video.duration) && video.duration > 0
                          ? Math.min(target, video.duration)
                          : target;
                        try {
                          video.currentTime = boundedTime;
                        } catch {
                          // Keep the requested position for a later seek.
                        }
                        pendingFilmRestore.current = null;
                        paintPlayhead(timeMapping.current.toTimeline(boundedTime));
                        if (restore.resume) {
                          video.playbackRate = restore.rate;
                          void video.play().catch(() => undefined);
                        }
                        return;
                      }
                      const target = timeMapping.current.toFilm(currentTime.current);
                      if (currentTime.current > 0 && Math.abs(video.currentTime - target) > 0.1) {
                        video.currentTime = Math.min(target, video.duration || target);
                      }
                    }}
                    onError={() => {
                      if (noFilm) return;
                      if (projectId && !filmFallback) {
                        setFilmFallback(true);
                        void getProject(projectId)
                          .then((value) => {
                            if (mounted.current) setProject(value);
                          })
                          .catch(() => undefined);
                      }
                    }}
                    onPlaying={() => {
                      setError((value) => (value === "無法播放影片，請確認成片是否可用。" ? "" : value));
                    }}
                  />
                  {showEditPreview && !sourcePreview && projectId && selected ? (
                    <EditPreview
                      projectId={projectId}
                      jobId={selected.id}
                      master={videoRef}
                      currentTime={currentTime}
                      visuals={clips.map((_, index) => clipVisual(index)).filter((item): item is TimelineVisual => item !== null)}
                    />
                  ) : null}
                  <PreviewOverlay
                    currentTime={currentTime}
                      master={videoRef}
                      lyrics={lyrics}
                      aspect={aspect}
                      grid={showGrid}
                      showLyrics={showLyricPreview && !sourcePreview}
                      editable={!blocked && !lockedTracks.includes("lyrics")}
                      fontSize={Math.max(18, Math.min(96, Number(renderSettings.subtitle_size || 56)))}
                      margin={Math.max(12, Math.min(160, Number(renderSettings.subtitle_margin || 48)))}
                      outputHeight={Number(renderSettings.height || 720)}
                      onSelect={(index) => setSelection({ kind: "lyric", index })}
                      onDragChange={setDragging}
                      styled={
                        projectId && selected && project?.settings?.params?.subtitles
                          ? { projectId, jobId: selected.id, settings: project.settings.params.subtitles }
                          : undefined
                      }
                      onMove={(index, x, y) =>
                        change(
                          (d) => ({
                            ...d,
                            lyrics: d.lyrics.map((line, i) => {
                              if (!allLyricPositions && i !== index) return line;
                              const subtitle = project?.settings?.params?.subtitles;
                              if (allLyricPositions && subtitle?.layout === "double") {
                                const rows = d.lyrics.map(() => 0);
                                const order = d.lyrics
                                  .map((_, lyricIndex) => lyricIndex)
                                  .sort((a, b) => d.lyrics[a].start - d.lyrics[b].start || a - b);
                                let row = 0;
                                order.forEach((lyricIndex, position) => {
                                  const current = d.lyrics[lyricIndex];
                                  const previous = position > 0 ? d.lyrics[order[position - 1]] : undefined;
                                  row = !previous || current.start - previous.end > 5 ? 0 : 1 - row;
                                  rows[lyricIndex] = row;
                                });
                                if (rows[i] !== rows[index]) return line;
                              }
                              return { ...line, x, y };
                            }),
                          }),
                          "lyrics",
                        )
                      }
                    />
                  {sourcePreview && projectId ? (
                    <SourcePreview
                      key={`${sourcePreview.video_id}:${sourcePreview.scene_id}`}
                      src={mediaUrl(projectId, sourcePreview.video_id)}
                      material={sourcePreview}
                      onClose={closeSourcePreview}
                    />
                  ) : null}
                </div>
              </div>
              <div className="re-transport">
                <button type="button" onClick={() => jumpCut(-1)} title="上一個切點（↑）" aria-label="上一個切點">⏮</button>
                <button type="button" onClick={() => { pause(); seekTo(currentTime.current - 1 / frameRate); }} aria-label="前一幀">‹</button>
                <button type="button" className="re-play" onClick={togglePlay} data-testid="review-play">
                  {playing ? "暫停" : "播放"}
                </button>
                <button type="button" onClick={() => { pause(); seekTo(currentTime.current + 1 / frameRate); }} aria-label="後一幀">›</button>
                <button type="button" onClick={() => jumpCut(1)} title="下一個切點（↓）" aria-label="下一個切點">⏭</button>
                <span className="re-time">
                  <span ref={timeRef}>{timecode(0, frameRate)}</span>
                  <span className="re-muted" title={hasFilm && filmDuration > 0 ? "已渲染成片長度" : undefined}>
                    {" / "}{timecode(hasFilm && filmDuration > 0 ? filmDuration : duration, frameRate)}
                  </span>
                </span>
                <span className="re-spacer" />
                {cutsPending || materialsPending ? <span className="re-warning">待重新填入</span> : null}
                {planDirty ? <span className="re-warning">畫面修改尚未保存</span> : null}
                {projectId && hasFilm ? (
                  <button
                    type="button"
                    data-testid="review-preview-selected"
                    disabled={!sourcePreview && !selectedPreviewMaterial}
                    title="只預覽所選素材，關閉後回到原成片位置"
                    onClick={() => {
                      if (sourcePreview) closeSourcePreview();
                      else if (selectedPreviewMaterial) openSourcePreview(selectedPreviewMaterial);
                    }}
                  >
                    {sourcePreview ? "返回成片" : "預覽所選素材"}
                  </button>
                ) : null}
                {noFilm ? <span className="re-muted" data-testid="review-material-preview-state">素材預覽</span> : null}
                {lyrics.length ? (
                  <button
                    type="button"
                    data-testid="review-lyric-preview-toggle"
                    className={showLyricPreview ? "active" : ""}
                    aria-pressed={showLyricPreview}
                    onClick={() => setLyricPreviewChoice(!showLyricPreview)}
                    title="在畫面上預覽歌詞，可直接拖曳調整位置"
                  >
                    歌詞預覽
                  </button>
                ) : null}
                {projectId && onOpenSubtitles ? (
                  <button
                    type="button"
                    data-testid="review-open-subtitles"
                    onClick={() => onOpenSubtitles(selection && (selection as any).kind === "lyric" ? (selection as any).index : undefined)}
                  >
                    前往字幕設定
                  </button>
                ) : null}
                <button
                  type="button"
                  data-testid="review-grid-toggle"
                  className={showGrid ? "active" : ""}
                  aria-pressed={showGrid}
                  onClick={() => {
                    const next = !showGrid;
                    setShowGrid(next);
                    window.localStorage.setItem("amv.review.grid", next ? "1" : "0");
                  }}
                  title="顯示或隱藏畫面格線"
                >
                  格線
                </button>
                <button type="button" onClick={() => void fullscreen()}>全螢幕</button>
              </div>
            </div>

            {showInspector ? (
              <aside className="re-inspector" data-testid="review-inspector" aria-label="屬性">
                <div className="re-panel-head">
                  <h3>屬性</h3>
                  <button
                    type="button"
                    aria-label="收合屬性欄"
                    onClick={() => { setShowInspector(false); setAutoInspector(false); }}
                  >
                    收合
                  </button>
                </div>
                {renderInspector()}
              </aside>
            ) : (
              <button
                type="button"
                className="re-rail"
                aria-label="展開屬性欄"
                title="展開屬性欄"
                onClick={() => { setShowInspector(true); setAutoInspector(true); }}
              >
                <span>屬性</span>
              </button>
            )}
          </div>

          <div
            className="re-divider"
            role="separator"
            aria-label="調整預覽與時間軸高度"
            aria-orientation="horizontal"
            tabIndex={0}
            onPointerDown={beginResize}
            onKeyDown={(event) => {
              if (event.key === "ArrowUp" || event.key === "ArrowDown") {
                event.preventDefault();
                event.stopPropagation();
                markViewChanged();
                const delta = event.key === "ArrowUp" ? -20 : 20;
                setTimelineHeight((value) => clamp(value - delta, 160, 760));
                setPreviewHeight(clamp(renderedPreviewHeight + delta, 240, 1200));
              }
            }}
          >
            <span />
          </div>

          <div className="re-timeline-panel">
            <div className="re-toolbar" data-testid="review-ops">
              <button type="button" className={tool === "select" ? "active" : ""} aria-pressed={tool === "select"} onClick={() => setTool("select")} title="選取（V）">選取</button>
              <button type="button" className={tool === "razor" ? "active" : ""} aria-pressed={tool === "razor"} disabled={blocked || !projectId} onClick={() => setTool("razor")} title="分割工具（C）">分割工具</button>
              <button type="button" data-testid="review-split" disabled={blocked || (!projectId && selection?.kind !== "section")} onClick={splitSelected} title="在播放線分割（Ctrl+K）；按 M 可在播放中新增畫面切點">分割</button>
              <button type="button" data-testid="review-merge" disabled={blocked || !projectId || selectedCutIndex < 0 || selectedCutIndex >= cuts.length - 1} onClick={mergeNext}>與後段合併</button>
              <button
                type="button"
                data-testid="review-delete"
                disabled={blocked || !selection || !["cut", "beat", "section"].includes(selection.kind)}
                onClick={deleteSelected}
                title="刪除選取的切點或拍點（Delete）"
              >
                刪除
              </button>
              <span className="re-separator" />
              <button type="button" data-testid="review-undo" disabled={blocked || !past.current.length} onClick={undo} title="復原（Ctrl+Z）">復原</button>
              <button type="button" data-testid="review-redo" disabled={blocked || !future.current.length} onClick={redo} title="重做（Ctrl+Shift+Z）">重做</button>
              <span className="re-separator" />
              <button type="button" className={snapping ? "active" : ""} aria-pressed={snapping} data-testid="review-snap" onClick={() => { markViewChanged(); setSnapping((value) => !value); }} title="吸附（S），拖曳時按住 Alt 暫停吸附">
                吸附
              </button>
              <button type="button" className={follow ? "active" : ""} aria-pressed={follow} onClick={() => { markViewChanged(); setFollow((value: boolean) => !value); }}>
                跟隨播放線
              </button>
              <label className="re-check">
                <input
                  data-testid="review-beat-edit"
                  type="checkbox"
                  checked={beatEdit}
                  disabled={blocked}
                  onChange={(event) => {
                    setBeatEdit(event.target.checked);
                    if (event.target.checked && hidden.includes("beats")) toggleTrack("hidden", "beats");
                  }}
                />
                啟用編輯拍點
              </label>
              {beatEdit ? (
                <>
                  <button type="button" disabled={blocked || lockedTracks.includes("beats")} onClick={addBeat} title="新增拍點（B）">新增拍點</button>
                </>
              ) : null}
              <button type="button" data-testid="review-insert-section" disabled={blocked || lockedTracks.includes("sections")} onClick={() => splitAt(currentTime.current, "sections")}>
                插入新區間
              </button>
              <span className="re-spacer" />
              <div className="re-zoom" data-testid="review-zoom">
                <button type="button" data-testid="review-zoom-out" aria-label="縮小" onClick={() => setZoomValue(effectiveZoom / 1.4)}>−</button>
                <input
                  type="range"
                  aria-label="時間軸縮放"
                  min={Math.log(Math.max(0.1, Math.min(fitZoom, 2)))}
                  max={Math.log(240)}
                  step="0.01"
                  value={Math.log(clamp(effectiveZoom, Math.max(0.1, Math.min(fitZoom, 2)), 240))}
                  onChange={(event) => setZoomValue(Math.exp(Number(event.target.value)))}
                />
                <button type="button" data-testid="review-zoom-in" aria-label="放大" onClick={() => setZoomValue(effectiveZoom * 1.4)}>+</button>
                <button type="button" data-testid="review-fit" onClick={fitTimeline} title="顯示整段時間軸（\）">符合視窗</button>
              </div>
              <button type="button" onClick={() => setHelpOpen(true)} aria-label="快捷鍵說明" title="快捷鍵說明">?</button>
            </div>
            {hidden.length > 0 ? (
              <div className="re-hidden-tracks" data-testid="review-hidden-tracks" aria-label="已隱藏的軌道">
                <span>已隱藏的軌道：</span>
                {TRACKS.filter((track) => hidden.includes(track.id)).map((track) => (
                  <button
                    type="button"
                    key={track.id}
                    data-testid={`review-show-track-${track.id}`}
                    aria-label={`顯示${track.label}`}
                    title={`重新顯示${track.label}`}
                    onClick={() => toggleTrack("hidden", track.id)}
                  >
                    ＋ {track.label}
                  </button>
                ))}
                {hidden.length > 1 ? (
                  <button
                    type="button"
                    data-testid="review-show-all-tracks"
                    onClick={() => {
                      markViewChanged();
                      setHidden([]);
                    }}
                  >
                    顯示全部
                  </button>
                ) : null}
              </div>
            ) : null}

            {review && duration > 0 ? (
              <>
                <div
                  className="re-overview"
                  aria-label="全片概覽"
                  onPointerDown={(event) => {
                    if (event.button !== 0) return;
                    const rect = event.currentTarget.getBoundingClientRect();
                    const time = clamp((event.clientX - rect.left) / rect.width, 0, 1) * duration;
                    seekTo(time);
                    if (scrollRef.current) {
                      scrollRef.current.scrollLeft = Math.max(0, timeToX(time, duration, trackWidth) - availableWidth / 2);
                    }
                  }}
                >
                  {sections.map((section, index) => (
                    <span key={index} className={`re-overview-section ${section.label}`} style={position(section.start, section.end)} />
                  ))}
                  <span
                    className="re-overview-window"
                    style={{
                      left: `${(scrollLeft / trackWidth) * 100}%`,
                      width: `${Math.min(100, (availableWidth / trackWidth) * 100)}%`,
                    }}
                  />
                  <div ref={overviewPlayheadRef} className="re-overview-playhead" />
                </div>

                <div
                  className={`re-scroll${dragging ? " dragging" : ""}${tool === "razor" ? " razor" : ""}`}
                  data-testid="review-timeline"
                  ref={attachScroll}
                  style={{ height: timelineHeight }}
                  onScroll={(event) => setScrollLeft(event.currentTarget.scrollLeft)}
                >
                  <div className="re-content" ref={contentRef} style={{ width: LABEL_WIDTH + trackWidth }}>
                    {row(
                      "ruler",
                      <>
                        {ticks.map((tick) => (
                          <span key={tick.time} className={`re-tick${tick.major ? " major" : ""}`} style={position(tick.time)}>
                            {tick.major ? <span>{tick.time < 60 ? `${Number(tick.time.toFixed(2))}s` : timecode(tick.time, frameRate)}</span> : null}
                          </span>
                        ))}
                      </>,
                      "review-ruler",
                    )}

                    {row(
                      "sections",
                      sections.map((section, index) => (
                        <div
                          key={index}
                          role="button"
                          tabIndex={0}
                          data-testid={`review-section-${index}`}
                          className={`re-block re-section ${section.label}${selection?.kind === "section" && selection.index === index ? " active" : ""}`}
                          style={position(section.start, section.end)}
                          onClick={() => itemClick({ kind: "section", index }, section.start)}
                          onKeyDown={(event) => {
                            if (event.key === "Enter") itemClick({ kind: "section", index }, section.start);
                          }}
                        >
                          <span className="re-block-text">{sectionLabel(section.label)}</span>
                          {index > 0 ? handle({ kind: "section", boundary: index }, "start", { kind: "section", index }) : null}
                          {index < sections.length - 1 ? handle({ kind: "section", boundary: index + 1 }, "end", { kind: "section", index }) : null}
                        </div>
                      )),
                      "review-sections",
                    )}

                    {row(
                      "cuts",
                      cuts.map((cut, index) => {
                        const active = selection?.kind === "cut" && selection.id === cut.id;
                        const pending = isCutPending(cut);
                        const locked = cutLocked(doc, index);
                        const failed = failedCuts.includes(cut.id);
                        return (
                          <div
                            key={cut.id}
                            role="button"
                            tabIndex={0}
                            data-testid={`review-cut-${index}`}
                            className={[
                              "re-block",
                              "re-cut",
                              index % 2 ? "alternate" : "",
                              active ? "active" : "",
                              pending ? "pending" : "",
                              locked ? "locked" : "",
                              failed ? "failed" : "",
                              cut.purpose ? `purpose-${cut.purpose}` : "",
                            ].filter(Boolean).join(" ")}
                            style={position(cut.start, cut.end)}
                            title={`第 ${index + 1} 段 · ${(cut.end - cut.start).toFixed(2)} 秒 · ${beatCount(cut)} 拍${pending ? " · 待重新填入" : ""}${pendingTimeline.pendingCuts.has(cut.id) ? " · 待重新渲染" : ""}`}
                            onClick={(event) => {
                              if (suppressClick.current) {
                                suppressClick.current = false;
                                return;
                              }
                              if (tool === "razor") {
                                splitAt(timelineTime(event.clientX), "cuts", true, event.altKey);
                                return;
                              }
                              itemClick({ kind: "cut", id: cut.id }, cut.start);
                            }}
                            onKeyDown={(event) => {
                              if (event.key === "Enter") itemClick({ kind: "cut", id: cut.id }, cut.start);
                            }}
                            onDragOver={dragOver}
                            onDrop={(event) => dropMaterial(event, "cut", index)}
                          >
                            <span className="re-cut-text">
                              {locked ? "🔒 " : ""}
                              {(cut.end - cut.start).toFixed(2)} 秒 · {beatCount(cut)} 拍
                              {cut.purpose && cut.purpose !== "normal" ? <small>{PURPOSES[cut.purpose] || cut.purpose}</small> : null}
                            </span>
                            {pendingTimeline.pendingCuts.has(cut.id) ? pendingMarker : null}
                            {index > 0
                              ? handle(
                                  { kind: "cut", boundary: index },
                                  "start",
                                  { kind: "cut", id: cut.id, boundary: index },
                                  !projectId || locked || cutLocked(doc, index - 1),
                                )
                              : null}
                            {index < cuts.length - 1
                              ? handle(
                                  { kind: "cut", boundary: index + 1 },
                                  "end",
                                  { kind: "cut", id: cut.id, boundary: index + 1 },
                                  !projectId || locked || cutLocked(doc, index + 1),
                                )
                              : null}
                          </div>
                        );
                      }),
                      "review-cuts",
                    )}

                    {row(
                      "clips",
                      clips.map((clip, index) => {
                        const start = Number(clip.timeline_start || 0);
                        const end = Number(clip.timeline_end || start);
                        const width = timeToX(end - start, duration, trackWidth);
                        const marked = Boolean((clip.marks || []).length || clip.comment);
                        const visual = clipVisual(index);
                        const image = clipThumb(index);
                        const tiles = image ? Math.max(1, Math.min(12, Math.ceil(width / 96))) : 0;
                        const boundaryTime = end;
                        const cutBoundary = projectId
                          ? cuts.findIndex((cut, i) => i > 0 && Math.abs(cut.start - boundaryTime) < 0.035)
                          : -1;
                        const leftBoundary = projectId
                          ? cuts.findIndex((cut, i) => i > 0 && Math.abs(cut.start - start) < 0.035)
                          : -1;
                        return (
                          <div
                            key={index}
                            role="button"
                            tabIndex={0}
                            data-testid={`review-clip-${index}`}
                            className={[
                              "re-block",
                              "re-clip",
                              selection?.kind === "clip" && selection.index === index ? "active" : "",
                              failedCuts.includes(cuts[cutForClip(doc, index)]?.id) ? "failed" : "",
                              marked ? "marked" : "",
                              clip.locked ? "locked" : "",
                            ].filter(Boolean).join(" ")}
                            style={position(start, end)}
                            title={`${index + 1}. ${materialName(visual?.video_id || clip.video_id, visual?.scene_id ?? clip.scene_id)}${(visual?.caption || clip.caption) ? ` · ${visual?.caption || clip.caption}` : ""}`}
                            onClick={(event) => {
                              if (tool === "razor" && projectId) {
                                if (suppressClick.current) return;
                                splitAt(timelineTime(event.clientX), "cuts", true, event.altKey);
                                return;
                              }
                              itemClick({ kind: "clip", index }, visual ? visual.timeline_start : start);
                            }}
                            onKeyDown={(event) => {
                              if (event.key === "Enter") itemClick({ kind: "clip", index }, visual ? visual.timeline_start : start);
                            }}
                            onDragOver={dragOver}
                            onDrop={(event) => dropMaterial(event, "clip", index)}
                          >
                            <span className="re-filmstrip">
                              {Array.from({ length: tiles }, (_, tile) => <Thumb key={tile} src={image} />)}
                            </span>
                            <span className="re-clip-label">
                              {index + 1}
                              {marked ? " ●" : ""}
                              {clip.locked ? " 🔒" : ""}
                              {width > 90 ? ` ${materialName(visual?.video_id || clip.video_id, visual?.scene_id ?? clip.scene_id)}` : ""}
                            </span>
                            {pendingTimeline.pendingClips.has(index) ? pendingMarker : null}
                            {index > 0
                              ? projectId
                                ? leftBoundary > 0
                                  ? handle(
                                      { kind: "cut", boundary: leftBoundary },
                                      "start",
                                      { kind: "cut", id: cuts[leftBoundary].id, boundary: leftBoundary },
                                      cutLocked(doc, leftBoundary - 1) || cutLocked(doc, leftBoundary),
                                    )
                                  : null
                                : handle(
                                    { kind: "clip", boundary: index },
                                    "start",
                                    { kind: "clip", index },
                                    Boolean(clip.locked || clips[index - 1]?.locked),
                                  )
                              : null}
                            {index < clips.length - 1
                              ? projectId
                                ? cutBoundary > 0
                                  ? handle(
                                      { kind: "cut", boundary: cutBoundary },
                                      "end",
                                      { kind: "cut", id: cuts[cutBoundary - 1].id, boundary: cutBoundary },
                                      cutLocked(doc, cutBoundary - 1) || cutLocked(doc, cutBoundary),
                                    )
                                  : null
                                : handle(
                                    { kind: "clip", boundary: index + 1 },
                                    "end",
                                    { kind: "clip", index },
                                    Boolean(clip.locked || clips[index + 1]?.locked),
                                  )
                              : null}
                          </div>
                        );
                      }),
                      "review-clips",
                    )}

                    {row(
                      "transitions",
                      clips.slice(1).map((clip, offset) => {
                        const index = offset + 1;
                        return (
                          <div key={index} className="re-transition-slot" style={position(Number(clip.timeline_start || 0))}>
                            <button
                              type="button"
                              data-testid={`review-transition-${index}`}
                              className={`re-transition${clip.transition && clip.transition !== "cut" ? " active" : ""}`}
                              title={transitionLabel(clip.transition)}
                              aria-label={`轉場：${transitionLabel(clip.transition)}`}
                              onClick={() => {
                                setSelection({ kind: "transition", index });
                                setOpenTransition((value) => (value === index ? null : index));
                              }}
                            >
                              {clip.transition && clip.transition !== "cut" ? transitionLabel(clip.transition) : "◇"}
                            </button>
                            {openTransition === index ? (
                              <select
                                data-testid={`review-transition-menu-${index}`}
                                className="re-transition-menu"
                                aria-label="選擇轉場"
                                value={clip.transition || "cut"}
                                disabled={blocked || lockedTracks.includes("transitions") || Boolean(clip.locked)}
                                autoFocus
                                onChange={(event) => {
                                  updateClip(index, { transition: event.target.value });
                                  setOpenTransition(null);
                                }}
                                onBlur={() => setOpenTransition(null)}
                              >
                                {TRANSITIONS.map((item) => <option key={item.id} value={item.id}>{item.label}</option>)}
                              </select>
                            ) : null}
                          </div>
                        );
                      }),
                      "review-transitions",
                    )}

                    {row(
                      "lyrics",
                      lyrics.map((line, index) => (
                        <div
                          key={index}
                          role="button"
                          tabIndex={0}
                          data-testid={`review-lyric-${index}`}
                          className={`re-block re-lyric${selection?.kind === "lyric" && selection.index === index ? " active" : ""}`}
                          style={position(line.start, line.end)}
                          title={`${line.text}\n拖曳歌詞區塊可移動位置，拖曳兩側可調整長度`}
                          onPointerDown={(event) =>
                            beginDrag(event, { kind: "lyric", index, edge: "move" }, { kind: "lyric", index })
                          }
                          onClick={() => itemClick({ kind: "lyric", index }, line.start)}
                          onKeyDown={(event) => {
                            if (event.key === "Enter") itemClick({ kind: "lyric", index }, line.start);
                          }}
                        >
                          <span className="re-block-text">{line.text}</span>
                          {handle({ kind: "lyric", index, edge: "start" }, "start", { kind: "lyric", index })}
                          {handle({ kind: "lyric", index, edge: "end" }, "end", { kind: "lyric", index })}
                        </div>
                      )),
                      "review-lyrics",
                    )}

                    {row("beats", visibleBeats.map(renderBeat), "review-beats")}

                    {row(
                      "music",
                      <>
                        <Waveform peaks={peaks} />
                        {!peaks.length ? <span className="re-wave-empty">{projectId ? "音樂" : "音樂波形可於專案中檢視"}</span> : null}
                        {!hidden.includes("beats") ? (
                          <div className="re-wave-beats" aria-hidden="true">
                            {visibleBeats.map((beat) => <i key={beat} style={position(beat)} />)}
                          </div>
                        ) : null}
                      </>,
                      "review-music",
                    )}

                    <div className="re-overlay" style={{ left: LABEL_WIDTH, width: trackWidth }}>
                      {dragInfo ? (
                        <>
                          <div className="re-drag-guide" style={{ transform: `translate3d(${timeToX(dragInfo.time, duration, trackWidth)}px,0,0)` }}>
                            <span>
                              {dragInfo.time.toFixed(3)} 秒
                              {dragInfo.anchor ? ` · 吸附${dragInfo.anchor.label}` : ""}
                            </span>
                          </div>
                        </>
                      ) : null}
                      <div className="re-playhead" ref={playheadRef} data-testid="review-playhead">
                        <span
                          className="re-playhead-handle"
                          role="slider"
                          aria-label="播放線"
                          aria-valuemin={0}
                          aria-valuemax={duration}
                          aria-valuenow={Number(currentTime.current.toFixed(2))}
                          tabIndex={0}
                          onPointerDown={beginScrub}
                        />
                      </div>
                    </div>
                  </div>
                </div>
              </>
            ) : !loading ? (
              <p className="re-muted">這份工作還沒有可顯示的剪輯表。</p>
            ) : null}
          </div>

          {clips.length ? (
            <details className="re-clip-list">
              <summary>剪輯表（{clips.length} 段）</summary>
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
                        key={index}
                        className={index === selectedClipIndex ? "active" : ""}
                        onClick={() => itemClick({ kind: "clip", index }, Number(clip.timeline_start || 0))}
                      >
                        <td>{index + 1}</td>
                        <td>{Number(clip.timeline_start || 0).toFixed(1)}–{Number(clip.timeline_end || 0).toFixed(1)}</td>
                        <td>{clip.hold_beats ?? "-"}</td>
                        <td>{sectionLabel(sections.find((section) => Number(clip.timeline_start || 0) >= section.start && Number(clip.timeline_start || 0) < section.end)?.label || clip.section)}</td>
                        <td>{materialName(clip.video_id, clip.scene_id)}{clip.caption ? ` · ${clip.caption}` : ""}</td>
                        <td>{clip.playback_rate && clip.playback_rate !== 1 ? `${Math.round(clip.playback_rate * 100)}%` : "1x"}</td>
                        <td>{clip.lyric || ""}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </details>
          ) : null}
        </>
      ) : (
        <p className="re-muted">{projectId ? "這個專案還沒有可審核的剪輯結果。" : "完成一支成片後，就可以在這裡審核。"}</p>
      )}

      {resetOpen ? (
        <div className="re-modal-backdrop" onClick={() => setResetOpen(false)}>
          <div className="re-modal" role="dialog" aria-modal="true" aria-label="重新產生畫面切點" onClick={(event) => event.stopPropagation()}>
            <h3>依拍點重新產生畫面切點</h3>
            <p>選擇保留手動調整的切點，或全部依目前拍點重新產生。</p>
            <div className="re-actions">
              <button type="button" className="re-primary" onClick={() => void resetCuts(true)}>保留手動切點</button>
              <button type="button" onClick={() => void resetCuts(false)}>全部重新產生</button>
              <button type="button" onClick={() => setResetOpen(false)}>取消</button>
            </div>
          </div>
        </div>
      ) : null}

      {helpOpen ? (
        <div className="re-modal-backdrop" onClick={() => setHelpOpen(false)}>
          <div className="re-modal" role="dialog" aria-modal="true" aria-label="快捷鍵說明" onClick={(event) => event.stopPropagation()}>
            <div className="re-panel-head">
              <h3>快捷鍵說明</h3>
              <button type="button" onClick={() => setHelpOpen(false)}>關閉</button>
            </div>
            <dl className="re-shortcuts">
              {SHORTCUTS.map(([key, description]) => (
                <div key={key}><dt><kbd>{key}</kbd></dt><dd>{description}</dd></div>
              ))}
            </dl>
          </div>
        </div>
      ) : null}
      {projectId && onOpenSubtitles ? (
        <WorkflowFooter
          back={
            <button
              type="button"
              className="secondary"
              onClick={() => {
                window.location.hash = `#/projects/${projectId}/materials`;
              }}
            >
              調整素材
            </button>
          }
          info={saveState === "failed" ? "保存失敗，請重試保存後再繼續。" : pendingRender ? "修改會在重新渲染後套用到成片。" : "畫面調整完成後，可繼續設定字幕。"}
        >
          <button type="button" className="secondary" disabled={blocked || !review} onClick={() => void render()}>
            重新渲染
          </button>
          <button
            type="button"
            className="workflow-primary"
            data-testid="review-next-subtitles"
            onClick={() => onOpenSubtitles(selection && (selection as any).kind === "lyric" ? (selection as any).index : undefined)}
          >
            下一步：字幕設定
          </button>
        </WorkflowFooter>
      ) : null}
    </section>
  );

  function lockedCutFor(cut: CutSegment): boolean {
    return cutLocked(doc, cuts.findIndex((item) => item.id === cut.id));
  }
}

function SourcePreview({ src, material, onClose }: { src: string; material: Material; onClose: () => void }) {
  return (
    <div className="re-source-preview">
      <video
        src={src}
        controls
        playsInline
        autoPlay
        onLoadedMetadata={(event) => {
          event.currentTarget.currentTime = material.start_time;
        }}
        onTimeUpdate={(event) => {
          if (event.currentTarget.currentTime >= material.end_time) event.currentTarget.pause();
        }}
      />
      <div className="re-source-bar">
        <span>來源預覽 · {material.video_name}</span>
        <button type="button" onClick={onClose}>返回成片</button>
      </div>
    </div>
  );
}

function EditPreview({
  projectId,
  jobId,
  master,
  currentTime,
  visuals,
}: {
  projectId: string;
  jobId: string;
  master: MutableRefObject<HTMLVideoElement | null>;
  currentTime: MutableRefObject<number>;
  visuals: TimelineVisual[];
}) {
  const ref = useRef<HTMLVideoElement | null>(null);
  const containerRef = useRef<HTMLDivElement | null>(null);
  const visualsRef = useRef(visuals);
  visualsRef.current = visuals;

  useEffect(() => {
    const video = ref.current;
    if (!video) return;
    let frame = 0;
    let target = 0;
    let settled: string | null = null;
    let playPending = false;
    let retryAfter = 0;

    const seek = () => {
      if (video.readyState >= 1 && !video.seeking && Math.abs(video.currentTime - target) > 0.04) {
        try {
          video.currentTime = target;
        } catch {
          // The source may still be loading.
        }
      }
    };

    const tick = () => {
      const film = master.current;
      const list = visualsRef.current;
      const time = film && film.readyState >= 1 ? film.currentTime : currentTime.current;
      const last = list[list.length - 1];
      let visual = list.find((item) => time >= item.timeline_start && time < item.timeline_end);
      if (!visual && list.length) {
        if (time >= last.timeline_end) visual = last;
        else {
          for (const item of list) {
            if (item.timeline_start <= time) visual = item;
          }
          visual = visual || list[0];
        }
      }
      const atEnd = Boolean(last && time >= last.timeline_end - 0.001);
      // The master film contains the end card after the last timeline clip.
      const showEndCard = Boolean(
        atEnd && film && Number.isFinite(film.duration) && film.duration > last.timeline_end + 0.2 &&
        time > last.timeline_end + 0.001,
      );
      if (containerRef.current) {
        const visibility = showEndCard ? "hidden" : "";
        if (containerRef.current.style.visibility !== visibility) containerRef.current.style.visibility = visibility;
      }
      if (visual) {
        const src = `${mediaUrl(projectId, visual.video_id)}?job_id=${encodeURIComponent(jobId)}`;
        const span = Math.max(0.001, visual.timeline_end - visual.timeline_start);
        const progress = clamp((time - visual.timeline_start) / span, 0, 1);
        const nearEnd = visual.timeline_end - time <= 0.08;
        target = visual.start + progress * (visual.end - visual.start);
        // Stay on the last complete frame of this clip instead of the next source shot.
        const lastFrame = Math.max(visual.start, visual.end - Math.min(0.05, (visual.end - visual.start) / 2));
        target = Math.min(target, lastFrame);
        if (video.getAttribute("src") !== src) {
          video.pause();
          video.src = src;
          settled = null;
          retryAfter = 0;
        }
        if (video.readyState >= 1 && Number.isFinite(video.duration) && video.duration > 0) {
          target = Math.min(target, Math.max(0, video.duration - 0.05));
        }
        target = Math.max(0, target);
        const playing = Boolean(film && !film.paused && !film.ended && !atEnd);
        if (video.readyState >= 1) {
          const difference = Math.abs(video.currentTime - target);
          const rate = clamp(
            ((visual.end - visual.start) / span) * (film?.playbackRate || 1),
            0.0625,
            16,
          );
          if (Math.abs(video.playbackRate - rate) > 0.001) video.playbackRate = rate;

          if (playing) {
            settled = null;
            const reachedSourceEnd =
              video.ended ||
              (Number.isFinite(video.duration) && video.duration > 0 && video.currentTime >= video.duration - 0.06);
            if (!video.seeking && difference > 0.3) {
              seek();
            } else if (video.currentTime >= lastFrame && (nearEnd || video.currentTime > target)) {
              if (!video.paused) video.pause();
            } else if (!reachedSourceEnd) {
              if (video.paused && !video.seeking && !playPending && performance.now() >= retryAfter) {
                playPending = true;
                void video
                  .play()
                  .catch(() => {
                    retryAfter = performance.now() + 500;
                  })
                  .finally(() => {
                    playPending = false;
                  });
              }
            }
          } else {
            if (!video.paused) video.pause();
            const key = `${src}|${visual.timeline_start}|${target.toFixed(3)}`;
            if (!video.seeking && settled !== key) {
              settled = key;
              if (difference > 0.04) seek();
            }
          }
        }
      }
      frame = window.requestAnimationFrame(tick);
    };

    const loaded = () => {
      settled = null;
      seek();
    };
    video.addEventListener("loadedmetadata", loaded);
    frame = window.requestAnimationFrame(tick);
    return () => {
      window.cancelAnimationFrame(frame);
      video.removeEventListener("loadedmetadata", loaded);
      video.pause();
    };
  }, [projectId, jobId, master, currentTime]);

  return (
    <div className="re-edit-preview" ref={containerRef} data-testid="review-edit-preview">
      <video ref={ref} muted playsInline preload="auto" />
      <span className="re-edit-preview-label">素材預覽</span>
    </div>
  );
}
