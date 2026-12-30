import { PointerEvent as ReactPointerEvent, useEffect, useMemo, useRef, useState } from "react";
import { Project, formatTime, isActiveJob, isReadOnly, mediaUrl, projectRequest } from "./projects";
import { errorText } from "./ProjectsPage";
import type { ProjectStep } from "./ProjectWorkflow";
import SubtitleOverlay from "./SubtitleOverlay";
import SubtitleDictionary, { parseDictionary } from "./SubtitleDictionary";
import { NumberField } from "./review/controls";
import {
  LAYOUT_LABELS,
  LyricCandidate,
  SOURCE_LABELS,
  SubtitleData,
  SubtitleEvent,
  SubtitleLine,
  SubtitleSettings,
  SubtitleTask,
  VERSION_LABELS,
  clock,
  lyricSearchLink,
  distribute,
  newId,
  retime,
  roundTime,
  SubtitleAlign,
  SubtitleRow,
  subtitleRows,
  subtitleUrl,
} from "./subtitles";
import { WorkflowFooter, registerSaver, setSaveStatus } from "./workflow";
import "./subtitles.css";

type Doc = { settings: SubtitleSettings; lyrics: SubtitleLine[] };

type Props = {
  project: Project;
  go: (step: ProjectStep) => void;
  onRefresh: () => Promise<void>;
};

const clamp = (value: number, low: number, high: number) => Math.max(low, Math.min(high, value));

function lyricRows(lines: SubtitleLine[], layout: SubtitleSettings["layout"]): number[] {
  const result = lines.map(() => 0);
  if (layout !== "double") return result;
  const order = lines.map((_, index) => index).sort((a, b) => lines[a].start - lines[b].start || a - b);
  let row = 0;
  let previous: SubtitleLine | undefined;
  for (const index of order) {
    const line = lines[index];
    row = !previous || line.start - previous.end > 5 ? 0 : 1 - row;
    result[index] = row;
    previous = line;
  }
  return result;
}

const ALIGNMENTS: [SubtitleAlign, string][] = [
  ["left", "置左"],
  ["center", "置中"],
  ["right", "置右"],
];

function annotationFor(lines: SubtitleLine[], language: string): SubtitleSettings["annotation"] {
  if (language === "ja") return "hiragana";
  if (language === "zh") return "pinyin";
  const text = lines.map((line) => line.text).join("");
  if (/[\u3040-\u30ff]/.test(text)) return "hiragana";
  if (/[\u3400-\u9fff]/.test(text)) return "pinyin";
  return "hiragana";
}

export default function SubtitlePage({ project, go, onRefresh }: Props) {
  const [data, setData] = useState<SubtitleData | null>(null);
  const [doc, setDoc] = useState<Doc | null>(null);
  const docRef = useRef<Doc | null>(null);
  const versionRef = useRef("");
  const changes = useRef(0);
  const savedChanges = useRef(0);
  const saving = useRef<Promise<void> | null>(null);
  const timer = useRef<number | null>(null);
  const [saveState, setSaveState] = useState<"saved" | "saving" | "failed">("saved");
  const [saveError, setSaveError] = useState("");
  const [error, setError] = useState("");
  const [events, setEvents] = useState<SubtitleEvent[]>([]);
  const [task, setTask] = useState<SubtitleTask>({});
  const [candidates, setCandidates] = useState<LyricCandidate[]>([]);
  const [lookup, setLookup] = useState("");
  const [lookupState, setLookupState] = useState<{ term: string; broad: boolean; empty: boolean } | null>(null);
  const [searching, setSearching] = useState(false);
  const [panel, setPanel] = useState<"none" | "auto" | "import" | "dictionary" | "song">("none");
  const [mediaDuration, setMediaDuration] = useState(0);
  const [styleCollapsed, setStyleCollapsed] = useState(() => {
    try {
      return window.localStorage.getItem("amv.subtitles.styleCollapsed") === "1";
    } catch {
      return false;
    }
  });
  const [mode, setMode] = useState("auto");
  const [importText, setImportText] = useState("");
  const [importName, setImportName] = useState("lyrics.txt");
  const [busy, setBusy] = useState(false);
  const [selected, setSelected] = useState(-1);
  const [time, setTime] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [showSubtitles, setShowSubtitles] = useState(true);
  const [grid, setGrid] = useState(false);
  const [sample, setSample] = useState(false);
  const [preserve, setPreserve] = useState(true);
  const [videoError, setVideoError] = useState(false);
  const [filter, setFilter] = useState("");
  const [dictionary, setDictionary] = useState("");
  const [dictionaryDirty, setDictionaryDirty] = useState(false);
  const [timelineDrag, setTimelineDrag] = useState<{ index: number; start: number; end: number } | null>(null);
  const video = useRef<HTMLVideoElement | null>(null);
  const audio = useRef<HTMLAudioElement | null>(null);
  const media = useRef<HTMLMediaElement | null>(null);
  const fileInput = useRef<HTMLInputElement | null>(null);
  const rows = useRef(new Map<number, HTMLDivElement>());
  const mounted = useRef(true);
  const projectRef = useRef(project);
  projectRef.current = project;
  const readOnly = isReadOnly(project) || project.status === "completed" || isActiveJob(project.job);
  const readOnlyRef = useRef(readOnly);
  readOnlyRef.current = readOnly;

  const url = (suffix = "", params: Record<string, string> = {}) => subtitleUrl(projectRef.current, suffix, params);

  function accept(next: SubtitleData) {
    const value = { settings: next.settings, lyrics: next.lyrics };
    docRef.current = value;
    versionRef.current = next.version;
    changes.current = 0;
    savedChanges.current = 0;
    setData(next);
    setDoc(value);
    setEvents(next.events);
    setTask(next.task || {});
    setSaveState("saved");
    setSaveError("");
    setSaveStatus("已保存");
    setDictionary(Object.entries(next.settings.reading_dict || {}).map(([word, reading]) => `${word}=${reading}`).join("\n"));
    setDictionaryDirty(false);
  }

  async function load() {
    try {
      const next = await projectRequest<SubtitleData>(url());
      if (!mounted.current) return;
      accept(next);
      setError("");
      const params = new URLSearchParams(window.location.hash.split("?")[1] || "");
      const lyric = params.get("lyric");
      if (lyric !== null && Number.isInteger(Number(lyric)) && next.lyrics[Number(lyric)]) {
        const index = Number(lyric);
        setSelected(index);
        pendingSeek.current = next.lyrics[index].start;
      }
    } catch (err) {
      if (mounted.current) setError(errorText(err));
    }
  }

  const pendingSeek = useRef<number | null>(null);

  async function flush(): Promise<void> {
    if (timer.current !== null) {
      window.clearTimeout(timer.current);
      timer.current = null;
    }
    if (dictionaryRef.current.dirty) {
      commitDictionary();
    }
    if (saving.current) {
      await saving.current;
      if (changes.current === savedChanges.current) return;
    }
    if (changes.current === savedChanges.current) return;
    const operation = (async () => {
      setSaveState("saving");
      setSaveStatus("保存中");
      try {
        while (changes.current !== savedChanges.current) {
          const snapshot = docRef.current;
          if (!snapshot) break;
          const count = changes.current;
          const result = await projectRequest<SubtitleData>(url(), "PUT", {
            settings: snapshot.settings,
            lyrics: snapshot.lyrics,
            version: versionRef.current,
          });
          versionRef.current = result.version;
          savedChanges.current = count;
          if (mounted.current) setData((old) => (old ? { ...old, can_undo: result.can_undo, version: result.version } : old));
        }
        if (mounted.current) {
          setSaveState("saved");
          setSaveError("");
        }
        setSaveStatus("已保存");
        void onRefresh();
      } catch (err) {
        if (mounted.current) {
          setSaveState("failed");
          setSaveError(errorText(err));
        }
        setSaveStatus("保存失敗");
        throw err;
      } finally {
        saving.current = null;
      }
    })();
    saving.current = operation;
    await operation;
  }

  const flushRef = useRef(flush);
  flushRef.current = flush;

  const dictionaryRef = useRef({ text: "", dirty: false });
  dictionaryRef.current = { text: dictionary, dirty: dictionaryDirty };

  function commitDictionary() {
    const current = dictionaryRef.current;
    if (!current.dirty) return;
    const entries = parseDictionary(current.text);
    dictionaryRef.current = { ...current, dirty: false };
    setDictionaryDirty(false);
    editSettings({ reading_dict: entries });
  }

  useEffect(() => {
    if (!dictionaryDirty || readOnly) return;
    const handle = window.setTimeout(() => {
      try {
        commitDictionary();
      } catch {
        // Incomplete entries remain editable until the user finishes them.
      }
    }, 800);
    return () => window.clearTimeout(handle);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [dictionary, dictionaryDirty, readOnly]);

  useEffect(() => {
    mounted.current = true;
    void load();
    const unregister = registerSaver(() => flushRef.current());
    return () => {
      mounted.current = false;
      unregister();
      if (timer.current !== null) window.clearTimeout(timer.current);
      setSaveStatus("");
    };
    // The page is keyed by project and job.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  function change(next: Doc) {
    if (readOnlyRef.current) return;
    docRef.current = next;
    changes.current += 1;
    setDoc(next);
    setSaveState("saving");
    setSaveStatus("保存中");
    if (timer.current !== null) window.clearTimeout(timer.current);
    timer.current = window.setTimeout(() => {
      timer.current = null;
      void flushRef.current().catch(() => undefined);
    }, 500);
  }

  function editSettings(patch: Partial<SubtitleSettings>) {
    const current = docRef.current;
    if (current) change({ ...current, settings: { ...current.settings, ...patch } });
  }

  function editLines(lines: SubtitleLine[]) {
    const current = docRef.current;
    if (current) change({ ...current, lyrics: lines });
  }

  function editLine(index: number, patch: Partial<SubtitleLine> | ((line: SubtitleLine) => SubtitleLine)) {
    const current = docRef.current;
    if (!current || !current.lyrics[index]) return;
    const lines = current.lyrics.map((line, i) => {
      if (i !== index) return line;
      const next = typeof patch === "function" ? patch(line) : { ...line, ...patch };
      return { ...next, source: "source" in (typeof patch === "function" ? {} : patch) ? next.source : "manual" };
    });
    editLines(lines);
  }

  useEffect(() => {
    if (!doc) return;
    let cancelled = false;
    const handle = window.setTimeout(() => {
      projectRequest<{ events: SubtitleEvent[] }>(url("/preview"), "POST", {
        settings: doc.settings,
        lyrics: doc.lyrics,
      })
        .then((result) => {
          if (!cancelled) {
            // The backend sorts preview lyrics. Keep the editor order consistent.
            setEvents(result.events);
          }
        })
        .catch(() => undefined);
    }, 120);
    return () => {
      cancelled = true;
      window.clearTimeout(handle);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [doc]);

  useEffect(() => {
    const leave = (event: BeforeUnloadEvent) => {
      if (changes.current !== savedChanges.current || dictionaryRef.current.dirty) {
        event.preventDefault();
        event.returnValue = "";
      }
    };
    const keys = (event: KeyboardEvent) => {
      if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "s") {
        event.preventDefault();
        void flushRef.current().catch(() => undefined);
      }
    };
    window.addEventListener("beforeunload", leave);
    window.addEventListener("keydown", keys);
    return () => {
      window.removeEventListener("beforeunload", leave);
      window.removeEventListener("keydown", keys);
    };
  }, []);

  useEffect(() => {
    if (task.status !== "running") return;
    let cancelled = false;
    const handle = window.setInterval(() => {
      projectRequest<SubtitleTask>(url("/task"))
        .then((next) => {
          if (cancelled) return;
          setTask(next);
          if (next.status !== "running" && next.candidates?.length) setCandidates(next.candidates);
        })
        .catch((err) => {
          if (!cancelled) setError(errorText(err));
        });
    }, 1000);
    return () => {
      cancelled = true;
      window.clearInterval(handle);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [task.status, task.id]);

  const hasClean = Boolean(data?.has_clean_video);
  const hasFilm = Boolean(data?.has_film);
  const videoSource = useMemo(() => {
    if (!data) return "";
    if (data.has_clean_video) return subtitleUrl(project, "/preview-video", { v: String(project.job?.id || "") });
    if (data.has_film) return subtitleUrl(project, "/preview-video", { final: "true" });
    return "";
    // Keep the video source stable while editing.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [project.id, project.active_job_id, hasClean, hasFilm]);

  useEffect(() => {
    media.current = videoSource ? video.current : audio.current;
  }, [videoSource, data]);

  useEffect(() => {
    let frame = 0;
    let timer = 0;
    let last = 0;
    const tick = (now: number) => {
      const element = video.current || audio.current;
      media.current = element;
      if (element && (now - last > 40 || element.paused)) {
        last = now;
          const value = element.currentTime || 0;
          setTime((old) => (Math.abs(old - value) > 0.01 ? value : old));
          setPlaying(!element.paused && !element.ended);
          const length = element.duration;
          setMediaDuration(Number.isFinite(length) && length > 0 ? length : 0);
      }
      if (element && !element.paused && !element.ended && !document.hidden) {
        frame = requestAnimationFrame(tick);
      } else {
        timer = window.setTimeout(() => tick(performance.now()), document.hidden ? 1000 : 150);
      }
    };
    frame = requestAnimationFrame(tick);
    return () => {
      cancelAnimationFrame(frame);
      window.clearTimeout(timer);
    };
  }, []);

  function seek(value: number) {
    const element = video.current || audio.current;
    const target = Math.max(0, value);
    if (element) {
      try {
        element.currentTime = target;
      } catch {
        pendingSeek.current = target;
      }
    } else {
      pendingSeek.current = target;
    }
    setTime(target);
  }

  function loaded() {
    const element = video.current || audio.current;
    if (element && Number.isFinite(element.duration) && element.duration > 0) {
      setMediaDuration(element.duration);
    }
    if (pendingSeek.current !== null) {
      const value = pendingSeek.current;
      pendingSeek.current = null;
      seek(value);
    }
  }

  function select(index: number, scroll = false) {
    const line = docRef.current?.lyrics[index];
    if (!line) return;
    setSelected(index);
    const event = events.find((item) => item.index === index);
    const start = event ? event.start : line.start;
    const end = event ? event.end : line.end;
    seek(Math.min(end - 0.01, start + Math.min(0.2, (end - start) / 2)));
    if (scroll) {
      setFilter("");
      window.setTimeout(() => rows.current.get(index)?.scrollIntoView({ behavior: "smooth", block: "center" }), 50);
    }
  }

  async function run(action: () => Promise<void>) {
    setBusy(true);
    setError("");
    try {
      await action();
    } catch (err) {
      setError(errorText(err));
    } finally {
      if (mounted.current) setBusy(false);
    }
  }

  const duration = data?.duration || 0;
  // The rendered preview can include an end card after the song.
  const playbackDuration = mediaDuration || duration;

  function addLine() {
    const current = docRef.current;
    if (!current) return;
    let start = roundTime(time);
    if (duration && start > duration - 0.2) start = Math.max(0, duration - 0.2);
    let end = start + 2;
    const following = current.lyrics.find((line) => line.start > start + 0.2);
    if (following) end = Math.min(end, following.start);
    if (duration) end = Math.min(end, duration);
    const line: SubtitleLine = { id: newId(), start, end: roundTime(Math.max(start + 0.2, end)), text: "新歌詞", source: "manual" };
    const lines = [...current.lyrics, line].sort((a, b) => a.start - b.start);
    editLines(lines);
    setSelected(lines.indexOf(line));
  }

  function setLineTime(index: number, start: number, end: number) {
    const current = docRef.current;
    const line = current?.lyrics[index];
    if (!current || !line) return;
    if (line.locked) {
      setError("這句歌詞已鎖定，請先解除鎖定。");
      return;
    }
    const lower = index > 0 ? current.lyrics[index - 1].start : 0;
    const upper = index + 1 < current.lyrics.length ? current.lyrics[index + 1].start : duration || Number.MAX_SAFE_INTEGER;
    if (start < 0 || end - start < 0.199 || (duration > 0 && end > duration + 0.01)) {
      setError("歌詞時間無效：每句至少 0.2 秒，且不能超出歌曲長度。");
      return;
    }
    if (start < lower || start > upper) {
      setError("開始時間需介於前一句與後一句之間。");
      return;
    }
    setError("");
    editLine(index, (value) => retime(value, start, end));
  }

  function splitLine(index: number) {
    const current = docRef.current;
    const line = current?.lyrics[index];
    if (!current || !line) return;
    const chars = Array.from(line.text);
    if (chars.length < 2 || line.end - line.start < 0.4) {
      setError("這句歌詞太短，無法拆分。");
      return;
    }
    let cut = Math.ceil(chars.length / 2);
    const middle = (line.start + line.end) / 2;
    let split = middle;
    if (time > line.start + 0.2 && time < line.end - 0.2) {
      split = time;
      cut = clamp(Math.round((chars.length * (time - line.start)) / (line.end - line.start)), 1, chars.length - 1);
    }
    const firstText = chars.slice(0, cut).join("").trim();
    const secondText = chars.slice(cut).join("").trim();
    if (!firstText || !secondText) return;
    const first: SubtitleLine = { ...line, id: newId(), end: roundTime(split), text: firstText, words: distribute(firstText, line.start, split), source: "manual" };
    const second: SubtitleLine = { ...line, id: newId(), start: roundTime(split), text: secondText, translation: "", words: distribute(secondText, split, line.end), source: "manual" };
    const lines = [...current.lyrics];
    lines.splice(index, 1, first, second);
    editLines(lines);
    setSelected(index);
    setError("");
  }

  function mergeLine(index: number) {
    const current = docRef.current;
    const line = current?.lyrics[index];
    const next = current?.lyrics[index + 1];
    if (!current || !line || !next) return;
    const latin = /[A-Za-z0-9]$/.test(line.text) && /^[A-Za-z0-9]/.test(next.text);
    const separator = latin ? " " : "";
    const text = line.text + separator + next.text;
    if (text.length > 200) {
      setError("合併後超過 200 字，無法合併。");
      return;
    }
    const words =
      line.words?.length && next.words?.length
        ? [...line.words, ...(separator ? [{ text: separator, reading: "", start: line.end, end: line.end }] : []), ...next.words]
        : undefined;
    const merged: SubtitleLine = {
      ...line,
      end: Math.max(line.end, next.end),
      text,
      translation: [line.translation, next.translation].filter(Boolean).join(" "),
      source: "manual",
    };
    if (words) merged.words = words;
    else delete merged.words;
    const lines = [...current.lyrics];
    lines.splice(index, 2, merged);
    editLines(lines);
    setSelected(index);
  }

  function deleteLine(index: number) {
    const current = docRef.current;
    if (!current) return;
    editLines(current.lyrics.filter((_, i) => i !== index));
    setSelected((value) => (value === index ? -1 : value > index ? value - 1 : value));
  }

  async function annotate(translate = false, annotation?: SubtitleSettings["annotation"], preserveLocked = false) {
    await run(async () => {
      await flushRef.current();
      const current = docRef.current;
      if (!current) return;
      const before = changes.current;
      const kind = annotation || (current.settings.annotation !== "none" ? current.settings.annotation : annotationFor(current.lyrics, current.settings.language));
      const result = await projectRequest<{ lyrics: SubtitleLine[] }>(url("/annotate"), "POST", {
        lyrics: current.lyrics,
        settings: { ...current.settings, annotation: kind },
        translate,
      });
      if (changes.current !== before) throw new Error("處理期間字幕已修改，請重新執行。");
      const latest = docRef.current!;
      change({
        settings: translate ? { ...latest.settings, layout: "bilingual" } : { ...latest.settings, annotation: kind },
        lyrics: preserveLocked
          ? result.lyrics.map((line, index) => {
              const original = line.id
                ? latest.lyrics.find((item) => item.id === line.id)
                : latest.lyrics[index];
              return original?.locked ? original : line;
            })
          : result.lyrics,
      });
    });
  }

  async function generate(candidate?: LyricCandidate) {
    await run(async () => {
      await flushRef.current();
      const current = docRef.current;
      if (!current) return;
      const next = await projectRequest<SubtitleTask>(url("/generate"), "POST", {
        mode: candidate ? "web" : mode,
        title: current.settings.title,
        artist: current.settings.artist,
        ...(candidate ? { candidate_id: candidate.id, candidate } : {}),
      });
      setTask(next);
    });
  }

  async function search(broad = false) {
    await run(async () => {
      const current = docRef.current;
      if (!current) return;
      const query = lookup.trim();
      const linked = /^https?:\/\//i.test(query);
      setSearching(true);
      try {
        const result = await projectRequest<{ candidates: LyricCandidate[]; title?: string; artist?: string }>(url("/search"), "POST", {
          ...(query ? { query } : { title: current.settings.title, artist: current.settings.artist }),
          broad,
        });
        const found = result.candidates || [];
        setCandidates(found);
        const named = [result.title || current.settings.title, result.artist || current.settings.artist].filter(Boolean).join(" ");
        setLookupState({ term: query && !linked ? query : named, broad: broad || linked, empty: !found.length });
      } finally {
        if (mounted.current) setSearching(false);
      }
    });
  }

  async function applyImport(append: boolean) {
    await run(async () => {
      const result = await projectRequest<{ lyrics: SubtitleLine[] }>(url("/import"), "POST", {
        content: importText,
        filename: importName,
      });
      const current = docRef.current!;
      if (!append && current.lyrics.length && !window.confirm(`要以匯入的 ${result.lyrics.length} 句取代目前的 ${current.lyrics.length} 句歌詞嗎？`)) return;
      const lines = append ? [...current.lyrics, ...result.lyrics].sort((a, b) => a.start - b.start) : result.lyrics;
      editLines(lines);
      setPanel("none");
      setImportText("");
      setSelected(-1);
    });
  }

  async function taskAction(action: "apply" | "discard" | "undo") {
    await run(async () => {
      await flushRef.current();
      const result = await projectRequest<SubtitleData>(
        url(`/${action}`),
        "POST",
        action === "apply" ? { preserve_locked: preserve } : undefined,
      );
      accept(result);
      setSelected(-1);
      await onRefresh();
    });
  }

  const drag = useRef<{
    pointer: number;
    index: number;
    edge: "start" | "end" | "move";
    x: number;
    timer: number;
    armed: boolean;
    line: SubtitleLine;
    left: number;
    right: number;
    start: number;
    end: number;
    width: number;
  } | null>(null);

  function stopTimeline() {
    if (drag.current) window.clearTimeout(drag.current.timer);
    drag.current = null;
    setTimelineDrag(null);
  }

  useEffect(() => {
    const stop = () => stopTimeline();
    window.addEventListener("blur", stop);
    return () => {
      window.removeEventListener("blur", stop);
      if (drag.current) window.clearTimeout(drag.current.timer);
    };
  }, []);

  function timelineDown(event: ReactPointerEvent<HTMLElement>, index: number, edge: "start" | "end" | "move") {
    if (event.button !== 0) return;
    event.stopPropagation();
    const current = docRef.current;
    const line = current?.lyrics[index];
    if (!current || !line) return;
    const track = event.currentTarget.closest(".sub-timeline") as HTMLElement | null;
    if (!track) return;
    stopTimeline();
    if (readOnly || line.locked) {
      select(index, true);
      return;
    }
    const session = {
      pointer: event.pointerId,
      index,
      edge,
      x: event.clientX,
      timer: 0,
      armed: false,
      line,
      left: index > 0 ? Math.min(line.start, current.lyrics[index - 1].end) : 0,
      right: index + 1 < current.lyrics.length ? Math.max(line.end, current.lyrics[index + 1].start) : duration || line.end,
      start: line.start,
      end: line.end,
      width: track.getBoundingClientRect().width,
    };
    event.currentTarget.setPointerCapture(event.pointerId);
    session.timer = window.setTimeout(() => {
      if (drag.current === session) {
        session.armed = true;
        setTimelineDrag({ index, start: line.start, end: line.end });
      }
    }, 350);
    drag.current = session;
  }

  function timelineMove(event: ReactPointerEvent<HTMLElement>) {
    const session = drag.current;
    if (!session || session.pointer !== event.pointerId) return;
    if (event.pointerType === "mouse" && event.buttons === 0) {
      stopTimeline();
      return;
    }
    if (!session.armed) {
      if (Math.abs(event.clientX - session.x) > 8) stopTimeline();
      return;
    }
    const delta = ((event.clientX - session.x) / Math.max(1, session.width)) * (duration || 1);
    const { line, left, right } = session;
    if (session.edge === "move") {
      const length = line.end - line.start;
      session.start = clamp(line.start + delta, left, Math.max(left, right - length));
      session.end = session.start + length;
    } else if (session.edge === "start") {
      session.start = clamp(line.start + delta, left, line.end - 0.2);
    } else {
      session.end = clamp(line.end + delta, line.start + 0.2, right);
    }
    session.start = roundTime(session.start);
    session.end = roundTime(session.end);
    setTimelineDrag({ index: session.index, start: session.start, end: session.end });
  }

  function timelineUp(event: ReactPointerEvent<HTMLElement>) {
    const session = drag.current;
    if (!session || session.pointer !== event.pointerId) return;
    if (session.armed) {
      if (session.start !== session.line.start || session.end !== session.line.end) {
        setLineTime(session.index, session.start, session.end);
      }
    } else {
      select(session.index, true);
    }
    stopTimeline();
  }

  if (!data || !doc) {
    return (
      <section className="panel" data-testid="subtitle-page">
        <h2 className="page-title">字幕設定</h2>
        {error ? <p className="error">{error}</p> : <p className="placeholder">正在讀取字幕…</p>}
        <WorkflowFooter back={<button type="button" className="secondary" onClick={() => go("review")}>返回人工審核</button>} />
      </section>
    );
  }

  const { settings, lyrics } = doc;

  function updateRows(targets: number[], patch: Partial<SubtitleRow>, clearLines = true) {
    const current = docRef.current;
    if (!current) return;
    const nextRows = subtitleRows(current.settings).map((row, index) =>
      targets.includes(index) ? { ...row, ...patch } : row,
    );
    const assigned = lyricRows(current.lyrics, current.settings.layout);
    const bilingual = current.settings.layout === "bilingual";
    change({
      settings: { ...current.settings, rows: nextRows },
      lyrics: current.lyrics.map((line, index) => {
        if (!clearLines || (line.x == null && line.y == null)) return line;
        const affected = bilingual ? targets.includes(0) : targets.includes(assigned[index]);
        if (!affected) return line;
        const next = { ...line };
        delete next.x;
        delete next.y;
        return next;
      }),
    });
  }

  function rowPosition(row: number): { x: number; y: number; align: SubtitleAlign } {
    const config = subtitleRows(settings)[row];
    const translation = settings.layout === "bilingual" && row === 1;
    const candidates = events.filter((event) => translation ? event.translation.length > 0 : event.row === row);
    const event =
      candidates.find((item) => time >= item.start && time < item.end) ||
      candidates.find((item) => item.index === selected) ||
      candidates[0];
    const align =
      config.align ||
      (translation ? subtitleRows(settings)[0].align : null) ||
      settings.align ||
      "center";
    const scale = Math.min(data!.width, data!.height) / 1080;
    const base = settings.size * scale;
    const gap = (base * (settings.annotation !== "none" ? 2.15 : 1.65)) / data!.height;
    let defaultY =
      settings.y ??
      1 - (settings.margin * scale + base * 0.6) / data!.height;
    if (settings.layout === "double") {
      defaultY += settings.y != null ? (row === 0 ? -gap / 2 : gap / 2) : row === 0 ? -gap : 0;
    } else if (translation) {
      defaultY += (base * 1.1) / data!.height;
    }
    const defaultX = align === "left" ? 0.025 : align === "right" ? 0.975 : settings.x ?? 0.5;
    const eventX = translation ? event?.translation_anchor_x : event?.anchor_x;
    const eventY = translation ? event?.translation_y : event?.y;
    return {
      x: config.x ?? eventX ?? defaultX,
      y: config.y ?? eventY ?? defaultY,
      align,
    };
  }

  const running = task.status === "running";
  const issues = lyrics
    .map((line, index) => {
      const reasons: string[] = [];
      if (line.confidence != null && line.confidence < 0.6) reasons.push("辨識信心較低");
      if (line.words?.some((word) => word.confidence != null && word.confidence < 0.5)) reasons.push("部分字詞需確認");
      if (index > 0 && line.start < lyrics[index - 1].end - 0.01) reasons.push("與前一句時間重疊");
      if (settings.layout === "bilingual" && !line.translation?.trim()) reasons.push("缺少翻譯");
      return { index, line, reasons };
    })
    .filter((item) => item.reasons.length);
  const reduced = events.filter((event) => event.size < settings.size * (Math.min(data.width, data.height) / 1080) - 0.5);
  const sources = Array.from(new Set(lyrics.map((line) => SOURCE_LABELS[line.source || ""] || (line.source ? line.source : "使用者提供"))));
  const selectedLine = selected >= 0 ? lyrics[selected] : undefined;
  const burnedFilm = !data.has_clean_video && data.has_film;

  return (
    <section className="subtitle-page" data-testid="subtitle-page" data-review-dirty={saveState !== "saved" || dictionaryDirty ? "1" : "0"}>
      <div className="panel">
        <div className="pm-heading">
          <div>
            <h2 className="page-title">字幕設定</h2>
            <p className="placeholder">
              {lyrics.length ? `${lyrics.length} 句歌詞 · 來源：${sources.join("、")}` : "目前沒有歌詞，可自動產生、匯入或手動新增。"}
            </p>
          </div>
          <div className="pm-actions">
            <span className={`save-state ${saveState}`} data-testid="subtitle-save-state" role="status">
              {saveState === "saved" ? "已保存" : saveState === "saving" ? "保存中…" : "保存失敗"}
            </span>
          </div>
        </div>
        {saveError ? (
          <div className="error sub-error">
            <span>保存失敗：{saveError}</span>
            <button type="button" className="secondary" onClick={() => void flushRef.current().catch(() => undefined)}>重試保存</button>
            <button
              type="button"
              className="secondary"
              onClick={() => {
                if (window.confirm("重新載入會捨棄本頁尚未保存的修改，確定繼續？")) void load();
              }}
            >
              重新載入
            </button>
          </div>
        ) : null}
        {error ? <p className="error">{error}</p> : null}
        {readOnly ? <p className="message">{isActiveJob(project.job) ? "專案處理中，完成後可編輯字幕。" : "這個專案目前只能檢視。"}</p> : null}

      </div>

      <div className={`sub-main-grid${styleCollapsed ? " collapsed" : ""}`}>
        <div className="panel sub-preview-panel">
          <div className="sub-stage-wrap">
            <div className="sub-stage" style={{ aspectRatio: `${data.width} / ${data.height}`, width: data.width < data.height ? `min(100%, ${Math.round((62 * data.width) / data.height)}vh)` : "100%" }}>
              {videoSource ? (
                <video
                  ref={video}
                  src={videoSource}
                  preload="metadata"
                  playsInline
                  onLoadedMetadata={loaded}
                  onError={() => setVideoError(true)}
                  onClick={() => {
                    const element = video.current;
                    if (!element) return;
                    if (element.paused) void element.play().catch(() => undefined);
                    else element.pause();
                  }}
                  data-testid="subtitle-video"
                />
              ) : (
                <>
                  <div className="sub-no-video">這個專案還沒有成片，可先配合音樂編輯字幕。</div>
                  <audio ref={audio} src={mediaUrl(project.id, "audio")} preload="metadata" onLoadedMetadata={loaded} />
                </>
              )}
              {showSubtitles ? (
                <SubtitleOverlay
                  media={media}
                  time={time}
                  events={events}
                  lyrics={lyrics}
                  settings={settings}
                  width={data.width}
                  height={data.height}
                  editable={!readOnly}
                  grid={grid}
                  sample={sample || (!lyrics.length) ? { start: 0, end: 1, text: selectedLine?.text || lyrics[0]?.text || "字幕樣式預覽" } : null}
                  onSelect={(index) => setSelected(index)}
                  onMoveRow={(row, x, y) => {
                    const current = docRef.current;
                    if (!current) return;
                    const config = subtitleRows(current.settings)[row];
                    const align =
                      config.align ||
                      (current.settings.layout === "bilingual" && row === 1
                        ? subtitleRows(current.settings)[0].align
                        : null) ||
                      current.settings.align ||
                      "center";
                    updateRows([row], { x, y, align });
                  }}
                />
              ) : null}
            </div>
          </div>
          {videoError ? <p className="error">無法播放預覽影片，請重新渲染後再試。</p> : null}
          {burnedFilm ? <p className="message">找不到無字幕的畫面。若目前成片已燒錄字幕，需重新渲染才能看到新的字幕效果。</p> : null}
          <div className="sub-transport">
            <button
              type="button"
              onClick={() => {
                const element = video.current || audio.current;
                if (!element) return;
                if (element.paused) void element.play().catch((err) => setError(errorText(err)));
                else element.pause();
              }}
              data-testid="subtitle-play"
            >
              {playing ? "暫停" : "播放"}
            </button>
            <span className="sub-clock" data-testid="subtitle-clock">{formatTime(Math.min(time, playbackDuration || time))} / {formatTime(playbackDuration)}</span>
            <input
              type="range"
              aria-label="播放位置"
              min={0}
              max={playbackDuration || 1}
              step={0.01}
              value={Math.min(time, playbackDuration || 1)}
              onChange={(e) => seek(Number(e.target.value))}
            />
          </div>
          <div className="pm-actions sub-view-options">
            <label className="toggle"><input type="checkbox" checked={showSubtitles} onChange={(e) => setShowSubtitles(e.target.checked)} /><span>顯示字幕</span></label>
            <label className="toggle"><input type="checkbox" checked={grid} onChange={(e) => setGrid(e.target.checked)} /><span>顯示格線</span></label>
            <label className="toggle"><input type="checkbox" checked={sample} onChange={(e) => setSample(e.target.checked)} /><span>空白處顯示樣式範例</span></label>
            <button
              type="button"
              className="secondary sub-style-toggle"
              aria-expanded={!styleCollapsed}
              aria-controls="subtitle-style-panel"
              data-testid="subtitle-style-toggle"
              onClick={() => {
                const next = !styleCollapsed;
                setStyleCollapsed(next);
                try {
                  window.localStorage.setItem("amv.subtitles.styleCollapsed", next ? "1" : "0");
                } catch {
                  // The panel can still be toggled when storage is unavailable.
                }
              }}
            >
              {styleCollapsed ? "展開樣式設定" : "收起樣式設定"}
            </button>
          </div>
          {reduced.length ? (
            <p className="meta">
              有 {reduced.length} 句較長的歌詞已縮小字級。
              <button type="button" className="sub-link" onClick={() => select(reduced[0].index, true)}>查看第一句</button>
            </p>
          ) : null}
        </div>

        <aside id="subtitle-style-panel" className="panel sub-style" aria-label="字幕樣式設定" hidden={styleCollapsed}>
          <fieldset disabled={readOnly}>
            <h3>排版與樣式</h3>
            <label className="pm-field">
              <span>字幕排版</span>
              <select data-testid="subtitle-layout" value={settings.layout} onChange={(e) => editSettings({ layout: e.target.value as SubtitleSettings["layout"] })}>
                <option value="single">單排</option>
                <option value="double">雙排交替</option>
                <option value="bilingual">雙排：原文與翻譯</option>
              </select>
            </label>
            <label className="toggle sub-check">
              <input type="checkbox" data-testid="subtitle-early" checked={settings.early} onChange={(e) => editSettings({ early: e.target.checked })} />
              <span>所有字幕提前 3 秒顯示</span>
            </label>
            {settings.early ? (
              <p className="meta">
                {settings.layout === "double"
                  ? "下一句會提前出現在另一排，前一句保留到唱完。"
                  : "前一句淡出後，下一句才淡入。若要看完整句，可改用雙排交替。"}
                實際演唱時間不變。
              </p>
            ) : null}

            <label className="pm-field">
              <span>字型</span>
              <select value={settings.font} onChange={(e) => editSettings({ font: e.target.value })}>
                {data.fonts.map((font) => <option key={font} value={font}>{font}</option>)}
              </select>
            </label>

            <div className="pm-field">
              <span>字級（以 1080p 為基準）</span>
              <div className="sub-range">
                <input type="range" aria-label="字幕字級" data-testid="subtitle-size" min={36} max={200} step={1} value={Math.max(36, settings.size)} onChange={(e) => editSettings({ size: Number(e.target.value) })} />
                <NumberField label="" testId="subtitle-size-input" value={settings.size} min={24} max={200} step={1} onCommit={(value) => editSettings({ size: Math.round(clamp(value, 24, 200)) })} />
              </div>
              <div className="sub-presets">
                {[[56, "小"], [72, "中"], [96, "大"], [128, "特大"], [200, "最大"]].map(([value, label]) => (
                  <button type="button" key={value} className={settings.size === value ? "active" : "secondary"} onClick={() => editSettings({ size: Number(value) })}>
                    {label}
                  </button>
                ))}
              </div>
              <small className="meta">目前輸出 {data.width}×{data.height}，實際字級 {Math.round(settings.size * Math.min(data.width, data.height) / 1080)} 像素</small>
            </div>

            <div className="sub-colors">
              <label className="pm-field"><span>文字顏色</span><input type="color" value={settings.color} onChange={(e) => editSettings({ color: e.target.value })} /></label>
              <label className="pm-field"><span>描邊顏色</span><input type="color" value={settings.outline_color} onChange={(e) => editSettings({ outline_color: e.target.value })} /></label>
              <label className="pm-field"><span>演唱變色</span><input type="color" value={settings.highlight_color} onChange={(e) => editSettings({ highlight_color: e.target.value })} /></label>
            </div>
            <label className="pm-field">
              <span>描邊 {settings.outline}</span>
              <input type="range" min={0} max={12} value={settings.outline} onChange={(e) => editSettings({ outline: Number(e.target.value) })} />
            </label>
            <label className="pm-field">
              <span>陰影 {settings.shadow}</span>
              <input type="range" min={0} max={12} value={settings.shadow} onChange={(e) => editSettings({ shadow: Number(e.target.value) })} />
            </label>
            <label className="toggle sub-check"><input type="checkbox" checked={settings.bold} onChange={(e) => editSettings({ bold: e.target.checked })} /><span>粗體</span></label>

            <h3>位置與對齊</h3>
            {(settings.layout === "single" ? [0] : [0, 1]).map((row) => {
              const position = rowPosition(row);
              const label =
                settings.layout === "single"
                  ? "字幕"
                  : settings.layout === "bilingual"
                    ? row === 0 ? "上排（原文）" : "下排（翻譯）"
                    : row === 0 ? "上排" : "下排";
              return (
                <div className="sub-position-row" key={row} data-testid={`subtitle-position-${row}`}>
                  {settings.layout !== "single" ? <strong>{label}</strong> : null}
                  <div className="sub-presets" role="group" aria-label={`${label}對齊`}>
                    {ALIGNMENTS.map(([align, name]) => (
                      <button
                        type="button"
                        key={align}
                        className={position.align === align ? "active" : "secondary"}
                        aria-pressed={position.align === align}
                        data-testid={`subtitle-align-${row}-${align}`}
                        onClick={() => {
                          if (settings.layout === "bilingual" && row === 0) {
                            const current = docRef.current!;
                            const rows = subtitleRows(current.settings);
                            // Keep the translation's existing alignment when only the original changes.
                            if (rows[1].align == null && (rows[1].x != null || rows[1].y != null)) {
                              rows[1] = { ...rows[1], align: rowPosition(1).align };
                              change({
                                settings: {
                                  ...current.settings,
                                  rows: [{ ...rows[0], align, x: null }, rows[1]],
                                },
                                lyrics: current.lyrics.map(({ x: _x, y: _y, ...line }) => line),
                              });
                              return;
                            }
                          }
                          updateRows([row], { align, x: null });
                        }}
                      >
                        {name}
                      </button>
                    ))}
                  </div>
                  <label className="pm-field">
                    <span>水平位置 {Math.round(position.x * 100)}%</span>
                    <input
                      type="range"
                      aria-label={`${label}水平位置`}
                      data-testid={`subtitle-x-${row}`}
                      min={0}
                      max={100}
                      step={0.5}
                      value={Math.round(position.x * 200) / 2}
                      onChange={(e) => updateRows([row], { x: Number(e.target.value) / 100, align: position.align })}
                    />
                  </label>
                  <label className="pm-field">
                    <span>垂直位置 {Math.round(position.y * 100)}%</span>
                    <input
                      type="range"
                      aria-label={`${label}垂直位置`}
                      data-testid={`subtitle-y-${row}`}
                      min={0}
                      max={100}
                      step={0.5}
                      value={Math.round(position.y * 200) / 2}
                      onChange={(e) => updateRows([row], { y: Number(e.target.value) / 100 })}
                    />
                  </label>
                </div>
              );
            })}
            <label className="pm-field">
              <span>底部邊距 {settings.margin}</span>
              <input
                type="range"
                data-testid="subtitle-margin"
                min={0}
                max={400}
                value={settings.margin}
                onChange={(e) => {
                  const current = docRef.current!;
                  const rows = subtitleRows(current.settings);
                  // Preserve horizontal placement when returning to the bottom margin.
                  const preserved = rows.map((row, index) => {
                    if (current.settings.x == null || row.x != null) return { ...row, y: null };
                    const align = row.align || current.settings.align || "center";
                    return align === "center" ? { ...row, x: current.settings.x, y: null } : { ...row, y: null };
                  });
                  editSettings({ margin: Number(e.target.value), x: null, y: null, rows: preserved });
                }}
              />
            </label>
            <div className="sub-presets">
              <button
                type="button"
                className="secondary"
                onClick={() => {
                  const current = docRef.current!;
                  editSettings({
                    y: 0.18,
                    x: current.settings.x ?? 0.5,
                    rows: subtitleRows(current.settings).map((row) => ({ ...row, y: null })),
                  });
                }}
              >
                上方
              </button>
              <button
                type="button"
                className="secondary"
                onClick={() => {
                  const current = docRef.current!;
                  editSettings({
                    y: 0.5,
                    x: current.settings.x ?? 0.5,
                    rows: subtitleRows(current.settings).map((row) => ({ ...row, y: null })),
                  });
                }}
              >
                中央
              </button>
              <button
                type="button"
                className="secondary"
                onClick={() => {
                  const current = docRef.current!;
                  change({
                    settings: {
                      ...current.settings,
                      x: null,
                      y: null,
                      align: "center",
                      rows: [
                        { x: null, y: null, align: null },
                        { x: null, y: null, align: null },
                      ],
                    },
                    lyrics: current.lyrics.map(({ x: _x, y: _y, ...line }) => line),
                  });
                }}
              >
                恢復預設位置
              </button>
            </div>
            <p className="meta">
              {settings.layout === "single"
                ? "長按預覽中的字幕即可拖曳位置。"
                : "長按預覽中的字幕，可分別拖曳上排或下排。同一排的字幕會一起移動。"}
            </p>

          </fieldset>
        </aside>
      </div>

      <div className="panel sub-list-panel">
        <div className="pm-heading">
          <h3>歌詞清單</h3>
          <div className="pm-actions">
            <input className="sub-search" aria-label="搜尋歌詞" placeholder="搜尋歌詞" value={filter} onChange={(e) => setFilter(e.target.value)} />
            {data.can_undo ? <button type="button" className="secondary" disabled={busy || readOnly} onClick={() => void taskAction("undo")}>復原上一版字幕</button> : null}
            {lyrics.length ? (
              <>
                {["ass", "srt", "lrc"].map((format) => (
                  <a
                    key={format}
                    className="download secondary-link"
                    href={url("/download", { format })}
                    onClick={(event) => {
                      if (changes.current !== savedChanges.current) {
                        event.preventDefault();
                        const href = url("/download", { format });
                        void flushRef.current().then(() => {
                          const link = document.createElement("a");
                          link.href = href;
                          link.download = "";
                          link.click();
                        }).catch(() => undefined);
                      }
                    }}
                  >
                    下載 {format.toUpperCase()}
                  </a>
                ))}
              </>
            ) : null}
          </div>
        </div>

        {error ? <p className="error">{error}</p> : null}
        <div className="sub-list-tools" data-testid="subtitle-list-tools">
          <div className="pm-actions">
            <button type="button" disabled={readOnly || running} onClick={() => setPanel(panel === "auto" ? "none" : "auto")} data-testid="subtitle-auto-open">
              自動產生字幕
            </button>
            <button type="button" className="secondary" disabled={readOnly} onClick={() => setPanel(panel === "import" ? "none" : "import")} data-testid="subtitle-import-open">
              匯入字幕
            </button>
            <button type="button" className="secondary" disabled={readOnly} onClick={addLine} data-testid="subtitle-add">
              新增歌詞
            </button>
            <button type="button" className="secondary" aria-expanded={panel === "dictionary"} onClick={() => setPanel(panel === "dictionary" ? "none" : "dictionary")} data-testid="subtitle-dictionary-open">
              專案讀音字典
            </button>
            <button type="button" className="secondary" aria-expanded={panel === "song"} onClick={() => setPanel(panel === "song" ? "none" : "song")}>
              歌曲資訊
            </button>
          </div>
          <fieldset className="sub-annotation-tools" disabled={readOnly}>
            <label className="pm-field sub-inline-field">
              <span>標音</span>
              <select
                data-testid="subtitle-annotation"
                value={settings.annotation}
                onChange={(e) => {
                  const value = e.target.value as SubtitleSettings["annotation"];
                  if (value === "none" || !lyrics.length) editSettings({ annotation: value });
                  else void annotate(false, value);
                }}
              >
                <option value="none">不標音</option>
                <option value="hiragana">日文平假名</option>
                <option value="romaji">日文羅馬字</option>
                <option value="pinyin">中文拼音</option>
                <option value="zhuyin">中文注音</option>
              </select>
            </label>
            <label className="toggle sub-check">
              <input
                type="checkbox"
                data-testid="subtitle-karaoke"
                checked={settings.karaoke}
                onChange={(e) => {
                  const current = docRef.current!;
                  const enabled = e.target.checked;
                  change({
                    settings: { ...current.settings, karaoke: enabled },
                    lyrics: enabled
                      ? current.lyrics.map((line) =>
                          line.words?.length && line.words.map((word) => word.text).join("") === line.text
                            ? line
                            : { ...line, words: distribute(line.text, line.start, line.end) },
                        )
                      : current.lyrics,
                  });
                }}
              />
              <span>逐字變色</span>
            </label>
            <div className="pm-actions">
              <button type="button" className="secondary" disabled={busy || !lyrics.length} onClick={() => void annotate(false)}>重新標音</button>
              <button type="button" className="secondary" disabled={busy || !lyrics.length} onClick={() => void annotate(true)}>AI 翻譯成繁體中文</button>
            </div>
          </fieldset>
        </div>

        {panel === "song" || panel === "auto" ? (
        <fieldset className="sub-source" disabled={readOnly}>
          <label className="pm-field">
            <span>歌曲名稱</span>
            <input value={settings.title} maxLength={200} placeholder={(data.audio_name || "").replace(/\.[^.]+$/, "") || "自動讀取音檔資訊"} onChange={(e) => editSettings({ title: e.target.value })} />
          </label>
          <label className="pm-field">
            <span>歌手</span>
            <input value={settings.artist} maxLength={200} onChange={(e) => editSettings({ artist: e.target.value })} />
          </label>
          <label className="pm-field">
            <span>歌詞語言</span>
            <select value={settings.language} onChange={(e) => editSettings({ language: e.target.value as SubtitleSettings["language"] })}>
              <option value="auto">自動判斷</option>
              <option value="ja">日文</option>
              <option value="zh">中文</option>
              <option value="en">英文</option>
              <option value="ko">韓文</option>
            </select>
          </label>
        </fieldset>
        ) : null}

        {panel === "dictionary" ? (
          <SubtitleDictionary
            value={dictionary}
            lyrics={lyrics}
            disabled={readOnly}
            busy={busy}
            onChange={(value) => {
              setDictionary(value);
              setDictionaryDirty(true);
              dictionaryRef.current = { text: value, dirty: true };
            }}
            onApply={() => {
              if (!lyrics.length) {
                void run(async () => {
                  await flushRef.current();
                });
              } else {
                void annotate(false, undefined, true);
              }
            }}
            onClose={() => {
              try {
                commitDictionary();
                setError("");
                setPanel("none");
              } catch (err) {
                setError(errorText(err));
              }
            }}
          />
        ) : null}


        {panel === "auto" ? (
          <div className="sub-panel" data-testid="subtitle-auto-panel">
            <p className="meta">平台會搜尋網路歌詞、分離人聲、辨識內容並標示時間。產生的草稿需經你確認後才會套用。</p>
            <div className="pm-actions">
              <select aria-label="字幕產生方式" value={mode} onChange={(e) => setMode(e.target.value)} disabled={running || readOnly}>
                <option value="auto">自動：搜尋網路歌詞，找不到時辨識人聲</option>
                <option value="web">優先使用網路歌詞</option>
                <option value="asr">只從分離的人聲辨識</option>
                <option value="align" disabled={!lyrics.length}>將目前歌詞對齊人聲</option>
              </select>
              <button type="button" disabled={busy || running || readOnly} onClick={() => void generate()} data-testid="subtitle-generate">開始產生</button>
            </div>
            <div className="sub-lookup">
              <form className="pm-actions" onSubmit={(e) => { e.preventDefault(); void search(); }}>
                <input
                  aria-label="歌詞搜尋關鍵字"
                  data-testid="subtitle-lookup"
                  maxLength={2000}
                  placeholder="留空則用歌曲資訊搜尋；也可輸入關鍵字、一句歌詞或歌詞網址"
                  value={lookup}
                  disabled={running || readOnly}
                  onChange={(e) => setLookup(e.target.value)}
                />
                <button type="submit" className="secondary" disabled={busy || running || readOnly} data-testid="subtitle-lookup-submit">
                  {searching ? "搜尋中…" : "搜尋網路歌詞"}
                </button>
                {lookupState && !lookupState.broad && !lookupState.empty ? (
                  <button type="button" className="secondary" disabled={busy || running || readOnly} onClick={() => void search(true)} data-testid="subtitle-lookup-broad">
                    搜尋更多來源
                  </button>
                ) : null}
              </form>
              {lookupState || (task.status === "succeeded" && task.source === "asr" && task.mode !== "asr") ? (
                <p className="meta" data-testid="subtitle-lookup-hint">
                  {lookupState?.empty ? "沒有找到歌詞，可換個關鍵字、改用語音辨識或匯入歌詞。" : "找不到想要的版本？"}{" "}
                  <a
                    href={lyricSearchLink(lookupState?.term || [settings.title || task.title || (data.audio_name || "").replace(/\.[^.]+$/, ""), settings.artist || task.artist].filter(Boolean).join(" "))}
                    target="_blank"
                    rel="noreferrer"
                  >
                    用瀏覽器搜尋
                  </a>
                  ，再把歌詞網址貼到上面，或直接
                  <button type="button" className="sub-link" disabled={readOnly} onClick={() => setPanel("import")}>貼上歌詞</button>。
                </p>
              ) : null}
            </div>
          </div>
        ) : null}

        {panel === "import" ? (
          <div className="sub-panel" data-testid="subtitle-import-panel">
            <input
              ref={fileInput}
              type="file"
              accept=".txt,.lrc,.json,.srt,.vtt,.ass,.ssa"
              aria-label="選擇字幕檔"
              onChange={(event) => {
                const file = event.target.files?.[0];
                if (!file) return;
                if (file.size > 1_000_000) {
                  setError("字幕檔請小於 1 MB。");
                  return;
                }
                void file.text().then((text) => {
                  setImportText(text);
                  setImportName(file.name);
                });
              }}
            />
            <label className="pm-field">
              <span>或貼上歌詞</span>
              <textarea
                data-testid="subtitle-import-text"
                rows={5}
                value={importText}
                onChange={(e) => {
                  const text = e.target.value;
                  setImportText(text);
                  if (/-->/.test(text)) setImportName(text.trimStart().startsWith("WEBVTT") ? "lyrics.vtt" : "lyrics.srt");
                  else if (/^\[\d{1,2}:\d{2}/m.test(text)) setImportName("lyrics.lrc");
                  else if (text.trimStart().startsWith("[")) setImportName("lyrics.json");
                  else if (text.includes("[Events]")) setImportName("lyrics.ass");
                  else setImportName("lyrics.txt");
                }}
              />
            </label>
            <div className="pm-actions">
              <button type="button" disabled={busy || !importText.trim() || readOnly} onClick={() => void applyImport(false)} data-testid="subtitle-import-apply">匯入並取代目前歌詞</button>
              <button type="button" className="secondary" disabled={busy || !importText.trim() || readOnly} onClick={() => void applyImport(true)}>加入現有歌詞</button>
              <button type="button" className="secondary" onClick={() => setPanel("none")}>取消</button>
            </div>
          </div>
        ) : null}

        {panel === "auto" && candidates.length ? (
          <div className="sub-candidates" data-testid="subtitle-candidates">
            {candidates.map((candidate) => (
              <div className="sub-candidate" key={candidate.id}>
                <div>
                  <strong>{candidate.title || "未命名歌曲"}</strong>
                  <span>{candidate.artist ? ` · ${candidate.artist}` : ""}</span>
                  <div className="meta">
                    {[SOURCE_LABELS[candidate.source || ""] || candidate.source, candidate.instrumental ? "無人聲版" : candidate.synced ? "含時間軸" : "純文字", candidate.duration ? clock(candidate.duration) : "", candidate.instrumental ? "" : VERSION_LABELS[candidate.version || ""] ?? candidate.version, candidate.album]
                      .filter(Boolean)
                      .join(" · ")}
                    {candidate.url && /^https?:\/\//.test(candidate.url) ? (
                      <> · <a href={candidate.url} target="_blank" rel="noreferrer">來源網頁</a></>
                    ) : null}
                  </div>
                  {candidate.text ? (
                    <details className="sub-preview">
                      <summary>{candidate.text.split("\n").filter((line) => line.trim()).slice(0, 2).join(" / ")}</summary>
                      <div>{candidate.text}</div>
                    </details>
                  ) : null}
                </div>
                <button type="button" className="secondary" disabled={busy || running || readOnly || candidate.instrumental} onClick={() => void generate(candidate)}>
                  使用這份歌詞
                </button>
              </div>
            ))}
          </div>
        ) : null}

        {task.status ? (
          <div className="sub-panel" data-testid="subtitle-task">
            <div className="pm-heading">
              <div>
                <strong>{task.message}</strong>
                {task.source ? <span className="meta"> · 來源：{SOURCE_LABELS[task.source] || task.source}</span> : null}
              </div>
              <div className="pm-actions">
                {running ? (
                  <button type="button" className="secondary" onClick={() => void projectRequest(url("/cancel"), "POST").catch((err) => setError(errorText(err)))}>取消</button>
                ) : task.status === "succeeded" && task.lyrics?.length ? (
                  <>
                    <label className="toggle">
                      <input type="checkbox" checked={preserve} onChange={(e) => setPreserve(e.target.checked)} />
                      <span>保留鎖定與手動修改的句子</span>
                    </label>
                    <button type="button" disabled={busy || readOnly} onClick={() => void taskAction("apply")} data-testid="subtitle-apply">套用草稿</button>
                    <button type="button" className="secondary" disabled={busy || readOnly} onClick={() => void taskAction("discard")}>捨棄草稿</button>
                  </>
                ) : (
                  <button type="button" className="secondary" disabled={busy || readOnly} onClick={() => void taskAction("discard")}>關閉</button>
                )}
              </div>
            </div>
            {running ? <progress className="sub-progress" max={100} value={task.progress || 0} /> : null}
            {task.warnings?.length ? (
              <ul className="sub-warnings">{task.warnings.map((warning, index) => <li key={index}>{String(warning)}</li>)}</ul>
            ) : null}
            {task.status === "succeeded" && task.lyrics?.length ? (
              <details open>
                <summary>草稿 {task.lyrics.length} 句，目前已保存 {lyrics.length} 句</summary>
                <div className="sub-draft">
                  {task.lyrics.map((line, index) => (
                    <div key={index} className={lyrics[index]?.text === line.text ? "" : "different"}>
                      <span>{clock(line.start)}–{clock(line.end)}</span>
                      <span>{line.text}</span>
                      <span className="meta">{lyrics[index] && lyrics[index].text !== line.text ? `目前：${lyrics[index].text}` : ""}</span>
                    </div>
                  ))}
                </div>
              </details>
            ) : null}
          </div>
        ) : null}
        <div
          className="sub-timeline"
          data-testid="subtitle-timeline"
          onClick={(event) => {
            if (event.target !== event.currentTarget) return;
            const rect = event.currentTarget.getBoundingClientRect();
            seek(((event.clientX - rect.left) / rect.width) * duration);
          }}
        >
          {lyrics.map((line, index) => {
            const value = timelineDrag?.index === index ? timelineDrag : line;
            const total = duration || Math.max(1, ...lyrics.map((item) => item.end));
            return (
              <div
                key={line.id || index}
                className={`sub-block row-${settings.layout === "double" ? index % 2 : 0}${selected === index ? " selected" : ""}${timelineDrag?.index === index ? " moving" : ""}`}
                style={{ left: `${(value.start / total) * 100}%`, width: `${Math.max(0.3, ((value.end - value.start) / total) * 100)}%` }}
                title={`${clock(line.start)}–${clock(line.end)} ${line.text}`}
                onPointerDown={(e) => timelineDown(e, index, "move")}
                onPointerMove={timelineMove}
                onPointerUp={timelineUp}
                onPointerCancel={stopTimeline}
                onLostPointerCapture={() => {
                  if (drag.current) stopTimeline();
                }}
              >
                <span className="sub-edge left" onPointerDown={(e) => timelineDown(e, index, "start")} />
                <span className="sub-block-text">{line.text}</span>
                <span className="sub-edge right" onPointerDown={(e) => timelineDown(e, index, "end")} />
              </div>
            );
          })}
          <div className="sub-playhead" style={{ left: `${duration ? (time / duration) * 100 : 0}%` }} />
        </div>

        {issues.length ? (
          <details className="sub-issues">
            <summary>{issues.length} 句歌詞需要檢查</summary>
            <div className="pm-actions">
              {issues.slice(0, 100).map((item) => (
                <button type="button" className="secondary" key={item.index} onClick={() => select(item.index, true)}>
                  第 {item.index + 1} 句：{item.reasons.join("、")}
                </button>
              ))}
            </div>
          </details>
        ) : null}

        {!lyrics.length ? <p className="placeholder">尚無歌詞。</p> : null}
        <div className="sub-lines">
          {lyrics.map((line, index) => {
            if (filter && !`${line.text} ${line.translation || ""}`.toLowerCase().includes(filter.toLowerCase())) return null;
            const disabled = readOnly || Boolean(line.locked);
            return (
              <div
                key={line.id || `line-${index}`}
                ref={(element) => {
                  if (element) rows.current.set(index, element);
                  else rows.current.delete(index);
                }}
                className={`sub-line${selected === index ? " selected" : ""}${time >= line.start && time < line.end ? " current" : ""}`}
                data-testid="subtitle-line"
              >
                <div className="sub-line-main">
                  <button type="button" className="secondary sub-number" onClick={() => select(index)} aria-label={`播放第 ${index + 1} 句`}>{index + 1}</button>
                  <NumberField label="開始" value={line.start} min={0} max={duration || undefined} disabled={disabled} onCommit={(value) => setLineTime(index, value, line.end)} />
                  <NumberField label="結束" value={line.end} min={0} max={duration || undefined} disabled={disabled} onCommit={(value) => setLineTime(index, line.start, value)} />
                  <div className="sub-line-text">
                    <input
                      aria-label={`第 ${index + 1} 句歌詞`}
                      value={line.text}
                      maxLength={200}
                      disabled={disabled}
                      onFocus={() => setSelected(index)}
                      onChange={(e) => {
                        const text = e.target.value;
                        editLine(index, (value) => {
                          const next = { ...value, text };
                          if (settings.karaoke) next.words = distribute(text, value.start, value.end);
                          else delete next.words;
                          return next;
                        });
                      }}
                    />
                    {settings.layout === "bilingual" || line.translation ? (
                      <input
                        aria-label={`第 ${index + 1} 句翻譯`}
                        placeholder="翻譯"
                        value={line.translation || ""}
                        maxLength={400}
                        disabled={disabled}
                        onChange={(e) => editLine(index, { translation: e.target.value })}
                      />
                    ) : null}
                  </div>
                  <div className="sub-line-actions">
                    <button type="button" className="secondary" disabled={disabled} onClick={() => splitLine(index)}>拆分</button>
                    <button type="button" className="secondary" disabled={disabled || index + 1 >= lyrics.length || lyrics[index + 1].locked} onClick={() => mergeLine(index)}>合併下一句</button>
                    <button
                      type="button"
                      className="secondary"
                      disabled={readOnly}
                      aria-pressed={Boolean(line.locked)}
                      onClick={() => {
                        const current = docRef.current!;
                        editLines(current.lyrics.map((item, i) => (i === index ? { ...item, locked: !item.locked } : item)));
                      }}
                    >
                      {line.locked ? "解除鎖定" : "鎖定"}
                    </button>
                    <button type="button" className="secondary" disabled={disabled} onClick={() => deleteLine(index)}>刪除</button>
                  </div>
                </div>
                {selected === index ? (
                  <details className="sub-words" open={settings.annotation !== "none"}>
                    <summary>逐字時間與讀音</summary>
                    <div className="sub-word-list">
                      {(line.words?.length ? line.words : []).map((word, wordIndex) => (
                        <div className="sub-word" key={wordIndex}>
                          <span>{word.text.trim() || "空白"}</span>
                          <input
                            aria-label={`${word.text}的讀音`}
                            placeholder="讀音"
                            value={word.reading || ""}
                            disabled={disabled}
                            onChange={(e) =>
                              editLine(index, (value) => ({
                                ...value,
                                words: (value.words || []).map((item, i) => (i === wordIndex ? { ...item, reading: e.target.value } : item)),
                              }))
                            }
                          />
                          <div>
                            <input
                              type="number"
                              step={0.01}
                              aria-label={`${word.text}開始時間`}
                              value={word.start}
                              disabled={disabled}
                              onChange={(e) => {
                                const start = Number(e.target.value);
                                editLine(index, (value) => ({
                                  ...value,
                                  words: (value.words || []).map((item, i) => (i === wordIndex ? { ...item, start } : item)),
                                }));
                              }}
                            />
                            <input
                              type="number"
                              step={0.01}
                              aria-label={`${word.text}結束時間`}
                              value={word.end}
                              disabled={disabled}
                              onChange={(e) => {
                                const end = Number(e.target.value);
                                editLine(index, (value) => ({
                                  ...value,
                                  words: (value.words || []).map((item, i) => (i === wordIndex ? { ...item, end } : item)),
                                }));
                              }}
                            />
                          </div>
                        </div>
                      ))}
                      {!line.words?.length ? (
                        <button type="button" className="secondary" disabled={disabled} onClick={() => editLine(index, { words: distribute(line.text, line.start, line.end) })}>
                          建立逐字時間
                        </button>
                      ) : null}
                    </div>
                    {line.x != null ? (
                      <button
                        type="button"
                        className="secondary"
                        disabled={disabled}
                        onClick={() => {
                          const current = docRef.current!;
                          editLines(current.lyrics.map((item, i) => {
                            if (i !== index) return item;
                            const next = { ...item };
                            delete next.x;
                            delete next.y;
                            return next;
                          }));
                        }}
                      >
                        這句改用整體位置
                      </button>
                    ) : null}
                  </details>
                ) : null}
              </div>
            );
          })}
        </div>
      </div>

      <WorkflowFooter
        back={<button type="button" className="secondary" disabled={!project.has_plan} onClick={() => go("review")}>返回人工審核</button>}
        info={saveState === "failed" ? "請先修正保存錯誤。" : `${LAYOUT_LABELS[settings.layout]} · 字級 ${settings.size}${project.render_pending ? " · 有修改尚未渲染" : ""}`}
      >
        <button type="button" className="workflow-primary" data-testid="subtitle-next" onClick={() => go("export")}>下一步：輸出設定</button>
      </WorkflowFooter>
    </section>
  );
}
