import { PointerEvent as ReactPointerEvent, useEffect, useMemo, useRef, useState } from "react";
import { WorkflowFooter, registerSaver, setSaveStatus } from "./workflow";
import {
  Material,
  MaterialStatus,
  MaterialsPayload,
  Project,
  formatTime,
  isActiveJob,
  isReadOnly,
  mediaUrl,
  projectBase,
  projectRequest,
  thumbnailUrl,
} from "./projects";
import { errorText } from "./ProjectsPage";
import { AnalysisNotes, SceneTags, textList } from "./AnalysisNotes";

type Props = {
  project: Project;
  initialVideo?: string;
  initialScene?: number;
  onOpenReview: () => void;
  onContinue: (project: Project) => void;
};

const PAGE_SIZE = 40;
const STATUS: Record<MaterialStatus, string> = {
  available: "保留",
  preferred: "優先使用",
  excluded: "已排除",
};

function keyOf(item: { video_id: string; scene_id: number }): string {
  return `${item.video_id}:${item.scene_id}`;
}

function tagsOf(item: Material): string[] {
  return textList((item as Material & { tags?: unknown }).tags);
}

function round(value: number): number {
  return Number(value.toFixed(3));
}

function editable(item: Material) {
  return {
    video_id: item.video_id,
    scene_id: item.scene_id,
    start_time: item.start_time,
    end_time: item.end_time,
    status: item.status,
    parts: item.parts || [],
    note: item.note || "",
  };
}

function adjusted(item: Material): boolean {
  return (
    Math.abs(item.start_time - item.original_start) > 0.001 ||
    Math.abs(item.end_time - item.original_end) > 0.001 ||
    (item.parts || []).length > 0 ||
    item.status !== "available" ||
    Boolean(item.note)
  );
}

export default function MaterialsPage({ project, initialVideo, initialScene, onOpenReview, onContinue }: Props) {
  const [items, setItems] = useState<Material[]>([]);
  const [savedItems, setSavedItems] = useState<Record<string, string>>({});
  const [selectedKey, setSelectedKey] = useState("");
  const [filter, setFilter] = useState(project.has_plan ? "used" : "all");
  const [query, setQuery] = useState("");
  const [videoFilter, setVideoFilter] = useState("");
  const [page, setPage] = useState(0);
  const [checked, setChecked] = useState<Set<string>>(new Set());
  const [time, setTime] = useState(0);
  const [loop, setLoop] = useState(true);
  const [loading, setLoading] = useState(true);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [message, setMessage] = useState("");
  const [saveState, setSaveState] = useState("已保存");
  const [pending, setPending] = useState(false);
  const [notes, setNotes] = useState<string[]>([]);
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const sourceRef = useRef<HTMLDivElement | null>(null);
  const itemsRef = useRef<Material[]>([]);
  const savedRef = useRef<Record<string, string>>({});
  const revisionRef = useRef<number | undefined>(undefined);
  const resetsRef = useRef<Set<string>>(new Set());
  const savingRef = useRef<Promise<boolean> | null>(null);
  const readOnly = isReadOnly(project) || isActiveJob(project.job);
  const base = projectBase(project.id);

  itemsRef.current = items;
  const selected = items.find((item) => keyOf(item) === selectedKey) || null;
  const selectedRef = useRef<Material | null>(null);
  selectedRef.current = selected;

  function load(payload: MaterialsPayload, keepSelection = true) {
    const list = payload.materials || [];
    const snapshot: Record<string, string> = {};
    list.forEach((item) => {
      snapshot[keyOf(item)] = JSON.stringify(editable(item));
    });
    setItems(list);
    itemsRef.current = list;
    setSavedItems(snapshot);
    savedRef.current = snapshot;
    revisionRef.current = payload.revision;
    resetsRef.current.clear();
    setPending(Boolean(payload.pending));
    setNotes(textList((payload as MaterialsPayload & { notes?: unknown }).notes));
    setSelectedKey((current) => {
      if (keepSelection && current && list.some((item) => keyOf(item) === current)) return current;
      if (initialVideo != null && initialScene != null) {
        const found = list.find((item) => item.video_id === initialVideo && Number(item.scene_id) === Number(initialScene));
        if (found) return keyOf(found);
      }
      const first = list.find((item) => (item.used || []).length > 0) || list[0];
      return first ? keyOf(first) : "";
    });
  }

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    projectRequest<MaterialsPayload>(`${base}/materials`)
      .then((payload) => {
        if (cancelled) return;
        load(payload, false);
        if (initialVideo != null && initialScene != null) {
          const found = payload.materials.find(
            (item) => item.video_id === initialVideo && Number(item.scene_id) === Number(initialScene),
          );
          if (found && !(found.used || []).length) setFilter("all");
        }
      })
      .catch((err) => {
        if (!cancelled) setError(errorText(err));
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [project.id, project.active_job_id]);

  const videos = useMemo(() => {
    const map = new Map<string, string>();
    items.forEach((item) => map.set(item.video_id, item.video_name || item.video_id));
    return Array.from(map.entries());
  }, [items]);

  const filtered = useMemo(() => {
    const text = query.trim().toLowerCase();
    return items.filter((item) => {
      const used = (item.used || []).length > 0;
      if (filter === "used" && !used) return false;
      if (filter === "unused" && (used || item.status === "excluded")) return false;
      if (filter === "excluded" && item.status !== "excluded") return false;
      if (filter === "adjusted" && !adjusted(item)) return false;
      if (videoFilter && item.video_id !== videoFilter) return false;
      if (!text) return true;
      return [item.video_name, item.caption, ...tagsOf(item), item.shot_scale, item.note, (item.character_score || 0) >= 0.5 ? "角色" : ""]
        .filter(Boolean)
        .join(" ")
        .toLowerCase()
        .includes(text);
    });
  }, [items, filter, query, videoFilter]);

  const pageCount = Math.max(1, Math.ceil(filtered.length / PAGE_SIZE));
  const visible = filtered.slice(page * PAGE_SIZE, (page + 1) * PAGE_SIZE);

  useEffect(() => {
    if (page >= pageCount) setPage(Math.max(0, pageCount - 1));
  }, [page, pageCount]);

  const initialLocated = useRef(false);
  useEffect(() => {
    if (initialLocated.current || !selectedKey || !initialVideo) return;
    const index = filtered.findIndex((item) => keyOf(item) === selectedKey);
    if (index >= 0) {
      setPage(Math.floor(index / PAGE_SIZE));
      initialLocated.current = true;
    }
  }, [selectedKey, filtered, initialVideo]);

  const dirtyKeys = useMemo(
    () => items.filter((item) => savedItems[keyOf(item)] !== JSON.stringify(editable(item))).map(keyOf),
    [items, savedItems],
  );
  const dirty = dirtyKeys.length > 0;

  function change(key: string, updater: (item: Material) => Material) {
    if (readOnly) return;
    const next = itemsRef.current.map((item) => (keyOf(item) === key ? updater(item) : item));
    itemsRef.current = next;
    setItems(next);
    setError("");
  }

  function setRange(key: string, start: number, end: number) {
    change(key, (item) => {
      let nextStart = Math.max(item.original_start, Math.min(start, item.original_end - 0.4));
      let nextEnd = Math.min(item.original_end, Math.max(end, item.original_start + 0.4));
      if (nextEnd - nextStart < 0.4) {
        if (Math.abs(start - item.start_time) > 0.0001) nextStart = nextEnd - 0.4;
        else nextEnd = nextStart + 0.4;
      }
      nextStart = Math.max(item.original_start, round(nextStart));
      nextEnd = Math.min(item.original_end, round(nextEnd));
      const originalParts = item.parts || [];
      let parts = originalParts
        .map((part) => ({
          start_time: Math.max(part.start_time, nextStart),
          end_time: Math.min(part.end_time, nextEnd),
        }))
        .filter((part) => part.end_time - part.start_time >= 0.4);
      if (originalParts.length) {
        if (!parts.length) {
          parts = [];
        } else {
          if (Math.abs(originalParts[0].start_time - item.start_time) < 0.002) {
            parts[0] = { ...parts[0], start_time: nextStart };
          }
          if (Math.abs(originalParts[originalParts.length - 1].end_time - item.end_time) < 0.002) {
            parts[parts.length - 1] = { ...parts[parts.length - 1], end_time: nextEnd };
          }
        }
      }
      resetsRef.current.delete(key);
      return { ...item, start_time: nextStart, end_time: nextEnd, parts };
    });
  }

  async function saveAll(): Promise<boolean> {
    if (savingRef.current) {
      const ok = await savingRef.current;
      if (!ok) return false;
    }
    const changed = itemsRef.current.filter(
      (item) => savedRef.current[keyOf(item)] !== JSON.stringify(editable(item)),
    );
    if (!changed.length) return true;
    if (readOnly) return false;
    const sent: Record<string, string> = {};
    const payload = changed.map((item) => {
      const key = keyOf(item);
      sent[key] = JSON.stringify(editable(item));
      return { ...editable(item), ...(resetsRef.current.has(key) ? { reset: true } : {}) };
    });
    setSaveState("保存中");
    const task = (async () => {
      try {
        const result = await projectRequest<MaterialsPayload>(`${base}/materials`, "PUT", {
          revision: revisionRef.current,
          materials: payload,
        });
        revisionRef.current = result.revision;
        savedRef.current = { ...savedRef.current, ...sent };
        setSavedItems(savedRef.current);
        setPending(Boolean(result.pending));
        const server = new Map(result.materials.map((item) => [keyOf(item), item]));
        const merged = itemsRef.current.map((item) => {
          const key = keyOf(item);
          const fresh = server.get(key);
          if (!fresh) return item;
          if (JSON.stringify(editable(item)) === savedRef.current[key]) return fresh;
          return { ...item, affected: fresh.affected, used: fresh.used };
        });
        const snapshots = { ...savedRef.current };
        result.materials.forEach((item) => {
          const key = keyOf(item);
          const local = itemsRef.current.find((entry) => keyOf(entry) === key);
          if (local && JSON.stringify(editable(local)) === savedRef.current[key]) {
            snapshots[key] = JSON.stringify(editable(item));
          }
        });
        savedRef.current = snapshots;
        setSavedItems(snapshots);
        itemsRef.current = merged;
        setItems(merged);
        Object.keys(sent).forEach((key) => resetsRef.current.delete(key));
        setSaveState("已保存");
        return true;
      } catch (err) {
        setSaveState("保存失敗");
        setError(errorText(err));
        return false;
      }
    })();
    savingRef.current = task;
    const ok = await task;
    savingRef.current = null;
    return ok;
  }

  const saveRef = useRef(saveAll);
  saveRef.current = saveAll;

  useEffect(() => {
    return registerSaver(async () => {
      const ok = await saveRef.current();
      if (!ok) throw new Error("素材調整尚未保存，請查看頁面上的錯誤說明。");
      return true;
    });
  }, []);
  useEffect(() => {
    setSaveStatus(saveState === "保存失敗" ? "保存失敗" : dirty ? "保存中" : "已保存");
  }, [saveState, dirty]);
  useEffect(() => () => setSaveStatus(""), []);

  useEffect(() => {
    if (!dirty || readOnly) return;
    setSaveState("尚未保存");
    const timer = window.setTimeout(() => void saveRef.current(), 900);
    return () => window.clearTimeout(timer);
  }, [items, dirty, readOnly]);

  useEffect(() => {
    const leave = (event: BeforeUnloadEvent) => {
      if (!dirty) return;
      event.preventDefault();
      event.returnValue = "";
    };
    window.addEventListener("beforeunload", leave);
    return () => window.removeEventListener("beforeunload", leave);
  }, [dirty]);

  useEffect(() => {
    return () => {
      const unsaved = itemsRef.current.some((item) => savedRef.current[keyOf(item)] !== JSON.stringify(editable(item)));
      if (unsaved) void saveRef.current();
    };
  }, []);

  function seek(value: number) {
    const video = videoRef.current;
    if (video) video.currentTime = value;
    setTime(value);
  }

  useEffect(() => {
    const item = selectedRef.current;
    if (!item) return;
    const video = videoRef.current;
    if (!video) return;
    video.pause();
    if (video.readyState >= 1) video.currentTime = item.start_time;
    setTime(item.start_time);
  }, [selectedKey]);

  useEffect(() => {
    let frame = 0;
    const tick = () => {
      const video = videoRef.current;
      const item = selectedRef.current;
      if (video && item && !video.paused) {
        if (loop && (video.currentTime >= item.end_time || video.currentTime < item.start_time - 0.1)) {
          video.currentTime = item.start_time;
        }
        setTime(video.currentTime);
      }
      frame = window.requestAnimationFrame(tick);
    };
    frame = window.requestAnimationFrame(tick);
    return () => window.cancelAnimationFrame(frame);
  }, [loop]);

  function split() {
    const item = selectedRef.current;
    if (!item || readOnly) return;
    const stamp = round(videoRef.current?.currentTime ?? time);
    const parts = item.parts?.length ? item.parts : [{ start_time: item.start_time, end_time: item.end_time }];
    const index = parts.findIndex((part) => stamp >= part.start_time + 0.4 && stamp <= part.end_time - 0.4);
    if (index < 0) {
      setError("請把播放位置移到保留範圍內，分割後每段至少 0.4 秒。");
      return;
    }
    const part = parts[index];
    const next = [
      ...parts.slice(0, index),
      { start_time: part.start_time, end_time: stamp },
      { start_time: stamp, end_time: part.end_time },
      ...parts.slice(index + 1),
    ];
    change(keyOf(item), (current) => ({ ...current, parts: next }));
  }

  const legacyTailCount = items.filter(
    (item) =>
      !item.tail_trimmed &&
      item.status !== "excluded" &&
      item.end_time > Math.max(item.start_time + 0.4, item.original_end - 0.5) + 0.001,
  ).length;

  function trimLegacyTails() {
    if (readOnly) return;
    let count = 0;
    const next = itemsRef.current.map((item) => {
      if (item.tail_trimmed || item.status === "excluded") return item;
      const end = round(Math.min(item.original_end, Math.max(item.start_time + 0.4, item.original_end - 0.5)));
      if (item.end_time <= end + 0.001) return item;
      const parts = (item.parts || [])
        .map((part) => ({ start_time: part.start_time, end_time: Math.min(part.end_time, end) }))
        .filter((part) => part.end_time - part.start_time >= 0.4 - 0.0001);
      if ((item.parts || []).length && !parts.length) return item;
      resetsRef.current.delete(keyOf(item));
      count += 1;
      return { ...item, end_time: end, parts };
    });
    itemsRef.current = next;
    setItems(next);
    setError("");
    setMessage(`已將 ${count} 個素材的尾段往前裁切 0.5 秒，已手動裁掉的尾段會保留。`);
  }

  function restore(item: Material) {
    const key = keyOf(item);
    change(key, (current) => ({
      ...current,
      start_time: current.original_start,
      end_time: current.original_end,
      status: "available",
      parts: [],
      note: "",
    }));
    resetsRef.current.add(key);
  }

  function setStatus(keys: string[], status: MaterialStatus) {
    if (readOnly) return;
    const set = new Set(keys);
    const next = itemsRef.current.map((item) => {
      if (!set.has(keyOf(item))) return item;
      resetsRef.current.delete(keyOf(item));
      return { ...item, status };
    });
    itemsRef.current = next;
    setItems(next);
  }

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      const target = event.target as HTMLElement | null;
      const tag = target?.tagName || "";
      if (tag === "TEXTAREA" || tag === "SELECT" || target?.isContentEditable) return;
      if (tag === "INPUT" && !["checkbox", "button"].includes((target as HTMLInputElement).type)) return;
      const item = selectedRef.current;
      if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "s") {
        event.preventDefault();
        void saveRef.current();
        return;
      }
      if (!item || event.ctrlKey || event.metaKey || event.altKey) return;
      const video = videoRef.current;
      const current = video?.currentTime ?? 0;
      const frame = 1 / (item.fps || 30);
      const key = event.key.toLowerCase();
      if (event.code === "Space") {
        event.preventDefault();
        if (video) {
          if (video.paused) void video.play().catch(() => undefined);
          else video.pause();
        }
      } else if (key === "i") {
        event.preventDefault();
        setRange(keyOf(item), Math.min(current, item.end_time - 0.4), item.end_time);
      } else if (key === "o") {
        event.preventDefault();
        setRange(keyOf(item), item.start_time, Math.max(current, item.start_time + 0.4));
      } else if (event.key === "ArrowLeft" || event.key === "ArrowRight") {
        event.preventDefault();
        video?.pause();
        const step = event.shiftKey ? 1 : frame;
        seek(Math.max(0, Math.min(item.video_duration || item.original_end, current + (event.key === "ArrowRight" ? step : -step))));
      }
    };
    window.addEventListener("keydown", onKey, true);
    return () => window.removeEventListener("keydown", onKey);
  });

  const contextStart = selected ? Math.max(0, selected.original_start - 1.5) : 0;
  const contextEnd = selected
    ? Math.min(selected.video_duration || selected.original_end + 1.5, selected.original_end + 1.5)
    : 1;
  const span = Math.max(0.001, contextEnd - contextStart);
  const pct = (value: number) => `${Math.max(0, Math.min(100, ((value - contextStart) / span) * 100))}%`;

  function pointerTime(clientX: number): number {
    const node = sourceRef.current;
    if (!node) return contextStart;
    const rect = node.getBoundingClientRect();
    return contextStart + Math.max(0, Math.min(1, (clientX - rect.left) / Math.max(1, rect.width))) * span;
  }

  function beginDrag(event: ReactPointerEvent<HTMLElement>, edge: "start" | "end" | "seek") {
    if (!selected || event.button !== 0) return;
    event.preventDefault();
    event.stopPropagation();
    if (edge !== "seek" && readOnly) return;
    const key = keyOf(selected);
    const pointer = event.pointerId;
    const apply = (clientX: number) => {
      const item = itemsRef.current.find((entry) => keyOf(entry) === key);
      if (!item) return;
      const value = pointerTime(clientX);
      if (edge === "start") {
        const next = Math.max(item.original_start, Math.min(value, item.end_time - 0.4));
        setRange(key, next, item.end_time);
        seek(next);
      } else if (edge === "end") {
        const next = Math.min(item.original_end, Math.max(value, item.start_time + 0.4));
        setRange(key, item.start_time, next);
        seek(next);
      } else {
        seek(value);
      }
    };
    videoRef.current?.pause();
    apply(event.clientX);
    const move = (ev: PointerEvent) => {
      if (ev.pointerId === pointer) apply(ev.clientX);
    };
    const up = (ev: PointerEvent) => {
      if (ev.pointerId !== pointer) return;
      window.removeEventListener("pointermove", move);
      window.removeEventListener("pointerup", up);
      window.removeEventListener("pointercancel", up);
    };
    window.addEventListener("pointermove", move);
    window.addEventListener("pointerup", up);
    window.addEventListener("pointercancel", up);
  }

  async function applyChanges() {
    setBusy(true);
    setError("");
    setMessage("");
    try {
      if (!(await saveAll())) return;
      if (!project.has_plan) {
        const updated = await projectRequest<Project>(`${base}/start`, "POST", { mode: "continue" });
        onContinue(updated);
        return;
      }
      await projectRequest(`${base}/replan`, "POST", { mode: "materials", render: false });
      load(await projectRequest<MaterialsPayload>(`${base}/materials`));
      setMessage("已依素材調整重新編排，可到人工審核查看。");
    } catch (err) {
      setError(errorText(err));
    } finally {
      setBusy(false);
    }
  }

  function affectedClip(item: Material): boolean {
    return Boolean(item.affected);
  }

  const affected = items.filter(affectedClip);
  const affectedCount = affected.reduce((sum, item) => sum + (item.used || []).length, 0);

  function stepFrame(direction: number) {
    if (!selected) return;
    videoRef.current?.pause();
    const frame = 1 / (selected.fps || 30);
    seek(Math.max(0, Math.min(selected.video_duration || selected.original_end, (videoRef.current?.currentTime ?? time) + direction * frame)));
  }

  const groups: { id: string; name: string; items: Material[] }[] = [];
  visible.forEach((item) => {
    let group = groups.find((entry) => entry.id === item.video_id);
    if (!group) {
      group = { id: item.video_id, name: item.video_name || item.video_id, items: [] };
      groups.push(group);
    }
    group.items.push(item);
  });

  return (
    <section className="materials-page" data-testid="materials-page" data-review-dirty={dirty ? "1" : "0"}>
      <div className="pm-heading">
        <div>
          <h2 className="page-title">素材調整</h2>
          <p className="placeholder">
            共 {items.length} 個節選鏡頭
            {affectedCount ? ` · ${affectedCount} 個成片片段需要重新填入` : pending ? " · 有尚未套用的調整" : ""}
          </p>
        </div>
        <div className="pm-actions">
          <span className="meta">{dirty && saveState === "已保存" ? "尚未保存" : saveState}</span>
          {legacyTailCount > 0 ? (
            <button
              type="button"
              className="secondary"
              data-testid="materials-trim-tails"
              disabled={readOnly || busy || loading}
              onClick={trimLegacyTails}
              title="將這個舊專案中尚未裁切的素材尾段往前裁切 0.5 秒"
            >
              批量裁掉尾段 0.5 秒（{legacyTailCount}）
            </button>
          ) : null}
          <button type="button" className="secondary" disabled={readOnly || busy || !dirty} onClick={() => void saveAll()}>
            保存
          </button>
          <button
            type="button"
            disabled={readOnly || busy || loading || (!project.has_plan ? false : !pending && !dirty)}
            onClick={() => void applyChanges()}
            data-testid="materials-apply"
          >
            {project.has_plan ? "套用並重新編排" : "開始編排並生成"}
          </button>
          {project.has_plan ? (
            <button
              type="button"
              className="secondary"
              onClick={async () => {
                if (await saveAll()) onOpenReview();
              }}
            >
              前往人工審核
            </button>
          ) : null}
        </div>
      </div>
      {error ? <p className="error">{error}</p> : null}
      {message ? <p className="message">{message}</p> : null}
      {/* App shows the notes kept in the job result. */}
      {textList(project.job?.result?.analysis_notes).length ? null : (
        <AnalysisNotes notes={notes} dismissKey={project.active_job_id || project.id} />
      )}
      {loading ? <p className="placeholder">正在讀取素材…</p> : null}

      {!loading ? (
        <div className="materials-layout">
          <aside className="panel materials-list">
            <div className="materials-filters">
              {[
                ["used", "本次使用"],
                ["all", "全部節選"],
                ["unused", "未使用"],
                ["excluded", "已排除"],
                ["adjusted", "已調整"],
              ].map(([id, label]) => (
                <button
                  key={id}
                  type="button"
                  className={filter === id ? "active" : ""}
                  onClick={() => {
                    setFilter(id);
                    setPage(0);
                  }}
                >
                  {label}
                </button>
              ))}
            </div>
            <input
              aria-label="搜尋素材"
              placeholder="搜尋影片、景別、角色或描述"
              value={query}
              onChange={(event) => {
                setQuery(event.target.value);
                setPage(0);
              }}
            />
            {videos.length > 1 ? (
              <select
                aria-label="來源影片"
                value={videoFilter}
                onChange={(event) => {
                  setVideoFilter(event.target.value);
                  setPage(0);
                }}
              >
                <option value="">全部來源影片</option>
                {videos.map(([id, name]) => (
                  <option key={id} value={id}>
                    {name}
                  </option>
                ))}
              </select>
            ) : null}

            <div className="materials-batch">
              <button
                type="button"
                className="secondary"
                onClick={() => setChecked(new Set(visible.map(keyOf)))}
                disabled={!visible.length}
              >
                選取本頁
              </button>
              {checked.size ? (
                <>
                  <button type="button" className="secondary" disabled={readOnly} onClick={() => setStatus(Array.from(checked), "available")}>
                    保留 {checked.size}
                  </button>
                  <button type="button" className="secondary" disabled={readOnly} onClick={() => setStatus(Array.from(checked), "excluded")}>
                    排除 {checked.size}
                  </button>
                  <button type="button" className="secondary" onClick={() => setChecked(new Set())}>
                    取消選取
                  </button>
                </>
              ) : null}
            </div>

            <div className="materials-scroll">
              {!visible.length ? <p className="placeholder">這個分類沒有素材。</p> : null}
              {groups.map((group) => (
                <div key={group.id}>
                  <h4 title={group.name}>{group.name}</h4>
                  {group.items.map((item) => {
                    const key = keyOf(item);
                    return (
                      <div
                        key={key}
                        className={`material-item ${key === selectedKey ? "active" : ""} ${item.status === "excluded" ? "excluded" : ""}`}
                      >
                        <input
                          type="checkbox"
                          aria-label="選取素材"
                          checked={checked.has(key)}
                          onChange={(event) => {
                            const next = new Set(checked);
                            if (event.target.checked) next.add(key);
                            else next.delete(key);
                            setChecked(next);
                          }}
                        />
                        <button type="button" className="material-open" onClick={() => setSelectedKey(key)}>
                          <img
                            src={item.thumbnail_url || thumbnailUrl(project.id, item.video_id, item.scene_id)}
                            alt=""
                            loading="lazy"
                          />
                          <span>
                            <strong>
                              {formatTime(item.start_time)} – {formatTime(item.end_time)}
                            </strong>
                            <small>{item.caption || tagsOf(item).join("、") || "未描述的鏡頭"}</small>
                            <em>
                              {(item.end_time - item.start_time).toFixed(2)} 秒 · {STATUS[item.status] || "保留"}
                              {(item.used || []).length ? ` · 使用 ${item.used.length} 次` : ""}
                            </em>
                          </span>
                        </button>
                      </div>
                    );
                  })}
                </div>
              ))}
            </div>
            {pageCount > 1 ? (
              <div className="materials-pager">
                <button type="button" className="secondary" disabled={page === 0} onClick={() => setPage(page - 1)}>
                  上一頁
                </button>
                <span>
                  {page + 1} / {pageCount}
                </span>
                <button type="button" className="secondary" disabled={page + 1 >= pageCount} onClick={() => setPage(page + 1)}>
                  下一頁
                </button>
              </div>
            ) : null}
          </aside>

          <div className="panel materials-main">
            {selected ? (
              <>
                <video
                  ref={videoRef}
                  key={selected.video_id}
                  src={mediaUrl(project.id, selected.video_id)}
                  controls
                  preload="metadata"
                  onLoadedMetadata={() => {
                    if (selectedRef.current && videoRef.current) {
                      videoRef.current.currentTime = selectedRef.current.start_time;
                      setTime(selectedRef.current.start_time);
                    }
                  }}
                  onSeeked={(event) => setTime(event.currentTarget.currentTime)}
                />
                <div className="materials-transport">
                  <button type="button" className="secondary" onClick={() => stepFrame(-1)}>
                    ◀ 上一幀
                  </button>
                  <span className="materials-time">{formatTime(time)}</span>
                  <button type="button" className="secondary" onClick={() => stepFrame(1)}>
                    下一幀 ▶
                  </button>
                  <button
                    type="button"
                    className="secondary"
                    onClick={() => {
                      seek(selected.start_time);
                      void videoRef.current?.play().catch(() => undefined);
                    }}
                  >
                    ▶ 播放選取範圍
                  </button>
                  <label className="toggle">
                    <input type="checkbox" checked={loop} onChange={(event) => setLoop(event.target.checked)} />
                    <span>循環預覽選取範圍</span>
                  </label>
                </div>

                <div className="source-timeline" ref={sourceRef} onPointerDown={(event) => beginDrag(event, "seek")}>
                  <div
                    className="source-original"
                    style={{ left: pct(selected.original_start), width: `${((selected.original_end - selected.original_start) / span) * 100}%` }}
                  />
                  <div
                    className="source-selected"
                    style={{ left: pct(selected.start_time), width: `${((selected.end_time - selected.start_time) / span) * 100}%` }}
                  />
                  {(selected.parts || []).slice(1).map((part, index) => (
                    <span key={index} className="source-split" style={{ left: pct(part.start_time) }} />
                  ))}
                  <span className="source-handle start" style={{ left: pct(selected.start_time) }} onPointerDown={(event) => beginDrag(event, "start")} title="入點">
                    [
                  </span>
                  <span className="source-handle end" style={{ left: pct(selected.end_time) }} onPointerDown={(event) => beginDrag(event, "end")} title="出點">
                    ]
                  </span>
                  <span className="source-playhead" style={{ left: pct(time) }} />
                </div>
                <div className="source-labels">
                  <span>{formatTime(contextStart)}</span>
                  <span>
                    原始鏡頭 {formatTime(selected.original_start)} – {formatTime(selected.original_end)}
                  </span>
                  <span>{formatTime(contextEnd)}</span>
                </div>

                <div className="materials-range">
                  <label className="pm-field">
                    <span>入點（秒）</span>
                    <input
                      type="number"
                      step={1 / (selected.fps || 30)}
                      min={selected.original_start}
                      max={selected.end_time - 0.4}
                      disabled={readOnly}
                      value={selected.start_time}
                      onChange={(event) => {
                        const value = Number(event.target.value);
                        if (Number.isFinite(value)) setRange(keyOf(selected), value, selected.end_time);
                      }}
                    />
                  </label>
                  <button type="button" className="secondary" disabled={readOnly} onClick={() => setRange(keyOf(selected), Math.min(videoRef.current?.currentTime ?? time, selected.end_time - 0.4), selected.end_time)}>
                    設為入點（I）
                  </button>
                  <label className="pm-field">
                    <span>出點（秒）</span>
                    <input
                      type="number"
                      step={1 / (selected.fps || 30)}
                      min={selected.start_time + 0.4}
                      max={selected.original_end}
                      disabled={readOnly}
                      value={selected.end_time}
                      onChange={(event) => {
                        const value = Number(event.target.value);
                        if (Number.isFinite(value)) setRange(keyOf(selected), selected.start_time, value);
                      }}
                    />
                  </label>
                  <button type="button" className="secondary" disabled={readOnly} onClick={() => setRange(keyOf(selected), selected.start_time, Math.max(videoRef.current?.currentTime ?? time, selected.start_time + 0.4))}>
                    設為出點（O）
                  </button>
                  <button type="button" className="secondary" disabled={readOnly} onClick={split}>
                    ✂ 在此分割
                  </button>
                </div>
              </>
            ) : (
              <p className="placeholder">沒有可顯示的素材。</p>
            )}
          </div>

          <aside className="panel materials-info">
            {selected ? (
              <>
                <h3>鏡頭資訊</h3>
                <p className="materials-name">{selected.video_name}</p>
                <p className="meta">{selected.caption || "沒有鏡頭描述"}</p>
                <SceneTags tags={tagsOf(selected)} />
                <p className="meta">
                  保留長度 {(selected.end_time - selected.start_time).toFixed(2)} 秒
                  {selected.shot_scale ? ` · ${selected.shot_scale}` : ""}
                </p>
                <div className="materials-status">
                  {(["available", "preferred", "excluded"] as MaterialStatus[]).map((status) => (
                    <button
                      key={status}
                      type="button"
                      disabled={readOnly}
                      className={selected.status === status ? "active" : "secondary"}
                      onClick={() => setStatus([keyOf(selected)], status)}
                    >
                      {status === "excluded" ? "排除" : STATUS[status]}
                    </button>
                  ))}
                </div>

                {(selected.parts || []).length ? (
                  <div className="materials-parts">
                    <h4>分割後的素材</h4>
                    {(selected.parts || []).map((part, index) => (
                      <div key={index} className="materials-part">
                        <button type="button" className="secondary" onClick={() => seek(part.start_time)}>
                          {formatTime(part.start_time)} – {formatTime(part.end_time)}
                        </button>
                        <button
                          type="button"
                          className="secondary"
                          disabled={readOnly || (selected.parts || []).length <= 1}
                          title="移除此分段"
                          onClick={() =>
                            change(keyOf(selected), (item) => ({
                              ...item,
                              parts: (item.parts || []).filter((_, partIndex) => partIndex !== index),
                            }))
                          }
                        >
                          移除
                        </button>
                      </div>
                    ))}
                  </div>
                ) : null}

                <label className="pm-field">
                  <span>備註</span>
                  <textarea
                    rows={3}
                    maxLength={200}
                    disabled={readOnly}
                    value={selected.note || ""}
                    onChange={(event) => change(keyOf(selected), (item) => ({ ...item, note: event.target.value }))}
                  />
                </label>
                <h4>成片中的使用位置</h4>
                {(selected.used || []).length ? (
                  <p className="meta">第 {(selected.used || []).map((index) => index + 1).join("、")} 段</p>
                ) : (
                  <p className="meta">目前未使用</p>
                )}
                {selected.affected ? <p className="error">使用這個鏡頭的片段需要重新填入。</p> : null}
                <button type="button" className="secondary" disabled={readOnly} onClick={() => restore(selected)}>
                  還原自動節選
                </button>
              </>
            ) : null}
          </aside>
        </div>
      ) : null}
      <WorkflowFooter
        back={
          project.has_plan ? (
            <button type="button" className="secondary" onClick={async () => { if (await saveAll()) onOpenReview(); }}>返回人工審核</button>
          ) : (
            <button type="button" className="secondary" onClick={() => { window.location.hash = `#/projects/${project.id}/studio`; }}>返回工作室</button>
          )
        }
        info={
          !project.has_plan
            ? "調整素材後，按上方「開始編排並生成」。"
            : pending || dirty
              ? "素材調整尚未套用；可按上方「套用並重新編排」，或在輸出時一併套用。"
              : "素材調整已保存。"
        }
      >
        <button
          type="button"
          className="workflow-primary"
          data-testid="materials-next-subtitles"
          onClick={async () => {
            if (await saveAll()) window.location.hash = `#/projects/${project.id}/subtitles`;
          }}
        >
          下一步：字幕設定
        </button>
      </WorkflowFooter>
    </section>
  );
}
