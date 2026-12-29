import { MutableRefObject, PointerEvent as ReactPointerEvent, useEffect, useRef, useState } from "react";
import { Lyric, clamp } from "./model";
import SubtitleOverlay from "../SubtitleOverlay";
import { projectBase, projectRequest } from "../projects";
import { SubtitleData, SubtitleEvent, SubtitleLine, retime } from "../subtitles";
import "../subtitles.css";

type Props = {
  currentTime: MutableRefObject<number>;
  master: MutableRefObject<HTMLVideoElement | null>;
  lyrics: Lyric[];
  aspect: number;
  grid: boolean;
  showLyrics: boolean;
  editable: boolean;
  fontSize: number;
  margin: number;
  outputHeight: number;
  onSelect: (index: number) => void;
  onDragChange: (active: boolean) => void;
  onMove: (index: number, x: number, y: number) => void;
  styled?: {
    projectId: string;
    jobId: string;
    settings: Record<string, any>;
    moveAll?: boolean;
  };
};

export function PreviewOverlay({
  currentTime,
  master,
  lyrics,
  aspect,
  grid,
  showLyrics,
  editable,
  fontSize,
  margin,
  outputHeight,
  onSelect,
  onDragChange,
  onMove,
  styled,
}: Props) {
  const rootRef = useRef<HTMLDivElement | null>(null);
  const frameRef = useRef<HTMLDivElement | null>(null);
  const [box, setBox] = useState({ left: 0, top: 0, width: 0, height: 0 });
  const [active, setActive] = useState(-1);
  const drag = useRef<{
    pointerId: number;
    index: number;
    startX: number;
    startY: number;
    x: number;
    y: number;
    halfW: number;
    halfH: number;
    moved: boolean;
    latestX: number;
    latestY: number;
  } | null>(null);
  const [dragPosition, setDragPosition] = useState<{ index: number; x: number; y: number } | null>(null);
  const holdTimer = useRef<number | null>(null);
  const armed = useRef(false);
  const callbacks = useRef({ onMove, onDragChange, onSelect });
  callbacks.current = { onMove, onDragChange, onSelect };

  useEffect(() => {
    const root = rootRef.current;
    if (!root) return;
    const measure = () => {
      const width = root.clientWidth;
      const height = root.clientHeight;
      let w = width;
      let h = height;
      if (width > 0 && height > 0 && aspect > 0) {
        if (width / height > aspect) w = height * aspect;
        else h = width / aspect;
      }
      const next = { left: (width - w) / 2, top: (height - h) / 2, width: w, height: h };
      setBox((old) =>
        old.left === next.left && old.top === next.top && old.width === next.width && old.height === next.height
          ? old
          : next,
      );
    };
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(root);
    return () => observer.disconnect();
  }, [aspect]);

  useEffect(() => {
    let frame = 0;
    const tick = () => {
      const film = master.current;
      const time = film && film.readyState >= 1 ? film.currentTime : currentTime.current;
      const index = drag.current
        ? drag.current.index
        : lyrics.findIndex((line) => time >= line.start && time < line.end);
      setActive((old) => (old === index ? old : index));
      frame = window.requestAnimationFrame(tick);
    };
    tick();
    return () => window.cancelAnimationFrame(frame);
  }, [lyrics, master, currentTime]);

  useEffect(() => {
    return () => {
      if (holdTimer.current !== null) window.clearTimeout(holdTimer.current);
      if (drag.current) {
        drag.current = null;
        callbacks.current.onDragChange(false);
      }
    };
  }, []);

  function begin(event: ReactPointerEvent<HTMLDivElement>, index: number) {
    if (event.button !== 0) return;
    event.preventDefault();
    event.stopPropagation();
    callbacks.current.onSelect(index);
    if (!editable || !frameRef.current) return;
    const frame = frameRef.current.getBoundingClientRect();
    const rect = event.currentTarget.getBoundingClientRect();
    if (!frame.width || !frame.height) return;
    event.currentTarget.setPointerCapture(event.pointerId);
    drag.current = {
      pointerId: event.pointerId,
      index,
      startX: event.clientX,
      startY: event.clientY,
      x: (rect.left + rect.width / 2 - frame.left) / frame.width,
      y: (rect.top + rect.height / 2 - frame.top) / frame.height,
      halfW: Math.min(0.5, rect.width / frame.width / 2),
      halfH: Math.min(0.5, rect.height / frame.height / 2),
      moved: false,
      latestX: 0,
      latestY: 0,
    };
    armed.current = false;
    if (holdTimer.current !== null) window.clearTimeout(holdTimer.current);
    holdTimer.current = window.setTimeout(() => {
      holdTimer.current = null;
      if (drag.current) armed.current = true;
    }, 350);
    callbacks.current.onDragChange(true);
  }

  function move(event: ReactPointerEvent<HTMLDivElement>) {
    const session = drag.current;
    const frame = frameRef.current?.getBoundingClientRect();
    if (!session || session.pointerId !== event.pointerId || !frame) return;
    if (event.pointerType === "mouse" && event.buttons === 0) {
      end(event, true);
      return;
    }
    const dx = event.clientX - session.startX;
    const dy = event.clientY - session.startY;
    if (!armed.current) {
      if (Math.hypot(dx, dy) > 8) end(event, true);
      return;
    }
    if (!session.moved && Math.hypot(dx, dy) < 3) return;
    session.moved = true;
    let x = session.x + dx / frame.width;
    let y = session.y + dy / frame.height;
    if (grid && !event.altKey) {
      for (const line of [1 / 3, 0.5, 2 / 3]) {
        if (Math.abs(x - line) * frame.width < 6) x = line;
        if (Math.abs(y - line) * frame.height < 6) y = line;
      }
    }
    x = clamp(x, session.halfW, 1 - session.halfW);
    y = clamp(y, session.halfH, 1 - session.halfH);
    session.latestX = x;
    session.latestY = y;
    setDragPosition({ index: session.index, x, y });
  }

  function end(event: ReactPointerEvent<HTMLDivElement>, cancel = false) {
    const session = drag.current;
    if (!session || session.pointerId !== event.pointerId) return;
    drag.current = null;
    armed.current = false;
    if (holdTimer.current !== null) {
      window.clearTimeout(holdTimer.current);
      holdTimer.current = null;
    }
    if (!cancel && session.moved) {
      callbacks.current.onMove(
        session.index,
        Number(session.latestX.toFixed(4)),
        Number(session.latestY.toFixed(4)),
      );
    }
    setDragPosition(null);
    callbacks.current.onDragChange(false);
    if (event.currentTarget.hasPointerCapture(event.pointerId)) {
      event.currentTarget.releasePointerCapture(event.pointerId);
    }
  }

  const line = showLyrics && active >= 0 ? lyrics[active] : undefined;
  const custom =
    dragPosition && dragPosition.index === active
      ? dragPosition
      : line && line.x != null && line.y != null
        ? { x: line.x, y: line.y }
        : null;
  const scale = outputHeight > 0 ? box.height / outputHeight : 1;

  return (
    <div className="re-preview-overlay" ref={rootRef}>
      <div
        className="re-preview-frame"
        ref={frameRef}
        style={{ left: box.left, top: box.top, width: box.width, height: box.height }}
      >
        {grid ? (
          <svg className="re-grid" data-testid="review-grid" viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true">
            {[100 / 3, 200 / 3].map((value) => (
              <g key={value}>
                <line x1={value} y1="0" x2={value} y2="100" />
                <line x1="0" y1={value} x2="100" y2={value} />
              </g>
            ))}
            <line className="center" x1="50" y1="0" x2="50" y2="100" />
            <line className="center" x1="0" y1="50" x2="100" y2="50" />
          </svg>
        ) : null}
        {styled && showLyrics ? (
          <StyledReviewLyrics
            styled={styled}
            currentTime={currentTime}
            master={master}
            lyrics={lyrics}
            editable={editable}
            onSelect={onSelect}
            onDragChange={onDragChange}
            onMove={onMove}
          />
        ) : null}
        {!styled && line ? (
          <div
            className={`re-lyric-preview${editable ? " editable" : ""}${dragPosition ? " moving" : ""}`}
            data-testid="review-lyric-preview"
            title={editable ? "拖曳可調整歌詞在畫面中的位置" : line.text}
            style={{
              fontSize: Math.max(10, fontSize * scale),
              ...(custom
                ? { left: `${custom.x * 100}%`, top: `${custom.y * 100}%`, transform: "translate(-50%, -50%)" }
                : { left: "50%", bottom: margin * scale, transform: "translateX(-50%)" }),
            }}
            onPointerDown={(event) => begin(event, active)}
            onPointerMove={move}
            onPointerUp={(event) => end(event)}
            onPointerCancel={(event) => end(event, true)}
            onLostPointerCapture={(event) => {
              if (drag.current) end(event, true);
            }}
          >
            {line.text}
          </div>
        ) : null}
      </div>
    </div>
  );
}

function StyledReviewLyrics({
  styled,
  currentTime,
  master,
  lyrics,
  editable,
  onSelect,
  onDragChange,
  onMove,
}: Pick<Props, "currentTime" | "master" | "lyrics" | "editable" | "onSelect" | "onDragChange" | "onMove"> & {
  styled: NonNullable<Props["styled"]>;
}) {
  const [data, setData] = useState<SubtitleData | null>(null);
  const [events, setEvents] = useState<SubtitleEvent[]>([]);
  const [lines, setLines] = useState<SubtitleLine[]>([]);
  const [time, setTime] = useState(0);
  const media = useRef<HTMLMediaElement | null>(null);
  const base = `${projectBase(styled.projectId)}/subtitles`;
  const query = `?job_id=${encodeURIComponent(styled.jobId)}`;
  const settingsKey = JSON.stringify(styled.settings);

  useEffect(() => {
    let cancelled = false;
    projectRequest<SubtitleData>(`${base}${query}`)
      .then((value) => {
        if (!cancelled) setData(value);
      })
      .catch(() => undefined);
    return () => {
      cancelled = true;
    };
  }, [base, query, settingsKey]);

  useEffect(() => {
    if (!data) return;
    let cancelled = false;
    const prepared: SubtitleLine[] = lyrics.map((line) => {
      const next: SubtitleLine = { ...line, text: line.text.trim() ? line.text : " " };
      if (!line.text.trim()) next.text = "…";
      if (line.words?.length) {
        const outside = line.words.some((word) => word.start < line.start - 0.01 || word.end > line.end + 0.01);
        if (outside) {
          const first = line.words[0].start;
          const last = line.words[line.words.length - 1].end;
          if (last > first) return retime({ ...next, start: first, end: last }, line.start, line.end);
        }
      }
      return next;
    });
    const handle = window.setTimeout(() => {
      projectRequest<{ events: SubtitleEvent[] }>(`${base}/preview${query}`, "POST", {
        settings: data.settings,
        lyrics: prepared,
      })
        .then((result) => {
          if (!cancelled) {
            setLines(prepared);
            setEvents(result.events);
          }
        })
        .catch(() => undefined);
    }, 250);
    return () => {
      cancelled = true;
      window.clearTimeout(handle);
    };
  }, [data, lyrics, base, query]);

  useEffect(() => {
    let frame = 0;
    let timer = 0;
    let previous = -1;
    const tick = () => {
      const film = master.current;
      const value = film && film.readyState >= 1 ? film.currentTime : currentTime.current;
      setTime((old) => (Math.abs(old - value) > 0.01 ? value : old));
      const changed = previous >= 0 && Math.abs(previous - value) > 0.001;
      previous = value;
      if (((film && !film.paused && !film.ended) || changed) && !document.hidden) {
        frame = window.requestAnimationFrame(tick);
      } else {
        timer = window.setTimeout(tick, document.hidden ? 1000 : 100);
      }
    };
    tick();
    return () => {
      window.cancelAnimationFrame(frame);
      window.clearTimeout(timer);
    };
  }, [master, currentTime]);

  if (!data) return null;
  return (
    <SubtitleOverlay
      media={media}
      time={time}
      events={events}
      lyrics={lines}
      settings={data.settings}
      width={data.width}
      height={data.height}
      editable={editable}
      testId="review-lyric-preview"
      onSelect={onSelect}
      onDragChange={onDragChange}
      onMoveLine={onMove}
    />
  );
}
