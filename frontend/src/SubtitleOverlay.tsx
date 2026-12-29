import { CSSProperties, MutableRefObject, PointerEvent as ReactPointerEvent, ReactNode, useEffect, useRef, useState } from "react";
import { SubtitleAlign, SubtitleEvent, SubtitleLine, SubtitleSettings, fontFamily } from "./subtitles";

type Props = {
  media: MutableRefObject<HTMLMediaElement | null>;
  time?: number;
  events: SubtitleEvent[];
  lyrics: SubtitleLine[];
  settings: SubtitleSettings;
  width: number;
  height: number;
  editable?: boolean;
  grid?: boolean;
  sample?: SubtitleLine | null;
  onSelect?: (index: number) => void;
  onMove?: (x: number, y: number) => void;
  onMoveLine?: (index: number, x: number, y: number) => void;
  onMoveRow?: (row: number, x: number, y: number, index: number) => void;
  onDragChange?: (active: boolean) => void;
  testId?: string;
};

const clamp = (value: number, low: number, high: number) => Math.max(low, Math.min(high, value));

let measureContext: CanvasRenderingContext2D | null = null;
const measurements = new Map<string, number>();

function measure(text: string, fontSize: number, settings: SubtitleSettings): number {
  const font = `${settings.bold ? 700 : 400} ${fontSize}px ${fontFamily(settings.font)}`;
  const key = `${font}\u0000${text}`;
  const cached = measurements.get(key);
  if (cached !== undefined) return cached;
  if (!measureContext) measureContext = document.createElement("canvas").getContext("2d");
  let result = Array.from(text).length * fontSize;
  if (measureContext) {
    measureContext.font = font;
    result = measureContext.measureText(text).width;
  }
  if (measurements.size > 4000) measurements.clear();
  measurements.set(key, result);
  return result;
}

function alignedCenter(
  itemX: number,
  anchor: number | undefined,
  align: SubtitleAlign,
  contentWidth: number,
  width: number,
  outline: number,
): number {
  const half = Math.min(width / 2, contentWidth / 2 + outline);
  let center = itemX * width;
  if (anchor !== undefined && align === "left") center = anchor * width + contentWidth / 2;
  if (anchor !== undefined && align === "right") center = anchor * width - contentWidth / 2;
  return clamp(center, half, Math.max(half, width - half)) / width;
}

export default function SubtitleOverlay({
  media,
  time: externalTime,
  events,
  lyrics,
  settings,
  width,
  height,
  editable = false,
  grid = false,
  sample,
  onSelect,
  onMove,
  onMoveLine,
  onMoveRow,
  onDragChange,
  testId = "subtitle-preview-line",
}: Props) {
  const root = useRef<HTMLDivElement | null>(null);
  const [size, setSize] = useState({ width: 0, height: 0 });
  const [time, setTime] = useState(0);
  const [, setFontVersion] = useState(0);
  const [offset, setOffset] = useState<{ dx: number; dy: number; index: number; translation: boolean } | null>(null);
  const drag = useRef<{
    pointer: number;
    index: number;
    translation: boolean;
    startX: number;
    startY: number;
    timer: number;
    armed: boolean;
    dx: number;
    dy: number;
    left: number;
    right: number;
    top: number;
    bottom: number;
    center: number;
    centerY: number;
  } | null>(null);

  useEffect(() => {
    const element = root.current;
    if (!element) return;
    const resize = () => setSize({ width: element.clientWidth, height: element.clientHeight });
    resize();
    const observer = new ResizeObserver(resize);
    observer.observe(element);
    const fontsLoaded = () => {
      measurements.clear();
      setFontVersion((value) => value + 1);
    };
    document.fonts?.addEventListener("loadingdone", fontsLoaded);
    return () => {
      observer.disconnect();
      document.fonts?.removeEventListener("loadingdone", fontsLoaded);
    };
  }, []);

  useEffect(() => {
    if (externalTime !== undefined) return;
    let frame = 0;
    let timer = 0;
    const tick = () => {
      const element = media.current;
      const value = element?.currentTime || 0;
      setTime((old) => (Math.abs(old - value) > 0.008 ? value : old));
      if (element && !element.paused && !element.ended && !document.hidden) {
        frame = requestAnimationFrame(tick);
      } else {
        timer = window.setTimeout(tick, document.hidden ? 1000 : 150);
      }
    };
    tick();
    return () => {
      cancelAnimationFrame(frame);
      window.clearTimeout(timer);
    };
  }, [media, externalTime]);

  const dragCallback = useRef(onDragChange);
  dragCallback.current = onDragChange;

  function clear() {
    if (drag.current) {
      window.clearTimeout(drag.current.timer);
      dragCallback.current?.(false);
    }
    drag.current = null;
    setOffset(null);
  }

  useEffect(() => {
    const stop = () => clear();
    const release = (event: PointerEvent) => {
      if (drag.current && event.pointerId === drag.current.pointer) {
        // The element's pointerup commits the movement first.
        window.setTimeout(() => {
          if (drag.current && event.pointerId === drag.current.pointer) clear();
        }, 0);
      }
    };
    window.addEventListener("blur", stop);
    window.addEventListener("pointercancel", stop);
    window.addEventListener("pointerup", release);
    return () => {
      window.removeEventListener("blur", stop);
      window.removeEventListener("pointercancel", stop);
      window.removeEventListener("pointerup", release);
      if (drag.current) window.clearTimeout(drag.current.timer);
      drag.current = null;
    };
  }, []);

  const current = externalTime ?? time;
  const scale = size.height > 0 && height > 0 ? size.height / height : 1;
  const visible = events.filter((event) => current >= event.start && current < event.end);

  function begin(
    event: ReactPointerEvent<HTMLDivElement>,
    item: SubtitleEvent,
    center: number,
    translation = false,
  ) {
    if (event.button !== 0) return;
    event.preventDefault();
    event.stopPropagation();
    onSelect?.(item.index);
    if (!editable || (!onMove && !onMoveLine && !onMoveRow) || !root.current) return;
    clear();
    const frame = root.current.getBoundingClientRect();
    const rect = event.currentTarget.getBoundingClientRect();
    const rubies = translation
      ? []
      : Array.from(root.current.querySelectorAll(`[data-ruby="${item.index}"]`)).map((element) => element.getBoundingClientRect());
    const top = Math.min(rect.top, ...rubies.map((ruby) => ruby.top));
    const bottom = rect.bottom;
    const session = {
      pointer: event.pointerId,
      index: item.index,
      translation,
      startX: event.clientX,
      startY: event.clientY,
      timer: 0,
      armed: false,
      dx: 0,
      dy: 0,
      left: Math.min(0, (frame.left - rect.left) / frame.width),
      right: Math.max(0, (frame.right - rect.right) / frame.width),
      top: Math.min(0, (frame.top - top) / frame.height),
      bottom: Math.max(0, (frame.bottom - bottom) / frame.height),
      center,
      centerY: translation ? item.translation_y : item.y,
    };
    event.currentTarget.setPointerCapture(event.pointerId);
    session.timer = window.setTimeout(() => {
      if (drag.current === session) {
        session.armed = true;
        setOffset({ dx: 0, dy: 0, index: item.index, translation });
      }
    }, 350);
    drag.current = session;
    dragCallback.current?.(true);
  }

  function move(event: ReactPointerEvent<HTMLDivElement>) {
    const session = drag.current;
    if (!session || session.pointer !== event.pointerId || !root.current) return;
    if (event.pointerType === "mouse" && event.buttons === 0) {
      clear();
      return;
    }
    const dx = event.clientX - session.startX;
    const dy = event.clientY - session.startY;
    if (!session.armed) {
      if (Math.hypot(dx, dy) > 8) clear();
      return;
    }
    const frame = root.current.getBoundingClientRect();
    session.dx = clamp(dx / frame.width, session.left, session.right);
    session.dy = clamp(dy / frame.height, session.top, session.bottom);
    setOffset({ dx: session.dx, dy: session.dy, index: session.index, translation: session.translation });
  }

  function end(event: ReactPointerEvent<HTMLDivElement>) {
    const session = drag.current;
    if (!session || session.pointer !== event.pointerId) return;
    const item = events.find((value) => value.index === session.index);
    if (session.armed && item && (session.dx || session.dy)) {
      const y = Number(clamp(session.centerY + session.dy, 0, 1).toFixed(4));
      if (onMoveRow) {
        const row = session.translation ? 1 : item.row;
        const anchor = session.translation
          ? item.translation_anchor_x ?? item.translation_x ?? item.x
          : item.anchor_x ?? item.x;
        // Use the visible position as the starting point when the browser adjusted the edges.
        const backendCenter = session.translation ? item.translation_x ?? item.x : item.x;
        const x = session.dx === 0 ? anchor : anchor + (session.center - backendCenter) + session.dx;
        onMoveRow(row, Number(clamp(x, 0, 1).toFixed(4)), y, item.index);
      } else if (onMoveLine) {
        onMoveLine(item.index, Number(clamp(session.center + session.dx, 0, 1).toFixed(4)), y);
      } else if (onMove) {
        onMove(Number(clamp(session.center + session.dx, 0, 1).toFixed(4)), y);
      }
    }
    clear();
  }

  function textStyle(
    fontSize: number,
    x: number,
    y: number,
    moving = false,
    align: SubtitleAlign = "center",
  ): CSSProperties {
    const outline = Math.max(0, settings.outline * (Math.min(width, height) / 1080) * scale);
    const shadow = Math.max(0, settings.shadow * (Math.min(width, height) / 1080) * scale);
    const shadows: string[] = [];
    if (outline > 0) {
      for (const [a, b] of [[-1, -1], [0, -1], [1, -1], [-1, 0], [1, 0], [-1, 1], [0, 1], [1, 1]]) {
        shadows.push(`${a * outline}px ${b * outline}px 0 ${settings.outline_color}`);
      }
    }
    if (shadow > 0) shadows.push(`${shadow}px ${shadow}px ${shadow}px rgba(0,0,0,.65)`);
    return {
      left: `${(x + (moving ? offset?.dx || 0 : 0)) * 100}%`,
      top: `${(y + (moving ? offset?.dy || 0 : 0)) * 100}%`,
      fontSize: fontSize * scale,
      fontFamily: fontFamily(settings.font),
      fontWeight: settings.bold ? 700 : 400,
      color: settings.color,
      textShadow: shadows.join(", ") || "none",
      textAlign: align,
    };
  }

  function content(item: SubtitleEvent, line: SubtitleLine): ReactNode {
    const parts = item.ruby_parts || [];
    const useKaraoke = Boolean(
      settings.karaoke && line.words?.length && line.words.map((word) => word.text).join("") === line.text,
    );
    if (!parts.length && !useKaraoke) return item.lines.join("\n");

    const chars: { char: string; start: number; end: number }[] = [];
    if (useKaraoke) {
      for (const word of line.words || []) {
        const values = Array.from(word.text);
        values.forEach((char, index) => {
          chars.push({
            char,
            start: word.start + ((word.end - word.start) * index) / values.length,
            end: word.start + ((word.end - word.start) * (index + 1)) / values.length,
          });
        });
      }
    }
    let cursor = 0;
    return item.lines.map((row, rowIndex) => {
      const letters = Array.from(row).map((char, index) => {
        if (!useKaraoke) return <span key={index}>{char}</span>;
        while (cursor < chars.length && chars[cursor].char !== char) cursor += 1;
        const timing = chars[cursor++];
        const sung = timing ? current >= (timing.start + timing.end) / 2 : false;
        return (
          <span key={index} style={{ color: sung ? settings.highlight_color : settings.color }}>
            {char}
          </span>
        );
      });
      const rowParts = parts.filter((part) => part.row === rowIndex);
      const nodes: ReactNode[] = [];
      let position = 0;
      rowParts.forEach((part, partIndex) => {
        if (part.start > position) nodes.push(...letters.slice(position, part.start));
        const rowChars = Array.from(row);
        const base = rowChars.slice(part.start, part.end).join("");
        const baseWidth = measure(base, item.size, settings);
        let leftLimit = 0;
        let rightLimit = measure(row, item.size, settings);
        const a = measure(rowChars.slice(0, part.start).join(""), item.size, settings);
        const b = a + baseWidth;
        if (partIndex > 0) {
          const previous = rowParts[partIndex - 1];
          leftLimit = (measure(rowChars.slice(0, previous.end).join(""), item.size, settings) + a) / 2;
        }
        if (partIndex + 1 < rowParts.length) {
          const next = rowParts[partIndex + 1];
          rightLimit = (b + measure(rowChars.slice(0, next.start).join(""), item.size, settings)) / 2;
        }
        const middle = (a + b) / 2;
        const allowed = Math.max(baseWidth, 2 * Math.min(middle - leftLimit, rightLimit - middle));
        let rubySize = item.ruby_size;
        const rubyWidth = measure(part.text, rubySize, settings);
        if (rubyWidth > allowed && allowed > 0) {
          rubySize = Math.max(item.size * 0.25, (rubySize * allowed) / rubyWidth);
        }
        nodes.push(
          <span className="sub-ruby-base" key={`ruby-${partIndex}`}>
            {letters.slice(part.start, part.end)}
            <span
              className="sub-ruby"
              data-ruby={item.index}
              aria-hidden="true"
              style={{ fontSize: rubySize * scale, color: settings.color }}
            >
              {part.text}
            </span>
          </span>,
        );
        position = part.end;
      });
      nodes.push(...letters.slice(position));
      return (
        <span key={rowIndex}>
          {rowIndex ? "\n" : null}
          {nodes}
        </span>
      );
    });
  }

  const shown = [...visible];
  if (offset && !shown.some((event) => event.index === offset.index)) {
    const held = events.find((event) => event.index === offset.index);
    if (held) shown.push(held);
  }

  const outline = Math.max(0, settings.outline * (Math.min(width, height) / 1080));

  return (
    <div className="sub-overlay" ref={root} data-testid="subtitle-overlay">
      {grid ? (
        <svg className="sub-grid" viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true">
          {[100 / 3, 200 / 3].map((value) => (
            <g key={value}>
              <line x1={value} y1="0" x2={value} y2="100" />
              <line x1="0" y1={value} x2="100" y2={value} />
            </g>
          ))}
          <line x1="50" y1="0" x2="50" y2="100" />
          <line x1="0" y1="50" x2="100" y2="50" />
        </svg>
      ) : null}
      {shown.map((item) => {
        const line = lyrics[item.index];
        if (!line) return null;
        let opacity = 1;
        if (item.fade > 0 && !offset) {
          opacity = clamp(Math.min((current - item.start) / item.fade, (item.end - current) / item.fade), 0, 1);
        }
        const align = item.align || "center";
        const individual = line.x != null && line.y != null;
        const mainWidth = Math.max(0, ...item.lines.map((row) => measure(row, item.size, settings)));
        const mainX = alignedCenter(
          item.x,
          individual
            ? align === "left"
              ? item.x - mainWidth / 2 / width
              : align === "right"
                ? item.x + mainWidth / 2 / width
                : undefined
            : item.anchor_x,
          align,
          mainWidth,
          width,
          outline,
        );
        const transAlign = item.translation_align || align;
        const transWidth = Math.max(
          0,
          ...item.translation.map((row) => measure(row, item.translation_size, settings)),
        );
        let transAnchor = item.translation_anchor_x;
        const second = settings.rows?.[1];
        if (item.translation.length && second?.x == null && second?.align == null && align !== "center") {
          transAnchor = align === "left" ? mainX - mainWidth / 2 / width : mainX + mainWidth / 2 / width;
        }
        const transX = alignedCenter(
          item.translation_x ?? item.x,
          transAnchor,
          transAlign,
          transWidth,
          width,
          outline,
        );
        const movingMain = Boolean(offset && offset.index === item.index && !offset.translation);
        const independentTranslation = second?.x != null || second?.y != null || second?.align != null;
        const movingTranslation = Boolean(
          offset &&
            offset.index === item.index &&
            (offset.translation || !onMoveRow || !independentTranslation),
        );
        return (
          <div key={`${item.index}-${item.start}`} className="sub-event" style={{ opacity }} data-row={item.row}>
            {item.ruby && !item.ruby_parts?.length ? (
              <div className="sub-text sub-ruby-fallback" data-ruby={item.index} style={textStyle(item.ruby_size, mainX, item.ruby_y, movingMain)}>
                {item.ruby}
              </div>
            ) : null}
            <div
              className={`sub-text sub-main${editable ? " editable" : ""}${movingMain ? " moving" : ""}`}
              data-testid={testId}
              title={editable ? "長按後拖曳可調整字幕位置" : line.text}
              style={{
                ...textStyle(item.size, mainX, item.y, movingMain, align),
                lineHeight: item.line_height ? `${item.line_height * scale}px` : 1,
              }}
              onPointerDown={(event) => begin(event, item, mainX)}
              onPointerMove={move}
              onPointerUp={end}
              onPointerCancel={clear}
              onLostPointerCapture={() => {
                if (drag.current) clear();
              }}
              onContextMenu={(event) => event.preventDefault()}
            >
              {content(item, line)}
            </div>
            {item.translation.length ? (
              <div
                className={`sub-text${editable && onMoveRow ? " sub-translation-editable" : ""}`}
                data-translation={item.index}
                data-testid={onMoveRow ? "subtitle-preview-translation" : undefined}
                style={textStyle(item.translation_size, transX, item.translation_y, movingTranslation, transAlign)}
                onPointerDown={onMoveRow ? (event) => begin(event, item, transX, true) : undefined}
                onPointerMove={onMoveRow ? move : undefined}
                onPointerUp={onMoveRow ? end : undefined}
                onPointerCancel={onMoveRow ? clear : undefined}
                onLostPointerCapture={
                  onMoveRow
                    ? () => {
                        if (drag.current) clear();
                      }
                    : undefined
                }
                onContextMenu={(event) => event.preventDefault()}
              >
                {item.translation.join("\n")}
              </div>
            ) : null}
          </div>
        );
      })}
      {!shown.length && sample ? <Sample settings={settings} sample={sample} width={width} height={height} styleFor={textStyle} /> : null}
    </div>
  );
}

function Sample({
  settings,
  sample,
  width,
  height,
  styleFor,
}: {
  settings: SubtitleSettings;
  sample: SubtitleLine;
  width: number;
  height: number;
  styleFor: (fontSize: number, x: number, y: number, moving?: boolean, align?: SubtitleAlign) => CSSProperties;
}) {
  const row = settings.rows?.[0];
  const align = row?.align || settings.align || "center";
  const fontSize = settings.size * (Math.min(width, height) / 1080);
  const contentWidth = measure(sample.text, fontSize, settings);
  const side = 0.025;
  const anchor =
    row?.x ??
    (align === "left" ? side : align === "right" ? 1 - side : settings.x ?? 0.5);
  const x = alignedCenter(anchor, anchor, align, contentWidth, width, 0);
  const y =
    row?.y ??
    settings.y ??
    1 - (settings.margin * (Math.min(width, height) / 1080) + fontSize * 0.6) / height;
  return (
    <div className="sub-text sub-sample" style={styleFor(fontSize, x, y, false, align)}>
      {sample.text}
    </div>
  );
}
