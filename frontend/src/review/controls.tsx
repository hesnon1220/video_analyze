import { memo, useEffect, useMemo, useState } from "react";

export function NumberField({
  label,
  value,
  onCommit,
  disabled,
  step = 0.01,
  testId,
  min,
  max,
}: {
  label: string;
  value: number;
  onCommit: (value: number) => void;
  disabled?: boolean;
  step?: number;
  testId?: string;
  min?: number;
  max?: number;
}) {
  const display = String(Number((Number(value) || 0).toFixed(3)));
  const [draft, setDraft] = useState(display);
  useEffect(() => setDraft(display), [display]);

  function commit() {
    if (disabled) return;
    const next = Number(draft);
    if (draft.trim() === "" || !Number.isFinite(next)) {
      setDraft(display);
      return;
    }
    if (Math.abs(next - Number(display)) > 1e-9) onCommit(next);
    setDraft(display);
  }

  return (
    <label className="re-field">
      <span>{label}</span>
      <input
        data-testid={testId}
        type="number"
        step={step}
        min={min}
        max={max}
        value={draft}
        disabled={disabled}
        onChange={(event) => setDraft(event.target.value)}
        onBlur={commit}
        onKeyDown={(event) => {
          if (event.key === "Enter") {
            event.currentTarget.blur();
          } else if (event.key === "Escape") {
            setDraft(display);
          }
        }}
      />
    </label>
  );
}

export function Thumb({ src, className = "" }: { src?: string; className?: string }) {
  const [failed, setFailed] = useState(false);
  useEffect(() => setFailed(false), [src]);
  if (!src || failed) return <span className={`re-thumb re-thumb-empty ${className}`} aria-hidden="true">🎞️</span>;
  return (
    <img
      className={`re-thumb ${className}`}
      src={src}
      alt=""
      loading="lazy"
      decoding="async"
      draggable={false}
      onError={() => setFailed(true)}
    />
  );
}

export const Waveform = memo(function Waveform({ peaks }: { peaks: number[] }) {
  const path = useMemo(() => {
    if (!peaks.length) return "";
    const limit = 2400;
    const count = Math.min(peaks.length, limit);
    const parts: string[] = [];
    for (let i = 0; i < count; i += 1) {
      const from = Math.floor((i * peaks.length) / count);
      const to = Math.max(from + 1, Math.floor(((i + 1) * peaks.length) / count));
      let peak = 0;
      for (let j = from; j < to && j < peaks.length; j += 1) peak = Math.max(peak, Math.abs(Number(peaks[j]) || 0));
      const h = Math.max(0.6, Math.min(1, peak) * 46);
      const x = ((i + 0.5) / count) * 1000;
      parts.push(`M${x.toFixed(2)} ${(50 - h).toFixed(2)}V${(50 + h).toFixed(2)}`);
    }
    return parts.join("");
  }, [peaks]);
  if (!peaks.length) return null;
  return (
    <svg className="re-waveform" viewBox="0 0 1000 100" preserveAspectRatio="none" aria-hidden="true">
      <path d={path} vectorEffect="non-scaling-stroke" />
    </svg>
  );
});

export const SHORTCUTS: [string, string][] = [
  ["Space", "播放／暫停"],
  ["M", "在播放線新增畫面切點（播放中也可使用）"],
  ["J / K / L", "倒退／停止／向前播放"],
  ["← / →", "前一幀／後一幀"],
  ["Shift + ← / →", "前後移動 1 秒"],
  ["↑ / ↓", "上一個／下一個切點"],
  ["V / C", "選取工具／分割工具"],
  ["Ctrl + K", "在播放線分割選取軌道"],
  ["Delete / Backspace", "刪除選取的切點或拍點"],
  ["Alt + ← / →", "微調選取的切點或拍點"],
  ["B", "在播放線新增拍點"],
  ["S", "切換吸附"],
  ["Alt + 拖曳", "暫時關閉吸附"],
  ["Ctrl + Z", "復原"],
  ["Ctrl + Shift + Z / Ctrl + Y", "重做"],
  ["Ctrl + S", "保存專案"],
  ["滾輪 / Ctrl + 滾輪", "以游標位置縮放"],
  ["Shift + 滾輪 / Alt + 滾輪", "水平捲動／垂直捲動"],
  ["長按時間軸並拖曳", "左右移動時間軸"],
  ["\\", "顯示整段時間軸"],
];
