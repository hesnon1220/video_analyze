import { useEffect, useState } from "react";
import { Project, isActiveJob, isReadOnly, patchProject, projectBase, projectRequest } from "./projects";
import { errorText } from "./ProjectsPage";

type Output = {
  container: string;
  width: number;
  height: number;
  fps: string;
  video_codec: string;
  audio_codec: string;
  crf: number;
  preset: string;
  fit_mode: string;
  video_bitrate: number;
  audio_bitrate: number;
  burn_subtitles: boolean;
  subtitle_size: number;
  subtitle_margin: number;
  end_card_sec: number;
  end_card_text: string;
};

const RATIOS: Record<string, [number, number]> = {
  "16:9": [16, 9],
  "9:16": [9, 16],
  "1:1": [1, 1],
  "4:3": [4, 3],
  "3:4": [3, 4],
  "21:9": [21, 9],
};

const VIDEO_CODECS: Record<string, string[]> = {
  mp4: ["libx264", "libx265"],
  mov: ["libx264", "libx265"],
  mkv: ["libx264", "libx265", "libvpx-vp9"],
  webm: ["libvpx-vp9"],
};
const AUDIO_CODECS: Record<string, string[]> = {
  mp4: ["aac"],
  mov: ["aac"],
  mkv: ["aac", "libopus"],
  webm: ["libopus"],
};
const CODEC_LABELS: Record<string, string> = {
  libx264: "H.264（相容性高）",
  libx265: "H.265 / HEVC（檔案較小）",
  "libvpx-vp9": "VP9",
  aac: "AAC",
  libopus: "Opus",
};
const FPS = ["23.976", "24", "25", "29.97", "30", "50", "59.94", "60"];

function even(value: number) {
  return Math.max(2, Math.round(value / 2) * 2);
}

function ratioOf(width: number, height: number): string {
  for (const [name, [w, h]] of Object.entries(RATIOS)) {
    if (Math.abs(width / height - w / h) < 0.015) return name;
  }
  return "custom";
}

function dimensions(ratio: string, shortSide: number): [number, number] {
  const [w, h] = RATIOS[ratio] || RATIOS["16:9"];
  return w >= h ? [even((shortSide * w) / h), shortSide] : [shortSide, even((shortSide * h) / w)];
}

type Props = {
  project: Project;
  onChange: (project: Project) => void;
  onRefresh: () => Promise<void>;
  onStarted: () => void;
};

export default function OutputSettings({ project, onChange, onRefresh, onStarted }: Props) {
  const [form, setForm] = useState<Output | null>(null);
  const [saved, setSaved] = useState<Output | null>(null);
  const [ratio, setRatio] = useState("16:9");
  const [customFps, setCustomFps] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [message, setMessage] = useState("");
  const disabled = busy || isReadOnly(project) || isActiveJob(project.job);
  const dirty = Boolean(form && saved && JSON.stringify(form) !== JSON.stringify(saved));

  useEffect(() => {
    let cancelled = false;
    setForm(null);
    setSaved(null);
    setError("");
    projectRequest<{ render: Output }>(`${projectBase(project.id)}/output-settings`)
      .then(({ render }) => {
        if (cancelled) return;
        setForm(render);
        setSaved(render);
        setRatio(ratioOf(render.width, render.height));
        setCustomFps(render.fps !== "source" && !FPS.includes(String(render.fps)));
      })
      .catch((err) => {
        if (!cancelled) setError(errorText(err));
      });
    return () => {
      cancelled = true;
    };
  }, [project.id]);

  useEffect(() => {
    if (!dirty) return;
    const leave = (event: BeforeUnloadEvent) => {
      event.preventDefault();
      event.returnValue = "";
    };
    window.addEventListener("beforeunload", leave);
    return () => window.removeEventListener("beforeunload", leave);
  }, [dirty]);

  function update<K extends keyof Output>(key: K, value: Output[K]) {
    setForm((current) => (current ? { ...current, [key]: value } : current));
    setMessage("");
  }

  function validate(value: Output): string {
    if (
      !Number.isInteger(value.width) ||
      !Number.isInteger(value.height) ||
      value.width < 360 ||
      value.height < 360 ||
      value.width > 3840 ||
      value.height > 3840 ||
      value.width % 2 !== 0 ||
      value.height % 2 !== 0
    ) {
      return "寬度與高度需為 360 到 3840 之間的偶數。";
    }
    if (value.width * value.height > 3840 * 2160) return "輸出解析度不可超過 4K 的像素總數。";
    if (value.fps !== "source") {
      const fps = Number(value.fps);
      if (!Number.isFinite(fps) || fps < 1 || fps > 120) return "幀率需介於 1 到 120 fps。";
    }
    if (value.video_bitrate !== 0 && (value.video_bitrate < 200 || value.video_bitrate > 100000)) {
      return "影像位元率需介於 200 到 100000 kbps。";
    }
    return "";
  }

  async function submit(renderNow: boolean) {
    if (!form) return;
    const problem = validate(form);
    if (problem) {
      setError(problem);
      return;
    }
    setBusy(true);
    setError("");
    setMessage("");
    try {
      if (renderNow) {
        const updated = await projectRequest<Project>(`${projectBase(project.id)}/render`, "POST", {
          render: form,
          apply_pending: true,
        });
        setSaved(form);
        document.querySelector('[data-testid="output-settings"]')?.setAttribute("data-review-dirty", "0");
        onChange(updated);
        onStarted();
      } else {
        const updated = await patchProject(project.id, { settings: { params: { render: form } } });
        setSaved(form);
        onChange(updated);
        setMessage("輸出設定已保存，下次渲染時套用。");
        await onRefresh();
      }
    } catch (err) {
      setError(errorText(err));
    } finally {
      setBusy(false);
    }
  }

  if (!form) {
    return (
      <div className="output-settings" data-testid="output-settings">
        {error ? <p className="error">{error}</p> : <p className="placeholder">正在讀取輸出設定…</p>}
      </div>
    );
  }

  const shortSide = Math.min(form.width, form.height);
  const matchedSize =
    ratio !== "custom" &&
    [480, 720, 1080, 1440, 2160].find((size) => {
      const [w, h] = dimensions(ratio, size);
      return w === form.width && h === form.height;
    });

  const estimated =
    project.job?.result?.duration && form.video_bitrate
      ? ((form.video_bitrate + (form.audio_bitrate || (form.audio_codec === "libopus" ? 160 : 192))) *
          1000 *
          (Number(project.job.result.duration) + form.end_card_sec)) /
        8 /
        1024 /
        1024
      : 0;

  return (
    <div className="output-settings" data-testid="output-settings" data-review-dirty={dirty ? "1" : "0"}>
      <fieldset disabled={disabled}>
        <div className="output-settings-grid">
          <label className="pm-field">
            <span>影片格式</span>
            <select
              data-testid="output-container"
              value={form.container}
              onChange={(event) => {
                const container = event.target.value;
                const video = VIDEO_CODECS[container].includes(form.video_codec)
                  ? form.video_codec
                  : VIDEO_CODECS[container][0];
                const audio = AUDIO_CODECS[container].includes(form.audio_codec)
                  ? form.audio_codec
                  : AUDIO_CODECS[container][0];
                setForm({
                  ...form,
                  container,
                  video_codec: video,
                  audio_codec: audio,
                  crf: video === "libvpx-vp9" ? form.crf : Math.min(form.crf, 51),
                });
                setMessage("");
              }}
            >
              <option value="mp4">MP4</option>
              <option value="mov">MOV</option>
              <option value="mkv">MKV</option>
              <option value="webm">WebM</option>
            </select>
          </label>

          <label className="pm-field">
            <span>畫面比例</span>
            <select
              data-testid="output-ratio"
              value={ratio}
              onChange={(event) => {
                const next = event.target.value;
                setRatio(next);
                if (next !== "custom") {
                  const [width, height] = dimensions(next, Math.max(360, shortSide || 720));
                  setForm({ ...form, width, height });
                  setMessage("");
                }
              }}
            >
              <option value="16:9">16:9 橫式</option>
              <option value="9:16">9:16 直式</option>
              <option value="1:1">1:1 正方形</option>
              <option value="4:3">4:3</option>
              <option value="3:4">3:4</option>
              <option value="21:9">21:9 寬螢幕</option>
              <option value="custom">自訂比例</option>
            </select>
          </label>

          <label className="pm-field">
            <span>解析度</span>
            <select
              data-testid="output-resolution"
              value={matchedSize ? String(matchedSize) : "custom"}
              onChange={(event) => {
                if (event.target.value === "custom") {
                  setRatio("custom");
                  return;
                }
                const nextRatio = ratio === "custom" ? "16:9" : ratio;
                setRatio(nextRatio);
                const [width, height] = dimensions(nextRatio, Number(event.target.value));
                setForm({ ...form, width, height });
                setMessage("");
              }}
            >
              <option value="480">480p</option>
              <option value="720">720p</option>
              <option value="1080">1080p</option>
              <option value="1440">1440p</option>
              <option value="2160">2160p（4K）</option>
              <option value="custom">自訂尺寸</option>
            </select>
          </label>

          <div className="pm-field">
            <span>寬度 × 高度（像素）</span>
            <div className="output-dimensions">
              <input
                type="number"
                aria-label="輸出寬度"
                min={360}
                max={3840}
                step={2}
                value={form.width || ""}
                onChange={(event) => {
                  setRatio("custom");
                  update("width", Number(event.target.value));
                }}
              />
              <span>×</span>
              <input
                type="number"
                aria-label="輸出高度"
                min={360}
                max={3840}
                step={2}
                value={form.height || ""}
                onChange={(event) => {
                  setRatio("custom");
                  update("height", Number(event.target.value));
                }}
              />
            </div>
          </div>

          <label className="pm-field">
            <span>畫面適配</span>
            <select data-testid="output-fit" value={form.fit_mode} onChange={(event) => update("fit_mode", event.target.value)}>
              <option value="pad">保留完整畫面（黑邊）</option>
              <option value="crop">裁切填滿畫面</option>
              <option value="blur">模糊背景填滿</option>
            </select>
          </label>

          <label className="pm-field">
            <span>幀率（fps）</span>
            <select
              data-testid="output-fps"
              value={customFps ? "custom" : String(form.fps)}
              onChange={(event) => {
                if (event.target.value === "custom") {
                  setCustomFps(true);
                  if (form.fps === "source") update("fps", "30");
                } else {
                  setCustomFps(false);
                  update("fps", event.target.value);
                }
              }}
            >
              <option value="source">來源幀率</option>
              {FPS.map((fps) => (
                <option key={fps} value={fps}>
                  {fps} fps
                </option>
              ))}
              <option value="custom">自訂幀率</option>
            </select>
            {customFps ? (
              <input
                type="number"
                aria-label="自訂幀率"
                min={1}
                max={120}
                step="any"
                value={form.fps === "source" ? "" : form.fps}
                onChange={(event) => update("fps", event.target.value)}
              />
            ) : null}
          </label>

          <label className="pm-field">
            <span>影像編碼</span>
            <select
              data-testid="output-video-codec"
              value={form.video_codec}
              onChange={(event) => {
                const video = event.target.value;
                setForm({ ...form, video_codec: video, crf: video === "libvpx-vp9" ? form.crf : Math.min(51, form.crf) });
                setMessage("");
              }}
            >
              {(VIDEO_CODECS[form.container] || []).map((codec) => (
                <option key={codec} value={codec}>
                  {CODEC_LABELS[codec]}
                </option>
              ))}
            </select>
          </label>

          <label className="pm-field">
            <span>音訊編碼</span>
            <select
              data-testid="output-audio-codec"
              value={form.audio_codec}
              onChange={(event) => update("audio_codec", event.target.value)}
            >
              {(AUDIO_CODECS[form.container] || []).map((codec) => (
                <option key={codec} value={codec}>
                  {CODEC_LABELS[codec]}
                </option>
              ))}
            </select>
          </label>

          <label className="pm-field">
            <span>品質控制</span>
            <select
              data-testid="output-quality-mode"
              value={form.video_bitrate > 0 ? "bitrate" : "crf"}
              onChange={(event) => update("video_bitrate", event.target.value === "bitrate" ? 8000 : 0)}
            >
              <option value="crf">固定品質（CRF）</option>
              <option value="bitrate">指定影像位元率</option>
            </select>
          </label>

          {form.video_bitrate > 0 ? (
            <label className="pm-field">
              <span>影像位元率（kbps）</span>
              <input
                type="number"
                min={200}
                max={100000}
                step={100}
                value={form.video_bitrate}
                onChange={(event) => update("video_bitrate", Number(event.target.value))}
              />
            </label>
          ) : (
            <label className="pm-field">
              <span>CRF（數值越小，畫質越高）</span>
              <input
                data-testid="output-crf"
                type="number"
                min={0}
                max={form.video_codec === "libvpx-vp9" ? 63 : 51}
                value={form.crf}
                onChange={(event) => update("crf", Number(event.target.value))}
              />
            </label>
          )}

          <label className="pm-field">
            <span>音訊位元率</span>
            <select value={form.audio_bitrate} onChange={(event) => update("audio_bitrate", Number(event.target.value))}>
              <option value={0}>預設（{form.audio_codec === "libopus" ? "160" : "192"} kbps）</option>
              {[96, 128, 160, 192, 256, 320].map((bitrate) => (
                <option key={bitrate} value={bitrate}>
                  {bitrate} kbps
                </option>
              ))}
            </select>
          </label>

          <label className="pm-field">
            <span>編碼速度</span>
            <select value={form.preset} onChange={(event) => update("preset", event.target.value)}>
              <option value="ultrafast">最快</option>
              <option value="superfast">非常快</option>
              <option value="veryfast">很快</option>
              <option value="faster">較快</option>
              <option value="fast">快</option>
              <option value="medium">標準</option>
              <option value="slow">慢（壓縮效率較高）</option>
            </select>
          </label>

          <label className="pm-field">
            <span>字幕</span>
            <select
              value={form.burn_subtitles ? "burn" : "separate"}
              onChange={(event) => update("burn_subtitles", event.target.value === "burn")}
            >
              <option value="separate">另外提供字幕檔</option>
              <option value="burn">燒錄到影片</option>
            </select>
          </label>

          <label className="pm-field">
            <span>片尾長度（秒，0 為不加片尾）</span>
            <input
              type="number"
              min={0}
              max={8}
              step={0.5}
              value={form.end_card_sec}
              onChange={(event) => update("end_card_sec", Number(event.target.value))}
            />
          </label>

          <label className="pm-field">
            <span>片尾文字</span>
            <input
              type="text"
              maxLength={20}
              value={form.end_card_text}
              onChange={(event) => update("end_card_text", event.target.value)}
            />
          </label>
        </div>

        <p className="meta" data-testid="output-summary">
          {form.container.toUpperCase()} · {form.width}×{form.height} ·{" "}
          {form.fps === "source" ? "來源幀率" : `${form.fps} fps`} · {CODEC_LABELS[form.video_codec]}
          {estimated ? ` · 預估檔案約 ${estimated.toFixed(1)} MB` : ""}
        </p>
        <p className="meta">渲染會沿用目前保存的素材、片段與畫面切點，只補上尚未填入的段落。</p>
        <div className="pm-actions">
          <button type="button" className="secondary" disabled={!dirty} onClick={() => void submit(false)}>
            保存輸出設定
          </button>
          <button
            type="button"
            data-testid="output-render"
            disabled={!project.job || !project.has_plan}
            onClick={() => void submit(true)}
          >
            依目前剪輯重新剪切與渲染
          </button>
        </div>
      </fieldset>
      {error ? <p className="error">{error}</p> : null}
      {message ? <p className="message">{message}</p> : null}
    </div>
  );
}
