import { useEffect, useRef, useState } from "react";
import { Project, isActiveJob, isReadOnly, patchProject, projectBase, projectRequest } from "./projects";
import { errorText } from "./ProjectsPage";
import { LAYOUT_LABELS, SubtitleData, subtitleUrl } from "./subtitles";
import { WorkflowFooter, registerSaver, rememberRenderOrigin, setSaveStatus } from "./workflow";
import type { ProjectStep } from "./ProjectWorkflow";
import "./subtitles.css";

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
  subtitle_output: "burn" | "embed" | "none";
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
  go: (step: ProjectStep) => void;
};

function outputPayload(form: Output): Record<string, unknown> {
  const result: Record<string, unknown> = { ...form };
  delete result.subtitle_size;
  delete result.subtitle_margin;
  result.burn_subtitles = form.subtitle_output === "burn";
  return result;
}

export default function OutputSettings({ project, onChange, onRefresh, onStarted, go }: Props) {
  const [form, setFormState] = useState<Output | null>(null);
  const [saved, setSavedState] = useState<Output | null>(null);
  const formRef = useRef<Output | null>(null);
  const savedRef = useRef<Output | null>(null);
  const saving = useRef<Promise<void> | null>(null);
  const [subtitle, setSubtitle] = useState<SubtitleData | null>(null);
  const [notice, setNotice] = useState("");
  const [pendingCuts, setPendingCuts] = useState(false);

  function setForm(value: Output | null | ((current: Output | null) => Output | null)) {
    const next = typeof value === "function" ? value(formRef.current) : value;
    formRef.current = next;
    setFormState(next);
  }

  function setSaved(value: Output | null) {
    savedRef.current = value;
    setSavedState(value);
  }
  const [ratio, setRatio] = useState("16:9");
  const [customFps, setCustomFps] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [message, setMessage] = useState("");
  const disabled = busy || isReadOnly(project) || isActiveJob(project.job) || project.status === "completed";
  const dirty = Boolean(form && saved && JSON.stringify(form) !== JSON.stringify(saved));

  useEffect(() => {
    let cancelled = false;
    setForm(null);
    setSaved(null);
    setError("");
    projectRequest<{ render: Output }>(`${projectBase(project.id)}/output-settings`)
      .then(({ render }) => {
        if (cancelled) return;
        const normalized: Output = {
          ...render,
          subtitle_output: render.subtitle_output || (render.burn_subtitles ? "burn" : "none"),
        };
        setForm(normalized);
        setSaved(normalized);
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

  async function flush(): Promise<void> {
    if (saving.current) await saving.current;
    const operation = (async () => {
      try {
        while (formRef.current && savedRef.current && JSON.stringify(formRef.current) !== JSON.stringify(savedRef.current)) {
          const snapshot = formRef.current;
          const problem = validate(snapshot);
          if (problem) throw new Error(problem);
          setSaveStatus("保存中");
          const updated = await patchProject(project.id, { settings: { params: { render: outputPayload(snapshot) } } });
          setSaved(snapshot);
          onChange(updated);
        }
        setError("");
        setSaveStatus("已保存");
      } catch (err) {
        setError(errorText(err));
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

  useEffect(() => {
    const unregister = registerSaver(() => flushRef.current());
    return () => {
      unregister();
      setSaveStatus("");
    };
  }, []);

  useEffect(() => {
    if (!dirty || disabled) return;
    const handle = window.setTimeout(() => {
      void flushRef.current().catch(() => undefined);
    }, 500);
    return () => window.clearTimeout(handle);
  }, [form, dirty, disabled]);

  useEffect(() => {
    let cancelled = false;
    if (project.active_job_id) {
      projectRequest<SubtitleData>(subtitleUrl(project))
        .then((value) => {
          if (!cancelled) setSubtitle(value);
        })
        .catch(() => undefined);
      projectRequest<{ pending?: boolean }>(`${projectBase(project.id)}/cuts`)
        .then((value) => {
          if (!cancelled) setPendingCuts(Boolean(value.pending));
        })
        .catch(() => undefined);
    }
    return () => {
      cancelled = true;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [project.id, project.active_job_id]);

  async function renderNow() {
    setBusy(true);
    setError("");
    setMessage("");
    try {
      await flushRef.current();
      const current = formRef.current;
      if (!current) return;
      const updated = await projectRequest<Project>(`${projectBase(project.id)}/render`, "POST", {
        render: outputPayload(current),
        apply_pending: true,
      });
      rememberRenderOrigin(project.id, "export");
      onChange(updated);
      onStarted();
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
                const convert = container !== "mkv" && form.subtitle_output === "embed";
                setForm({
                  ...form,
                  container,
                  video_codec: video,
                  audio_codec: audio,
                  crf: video === "libvpx-vp9" ? form.crf : Math.min(form.crf, 51),
                  ...(convert ? { subtitle_output: "burn" as const, burn_subtitles: true } : {}),
                });
                setNotice(convert ? `${container.toUpperCase()} 不支援封裝 ASS 字幕軌，已改為燒錄到影片。你也可以選擇另外提供字幕檔。` : "");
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

        <h3 className="pm-subtitle">字幕輸出方式</h3>
        <div className="subtitle-output-choices" role="radiogroup" aria-label="字幕輸出方式">
          {([
            ["burn", "燒錄到影片", "字幕直接畫入影像，所有播放器都會顯示。"],
            ...(form.container === "mkv" ? [["embed", "封裝為字幕軌", "以 ASS 封裝進 MKV，播放器可開啟或關閉字幕。"]] : []),
            ["none", "不加入影片", "影片不含字幕，另外提供字幕檔。"],
          ] as ["burn" | "embed" | "none", string, string][]).map(([value, label, description]) => (
            <label key={value} className={`subtitle-output-choice${form.subtitle_output === value ? " selected" : ""}`}>
              <input
                type="radio"
                name="subtitle-output"
                data-testid={`subtitle-output-${value}`}
                checked={form.subtitle_output === value}
                onChange={() => {
                  setForm({ ...form, subtitle_output: value, burn_subtitles: value === "burn" });
                  setNotice("");
                }}
              />
              <span><strong>{label}</strong><small>{description}</small></span>
            </label>
          ))}
        </div>
        {notice ? <p className="message">{notice}</p> : null}
        {form.container !== "mkv" ? <p className="meta">選擇 MKV 可將字幕封裝為可開關的字幕軌。</p> : null}

        <details className="output-advanced">
          <summary>進階設定：編碼、位元率與編碼速度</summary>
          <div className="output-settings-grid">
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

          </div>
        </details>
      </fieldset>

      <div className="output-subtitle-summary">
        <span>
          {subtitle
            ? `字幕：${subtitle.lyrics.length} 句 · ${LAYOUT_LABELS[subtitle.settings.layout]} · 字級 ${subtitle.settings.size}${subtitle.settings.early ? " · 提前 3 秒顯示" : ""}`
            : "字幕內容與樣式可在字幕設定頁調整。"}
        </span>
        <button type="button" className="secondary pm-inline" onClick={() => go("subtitles")}>前往字幕設定</button>
      </div>

        <p className="meta" data-testid="output-summary">
          {form.container.toUpperCase()} · {form.width}×{form.height} ·{" "}
          {form.fps === "source" ? "來源幀率" : `${form.fps} fps`} · {CODEC_LABELS[form.video_codec]}
          {estimated ? ` · 預估檔案約 ${estimated.toFixed(1)} MB` : ""}
        </p>
      {project.render_pending ? (
        <div className="message" data-testid="output-pending">
          <strong>有修改尚未渲染</strong>
          <ul>
            {pendingChanges(project).map((item) => <li key={item}>{item}</li>)}
            {pendingCuts ? <li>畫面切點尚未重新編排</li> : null}
          </ul>
        </div>
      ) : null}
      <p className="meta">重新渲染會套用已保存的畫面、素材與字幕修改。標記為換鏡的片段會更換畫面；啟用 LLM 時會一併協助選鏡。</p>
      {error ? <p className="error">{error}</p> : null}
      {message ? <p className="message">{message}</p> : null}
      <div className="pm-actions">
        <span className={`save-state ${error && dirty ? "failed" : dirty ? "saving" : "saved"}`} data-testid="output-save-state" role="status">
          {error && dirty ? "保存失敗" : dirty ? "保存中…" : "已保存"}
        </span>
        {error && dirty ? <button type="button" className="secondary" onClick={() => void flushRef.current().catch(() => undefined)}>重試保存</button> : null}
        {project.has_film && (project.render_pending || dirty) ? null : project.has_film ? (
          <button type="button" className="secondary" data-testid="output-render-again" disabled={disabled || !project.has_plan} onClick={() => void renderNow()}>
            重新渲染
          </button>
        ) : null}
      </div>
      <WorkflowFooter
        back={
          <>
            <button type="button" className="secondary" onClick={() => go("subtitles")}>返回字幕設定</button>
            <button type="button" className="secondary" disabled={!project.has_plan} onClick={() => go("review")}>返回人工審核</button>
          </>
        }
        info={
          !project.has_plan
            ? "尚未產生剪輯結果，請先到工作室開始自動剪輯。"
            : project.status === "completed"
              ? "專案已完成，可直接確認並下載成片。"
              : project.render_pending || dirty || !project.has_film
                ? "請先重新渲染，確認最新成片後再輸出。"
                : "成片已是最新版本。"
        }
      >
        {project.status === "completed" ? (
          <button type="button" className="workflow-primary" onClick={() => go("confirm")}>確認輸出</button>
        ) : project.render_pending || dirty || !project.has_film ? (
          <button
            type="button"
            className="workflow-primary"
            data-testid="output-render"
            disabled={disabled || !project.job || !project.has_plan}
            onClick={() => void renderNow()}
          >
            {project.has_film ? "套用修改並重新渲染" : "開始渲染成片"}
          </button>
        ) : (
          <button type="button" className="workflow-primary" data-testid="output-confirm" disabled={busy} onClick={() => go("confirm")}>
            確認輸出
          </button>
        )}
      </WorkflowFooter>
    </div>
  );
}

function pendingChanges(project: Project): string[] {
  const labels: Record<string, string> = {
    edits: "畫面、素材或歌詞",
    subtitles: "字幕",
    replan: "畫面切點或素材編排",
    update: "輸出或專案設定",
  };
  const history = [...(project.history || [])].reverse();
  const result: string[] = [];
  for (const item of history) {
    if (item.action === "succeeded" || item.action === "render") break;
    const label = labels[item.action];
    if (label && !result.includes(label)) result.push(label);
  }
  return result.length ? result : ["已保存的剪輯、字幕或輸出設定"];
}
