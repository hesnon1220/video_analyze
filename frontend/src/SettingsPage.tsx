import { FormEvent, useEffect, useState } from "react";
import {
  ErrorReportStatus,
  PlatformSettings,
  fetchErrorReports,
  fetchSettings,
  isDesktop,
  resetSettings,
  saveSettings,
  testLlmConnection,
} from "./api";
import AnalysisModelSettings from "./AnalysisModelSettings";
import ErrorReportSettings from "./ErrorReportSettings";
import StorageSettings from "./StorageSettings";
import UpdateSettings from "./UpdateSettings";

type Props = {
  onSaved?: (settings: PlatformSettings) => void;
  initialTab?: "updates";
};

function numberValue(value: string, fallback: number): number {
  const parsed = Number(value);
  return Number.isFinite(parsed) ? parsed : fallback;
}

const DEFAULT_OUTPUT = {
  width: 1280,
  height: 720,
  fps: "source",
  video_codec: "libx264",
  audio_codec: "aac",
  container: "mp4",
  crf: 18,
  preset: "medium",
};

const CONTAINER_CODECS: Record<string, string[]> = {
  mp4: ["libx264", "libx265"],
  mkv: ["libx264", "libx265", "libvpx-vp9"],
  webm: ["libvpx-vp9"],
};

const CONTAINER_AUDIO: Record<string, string[]> = {
  mp4: ["aac"],
  mkv: ["aac", "libopus"],
  webm: ["libopus"],
};

function applyContainer(container: string, current: { video_codec: string; audio_codec: string }) {
  const codecs = CONTAINER_CODECS[container] || CONTAINER_CODECS.mp4;
  const audios = CONTAINER_AUDIO[container] || CONTAINER_AUDIO.mp4;
  return {
    container,
    video_codec: codecs.includes(current.video_codec) ? current.video_codec : codecs[0],
    audio_codec: audios.includes(current.audio_codec) ? current.audio_codec : audios[0],
  };
}

const LLM_TEMPLATES = [
  { id: "grok-4.7", label: "Grok 4.7", base_url: "https://api.x.ai/v1", model: "grok-4.7" },
  { id: "grok-4.6", label: "Grok 4.6", base_url: "https://api.x.ai/v1", model: "grok-4.6" },
  { id: "grok-4.5", label: "Grok 4.5", base_url: "https://api.x.ai/v1", model: "grok-4.5" },
  { id: "gpt-4o-mini", label: "GPT-4o mini", base_url: "https://api.openai.com/v1", model: "gpt-4o-mini" },
  { id: "gpt-4o", label: "GPT-4o", base_url: "https://api.openai.com/v1", model: "gpt-4o" },
];

const SETTINGS_TABS = [
  { id: "llm", label: "模型" },
  { id: "runtime", label: "運算" },
  { id: "output", label: "輸出" },
  { id: "edit", label: "剪輯" },
] as const;

const DESKTOP_TABS = [...SETTINGS_TABS, { id: "storage", label: "存放位置" }, { id: "updates", label: "更新" }] as const;

const REPORT_TAB = { id: "reports", label: "錯誤回報" } as const;
const ANALYSIS_TAB = { id: "analysis", label: "分析模型" } as const;

type SettingsTab = (typeof DESKTOP_TABS)[number]["id"] | typeof REPORT_TAB.id | typeof ANALYSIS_TAB.id;

export default function SettingsPage({ onSaved, initialTab }: Props) {
  const [settings, setSettings] = useState<PlatformSettings | null>(null);
  const [apiKey, setApiKey] = useState("");
  const [status, setStatus] = useState("讀取設定中…");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const [tab, setTab] = useState<SettingsTab>(initialTab && isDesktop() ? initialTab : "llm");
  const [reports, setReports] = useState<ErrorReportStatus | null>(null);

  useEffect(() => {
    fetchErrorReports().then(setReports).catch(() => undefined);
    fetchSettings()
      .then((payload) => {
        setSettings({
          ...payload,
          render: { ...DEFAULT_OUTPUT, ...payload.render },
        });
        setStatus(payload.llm.api_key_set ? "API Key 已設定" : "尚未設定 API Key");
      })
      .catch((err) => setError(err instanceof Error ? err.message : "讀取設定失敗"));
  }, []);

  function update<K extends keyof PlatformSettings>(section: K, patch: Partial<PlatformSettings[K]>) {
    setSettings((current) => {
      if (!current) return current;
      return { ...current, [section]: { ...(current[section] as object), ...patch } };
    });
  }

  async function onSave(event: FormEvent) {
    event.preventDefault();
    if (!settings) return;
    setBusy(true);
    setError("");
    try {
      const saved = await saveSettings({
        llm: {
          base_url: settings.llm.base_url,
          model: settings.llm.model,
          director_mode: settings.llm.director_mode,
          max_tool_steps: settings.llm.max_tool_steps,
          ...(apiKey.trim() ? { api_key: apiKey.trim() } : {}),
        },
        rhythm: settings.rhythm,
        editing: settings.editing,
        oped: settings.oped,
        render: settings.render,
        refine: settings.refine,
        timeline_qa: settings.timeline_qa,
        resources: {
          cpu_threads: resources.cpu_threads,
          enable_gpu: resources.enable_gpu,
        },
        ...(settings.features ? { features: settings.features } : {}),
      });
      setSettings(saved);
      setApiKey("");
      setStatus(saved.llm.api_key_set ? "設定已儲存，API Key 已設定" : "設定已儲存");
      onSaved?.(saved);
    } catch (err) {
      setError(err instanceof Error ? err.message : "儲存設定失敗");
    } finally {
      setBusy(false);
    }
  }

  async function onTest() {
    if (!settings) return;
    setBusy(true);
    setError("");
    try {
      const result = await testLlmConnection({
        base_url: settings.llm.base_url,
        model: settings.llm.model,
        ...(apiKey.trim() ? { api_key: apiKey.trim() } : {}),
      });
      setStatus(`${result.detail}${result.latency_ms ? ` · ${result.latency_ms} ms` : ""}`);
      if (!result.ok) setError(result.detail);
    } catch (err) {
      setError(err instanceof Error ? err.message : "測試連線失敗");
    } finally {
      setBusy(false);
    }
  }

  async function onReset() {
    setBusy(true);
    setError("");
    try {
      const restored = await resetSettings();
      setSettings({
        ...restored,
        render: { ...DEFAULT_OUTPUT, ...restored.render },
      });
      setApiKey("");
      setStatus("已恢復預設設定");
      onSaved?.(restored);
    } catch (err) {
      setError(err instanceof Error ? err.message : "重設設定失敗");
    } finally {
      setBusy(false);
    }
  }

  if (!settings) {
    return (
      <section className="panel settings-panel" data-testid="settings-page">
        <h2>平台設定</h2>
        <p className="placeholder">{error || status}</p>
      </section>
    );
  }

  const resources = settings.resources || {
    cpu_threads: 0,
    enable_gpu: true,
    logical_cpus: 1,
    quota: 1,
    cpu_percent: 0,
    worker_threads: 1,
    gpu_available: false,
    gpu_enabled: false,
  };

  const tabs: { id: SettingsTab; label: string }[] = [...(isDesktop() ? DESKTOP_TABS : SETTINGS_TABS)];
  if (settings.features) tabs.splice(1, 0, ANALYSIS_TAB);
  if (reports?.configured) tabs.push(REPORT_TAB);

  return (
    <form className="panel settings-panel" onSubmit={onSave} data-testid="settings-page">
      <h2>平台設定</h2>
      <p className="placeholder">LLM Key 只存在後端。畫面只會顯示是否已設定，不會回傳密鑰。</p>
      <div className="settings-layout">
        <nav className="subnav" aria-label="設定分類">
          {tabs.map((item) => (
            <button
              key={item.id}
              type="button"
              data-testid={`settings-tab-${item.id}`}
              className={tab === item.id ? "active" : ""}
              onClick={() => setTab(item.id)}
            >
              {item.label}
            </button>
          ))}
        </nav>
        <div>
      {tab === "llm" ? (
        <>
      <div className="style-block">
        <span>常用模型模板</span>
        <div className="style-row llm-template-row">
          {LLM_TEMPLATES.map((item) => {
            const active =
              settings.llm.base_url.replace(/\/$/, "") === item.base_url && settings.llm.model === item.model;
            return (
              <button
                key={item.id}
                type="button"
                data-testid={`llm-template-${item.id}`}
                className={active ? "style-chip active" : "style-chip"}
                onClick={() => update("llm", { base_url: item.base_url, model: item.model })}
              >
                {item.label}
              </button>
            );
          })}
        </div>
      </div>

      <div className="settings-grid">
        <label className="field">
          <span>LLM 位址</span>
          <input
            data-testid="settings-base-url"
            value={settings.llm.base_url}
            onChange={(event) => update("llm", { base_url: event.target.value })}
          />
        </label>
        <label className="field">
          <span>模型</span>
          <input
            data-testid="settings-model"
            value={settings.llm.model}
            onChange={(event) => update("llm", { model: event.target.value })}
          />
        </label>
        <label className="field">
          <span>API Key</span>
          <input
            data-testid="settings-api-key"
            type="password"
            value={apiKey}
            placeholder={settings.llm.api_key_set ? "已設定，留空表示不更改" : "輸入後端使用的 Key"}
            autoComplete="off"
            onChange={(event) => setApiKey(event.target.value)}
          />
        </label>
        <label className="field">
          <span>導演模式</span>
          <select
            data-testid="settings-director-mode"
            value={settings.llm.director_mode}
            onChange={(event) =>
              update("llm", { director_mode: event.target.value as "rules" | "llm_mcp" })
            }
          >
            <option value="llm_mcp">LLM 使用 MCP 工具剪輯</option>
            <option value="rules">只用規則剪輯</option>
          </select>
        </label>
        <label className="field">
          <span>工具步數上限 {settings.llm.max_tool_steps}</span>
          <input
            data-testid="settings-tool-steps"
            type="range"
            min={1}
            max={16}
            value={settings.llm.max_tool_steps}
            onChange={(event) => update("llm", { max_tool_steps: Number(event.target.value) })}
          />
        </label>
      </div>
      <p className="meta">可用工具：{(settings.tools || []).join("、") || "尚未載入"}</p>
        </>
      ) : null}

      {tab === "analysis" ? (
        <AnalysisModelSettings settings={settings} onChange={(patch) => update("features", patch)} />
      ) : null}

      {tab === "runtime" ? (
        <>
      <h3>運算資源</h3>
      <p className="placeholder" data-testid="settings-resources">
        偵測到 {resources.logical_cpus} 個邏輯核心，目前負載 {resources.cpu_percent}% ，這次會用{" "}
        {resources.worker_threads} 條處理緒。自動模式最多 4 條，避免畫面品質互相搶讀片。
        {resources.gpu_available
          ? resources.gpu_enabled
            ? " GPU 運算已開啟。"
            : " GPU 可用，但目前改用 CPU。"
          : " 目前沒有可用的 GPU。"}
      </p>
      <div className="settings-grid">
        <label className="field">
          <span>CPU 核心數，0 為自動，最多 4 條</span>
          <input
            data-testid="settings-cpu-threads"
            type="number"
            min={0}
            max={64}
            value={resources.cpu_threads}
            onChange={(event) =>
              update("resources", {
                cpu_threads: numberValue(event.target.value, resources.cpu_threads),
              })
            }
          />
        </label>
      </div>
      <div className="toggle-block">
        <label className="toggle">
          <input
            data-testid="settings-enable-gpu"
            type="checkbox"
            checked={resources.enable_gpu}
            onChange={(event) => update("resources", { enable_gpu: event.target.checked })}
          />
          <span>啟用 GPU 運算</span>
        </label>
      </div>
        </>
      ) : null}

      {tab === "output" ? (
        <>
      <h3>影片輸出</h3>
      <p className="meta" data-testid="output-default-note">
        預設是 1280×720、跟隨來源幀率、H.264、AAC、MP4、壓縮率 18。
      </p>
      <div className="settings-grid">
        <label className="field">
          <span>解析度</span>
          <select
            data-testid="param-resolution"
            value={`${settings.render.width}x${settings.render.height}`}
            onChange={(event) => {
              const [width, height] = event.target.value.split("x").map(Number);
              update("render", { width, height });
            }}
          >
            <option value="854x480">854×480</option>
            <option value="1280x720">1280×720</option>
            <option value="1920x1080">1920×1080</option>
          </select>
        </label>
        <label className="field">
          <span>幀率</span>
          <select
            data-testid="param-fps"
            value={settings.render.fps}
            onChange={(event) => update("render", { fps: event.target.value })}
          >
            <option value="source">跟隨來源</option>
            <option value="23.976">23.976</option>
            <option value="24">24</option>
            <option value="25">25</option>
            <option value="30">30</option>
            <option value="60">60</option>
          </select>
        </label>
        <label className="field">
          <span>檔案格式</span>
          <select
            data-testid="param-container"
            value={settings.render.container}
            onChange={(event) => update("render", applyContainer(event.target.value, settings.render))}
          >
            <option value="mp4">MP4</option>
            <option value="mkv">MKV</option>
            <option value="webm">WebM</option>
          </select>
        </label>
        <label className="field">
          <span>影像編碼</span>
          <select
            data-testid="param-video-codec"
            value={settings.render.video_codec}
            onChange={(event) => update("render", { video_codec: event.target.value })}
          >
            {(CONTAINER_CODECS[settings.render.container] || CONTAINER_CODECS.mp4).map((codec) => (
              <option key={codec} value={codec}>
                {codec === "libx264" ? "H.264" : codec === "libx265" ? "H.265" : "VP9"}
              </option>
            ))}
          </select>
        </label>
        <label className="field">
          <span>音訊編碼</span>
          <select
            data-testid="param-audio-codec"
            value={settings.render.audio_codec}
            onChange={(event) => update("render", { audio_codec: event.target.value })}
          >
            {(CONTAINER_AUDIO[settings.render.container] || CONTAINER_AUDIO.mp4).map((codec) => (
              <option key={codec} value={codec}>
                {codec === "aac" ? "AAC" : "Opus"}
              </option>
            ))}
          </select>
        </label>
        <label className="field">
          <span>壓縮率 {settings.render.crf}</span>
          <input
            data-testid="param-crf"
            type="range"
            min={0}
            max={settings.render.video_codec === "libvpx-vp9" ? 63 : 51}
            value={settings.render.crf}
            onChange={(event) => update("render", { crf: Number(event.target.value) })}
          />
        </label>
        <label className="field">
          <span>編碼速度</span>
          <select
            data-testid="param-preset"
            value={settings.render.preset}
            onChange={(event) => update("render", { preset: event.target.value })}
          >
            <option value="ultrafast">最快</option>
            <option value="veryfast">很快</option>
            <option value="fast">快</option>
            <option value="medium">標準</option>
            <option value="slow">慢</option>
          </select>
        </label>
      </div>
      <button
        type="button"
        className="secondary"
        data-testid="output-defaults"
        onClick={() => update("render", DEFAULT_OUTPUT)}
      >
        套用輸出預設
      </button>
        </>
      ) : null}

      {tab === "edit" ? (
        <>
      <h3>剪輯參數</h3>
      <p className="meta">工作台會先套用所選風格。秒數只是範圍，實際切點會依該首歌的 BPM 取最接近的整拍。</p>
      <div className="settings-grid">
        <label className="field">
          <span>最短停留（秒）</span>
          <input
            data-testid="param-hold-min"
            type="number"
            step="0.1"
            value={settings.editing.hold_min_sec}
            onChange={(event) =>
              update("editing", { hold_min_sec: numberValue(event.target.value, settings.editing.hold_min_sec) })
            }
          />
        </label>
        <label className="field">
          <span>目標停留（秒）</span>
          <input
            data-testid="param-hold-target"
            type="number"
            step="0.1"
            value={settings.editing.hold_target_sec}
            onChange={(event) =>
              update("editing", {
                hold_target_sec: numberValue(event.target.value, settings.editing.hold_target_sec),
              })
            }
          />
        </label>
        <label className="field">
          <span>最長停留（秒）</span>
          <input
            data-testid="param-hold-max"
            type="number"
            step="0.1"
            value={settings.editing.hold_max_sec}
            onChange={(event) =>
              update("editing", { hold_max_sec: numberValue(event.target.value, settings.editing.hold_max_sec) })
            }
          />
        </label>
        <label className="field">
          <span>片段上限（秒）</span>
          <input
            data-testid="param-max-clip"
            type="number"
            step="0.1"
            value={settings.editing.max_clip_length}
            onChange={(event) =>
              update("editing", {
                max_clip_length: numberValue(event.target.value, settings.editing.max_clip_length),
              })
            }
          />
        </label>
        <label className="field">
          <span>穿插拍數</span>
          <input
            data-testid="param-insert-beats"
            type="number"
            value={settings.editing.insert_beats}
            onChange={(event) =>
              update("editing", { insert_beats: numberValue(event.target.value, settings.editing.insert_beats) })
            }
          />
        </label>
        <label className="field">
          <span>穿插組數</span>
          <input
            type="number"
            value={settings.editing.insert_group}
            onChange={(event) =>
              update("editing", { insert_group: numberValue(event.target.value, settings.editing.insert_group) })
            }
          />
        </label>
        <label className="field">
          <span>穿插模式</span>
          <select
            value={settings.editing.insert_mode}
            onChange={(event) => update("editing", { insert_mode: event.target.value })}
          >
            <option value="chorus">副歌</option>
            <option value="energy">能量</option>
            <option value="rare">少量</option>
          </select>
        </label>
        <label className="field">
          <span>每段拍數，0 為自動</span>
          <input
            data-testid="param-beats"
            type="number"
            value={settings.rhythm.beats_per_cut}
            onChange={(event) =>
              update("rhythm", { beats_per_cut: numberValue(event.target.value, settings.rhythm.beats_per_cut) })
            }
          />
        </label>
        <label className="field">
          <span>疊化秒數</span>
          <input
            data-testid="param-crossfade"
            type="number"
            step="0.1"
            value={settings.render.crossfade_sec}
            onChange={(event) =>
              update("render", { crossfade_sec: numberValue(event.target.value, settings.render.crossfade_sec) })
            }
          />
        </label>
        <label className="field">
          <span>片尾秒數</span>
          <input
            data-testid="param-end-card"
            type="number"
            step="0.5"
            value={settings.render.end_card_sec}
            onChange={(event) =>
              update("render", { end_card_sec: numberValue(event.target.value, settings.render.end_card_sec) })
            }
          />
        </label>
        <label className="field">
          <span>片尾文字</span>
          <input
            value={settings.render.end_card_text}
            onChange={(event) => update("render", { end_card_text: event.target.value })}
          />
        </label>
        <label className="field">
          <span>調整輪數</span>
          <input
            type="number"
            value={settings.refine.max_rounds}
            onChange={(event) =>
              update("refine", { max_rounds: numberValue(event.target.value, settings.refine.max_rounds) })
            }
          />
        </label>
      </div>

      <div className="toggle-block">
        <label className="toggle">
          <input
            type="checkbox"
            checked={settings.oped.enabled}
            onChange={(event) => update("oped", { enabled: event.target.checked })}
          />
          <span>排除片頭片尾</span>
        </label>
        <label className="toggle">
          <input
            type="checkbox"
            checked={settings.refine.enabled}
            onChange={(event) => update("refine", { enabled: event.target.checked })}
          />
          <span>啟用適配調整</span>
        </label>
        <label className="toggle">
          <input
            type="checkbox"
            checked={settings.timeline_qa.enabled}
            onChange={(event) => update("timeline_qa", { enabled: event.target.checked })}
          />
          <span>成片後做色彩與音譜檢查</span>
        </label>
        <label className="toggle">
          <input
            type="checkbox"
            checked={settings.editing.allow_reuse}
            onChange={(event) => update("editing", { allow_reuse: event.target.checked })}
          />
          <span>允許重複使用畫面</span>
        </label>
      </div>
        </>
      ) : null}
      {tab === "storage" ? <StorageSettings /> : null}
      {tab === "updates" ? <UpdateSettings /> : null}
      {tab === "reports" && reports ? <ErrorReportSettings initial={reports} onChange={setReports} /> : null}
        </div>
      </div>

      {tab === "storage" || tab === "updates" || tab === "reports" ? null : (
      <>
      <div className="settings-actions">
        <button type="button" className="secondary" data-testid="settings-test" disabled={busy} onClick={onTest}>
          測試連線
        </button>
        <button type="submit" data-testid="settings-save" disabled={busy}>
          儲存設定
        </button>
      </div>
      <p className="meta" data-testid="settings-status">
        {status}
      </p>
      <button type="button" className="secondary" data-testid="settings-reset" disabled={busy} onClick={onReset}>
        恢復預設
      </button>
      {error ? <p className="error">{error}</p> : null}
      </>
      )}
    </form>
  );
}
