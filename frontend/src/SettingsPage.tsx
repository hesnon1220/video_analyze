import { FormEvent, useEffect, useState } from "react";
import {
  PlatformSettings,
  fetchSettings,
  resetSettings,
  saveSettings,
  testLlmConnection,
} from "./api";

type Props = {
  onSaved?: (settings: PlatformSettings) => void;
};

function numberValue(value: string, fallback: number): number {
  const parsed = Number(value);
  return Number.isFinite(parsed) ? parsed : fallback;
}

const LLM_TEMPLATES = [
  { id: "grok-4.7", label: "Grok 4.7", base_url: "https://api.x.ai/v1", model: "grok-4.7" },
  { id: "grok-4.6", label: "Grok 4.6", base_url: "https://api.x.ai/v1", model: "grok-4.6" },
  { id: "grok-4.5", label: "Grok 4.5", base_url: "https://api.x.ai/v1", model: "grok-4.5" },
  { id: "gpt-4o-mini", label: "GPT-4o mini", base_url: "https://api.openai.com/v1", model: "gpt-4o-mini" },
  { id: "gpt-4o", label: "GPT-4o", base_url: "https://api.openai.com/v1", model: "gpt-4o" },
];

export default function SettingsPage({ onSaved }: Props) {
  const [settings, setSettings] = useState<PlatformSettings | null>(null);
  const [apiKey, setApiKey] = useState("");
  const [status, setStatus] = useState("讀取設定中…");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    fetchSettings()
      .then((payload) => {
        setSettings(payload);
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
      setSettings(restored);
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

  return (
    <form className="panel settings-panel" onSubmit={onSave} data-testid="settings-page">
      <h2>平台設定</h2>
      <p className="placeholder">LLM Key 只存在後端。畫面只會顯示是否已設定，不會回傳密鑰。</p>
      <p className="placeholder">Grok Key 請貼到 API Key。先選模板帶入位址與模型，再儲存並測試連線。</p>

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

      <p className="meta">可用工具：{(settings.tools || []).join("、") || "尚未載入"}</p>
      <button type="button" className="secondary" data-testid="settings-reset" disabled={busy} onClick={onReset}>
        恢復預設
      </button>
      {error ? <p className="error">{error}</p> : null}
    </form>
  );
}
