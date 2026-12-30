import { FeatureMode, FeatureName, PlatformSettings } from "./api";

// autoOnCpu only previews an unsaved GPU change; saved values come from the backend.
const FEATURES: { id: FeatureName; label: string; hint: string; autoOnCpu: boolean }[] = [
  { id: "text_detect", label: "文字偵測 (PP-OCRv6)", hint: "找出畫面上的文字，選鏡時避開。", autoOnCpu: true },
  { id: "beat_this", label: "拍點偵測 (Beat This!)", hint: "找出歌曲的拍點。", autoOnCpu: true },
  { id: "transnet", label: "鏡頭切割 (TransNetV2)", hint: "在 CPU 上較慢。", autoOnCpu: false },
  {
    id: "semantic",
    label: "鏡頭語意分析 (SigLIP 2)",
    hint: "在 CPU 上較慢，第一次使用會下載約 0.8 GB。",
    autoOnCpu: false,
  },
];

type Props = {
  settings: PlatformSettings;
  onChange: (patch: Partial<Record<FeatureName, FeatureMode>>) => void;
};

export default function AnalysisModelSettings({ settings, onChange }: Props) {
  const features = settings.features;
  if (!features) return null;
  const resources = settings.resources;
  const savedGpu = Boolean(resources?.gpu_enabled);
  const gpu = Boolean(resources?.gpu_available && resources?.enable_gpu);
  const device = gpu ? "GPU" : "CPU";

  return (
    <div data-testid="settings-features">
      <h3>分析模型</h3>
      <p className="placeholder">
        自動會依運算裝置決定是否使用模型，目前使用 {device}。變更只套用到之後的分析，已完成的分析不會重算。
      </p>
      <div className="settings-grid feature-grid">
        {FEATURES.filter((item) => item.id in features).map((item) => {
          const mode = features[item.id] || "auto";
          const saved = settings.features_auto?.[item.id];
          const auto = gpu === savedGpu && typeof saved === "boolean" ? saved : gpu || item.autoOnCpu;
          const autoText = auto ? "開啟" : "關閉";
          return (
            <label className="field" key={item.id}>
              <span>{item.label}</span>
              <select
                data-testid={`settings-feature-${item.id}`}
                value={mode}
                onChange={(event) => onChange({ [item.id]: event.target.value as FeatureMode })}
              >
                <option value="auto">自動（目前{autoText}）</option>
                <option value="on">開啟</option>
                <option value="off">關閉</option>
              </select>
              <small className="feature-hint" data-testid={`settings-feature-${item.id}-hint`}>
                自動在 {device} 上為{autoText}。{item.hint}
              </small>
            </label>
          );
        })}
      </div>
    </div>
  );
}
