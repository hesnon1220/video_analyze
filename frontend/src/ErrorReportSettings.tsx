import { useEffect, useState } from "react";
import { ErrorReportStatus, fetchErrorReports, setErrorReports } from "./api";

type Props = { initial: ErrorReportStatus; onChange: (status: ErrorReportStatus) => void };

export default function ErrorReportSettings({ initial, onChange }: Props) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    fetchErrorReports().then(onChange).catch(() => undefined);
  }, [onChange]);

  async function toggle(enabled: boolean) {
    setBusy(true);
    setError("");
    try {
      onChange(await setErrorReports(enabled));
    } catch (err) {
      setError(err instanceof Error ? err.message : "無法變更錯誤回報設定");
    } finally {
      setBusy(false);
    }
  }

  return (
    <div data-testid="error-report-settings">
      <h3>錯誤回報</h3>
      <p className="placeholder storage-path">
        程式發生錯誤時，會自動把錯誤內容傳給維護者（{initial.destination}），協助找出問題。
      </p>
      <div className="toggle-block">
        <label className="toggle">
          <input
            type="checkbox"
            data-testid="error-report-toggle"
            checked={initial.enabled}
            disabled={busy}
            onChange={(event) => toggle(event.target.checked)}
          />
          <span>自動回報錯誤</span>
        </label>
      </div>
      <p className="meta">
        回報內容包含錯誤訊息、發生位置、程式版本、作業系統、顯示卡型號與記憶體用量。金鑰、檔案路徑與檔名會先移除，不會傳送素材、歌詞或專案檔。
      </p>
      {initial.enabled && initial.pending > 0 ? (
        <p className="meta">有 {initial.pending} 筆回報等待傳送，連上網路後會自動送出。</p>
      ) : null}
      {initial.last ? (
        <details className="error-report-last" data-testid="error-report-last">
          <summary>查看最近一筆回報內容</summary>
          <pre>{JSON.stringify(initial.last, null, 2)}</pre>
        </details>
      ) : initial.enabled ? (
        <p className="meta">目前還沒有回報紀錄。</p>
      ) : null}
      {error ? (
        <p className="error" role="alert">
          {error}
        </p>
      ) : null}
    </div>
  );
}
