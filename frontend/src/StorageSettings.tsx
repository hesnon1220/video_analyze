import { useEffect, useState } from "react";
import { StorageStatus, StorageTarget, checkStorage, fetchStorage, moveStorage, pickStorage } from "./api";

const gigabytes = (bytes: number) => `${(bytes / 1024 ** 3).toFixed(1)} GB`;

export default function StorageSettings() {
  const [status, setStatus] = useState<StorageStatus | null>(null);
  const [path, setPath] = useState("");
  const [target, setTarget] = useState<StorageTarget | null>(null);
  const [busy, setBusy] = useState(false);
  const [moving, setMoving] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    fetchStorage()
      .then((payload) => {
        setStatus(payload);
        setError(payload.error);
      })
      .catch((err) => setError(err instanceof Error ? err.message : "讀取存放位置失敗"));
  }, []);

  async function run(action: () => Promise<void>) {
    setBusy(true);
    setError("");
    try {
      await action();
    } catch (err) {
      setError(err instanceof Error ? err.message : "無法變更存放位置");
    } finally {
      setBusy(false);
    }
  }

  const review = (value: string) =>
    run(async () => {
      setPath(value);
      setTarget(null);
      const checked = await checkStorage(value);
      if (checked.unchanged) throw new Error("檔案已經存放在這個位置");
      setTarget(checked);
    });

  const browse = () =>
    run(async () => {
      const picked = await pickStorage();
      if (!picked.path) return;
      setPath(picked.path);
      setTarget(null);
      const checked = await checkStorage(picked.path);
      if (checked.unchanged) throw new Error("檔案已經存放在這個位置");
      setTarget(checked);
    });

  const confirm = () =>
    run(async () => {
      if (!target) return;
      await moveStorage(target.path);
      setMoving(true);
    });

  if (!status) return <p className="placeholder">{error || "讀取存放位置中…"}</p>;

  if (moving && target) {
    return (
      <div data-testid="storage-moving">
        <h3>正在搬移檔案</h3>
        <p className="placeholder storage-path">新位置：{target.path}</p>
        <p className="placeholder">
          {status.headless
            ? "搬移完成後，請開啟終端機顯示的新網址。"
            : "檔案較多時需要幾分鐘，完成後視窗會自動重新開啟。期間請勿關閉電腦。"}
        </p>
      </div>
    );
  }

  return (
    <div data-testid="storage-settings">
      <h3>檔案存放位置</h3>
      <p className="placeholder">專案、素材、成片、模型與下載的程式元件都存放在這裡。</p>
      <p className="storage-path" data-testid="storage-current">
        {status.path}
      </p>
      <p className="meta">
        磁碟剩餘 {gigabytes(status.free)}，共 {gigabytes(status.total)}
        {status.is_default ? "（預設位置）" : ""}
      </p>

      {status.can_change ? (
        <>
          <label className="field storage-field">
            <span>新的存放位置</span>
            <input
              data-testid="storage-input"
              value={path}
              placeholder="輸入完整的資料夾路徑"
              disabled={busy}
              onChange={(event) => {
                setPath(event.target.value);
                setTarget(null);
              }}
              onKeyDown={(event) => {
                if (event.key === "Enter") {
                  event.preventDefault();
                  if (path.trim()) review(path);
                }
              }}
            />
          </label>
          <div className="settings-actions storage-actions">
            {status.can_pick ? (
              <button type="button" className="secondary" disabled={busy} onClick={browse}>
                瀏覽…
              </button>
            ) : null}
            <button
              type="button"
              className="secondary"
              data-testid="storage-check"
              disabled={busy || !path.trim()}
              onClick={() => review(path)}
            >
              檢查位置
            </button>
            {!status.is_default ? (
              <button
                type="button"
                className="secondary"
                data-testid="storage-default"
                disabled={busy}
                onClick={() => review(status.default_path)}
              >
                改回預設位置
              </button>
            ) : null}
          </div>

          {target ? (
            <div className="storage-confirm" data-testid="storage-confirm">
              <p className="storage-path">
                所有檔案將搬到 <strong>{target.path}</strong>
              </p>
              <p className="meta">
                該磁碟剩餘 {gigabytes(target.free)}。程式會關閉並在搬移完成後重新啟動，尚未儲存的設定會遺失。
              </p>
              <div className="settings-actions">
                <button type="button" data-testid="storage-move" disabled={busy} onClick={confirm}>
                  搬移並重新啟動
                </button>
                <button type="button" className="secondary" disabled={busy} onClick={() => setTarget(null)}>
                  取消
                </button>
              </div>
            </div>
          ) : null}
        </>
      ) : (
        <p className="meta">請用啟動程式開啟，才能變更存放位置。</p>
      )}
      {error ? (
        <p className="error" role="alert" data-testid="storage-error">
          {error}
        </p>
      ) : null}
    </div>
  );
}
