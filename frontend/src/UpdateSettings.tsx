import { useState } from "react";
import { UpdateAction, UpdateMode, UpdateStatus } from "./api";
import { changeUpdateMode, updateAction, useUpdates } from "./updates";

const megabytes = (bytes: number) => (bytes >= 1024 ** 3 ? `${(bytes / 1024 ** 3).toFixed(1)} GB` : `${Math.max(1, Math.round(bytes / 1024 ** 2))} MB`);
const when = (value: string) => new Date(value).toLocaleString("zh-TW", { hour12: false });

const readyText = (status: UpdateStatus) =>
  `新版本 ${status.offer?.version} 已下載完成，${status.applies_on_start ? "下次啟動時會自動套用。" : "重新啟動後即可套用。"}`;

function Restarting({ status }: { status: UpdateStatus }) {
  return (
    <div data-testid="update-restarting">
      <h3>正在重新啟動</h3>
      <p className="placeholder">
        {status.headless ? "重新啟動後，請開啟終端機顯示的新網址。" : "完成後視窗會自動重新開啟，期間請勿關閉電腦。"}
      </p>
    </div>
  );
}

export function UpdateNotice({ onOpen, hidden }: { onOpen: () => void; hidden: boolean }) {
  const status = useUpdates();
  const [later, setLater] = useState("");
  const [error, setError] = useState("");
  if (!status?.supported) return null;
  if (status.restarting) {
    return hidden ? null : (
      <div className="project-notice" role="status">
        <span>{status.headless ? "正在重新啟動，請開啟終端機顯示的新網址。" : "正在重新啟動，完成後視窗會自動重新開啟。"}</span>
      </div>
    );
  }
  if (hidden) return null;

  const act = (action: UpdateAction) => {
    setError("");
    updateAction(action).catch((err) => setError(err instanceof Error ? err.message : "無法處理更新"));
  };
  const { notice, offer } = status;
  if (notice) {
    return (
      <div className="project-notice" role="status" data-testid="update-notice">
        <span>{error || notice.text}</span>
        <span className="update-notice-actions">
          {notice.kind !== "updated" && notice.kind !== "installed" ? (
            <button type="button" className="secondary" onClick={onOpen}>
              查看
            </button>
          ) : null}
          <button type="button" className="secondary" onClick={() => act("dismiss")}>
            知道了
          </button>
        </span>
      </div>
    );
  }
  const key = offer ? `${status.state}:${offer.version}` : "";
  const offered = status.state === "available" && offer && offer.automatic && !offer.skipped && !status.paused;
  if (!offer || later === key || !(status.state === "ready" || offered)) return null;
  return (
    <div className="project-notice" role="status" data-testid="update-notice">
      <span>
        {error ||
          (status.state === "ready"
            ? readyText(status)
            : `有新版本 ${offer.version} 可以更新。`)}
      </span>
      <span className="update-notice-actions">
        {status.state === "ready" ? (
          <button type="button" disabled={status.busy} title={status.busy ? "請等工作完成" : ""} onClick={() => act("apply")}>
            立即重新啟動
          </button>
        ) : (
          <button type="button" onClick={onOpen}>
            查看更新
          </button>
        )}
        <button type="button" className="secondary" onClick={() => setLater(key)}>
          稍後
        </button>
      </span>
    </div>
  );
}

export default function UpdateSettings() {
  const status = useUpdates();
  const [working, setWorking] = useState(false);
  const [error, setError] = useState("");
  const [confirm, setConfirm] = useState<"" | "rollback" | "clean">("");

  if (!status) return <p className="placeholder">讀取更新狀態中…</p>;
  if (status.restarting) return <Restarting status={status} />;

  async function run(request: () => Promise<unknown>) {
    setWorking(true);
    setError("");
    setConfirm("");
    try {
      await request();
    } catch (err) {
      setError(err instanceof Error ? err.message : "無法處理更新");
    } finally {
      setWorking(false);
    }
  }
  const act = (action: UpdateAction) => run(() => updateAction(action));
  const { offer, state } = status;
  const locked = working || status.pending || state === "checking" || state === "downloading";
  const percent = status.total ? Math.min(100, Math.round((status.done / status.total) * 100)) : 0;

  return (
    <div data-testid="update-settings">
      <h3>版本更新</h3>
      <p data-testid="update-current">
        目前版本 <strong>{status.current}</strong>
        {status.launcher ? <span className="meta">　啟動程式 {status.launcher}</span> : null}
      </p>
      {!status.supported ? (
        <p className="meta">這份程式不支援線上更新。請用從發佈頁下載的啟動程式開啟。</p>
      ) : (
        <>
          {status.notice ? (
            <div className="project-notice" role="status" data-testid="update-result">
              <span>{status.notice.text}</span>
              <button type="button" className="secondary" onClick={() => act("dismiss")}>
                知道了
              </button>
            </div>
          ) : null}

          <p className="placeholder" data-testid="update-state">
            {state === "checking" || (status.pending && state !== "ready")
              ? "正在檢查更新…"
              : state === "idle"
                ? status.checked_at && status.mode !== "manual"
                  ? "已是最新版本。"
                  : "按下「檢查更新」查看有沒有新版本。"
                : state === "available"
                  ? `有新版本 ${offer?.version}。`
                  : state === "downloading"
                    ? `正在下載 ${offer?.version}，期間可以繼續使用。`
                    : state === "ready"
                      ? readyText(status)
                      : "這次沒有完成更新檢查。"}
          </p>
          {status.checked_at ? <p className="meta">上次檢查：{when(status.checked_at)}</p> : null}

          {state === "downloading" ? (
            <div className="update-progress" data-testid="update-progress">
              <progress max={100} value={percent} />
              <span className="meta">
                {status.step} {status.total ? `${percent}%（共 ${megabytes(status.total)}）` : ""}
              </span>
            </div>
          ) : null}

          {offer && (state === "available" || state === "ready" || state === "error") ? (
            <div className="storage-confirm" data-testid="update-offer">
              <p>
                <strong>{offer.version}</strong>
                {offer.size ? <span className="meta">　下載量約 {megabytes(offer.size)}</span> : null}
              </p>
              {offer.notes ? <p className="update-notes">{offer.notes}</p> : null}
              {offer.skipped ? <p className="meta">這個版本上次更新失敗，不會自動安裝。</p> : null}
              {!offer.automatic && state === "available" ? <p className="meta">這是同一大版本內的更新，需要手動安裝。</p> : null}
              {state === "ready" && status.busy ? <p className="meta">還有工作正在進行，完成後才能重新啟動。</p> : null}
              <div className="settings-actions storage-actions">
                {state === "ready" ? (
                  <button type="button" data-testid="update-apply" disabled={locked || status.busy} onClick={() => act("apply")}>
                    立即重新啟動
                  </button>
                ) : (
                  <button type="button" data-testid="update-download" disabled={locked} onClick={() => act("download")}>
                    {offer.skipped || state === "error" ? "重試下載" : "下載更新"}
                  </button>
                )}
              </div>
            </div>
          ) : null}

          {state === "error" && status.error ? (
            <p className="error" role="alert" data-testid="update-failure">
              {status.error}
            </p>
          ) : null}

          <div className="settings-actions storage-actions">
            <button type="button" className="secondary" data-testid="update-check" disabled={locked} onClick={() => act("check")}>
              檢查更新
            </button>
          </div>

          <label className="field storage-field">
            <span>更新方式</span>
            <select
              data-testid="update-mode"
              value={status.mode}
              disabled={working}
              onChange={(event) => run(() => changeUpdateMode(event.target.value as UpdateMode))}
            >
              <option value="auto">自動下載，下次啟動時套用</option>
              <option value="notify">有新版本時通知我</option>
              <option value="manual">只在我按下檢查時查看</option>
            </select>
          </label>
          <p className="meta">
            {status.prerelease
              ? "目前使用預覽版，會跟上之後發佈的每個新版本。"
              : "只有新的大版本會自動更新，同一大版本內的更新請手動安裝。"}
            程式開啟時與之後每 6 小時檢查一次。
          </p>

          {status.paused ? (
            <div className="storage-confirm" data-testid="update-paused">
              <p>回復舊版後，已暫停自動更新到 {status.paused_major}.x 版。</p>
              <div className="settings-actions">
                <button type="button" className="secondary" data-testid="update-resume" disabled={locked} onClick={() => act("resume")}>
                  恢復自動更新
                </button>
              </div>
            </div>
          ) : null}

          {status.previous ? (
            <div className="update-previous">
              <h3>上一個版本</h3>
              <p className="placeholder">已保留 {status.previous}，新版有問題時可以回復。</p>
              {confirm ? (
                <div className="storage-confirm" data-testid="update-confirm">
                  <p>
                    {confirm === "clean"
                      ? `刪除 ${status.previous} 與更新前的備份？之後就不能回復。`
                      : status.restores_backup
                        ? `回復到 ${status.previous} 會還原更新前的設定與專案資料，更新後的修改將會遺失。`
                        : `回復到 ${status.previous}？專案與設定會保留，程式將重新啟動。`}
                  </p>
                  <div className="settings-actions">
                    <button type="button" data-testid="update-confirm-yes" disabled={locked} onClick={() => act(confirm)}>
                      {confirm === "clean" ? "刪除舊版本" : "回復並重新啟動"}
                    </button>
                    <button type="button" className="secondary" onClick={() => setConfirm("")}>
                      取消
                    </button>
                  </div>
                </div>
              ) : (
                <div className="settings-actions storage-actions">
                  <button
                    type="button"
                    className="secondary"
                    data-testid="update-rollback"
                    disabled={locked || status.busy || !status.can_rollback}
                    onClick={() => setConfirm("rollback")}
                  >
                    回復到 {status.previous}
                  </button>
                  <button type="button" className="secondary" data-testid="update-clean" disabled={locked} onClick={() => setConfirm("clean")}>
                    刪除舊版本
                  </button>
                </div>
              )}
            </div>
          ) : null}
        </>
      )}
      {error ? (
        <p className="error" role="alert" data-testid="update-error">
          {error}
        </p>
      ) : null}
    </div>
  );
}
