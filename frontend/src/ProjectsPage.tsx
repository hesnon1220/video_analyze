import { FormEvent, useEffect, useMemo, useState } from "react";
import { StyleOption } from "./api";
import {
  PROJECT_STATUS_LABELS,
  Project,
  isActiveJob,
  patchProject,
  projectBase,
  projectRequest,
} from "./projects";

type Props = {
  projects: Project[];
  styles: StyleOption[];
  loading: boolean;
  onRefresh: () => Promise<void>;
  onOpen: (project: Project, created?: boolean) => void;
};

const FILTERS = [
  ["all", "全部"],
  ["draft", "草稿"],
  ["in_progress", "進行中"],
  ["review", "待審核"],
  ["completed", "已完成"],
  ["failed", "失敗"],
  ["archived", "已封存"],
  ["trashed", "回收桶"],
];

export function errorText(err: unknown): string {
  return err instanceof Error ? err.message : String(err || "操作失敗");
}

export function dateText(value?: string): string {
  if (!value) return "";
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? value : date.toLocaleString("zh-TW", { hour12: false });
}

export default function ProjectsPage({ projects, styles, loading, onRefresh, onOpen }: Props) {
  const [query, setQuery] = useState("");
  const [filter, setFilter] = useState("all");
  const [sort, setSort] = useState<"updated_at" | "created_at">("updated_at");
  const [creating, setCreating] = useState(false);
  const [name, setName] = useState("");
  const [mode, setMode] = useState("balanced");
  const [menu, setMenu] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [dialog, setDialog] = useState<{ kind: "rename" | "delete"; project: Project } | null>(null);
  const [rename, setRename] = useState("");

  useEffect(() => {
    if (!menu) return;
    const close = (event: MouseEvent) => {
      if (!(event.target as HTMLElement).closest(".project-menu")) setMenu(null);
    };
    const key = (event: KeyboardEvent) => {
      if (event.key === "Escape") setMenu(null);
    };
    document.addEventListener("mousedown", close);
    window.addEventListener("keydown", key);
    return () => {
      document.removeEventListener("mousedown", close);
      window.removeEventListener("keydown", key);
    };
  }, [menu]);

  const visible = useMemo(() => {
    const text = query.trim().toLowerCase();
    return projects
      .filter((project) => {
        if (filter === "all") return project.status !== "archived" && project.status !== "trashed";
        return project.status === filter;
      })
      .filter((project) => !text || project.name.toLowerCase().includes(text))
      .sort((a, b) => String(b[sort] || "").localeCompare(String(a[sort] || "")));
  }, [projects, query, filter, sort]);

  async function run(action: () => Promise<unknown>) {
    setBusy(true);
    setError("");
    setMenu(null);
    try {
      await action();
      await onRefresh();
      return true;
    } catch (err) {
      setError(errorText(err));
      return false;
    } finally {
      setBusy(false);
    }
  }

  async function create(event: FormEvent) {
    event.preventDefault();
    if (!name.trim()) return;
    setBusy(true);
    setError("");
    try {
      const project = await projectRequest<Project>("/api/projects", "POST", { name: name.trim(), edit_mode: mode });
      setCreating(false);
      setName("");
      await onRefresh();
      onOpen(project, true);
    } catch (err) {
      setError(errorText(err));
    } finally {
      setBusy(false);
    }
  }

  function setStatus(project: Project, status: string) {
    void run(() => projectRequest(`${projectBase(project.id)}/status`, "POST", { status }));
  }

  async function submitDialog(event: FormEvent) {
    event.preventDefault();
    if (!dialog) return;
    const project = dialog.project;
    const ok =
      dialog.kind === "rename"
        ? await run(() => patchProject(project.id, { name: rename.trim() }))
        : await run(() => projectRequest(`${projectBase(project.id)}/permanent`, "DELETE"));
    if (ok) setDialog(null);
  }

  return (
    <section data-testid="projects-page">
      <div className="pm-heading">
        <div>
          <h2 className="page-title">專案管理</h2>
          <p className="placeholder">每個專案保存一部影片的素材、剪輯設定、編輯內容與成片。</p>
        </div>
        <button
          type="button"
          data-testid="project-create"
          onClick={() => {
            setCreating(true);
            setName("");
            setMode("balanced");
          }}
        >
          ＋ 新增專案
        </button>
      </div>

      <div className="pm-filters">
        <div className="pm-tabs" role="tablist" aria-label="專案狀態">
          {FILTERS.map(([id, label]) => (
            <button
              key={id}
              type="button"
              role="tab"
              aria-selected={filter === id}
              className={filter === id ? "active" : ""}
              onClick={() => setFilter(id)}
            >
              {label}
            </button>
          ))}
        </div>
        <div className="pm-search">
          <input aria-label="搜尋專案" placeholder="搜尋專案名稱" value={query} onChange={(event) => setQuery(event.target.value)} />
          <select aria-label="排序" value={sort} onChange={(event) => setSort(event.target.value as "updated_at" | "created_at")}>
            <option value="updated_at">最近修改</option>
            <option value="created_at">建立時間</option>
          </select>
        </div>
      </div>

      {error ? <p className="error">{error}</p> : null}

      {loading && !projects.length ? <p className="placeholder">正在讀取專案…</p> : null}
      {!loading && !visible.length ? (
        <div className="panel pm-empty">
          <div className="pm-empty-icon">📁</div>
          <p>{projects.length ? "沒有符合條件的專案。" : "還沒有專案，新增一個專案開始剪輯。"}</p>
        </div>
      ) : null}

      <div className="pm-grid">
        {visible.map((project) => {
          const active = isActiveJob(project.job);
          const duration = project.job?.result?.duration || project.inputs?.audio?.duration || 0;
          return (
            <article className="pm-card" key={project.id} data-testid="project-card">
              <button
                type="button"
                className="pm-cover"
                onClick={() => onOpen(project)}
                aria-label={`開啟 ${project.name}`}
              >
                {project.cover_url ? <img src={project.cover_url} alt="" loading="lazy" /> : <span>🎬</span>}
                <em className={`pm-badge status-${project.status}`}>{PROJECT_STATUS_LABELS[project.status] || project.status}</em>
              </button>
              <div className="pm-card-body">
                <div className="pm-card-title">
                  <h3 title={project.name}>{project.name}</h3>
                  <div className="project-menu">
                    <button
                      type="button"
                      className="pm-more"
                      aria-label={`${project.name} 的更多操作`}
                      aria-expanded={menu === project.id}
                      onClick={() => setMenu(menu === project.id ? null : project.id)}
                    >
                      ⋯
                    </button>
                    {menu === project.id ? (
                      <div className="pm-menu-list" role="menu">
                        {project.status === "trashed" ? (
                          <>
                            <button type="button" role="menuitem" disabled={busy} onClick={() => setStatus(project, "restore")}>
                              還原專案
                            </button>
                            <button
                              type="button"
                              role="menuitem"
                              className="danger-text"
                              disabled={busy}
                              onClick={() => {
                                setMenu(null);
                                setDialog({ kind: "delete", project });
                              }}
                            >
                              永久刪除
                            </button>
                          </>
                        ) : (
                          <>
                            <button
                              type="button"
                              role="menuitem"
                              disabled={busy || project.status === "archived"}
                              onClick={() => {
                                setMenu(null);
                                setRename(project.name);
                                setDialog({ kind: "rename", project });
                              }}
                            >
                              重新命名
                            </button>
                            <button
                              type="button"
                              role="menuitem"
                              disabled={busy || active}
                              onClick={() => void run(() => projectRequest(`${projectBase(project.id)}/duplicate`, "POST"))}
                            >
                              複製專案
                            </button>
                            {project.status !== "archived" ? (
                              <>
                                <button type="button" role="menuitem" disabled={busy} onClick={() => setStatus(project, "in_progress")}>
                                  標示為進行中
                                </button>
                                <button
                                  type="button"
                                  role="menuitem"
                                  disabled={busy || active || !project.has_film}
                                  onClick={() => setStatus(project, "completed")}
                                >
                                  標示為已完成
                                </button>
                                <button type="button" role="menuitem" disabled={busy || active} onClick={() => setStatus(project, "archived")}>
                                  封存
                                </button>
                              </>
                            ) : (
                              <button type="button" role="menuitem" disabled={busy} onClick={() => setStatus(project, "restore")}>
                                取消封存
                              </button>
                            )}
                            <button
                              type="button"
                              role="menuitem"
                              className="danger-text"
                              disabled={busy || active}
                              onClick={() => void run(() => projectRequest(projectBase(project.id), "DELETE"))}
                            >
                              移到回收桶
                            </button>
                          </>
                        )}
                      </div>
                    ) : null}
                  </div>
                </div>
                <p className="meta">
                  {styles.find((item) => item.id === project.edit_mode)?.label || project.edit_mode}
                  {" · "}
                  {project.inputs?.audio?.original_name || project.inputs?.audio?.name || "尚未選擇音樂"}
                  {duration ? ` · ${Number(duration).toFixed(1)} 秒` : ""}
                </p>
                {active && project.job ? (
                  <div className="meter">
                    <div style={{ width: `${project.job.progress}%` }} />
                  </div>
                ) : null}
                <div className="pm-card-foot">
                  <small>{dateText(project.updated_at)}</small>
                  <button type="button" className="secondary" onClick={() => onOpen(project)}>
                    開啟
                  </button>
                </div>
              </div>
            </article>
          );
        })}
      </div>

      {creating ? (
        <div className="pm-modal-backdrop" onMouseDown={(event) => event.target === event.currentTarget && setCreating(false)}>
          <form className="panel pm-modal" role="dialog" aria-modal="true" aria-label="新增專案" onSubmit={create}>
            <h3>新增專案</h3>
            <label className="pm-field">
              <span>專案名稱</span>
              <input autoFocus required maxLength={80} value={name} onChange={(event) => setName(event.target.value)} placeholder="例如：聖誕剪輯" />
            </label>
            <div className="pm-field">
              <span>剪輯模式</span>
              <div className="style-row">
                {styles.map((item) => (
                  <button
                    key={item.id}
                    type="button"
                    className={item.id === mode ? "style-chip active" : "style-chip"}
                    onClick={() => setMode(item.id)}
                  >
                    {item.label}
                  </button>
                ))}
              </div>
            </div>
            {error ? <p className="error">{error}</p> : null}
            <div className="pm-actions">
              <button type="button" className="secondary" onClick={() => setCreating(false)}>
                取消
              </button>
              <button type="submit" disabled={busy || !name.trim()}>
                建立並進入工作室
              </button>
            </div>
          </form>
        </div>
      ) : null}

      {dialog ? (
        <div className="pm-modal-backdrop">
          <form className="panel pm-modal" role="dialog" aria-modal="true" onSubmit={submitDialog}>
            {dialog.kind === "rename" ? (
              <>
                <h3>重新命名專案</h3>
                <label className="pm-field">
                  <span>專案名稱</span>
                  <input autoFocus required maxLength={80} value={rename} onChange={(event) => setRename(event.target.value)} />
                </label>
              </>
            ) : (
              <>
                <h3>永久刪除「{dialog.project.name}」？</h3>
                <p className="placeholder">這個專案的原始素材、分析結果、編輯內容與成片都會被刪除，無法還原。</p>
              </>
            )}
            {error ? <p className="error">{error}</p> : null}
            <div className="pm-actions">
              <button type="button" className="secondary" onClick={() => setDialog(null)}>
                取消
              </button>
              <button type="submit" disabled={busy || (dialog.kind === "rename" && !rename.trim())}>
                {dialog.kind === "rename" ? "保存名稱" : "永久刪除"}
              </button>
            </div>
          </form>
        </div>
      ) : null}
    </section>
  );
}
