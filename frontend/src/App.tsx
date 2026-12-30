import { FormEvent, useCallback, useEffect, useRef, useState } from "react";
import { AnalysisNotes } from "./AnalysisNotes";
import ReviewPage from "./ReviewPage";
import SettingsPage from "./SettingsPage";
import ProjectsPage, { errorText } from "./ProjectsPage";
import StudioPage from "./StudioPage";
import MaterialsPage from "./MaterialsPage";
import { ConfirmPage, ExportPage, HistoryPage, ProcessingPage, ProgressPage, ProjectStep } from "./ProjectWorkflow";
import SubtitlePage from "./SubtitlePage";
import { UpdateNotice } from "./UpdateSettings";
import { flushSaves, getSaveStatus, hasSavers, rememberRenderOrigin, subscribeSaveStatus, takeRenderOrigin } from "./workflow";
import "./subtitles.css";
import {
  HealthPayload,
  PlatformSettings,
  StyleOption,
  fetchHealth,
  fetchSession,
  fetchSettings,
  fetchStyles,
  login,
} from "./api";
import {
  PROJECT_STATUS_LABELS,
  Project,
  getProject,
  isActiveJob,
  isReadOnly,
  listProjects,
  patchProject,
  projectBase,
  projectRequest,
} from "./projects";
import "./projects.css";

type GlobalPage = "projects" | "progress" | "history" | "settings";
type Route = {
  page: GlobalPage | ProjectStep;
  projectId?: string;
  video?: string;
  scene?: number;
  tab?: "updates";
};

const PROJECT_STEPS: ProjectStep[] = ["studio", "processing", "materials", "review", "subtitles", "export", "confirm"];

const FALLBACK_STYLES: StyleOption[] = [
  { id: "balanced", label: "均衡", beats_per_cut: 0 },
  { id: "fast", label: "快切", beats_per_cut: 0 },
  { id: "dense", label: "密剪", beats_per_cut: 0 },
  { id: "lyrical", label: "抒情", beats_per_cut: 0 },
  { id: "character", label: "角色向", beats_per_cut: 0 },
];

function parseRoute(hash: string): Route {
  const raw = hash.replace(/^#/, "") || "/projects";
  const [path, query = ""] = raw.split("?");
  const parts = path.split("/").filter(Boolean);
  if (parts[0] === "projects" && parts[1]) {
    const step = PROJECT_STEPS.includes(parts[2] as ProjectStep) ? (parts[2] as ProjectStep) : "studio";
    const params = new URLSearchParams(query);
    const scene = params.get("scene");
    return {
      page: step,
      projectId: parts[1],
      video: params.get("video") || undefined,
      scene: scene != null && scene !== "" ? Number(scene) : undefined,
    };
  }
  if (parts[0] === "settings" && parts[1] === "updates") return { page: "settings", tab: "updates" };
  if (parts[0] === "progress" || parts[0] === "history" || parts[0] === "settings") return { page: parts[0] };
  return { page: "projects" };
}

function routeHash(route: Route): string {
  if (route.projectId) {
    const params = new URLSearchParams();
    if (route.video != null) params.set("video", route.video);
    if (route.scene != null) params.set("scene", String(route.scene));
    const query = params.toString();
    return `#/projects/${route.projectId}/${route.page}${query ? `?${query}` : ""}`;
  }
  return route.tab ? `#/${route.page}/${route.tab}` : `#/${route.page}`;
}

function defaultStep(project: Project): ProjectStep {
  if (isActiveJob(project.job)) return "processing";
  if (project.has_plan) return "review";
  if (project.has_materials) return "materials";
  if (project.job?.status === "failed") return "processing";
  return "studio";
}

const NAV: { id: GlobalPage | ProjectStep; label: string; icon: string; testId: string }[] = [
  { id: "projects", label: "專案管理", icon: "📁", testId: "nav-projects" },
  { id: "progress", label: "工作進度", icon: "⏳", testId: "nav-jobs" },
  { id: "history", label: "工作紀錄", icon: "🕘", testId: "nav-history" },
  { id: "settings", label: "設定", icon: "⚙️", testId: "nav-settings" },
];

const STEP_NAV: { id: ProjectStep; label: string; icon: string; testId: string }[] = [
  { id: "studio", label: "工作室", icon: "🎬", testId: "nav-studio" },
  { id: "processing", label: "自動剪輯", icon: "🔄", testId: "nav-processing" },
  { id: "review", label: "人工審核", icon: "✂️", testId: "nav-review" },
  { id: "materials", label: "素材調整", icon: "🎞️", testId: "nav-materials" },
  { id: "subtitles", label: "字幕設定", icon: "💬", testId: "nav-subtitles" },
  { id: "export", label: "輸出設定", icon: "📤", testId: "nav-export" },
  { id: "confirm", label: "確認輸出", icon: "✅", testId: "nav-confirm" },
];

function stepUnavailable(project: Project, step: ProjectStep): string {
  if (step === "studio") return "";
  if (step === "processing") return project.job ? "" : "尚未開始自動剪輯";
  if (step === "materials") {
    if (isActiveJob(project.job)) return "專案處理中";
    return project.has_materials ? "" : "尚未完成素材分析";
  }
  if (step === "review") {
    if (isActiveJob(project.job)) return "專案處理中";
    return project.has_plan ? "" : "尚未產生剪輯結果";
  }
  if (step === "subtitles") {
    if (isActiveJob(project.job)) return "專案處理中";
    return project.job && (project.has_plan || project.has_materials || project.has_film) ? "" : "尚未完成音樂與素材分析";
  }
  if (step === "confirm") {
    if (isActiveJob(project.job)) return "專案處理中";
    return project.has_film ? "" : "尚未產生可確認的成片";
  }
  if (step === "export") {
    if (isActiveJob(project.job)) return "專案處理中";
    return project.has_plan || project.has_film ? "" : "尚未產生剪輯結果";
  }
  return "";
}

export default function App() {
  const [route, setRoute] = useState<Route>(() => parseRoute(window.location.hash));
  const routeRef = useRef(route);
  const currentHash = useRef(window.location.hash || "#/projects");
  const [projects, setProjects] = useState<Project[]>([]);
  const [project, setProject] = useState<Project | null>(null);
  const projectRef = useRef<Project | null>(null);
  const [loading, setLoading] = useState(true);
  const [styles, setStyles] = useState<StyleOption[]>(FALLBACK_STYLES);
  const [platform, setPlatform] = useState<PlatformSettings | null>(null);
  const [health, setHealth] = useState<HealthPayload | null>(null);
  const [backendState, setBackendState] = useState("檢查中");
  const [authRequired, setAuthRequired] = useState(false);
  const [authenticated, setAuthenticated] = useState(false);
  const [sessionChecked, setSessionChecked] = useState(false);
  const [tokenInput, setTokenInput] = useState("");
  const [error, setError] = useState("");
  const [showStatus, setShowStatus] = useState(false);
  const [lastProject, setLastProject] = useState<string | null>(() => window.sessionStorage.getItem("amv.project"));
  const [sidebarChoice, setSidebarChoice] = useState<string | null>(() => window.localStorage.getItem("amv.sidebar.collapsed"));
  const editing = route.page === "review" || route.page === "materials" || route.page === "subtitles";
  const collapsed = sidebarChoice == null ? editing : sidebarChoice === "1";

  const updateProject = useCallback((next: Project) => {
    if (routeRef.current.projectId === next.id) {
      projectRef.current = next;
      setProject(next);
    }
    setProjects((items) => {
      const exists = items.some((item) => item.id === next.id);
      return exists ? items.map((item) => (item.id === next.id ? next : item)) : [next, ...items];
    });
  }, []);

  const refreshProjects = useCallback(async () => {
    try {
      const list = await listProjects();
      setProjects(list);
    } catch (err) {
      setError(errorText(err));
    } finally {
      setLoading(false);
    }
  }, []);

  const refreshProject = useCallback(async () => {
    const id = routeRef.current.projectId;
    if (!id) return;
    try {
      const next = await getProject(id);
      if (routeRef.current.projectId === id) updateProject(next);
    } catch (err) {
      if (routeRef.current.projectId === id) setError(errorText(err));
    }
  }, [updateProject]);

  function confirmLeave(): boolean {
    const dirty = document.querySelector("[data-review-dirty='1']");
    if (!dirty) return true;
    return window.confirm("還有未保存的修改，確定離開？");
  }

  const navigating = useRef(false);
  const [saveStatus, setSaveStatus] = useState(getSaveStatus());
  useEffect(() => subscribeSaveStatus(() => setSaveStatus(getSaveStatus())), []);

  function navigate(next: Route, replace = false, force = false) {
    const hash = routeHash(next);
    if (hash === currentHash.current) return;
    if (!force && hasSavers()) {
      if (navigating.current) return;
      navigating.current = true;
      const origin = currentHash.current;
      void flushSaves()
        .then(() => {
          if (currentHash.current === origin) commitNavigation(next, replace);
        })
        .catch((err) => setError(`無法離開目前頁面：${errorText(err)}`))
        .finally(() => {
          navigating.current = false;
        });
      return;
    }
    if (!force && !confirmLeave()) return;
    commitNavigation(next, replace);
  }

  function commitNavigation(next: Route, replace = false) {
    const hash = routeHash(next);
    if (replace) window.history.replaceState(null, "", hash);
    else window.history.pushState(null, "", hash);
    currentHash.current = hash;
    routeRef.current = next;
    setRoute(next);
    setError("");
  }

  useEffect(() => {
    const onHash = () => {
      const hash = window.location.hash || "#/projects";
      if (hash === currentHash.current) return;
      const commit = () => {
        currentHash.current = hash;
        const next = parseRoute(hash);
        routeRef.current = next;
        setRoute(next);
        setError("");
      };
      if (hasSavers()) {
        window.history.replaceState(null, "", currentHash.current);
        if (navigating.current) return;
        navigating.current = true;
        const origin = currentHash.current;
        void flushSaves()
          .then(() => {
            if (currentHash.current !== origin) return;
            window.history.pushState(null, "", hash);
            commit();
          })
          .catch((err) => setError(`無法離開目前頁面：${errorText(err)}`))
          .finally(() => {
            navigating.current = false;
          });
        return;
      }
      if (!confirmLeave()) {
        window.history.replaceState(null, "", currentHash.current);
        return;
      }
      commit();
    };
    window.addEventListener("hashchange", onHash);
    window.addEventListener("popstate", onHash);
    return () => {
      window.removeEventListener("hashchange", onHash);
      window.removeEventListener("popstate", onHash);
    };
  }, []);

  useEffect(() => {
    let cancelled = false;
    const check = () =>
      fetchHealth()
        .then((payload) => {
          if (cancelled) return;
          setHealth(payload);
          setBackendState("已就緒");
          setAuthRequired(Boolean(payload.auth_required));
        })
        .catch(() => {
          if (!cancelled) setBackendState("重新連線中");
        });
    void check();
    const timer = window.setInterval(check, 10000);
    fetchSession()
      .then((payload) => {
        if (cancelled) return;
        setAuthRequired(payload.auth_required);
        setAuthenticated(payload.authenticated);
      })
      .catch(() => {
        if (!cancelled) setAuthenticated(false);
      })
      .finally(() => {
        if (!cancelled) setSessionChecked(true);
      });
    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, []);

  useEffect(() => {
    if (!authenticated) return;
    fetchStyles().then(setStyles).catch(() => setStyles(FALLBACK_STYLES));
    fetchSettings().then(setPlatform).catch(() => setPlatform(null));
    void refreshProjects();
  }, [authenticated, refreshProjects]);

  useEffect(() => {
    if (!authenticated) return;
    const id = route.projectId;
    if (!id) {
      projectRef.current = null;
      setProject(null);
      void refreshProjects();
      return;
    }
    setLastProject(id);
    window.sessionStorage.setItem("amv.project", id);
    if (projectRef.current?.id !== id) {
      projectRef.current = null;
      setProject(null);
    }
    void refreshProject();
  }, [authenticated, route.projectId, route.page, refreshProject, refreshProjects]);

  const active = isActiveJob(project?.job);
  useEffect(() => {
    if (!authenticated || !project?.id) return;
    const timer = window.setInterval(() => void refreshProject(), active ? 1500 : 10000);
    return () => window.clearInterval(timer);
  }, [authenticated, project?.id, active, refreshProject]);

  useEffect(() => {
    if (!authenticated || route.projectId) return;
    const anyActive = projects.some((item) => isActiveJob(item.job));
    const timer = window.setInterval(() => void refreshProjects(), anyActive ? 2000 : 10000);
    return () => window.clearInterval(timer);
  }, [authenticated, route.projectId, projects, refreshProjects]);

  const previous = useRef<{ id: string; active: boolean } | null>(null);
  useEffect(() => {
    if (!project) {
      previous.current = null;
      return;
    }
    const nowActive = isActiveJob(project.job);
    const before = previous.current;
    previous.current = { id: project.id, active: nowActive };
    if (before && before.id === project.id && before.active && !nowActive) {
      if (routeRef.current.projectId === project.id && routeRef.current.page === "processing") {
        const origin = takeRenderOrigin(project.id);
        if (project.analysis_only || (project.job?.status as string) === "analyzed") {
          navigate({ page: "materials", projectId: project.id }, true, true);
        } else if (project.job?.status === "succeeded" && project.has_plan && !project.job.error) {
          const target = ["review", "materials", "subtitles", "export"].includes(origin) ? (origin as ProjectStep) : "review";
          navigate({ page: target, projectId: project.id }, true, true);
        }
      }
    }
  }, [project]);

  async function onLogin(event: FormEvent) {
    event.preventDefault();
    setError("");
    try {
      await login(tokenInput);
      setAuthenticated(true);
      setTokenInput("");
    } catch (err) {
      setAuthenticated(false);
      setError(errorText(err));
    }
  }

  function toggleSidebar() {
    const next = collapsed ? "0" : "1";
    window.localStorage.setItem("amv.sidebar.collapsed", next);
    setSidebarChoice(next);
  }

  function openProject(item: Project, step?: ProjectStep) {
    navigate({ page: step || defaultStep(item), projectId: item.id });
  }

  function go(step: ProjectStep) {
    if (route.projectId) navigate({ page: step, projectId: route.projectId });
  }

  async function changeStatus(status: string) {
    if (!project) return;
    try {
      updateProject(await projectRequest<Project>(`${projectBase(project.id)}/status`, "POST", { status }));
    } catch (err) {
      setError(errorText(err));
    }
  }

  const editorTimer = useRef<number | null>(null);
  const editorPending = useRef<{ id: string; state: Record<string, unknown> } | null>(null);
  function saveEditorState(state: Record<string, unknown>) {
    const current = projectRef.current;
    if (!current || isReadOnly(current)) return;
    editorPending.current = { id: current.id, state };
    if (editorTimer.current) window.clearTimeout(editorTimer.current);
    editorTimer.current = window.setTimeout(() => {
      const pending = editorPending.current;
      editorPending.current = null;
      if (!pending) return;
      void patchProject(pending.id, { editor_state: pending.state }).catch(() => undefined);
    }, 800);
  }

  const caps = health?.capabilities || {};
  const resources = health?.resources || {};
  const statusRows = [
    { label: "後端", value: backendState },
    { label: "FFmpeg", value: health ? (health.ffmpeg ? "可用" : "找不到") : "—" },
    { label: "人物偵測", value: caps.yolo ? "可用" : "改用畫面中心" },
    { label: "人聲分離", value: caps.demucs ? "可用" : "改用語音頻帶" },
    { label: "GPU", value: resources.gpu_enabled ? "運算開啟" : caps.cuda ? "可用未開" : "無 CUDA" },
    { label: "處理緒", value: resources.worker_threads ? `${resources.worker_threads} 緒` : "自動" },
    { label: "鏡頭切割", value: caps.transnet ? "使用 TransNetV2" : "直方圖加幀差" },
    { label: "拍點偵測", value: caps.beat_this ? "使用 Beat This!" : "librosa" },
    ...(caps.text_detect === undefined
      ? []
      : [{ label: "文字偵測", value: caps.text_detect ? "使用 PP-OCRv6" : "規則判斷" }]),
    ...(caps.semantic === undefined
      ? []
      : [{ label: "語意分析", value: caps.semantic ? "使用 SigLIP 2" : "規則判斷" }]),
    { label: "段落", value: caps.songformer ? "SongFormer" : "能量與人聲曲線" },
  ];

  const sidebarProject = project || projects.find((item) => item.id === lastProject && item.status !== "trashed") || null;
  const activeCount = projects.filter((item) => isActiveJob(item.job)).length;

  function renderContent() {
    if (!sessionChecked) return <p className="placeholder">正在連線…</p>;
    if (!authenticated) {
      return (
        <form className="panel login-panel" onSubmit={onLogin}>
          <h2>{authRequired ? "需要存取權杖" : "登入"}</h2>
          <p className="placeholder">請輸入部署時設定的存取權杖。</p>
          <label className="slider">
            <span>存取權杖</span>
            <input type="password" value={tokenInput} onChange={(event) => setTokenInput(event.target.value)} autoComplete="current-password" />
          </label>
          <button type="submit" disabled={!tokenInput.trim()}>
            進入專案管理
          </button>
        </form>
      );
    }
    if (route.page === "projects") {
      return (
        <ProjectsPage
          projects={projects}
          styles={styles}
          loading={loading}
          onRefresh={refreshProjects}
          onOpen={(item, created) => openProject(item, created ? "studio" : undefined)}
        />
      );
    }
    if (route.page === "progress") {
      return <ProgressPage projects={projects} onOpen={openProject} onRefresh={refreshProjects} />;
    }
    if (route.page === "history") return <HistoryPage projects={projects} onOpen={openProject} />;
    if (route.page === "settings") return (
      <SettingsPage
        key={route.tab || ""}
        onSaved={(saved) => {
          setPlatform(saved);
          // The analysis models in use depend on these settings.
          fetchHealth().then(setHealth).catch(() => undefined);
        }}
        initialTab={route.tab}
      />
    );
    if (!project || project.id !== route.projectId) {
      return (
        <div className="panel">
          <p className="placeholder">{error ? "無法開啟這個專案。" : "正在讀取專案…"}</p>
          <button type="button" className="secondary pm-inline" onClick={() => navigate({ page: "projects" })}>
            返回專案管理
          </button>
        </div>
      );
    }

    const step = route.page as ProjectStep;
    const unavailable = stepUnavailable(project, step);
    const readOnly = isReadOnly(project);
    return (
      <>
        <div className="project-header">
          <button type="button" className="project-back" onClick={() => navigate({ page: "projects" })} title="返回專案管理">
            ← 專案
          </button>
          <strong className="project-title" title={project.name}>
            {project.name}
          </strong>
          <span className={`pm-badge static status-${project.status}`}>{PROJECT_STATUS_LABELS[project.status] || project.status}</span>
          <nav className="project-steps" aria-label="專案流程">
            {STEP_NAV.map((item, index) => {
              const reason = stepUnavailable(project, item.id);
              return (
                <button
                  key={item.id}
                  type="button"
                  className={step === item.id ? "active" : ""}
                  disabled={Boolean(reason)}
                  title={reason || item.label}
                  aria-current={step === item.id ? "step" : undefined}
                  onClick={() => go(item.id)}
                >
                  {index + 1}. {item.label}
                  {step === item.id && ["review", "materials", "subtitles", "export"].includes(item.id) ? (
                    <small>{saveStatus || "已保存"}</small>
                  ) : null}
                </button>
              );
            })}
          </nav>
          {project.render_pending && !isActiveJob(project.job) ? <span className="workflow-pending">有修改尚未渲染</span> : null}
        </div>
        {readOnly ? (
          <div className="project-notice">
            <span>{project.status === "archived" ? "這個專案已封存，目前只能檢視。" : "這個專案在回收桶中，目前只能檢視。"}</span>
            <button type="button" className="secondary" onClick={() => void changeStatus("restore")}>
              {project.status === "archived" ? "取消封存" : "還原專案"}
            </button>
          </div>
        ) : null}
        {project.status === "completed" ? (
          <div className="project-notice">
            <span>這個專案已完成。若要繼續修改，請改回進行中。</span>
            <button type="button" className="secondary" onClick={() => void changeStatus("in_progress")}>
              改回進行中
            </button>
          </div>
        ) : null}
        {project.job && !active && ["processing", "review", "materials"].includes(step) ? (
          <AnalysisNotes notes={project.job.result?.analysis_notes} dismissKey={project.job.id} />
        ) : null}

        {unavailable ? (
          <div className="panel">
            <p className="placeholder">{unavailable}</p>
            <button type="button" className="secondary pm-inline" onClick={() => go(defaultStep(project))}>
              前往可用步驟
            </button>
          </div>
        ) : step === "studio" ? (
          <StudioPage
            key={project.id}
            project={project}
            styles={styles}
            health={health}
            platform={platform}
            onChange={updateProject}
            onStarted={(next) => {
              updateProject(next);
              navigate({ page: "processing", projectId: next.id }, false, true);
            }}
          />
        ) : step === "processing" ? (
          <ProcessingPage key={project.id} project={project} onChange={updateProject} onRefresh={refreshProject} go={go} />
        ) : step === "materials" ? (
          <MaterialsPage
            key={`${project.id}:${project.active_job_id}:${route.video || ""}:${route.scene ?? ""}`}
            project={project}
            initialVideo={route.video}
            initialScene={route.scene}
            onOpenReview={() => navigate({ page: "review", projectId: project.id }, false, true)}
            onContinue={(next) => {
              updateProject(next);
              navigate({ page: "processing", projectId: next.id }, false, true);
            }}
          />
        ) : step === "review" && project.job ? (
          <ReviewPage
            key={`${project.id}:${project.active_job_id}:${project.status}`}
            jobs={[project.job]}
            selectedId={project.job.id}
            projectId={project.id}
            readOnly={readOnly || project.status === "completed"}
            onSelect={() => undefined}
            onRenderStart={() => {
              rememberRenderOrigin(project.id, "review");
              void refreshProject();
              navigate({ page: "processing", projectId: project.id }, false, true);
            }}
            onOpenSubtitles={(index) => {
              const params = index != null && index >= 0 ? `?lyric=${index}` : "";
              window.location.hash = `#/projects/${project.id}/subtitles${params}`;
            }}
            onOpenMaterial={(video, scene) => navigate({ page: "materials", projectId: project.id, video, scene })}
            initialEditorState={project.editor_state}
            onEditorStateChange={saveEditorState}
            fps={Number(project.settings?.params?.render?.fps) || 30}
          />
        ) : step === "subtitles" ? (
          <SubtitlePage key={`${project.id}:${project.active_job_id}`} project={project} go={go} onRefresh={refreshProject} />
        ) : step === "confirm" ? (
          <ConfirmPage key={project.id} project={project} onChange={updateProject} onRefresh={refreshProject} go={go} />
        ) : step === "export" ? (
          <ExportPage key={project.id} project={project} onChange={updateProject} onRefresh={refreshProject} go={go} />
        ) : null}
      </>
    );
  }

  return (
    <div className={collapsed ? "shell collapsed" : "shell"}>
      <aside className={collapsed ? "sidebar collapsed app-sidebar" : "sidebar app-sidebar"}>
        <div className="sidebar-brand">
          {collapsed ? (
            <div className="sidebar-logo" title="自動剪歌姬">
              🎵
            </div>
          ) : (
            <>
              <p className="eyebrow">AUTO AMV STUDIO</p>
              <h1>自動剪歌姬</h1>
            </>
          )}
        </div>
        <button
          type="button"
          className="sidebar-edge-toggle"
          data-testid="sidebar-toggle"
          onClick={toggleSidebar}
          aria-label={collapsed ? "展開側欄" : "收起側欄"}
          aria-expanded={!collapsed}
          title={collapsed ? "展開側欄" : "收起側欄"}
        >
          {collapsed ? "▶" : "◀"}
        </button>
        {authenticated ? (
          <div className="sidebar-scroll">
            <nav className="sidebar-nav" aria-label="主要分頁">
              {NAV.map((item) => (
                <button
                  key={item.id}
                  type="button"
                  data-testid={item.testId}
                  className={route.page === item.id ? "active" : ""}
                  title={item.label}
                  aria-label={item.label}
                  onClick={() => navigate({ page: item.id })}
                >
                  <span className="nav-icon" aria-hidden="true">
                    {item.icon}
                  </span>
                  {!collapsed ? <span className="nav-label">{item.label}</span> : null}
                  {item.id === "progress" && activeCount ? <span className="nav-count">{activeCount}</span> : null}
                </button>
              ))}
            </nav>
            {sidebarProject ? (
              <>
                <div className="sidebar-section" title={sidebarProject.name}>
                  {collapsed ? "專案" : sidebarProject.name}
                </div>
                <nav className="sidebar-nav" aria-label="目前專案">
                  {STEP_NAV.filter((item) => item.id !== "processing").map((item) => {
                    const reason = stepUnavailable(sidebarProject, item.id);
                    return (
                      <button
                        key={item.id}
                        type="button"
                        data-testid={item.testId}
                        className={route.projectId === sidebarProject.id && route.page === item.id ? "active" : ""}
                        title={reason ? `${item.label}：${reason}` : item.label}
                        aria-label={item.label}
                        disabled={Boolean(reason)}
                        onClick={() => navigate({ page: item.id, projectId: sidebarProject.id })}
                      >
                        <span className="nav-icon" aria-hidden="true">
                          {item.icon}
                        </span>
                        {!collapsed ? <span className="nav-label">{item.label}</span> : null}
                      </button>
                    );
                  })}
                </nav>
              </>
            ) : null}
          </div>
        ) : null}
        <div className="sidebar-foot">
          {showStatus ? (
            <ul className="status-list sidebar-status-details" data-testid="status-list">
              {statusRows.map((item) => (
                <li key={item.label}>
                  <span>{item.label}</span>
                  <strong>{item.value}</strong>
                </li>
              ))}
            </ul>
          ) : null}
          <button
            type="button"
            className="sidebar-status"
            data-testid="status-summary"
            aria-expanded={showStatus}
            title={`系統狀態：${backendState}`}
            onClick={() => setShowStatus((value) => !value)}
          >
            <span className={backendState === "已就緒" ? "status-dot ok" : "status-dot"} />
            {!collapsed ? <span>{backendState}</span> : null}
          </button>
        </div>
      </aside>
      <main className={route.projectId && editing ? "page page-wide" : "page"}>
        {error ? (
          <div className="error app-error">
            <span>{error}</span>
            <button type="button" className="secondary" onClick={() => setError("")}>
              關閉
            </button>
          </div>
        ) : null}
        {authenticated ? (
          <UpdateNotice hidden={route.page === "settings" && route.tab === "updates"} onOpen={() => navigate({ page: "settings", tab: "updates" })} />
        ) : null}
        {renderContent()}
      </main>
    </div>
  );
}
