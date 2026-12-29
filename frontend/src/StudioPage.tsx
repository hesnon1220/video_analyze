import { useEffect, useRef, useState } from "react";
import { WorkflowFooter, registerSaver, rememberRenderOrigin } from "./workflow";
import { HealthPayload, PlatformSettings, StyleOption } from "./api";
import { formatDuration, planBatches } from "./batches";
import { Project, ProjectSettings, isActiveJob, isReadOnly, patchProject, projectBase, projectRequest, uploadProjectInput } from "./projects";
import { errorText } from "./ProjectsPage";

type Props = {
  project: Project;
  styles: StyleOption[];
  health: HealthPayload | null;
  platform: PlatformSettings | null;
  onChange: (project: Project) => void;
  onStarted: (project: Project) => void;
};

function sizeText(bytes = 0): string {
  if (bytes >= 1024 ** 3) return `${(bytes / 1024 ** 3).toFixed(1)} GB`;
  if (bytes >= 1024 ** 2) return `${(bytes / 1024 ** 2).toFixed(1)} MB`;
  return `${Math.max(1, Math.round(bytes / 1024))} KB`;
}

export default function StudioPage({ project, styles, health, platform, onChange, onStarted }: Props) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [upload, setUpload] = useState<{ note: string; percent: number } | null>(null);
  const [local, setLocal] = useState<{ edit_mode: string; settings: ProjectSettings }>({
    edit_mode: project.edit_mode,
    settings: project.settings || {},
  });
  const [saved, setSaved] = useState("已保存");
  const queue = useRef<Promise<unknown>>(Promise.resolve());
  const autoTouched = useRef(false);
  const localRef = useRef(local);
  const projectRef = useRef(project);
  projectRef.current = project;

  const disabled = busy || isActiveJob(project.job) || isReadOnly(project);
  const settings = local.settings;
  const params = settings.params || {};
  const render = params.render || {};
  const maxVideos = health?.limits?.max_videos || 48;
  const maxUploadMb = health?.limits?.max_upload_mb || 2048;

  function save(next: { edit_mode: string; settings: ProjectSettings }) {
    localRef.current = next;
    setLocal(next);
    setSaved("保存中");
    const task = queue.current
      .catch(() => undefined)
      .then(async () => {
        // Subtitle styles belong to the subtitle page; send only the studio's automatic option.
        const nextParams = { ...(next.settings.params || {}) };
        const subtitleOption = nextParams.subtitles;
        delete nextParams.subtitles;
        if (subtitleOption && "auto_generate" in subtitleOption && autoTouched.current) {
          nextParams.subtitles = { auto_generate: Boolean(subtitleOption.auto_generate) };
        }
        const updated = await patchProject(project.id, {
          edit_mode: next.edit_mode,
          settings: { ...next.settings, params: nextParams },
        });
        onChange(updated);
        if (localRef.current === next) setSaved("已保存");
      });
    queue.current = task;
    task.catch((err) => {
      setSaved("保存失敗");
      setError(errorText(err));
    });
  }

  useEffect(() => registerSaver(async () => {
    await queue.current;
  }), []);

  function updateSettings(patch: Partial<ProjectSettings>) {
    const current = localRef.current;
    save({ ...current, settings: { ...current.settings, ...patch } });
  }

  function updateParam(section: string, key: string, value: unknown) {
    const current = localRef.current;
    const currentParams = current.settings.params || {};
    save({
      ...current,
      settings: {
        ...current.settings,
        params: { ...currentParams, [section]: { ...(currentParams[section] || {}), [key]: value } },
      },
    });
  }

  function chooseStyle(item: StyleOption) {
    const current = localRef.current;
    const nextSettings: ProjectSettings = {
      ...current.settings,
      beats_per_cut: item.beats_per_cut,
      use_character: item.id === "character" ? true : current.settings.use_character,
      params: {
        ...(current.settings.params || {}),
        rhythm: { ...(current.settings.params?.rhythm || {}), beats_per_cut: item.beats_per_cut },
      },
    };
    save({ edit_mode: item.id, settings: nextSettings });
  }

  async function uploadFiles(kind: "videos" | "audio" | "lyrics", files: File[]) {
    if (!files.length) return;
    setError("");
    if (kind === "videos" && projectRef.current.inputs.videos.length + files.length > maxVideos) {
      setError(`一個專案最多 ${maxVideos} 部影片`);
      return;
    }
    const tooLarge = files.find((file) => file.size > maxUploadMb * 1024 * 1024);
    if (tooLarge) {
      setError(`${tooLarge.name} 超過單檔上限 ${maxUploadMb} MB`);
      return;
    }
    setBusy(true);
    try {
      await queue.current.catch(() => undefined);
      for (let index = 0; index < files.length; index += 1) {
        const file = files[index];
        const note = `正在上傳 ${file.name}（${index + 1}/${files.length}）`;
        setUpload({ note, percent: 0 });
        const updated = await uploadProjectInput(project.id, kind, file, (percent) => setUpload({ note, percent }));
        projectRef.current = updated;
        onChange(updated);
      }
    } catch (err) {
      setError(errorText(err));
    } finally {
      setUpload(null);
      setBusy(false);
    }
  }

  async function remove(kind: "videos" | "audio" | "lyrics", index = 0) {
    setBusy(true);
    setError("");
    try {
      await queue.current.catch(() => undefined);
      onChange(await projectRequest<Project>(`${projectBase(project.id)}/inputs/${kind}/${index}`, "DELETE"));
    } catch (err) {
      setError(errorText(err));
    } finally {
      setBusy(false);
    }
  }

  async function start(mode: "direct" | "analyze") {
    if (project.active_job_id) {
      const message = "要在這個專案中重新生成嗎？先前的版本會保留在工作紀錄中。";
      if (!window.confirm(message)) return;
    }
    setBusy(true);
    setError("");
    try {
      await queue.current;
      const updated = await projectRequest<Project>(`${projectBase(project.id)}/start`, "POST", { mode });
      rememberRenderOrigin(project.id, "review");
      onStarted(updated);
    } catch (err) {
      setError(errorText(err));
    } finally {
      setBusy(false);
    }
  }

  const videos = project.inputs?.videos || [];
  const audio = project.inputs?.audio;
  const lyrics = project.inputs?.lyrics;
  const ready = videos.length > 0 && Boolean(audio) && !disabled;
  const batches = planBatches(
    videos.map((file) => ({ file: { size: file.bytes || 0 } as File, duration: file.duration || 0 })),
    {
      maxCount: health?.limits?.max_videos_per_batch || 4,
      maxBytes: (health?.limits?.max_batch_upload_mb || 800) * 1024 * 1024,
      maxDurationSec: health?.limits?.max_batch_duration_sec || 3000,
    },
  );
  const width = Number(render.width ?? platform?.render.width ?? 1280);
  const height = Number(render.height ?? platform?.render.height ?? 720);
  const fps = String(render.fps ?? platform?.render.fps ?? "source");

  return (
    <section className="panel studio-project" data-testid="studio-page">
      <div className="pm-heading">
        <div>
          <h2 className="page-title">工作室</h2>
          <p className="placeholder">選擇這個專案要使用的影片、音樂與剪輯模式。檔案上傳後會保存在專案內。</p>
        </div>
        <span className="meta">{saved}</span>
      </div>

      <div className="studio-grid">
        <div className="studio-input">
          <div className="studio-input-head">
            <strong>影片素材</strong>
            <label className={disabled ? "pm-file disabled" : "pm-file"}>
              ＋ 加入影片
              <input
                type="file"
                data-testid="studio-videos"
                accept="video/mp4,video/quicktime,video/x-matroska,video/webm,video/x-msvideo"
                multiple
                disabled={disabled}
                onChange={(event) => {
                  const files = Array.from(event.target.files || []);
                  event.target.value = "";
                  void uploadFiles("videos", files);
                }}
              />
            </label>
          </div>
          <p className="limit-note" data-testid="batch-plan">
            已加入 {videos.length} 部，上限 {maxVideos} 部 · 單檔上限 {maxUploadMb} MB
            {batches.length > 1 ? ` · 將拆成 ${batches.length} 批` : ""}
          </p>
          {batches.length > 1 ? (
            <ol className="batch-list">
              {batches.map((batch, index) => (
                <li key={index}>
                  第 {index + 1} 批 · {batch.length} 部
                </li>
              ))}
            </ol>
          ) : null}
          {videos.length ? (
            <ul className="studio-files">
              {videos.map((file, index) => (
                <li key={`${file.name}-${index}`}>
                  <span title={file.original_name || file.name}>🎬 {file.original_name || file.name}</span>
                  <small>
                    {file.duration ? formatDuration(file.duration) : ""} {file.bytes ? `· ${sizeText(file.bytes)}` : ""}
                  </small>
                  <button type="button" className="secondary" disabled={disabled} onClick={() => void remove("videos", index)}>
                    移除
                  </button>
                </li>
              ))}
            </ul>
          ) : (
            <p className="placeholder">尚未加入影片。</p>
          )}
        </div>

        <div className="studio-side">
          {(["audio", "lyrics"] as const).map((kind) => {
            const file = kind === "audio" ? audio : lyrics;
            return (
              <div className="studio-input" key={kind}>
                <div className="studio-input-head">
                  <strong>{kind === "audio" ? "音樂" : "歌詞（JSON / LRC / TXT）"}</strong>
                  <label className={disabled ? "pm-file disabled" : "pm-file"}>
                    {file ? "更換" : "選擇檔案"}
                    <input
                      type="file"
                      data-testid={`studio-${kind}`}
                      accept={kind === "audio" ? "audio/mpeg,audio/wav,audio/flac,audio/mp4,audio/ogg" : ".json,.lrc,.txt"}
                      disabled={disabled}
                      onChange={(event) => {
                        const files = Array.from(event.target.files || []);
                        event.target.value = "";
                        void uploadFiles(kind, files.slice(0, 1));
                      }}
                    />
                  </label>
                </div>
                {file ? (
                  <ul className="studio-files">
                    <li>
                      <span title={file.original_name || file.name}>
                        {kind === "audio" ? "🎵" : "📝"} {file.original_name || file.name}
                      </span>
                      <small>{file.duration ? formatDuration(file.duration) : ""}</small>
                      <button type="button" className="secondary" disabled={disabled} onClick={() => void remove(kind)}>
                        移除
                      </button>
                    </li>
                  </ul>
                ) : (
                  <p className="placeholder">{kind === "audio" ? "尚未選擇音樂。" : "可先略過。"}</p>
                )}
                {kind === "lyrics" ? (
                  <div style={{ marginTop: 10 }}>
                    <label className="toggle">
                      <input
                        type="checkbox"
                        data-testid="studio-auto-subtitles"
                        disabled={disabled || project.status === "completed"}
                        checked={Boolean(params.subtitles?.auto_generate)}
                        onChange={(event) => {
                          autoTouched.current = true;
                          const enabled = event.target.checked;
                          const current = localRef.current;
                          const currentParams = current.settings.params || {};
                          const currentRender = currentParams.render || {};
                          const mode = currentRender.subtitle_output || (currentRender.burn_subtitles ? "burn" : "none");
                          save({
                            ...current,
                            settings: {
                              ...current.settings,
                              params: {
                                ...currentParams,
                                subtitles: { ...(currentParams.subtitles || {}), auto_generate: enabled },
                                ...(enabled && mode === "none"
                                  ? { render: { ...currentRender, subtitle_output: "burn", burn_subtitles: true } }
                                  : {}),
                              },
                            },
                          });
                        }}
                      />
                      <span>未提供歌詞時自動產生字幕</span>
                    </label>
                    {params.subtitles?.auto_generate ? (
                      <p className="meta">
                        {lyrics
                          ? "將使用你提供的歌詞，並自動分離人聲、對齊時間與標音。"
                          : "將搜尋網路歌詞，再分離人聲、辨識並加上字幕。"}
                      </p>
                    ) : null}
                  </div>
                ) : null}
              </div>
            );
          })}
        </div>
      </div>

      {upload ? (
        <div className="studio-upload">
          <div className="meter">
            <div style={{ width: `${upload.percent}%` }} />
          </div>
          <p className="message">
            {upload.note} · {upload.percent}%
          </p>
        </div>
      ) : null}

      <fieldset className="studio-options" disabled={disabled}>
        <div className="style-block">
          <span>剪輯模式</span>
          <div className="style-row">
            {styles.map((item) => (
              <button
                key={item.id}
                type="button"
                className={item.id === local.edit_mode ? "style-chip active" : "style-chip"}
                onClick={() => chooseStyle(item)}
              >
                {item.label}
              </button>
            ))}
          </div>
        </div>

        <label className="slider">
          <span>
            {(settings.beats_per_cut || 0) > 0 ? `一般停留每 ${settings.beats_per_cut} 拍` : "依歌曲拍點自動決定停留"}
          </span>
          <input
            type="range"
            min={0}
            max={12}
            value={settings.beats_per_cut || 0}
            onChange={(event) => {
              const value = Number(event.target.value);
              const current = localRef.current;
              const next = {
                ...current,
                settings: {
                  ...current.settings,
                  beats_per_cut: value,
                  params: { ...(current.settings.params || {}), rhythm: { ...(current.settings.params?.rhythm || {}), beats_per_cut: value } },
                },
              };
              localRef.current = next;
              setLocal(next);
              setSaved("尚未保存");
            }}
            onPointerUp={() => save(localRef.current)}
            onKeyUp={() => save(localRef.current)}
            onBlur={() => {
              if (saved === "尚未保存") save(localRef.current);
            }}
          />
        </label>

        <div className="studio-toggles">
          <label className="toggle">
            <input
              type="checkbox"
              checked={settings.use_character ?? true}
              onChange={(event) => updateSettings({ use_character: event.target.checked })}
            />
            <span>角色選鏡</span>
          </label>
          <label className="toggle">
            <input
              type="checkbox"
              checked={settings.use_vocals ?? false}
              onChange={(event) => updateSettings({ use_vocals: event.target.checked })}
            />
            <span>嘗試分離人聲</span>
          </label>
          <label className="toggle">
            <input
              type="checkbox"
              checked={Boolean(params.editing?.allow_reuse ?? platform?.editing.allow_reuse)}
              onChange={(event) => updateParam("editing", "allow_reuse", event.target.checked)}
            />
            <span>允許重複使用鏡頭</span>
          </label>
        </div>

        <details className="studio-output" data-testid="studio-params">
          <summary data-testid="studio-output">
            輸出設定 · {width}×{height} · {fps === "source" ? "來源幀率" : `${fps} fps`}
          </summary>
          <div className="studio-output-grid">
            <label className="pm-field">
              <span>解析度</span>
              <select
                value={`${width}x${height}`}
                onChange={(event) => {
                  const [w, h] = event.target.value.split("x").map(Number);
                  const current = localRef.current;
                  save({
                    ...current,
                    settings: {
                      ...current.settings,
                      params: {
                        ...(current.settings.params || {}),
                        render: { ...(current.settings.params?.render || {}), width: w, height: h },
                      },
                    },
                  });
                }}
              >
                {!["1280x720", "1920x1080", "854x480", "720x1280", "1080x1920"].includes(`${width}x${height}`) ? (
                  <option value={`${width}x${height}`}>
                    {width}×{height}
                  </option>
                ) : null}
                <option value="854x480">854×480</option>
                <option value="1280x720">1280×720</option>
                <option value="1920x1080">1920×1080</option>
              </select>
            </label>
            <label className="pm-field">
              <span>幀率</span>
              <select value={fps} onChange={(event) => updateParam("render", "fps", event.target.value)}>
                <option value="source">來源幀率</option>
                {["23.976", "24", "25", "30", "60"].map((item) => (
                  <option key={item} value={item}>
                    {item} fps
                  </option>
                ))}
              </select>
            </label>
            <label className="pm-field">
              <span>疊化時間（秒）</span>
              <input
                type="number"
                min={0}
                max={2}
                step={0.1}
                value={Number(render.crossfade_sec ?? platform?.render.crossfade_sec ?? 0)}
                onChange={(event) => updateParam("render", "crossfade_sec", Number(event.target.value))}
              />
            </label>
            <label className="pm-field">
              <span>片尾文字</span>
              <input
                type="text"
                value={String(render.end_card_text ?? platform?.render.end_card_text ?? "")}
                onChange={(event) => updateParam("render", "end_card_text", event.target.value)}
              />
            </label>
          </div>
        </details>
      </fieldset>

      {error ? <p className="error">{error}</p> : null}
      <WorkflowFooter
        back={
          project.has_plan && !isActiveJob(project.job) ? (
            <button type="button" className="secondary" onClick={() => { window.location.hash = `#/projects/${project.id}/review`; }}>
              繼續人工審核
            </button>
          ) : null
        }
        info={
          isActiveJob(project.job)
            ? "專案正在處理中，完成後才能修改素材。"
            : isReadOnly(project)
              ? "請先還原專案。"
              : !videos.length && !audio
                ? "請加入影片素材與音樂。"
                : !videos.length
                  ? "請加入影片素材。"
                  : !audio
                    ? "請選擇音樂。"
                    : "開始後會自動剪輯，完成後進入人工審核。"
        }
      >
        <button type="button" className="secondary" disabled={!ready} data-testid="studio-analyze" onClick={() => void start("analyze")}>
          先分析素材
        </button>
        <button type="button" className="workflow-primary" disabled={!ready} data-testid="studio-start" onClick={() => void start("direct")}>
          開始自動剪輯
        </button>
      </WorkflowFooter>
    </section>
  );
}
