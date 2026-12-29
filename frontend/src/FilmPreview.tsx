import { useEffect, useRef, useState } from "react";
import { Project, projectBase } from "./projects";
import SubtitleOverlay from "./SubtitleOverlay";
import { projectRequest } from "./projects";
import { SubtitleData, subtitleUrl } from "./subtitles";

export function renderedSubtitleMode(project: Project): string {
  const result = (project.job?.result || {}) as Record<string, any>;
  if (typeof result.subtitle_output === "string") return result.subtitle_output;
  if (typeof result.burn_subtitles === "boolean") return result.burn_subtitles ? "burn" : "none";
  const render = project.settings?.params?.render || {};
  return render.subtitle_output || (render.burn_subtitles ? "burn" : "none");
}

export default function FilmPreview({ project }: { project: Project }) {
  const [data, setData] = useState<SubtitleData | null>(null);
  const [failed, setFailed] = useState(false);
  const media = useRef<HTMLMediaElement | null>(null);
  const mode = renderedSubtitleMode(project);

  useEffect(() => {
    let cancelled = false;
    setFailed(false);
    projectRequest<SubtitleData>(subtitleUrl(project))
      .then((value) => {
        if (!cancelled) setData(value);
      })
      .catch(() => {
        if (!cancelled) setFailed(true);
      });
    return () => {
      cancelled = true;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [project.id, project.active_job_id, project.updated_at]);

  if (!project.has_film) return null;
  if (failed) {
    return <video className="export-video" src={`${projectBase(project.id)}/film?job_id=${encodeURIComponent(project.active_job_id || "")}`} controls />;
  }
  if (!data) return <p className="placeholder">正在讀取成片預覽…</p>;

  const output = String(project.job?.result?.output || "");
  const container = data.film_container || output.split(".").pop() || "mp4";
  const embedded = mode === "embed";
  const src =
    embedded && data.has_clean_video
      ? subtitleUrl(project, "/preview-video")
      : container === "mp4"
        ? `${projectBase(project.id)}/film?job_id=${encodeURIComponent(project.active_job_id || "")}`
        : subtitleUrl(project, "/preview-video", { final: "true" });

  return (
    <div>
      <div className="sub-stage-wrap">
        <div
          className="sub-stage"
          style={{
            aspectRatio: `${data.width} / ${data.height}`,
            width: data.width < data.height ? `min(100%, ${Math.round((65 * data.width) / data.height)}vh)` : "100%",
          }}
        >
          <video
            ref={(element) => {
              media.current = element;
            }}
            src={src}
            controls
            playsInline
            preload="metadata"
            data-testid="film-preview"
          />
          {embedded && data.has_clean_video ? (
            <SubtitleOverlay
              media={media}
              events={data.events}
              lyrics={data.lyrics}
              settings={data.settings}
              width={data.width}
              height={data.height}
            />
          ) : null}
        </div>
      </div>
      {embedded ? <p className="meta">預覽顯示封裝的字幕軌；播放下載的 MKV 時可開啟或關閉字幕。</p> : null}
    </div>
  );
}
