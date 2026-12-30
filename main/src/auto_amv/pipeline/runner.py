from __future__ import annotations

import json
import logging
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from pathlib import Path
from typing import Any, Callable, Optional

from auto_amv.core.batches import BatchLimits, MediaBatchItem, plan_batches
from auto_amv.core.resources import apply_thread_limits, plan_resources
from auto_amv.core.stage_meter import StageMeter
from auto_amv.pipeline import embeddings, inference, render_progress
from auto_amv.pipeline.capabilities import cuda_available
from auto_amv.pipeline.composer import cleanup_render_intermediates, render_edit
from auto_amv.pipeline.director import direct_edit
from auto_amv.pipeline.edit_schema import validate_edit
from auto_amv.pipeline.textcheck import TEXT_CHECK_VERSION
from auto_amv.pipeline.refine import refine_edit
from auto_amv.pipeline.lyrics import parse_lyrics, plain_lyric_alignment_mode
from auto_amv.pipeline.oped import detect_content_windows
from auto_amv.pipeline.overrides import apply_job_overrides, apply_lyric_overrides, load_lyric_overrides
from auto_amv.pipeline.probe import probe_media
from auto_amv.pipeline.rhythm import analyze_rhythm
from auto_amv.pipeline.styles import refine_style_from_song
from auto_amv.pipeline.timeline_qa import inspect_timeline, public_timeline_qa
from auto_amv.pipeline.stems import isolate_vocals
from auto_amv.pipeline.video_analysis import VideoAnalyzer, mark_static as _mark_static_scenes, text_method

logger = logging.getLogger(__name__)
ProgressFn = Callable[[int, str], None]
# Where composing starts in a full run and in a render of a saved edit. Both end at 90.
RENDER_START, RERENDER_START, RENDER_END = 74, 10, 90


def _render_reporter(progress: Optional[ProgressFn], start: int):
    """Map the render's own progress onto the job's percentage."""
    last: list = [None, ""]

    def report(share: float, message: str) -> None:
        percent = min(RENDER_END - 1, start + int((RENDER_END - start) * share))
        stage = message.split(" ")[0].split("（")[0]
        if stage != last[1]:
            last[1] = stage
            logger.info("%s (%s%%)", stage, percent)
        if progress and (percent, message) != last[0]:
            last[0] = (percent, message)
            progress(percent, message)

    return render_progress.tracking(report)


def _load_completed_videos(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    if not isinstance(payload, list):
        return {}
    completed = {}
    for item in payload:
        if isinstance(item, dict) and item.get("id") and item.get("scenes"):
            completed[str(item["id"])] = item
    return completed


def _earlier_notes(work_dir: Path) -> list[str]:
    """Notes survive when a job resumes from finished analysis."""
    if not (work_dir / "rhythm.json").exists():
        return []
    try:
        notes = json.loads((work_dir / "analysis_notes.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    return [n for n in notes if isinstance(n, str)] if isinstance(notes, list) else []


def _save_notes(work_dir: Path, notes: list[str]) -> None:
    path = work_dir / "analysis_notes.json"
    try:
        if notes:
            path.write_text(json.dumps(notes, ensure_ascii=False, indent=2), encoding="utf-8")
        else:
            path.unlink(missing_ok=True)
    except OSError:
        logger.warning("cannot store analysis notes")


class PipelineRunner:
    def __init__(self, config: dict[str, Any]):
        self.config = config

    def run(
        self,
        video_paths: list[Path],
        audio_path: Path,
        work_dir: Path,
        output_path: Path,
        allowed_roots: list[Path],
        progress: Optional[ProgressFn] = None,
        lyrics_path: Optional[Path] = None,
    ) -> dict[str, Any]:
        work_dir.mkdir(parents=True, exist_ok=True)
        notes = _earlier_notes(work_dir)
        cleanup: list[Callable[[], None]] = []
        with inference.collect_notes(notes):
            try:
                return self._run(video_paths, audio_path, work_dir, output_path, allowed_roots, progress,
                                 lyrics_path, notes, cleanup)
            finally:
                for close in cleanup:
                    close()
                _save_notes(work_dir, notes)

    def _run(self, video_paths, audio_path, work_dir, output_path, allowed_roots, progress, lyrics_path,
             notes, cleanup) -> dict[str, Any]:
        def report(percent: int, message: str) -> None:
            logger.info("%s (%s%%)", message, percent)
            if progress:
                progress(percent, message)

        runtime = self.config.get("runtime") or {}
        features = self.config.get("features") or {}
        meter = StageMeter(work_dir / "runtime_profile.json")

        oped_path = work_dir / "oped.json"
        early_windows = None
        if not oped_path.exists() and not (work_dir / "rhythm.json").exists() and len(video_paths) > 1:
            # Opening detection only needs the CPU and can overlap with audio analysis.
            background = ThreadPoolExecutor(1, thread_name_prefix="amv-oped")
            cleanup.append(lambda: background.shutdown(wait=True, cancel_futures=True))
            early_config = dict(self.config)

            def find_windows():
                with meter.measure("oped"):
                    return detect_content_windows(video_paths, early_config)

            early_windows = background.submit(copy_context().run, find_windows)

        analyzer = VideoAnalyzer(self.config, work_dir, meter, describe=bool(features.get("shot_captions", True)))
        cleanup.append(analyzer.close)
        planned: list[dict[str, Any]] = []

        def plan() -> dict[str, Any]:
            return plan_resources(
                cpu_threads=int(runtime.get("cpu_threads") or 0),
                enable_gpu=bool(runtime.get("enable_gpu", True)),
                gpu_available=cuda_available(),
                sample=True,
            )

        if video_paths and not (work_dir / "scenes.json").exists():
            first = Path(video_paths[0])

            def decode_ahead(found) -> None:
                try:
                    if isinstance(found, list) and len(found) == len(video_paths):
                        analyzer.prefetch(first, found[0], early=True)
                except Exception as exc:
                    logger.warning("cannot decode ahead (%s)", type(exc).__name__)

            if early_windows is not None:
                if inference.feature_on(self.config, "transnet"):
                    planned.append(plan())
                context = copy_context()
                early_windows.add_done_callback(
                    lambda f: None if f.cancelled() or f.exception() else context.run(decode_ahead, f.result()))
            elif not (work_dir / "rhythm.json").exists() and inference.feature_on(self.config, "transnet") \
                    and inference.model_expected("transnet", self.config):
                try:
                    # Our own background decoding must not count as load from other programs.
                    planned.append(plan())
                    if oped_path.exists():
                        decode_ahead(json.loads(oped_path.read_text(encoding="utf-8")))
                    else:
                        with meter.measure("oped"):
                            found = detect_content_windows(video_paths, self.config)
                        oped_path.write_text(json.dumps(found, ensure_ascii=False, indent=2), encoding="utf-8")
                        decode_ahead(found)
                except Exception as exc:
                    # Reported later, in the usual order.
                    logger.warning("cannot find content windows early (%s)", type(exc).__name__)

        vocals_path = None
        if runtime.get("enable_demucs") or features.get("demucs"):
            report(4, "分離人聲")
            with meter.measure("demucs"):
                vocals_path = isolate_vocals(
                    audio_path,
                    work_dir,
                    enabled=True,
                    enable_gpu=bool(runtime.get("enable_gpu", True)),
                    config=self.config,
                )

        rhythm_path = work_dir / "rhythm.json"
        if rhythm_path.exists():
            report(8, "沿用已完成的節奏分析")
            rhythm = json.loads(rhythm_path.read_text(encoding="utf-8"))
        else:
            report(8, "分析音樂節奏")
            with meter.measure("rhythm"):
                rhythm = analyze_rhythm(audio_path, self.config, analysis_audio=vocals_path)
        self.config = refine_style_from_song(self.config, rhythm)
        rhythm["edit_pace"] = (self.config.get("rhythm") or {}).get("edit_pace")
        if not rhythm_path.exists():
            rhythm_path.write_text(json.dumps(rhythm, ensure_ascii=False, indent=2), encoding="utf-8")
        lyric_alignment = "timed"

        videos: list[dict[str, Any]] = []
        total = max(len(video_paths), 1)
        use_character = bool(
            runtime.get("enable_character", True)
            or runtime.get("enable_yolo")
            or (self.config.get("editing") or {}).get("style") == "character"
        )
        if early_windows is not None:
            report(10, "偵測片頭片尾")
            windows = early_windows.result()
            oped_path.write_text(json.dumps(windows, ensure_ascii=False, indent=2), encoding="utf-8")
        elif oped_path.exists():
            windows = json.loads(oped_path.read_text(encoding="utf-8"))
        else:
            report(10, "偵測片頭片尾")
            with meter.measure("oped"):
                windows = detect_content_windows(video_paths, self.config)
            oped_path.write_text(json.dumps(windows, ensure_ascii=False, indent=2), encoding="utf-8")
        if not isinstance(windows, list) or len(windows) != len(video_paths):
            report(10, "偵測片頭片尾")
            with meter.measure("oped"):
                windows = detect_content_windows(video_paths, self.config)
            oped_path.write_text(json.dumps(windows, ensure_ascii=False, indent=2), encoding="utf-8")
        resumed = _load_completed_videos(work_dir / "scenes.json")
        probed: list[dict[str, Any]] = []
        batch_items: list[MediaBatchItem] = []
        for index, video_path in enumerate(video_paths):
            info = probe_media(video_path)
            if not info["has_video"]:
                raise ValueError(f"not a video file: {video_path.name}")
            probed.append(info)
            batch_items.append(
                MediaBatchItem(
                    key=str(index),
                    size_bytes=video_path.stat().st_size,
                    duration_sec=float(info.get("duration") or 0.0),
                )
            )
        batches = plan_batches(
            batch_items,
            BatchLimits(
                max_count=int(runtime.get("max_videos_per_batch") or 4),
                max_bytes=int(runtime.get("max_batch_upload_bytes") or 800 * 1024 * 1024),
                max_duration_sec=float(runtime.get("max_batch_duration_sec") or 3000),
            ),
        )
        (work_dir / "batches.json").write_text(
            json.dumps(
                [[item.key for item in batch] for batch in batches],
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        processed = 0
        analyzer.configure(self.config, use_character)
        order = [int(item.key) for batch in batches for item in batch]
        for batch_index, batch in enumerate(batches, start=1):
            report(
                12 + int(38 * processed / total),
                f"分析第 {batch_index}/{len(batches)} 批素材",
            )
            for item in batch:
                index = int(item.key)
                video_path = video_paths[index]
                info = probed[index]
                cached = resumed.get(f"video_{index:02d}")
                if cached and cached.get("scenes"):
                    scenes = cached["scenes"]
                    if any(int(scene.get("text_version") or 0) < TEXT_CHECK_VERSION for scene in scenes):
                        report(12 + int(38 * processed / total), f"重新檢查文字畫面：{video_path.name}")
                        scenes = analyzer.refresh_text(video_path, scenes)
                        cached = {**cached, "scenes": scenes, "text_method": text_method(scenes)}
                    videos.append(cached)
                    processed += 1
                    report(12 + int(38 * processed / total), f"沿用已分析素材：{video_path.name}")
                    continue
                resources = planned[-1] if planned and analyzer.decoding_ahead() else plan()
                planned[:] = [resources]
                runtime["worker_threads"] = int(resources["worker_threads"])
                self.config["runtime"] = runtime
                apply_thread_limits(int(resources["worker_threads"]))
                report(
                    12 + int(38 * processed / total),
                    f"分析影片場景：{video_path.name} · {resources['worker_threads']} 緒",
                )
                window = windows[index]
                quality_percent = 20 + int(38 * processed / total)
                following = next((i for i in order[order.index(index) + 1:] if f"video_{i:02d}" not in resumed),
                                 None)

                def stage(name: str, message: str, base: int = quality_percent, upcoming=following) -> None:
                    report(base if name == "quality" else base + (2 if name == "captions" else 4), message)
                    if name == "quality" and upcoming is not None:
                        analyzer.prefetch(video_paths[upcoming], windows[upcoming])

                def quality_progress(done: int, scene_total: int, name: str = video_path.name, base: int = quality_percent) -> None:
                    span = max(1, int(38 / total))
                    percent = min(base + span - 1, base + int(span * done / max(scene_total, 1)))
                    report(percent, f"評估畫面品質：{name} · {done}/{scene_total}")

                scenes = analyzer.analyze(video_path, window, index, len(video_paths), stage, quality_progress)
                videos.append(
                    {
                        "id": f"video_{index:02d}",
                        "path": str(video_path),
                        "info": info,
                        "content_window": window,
                        "text_method": text_method(scenes),
                        "scenes": scenes,
                    }
                )
                processed += 1
                _save_notes(work_dir, notes)
                (work_dir / "scenes.json").write_text(
                    json.dumps(videos, ensure_ascii=False, indent=2), encoding="utf-8"
                )
            (work_dir / "scenes.json").write_text(
                json.dumps(videos, ensure_ascii=False, indent=2), encoding="utf-8"
            )

        analyzer.close()
        _save_notes(work_dir, notes)

        lyrics = []
        if lyrics_path and lyrics_path.exists():
            report(58, "解析歌詞時間軸")
            suffix = lyrics_path.suffix.lower()
            alignment = None
            if suffix not in {".json", ".lrc"}:
                alignment = {
                    "vocal_activity": rhythm.get("vocal_activity") or [],
                    "energy_curve": rhythm.get("energy_curve") or [],
                    "sections": rhythm.get("sections") or [],
                }
                lyric_alignment = plain_lyric_alignment_mode(float(rhythm["duration"]), alignment)
            lyrics = parse_lyrics(lyrics_path, float(rhythm["duration"]), alignment=alignment)
            rhythm["lyric_alignment"] = lyric_alignment
            (work_dir / "lyrics.json").write_text(
                json.dumps(lyrics, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            (work_dir / "rhythm.json").write_text(
                json.dumps(rhythm, ensure_ascii=False, indent=2), encoding="utf-8"
            )

        project_job = bool((self.config.get("runtime") or {}).get("project_job"))
        if project_job:
            from auto_amv.core.project_io import write_json

            write_json(
                work_dir / "analysis_config.json",
                {
                    key: self.config[key]
                    for key in ("editing", "rhythm", "render", "refine", "oped", "timeline_qa")
                    if key in self.config
                },
            )
        if project_job and self.config["runtime"].get("analysis_only"):
            from auto_amv.pipeline.project_edit import get_cuts

            self._prepare_semantics(work_dir, videos, apply_lyric_overrides(lyrics, load_lyric_overrides(work_dir)),
                                    meter)

            report(60, "素材分析完成")
            get_cuts(work_dir.parent)
            return {
                "rhythm": rhythm,
                "videos": videos,
                "plan": {},
                "lyrics": lyrics,
                "analysis_only": True,
            }

        subtitle_settings = self.config.get("subtitles") or {}
        if subtitle_settings.get("auto_generate"):
            lyrics = self._automatic_lyrics(audio_path, work_dir, float(rhythm["duration"]), lyrics, report)
        lyrics = apply_lyric_overrides(lyrics, load_lyric_overrides(work_dir))

        report(62, "產生對拍剪輯表")
        runtime = dict(self.config.get("runtime") or {})
        runtime["audio_path"] = str(audio_path)
        runtime["work_dir"] = str(work_dir)
        self.config["runtime"] = runtime
        self._prepare_semantics(work_dir, videos, lyrics, meter)
        _save_notes(work_dir, notes)
        self._attach_review(work_dir)
        videos, rhythm = apply_job_overrides(videos, rhythm, work_dir)

        if project_job and runtime.get("continue_project"):
            from auto_amv.pipeline.project_edit import commit_plan, get_cuts, plan_fixed

            directory = work_dir.parent
            cuts = get_cuts(directory)
            existing = None
            if (work_dir / "edit_decision.json").exists():
                existing = json.loads((work_dir / "edit_decision.json").read_text(encoding="utf-8"))
            from auto_amv.pipeline.project_edit import materials_pending

            if existing and existing.get("clips") and not cuts.get("pending") and not materials_pending(directory):
                plan = existing
            else:
                from auto_amv.pipeline.project_edit import EditConflict, record_initial_cuts

                try:
                    plan = plan_fixed(directory, cuts, self.config, mode="cuts")
                    commit_plan(directory, directory.name, cuts, plan)
                except EditConflict:
                    untouched = not existing and all(
                        segment.get("origin") == "auto"
                        and not segment.get("locked")
                        and segment.get("preferred_video_id") is None
                        and not segment.get("note")
                        for segment in cuts["segments"]
                    )
                    if not untouched:
                        raise
                    # Initial automatic cuts may adapt to the available source footage.
                    effective_lyrics = apply_lyric_overrides(
                        lyrics, load_lyric_overrides(work_dir)
                    )
                    plan = direct_edit(
                        videos, rhythm, self.config, lyrics=effective_lyrics, allow_llm=False
                    )
                    record_initial_cuts(work_dir, plan, float(rhythm["duration"]))
                    from auto_amv.pipeline.project_edit import get_cuts as reload_cuts

                    commit_plan(directory, directory.name, reload_cuts(directory), plan)
            return self.render_existing(
                audio_path=audio_path,
                work_dir=work_dir,
                output_path=output_path,
                allowed_roots=allowed_roots,
                progress=progress,
            )

        with meter.measure("director"):
            plan = direct_edit(videos, rhythm, self.config, lyrics=lyrics)
        agent_trace = plan.pop("agent_trace", None)
        if agent_trace:
            (work_dir / "llm_agent.json").write_text(
                json.dumps(agent_trace, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        (work_dir / "edit_decision_rough.json").write_text(
            json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        if project_job:
            from auto_amv.pipeline.project_edit import record_initial_cuts

            record_initial_cuts(work_dir, plan, float(rhythm["duration"]))
        refine_report = None
        if bool((self.config.get("refine") or {}).get("enabled", True)):
            report(66, "計算適配分數並調整")
            try:
                with meter.measure("refine"):
                    refined = refine_edit(
                        plan,
                        videos,
                        rhythm,
                        config=self.config,
                        audio_path=audio_path,
                    )
                plan = refined["plan"]
                refine_report = refined["score"]
                (work_dir / "fit_score.json").write_text(
                    json.dumps(refine_report, ensure_ascii=False, indent=2), encoding="utf-8"
                )
            except Exception as exc:
                logger.warning("refine failed, keep rough cut: %s", exc, extra={"report": True})
        if project_job:
            from auto_amv.pipeline.project_edit import record_initial_cuts

            record_initial_cuts(work_dir, plan, float(rhythm["duration"]))
        (work_dir / "edit_decision.json").write_text(
            json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        if project_job:
            from auto_amv.pipeline.draft_edit import save_resolved

            save_resolved(work_dir.parent, self.config)
            plan = json.loads((work_dir / "edit_decision.json").read_text(encoding="utf-8"))

        report(RENDER_START, "上字幕與片尾並合成成片")
        with meter.measure("render"), _render_reporter(progress, RENDER_START):
            render_edit(
                plan=plan,
                audio_path=audio_path,
                work_dir=work_dir / "render",
                output_path=output_path,
                config=self.config,
                allowed_roots=allowed_roots,
                lyrics=lyrics,
            )
        sidecar = output_path.with_suffix(".ass")
        rendered_ass = work_dir / "render" / "lyrics.ass"
        if rendered_ass.exists():
            sidecar.write_text(rendered_ass.read_text(encoding="utf-8"), encoding="utf-8")
        timeline_qa = None
        if bool((self.config.get("timeline_qa") or {}).get("enabled", True)):
            report(90, "檢查色彩曲線與音譜")
            try:
                with meter.measure("timeline_qa"):
                    timeline_qa = inspect_timeline(
                        output_path,
                        work_dir / "timeline_qa",
                        audio_path=audio_path,
                        plan=plan,
                        rhythm=rhythm,
                        config=self.config,
                    )
            except Exception as exc:
                logger.warning("timeline qa failed: %s", exc, extra={"report": True})
        if output_path.exists():
            removed = cleanup_render_intermediates(work_dir / "render")
            if removed:
                logger.info("removed %s render intermediates", removed)
        report(100, "完成")
        return {
            "rhythm": rhythm,
            "videos": videos,
            "plan": plan,
            "lyrics": lyrics,
            "refine": refine_report,
            "timeline_qa": public_timeline_qa(timeline_qa) if timeline_qa else None,
            "output_path": str(output_path),
            "subtitle_path": str(sidecar) if sidecar.exists() else "",
        }

    def _prepare_semantics(self, work_dir: Path, videos, lyrics, meter: StageMeter) -> None:
        if not lyrics or not embeddings.scene_model(videos) or not inference.feature_on(self.config, "semantic"):
            return
        with meter.measure("lyric_semantics"):
            embeddings.prepare_lyrics(work_dir, videos, lyrics, self.config)

    def render_existing(
        self,
        audio_path: Path,
        work_dir: Path,
        output_path: Path,
        allowed_roots: list[Path],
        progress: Optional[ProgressFn] = None,
    ) -> dict[str, Any]:
        def report(percent: int, message: str) -> None:
            logger.info("%s (%s%%)", message, percent)
            if progress:
                progress(percent, message)

        rhythm_path = work_dir / "rhythm.json"
        scenes_path = work_dir / "scenes.json"
        plan_path = work_dir / "edit_decision.json"
        if not rhythm_path.exists() or not scenes_path.exists() or not plan_path.exists():
            raise RuntimeError("review render is missing analysis cache")
        rhythm = json.loads(rhythm_path.read_text(encoding="utf-8"))
        videos = json.loads(scenes_path.read_text(encoding="utf-8"))
        videos, rhythm = apply_job_overrides(videos, rhythm, work_dir)
        if (self.config.get("runtime") or {}).get("project_job") and (work_dir / "project_materials.json").exists():
            from auto_amv.pipeline.overrides import apply_scene_overrides
            from auto_amv.pipeline.project_edit import applied_materials

            raw_videos = json.loads(scenes_path.read_text(encoding="utf-8"))
            videos = apply_scene_overrides(raw_videos, applied_materials(work_dir.parent))
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
        lyrics_path = work_dir / "lyrics.json"
        lyrics = json.loads(lyrics_path.read_text(encoding="utf-8")) if lyrics_path.exists() else []
        lyrics = apply_lyric_overrides(lyrics if isinstance(lyrics, list) else [], load_lyric_overrides(work_dir))
        try:
            plan = validate_edit(plan, videos, float(rhythm.get("duration") or plan.get("audio_duration") or 0.0))
        except ValueError as exc:
            from auto_amv.pipeline.draft_edit import validation_conflict

            raise validation_conflict(exc, plan) from exc
        # Continuing after analysis has already used the first part of the scale.
        continued = bool((self.config.get("runtime") or {}).get("continue_project"))
        with _render_reporter(progress, RENDER_START if continued else RERENDER_START):
            render_edit(
                plan=plan,
                audio_path=audio_path,
                work_dir=work_dir / "render",
                output_path=output_path,
                config=self.config,
                allowed_roots=allowed_roots,
                lyrics=lyrics,
            )
        sidecar = output_path.with_suffix(".ass")
        rendered_ass = work_dir / "render" / "lyrics.ass"
        if rendered_ass.exists():
            sidecar.write_text(rendered_ass.read_text(encoding="utf-8"), encoding="utf-8")
        timeline_qa = None
        if bool((self.config.get("timeline_qa") or {}).get("enabled", True)):
            report(90, "檢查色彩曲線與音譜")
            try:
                timeline_qa = inspect_timeline(
                    output_path,
                    work_dir / "timeline_qa",
                    audio_path=audio_path,
                    plan=plan,
                    rhythm=rhythm,
                    config=self.config,
                )
            except Exception as exc:
                logger.warning("timeline qa failed: %s", exc, extra={"report": True})
        if output_path.exists():
            removed = cleanup_render_intermediates(work_dir / "render")
            if removed:
                logger.info("removed %s render intermediates", removed)
        report(100, "完成")
        return {
            "rhythm": rhythm,
            "videos": videos,
            "plan": plan,
            "lyrics": lyrics,
            "timeline_qa": public_timeline_qa(timeline_qa) if timeline_qa else None,
            "output_path": str(output_path),
            "subtitle_path": str(sidecar) if sidecar.exists() else "",
        }

    def _automatic_lyrics(
        self,
        audio_path: Path,
        work_dir: Path,
        duration: float,
        lyrics: list[dict[str, Any]],
        report: Callable[[int, str], None],
    ) -> list[dict[str, Any]]:
        from auto_amv.core.cancellation import check_cancelled
        from auto_amv.core.project_io import read_json, write_json

        cache_path = work_dir / "auto_lyrics.json"
        cached = read_json(cache_path)
        if isinstance(cached, dict) and isinstance(cached.get("lyrics"), list):
            return cached["lyrics"] if cached["lyrics"] else lyrics
        overrides = work_dir / "lyric_overrides.json"
        if overrides.exists():
            return lyrics

        settings = self.config.get("subtitles") or {}
        runtime = self.config.get("runtime") or {}
        original = str(runtime.get("audio_original_name") or "")
        title = str(settings.get("title") or "")
        annotation = str(settings.get("annotation") or "none")
        options = {
            "original_filename": original,
            "title": title,
            "artist": str(settings.get("artist") or ""),
            "language": settings.get("language", "auto"),
            "mode": "align" if lyrics else "auto",
            "annotation": annotation if annotation != "none" else "auto",
            "reading_dict": settings.get("reading_dict") or {},
            "enable_gpu": bool(runtime.get("enable_gpu", True)),
        }
        try:
            from auto_amv.api.subtitles import normalize_generated
            from auto_amv.pipeline.auto_lyrics import generate_lyrics

            report(58, "自動產生字幕")
            result = generate_lyrics(
                audio_path,
                work_dir,
                duration,
                self.config,
                existing=lyrics or None,
                options=options,
                progress=lambda percent, message: report(58 + int(max(0, min(100, percent)) * 3 / 100), message),
                cancel=check_cancelled,
            )
            generated = normalize_generated(result.get("lyrics") or [], duration)
            write_json(
                cache_path,
                {
                    "lyrics": generated,
                    "source": result.get("source") or "",
                    "language": result.get("language") or "",
                    "warnings": result.get("warnings") or [],
                    "candidates": result.get("candidates") or [],
                    "title": result.get("title") or "",
                    "artist": result.get("artist") or "",
                },
            )
            if generated:
                write_json(work_dir / "lyrics.json", generated)
                return generated
        except Exception:
            logger.exception("Automatic subtitle generation failed; continuing video editing")
            write_json(
                work_dir / "subtitle_task.json",
                {
                    "status": "failed",
                    "progress": 0,
                    "message": "自動產生字幕失敗，影片剪輯已繼續。可在字幕設定頁重新執行。",
                },
            )
        return lyrics

    def _attach_review(self, work_dir: Path) -> None:
        review_path = work_dir / "review.json"
        if not review_path.exists():
            self.config["review"] = {"clips": [], "locked": []}
            return
        try:
            payload = json.loads(review_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            self.config["review"] = {"clips": [], "locked": []}
            return
        clips = payload.get("clips") if isinstance(payload, dict) else []
        cleaned = [item for item in clips or [] if isinstance(item, dict)]
        self.config["review"] = {
            "clips": [
                {
                    "index": item.get("index"),
                    "marks": item.get("marks") or [],
                    "comment": item.get("comment") or "",
                    "locked": bool(item.get("locked")),
                }
                for item in cleaned
            ],
            "locked": [int(item.get("index") or 0) for item in cleaned if item.get("locked")],
        }
