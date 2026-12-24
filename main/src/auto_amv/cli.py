from __future__ import annotations

import argparse
import json
from pathlib import Path

from auto_amv.core.logging import setup_logging
from auto_amv.core.resources import apply_thread_limits
from auto_amv.core.runtime_config import apply_pipeline_overlay, effective_llm, effective_resources, load_overlay
from auto_amv.core.settings import get_settings
from auto_amv.pipeline.runner import PipelineRunner
from auto_amv.pipeline.styles import apply_style, normalize_style


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="自動剪歌姬 CLI")
    parser.add_argument("--videos", nargs="+", required=True, help="輸入影片路徑")
    parser.add_argument("--audio", required=True, help="輸入音樂路徑")
    parser.add_argument("--output", required=True, help="輸出影片路徑")
    parser.add_argument("--lyrics", default="", help="歌詞檔路徑")
    parser.add_argument("--style", default="balanced", help="balanced/fast/dense/lyrical/character")
    parser.add_argument("--beats-per-cut", type=int, default=0, help="覆寫一般停留的拍數；0 表示依歌曲自動決定")
    parser.add_argument("--work-dir", default="", help="工作目錄")
    parser.add_argument("--character", dest="character", action="store_true", default=True)
    parser.add_argument("--no-character", dest="character", action="store_false")
    parser.add_argument("--vocals", action="store_true", help="嘗試分離人聲後再分析節奏")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    settings = get_settings()
    setup_logging(settings.logs_dir, settings.log_level)
    video_paths = [Path(item).resolve() for item in args.videos]
    audio_path = Path(args.audio).resolve()
    output_path = Path(args.output).resolve()
    lyrics_path = Path(args.lyrics).resolve() if args.lyrics else None
    work_dir = (
        Path(args.work_dir).resolve()
        if args.work_dir
        else (settings.output_dir / "cli" / output_path.stem / "work")
    )
    for path in [*video_paths, audio_path]:
        if not path.exists():
            raise SystemExit(f"找不到檔案: {path}")
    if lyrics_path and not lyrics_path.exists():
        raise SystemExit(f"找不到歌詞檔: {lyrics_path}")

    try:
        style = normalize_style(args.style)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    beats = args.beats_per_cut if args.beats_per_cut > 0 else None
    overlay = load_overlay(settings)
    llm = effective_llm(settings, overlay)
    resources = effective_resources(settings, overlay, sample=True)
    apply_thread_limits(int(resources["worker_threads"]))
    config = apply_style(apply_pipeline_overlay(settings.pipeline_config(), overlay), style, beats)
    features = config.get("features") or {}
    config["runtime"] = {
        "models_dir": str(settings.models_dir),
        "enable_yolo": bool(settings.enable_yolo and args.character),
        "enable_demucs": bool(settings.enable_demucs or args.vocals),
        "enable_character": bool(args.character),
        "enable_transnet": bool(features.get("transnet")),
        "enable_beat_this": bool(features.get("beat_this")),
        "enable_songformer": bool(features.get("songformer")),
        "llm_api_key": llm["api_key"],
        "llm_base_url": llm["base_url"],
        "llm_model": llm["model"],
        "llm_director": llm["director_mode"],
        "llm_max_tool_steps": llm["max_tool_steps"],
        "enable_gpu": bool(resources["enable_gpu"]),
        "cpu_threads": int(resources["cpu_threads"]),
        "worker_threads": int(resources["worker_threads"]),
    }
    if not args.character:
        config["editing"]["character_weight"] = 0.0
    runner = PipelineRunner(config)
    allowed_roots = [path.parent for path in video_paths] + [work_dir, output_path.parent]
    if lyrics_path:
        allowed_roots.append(lyrics_path.parent)
    result = runner.run(
        video_paths=video_paths,
        audio_path=audio_path,
        work_dir=work_dir,
        output_path=output_path,
        allowed_roots=allowed_roots,
        lyrics_path=lyrics_path,
    )
    print(
        json.dumps(
            {
                "output": result["output_path"],
                "bpm": result["rhythm"]["bpm"],
                "lyric_count": len(result.get("lyrics") or []),
                "analysis_source": result["rhythm"].get("analysis_source"),
                "lyric_alignment": result["rhythm"].get("lyric_alignment") or "timed",
                "beat_source": result["rhythm"].get("beat_source"),
                "structure_source": result["rhythm"].get("structure_source"),
                "section_count": len(result["rhythm"].get("sections") or []),
                "video_count": len(video_paths),
                "clip_count": result["plan"].get("clip_count"),
                "unique_scenes": len(
                    {
                        (clip.get("video_id"), clip.get("scene_id"))
                        for clip in result["plan"].get("clips") or []
                    }
                ),
                "director_source": result["plan"].get("director_source") or "rules",
                "transitions": sorted(
                    {str(clip.get("transition") or "cut") for clip in result["plan"].get("clips") or []}
                ),
                "flash_count": (result.get("timeline_qa") or {}).get("flash_count"),
                "offbeat_planned": (result.get("timeline_qa") or {}).get("offbeat_planned"),
                "missed_cuts": (result.get("timeline_qa") or {}).get("missed_cuts"),
                "missed_onsets": (result.get("timeline_qa") or {}).get("missed_onsets"),
                "fit_score": (result.get("refine") or {}).get("total"),
                "refine_rounds": (result.get("refine") or {}).get("rounds"),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
