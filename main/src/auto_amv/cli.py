from __future__ import annotations

import argparse
import json
from pathlib import Path

from auto_amv.core.logging import setup_logging
from auto_amv.core.settings import get_settings
from auto_amv.pipeline.runner import PipelineRunner
from auto_amv.pipeline.styles import apply_style, normalize_style


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="自動剪歌姬 CLI")
    parser.add_argument("--videos", nargs="+", required=True, help="輸入影片路徑")
    parser.add_argument("--audio", required=True, help="輸入音樂路徑")
    parser.add_argument("--output", required=True, help="輸出影片路徑")
    parser.add_argument("--lyrics", default="", help="歌詞檔路徑")
    parser.add_argument("--style", default="balanced", help="balanced/fast/lyrical/character")
    parser.add_argument("--beats-per-cut", type=int, default=0, help="覆寫每幾拍切一次")
    parser.add_argument("--work-dir", default="", help="工作目錄")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    settings = get_settings()
    setup_logging(settings.logs_dir, settings.log_level)
    video_paths = [Path(item).resolve() for item in args.videos]
    audio_path = Path(args.audio).resolve()
    output_path = Path(args.output).resolve()
    lyrics_path = Path(args.lyrics).resolve() if args.lyrics else None
    work_dir = Path(args.work_dir).resolve() if args.work_dir else output_path.parent / "cli_work"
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
    config = apply_style(settings.pipeline_config(), style, beats)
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
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
