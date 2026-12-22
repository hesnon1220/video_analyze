from __future__ import annotations

import argparse
import json
from pathlib import Path

from auto_amv.core.logging import setup_logging
from auto_amv.core.settings import get_settings
from auto_amv.pipeline.runner import PipelineRunner


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="自動剪歌姬 CLI")
    parser.add_argument("--videos", nargs="+", required=True, help="輸入影片路徑")
    parser.add_argument("--audio", required=True, help="輸入音樂路徑")
    parser.add_argument("--output", required=True, help="輸出影片路徑")
    parser.add_argument("--work-dir", default="", help="工作目錄")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    settings = get_settings()
    setup_logging(settings.logs_dir, settings.log_level)
    video_paths = [Path(item).resolve() for item in args.videos]
    audio_path = Path(args.audio).resolve()
    output_path = Path(args.output).resolve()
    work_dir = Path(args.work_dir).resolve() if args.work_dir else output_path.parent / "cli_work"
    for path in [*video_paths, audio_path]:
        if not path.exists():
            raise SystemExit(f"找不到檔案: {path}")

    runner = PipelineRunner(settings.pipeline_config())
    result = runner.run(
        video_paths=video_paths,
        audio_path=audio_path,
        work_dir=work_dir,
        output_path=output_path,
        allowed_roots=[path.parent for path in video_paths] + [work_dir, output_path.parent],
    )
    print(json.dumps({"output": result["output_path"], "bpm": result["rhythm"]["bpm"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
