from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Callable, Optional

from auto_amv.pipeline.composer import render_edit
from auto_amv.pipeline.features import score_scenes
from auto_amv.pipeline.lyrics import parse_lyrics
from auto_amv.pipeline.planner import plan_edit
from auto_amv.pipeline.probe import probe_media
from auto_amv.pipeline.rhythm import analyze_rhythm
from auto_amv.pipeline.scene_detector import detect_scenes

logger = logging.getLogger(__name__)
ProgressFn = Callable[[int, str], None]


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
        def report(percent: int, message: str) -> None:
            logger.info("%s (%s%%)", message, percent)
            if progress:
                progress(percent, message)

        work_dir.mkdir(parents=True, exist_ok=True)
        report(5, "分析音樂節奏")
        rhythm = analyze_rhythm(audio_path, self.config)
        (work_dir / "rhythm.json").write_text(
            json.dumps(rhythm, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        videos: list[dict[str, Any]] = []
        total = max(len(video_paths), 1)
        for index, video_path in enumerate(video_paths):
            report(10 + int(40 * index / total), f"分析影片場景：{video_path.name}")
            info = probe_media(video_path)
            if not info["has_video"]:
                raise ValueError(f"not a video file: {video_path.name}")
            scenes = detect_scenes(video_path, self.config)
            report(18 + int(40 * index / total), f"評估畫面品質：{video_path.name}")
            scenes = score_scenes(video_path, scenes)
            videos.append(
                {
                    "id": f"video_{index:02d}",
                    "path": str(video_path),
                    "info": info,
                    "scenes": scenes,
                }
            )
        (work_dir / "scenes.json").write_text(
            json.dumps(videos, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        lyrics = []
        if lyrics_path and lyrics_path.exists():
            report(58, "解析歌詞時間軸")
            lyrics = parse_lyrics(lyrics_path, float(rhythm["duration"]))
            (work_dir / "lyrics.json").write_text(
                json.dumps(lyrics, ensure_ascii=False, indent=2), encoding="utf-8"
            )

        report(60, "產生對拍剪輯表")
        plan = plan_edit(videos, rhythm, self.config)
        (work_dir / "edit_decision.json").write_text(
            json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        report(70, "合成成片")
        render_edit(
            plan=plan,
            audio_path=audio_path,
            work_dir=work_dir / "render",
            output_path=output_path,
            config=self.config,
            allowed_roots=allowed_roots,
            lyrics=lyrics,
        )
        report(100, "完成")
        return {
            "rhythm": rhythm,
            "videos": videos,
            "plan": plan,
            "lyrics": lyrics,
            "output_path": str(output_path),
        }
