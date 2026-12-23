from pathlib import Path

import cv2
import numpy as np

from auto_amv.pipeline.oped import clip_scenes_to_window, detect_content_windows, is_creditless_source


def _write_video(path: Path, frames: list[np.ndarray], fps: int = 8) -> None:
    height, width = frames[0].shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    for frame in frames:
        writer.write(frame)
    writer.release()


def _solid(color: tuple[int, int, int], count: int, size: tuple[int, int] = (90, 160)) -> list[np.ndarray]:
    frame = np.zeros((size[0], size[1], 3), dtype=np.uint8)
    frame[:, :] = color
    return [frame.copy() for _ in range(count)]


def _letterbox_frames(count: int, size: tuple[int, int] = (90, 160)) -> list[np.ndarray]:
    frames = []
    for _ in range(count):
        frame = np.zeros((size[0], size[1], 3), dtype=np.uint8)
        frame[:, :] = (230, 236, 242)
        frame[12:78, 16:144] = (40, 50, 90)
        frames.append(frame)
    return frames


def test_short_videos_are_not_trimmed(tmp_path: Path) -> None:
    video_path = tmp_path / "short.mp4"
    _write_video(video_path, _solid((20, 40, 80), 24))
    windows = detect_content_windows(
        [video_path],
        {"oped": {"enabled": True, "min_duration": 180}},
    )
    assert windows[0]["start"] == 0.0
    assert windows[0]["method"] == "short"


def test_shared_oped_windows_keep_unique_story(tmp_path: Path) -> None:
    fps = 8
    intro = _solid((30, 30, 200), fps * 6)
    outro = _letterbox_frames(fps * 6)
    video_a = tmp_path / "ep_a.mp4"
    video_b = tmp_path / "ep_b.mp4"
    _write_video(video_a, intro + _solid((40, 180, 40), fps * 12) + outro, fps=fps)
    _write_video(video_b, intro + _solid((40, 40, 180), fps * 12) + outro, fps=fps)
    windows = detect_content_windows(
        [video_a, video_b],
        {
            "oped": {
                "enabled": True,
                "min_duration": 10,
                "sample_interval": 1.0,
                "head_scan_sec": 12,
                "tail_scan_sec": 12,
                "similarity": 0.9,
                "min_shared_sec": 4,
                "head_pad_sec": 0.5,
                "recap_pad_sec": 0.0,
                "title_scan_sec": 4,
                "tail_pad_sec": 0.2,
                "pre_ed_pad_sec": 0.0,
                "ending_lookback_sec": 8,
                "fallback_head_sec": 6,
                "fallback_tail_sec": 6,
                "min_content_sec": 8,
            }
        },
    )
    assert windows[0]["start"] >= 5.0
    assert windows[1]["start"] >= 5.0
    assert windows[0]["end"] <= 19.5
    assert windows[1]["end"] <= 19.5
    assert windows[0]["end"] - windows[0]["start"] >= 8.0


def _ending_card_frames(
    count: int,
    color: tuple[int, int, int] = (190, 230, 255),
    size: tuple[int, int] = (90, 160),
) -> list[np.ndarray]:
    frames = []
    for _ in range(count):
        frame = np.zeros((size[0], size[1], 3), dtype=np.uint8)
        frame[:, :] = color
        frame[8:20, 40:120] = (18, 18, 18)
        frames.append(frame)
    return frames


def test_ending_cards_are_trimmed_before_ed(tmp_path: Path) -> None:
    fps = 8
    intro = _solid((30, 30, 200), fps * 6)
    outro = _letterbox_frames(fps * 5)
    video_a = tmp_path / "ep_a.mp4"
    video_b = tmp_path / "ep_b.mp4"
    story_a = _solid((40, 180, 40), fps * 12)
    story_b = _solid((40, 40, 180), fps * 12)
    card_a = _ending_card_frames(fps * 4, (220, 245, 255))
    card_b = _ending_card_frames(fps * 4, (220, 255, 230))
    _write_video(video_a, intro + story_a + card_a + outro, fps=fps)
    _write_video(video_b, intro + story_b + card_b + outro, fps=fps)
    windows = detect_content_windows(
        [video_a, video_b],
        {
            "oped": {
                "enabled": True,
                "min_duration": 10,
                "sample_interval": 1.0,
                "head_scan_sec": 12,
                "tail_scan_sec": 16,
                "similarity": 0.9,
                "min_shared_sec": 4,
                "head_pad_sec": 0.5,
                "recap_pad_sec": 0.0,
                "title_scan_sec": 4,
                "tail_pad_sec": 0.2,
                "pre_ed_pad_sec": 0.0,
                "ending_lookback_sec": 8,
                "fallback_head_sec": 6,
                "fallback_tail_sec": 6,
                "min_content_sec": 8,
            }
        },
    )
    # intro 6s + story 12s = 18s, ending card starts at 18s
    assert windows[0]["end"] <= 18.2
    assert windows[1]["end"] <= 18.2
    assert "ending_card" in windows[0]["method"]


def test_creditless_sources_keep_the_full_window(tmp_path: Path) -> None:
    video_path = tmp_path / "show_ncop.mp4"
    _write_video(video_path, _solid((20, 40, 80), 24))
    assert is_creditless_source(video_path)
    windows = detect_content_windows(
        [video_path],
        {"oped": {"enabled": True, "min_duration": 1}},
    )
    assert windows[0]["method"] == "creditless"
    assert windows[0]["start"] == 0.0
    assert windows[0]["end"] == windows[0]["duration"]


def test_clip_scenes_to_window_drops_oped_shots() -> None:
    scenes = [
        {"id": 0, "start_time": 0.0, "end_time": 10.0, "duration": 10.0},
        {"id": 1, "start_time": 10.0, "end_time": 20.0, "duration": 10.0},
        {"id": 2, "start_time": 20.0, "end_time": 30.0, "duration": 10.0},
    ]
    clipped = clip_scenes_to_window(scenes, 12.0, 24.0)
    assert clipped[0]["start_time"] == 12.0
    assert clipped[-1]["end_time"] == 24.0
    assert all(scene["start_time"] >= 12.0 and scene["end_time"] <= 24.0 for scene in clipped)
