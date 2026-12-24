from pathlib import Path

from auto_amv.core.stage_meter import StageMeter


def test_stage_meter_writes_elapsed_and_memory(tmp_path: Path) -> None:
    meter = StageMeter(tmp_path / "runtime_profile.json")
    with meter.measure("quality"):
        total = sum(range(1000))
    assert total > 0
    payload = (tmp_path / "runtime_profile.json").read_text(encoding="utf-8")
    assert "quality" in payload
    assert meter.stages[0]["ok"] is True
    assert meter.stages[0]["elapsed_sec"] >= 0
    assert meter.stages[0]["peak_rss_mb"] >= 0
