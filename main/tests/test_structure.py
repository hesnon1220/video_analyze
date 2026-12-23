from auto_amv.pipeline.structure import detect_sections, section_at


def _curve(duration: float, points: list[tuple[float, float, float]]) -> tuple[list[dict], list[dict]]:
    energy = []
    vocal = []
    for time, energy_value, vocal_value in points:
        energy.append({"time": time, "value": energy_value})
        vocal.append({"time": time, "value": vocal_value})
    return energy, vocal


def test_heuristic_sections_cover_song() -> None:
    points = []
    for index in range(0, 80):
        time = index * 0.25
        if time < 3:
            points.append((time, 0.2, 0.05))
        elif time < 10:
            points.append((time, 0.45, 0.7))
        elif time < 16:
            points.append((time, 0.9, 0.85))
        else:
            points.append((time, 0.25, 0.08))
    energy, vocal = _curve(20.0, points)
    result = detect_sections(
        {"duration": 20.0, "energy_curve": energy, "vocal_activity": vocal},
        {"runtime": {"enable_songformer": False}},
    )
    sections = result["sections"]
    assert result["structure_source"] == "heuristic"
    assert sections
    assert sections[0]["start"] == 0.0
    assert sections[-1]["end"] == 20.0
    labels = {item["label"] for item in sections}
    assert "intro" in labels or "verse" in labels
    assert section_at(sections, 12.0) is not None
    assert all((item["end"] - item["start"]) >= 2.0 for item in sections)


def test_songformer_flag_falls_back_without_package() -> None:
    result = detect_sections(
        {
            "duration": 8.0,
            "energy_curve": [{"time": float(index), "value": 0.4} for index in range(8)],
            "vocal_activity": [{"time": float(index), "value": 0.4} for index in range(8)],
        },
        {"runtime": {"enable_songformer": True}},
    )
    assert result["structure_source"] == "heuristic"
    assert result["sections"]
