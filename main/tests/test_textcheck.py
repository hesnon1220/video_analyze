import cv2
import numpy as np

from auto_amv.pipeline import textcheck
from auto_amv.pipeline.captions import describe_scenes
from auto_amv.pipeline.textcheck import frame_has_text, frame_text_score


def _blank(color: tuple[int, int, int] = (40, 80, 120)) -> np.ndarray:
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    frame[:, :] = color
    return frame


def test_furniture_edges_are_not_marked_as_text() -> None:
    frame = _blank((214, 196, 150))
    cv2.rectangle(frame, (40, 180), (250, 330), (70, 90, 140), -1)
    cv2.rectangle(frame, (360, 190), (430, 320), (40, 180, 210), 6)
    cv2.rectangle(frame, (450, 210), (600, 320), (90, 90, 90), 4)
    assert not frame_has_text(frame)


def test_plain_frame_is_not_marked_as_text() -> None:
    frame = _blank()
    cv2.circle(frame, (320, 180), 70, (30, 30, 30), -1)
    assert frame_text_score(frame) < 0.72
    assert not frame_has_text(frame)


def test_dense_price_card_is_marked() -> None:
    frame = _blank((40, 180, 210))
    cv2.rectangle(frame, (210, 140), (560, 280), (245, 245, 245), -1)
    cv2.putText(frame, "300000", (250, 230), cv2.FONT_HERSHEY_SIMPLEX, 1.8, (20, 20, 200), 4)
    assert frame_has_text(frame)


def test_light_shirt_slogan_is_marked() -> None:
    frame = _blank((190, 150, 90))
    cv2.rectangle(frame, (140, 70), (520, 300), (200, 160, 90), -1)
    cv2.putText(frame, "HAPPY", (175, 150), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (70, 70, 230), 4)
    cv2.putText(frame, "FACTORY", (155, 240), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (70, 70, 230), 4)
    assert frame_has_text(frame)


def test_dark_shirt_letter_row_is_marked() -> None:
    frame = _blank((24, 24, 24))
    cv2.rectangle(frame, (160, 140), (470, 280), (16, 16, 16), -1)
    for index, label in enumerate("HAPPY"):
        cv2.putText(
            frame,
            label,
            (190 + index * 42, 210),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (40, 40, 220),
            2,
        )
    assert frame_has_text(frame)


def test_shirt_slogan_is_marked() -> None:
    frame = _blank((30, 30, 30))
    cv2.rectangle(frame, (180, 120), (470, 280), (18, 18, 18), -1)
    cv2.putText(frame, "HAPPY", (200, 180), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (40, 40, 220), 3)
    cv2.putText(frame, "FACTORY", (190, 240), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (40, 40, 220), 3)
    assert frame_has_text(frame)


def test_outlined_subtitle_band_is_marked() -> None:
    frame = _blank((80, 120, 90))
    text = "SUBTITLE LINE"
    cv2.putText(frame, text, (90, 320), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    outline = cv2.dilate((gray >= 210).astype("uint8"), np.ones((3, 3), np.uint8))
    frame[outline.astype(bool) & (gray < 210)] = (0, 0, 0)
    assert frame_has_text(frame)


def test_signboard_with_letter_rows_is_marked() -> None:
    frame = _blank((210, 210, 210))
    cv2.rectangle(frame, (180, 80), (460, 250), (40, 90, 210), -1)
    for index, label in enumerate(("A", "B", "C", "D", "E")):
        cv2.putText(frame, label, (200 + index * 48, 180), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 3)
    assert frame_has_text(frame)


def test_vertical_caption_is_marked() -> None:
    frame = _blank((30, 30, 40))
    for top in (16, 116, 216):
        cv2.rectangle(frame, (548, top), (612, top + 78), (245, 245, 245), -1)
        cv2.rectangle(frame, (556, top + 8), (604, top + 70), (30, 30, 220), 10)
    assert frame_has_text(frame)


def test_form_page_is_marked() -> None:
    frame = _blank((230, 230, 230))
    for row in range(8, 340, 14):
        cv2.line(frame, (30, row), (610, row), (40, 40, 40), 1)
        for col in range(40, 560, 18):
            cv2.rectangle(frame, (col, row - 8), (col + 8, row - 3), (20, 20, 20), -1)
    assert frame_has_text(frame)


def test_black_brush_glyph_is_marked() -> None:
    frame = _blank((245, 245, 245))
    cv2.rectangle(frame, (250, 70), (430, 290), (245, 245, 245), -1)
    cv2.line(frame, (280, 100), (400, 100), (10, 10, 10), 18)
    cv2.line(frame, (340, 100), (340, 250), (10, 10, 10), 18)
    cv2.line(frame, (290, 180), (400, 180), (10, 10, 10), 16)
    cv2.line(frame, (300, 250), (390, 210), (10, 10, 10), 16)
    assert frame_has_text(frame)


def test_outlined_brush_title_is_marked() -> None:
    frame = _blank((200, 60, 40))
    for left in (40, 160, 280, 400):
        cv2.rectangle(frame, (left, 120), (left + 70, 210), (20, 20, 20), -1)
        cv2.rectangle(frame, (left + 10, 132), (left + 58, 198), (250, 250, 250), -1)
    assert frame_has_text(frame)


def test_handwritten_card_is_marked() -> None:
    frame = _blank((245, 245, 245))
    for top in (40, 110, 180, 250):
        cv2.line(frame, (290, top), (330, top + 36), (15, 15, 15), 6)
        cv2.line(frame, (330, top), (300, top + 28), (15, 15, 15), 6)
    assert frame_has_text(frame)


def test_poster_columns_are_marked() -> None:
    frame = _blank((40, 40, 40))
    for left in (80, 220, 360):
        cv2.rectangle(frame, (left, 40), (left + 70, 280), (150, 40, 140), -1)
    assert frame_has_text(frame)


def test_edge_shop_sign_is_marked() -> None:
    frame = _blank((168, 156, 148))
    cv2.rectangle(frame, (0, 20), (110, 170), (40, 210, 230), -1)
    for index, label in enumerate(("S", "A", "L")):
        cv2.putText(frame, label, (8 + index * 32, 110), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (250, 250, 250), 3)
    assert frame_has_text(frame)


def test_clipboard_card_is_marked() -> None:
    frame = _blank((40, 70, 50))
    cv2.rectangle(frame, (286, 90), (354, 200), (20, 20, 20), -1)
    cv2.rectangle(frame, (294, 98), (346, 192), (230, 230, 230), -1)
    for row in range(112, 170, 10):
        cv2.line(frame, (302, row), (338, row), (30, 30, 30), 2)
    cv2.putText(frame, "18", (300, 186), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (20, 20, 200), 2)
    assert frame_has_text(frame)


def test_flyer_sheet_is_marked() -> None:
    frame = _blank((40, 170, 70))
    cv2.rectangle(frame, (40, 30), (300, 330), (245, 245, 245), -1)
    cv2.putText(frame, "8", (70, 180), cv2.FONT_HERSHEY_SIMPLEX, 3.2, (40, 40, 210), 8)
    cv2.putText(frame, "8", (170, 180), cv2.FONT_HERSHEY_SIMPLEX, 3.2, (40, 40, 210), 8)
    assert frame_has_text(frame)


def test_box_labels_are_marked() -> None:
    frame = _blank((150, 140, 120))
    cv2.rectangle(frame, (80, 120), (150, 280), (120, 130, 145), -1)
    for top in (140, 180, 220):
        cv2.rectangle(frame, (98, top), (122, top + 22), (30, 30, 30), 3)
    assert frame_has_text(frame)


def test_yellow_caption_is_marked() -> None:
    frame = _blank((180, 150, 90))
    cv2.rectangle(frame, (220, 16), (420, 52), (40, 220, 230), -1)
    for index, label in enumerate(("A", "B", "C", "D")):
        cv2.putText(frame, label, (236 + index * 42, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (20, 20, 20), 2)
    assert frame_has_text(frame)


def test_white_brush_caption_is_marked() -> None:
    frame = _blank((18, 28, 22))
    for index in range(6):
        cv2.rectangle(frame, (180 + index * 36, 290), (204 + index * 36, 330), (230, 230, 230), 3)
    assert frame_has_text(frame)


def test_red_label_case_is_marked() -> None:
    frame = _blank((30, 30, 40))
    cv2.rectangle(frame, (220, 90), (430, 280), (235, 235, 235), -1)
    cv2.rectangle(frame, (300, 120), (340, 230), (40, 40, 210), -1)
    for top in (136, 164, 192):
        cv2.rectangle(frame, (310, top), (330, top + 16), (20, 20, 20), -1)
    assert frame_has_text(frame)


def test_note_card_is_marked() -> None:
    frame = _blank((40, 70, 90))
    cv2.rectangle(frame, (180, 80), (360, 210), (245, 245, 245), -1)
    for row in range(4):
        for col in range(6):
            cv2.rectangle(
                frame,
                (196 + col * 24, 98 + row * 24),
                (210 + col * 24, 112 + row * 24),
                (40, 40, 40),
                -1,
            )
    assert frame_has_text(frame)


def test_phone_message_is_marked() -> None:
    frame = _blank((236, 236, 236))
    cv2.rectangle(frame, (0, 0), (639, 48), (210, 150, 70), -1)
    for row in range(4):
        for col in range(6):
            cv2.rectangle(
                frame,
                (80 + col * 70, 90 + row * 40),
                (104 + col * 70, 108 + row * 40),
                (150, 150, 150),
                -1,
            )
    assert frame_has_text(frame)


def test_open_poster_is_marked() -> None:
    frame = _blank((200, 190, 160))
    cv2.rectangle(frame, (80, 140), (150, 250), (40, 210, 230), -1)
    for index in range(4):
        cv2.rectangle(frame, (92, 156 + index * 20), (112, 170 + index * 20), (245, 245, 245), -1)
    assert frame_has_text(frame)


def test_yellow_ink_sign_is_marked() -> None:
    frame = _blank((180, 170, 150))
    cv2.rectangle(frame, (80, 70), (150, 180), (40, 210, 230), -1)
    for index in range(4):
        cv2.rectangle(frame, (96, 86 + index * 20), (128, 100 + index * 20), (30, 90, 40), -1)
    assert frame_has_text(frame)


def test_license_plate_is_marked() -> None:
    frame = _blank((28, 36, 32))
    cv2.rectangle(frame, (250, 250), (340, 286), (210, 210, 210), -1)
    for left in (262, 280, 298, 316):
        cv2.rectangle(frame, (left, 258), (left + 10, 278), (20, 20, 20), -1)
    assert frame_has_text(frame)


def test_cropped_license_plate_is_marked() -> None:
    frame = _blank((28, 36, 32))
    cv2.rectangle(frame, (590, 250), (639, 286), (150, 170, 140), -1)
    for left in (596, 612, 626):
        cv2.rectangle(frame, (left, 258), (min(639, left + 10), 278), (20, 30, 20), -1)
    assert frame_has_text(frame)


def test_edge_banner_is_marked() -> None:
    frame = _blank((210, 200, 180))
    cv2.rectangle(frame, (36, 0), (62, 110), (206, 209, 254), -1)
    for top in (12, 36, 60, 84):
        cv2.rectangle(frame, (42, top), (56, top + 16), (255, 255, 255), -1)
    assert frame_has_text(frame)


def test_can_label_is_marked() -> None:
    frame = _blank((40, 180, 230))
    cv2.rectangle(frame, (180, 140), (360, 250), (70, 190, 220), -1)
    cv2.ellipse(frame, (330, 150), (18, 12), 0, 0, 360, (40, 40, 200), -1)
    cv2.putText(frame, "X", (210, 230), cv2.FONT_HERSHEY_SIMPLEX, 3.0, (245, 245, 245), 8)
    assert frame_has_text(frame)


def test_apron_slogan_is_marked() -> None:
    frame = _blank((210, 200, 180))
    cv2.rectangle(frame, (80, 160), (140, 270), (180, 120, 40), -1)
    for row, top in enumerate((180, 220)):
        for col in range(4):
            cv2.rectangle(frame, (90 + col * 12, top), (98 + col * 12, top + 12), (30, 30, 200), -1)
    assert frame_has_text(frame)


def test_wall_letters_are_marked() -> None:
    frame = _blank((236, 236, 236))
    cv2.rectangle(frame, (300, 120), (360, 250), (70, 80, 90), 10)
    cv2.rectangle(frame, (430, 130), (500, 250), (70, 80, 90), 10)
    cv2.rectangle(frame, (470, 175), (500, 205), (236, 236, 236), -1)
    assert frame_has_text(frame)


def test_bright_street_band_is_not_a_caption() -> None:
    frame = _blank((210, 200, 190))
    frame[250:, :] = (20, 20, 20)
    for index in range(6):
        cv2.rectangle(frame, (20 + index * 28, 224), (40 + index * 28, 250), (230, 230, 230), -1)
    assert not frame_has_text(frame)


def test_letterbox_subtitle_is_marked() -> None:
    frame = _blank((0, 0, 0))
    frame[50:310, 40:600] = (70, 70, 70)
    for left in (250, 278, 306, 334):
        cv2.rectangle(frame, (left, 288), (left + 6, 294), (245, 245, 245), -1)
    assert frame_has_text(frame)


def _signboard() -> np.ndarray:
    frame = _blank((210, 210, 210))
    cv2.rectangle(frame, (180, 80), (460, 250), (40, 90, 210), -1)
    for index, label in enumerate(("A", "B", "C", "D", "E")):
        cv2.putText(frame, label, (200 + index * 48, 180), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 3)
    return frame


def _poster_columns_frame() -> np.ndarray:
    frame = _blank((40, 40, 40))
    for left in (80, 220, 360):
        cv2.rectangle(frame, (left, 40), (left + 70, 280), (150, 40, 140), -1)
    return frame


def _fail(*_args, **_kwargs):
    raise AssertionError("later check should have been skipped")


def test_max_score_skips_later_checks(monkeypatch) -> None:
    for name in ("_name_tag_hit", "_subtitle_band", "_color_plates", "_quant_plates"):
        monkeypatch.setattr(textcheck, name, _fail)
    frame = _poster_columns_frame()
    assert frame_text_score(frame) == 0.86
    wide = cv2.resize(frame, (1920, 1080), interpolation=cv2.INTER_NEAREST)
    calls = []
    original = textcheck._score_resized
    monkeypatch.setattr(textcheck, "_score_resized", lambda f: calls.append(f.shape) or original(f))
    assert frame_text_score(wide) == 0.86
    assert len(calls) == 1


def test_lower_score_skips_checks_below_it(monkeypatch) -> None:
    monkeypatch.setattr(textcheck, "_color_plates", _fail)
    monkeypatch.setattr(textcheck, "_quant_plates", _fail)
    monkeypatch.setattr(textcheck, "_subtitle_band", lambda _f: True)
    assert frame_text_score(_blank()) == 0.83
    monkeypatch.setattr(textcheck, "_subtitle_band", _fail)
    monkeypatch.setattr(textcheck, "_name_tag_hit", lambda _f: True)
    assert frame_text_score(_blank()) == 0.84


def test_plate_hit_skips_remaining_plates(monkeypatch) -> None:
    frame = _signboard()
    monkeypatch.setattr(textcheck, "_quant_plates", _fail)
    assert frame_text_score(frame) == 0.82
    monkeypatch.undo()
    monkeypatch.setattr(textcheck, "_color_plates", lambda _f: [])
    assert frame_text_score(frame) == 0.82


def test_color_conversions_are_shared_per_frame(monkeypatch) -> None:
    original = cv2.cvtColor
    full_frame_calls = []

    def counting(image, code, *args, **kwargs):
        if image.shape[:2] == (360, 640):
            full_frame_calls.append(code)
        return original(image, code, *args, **kwargs)

    monkeypatch.setattr(cv2, "cvtColor", counting)
    assert frame_text_score(_blank()) == 0.0
    assert sorted(full_frame_calls) == sorted([cv2.COLOR_BGR2GRAY, cv2.COLOR_BGR2HSV])
    assert textcheck._shared.entry is None


def test_shared_conversions_are_released_on_error(monkeypatch) -> None:
    monkeypatch.setattr(textcheck, "_dark_slogan_count", _fail)
    try:
        frame_text_score(_blank())
    except AssertionError:
        pass
    assert textcheck._shared.entry is None


def test_busy_rows_matches_per_row_count() -> None:
    rng = np.random.default_rng(7)
    for height, width in ((40, 120), (15, 23), (90, 300)):
        roi = rng.integers(0, 256, (height, width, 3), dtype=np.uint8)
        gray = cv2.GaussianBlur(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), (3, 3), 0)
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        counts = np.asarray([int(np.sum(binary[r, 1:] != binary[r, :-1])) for r in range(height)])
        expected = (float(np.mean(counts >= 8)), int(counts.max()))
        assert textcheck._busy_rows(roi) == expected
    assert textcheck._busy_rows(_blank()[:30, :60]) == (0.0, 0)


def test_kmeans_uses_sampled_pixels(monkeypatch) -> None:
    original = cv2.kmeans
    sizes = []

    def recording(data, *args, **kwargs):
        sizes.append(len(data))
        return original(data, *args, **kwargs)

    monkeypatch.setattr(cv2, "kmeans", recording)
    plates = textcheck._color_plates(_signboard())
    assert len(sizes) == 1 and sizes[0] <= 640 * 360 // 8
    assert (180, 80, 281, 171) in plates


def test_color_plates_are_deterministic() -> None:
    rng = np.random.default_rng(3)
    noise = rng.integers(0, 256, (6, 8, 3), dtype=np.uint8)
    frame = cv2.resize(noise, (640, 360), interpolation=cv2.INTER_NEAREST)
    first = textcheck._color_plates(frame)
    assert first
    cv2.setRNGSeed(12345)
    assert textcheck._color_plates(frame) == first


def test_nearest_center_assigns_closest_cluster() -> None:
    rng = np.random.default_rng(5)
    frame = rng.integers(0, 256, (20, 30, 3), dtype=np.uint8)
    centers = rng.uniform(0, 255, (7, 3)).astype(np.float32)
    dist = ((frame[:, :, None, :].astype(np.float32) - centers) ** 2).sum(axis=3)
    assert np.array_equal(textcheck._nearest_center(frame, centers), dist.argmin(axis=2))


def test_quant_plates_skip_sparse_colors(monkeypatch) -> None:
    frame = _signboard()
    expected = textcheck._quant_plates(frame)
    assert expected
    for index in range(20):
        frame[5 + index * 3, 10:30] = (index % 10 * 28, 28 * (index // 10) + 100, 250)
    original = cv2.morphologyEx
    calls = []
    monkeypatch.setattr(cv2, "morphologyEx", lambda *a, **k: calls.append(1) or original(*a, **k))
    assert textcheck._quant_plates(frame) == expected
    assert len(calls) < 10


def test_describe_scenes_marks_still_frames_static(tmp_path) -> None:
    frame = _blank((20, 40, 80))
    path = tmp_path / "still.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 8, (640, 360))
    for _ in range(12):
        writer.write(frame)
    writer.release()
    described = describe_scenes(path, [{"id": 0, "start_time": 0.0, "end_time": 1.2, "duration": 1.2}])
    assert described[0]["static"] is True
