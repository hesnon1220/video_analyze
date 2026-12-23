from auto_amv.core.media_types import assert_media_signature, sniff_media_kind


def test_sniff_wav_and_mp4() -> None:
    wav = b"RIFF" + b"\x00" * 4 + b"WAVE" + b"\x00" * 8
    mp4 = b"\x00\x00\x00\x18ftypisom" + b"\x00" * 8
    assert sniff_media_kind(wav, ".wav") == "audio"
    assert sniff_media_kind(mp4, ".mp4") == "video"


def test_reject_text_disguised_as_video() -> None:
    try:
        assert_media_signature(b"hello world this is not media", ".mp4", "video")
    except ValueError as exc:
        assert "does not match" in str(exc)
    else:
        raise AssertionError("expected signature rejection")
