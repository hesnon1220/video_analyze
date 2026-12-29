from __future__ import annotations

import json
import socket
from copy import deepcopy
from pathlib import Path

import httpx
import numpy as np
import pytest

from auto_amv.pipeline import auto_lyrics as al
from auto_amv.pipeline import auto_lyrics_audio as audio
from auto_amv.pipeline import auto_lyrics_tools as tools
from auto_amv.pipeline import auto_lyrics_web as web
from auto_amv.pipeline import stems
from auto_amv.pipeline.edit_schema import EditSchemaError
from auto_amv.pipeline.mcp_tools import call_tool, list_tools


def candidate(text="hello world\nsing with me", cid="lrclib_1", title="Test Song"):
    return {
        "id": cid,
        "title": title,
        "artist": "Test Artist",
        "duration": 8.0,
        "source": "lrclib",
        "url": "https://lrclib.net/api/get/1",
        "synced": False,
        "text": text,
        "synced_lyrics": "",
        "instrumental": False,
    }


def transcript(text="hello world", second="sing with me", language="en"):
    segments = []
    for index, value in enumerate([text, second]):
        if not value:
            continue
        start = 1.0 + index * 3.0
        end = start + 2.0
        segments.append({
            "text": value,
            "start": start,
            "end": end,
            "confidence": 0.9,
            "words": [{"text": value, "start": start, "end": end, "confidence": 0.9}],
        })
    return {"segments": segments, "language": language}


@pytest.fixture
def env(tmp_path, monkeypatch):
    path = tmp_path / "Test Artist - Test Song.wav"
    path.write_bytes(b"test audio")
    work = tmp_path / "work"
    state = {
        "path": path,
        "work": work,
        "searches": [],
        "results": [candidate()],
        "transcript": transcript(),
        "separated": [],
        "silent": False,
    }

    def metadata(path, options, config, check=None):
        return {
            "title": options.get("title", "Test Song"),
            "artist": options.get("artist", "Test Artist"),
            "language": options.get("language", "auto"),
            "duration": 8.0,
            "project_id": options.get("project_id", ""),
        }

    def search(query, title="", artist="", duration=0, **kwargs):
        state["searches"].append((query, title, artist))
        results = state["results"]
        if callable(results):
            return deepcopy(results(query, title, artist))
        return deepcopy(results)

    def separate(audio_path, work_dir, enabled, **kwargs):
        state["separated"].append(enabled)
        return audio_path

    def load(path, check=None):
        if state["silent"]:
            return np.zeros(8 * audio.SAMPLE_RATE, dtype=np.float32)
        t = np.arange(8 * audio.SAMPLE_RATE) / audio.SAMPLE_RATE
        return (0.2 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)

    def transcribe(self, samples, language="auto", prompt=""):
        value = state["transcript"]
        if isinstance(value, Exception):
            raise value
        return deepcopy(value)

    monkeypatch.setattr(audio, "metadata", metadata)
    monkeypatch.setattr(web, "search", search)
    monkeypatch.setattr(stems, "isolate_vocals", separate)
    monkeypatch.setattr(audio, "load_audio", load)
    monkeypatch.setattr(audio.Recognizer, "transcribe", transcribe)
    monkeypatch.setattr(audio.Recognizer, "force_align", lambda *args, **kwargs: [])

    def no_network(*args, **kwargs):
        raise AssertionError("unexpected network request")

    monkeypatch.setattr(web, "safe_get", no_network)
    monkeypatch.setattr(al, "chat_completion", no_network)
    return state


def generate(env, **kwargs):
    options = {"use_llm": False}
    options.update(kwargs.pop("options", {}))
    config = kwargs.pop("config", {"runtime": {"llm_api_key": "", "enable_demucs": False}})
    return al.generate_lyrics(env["path"], env["work"], 8.0, config, options=options, **kwargs)


def llm_config():
    return {
        "runtime": {
            "llm_api_key": "secret-test-key",
            "llm_base_url": "https://llm.example/v1",
            "llm_model": "test",
            "llm_director": "llm_mcp",
            "llm_max_tool_steps": 8,
        }
    }


def tool_response(name, **arguments):
    return {
        "choices": [{
            "message": {
                "role": "assistant",
                "content": "",
                "tool_calls": [{
                    "id": "call_" + name,
                    "type": "function",
                    "function": {"name": name, "arguments": json.dumps(arguments)},
                }],
            }
        }]
    }


def done():
    return {"choices": [{"message": {"role": "assistant", "content": "done"}}]}


def assert_valid(result, duration=8.0):
    previous = 0.0
    for line in result["lyrics"]:
        assert set(("id", "start", "end", "text", "translation", "words", "source", "confidence", "locked")) <= set(line)
        assert 0 <= line["start"] <= line["end"] <= duration
        assert line["start"] >= previous - 0.001
        previous = line["end"]
        assert "".join(word["text"] for word in line["words"]) == line["text"]
        for word in line["words"]:
            assert line["start"] - 0.001 <= word["start"] <= word["end"] <= line["end"] + 0.001


def test_web_lyrics_are_separated_and_aligned(env):
    progress = []
    result = generate(env, progress=lambda p, m: progress.append((p, m)))
    assert result["source"] == "web"
    assert [line["text"] for line in result["lyrics"]] == ["hello world", "sing with me"]
    assert env["separated"] == [True]
    assert progress[-1][0] == 100
    assert [p for p, _ in progress] == sorted(p for p, _ in progress)
    assert_valid(result)
    saved = json.loads((env["work"] / "auto_lyrics.json").read_text(encoding="utf-8"))
    assert saved["source"] == "web"


def test_second_search_uses_recognized_fragment(env):
    env["results"] = lambda query, title, artist: [candidate()] if query == "hello world" else []
    result = generate(env)
    assert result["source"] == "web"
    assert len(env["searches"]) >= 2
    assert env["searches"][1][0] == "hello world"


def test_mismatched_web_lyrics_fall_back_to_asr(env):
    env["results"] = [candidate("completely different unrelated material")]
    result = generate(env)
    assert result["source"] == "asr"
    assert result["lyrics"][0]["text"] == "hello world"
    assert result["warnings"]
    assert_valid(result)


def test_asr_mode_does_not_search(env):
    result = generate(env, options={"mode": "asr"})
    assert result["source"] == "asr"
    assert env["searches"] == []


def test_align_preserves_user_text_and_locked_lines(env):
    existing = [
        {"id": "a", "text": "Hello,  world!", "start": 0, "end": 1, "translation": "你好"},
        {"id": "b", "text": "sing with me", "start": 4, "end": 6, "locked": True, "words": []},
    ]
    result = generate(env, existing=existing, options={"mode": "align"})
    assert result["source"] == "user"
    assert [line["text"] for line in result["lyrics"]] == ["Hello,  world!", "sing with me"]
    assert result["lyrics"][0]["translation"] == "你好"
    assert result["lyrics"][1]["start"] == 4
    assert result["lyrics"][1]["locked"] is True
    assert env["searches"] == []


def test_regeneration_preserves_locked_line(env):
    locked = {
        "id": "manual", "text": "my edited line", "start": 1.0, "end": 3.0,
        "translation": "", "words": [], "source": "user", "confidence": 1.0, "locked": True,
    }
    result = generate(env, existing=[locked])
    assert any(line == locked for line in result["lyrics"])


def test_explicit_candidate_from_previous_search(env):
    chosen = candidate("hello world\nsing with me", cid="lrclib_2", title="Chosen")
    result = generate(env, options={"candidate_id": "lrclib_2", "candidates": [chosen]})
    assert result["title"] == "Chosen"
    assert env["searches"] == []


def test_instrumental_returns_empty_draft(env):
    env["silent"] = True
    result = generate(env)
    assert result["lyrics"] == []
    assert result["source"] == "none"
    assert "未偵測到人聲" in result["warnings"]


def test_asr_failure_uses_matching_web_lyrics(env):
    env["transcript"] = RuntimeError("model unavailable")
    synced = candidate()
    synced["synced"] = True
    synced["synced_lyrics"] = "[00:01.00]hello world\n[00:04.00]sing with me"
    env["results"] = [synced]
    result = generate(env)
    assert result["source"] == "web"
    assert result["warnings"]
    assert_valid(result)


def test_cancellation_propagates(env):
    class Cancelled(Exception):
        pass

    calls = {"count": 0}

    def cancel():
        calls["count"] += 1
        if env["separated"]:
            raise Cancelled("cancelled")

    with pytest.raises(Cancelled):
        generate(env, cancel=cancel)


def test_llm_tool_loop_and_whitelist(env, monkeypatch):
    responses = iter([
        tool_response("search_lyrics", project_id="current", query="Test Song"),
        tool_response("fetch_lyrics", project_id="current", candidate_id="lrclib_1"),
        tool_response("render", project_id="current"),
        tool_response("transcribe_vocals", project_id="current"),
        tool_response("align_lyrics", project_id="current", candidate_id="lrclib_1"),
        tool_response("annotate_lyrics", project_id="current"),
        tool_response("build_subtitles", project_id="current"),
        tool_response("review_subtitles", project_id="current"),
        done(),
    ])
    requests = []

    def chat(**kwargs):
        requests.append(deepcopy({k: v for k, v in kwargs.items() if k != "api_key"}))
        return next(responses, done())

    monkeypatch.setattr(al, "chat_completion", chat)
    result = generate(env, config=llm_config(), options={"use_llm": True})
    assert result["source"] == "web"
    saved = (env["work"] / "auto_lyrics.json").read_text(encoding="utf-8")
    trace = json.loads(saved)["trace"]
    assert {"tool": "search_lyrics", "ok": True} in trace
    assert {"tool": "fetch_lyrics", "ok": True} in trace
    assert {"tool": "unknown", "ok": False} in trace
    assert {"tool": "align_lyrics", "ok": True} in trace
    assert "secret-test-key" not in saved
    assert "secret-test-key" not in json.dumps(requests)
    assert str(env["path"]) not in json.dumps(requests)


def test_llm_failure_falls_back(env, monkeypatch):
    def fail(**kwargs):
        raise RuntimeError("secret-test-key")

    monkeypatch.setattr(al, "chat_completion", fail)
    result = generate(env, config=llm_config(), options={"use_llm": True})
    assert result["source"] == "web"
    assert any("LLM" in warning for warning in result["warnings"])
    assert "secret-test-key" not in json.dumps(result)


def test_llm_search_limits(env, monkeypatch):
    count = {"n": 0}

    def chat(**kwargs):
        count["n"] += 1
        return tool_response("search_lyrics", query=f"query {count['n']}")

    monkeypatch.setattr(al, "chat_completion", chat)
    config = llm_config()
    config["auto_lyrics"] = {"max_tool_calls": 3, "max_searches": 2}
    env["results"] = []
    result = generate(env, config=config, options={"use_llm": True})
    assert len(env["searches"]) <= 2
    assert result["source"] == "asr"


def test_llm_corrections_reject_large_rewrites(env):
    session = al.LyricsSession(env["path"], env["work"], 8, llm_config(), options={"mode": "asr"})
    segments = transcript()["segments"]
    corrected = session._correct_asr(segments, [
        {"index": 0, "text": "hello, world"},
        {"index": 1, "text": "an entirely invented sentence"},
    ])
    assert corrected[0]["text"] == "hello, world"
    assert corrected[1]["text"] == "sing with me"


def test_japanese_and_chinese_annotations():
    pytest.importorskip("sudachipy")
    pytest.importorskip("pypinyin")
    japanese = al.annotate_lyrics(
        [{"text": "白い世界", "start": 0, "end": 2}],
        language="ja",
        reading_dict={"世界": "せかい"},
    )[0]
    readings = {word["text"]: word["reading"] for word in japanese["words"]}
    assert readings["白"] == "しろ"
    assert readings["世界"] == "せかい"

    custom = al.annotate_lyrics(
        [{"text": "白い世界", "start": 0, "end": 2}],
        language="ja", annotation="hiragana", reading_dict={"白": "はく"},
    )[0]
    assert custom["words"][0]["reading"] == "はく"

    inline = al.annotate_lyrics([{"text": "白(しろ)い", "start": 0, "end": 1}], "ja")[0]
    assert inline["text"] == "白(しろ)い"
    assert inline["words"][0]["reading"] == "しろ"

    roman = al.annotate_lyrics([{"text": "世界", "start": 0, "end": 1}], "ja", "romaji")[0]
    assert roman["words"][0]["reading"] == "sekai"

    chinese = [{"text": "中国音乐", "start": 0, "end": 2}]
    pinyin = al.annotate_lyrics(chinese, "zh", "pinyin")[0]
    assert [w["reading"] for w in pinyin["words"]] == ["zhōng", "guó", "yīn", "yuè"]
    zhuyin = al.annotate_lyrics(chinese, "zh", "zhuyin")[0]
    assert [w["reading"] for w in zhuyin["words"]] == ["ㄓㄨㄥ", "ㄍㄨㄛˊ", "ㄧㄣ", "ㄩㄝˋ"]
    disabled = al.annotate_lyrics(chinese, "zh", "none")[0]
    assert all(not w["reading"] for w in disabled["words"])
    assert "words" not in chinese[0]


def test_dictionary_reading_keeps_katakana():
    from auto_amv.pipeline.subtitles import split_ruby

    lines = [{"text": "究極の聖戦", "start": 0, "end": 3}]
    reading_dict = {"聖戦": "バトル"}
    for mode in ("hiragana", "auto"):
        line = al.annotate_lyrics(lines, "ja", mode, reading_dict=reading_dict)[0]
        readings = {word["text"]: word["reading"] for word in line["words"]}
        assert readings["聖戦"] == "バトル"
        assert readings["究極"] == "きゅうきょく"
    assert split_ruby("聖戦", "バトル", "hiragana") == ((0, 2, "バトル"),)
    assert split_ruby("戦う", "タタカウ", "hiragana") == ((0, 1, "タタカ"),)

    roman = al.annotate_lyrics(lines, "ja", "romaji", reading_dict=reading_dict)[0]
    assert roman["words"][-1]["reading"] == "batoru"


def test_translation_preserves_original_and_locked(monkeypatch):
    lines = [
        {"id": "1", "text": "hello", "translation": "", "locked": False},
        {"id": "2", "text": "world", "translation": "世界", "locked": True},
    ]

    def chat(**kwargs):
        return {"choices": [{"message": {"content": json.dumps({
            "translations": [{"index": 0, "translation": "你好"}]
        })}}]}

    monkeypatch.setattr(al, "chat_completion", chat)
    result = al.translate_lyrics(lines, llm_config())
    assert result[0]["text"] == "hello"
    assert result[0]["translation"] == "你好"
    assert result[1] == lines[1]
    assert lines[0]["translation"] == ""


def _dns(address):
    def resolve(host, port, *args, **kwargs):
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (address, port))]
    return resolve


@pytest.mark.parametrize("url,address", [
    ("file:///etc/passwd", "8.8.8.8"),
    ("http://localhost/a", "127.0.0.1"),
    ("http://example.com/a", "127.0.0.1"),
    ("http://example.com/a", "10.0.0.1"),
    ("http://example.com/a", "169.254.169.254"),
    ("http://example.com/a", "::1"),
    ("http://user:pass@example.com/a", "8.8.8.8"),
    ("http://example.com:8080/a", "8.8.8.8"),
])
def test_blocks_unsafe_urls(monkeypatch, url, address):
    monkeypatch.setattr(socket, "getaddrinfo", _dns(address))
    with pytest.raises(web.WebError):
        web.validate_url(url)


def mock_http(monkeypatch, handler):
    real_client = httpx.Client

    def factory(*args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(handler)
        return real_client(*args, **kwargs)

    monkeypatch.setattr(web.httpx, "Client", factory)


def test_redirect_to_private_address_is_blocked(monkeypatch):
    def resolve(host, port, *args, **kwargs):
        address = "127.0.0.1" if host == "internal.example" else "8.8.8.8"
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (address, port))]

    monkeypatch.setattr(socket, "getaddrinfo", resolve)
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(302, headers={"location": "http://internal.example/secret"})

    mock_http(monkeypatch, handler)
    with pytest.raises(web.WebError):
        web.safe_get("https://public.example/lyrics")
    assert len(seen) == 1
    assert seen[0].url.host == "8.8.8.8"
    assert seen[0].headers["host"] == "public.example"


def test_response_size_limit(monkeypatch):
    monkeypatch.setattr(socket, "getaddrinfo", _dns("8.8.8.8"))
    mock_http(monkeypatch, lambda request: httpx.Response(200, content=b"x" * 100))
    with pytest.raises(web.WebError):
        web.safe_get("https://public.example/", max_bytes=20)


def test_lrclib_search_stable_ids_and_versions(monkeypatch):
    payload = [
        {
            "id": 10, "trackName": "Song", "artistName": "Artist", "duration": 200,
            "plainLyrics": "first line\nsecond line",
            "syncedLyrics": "[00:01.00]first line\n[00:03.50]second line",
        },
        {
            "id": 11, "trackName": "Song (TV size)", "artistName": "Artist", "duration": 90,
            "plainLyrics": "first line", "syncedLyrics": None,
        },
    ]
    monkeypatch.setattr(web, "get_json", lambda *args, **kwargs: deepcopy(payload))
    monkeypatch.delenv("AUTO_AMV_LYRICS_SEARCH_URL", raising=False)
    first = al.search_lyrics("", "Song", "Artist", 200)
    second = al.search_lyrics("", "Song", "Artist", 200)
    assert [c["id"] for c in first] == [c["id"] for c in second] == ["lrclib_10", "lrclib_11"]
    assert first[0]["synced"] is True
    assert first[1]["version"] == "tv"
    assert web.parse_text(first[0]["synced_lyrics"])[1]["start"] == 3.5


def test_configurable_general_search(monkeypatch):
    def get_json(url, **kwargs):
        return []

    def safe_get(url, **kwargs):
        if "search.example" in url:
            return json.dumps({"results": [{"title": "Song", "url": "https://lyrics.example/song"}]}).encode(), "application/json", url
        return b'<html><div class="lyrics">first line<br>second line</div><script>bad()</script></html>', "text/html", url

    monkeypatch.setattr(web, "get_json", get_json)
    monkeypatch.setattr(web, "safe_get", safe_get)
    result = web.search("Song", config={"lyrics_search": {"search_url": "https://search.example/?q={query}"}})
    assert len(result) == 1
    assert result[0]["text"] == "first line\nsecond line"


def test_stem_cache_depends_on_audio_content(tmp_path, monkeypatch):
    first = tmp_path / "audio.wav"
    first.write_bytes(b"first")
    calls = []

    def separate(command, timeout, check, env, cancellable):
        device = command[command.index("-d") + 1]
        calls.append(device)
        if device == "cuda":
            from auto_amv.pipeline.probe import MediaProbeError
            raise MediaProbeError("gpu failed")
        output = Path(command[command.index("-o") + 1])
        output.mkdir(parents=True)
        (output / "vocals.wav").write_bytes(b"vocals")

    monkeypatch.setattr(stems, "_cuda_available", lambda: True)
    monkeypatch.setattr(stems, "_run_separation", separate)
    work = tmp_path / "work"
    a = stems.isolate_vocals(first, work, True)
    assert a is not None and a.is_file()
    assert calls == ["cuda", "cpu"]
    assert stems.isolate_vocals(first, work, True) == a
    assert len(calls) == 2
    first.write_bytes(b"second")
    b = stems.isolate_vocals(first, work, True, enable_gpu=False)
    assert b != a
    assert len(calls) == 3


def test_mcp_project_scope(env, tmp_path, monkeypatch):
    from auto_amv.core.settings import get_settings

    root = tmp_path / "root"
    (root / "main" / "configs").mkdir(parents=True)
    source_config = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"
    (root / "main" / "configs" / "default.yaml").write_text(source_config.read_text(encoding="utf-8"), encoding="utf-8")
    monkeypatch.setenv("AUTO_AMV_ROOT", str(root))
    get_settings.cache_clear()
    project_id = "a" * 32
    job_id = "b" * 32
    project_dir = root / "output" / "projects" / project_id
    job_dir = root / "output" / "jobs" / job_id
    project_dir.mkdir(parents=True)
    (job_dir / "input").mkdir(parents=True)
    (job_dir / "input" / "audio.wav").write_bytes(b"audio")
    (project_dir / "project.json").write_text(json.dumps({
        "id": project_id, "active_job_id": job_id, "job_ids": [job_id],
        "inputs": {"audio": {"original_name": "song.wav"}},
    }), encoding="utf-8")
    (job_dir / "job.json").write_text(json.dumps({
        "id": job_id, "project_id": project_id, "inputs": {"audio": "audio.wav"},
    }), encoding="utf-8")

    import auto_amv.core.runtime_config as runtime_config

    monkeypatch.setattr(runtime_config, "effective_resources", lambda *a, **k: {
        "enable_gpu": False, "cpu_threads": 1, "worker_threads": 1,
    })
    monkeypatch.setattr(runtime_config, "effective_llm", lambda *a, **k: {
        "api_key": "", "base_url": "", "model": "", "director_mode": "rules", "max_tool_steps": 8,
    })
    tools._sessions.clear()
    assert set(al.SUBTITLE_TOOLS) <= set(list_tools())
    assert "burn_subtitles" in list_tools()
    context = call_tool("get_subtitle_context", {"project_id": project_id})
    assert context["project_id"] == project_id
    assert str(root) not in json.dumps(context)
    with pytest.raises(EditSchemaError):
        call_tool("get_subtitle_context", {"project_id": project_id, "audio_path": str(env["path"])})
    with pytest.raises(EditSchemaError):
        call_tool("get_subtitle_context", {"project_id": "../invalid"})
    found = call_tool("search_lyrics", {"project_id": project_id, "query": "Test Song"})
    assert found["candidates"][0]["id"] == "lrclib_1"
    tools._sessions.clear()
