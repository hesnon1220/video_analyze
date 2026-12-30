from __future__ import annotations

import base64
import json
from copy import deepcopy

import pytest

from auto_amv.pipeline import auto_lyrics_sources as sources
from auto_amv.pipeline import auto_lyrics_web as web
from test_auto_lyrics import candidate, env, generate, transcript  # noqa: F401
from test_projects import analyzed, env as api_env, media  # noqa: F401

TITLE = "白い朝の歌"
ARTIST = "ライオン(CV:山田太郎)"
LINES = ["朝の光が窓から差し込む", "同じ瞳(め)をしてるなら", "この街を歩いてゆこう", "遠い空の向こうまで"]
PLAIN = "\n".join(LINES)
CLEAN = PLAIN.replace("(め)", "")
LRC = "[ti:x]\n[00:00.00]山田太郎 - 白い朝の歌\n[00:01.00]作词 : 誰か\n[00:02.00]编曲：誰か\n" + "\n".join(
    f"[00:{10 + i * 5}:00]{line}".replace(":00]", ".00]") for i, line in enumerate(LINES))
HTML = "<br />".join(LINES)


@pytest.fixture(autouse=True)
def fresh(monkeypatch):
    monkeypatch.delenv("AUTO_AMV_LYRICS_SEARCH_URL", raising=False)
    web._cache.clear()
    sources._failed.clear()
    yield
    web._cache.clear()
    sources._failed.clear()


def only(*names):
    return {"lyrics_search": {"sources": list(names)}}


def serve(monkeypatch, routes):
    calls = []

    def safe_get(url, params=None, **kwargs):
        calls.append((url, dict(params or {})))
        for part, value in routes.items():
            if part in url:
                value = value(params or {}) if callable(value) else value
                if isinstance(value, Exception):
                    raise value
                if isinstance(value, str):
                    return value.encode(), "text/html; charset=utf-8", url
                return json.dumps(value).encode(), "application/json", url
        raise web.WebError("網路服務回應狀態 404", 404)

    monkeypatch.setattr(web, "safe_get", safe_get)
    return calls


INSTRUMENTAL = {"id": 1, "trackName": f"{TITLE}[Instrumental]", "artistName": ARTIST, "duration": 200, "instrumental": True}
SUNG = {"id": 2, "trackName": TITLE, "artistName": "山田太郎", "duration": 200, "plainLyrics": PLAIN}


def test_instrumental_hit_does_not_stop_the_search(monkeypatch):
    calls = serve(monkeypatch, {"lrclib": lambda p: [INSTRUMENTAL] if p.get("artist_name") else [SUNG, INSTRUMENTAL]})
    found = web.search("", TITLE, ARTIST, 200, config=only())
    assert [c["id"] for c in found] == ["lrclib_2"]
    assert found[0]["text"] == CLEAN
    assert found[0]["readings"] == {"同じ瞳をしてるなら": {"瞳": "め"}}
    assert len(calls) == 2


def test_confident_match_skips_other_sources(monkeypatch):
    calls = serve(monkeypatch, {"lrclib": [SUNG]})
    assert web.search("", TITLE, ARTIST, 200, config=only("netease"))
    assert len(calls) == 1
    web.search("", TITLE, ARTIST, 200, config=only("netease"), broad=True)
    assert any("163.com" in url for url, _ in calls)


ROUTES = {
    "netease": {
        "music.163.com/api/search": {"code": 200, "result": {"songs": [
            {"id": 5, "name": "まったく別の曲", "artists": [{"name": "x"}], "duration": 200000},
            {"id": 6, "name": f"{TITLE} (White Morning)", "artists": [{"name": "山田太郎"}], "duration": 200000, "album": {"name": "a"}},
        ]}},
        "music.163.com/api/song/lyric": {"code": 200, "lrc": {"lyric": LRC}},
    },
    "kugou": {
        "mobiles.kugou.com": {"data": {"info": [{"hash": "a" * 32, "songname": TITLE, "singername": "山田太郎", "duration": 200}]}},
        "lyrics.kugou.com/search": {"candidates": [{"id": "77", "accesskey": "ABC123", "duration": 200000}]},
        "lyrics.kugou.com/download": {"content": base64.b64encode(("\ufeff" + LRC).encode()).decode()},
    },
    "qqmusic": {
        "smartbox_new": {"data": {"song": {"itemlist": [{"mid": "000px6Vo4MXQuN", "name": TITLE, "singer": "山田太郎"}]}}},
        "fcg_query_lyric_new": {"lyric": LRC},
    },
    "vocadb": {
        "vocadb.net/api/songs": {"items": [{"id": 9, "defaultName": TITLE, "artistString": "山田太郎", "lengthSeconds": 200,
                                            "lyrics": [{"translationType": "Translation", "value": "english"},
                                                       {"translationType": "Original", "value": PLAIN}]}]},
    },
    "utanet": {
        "uta-net.com/search": f'<table><tr class="b"><td><a href="/song/12/" class="p"><span class="fw-bold songlist-title">{TITLE}</span></a></td>'
                              '<td><a href="/artist/3/">ライオン(山田太郎)</a></td></tr></table>',
        "uta-net.com/song/12": f'<h2 class="kashi-title">{TITLE}</h2><span itemprop="byArtist name">山田太郎</span><div id="kashi_area" itemprop="text">{HTML}</div>',
    },
    "jlyric": {
        "j-lyric.net/search.php": f'<p class="mid"><a href="/artist/a060a64/l04e324.html" title="t">{TITLE}</a></p><p class="sml">歌：<a href="/artist/a060a64/">山田太郎</a></p>',
        "l04e324.html": f'<h1>{TITLE}／山田太郎 歌詞</h1><p id="Lyric">{HTML}</p>',
    },
}


@pytest.mark.parametrize("name", list(ROUTES))
def test_each_source_fills_in_for_lrclib(monkeypatch, name):
    serve(monkeypatch, {"lrclib": [], **ROUTES[name]})
    found = web.search("", TITLE, ARTIST, 200, config=only(name))
    assert len(found) == 1
    assert found[0]["source"] == name
    assert found[0]["text"] == CLEAN
    assert not any(k.startswith("_") for k in found[0])
    if name != "vocadb":
        web._cache.clear()
        assert web.refetchable(found[0]["id"])
        assert web.fetch_candidate(found[0]["id"])["text"] == CLEAN


def test_fragment_search_drops_unrelated_songs(monkeypatch):
    routes = {
        "lrclib": [],
        "music.163.com/api/search": {"code": 200, "result": {"songs": [
            {"id": 5, "name": "別の曲", "artists": []}, {"id": 6, "name": TITLE, "artists": []}]}},
        "music.163.com/api/song/lyric": lambda p: {"lrc": {"lyric": LRC if p["id"] == "6" else "まったく関係のない内容がここにずっと続いています"}},
        "utaten.com/search": f'<p class="searchResult__title"> <a href="/lyric/qk1/"> {TITLE}(TVアニメ「何か」 エンディングテーマ) </a> </p>'
                             '<td class="searchResult__artist"> <p> <a href="/artist/3/"> 山田太郎 </a> </p>',
        "utaten.com/lyric/qk1": '<div class="hiragana" >\n' + HTML.replace(
            "瞳(め)", '<span class="ruby"><span class="rb">瞳</span><span class="rt" data-nosnippet>め</span></span>') + "</div>",
    }
    calls = serve(monkeypatch, routes)
    found = web.search("朝の光が窓から差し込む", fragment=True, language="ja", config=only("netease", "utaten", "kugou"))
    assert {c["source"] for c in found} == {"netease", "utaten"}
    assert all(c["title"] == TITLE and c["text"] == CLEAN for c in found)
    assert ("https://music.163.com/api/search/get", {"s": "朝の光が窓から差し込む", "type": 1006, "limit": 15, "offset": 0}) in calls


def test_one_broken_source_does_not_hide_others(monkeypatch):
    calls = serve(monkeypatch, {"lrclib": web.WebError("down"), "music.163.com": web.WebError("down"),
                                "mobiles.kugou.com": {"data": "unexpected"}, **ROUTES["utanet"]})
    config = only("netease", "kugou", "utanet")
    assert [c["source"] for c in web.search("", TITLE, ARTIST, 200, config=config)] == ["utanet"]
    calls.clear()
    web.search("", TITLE, ARTIST, 200, config=config)
    assert not any("163.com" in url for url, _ in calls)
    serve(monkeypatch, {"lrclib": web.WebError("down"), "c.y.qq.com": web.WebError("down")})
    with pytest.raises(web.WebError):
        web.search("", TITLE, ARTIST, 200, config=only("qqmusic"))


def test_pasted_url(monkeypatch):
    body = "<br>\n".join(LINES * 3)
    page = (f"<html><head><title>{TITLE} | 歌詞サイト</title></head><body><nav><a href='/'>home</a></nav>"
            f"<div class='wrap'><p>menu</p><div class='post'>{body}</div></div><footer>copy</footer></body></html>")
    serve(monkeypatch, {"blog.example": page, "empty.example": "<html><p>hello</p></html>", **ROUTES["jlyric"]})
    found = web.search("https://blog.example/post/1")[0]
    assert found["title"] == TITLE and found["text"] == "\n".join([CLEAN] * 3)
    known = web.search("https://j-lyric.net/artist/a060a64/l04e324.html")[0]
    assert (known["title"], known["artist"], known["source"]) == (TITLE, "山田太郎", "jlyric")
    with pytest.raises(web.WebError):
        web.search("https://empty.example/")


@pytest.mark.parametrize("raw,expected", [
    ("01.白い朝の歌", "白い朝の歌"),
    ("YOASOBI「アイドル」 Official Music Video", "アイドル"),
    ("Song Name (TV size)", "Song Name"),
    ("Song Name feat. Someone", "Song Name"),
    ("【MV】白い朝の歌 [Official Video]", "白い朝の歌"),
    ("(Everything I Do)", "(Everything I Do)"),
])
def test_title_cleanup(raw, expected):
    assert sources.title_variants(raw)[0] == expected


def test_artist_matching():
    assert sources.artist_variants(ARTIST) == ["ライオン", "山田太郎"]
    assert sources.artist_score(ARTIST, "山田太郎") > 0.9
    assert sources.artist_score(ARTIST, "ライオン(山田太郎)") > 0.9
    assert sources.artist_score("Queen", "Adele") < 0.5


def test_cleanup_keeps_real_lyrics():
    text = "[Chorus]\n[00:01.00]合声：某人\n[00:02.00]Verse 1:\n[00:03.00]Bridge over troubled water\n[00:04.00]She said: stay\n[00:05.00]♪"
    assert web.plain_text(sources.clean_lyrics(text)[0]) == "Bridge over troubled water\nShe said: stay"
    assert sources.clean_lyrics("[00:00.00] 作曲 : A\n[00:05.00]纯音乐，请欣赏")[0] == ""


def test_generation_widens_search_and_uses_readings(env, monkeypatch):
    seen = []
    good = candidate(CLEAN, cid="utanet_1", title=TITLE)
    good.update(source="utanet", artist="別人", readings={"同じ瞳をしてるなら": {"瞳": "め"}})

    def search(query, title="", artist="", duration=0, **kwargs):
        seen.append(kwargs.get("broad"))
        return [deepcopy(good)] if kwargs.get("broad") else [candidate("completely different unrelated material")]

    monkeypatch.setattr(web, "search", search)
    env["transcript"] = transcript("朝の光が窓から差し込む", "同じ目をしてるならこの街を歩いてゆこう", "ja")
    result = generate(env, options={"title": TITLE, "artist": ARTIST, "annotation": "hiragana"})
    assert seen == [False, True]
    assert result["source"] == "web" and result["artist"] == ARTIST
    line = next(x for x in result["lyrics"] if "瞳" in x["text"])
    assert any(w["text"] == "瞳" and w["reading"] == "め" for w in line["words"])

    from auto_amv.pipeline import auto_lyrics

    saved = auto_lyrics.saved_readings(env["work"])
    again = auto_lyrics.annotate_lyrics(result["lyrics"], "auto", "hiragana", {}, web_readings=saved)
    assert any(w["text"] == "瞳" and w["reading"] == "め" for x in again for w in x["words"])
    mine = auto_lyrics.annotate_lyrics(result["lyrics"], "ja", "hiragana", {"瞳": "ひとみ"}, web_readings=saved)
    assert any(w["text"] == "瞳" and w["reading"] == "ひとみ" for x in mine for w in x["words"])


def test_pasted_page_keeps_the_song_title(env):
    page = candidate(CLEAN, cid="web_1", title=f"山田太郎 {TITLE} 歌詞 【歌詞サイト】")
    page.update(source="web", artist="")
    env["transcript"] = transcript("朝の光が窓から差し込む", "同じ目をしてるならこの街を歩いてゆこう", "ja")
    result = generate(env, options={"title": TITLE, "artist": ARTIST, "candidate_id": "web_1", "candidate": page})
    assert result["source"] == "web" and (result["title"], result["artist"]) == (TITLE, ARTIST)


def test_invented_repeats_do_not_hide_a_match(env):
    from auto_amv.pipeline.auto_lyrics import LyricsSession

    env["transcript"] = transcript("hello world sing with me", "啊" * 200)
    session = LyricsSession(env["path"], env["work"], 8, {"runtime": {"llm_api_key": ""}}, options={"use_llm": False})
    session.transcribe()
    assert session.fragments() == ["hello world sing with me"]
    assert session.candidate_score(candidate()) > 0.9


def test_search_api(api_env, media, monkeypatch):
    from auto_amv.pipeline import auto_lyrics, auto_lyrics_audio

    client = api_env["client"]
    project_id, _, _ = analyzed(api_env, media)
    url = f"/api/projects/{project_id}/subtitles/search"
    calls = []

    def fake(query, **kwargs):
        calls.append((query, kwargs))
        if query.startswith("https://"):
            raise web.WebError("無法從這個網頁取出歌詞")
        return [candidate()]

    monkeypatch.setattr(auto_lyrics, "search_lyrics", fake)
    monkeypatch.setattr(auto_lyrics_audio, "metadata", lambda *a, **k: {"title": "Tagged", "artist": "Singer"})
    body = client.post(url, json={"title": "", "artist": ""}).json()
    assert body["title"] == "Tagged" and calls[-1][0] == "Tagged Singer"
    client.post(url, json={"query": "some words", "title": "Ignored", "broad": True})
    assert calls[-1][0] == "some words" and calls[-1][1]["title"] == "" and calls[-1][1]["broad"] is True
    failed = client.post(url, json={"query": "https://example.com/a"})
    assert failed.status_code == 422 and "歌詞" in failed.text
