from __future__ import annotations

import hashlib
import html
import ipaddress
import json
import os
import re
import socket
import time
import unicodedata
from collections import OrderedDict
from copy import deepcopy
from html.parser import HTMLParser
from threading import RLock
from typing import Any, Callable
from urllib.parse import quote, urlencode, urljoin, urlsplit, urlunsplit

import httpx

MAX_BYTES = 2 * 1024 * 1024
MAX_REDIRECTS = 3
MAX_TEXT = 100_000
USER_AGENT = "AutoAMV/1.0 (automatic subtitle generation)"
_cache: OrderedDict[str, dict] = OrderedDict()
_lock = RLock()


class WebError(RuntimeError):
    pass


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", str(text or "")).casefold()
    return "".join(c for c in text if unicodedata.category(c)[0] in {"L", "N"})


def number(value: Any, default: float = 0.0) -> float:
    import math

    try:
        result = float(value)
        return result if math.isfinite(result) else default
    except (TypeError, ValueError, OverflowError):
        return default


def _public_ip(value: str) -> bool:
    ip = ipaddress.ip_address(value.split("%")[0])
    if isinstance(ip, ipaddress.IPv6Address):
        if ip.ipv4_mapped:
            return _public_ip(str(ip.ipv4_mapped))
        if ip.sixtofour or ip.teredo:
            return False
        if ip in ipaddress.ip_network("64:ff9b::/96") or ip in ipaddress.ip_network("64:ff9b:1::/48"):
            return False
    return bool(ip.is_global and not ip.is_multicast and not ip.is_reserved and not ip.is_unspecified)


def validate_url(url: str) -> tuple[Any, list[str]]:
    if not isinstance(url, str) or len(url) > 4096:
        raise WebError("網址格式不正確")
    if any(ord(c) <= 32 or ord(c) == 127 for c in url) or "\\" in url:
        raise WebError("網址格式不正確")
    try:
        parsed = urlsplit(url)
        port = parsed.port
        host = parsed.hostname
    except ValueError as exc:
        raise WebError("網址格式不正確") from exc
    if parsed.scheme.lower() not in {"http", "https"} or not host:
        raise WebError("只允許公開的 HTTP 或 HTTPS 網址")
    if parsed.username is not None or parsed.password is not None:
        raise WebError("網址不可包含帳號資訊")
    if port is not None and port not in {80, 443}:
        raise WebError("不允許的網址連接埠")
    host = host.rstrip(".").lower()
    if host == "localhost" or host.endswith((".localhost", ".local", ".internal", ".lan", ".home")):
        raise WebError("不允許存取本機或內網位址")
    try:
        ascii_host = host.encode("idna").decode("ascii")
        infos = socket.getaddrinfo(
            ascii_host,
            port or (443 if parsed.scheme.lower() == "https" else 80),
            type=socket.SOCK_STREAM,
        )
        addresses = list(dict.fromkeys(str(info[4][0]) for info in infos))
    except (OSError, UnicodeError) as exc:
        raise WebError("無法解析網址") from exc
    if not addresses or any(not _public_ip(address) for address in addresses):
        raise WebError("不允許存取本機或內網位址")
    return parsed, addresses


def safe_get(
    url: str,
    *,
    params: dict | None = None,
    headers: dict | None = None,
    check: Callable | None = None,
    max_bytes: int = MAX_BYTES,
    timeout: float = 12.0,
) -> tuple[bytes, str, str]:
    """Fetch public content, pinning each connection to the validated DNS result."""
    if params:
        parts = urlsplit(url)
        query = urlencode({k: v for k, v in params.items() if v is not None and v != ""})
        combined = "&".join(p for p in (parts.query, query) if p)
        url = urlunsplit((parts.scheme, parts.netloc, parts.path, combined, ""))
    started = time.monotonic()
    request_headers = dict(headers or {})
    for redirect in range(MAX_REDIRECTS + 1):
        if check:
            check()
        parsed, addresses = validate_url(url)
        host = (parsed.hostname or "").rstrip(".").encode("idna").decode("ascii")
        last_error: Exception | None = None
        response_data = None
        for address in addresses[:3]:
            ip_host = f"[{address}]" if ":" in address else address
            port = f":{parsed.port}" if parsed.port else ""
            pinned = urlunsplit((parsed.scheme, ip_host + port, parsed.path or "/", parsed.query, ""))
            host_header = f"[{host}]" if ":" in host else host
            host_header += port
            try:
                with httpx.Client(
                    timeout=httpx.Timeout(timeout, connect=min(timeout, 5.0)),
                    follow_redirects=False,
                    trust_env=False,
                ) as client:
                    with client.stream(
                        "GET",
                        pinned,
                        headers={
                            "User-Agent": USER_AGENT,
                            "Accept-Encoding": "identity",
                            **request_headers,
                            "Host": host_header,
                        },
                        extensions={"sni_hostname": host},
                    ) as response:
                        if response.status_code in {301, 302, 303, 307, 308}:
                            location = response.headers.get("location")
                            if not location:
                                raise WebError("網址重新導向無效")
                            response_data = ("redirect", urljoin(url, location), "")
                        else:
                            if response.status_code >= 400:
                                raise WebError(f"網路服務回應狀態 {response.status_code}")
                            length = response.headers.get("content-length")
                            if length and length.isdigit() and int(length) > max_bytes:
                                raise WebError("網路回應超過大小限制")
                            encoding = response.headers.get("content-encoding", "identity").lower()
                            if encoding not in {"", "identity"}:
                                raise WebError("不支援的網路回應壓縮格式")
                            chunks = bytearray()
                            for chunk in response.iter_bytes():
                                if check:
                                    check()
                                if time.monotonic() - started > timeout * 2:
                                    raise WebError("網路讀取逾時")
                                chunks.extend(chunk)
                                if len(chunks) > max_bytes:
                                    raise WebError("網路回應超過大小限制")
                            response_data = ("ok", bytes(chunks), response.headers.get("content-type", ""))
                break
            except httpx.ConnectError as exc:
                last_error = exc
                continue
            except httpx.HTTPError as exc:
                raise WebError("無法連線到歌詞服務") from exc
        if response_data is None:
            raise WebError("無法連線到歌詞服務") from last_error
        kind, data, content_type = response_data
        if kind == "redirect":
            if redirect >= MAX_REDIRECTS:
                raise WebError("網址重新導向次數過多")
            next_url = str(data)
            old = urlsplit(url)
            new = urlsplit(next_url)
            if (old.scheme, old.netloc) != (new.scheme, new.netloc):
                # Never forward provider credentials to another origin.
                request_headers = {}
            url = next_url
            continue
        return data, content_type, url  # type: ignore[return-value]
    raise WebError("網址重新導向次數過多")


def decode(data: bytes, content_type: str = "") -> str:
    match = re.search(r"charset\s*=\s*[\"']?([\w-]+)", content_type, re.I)
    if not match:
        match = re.search(rb"charset\s*=\s*[\"']?([\w-]+)", data[:2048], re.I)  # type: ignore[assignment]
    charset = "utf-8"
    if match:
        value = match.group(1)
        charset = value.decode("ascii", "ignore") if isinstance(value, bytes) else value
    try:
        return data.decode(charset, errors="replace").lstrip("\ufeff")
    except LookupError:
        return data.decode("utf-8", errors="replace")


def get_json(url: str, **kwargs: Any) -> Any:
    data, content_type, _ = safe_get(url, **kwargs)
    try:
        return json.loads(decode(data, content_type))
    except (ValueError, UnicodeError) as exc:
        raise WebError("歌詞服務回傳格式不正確") from exc


LRC_TIME = re.compile(r"\[(\d{1,3}):(\d{2})(?:[.:](\d{1,3}))?\]")
WORD_TIME = re.compile(r"<\d{1,3}:\d{2}(?:[.:]\d{1,3})?>")


def parse_text(text: str) -> list[dict]:
    text = str(text or "")[:MAX_TEXT]
    offset_match = re.search(r"\[offset:\s*([+-]?\d+)\s*\]", text, re.I)
    offset = int(offset_match.group(1)) / 1000 if offset_match else 0.0
    rows: list[dict] = []
    has_lrc = bool(LRC_TIME.search(text))
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if re.fullmatch(r"\[[A-Za-z]+:.*\]", line) and not LRC_TIME.match(line):
            continue
        tags = list(LRC_TIME.finditer(line))
        if tags:
            content = WORD_TIME.sub("", LRC_TIME.sub("", line)).strip()
            for tag in tags:
                minutes, seconds, fraction = tag.groups()
                frac = float("0." + fraction) if fraction else 0.0
                start = max(0.0, int(minutes) * 60 + int(seconds) + frac - offset)
                rows.append({"start": start, "end": None, "text": content})
        elif not has_lrc:
            if re.fullmatch(r"\[(?:chorus|verse.*|bridge|intro|outro|副歌|主歌.*)\]", line, re.I):
                continue
            rows.append({"start": None, "end": None, "text": line})
    if has_lrc:
        rows.sort(key=lambda row: row["start"])
        for i, row in enumerate(rows):
            if i + 1 < len(rows):
                row["end"] = rows[i + 1]["start"]
        rows = [row for row in rows if row["text"]]
    return rows[:1000]


def plain_text(text: str) -> str:
    return "\n".join(row["text"] for row in parse_text(text))


def version_of(title: str, album: str = "") -> str:
    value = f"{title} {album}".lower()
    patterns = [
        ("instrumental", r"instrumental|karaoke|off.?vocal|カラオケ|伴奏"),
        ("tv", r"\btv\b|tv.?size|テレビサイズ|電視版"),
        ("live", r"\blive\b|ライブ|現場"),
        ("cover", r"\bcover\b|翻唱|歌ってみた"),
        ("remix", r"\bremix\b"),
        ("acoustic", r"\bacoustic\b"),
    ]
    for name, pattern in patterns:
        if re.search(pattern, value):
            return name
    return "original"


def remember(candidates: list[dict]) -> None:
    with _lock:
        for candidate in candidates:
            cid = candidate.get("id")
            if not cid:
                continue
            _cache[str(cid)] = deepcopy(candidate)
            _cache.move_to_end(str(cid))
        while len(_cache) > 300:
            _cache.popitem(last=False)


def cached(candidate_id: str) -> dict | None:
    with _lock:
        value = _cache.get(candidate_id)
        return deepcopy(value) if value else None


def lrclib_candidate(item: dict) -> dict | None:
    if not isinstance(item, dict) or not isinstance(item.get("id"), int):
        return None
    synced = item.get("syncedLyrics")
    plain = item.get("plainLyrics")
    synced = synced[:MAX_TEXT] if isinstance(synced, str) else ""
    plain = plain[:MAX_TEXT] if isinstance(plain, str) else ""
    text = plain_text(synced) if synced.strip() else plain.strip()
    if not text and not item.get("instrumental"):
        return None
    title = str(item.get("trackName") or item.get("name") or "")[:300]
    album = str(item.get("albumName") or "")[:300]
    return {
        "id": f"lrclib_{item['id']}",
        "title": title,
        "artist": str(item.get("artistName") or "")[:300],
        "duration": max(0.0, number(item.get("duration"))),
        "source": "lrclib",
        "url": f"https://lrclib.net/api/get/{item['id']}",
        "synced": bool(synced.strip() and LRC_TIME.search(synced)),
        "text": text,
        "synced_lyrics": synced,
        "album": album,
        "version": "instrumental" if item.get("instrumental") else version_of(title, album),
        "instrumental": bool(item.get("instrumental")),
    }


class _PageParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.skip = 0
        self.parts: list[str] = []
        self.json_parts: list[str] = []
        self.in_json = False
        self.stack: list[tuple[str, bool]] = []
        self.lyrics: list[str] = []
        self.links: list[dict] = []
        self.current_link: dict | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr = {k: v or "" for k, v in attrs}
        if tag == "script" and attr.get("type", "").lower() == "application/ld+json":
            self.in_json = True
            self.json_parts.append("")
        if tag in {"script", "style", "noscript", "nav", "footer", "header"}:
            self.skip += 1
        classes = (attr.get("class", "") + " " + attr.get("id", "")).lower()
        selected = any(flag for _, flag in self.stack) or bool(
            re.search(r"(?:^|\s)(?:lyrics?|lyric-body|lyrics-body|lrc|kashi)(?:$|\s)", classes)
        )
        if tag not in {"br", "hr", "img", "meta", "link", "input", "source", "wbr", "area", "base", "embed", "param", "track", "col"}:
            self.stack.append((tag, selected))
        if tag in {"br", "p", "div", "li", "tr", "h1", "h2", "h3"}:
            self._add("\n", selected)
        if tag == "a" and attr.get("href"):
            self.current_link = {"url": attr["href"], "title": "", "class": attr.get("class", "")}
            self.links.append(self.current_link)

    def handle_endtag(self, tag: str) -> None:
        if tag == "script":
            self.in_json = False
        if tag in {"script", "style", "noscript", "nav", "footer", "header"} and self.skip:
            self.skip -= 1
        if tag in {"p", "div", "li", "tr"}:
            self._add("\n", any(flag for _, flag in self.stack))
        for i in range(len(self.stack) - 1, -1, -1):
            if self.stack[i][0] == tag:
                del self.stack[i:]
                break
        if tag == "a":
            self.current_link = None

    def _add(self, data: str, selected: bool) -> None:
        if self.skip:
            return
        self.parts.append(data)
        if selected:
            self.lyrics.append(data)

    def handle_data(self, data: str) -> None:
        if self.in_json and self.json_parts:
            self.json_parts[-1] += data
        if self.current_link is not None:
            self.current_link["title"] += data
        self._add(data, any(flag for _, flag in self.stack))


def _clean_lines(text: str) -> str:
    lines = [re.sub(r"[ \t\r]+", " ", line).strip() for line in html.unescape(text).splitlines()]
    return "\n".join(line for line in lines if line)[:MAX_TEXT]


def extract_lyrics(data: bytes, content_type: str) -> str:
    text = decode(data, content_type)
    mime = content_type.split(";")[0].strip().lower()
    if mime == "application/json" or mime.endswith("+json"):
        try:
            payload = json.loads(text)
        except ValueError:
            return ""
        if isinstance(payload, dict):
            for key in ("syncedLyrics", "synced_lyrics", "plainLyrics", "lyrics", "text", "lrc"):
                value = payload.get(key)
                if isinstance(value, dict):
                    value = value.get("text") or value.get("lyrics")
                if isinstance(value, str) and value.strip():
                    return value[:MAX_TEXT]
        return ""
    if mime in {"text/plain", "text/lrc", "application/lrc", "application/x-lrc"}:
        return text[:MAX_TEXT]
    if mime and mime not in {"text/html", "application/xhtml+xml"}:
        return ""
    parser = _PageParser()
    parser.feed(text)

    def walk(value: Any) -> str:
        if isinstance(value, list):
            for child in value:
                found = walk(child)
                if found:
                    return found
        elif isinstance(value, dict):
            for key in ("lyrics", "lyric"):
                lyric = value.get(key)
                if isinstance(lyric, str) and lyric.strip():
                    return lyric[:MAX_TEXT]
                if isinstance(lyric, dict) and isinstance(lyric.get("text"), str):
                    return lyric["text"][:MAX_TEXT]
            for key in ("@graph", "recordingOf", "mainEntity"):
                if key in value:
                    found = walk(value[key])
                    if found:
                        return found
        return ""

    for block in parser.json_parts:
        try:
            found = walk(json.loads(block))
            if found:
                return found
        except ValueError:
            continue
    selected = _clean_lines("".join(parser.lyrics))
    if selected:
        return selected
    # Do not treat an arbitrary web page as song lyrics.
    return ""


def _web_id(url: str) -> str:
    return "web_" + hashlib.sha256(url.encode("utf-8")).hexdigest()[:24]


def _generic_candidate(item: dict, provider: str) -> dict | None:
    url = str(item.get("url") or item.get("link") or "")
    if not url.startswith(("http://", "https://")):
        return None
    try:
        parsed = urlsplit(url)
        if parsed.username or parsed.password or not parsed.hostname:
            return None
    except ValueError:
        return None
    synced = item.get("syncedLyrics") or item.get("synced_lyrics") or ""
    synced = synced[:MAX_TEXT] if isinstance(synced, str) else ""
    text = item.get("text") or item.get("lyrics") or item.get("plainLyrics") or ""
    text = text[:MAX_TEXT] if isinstance(text, str) else ""
    if synced:
        text = plain_text(synced)
    elif LRC_TIME.search(text):
        synced = text
        text = plain_text(text)
    title = str(item.get("title") or item.get("trackName") or "")[:300]
    return {
        "id": _web_id(url),
        "title": title,
        "artist": str(item.get("artist") or item.get("artistName") or "")[:300],
        "duration": max(0.0, number(item.get("duration"))),
        "source": provider,
        "url": url,
        "synced": bool(synced),
        "text": text,
        "synced_lyrics": synced,
        "album": str(item.get("album") or "")[:300],
        "version": version_of(title),
        "instrumental": bool(item.get("instrumental", False)),
    }


def search_config(config: dict | None = None) -> dict:
    config = config or {}
    settings = config.get("lyrics_search") or config.get("auto_lyrics") or {}
    settings = dict(settings) if isinstance(settings, dict) else {}
    if not settings.get("search_url") and os.environ.get("AUTO_AMV_LYRICS_SEARCH_URL"):
        settings["search_url"] = os.environ["AUTO_AMV_LYRICS_SEARCH_URL"]
    return settings


def _general_search(query: str, config: dict | None, check: Callable | None) -> list[dict]:
    settings = search_config(config)
    endpoint = str(settings.get("search_url") or "")
    provider = str(settings.get("provider") or "json").lower()
    key = str(settings.get("api_key") or os.environ.get("AUTO_AMV_LYRICS_SEARCH_KEY") or "")
    headers: dict[str, str] = {}
    if not endpoint:
        return []
    term = (query + " lyrics")[:200]
    if "{query}" in endpoint:
        url = endpoint.replace("{query}", quote(term, safe=""))
        params = None
    else:
        url = endpoint
        params = {str(settings.get("query_param") or "q"): term}
        if provider == "searxng":
            params["format"] = "json"
    if key:
        if provider == "brave":
            headers["X-Subscription-Token"] = key
        else:
            headers["Authorization"] = f"Bearer {key}"
    data, content_type, _ = safe_get(url, params=params, headers=headers, check=check)
    if provider == "duckduckgo":
        parser = _PageParser()
        parser.feed(decode(data, content_type))
        items = []
        from urllib.parse import parse_qs

        for link in parser.links:
            if "result__a" not in link["class"].split():
                continue
            target = urljoin(endpoint, link["url"])
            redirected = parse_qs(urlsplit(target).query).get("uddg")
            if redirected:
                target = redirected[0]
            items.append({"url": target, "title": link["title"]})
    else:
        try:
            payload = json.loads(decode(data, content_type))
        except ValueError as exc:
            raise WebError("一般網路搜尋回傳格式不正確") from exc
        if isinstance(payload, list):
            items = payload
        elif isinstance(payload, dict):
            items = payload.get("results") or payload.get("candidates") or payload.get("items") or []
            if not items and isinstance(payload.get("web"), dict):
                items = payload["web"].get("results") or []
        else:
            items = []
    result = []
    for item in items[:8] if isinstance(items, list) else []:
        if check:
            check()
        if not isinstance(item, dict):
            continue
        candidate = _generic_candidate(item, provider if provider != "json" else "web")
        if candidate is None:
            continue
        if not candidate["text"]:
            try:
                candidate = fetch_candidate(candidate, check=check)
            except WebError:
                continue
        if candidate.get("text"):
            result.append(candidate)
    return result


def _similarity(a: str, b: str) -> float:
    from difflib import SequenceMatcher

    a, b = normalize(a), normalize(b)
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    return SequenceMatcher(None, a, b, autojunk=False).ratio()


def search(
    query: str,
    title: str = "",
    artist: str = "",
    duration: float = 0,
    *,
    config: dict | None = None,
    check: Callable | None = None,
) -> list[dict]:
    query = str(query or "").strip()[:160]
    title = str(title or "").strip()[:160]
    artist = str(artist or "").strip()[:160]
    term = query or " ".join(x for x in (title, artist) if x)
    if not term:
        return []
    candidates: dict[str, dict] = {}
    errors: list[Exception] = []

    def add(items: list[dict]) -> None:
        for item in items:
            if item:
                candidates[item["id"]] = item

    def lrclib(params: dict) -> None:
        try:
            data = get_json("https://lrclib.net/api/search", params=params, check=check)
            if not isinstance(data, list):
                raise WebError("LRCLIB 回傳格式不正確")
            add([c for item in data[:30] if (c := lrclib_candidate(item)) is not None])
        except WebError as exc:
            errors.append(exc)

    if title and (not query or normalize(query) in {normalize(title), normalize(f"{title} {artist}"), normalize(f"{artist} {title}")}):
        params = {"track_name": title}
        if artist:
            params["artist_name"] = artist
        lrclib(params)
        if not candidates and not errors:
            lrclib({"q": title})
    else:
        lrclib({"q": term})

    settings = search_config(config)
    if settings.get("search_url") and (not candidates or settings.get("always_search")):
        try:
            add(_general_search(term, config, check))
        except WebError as exc:
            errors.append(exc)

    if not candidates and errors:
        raise WebError("歌詞搜尋暫時無法使用") from errors[0]

    def rank(candidate: dict) -> float:
        score = _similarity(title or term, candidate["title"])
        if query and not title:
            lyric = normalize(candidate.get("text") or "")
            if normalize(query) and normalize(query) in lyric:
                score = max(score, 0.95)
        if artist:
            score += 0.35 * _similarity(artist, candidate["artist"])
        if duration and candidate["duration"]:
            score += 0.3 * max(0.0, 1.0 - abs(duration - candidate["duration"]) / max(duration, 30))
        if candidate["synced"]:
            score += 0.08
        return score

    result = sorted(candidates.values(), key=rank, reverse=True)[:20]
    remember(result)
    return deepcopy(result)


def fetch_candidate(candidate: dict | str, *, check: Callable | None = None) -> dict:
    if isinstance(candidate, str):
        cid = candidate
        found = cached(cid)
        if found is not None:
            candidate = found
        elif re.fullmatch(r"lrclib_\d+", cid):
            data = get_json(f"https://lrclib.net/api/get/{cid.split('_', 1)[1]}", check=check)
            parsed = lrclib_candidate(data)
            if parsed is None:
                raise WebError("找不到這份歌詞")
            remember([parsed])
            return parsed
        else:
            raise WebError("找不到這份歌詞候選，請重新搜尋")
    result = deepcopy(candidate)
    if result.get("text"):
        return result
    url = str(result.get("url") or "")
    data, content_type, _ = safe_get(url, check=check)
    extracted = extract_lyrics(data, content_type)
    if extracted:
        if LRC_TIME.search(extracted):
            result["synced"] = True
            result["synced_lyrics"] = extracted
            result["text"] = plain_text(extracted)
        else:
            result["text"] = extracted.strip()[:MAX_TEXT]
    remember([result])
    return result
