"""Additional lyric sources, title matching, and cleanup of fetched lyrics."""
from __future__ import annotations

import base64
import binascii
import html
import logging
import os
import re
import threading
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor, wait
from contextvars import copy_context
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from html.parser import HTMLParser
from typing import Any, Callable
from urllib.parse import quote, urlsplit

from auto_amv.pipeline import auto_lyrics_web as web

logger = logging.getLogger(__name__)

HAN = r"\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff々〆"
KANA = r"\u3041-\u3096\u30a1-\u30fa"
TIMEOUT = 8.0
BUDGET = 18.0
COOLDOWN = 300.0
PER_SOURCE = 3

# ---------------------------------------------------------------- matching

_BRACKETS = re.compile(r"\(([^()]*)\)|\[([^\[\]]*)\]|【([^【】]*)】|〔([^〔〕]*)〕|<([^<>]*)>")
_NOISE = re.compile(
    r"official|music\s*video|lyric|歌詞|歌词|\bmv\b|\bpv\b|full\s*(?:ver|size|version)|フル|"
    r"tv\s*(?:size|ver|edit|サイズ|アニメ)|アニメ|anime|テレビ|主題歌|片[头頭尾]曲|"
    r"オープニング|エンディング|挿入歌|opening|ending|theme|\bop\b|\bed\b|feat|ft\.|\bcv\b|c\.v\.|翻自|翻唱|"
    r"cover|歌ってみた|remaster|ver\.?$|version|edit$|size$|サイズ|^from\b|prod\.|中日|中字|字幕|高音質|"
    r"\bhd\b|\b4k\b|320k|kbps|flac|mp3|original|原曲|\blive\b|remix|acoustic|instrumental|\binst\b|short|"
    r"ゲーム|game|映画|劇場版|ドラマ|\bcm\b|^with\b|完整版|動態|动态|动画|動畫|主题曲|插曲",
    re.I,
)
_FEAT = re.compile(r"\s+(?:feat\.?|ft\.|featuring)\s+.*$", re.I)


def _nfkc(text: Any) -> str:
    value = unicodedata.normalize("NFKC", str(text or ""))
    return re.sub(r"[\u200b-\u200f\u2060\ufeff]", "", value).strip()


def _script(text: str) -> str:
    if re.search(f"[{KANA}]", text):
        return "ja"
    if re.search(r"[\uac00-\ud7af]", text):
        return "ko"
    if re.search(f"[{HAN}]", text):
        return "han"
    if re.search(r"[A-Za-z]", text):
        return "latin"
    return ""


def _split_title(title: str) -> tuple[str, list[str]]:
    """Separate the core title from bracketed aliases and decorations."""
    value = _nfkc(title)
    aliases: list[str] = []

    def drop(match: re.Match) -> str:
        inner = next((g for g in match.groups() if g is not None), "").strip()
        outside = value[:match.start()] + value[match.end():]
        if not web.normalize(outside):
            return match.group(0)
        if inner and not _NOISE.search(inner):
            a, b = _script(outside), _script(inner)
            if a and b and a != b:
                aliases.append(inner)
            elif len(web.normalize(inner)) < 2:
                pass
            else:
                return match.group(0)
        return " "

    core = _BRACKETS.sub(drop, value)
    core = _FEAT.sub("", core)
    core = re.sub(r"\s+[-–—]\s*(?:from|tv|anime|live|remaster|.*(?:ver|version|edit|size|mix)).*$", "", core, flags=re.I)
    core = re.sub(r"\s*[~〜～][^~〜～]{0,40}(?:ver|version|size|サイズ|mix|edit)[^~〜～]*[~〜～]?\s*$", "", core, flags=re.I)
    core = re.sub(r"\s+(?:official\s+)?(?:music\s+video|lyric\s+video|mv|full\s*(?:ver\.?|size|version))\s*$", "", core, flags=re.I)
    core = re.sub(r"\s+", " ", core).strip(" -–—|/")
    return core or value, aliases


def clean_title(title: str) -> str:
    return _split_title(title)[0]


def title_variants(title: str) -> list[str]:
    """Plausible titles hidden in a tag or a video-style file name, most likely first."""
    value = _nfkc(title)
    if not value:
        return []
    value = re.sub(r"^\s*(?:\d{1,2}[-.])?\d{1,3}\s*[._)\-]\s*(?=\D)", "", value) or value
    found: list[str] = []

    def add(item: str) -> None:
        item = item.strip(" -–—|/・")
        if web.normalize(item) and all(web.normalize(item) != web.normalize(x) for x in found):
            found.append(item[:120])

    quoted = re.findall(r"[「『]([^「」『』]{1,80})[」』]", value)
    core, aliases = _split_title(value)
    if quoted and web.normalize(quoted[0]) != web.normalize(core):
        add(clean_title(quoted[-1] if re.search(r"アニメ|主題歌|OP|ED", value) else quoted[0]))
    add(core)
    for alias in aliases:
        add(alias)
    parts = [p for p in re.split(r"\s+[-–—/|]\s+|\s*[|/]\s*|\s+[-–—]|[-–—]\s+", core) if web.normalize(p)]
    if len(parts) == 2:
        add(parts[1])
        add(parts[0])
    return found[:4]


def artist_variants(artist: str) -> list[str]:
    value = _nfkc(artist)
    if not value:
        return []
    found: list[str] = []

    def add(item: str) -> None:
        item = re.sub(r"^\s*(?:(?:cv|c\.v\.?|vo|vocal|歌|唄)\s*[:.]\s*|cv\s+)", "", item.strip(), flags=re.I).strip()
        if web.normalize(item) and all(web.normalize(item) != web.normalize(x) for x in found):
            found.append(item[:120])

    inner = [next(g for g in m.groups() if g is not None) for m in _BRACKETS.finditer(value)]
    outer = _BRACKETS.sub(" ", value)
    split = r"\s*(?:[,、/&;×]|\s+(?:feat\.?|ft\.|featuring|x|with|and)\s+|\bfeat\.)\s*"
    outer_parts = [p for p in re.split(split, outer, flags=re.I) if p.strip()]
    for part in outer_parts[:3]:
        add(part)
    for part in inner[:3]:
        for piece in re.split(split, part, flags=re.I)[:2]:
            add(piece)
    return found[:5]


def _ratio(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    return SequenceMatcher(None, a, b, autojunk=False).ratio()


def _fold(text: str) -> str:
    return "".join(chr(ord(c) - 0x60) if "\u30a1" <= c <= "\u30f6" else c for c in web.normalize(text))


def title_score(wanted: str, found: str, aliases: list[str] | None = None) -> float:
    if not wanted or not found:
        return 0.0
    if web.normalize(wanted) == web.normalize(found):
        return 1.0
    core, extra = _split_title(found)
    options = [_fold(x) for x in [found, core, *extra, *(aliases or [])] if x]
    best = 0.0
    for index, variant in enumerate(title_variants(wanted)):
        key = _fold(variant)
        weight = 1.0 if index == 0 else 0.95
        for option in options:
            score = _ratio(key, option)
            short, long = sorted((key, option), key=len)
            if len(short) >= 4 and short in long and len(short) * 2 >= len(long):
                score = max(score, 0.6 + 0.3 * len(short) / len(long))
            best = max(best, score * weight)
    return best


def artist_score(wanted: str, found: str) -> float:
    a, b = _fold(wanted), _fold(found)
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    best = _ratio(a, b)
    left, right = [_fold(x) for x in artist_variants(wanted)], [_fold(x) for x in artist_variants(found)]
    for x in left:
        for y in right:
            if x == y:
                return 0.95
            short, long = sorted((x, y), key=len)
            if len(short) >= 2 and short in long and (len(short) >= 3 or _script(short) != "latin"):
                best = max(best, 0.85)
            best = max(best, _ratio(x, y))
    return best


def usable(candidate: dict) -> bool:
    if candidate.get("instrumental") or not str(candidate.get("text") or "").strip():
        return False
    return web.version_of(str(candidate.get("title") or "")) != "instrumental"


# ---------------------------------------------------------------- cleanup

_CREDIT = re.compile(
    r"^\s*[\[(【]?(?:作[词詞]|作[词詞]人|[词詞]作?|填[词詞]|作曲|作[词詞]作曲|作[词詞][/・&、]\s*作曲|曲|"
    r"[编編]曲|[编編][编編]?曲人|[制製]作人?|[制製]作|制作公司|出品人?|出品公司|出品|监制|監製|混音|混音师|母带|"
    r"母带工程师|录音|錄音|和声|合声|和聲|和音|和声编写|吉他|贝斯|貝斯|鼓|弦乐|钢琴|演唱|原唱|原曲|翻唱|歌|唄|歌手|"
    r"制谱|製譜|艺术家|藝術家|artist|album|title|song|track|翻译|翻譯|translat(?:ed by|ion|or)|"
    r"后期|後期|统筹|統籌|企划|企劃|策划|发行|發行|OP|SP|ISRC|LRC|歌词|歌詞|字幕|"
    r"lyrics?(?:\s*by)?|lyricist|written\s*by|composed\s*by|composer|music(?:\s*by)?|arranged\s*by|"
    r"arranger|arrangement|produced\s*by|producer|mixed\s*by|mixing|mastered\s*by|mastering|vocals?|"
    r"词曲|詞曲|歌[:：])\s*[\]】)]?\s*[:：]",
    re.I,
)
_CREDIT_LOOSE = re.compile(
    r"^\s*(?:[^:：\n]{1,20}?(?:[师師]|工程|制作人|製作人|出品人|监制人|编写|设计|設計|助理|录音室|錄音室|录音棚|公司|\sby|engineer)"
    r"|[^:：\n]{0,12}(?:混音|母带|母帶|录音|錄音|和声|合声|和聲|监制|監製|制作|製作|出品|发行|發行|吉他|贝斯|键盘|鍵盤|弦乐|统筹|企划|策划|宣发|版权)[^:：\n]{0,16})\s*[:：]",
    re.I)
_PLACEHOLDER = re.compile(
    r"纯音乐.{0,4}请欣赏|純音樂.{0,4}請欣賞|此歌曲为没有填词的纯音乐|没有填词|暂无歌词|暫無歌詞|歌词贡献者|歌詞貢獻者|"
    r"未经著作权人|未经许可|TME享有|酷狗音乐|QQ音乐|网易云音乐|以下歌词翻译|翻译作品的著作权"
)
_SECTION = re.compile(
    r"^(?:[\[(【]\s*(?:pre[- ]?chorus|post[- ]?chorus|chorus|verse|bridge|intro|outro|hook|refrain|interlude|"
    r"instrumental|rap|副歌|主歌|间奏|間奏|前奏|尾奏|サビ|[ABC]メロ|大サビ)\s*\d*\s*(?:[:：][^\])】]*)?[\])】]"
    r"|(?:intro|outro|interlude|instrumental|间奏|間奏)\s*[:：]?|(?:verse|chorus|pre[- ]?chorus|bridge|hook)\s*\d*\s*[:：])$",
    re.I,
)
_READING = re.compile(rf"\[?([{HAN}]+)\]?[(（]([{KANA}ー]{{1,16}})[)）]")
_TAGS = re.compile(r"^((?:\[\d{1,3}:\d{2}(?:[.:]\d{1,3})?\])+)")


def _tidy(line: str) -> str:
    line = re.sub(r"[\u200b-\u200f\u2060\ufeff]", "", line).replace("\xa0", " ")
    return re.sub(r"[ \t]+", " ", line).strip()


def _is_header(line: str, title: str, artist: str) -> bool:
    key = _fold(line)
    if not key:
        return False
    core = _fold(clean_title(title)) if title else ""
    if not core or core not in key:
        return False
    if re.search(r"\s[-–—]\s|[-–—/]", line):
        names = [_fold(x) for x in artist_variants(artist)]
        if any(n and n in key for n in names) or (re.search(r"\s[-–—]\s", line) and len(key) <= len(core) + 40):
            return True
    return False


def clean_lyrics(text: str, title: str = "", artist: str = "") -> tuple[str, dict[str, dict[str, str]]]:
    """Drop credits and placeholders; move inline readings such as 瞳(め) aside."""
    text = re.sub(r"\[(\d{1,3}:\d{2}(?:[.:]\d{1,3})?)-\d+\]", r"[\1]", str(text or "")[:web.MAX_TEXT])
    synced = bool(web.LRC_TIME.search(text))
    readings: dict[str, dict[str, str]] = {}
    rows: list[tuple[str, str]] = []
    for raw in text.splitlines():
        raw = raw.strip()
        if not raw:
            continue
        if synced:
            match = _TAGS.match(raw)
            if not match:
                if re.fullmatch(r"\[offset:\s*[+-]?\d+\s*\]", raw, re.I):
                    rows.append((raw, "\0"))
                continue
            rows.append((match.group(1), _tidy(web.WORD_TIME.sub("", raw[match.end():]))))
        else:
            if re.fullmatch(r"\[[A-Za-z]+:.*\]", raw):
                continue
            rows.append(("", _tidy(raw)))

    japanese = len(re.findall(f"[{KANA}]", text)) >= 10
    content = [line for _, line in rows if line and line != "\0"]
    # Without metadata, an "artist - title" line followed by credits is still a header.
    bare_header = (not title and len(content) > 1 and " - " in content[0] and bool(_CREDIT.match(content[1])))
    out: list[str] = []
    seen = 0
    for tag, line in rows:
        if line == "\0":
            out.append(tag)
            continue
        if line:
            if bare_header:
                bare_header = False
                continue
            if _PLACEHOLDER.search(line) or _SECTION.match(line) or re.fullmatch(r"\[[^\]]{1,60}\]", line):
                continue
            if _CREDIT.match(line):
                continue
            if seen < 12 and (_CREDIT_LOOSE.match(line) or (seen == 0 and _is_header(line, title, artist))):
                continue
            if not web.normalize(line) and not re.search(r"[?!？！]", line):
                continue
            seen += 1
            if japanese and _READING.search(line):
                found = {m.group(1): m.group(2) for m in _READING.finditer(line)}
                line = _READING.sub(r"\1", line)
                readings.setdefault(line, {}).update(found)
        elif not synced:
            continue
        out.append(tag + line)
    result = "\n".join(out)
    if not web.parse_text(result):
        return "", {}
    return result, readings


def fill(candidate: dict, text: str) -> dict:
    cleaned, readings = clean_lyrics(text, candidate.get("title", ""), candidate.get("artist", ""))
    synced = bool(cleaned and web.LRC_TIME.search(cleaned))
    candidate["synced"] = synced
    candidate["synced_lyrics"] = cleaned if synced else ""
    candidate["text"] = web.plain_text(cleaned) if cleaned else ""
    if readings:
        candidate["readings"] = readings
    if not candidate.get("duration") and synced:
        last = web.parse_text(cleaned)[-1]["start"]
        candidate["lyrics_end"] = round(last, 1)
    return candidate


def _candidate(cid: str, source: str, title: Any, artist: Any, url: str, duration: float = 0, album: Any = "",
               aliases: list | None = None) -> dict:
    title, artist, album = _tidy(html.unescape(str(title or "")))[:300], _tidy(html.unescape(str(artist or "")))[:300], _tidy(str(album or ""))[:300]
    version = web.version_of(title, album)
    if re.search(r"翻自|翻唱|cover|歌ってみた", f"{title} {album}", re.I) and version == "original":
        version = "cover"
    item = {
        "id": cid, "title": title, "artist": artist, "duration": max(0.0, float(duration or 0)),
        "source": source, "url": url, "synced": False, "text": "", "synced_lyrics": "",
        "album": album, "version": version, "instrumental": False,
    }
    if aliases:
        item["_aliases"] = [str(a) for a in aliases if a][:8]
    return item


# ---------------------------------------------------------------- page extraction

_VOID = {"br", "hr", "img", "meta", "link", "input", "source", "wbr", "area", "base", "embed", "param", "track", "col"}
_SKIP = {"script", "style", "noscript", "nav", "footer", "header", "aside", "form", "button", "select", "rt", "rp",
         "svg", "template", "iframe", "head", "title", "textarea"}
_BLOCK = {"p", "div", "li", "tr", "td", "section", "article", "main", "table", "ul", "ol", "pre", "blockquote",
          "h1", "h2", "h3", "h4", "h5", "h6", "dl", "dd", "dt"}
_GOOD = re.compile(r"lyric|kashi|lrc|geci|song-?text|songtext|verse|歌詞|歌词", re.I)
_BAD = re.compile(r"comment|related|rank|menu|nav|sidebar|footer|header|share|sns|search|list|title|info|meta|"
                  r"trans|romaji|recommend|breadcrumb|tag|ad[s_-]|banner|widget|credit|writer|artist", re.I)


class _Node:
    __slots__ = ("tag", "label", "children", "parent", "hidden", "marked")

    def __init__(self, tag: str, label: str = "", parent: "_Node | None" = None):
        self.tag, self.label, self.parent = tag, label, parent
        self.children: list = []
        self.hidden = self.marked = False


class _Tree(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.root = self.node = _Node("root")
        self.nodes: list[_Node] = []
        self.depth = 0
        self.title = ""
        self.in_title = False

    def handle_starttag(self, tag, attrs):
        if tag == "title":
            self.in_title = True
        if tag == "br":
            self.node.children.append("\n")
            return
        if tag in _VOID or self.depth > 200:
            return
        if tag in {"p", "li", "tr", "td"} and self.node.tag == tag:
            self.handle_endtag(tag)
        attr = {k: v or "" for k, v in attrs}
        classes = attr.get("class", "").split()
        node = _Node(tag, f"{attr.get('id', '')} {attr.get('class', '')} {attr.get('data-lyrics-container', '')}".strip(), self.node)
        style = attr.get("style", "").replace(" ", "").lower()
        node.hidden = (tag in _SKIP or "display:none" in style or "rt" in classes or "line-number" in classes
                       or "hidden" in attr)
        node.marked = "lyric" in attr.get("itemprop", "").lower() or attr.get("data-lyrics-container") == "true"
        self.node.children.append(node)
        self.nodes.append(node)
        self.node = node
        self.depth += 1

    def handle_endtag(self, tag):
        if tag == "title":
            self.in_title = False
        node = self.node
        while node is not self.root and node.tag != tag:
            node = node.parent
        if node is self.root:
            return
        while self.node is not node.parent:
            self.node = self.node.parent
            self.depth -= 1

    def handle_data(self, data):
        if self.in_title:
            self.title += data
        if self.node.tag != "pre":
            data = re.sub(r"\s*\n\s*", " ", data)
        self.node.children.append(data)


def _text(node: _Node, stats: dict | None = None, link: bool = False) -> str:
    parts = []
    for child in node.children:
        if isinstance(child, str):
            parts.append(child)
            if link and stats is not None:
                stats["link"] += len(child.strip())
        elif not child.hidden:
            inner = _text(child, stats, link or child.tag == "a")
            parts.append(f"\n{inner}\n" if child.tag in _BLOCK else inner)
    return "".join(parts)


def _lines(text: str) -> list[str]:
    return [line for line in (_tidy(x) for x in text.splitlines()) if line]


def _visible(node: _Node) -> bool:
    while node is not None:
        if node.hidden:
            return False
        node = node.parent
    return True


def page_title(page: str) -> str:
    match = re.search(r"<title[^>]*>(.*?)</title>", page, re.S | re.I)
    return _tidy(html.unescape(match.group(1)))[:300] if match else ""


def guess_lyrics(page: str) -> str:
    """Find the block of an unknown page that most looks like lyrics."""
    tree = _Tree()
    try:
        tree.feed(page[:1_500_000])
    except Exception:
        return ""
    marked = [n for n in tree.nodes if n.marked and _visible(n)]
    if marked:
        text = "\n".join(line for n in marked for line in _lines(_text(n)))
        if len(text) >= 40:
            return text
    best, best_score, best_node = "", 0.0, None
    for node in tree.nodes[:6000]:
        if node.tag not in {"div", "p", "td", "section", "article", "pre", "blockquote", "dd", "span"}:
            continue
        named = bool(_GOOD.search(node.label)) and not _BAD.search(node.label)
        breaks = sum(1 for c in node.children if c == "\n" or (isinstance(c, _Node) and c.tag in {"p", "div", "span"}))
        if not named and breaks < 6 and node.tag != "pre":
            continue
        if not _visible(node):
            continue
        stats = {"link": 0}
        lines = _lines(_text(node, stats))
        total = sum(len(x) for x in lines)
        if len(lines) < (3 if named else 8) or total < (20 if named else 120) or total > 12000:
            continue
        if stats["link"] > total * 0.2:
            continue
        average = total / len(lines)
        if not named and not 5 <= average <= 70:
            continue
        score = min(len(lines), 80) + (60 if named else 0)
        score -= sum(1 for x in lines if len(x) > 100) * 4
        score -= 10 * len([c for c in node.children if isinstance(c, _Node) and c.tag in {"h1", "h2", "h3", "table", "ul"}])
        inside = False
        parent = node.parent
        while parent is not None and best_node is not None:
            if parent is best_node:
                inside = True
                break
            parent = parent.parent
        # Prefer the innermost block when an outer wrapper adds little.
        if score > best_score + 0.5 or (inside and score >= best_score - 6 and total >= len(best) * 0.8):
            best, best_score, best_node = "\n".join(lines), max(score, best_score), node
    return best


# ---------------------------------------------------------------- sources

@dataclass
class Query:
    title: str = ""
    artist: str = ""
    duration: float = 0.0
    fragment: str = ""
    language: str = ""
    check: Callable | None = None
    deadline: float = 0.0
    titles: list[str] = field(default_factory=list)
    artists: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.titles = title_variants(self.title)
        self.artists = artist_variants(self.artist)

    @property
    def main(self) -> str:
        return self.titles[0] if self.titles else ""

    @property
    def singer(self) -> str:
        return self.artists[0] if self.artists else ""

    def tick(self) -> None:
        if self.check:
            self.check()
        if self.deadline and time.monotonic() > self.deadline:
            raise web.WebError("歌詞搜尋逾時")

    def json(self, url: str, params: dict | None = None, headers: dict | None = None) -> Any:
        self.tick()
        return web.get_json(url, params=params, headers=headers, check=self.tick, timeout=TIMEOUT)

    def page(self, url: str, params: dict | None = None) -> str:
        self.tick()
        try:
            data, kind, _ = web.safe_get(url, params=params, check=self.tick, timeout=TIMEOUT)
        except web.WebError as exc:
            if getattr(exc, "status", 0) == 404:
                return ""
            raise
        return web.decode(data, kind)

    def rank(self, item: dict) -> float:
        return rank(item, self.title, self.artist, self.duration)


def rank(item: dict, title: str, artist: str, duration: float) -> float:
    score = title_score(title, item.get("title") or "", item.get("_aliases"))
    if title and not artist and score < 0.9 and _mixed(_fold(title), item):
        # A free-form query often mixes the title and the artist.
        score = 1.2
    if artist:
        score += 0.35 * artist_score(artist, item.get("artist") or "")
    length = web.number(item.get("duration"))
    if duration and length:
        score += 0.3 * max(0.0, 1.0 - abs(duration - length) / max(duration, 30))
    elif duration:
        end = web.number(item.get("lyrics_end"))
        score += 0.0 if end > duration + 10 else 0.2
    if item.get("synced"):
        score += 0.08
    version = item.get("version") or "original"
    if version != "original" and version != web.version_of(title):
        score -= 0.06 if version == "cover" else 0.04
    score += _TRUST.get(item.get("source") or "", 0.0)
    return score


_TRUST = {"lrclib": 0.06, "utanet": 0.05, "jlyric": 0.04, "utaten": 0.04, "vocadb": 0.04, "qqmusic": 0.03,
          "kugou": 0.02, "netease": 0.02, "lyricsovh": -0.1}


def _mixed(key: str, item: dict) -> bool:
    core = _fold(clean_title(item.get("title") or ""))
    return len(core) >= 2 and core in key and any(
        len(n) >= 2 and n in key for n in (_fold(x) for x in artist_variants(item.get("artist") or "")))


def _pick(query: Query, items: list[dict], limit: int = PER_SOURCE) -> list[dict]:
    items = [i for i in items if i["title"] and i["version"] != "instrumental"
             and not re.search(r"\binst\b|纯音乐|純音樂|オルゴール|music box|ピアノver|piano ver|8bit|DJ版|伴奏", i["title"], re.I)]
    if query.fragment:
        return items[:limit + 1]
    scored = [(title_score(query.title, i["title"], i.get("_aliases")), i) for i in items]
    floor = 0.85 if any(s >= 0.95 for s, _ in scored) else 0.7
    if not query.artist:
        key = _fold(query.title)
        scored = [(max(s, 0.95) if _mixed(key, i) else s, i) for s, i in scored]
        floor = 0.85 if any(s >= 0.95 for s, _ in scored) else 0.7
    kept = [i for s, i in scored if s >= floor]
    kept.sort(key=query.rank, reverse=True)
    result, seen = [], set()
    for item in kept:
        key = (_fold(clean_title(item["title"])), _fold(item["artist"]), round(item["duration"] / 5))
        if key in seen:
            continue
        seen.add(key)
        result.append(item)
        if len(result) >= limit:
            break
    return result


def _load(query: Query, items: list[dict], loader: Callable[[Query, dict], str]) -> list[dict]:
    result = []
    for item in items:
        cached = web.cached(item["id"])
        if cached and cached.get("text"):
            result.append({**cached, **({"_aliases": item["_aliases"]} if "_aliases" in item else {})})
            continue
        try:
            fill(item, loader(query, item))
        except web.WebError:
            if result or (query.deadline and time.monotonic() > query.deadline):
                break
            continue
        if len(web.normalize(item["text"])) >= 20:
            item.pop("_ref", None)
            if not query.fragment or contains_fragment(item["text"], query.fragment):
                result.append(item)
    return result


def contains_fragment(text: str, fragment: str) -> bool:
    """Fuzzy check, since a recognized fragment usually has a few wrong characters."""
    key, body = _fold(fragment), _fold(text)
    if not key or key in body:
        return True
    width = 3 if key.isascii() else 2
    grams = {key[i:i + width] for i in range(len(key) - width + 1)}
    if not grams:
        return False
    size = len(key) + len(key) // 2
    step = max(1, len(key) // 3)
    for start in range(0, max(1, len(body) - len(key) // 2), step):
        window = body[start:start + size]
        if sum(g in window for g in grams) >= len(grams) * 0.7:
            return True
    return False


def _dict(value: Any) -> dict:
    return value if isinstance(value, dict) else {}


def _list(value: Any) -> list:
    return [v for v in value if isinstance(v, dict)] if isinstance(value, list) else []


def _strip_tags(value: str) -> str:
    return _tidy(html.unescape(re.sub(r"<[^>]+>", "", value or "")))


def _first(pattern: str, text: str) -> str:
    match = re.search(pattern, text, re.S)
    return match.group(1) if match else ""


def _br_lines(fragment: str) -> str:
    fragment = re.sub(r"\s*\n\s*", " ", fragment)
    fragment = re.sub(r"<br\s*/?>|</(?:p|div)>", "\n", fragment, flags=re.I)
    return html.unescape(re.sub(r"<[^>]+>", "", fragment))


# NetEase Cloud Music
def _netease_load(query: Query, item: dict) -> str:
    data = _dict(query.json("https://music.163.com/api/song/lyric",
                            {"id": item["id"].split("_", 1)[1], "lv": -1, "kv": -1, "tv": -1}))
    if data.get("nolyric") or data.get("pureMusic") or data.get("uncollected"):
        return ""
    return str(_dict(data.get("lrc")).get("lyric") or "")


def _netease(query: Query) -> list[dict]:
    def find(term: str, kind: int) -> list[dict]:
        data = _dict(query.json("https://music.163.com/api/search/get", {"s": term, "type": kind, "limit": 15, "offset": 0}))
        if data.get("code") not in (200, None):
            raise web.WebError("網易雲音樂暫時無法使用")
        items = []
        for song in _list(_dict(data.get("result")).get("songs")):
            if not isinstance(song.get("id"), int):
                continue
            aliases = [a for key in ("alias", "transNames") if isinstance(song.get(key), list) for a in song[key]]
            items.append(_candidate(
                f"netease_{song['id']}", "netease", song.get("name"),
                ", ".join(str(a.get("name") or "") for a in _list(song.get("artists"))[:5]),
                f"https://music.163.com/#/song?id={song['id']}",
                web.number(song.get("duration")) / 1000, _dict(song.get("album")).get("name"), aliases))
        return items

    if query.fragment:
        return _load(query, _pick(query, find(query.fragment, 1006)), _netease_load)
    items = find(f"{query.main} {query.singer}".strip(), 1)
    if query.singer and not any(title_score(query.title, i["title"], i.get("_aliases")) >= 0.9
                                and artist_score(query.artist, i["artist"]) >= 0.8 for i in items):
        items += find(query.main, 1)
    return _load(query, _pick(query, items), _netease_load)


# KuGou
def _kugou_load(query: Query, item: dict) -> str:
    _, cid, ref = item["id"].split("_", 2)
    data = _dict(query.json("https://lyrics.kugou.com/download",
                            {"ver": 1, "client": "pc", "id": cid, "accesskey": ref, "fmt": "lrc", "charset": "utf8"}))
    try:
        return base64.b64decode(str(data.get("content") or "")).decode("utf-8-sig", "replace")
    except (binascii.Error, ValueError):
        return ""


def _kugou(query: Query) -> list[dict]:
    data = _dict(query.json("https://mobiles.kugou.com/api/v3/search/song",
                            {"format": "json", "keyword": query.main, "page": 1, "pagesize": 15}))
    songs = []
    for song in _list(_dict(data.get("data")).get("info")):
        if not re.fullmatch(r"[0-9a-fA-F]{32}", str(song.get("hash") or "")):
            continue
        item = _candidate("", "kugou", song.get("songname"), song.get("singername"), "",
                          web.number(song.get("duration")), song.get("album_name"))
        item["_ref"] = song["hash"]
        songs.append(item)
    found = []
    for song in _pick(query, songs, 2):
        data = _dict(query.json("https://lyrics.kugou.com/search", {
            "ver": 1, "man": "yes", "client": "pc", "keyword": f"{song['artist']} - {song['title']}",
            "duration": int(song["duration"] * 1000), "hash": song["_ref"]}))
        for entry in _list(data.get("candidates"))[:1]:
            cid, ref = str(entry.get("id") or ""), str(entry.get("accesskey") or "")
            if not re.fullmatch(r"\d+", cid) or not re.fullmatch(r"[0-9A-Za-z]+", ref):
                continue
            found.append(_candidate(
                f"kugou_{cid}_{ref}", "kugou", song["title"], song["artist"],
                f"https://www.kugou.com/song/#hash={song['_ref']}",
                web.number(entry.get("duration")) / 1000 or song["duration"], song["album"]))
    return _load(query, found, _kugou_load)


# QQ Music
_QQ = {"Referer": "https://y.qq.com/"}


def _qq_load(query: Query, item: dict) -> str:
    data = _dict(query.json("https://c.y.qq.com/lyric/fcgi-bin/fcg_query_lyric_new.fcg",
                            {"songmid": item["id"].split("_", 1)[1], "format": "json", "nobase64": 1, "g_tk": 5381}, _QQ))
    return html.unescape(str(data.get("lyric") or ""))


def _qq(query: Query) -> list[dict]:
    def find(term: str) -> list[dict]:
        data = _dict(query.json("https://c.y.qq.com/splcloud/fcgi-bin/smartbox_new.fcg", {"key": term, "format": "json"}, _QQ))
        return [
            _candidate(f"qqmusic_{s['mid']}", "qqmusic", s.get("name"), s.get("singer"),
                       f"https://y.qq.com/n/ryqq/songDetail/{s['mid']}")
            for s in _list(_dict(_dict(data.get("data")).get("song")).get("itemlist"))
            if re.fullmatch(r"[0-9A-Za-z]{6,20}", str(s.get("mid") or ""))
        ]

    items = find(query.main)
    if query.singer and not any(artist_score(query.artist, i["artist"]) >= 0.8 for i in items):
        items += find(f"{query.main} {query.artists[-1]}")
    return _load(query, _pick(query, items, 2), _qq_load)


# VocaDB
def _vocadb_item(song: dict) -> dict | None:
    if not isinstance(song.get("id"), int):
        return None
    original = next((str(x.get("value") or "") for x in _list(song.get("lyrics"))
                     if x.get("translationType") == "Original" and x.get("value")), "")
    if not original:
        return None
    aliases = [a.strip() for a in str(song.get("additionalNames") or "").split(",")] + [song.get("name")]
    item = _candidate(f"vocadb_{song['id']}", "vocadb", song.get("defaultName") or song.get("name"),
                      song.get("artistString"), f"https://vocadb.net/S/{song['id']}",
                      web.number(song.get("lengthSeconds")), aliases=aliases)
    kind = str(song.get("songType") or "").lower()
    if kind in {"cover", "remix"}:
        item["version"] = kind
    return fill(item, original)


def _vocadb(query: Query) -> list[dict]:
    data = _dict(query.json("https://vocadb.net/api/songs", {
        "query": query.main, "fields": "Lyrics,AdditionalNames", "maxResults": 8,
        "sort": "RatingScore", "nameMatchMode": "Auto"}))
    return _pick(query, [i for s in _list(data.get("items")) if (i := _vocadb_item(s)) and i["text"]], 2)


# Uta-Net
def _utanet_load(query: Query, item: dict) -> str:
    page = query.page(item["url"])
    item["title"] = item["title"] or _strip_tags(_first(r'kashi-title"[^>]*>(.*?)</h2>', page))
    item["artist"] = item["artist"] or _strip_tags(_first(r'itemprop="byArtist name"[^>]*>(.*?)</span>', page))
    return _br_lines(_first(r'id="kashi_area"[^>]*>(.*?)</div>', page))


def _utanet(query: Query) -> list[dict]:
    page = query.page("https://www.uta-net.com/search/", {"Keyword": query.main, "Aselect": 2, "Bselect": 3, "sort": 4})
    items = []
    for row in re.findall(r"<tr[^>]*>(.*?)</tr>", page, re.S)[:300]:
        match = re.search(r'href="/song/(\d+)/"[^>]*>\s*<span[^>]*songlist-title[^>]*>(.*?)</span>', row, re.S)
        if match:
            items.append(_candidate(f"utanet_{match.group(1)}", "utanet", _strip_tags(match.group(2)),
                                    _strip_tags(_first(r'href="/artist/\d+/"[^>]*>(.*?)</a>', row)),
                                    f"https://www.uta-net.com/song/{match.group(1)}/"))
    return _load(query, _pick(query, items, 2), _utanet_load)


# J-Lyric
def _jlyric_load(query: Query, item: dict) -> str:
    page = query.page(item["url"])
    heading = _strip_tags(_first(r"<h1[^>]*>(.*?)</h1>", page))
    match = re.match(r"(.+)／(.+?)\s*歌詞$", heading)
    if match:
        item["title"] = item["title"] or match.group(1)
        item["artist"] = item["artist"] or match.group(2)
    return _br_lines(_first(r'id="Lyric"[^>]*>(.*?)</p>', page))


def _jlyric(query: Query) -> list[dict]:
    params = {"kt": query.main, "ct": 2, "ca": 2, "cl": 2}
    page = query.page("https://j-lyric.net/search.php", params)
    items = []
    for artist_id, song_id, title, artist in re.findall(
            r'<a href="/artist/(a[0-9a-f]+)/(l[0-9a-f]+)\.html"[^>]*>(.*?)</a></p>\s*<p class="sml">[^<]*<a[^>]*>(.*?)</a>',
            page, re.S)[:60]:
        items.append(_candidate(f"jlyric_{artist_id}_{song_id}", "jlyric", _strip_tags(title), _strip_tags(artist),
                                f"https://j-lyric.net/artist/{artist_id}/{song_id}.html"))
    return _load(query, _pick(query, items, 2), _jlyric_load)


# UtaTen
def _utaten_load(query: Query, item: dict) -> str:
    page = query.page(item["url"])
    item["title"] = item["title"] or _strip_tags(_first(r'newLyricTitle__main"[^>]*>(.*?)<span', page))
    item["artist"] = item["artist"] or _strip_tags(_first(r'newLyricWork__name"[^>]*>.*?<a[^>]*>(.*?)</a>', page))
    body = _first(r'<div class="hiragana"[^>]*>(.*?)</div>', page)
    body = re.sub(r'<span class="ruby"><span class="rb">(.*?)</span><span class="rt"[^>]*>(.*?)</span></span>',
                  lambda m: f"{m.group(1)}({m.group(2)})" if re.fullmatch(f"[{HAN}]+", m.group(1)) else m.group(1), body)
    return _br_lines(body)


def _utaten(query: Query) -> list[dict]:
    # This site matches substrings only, so keep one short unbroken piece.
    pieces = sorted(re.split(r"[\s、。,.!?！？]+", query.fragment), key=len, reverse=True)
    term = pieces[0][:10]
    if len(term) < 5:
        return []
    page = query.page("https://utaten.com/search", {"body": term, "sort": "popular_sort_asc"})
    items = []
    for song_id, title, artist in re.findall(
            r'searchResult__title">\s*<a href="/lyric/([0-9a-z]+)/">(.*?)</a>.*?searchResult__artist">\s*<p>\s*<a[^>]*>(.*?)</a>',
            page, re.S)[:10]:
        items.append(_candidate(f"utaten_{song_id}", "utaten", clean_title(_strip_tags(title)), _strip_tags(artist),
                                f"https://utaten.com/lyric/{song_id}/"))
    return _load(query, _pick(query, items, 2), _utaten_load)


# lyrics.ovh
def _ovh(query: Query) -> list[dict]:
    if not query.singer:
        return []
    url = f"https://api.lyrics.ovh/v1/{quote(query.singer, safe='')}/{quote(query.main, safe='')}"
    try:
        data = _dict(query.json(url))
    except web.WebError as exc:
        if getattr(exc, "status", 0) == 404:
            return []
        raise
    text = re.sub(r"^Paroles de la chanson[^\n]*\n", "", str(data.get("lyrics") or ""))
    item = fill(_candidate(web._web_id(url), "lyricsovh", query.main, query.singer, url), text)
    return [item] if item["text"] else []


SOURCES: dict[str, Callable[[Query], list[dict]]] = {
    "netease": _netease, "kugou": _kugou, "qqmusic": _qq, "vocadb": _vocadb,
    "utanet": _utanet, "jlyric": _jlyric, "utaten": _utaten, "lyricsovh": _ovh,
}
_JAPANESE = {"utanet", "jlyric", "utaten"}
_FRAGMENT = ("netease", "utaten")  # J-Lyric's lyric search is too slow to be worth it here.

_PAGES = {
    "utanet": (r"utanet_(\d+)", "https://www.uta-net.com/song/{}/", _utanet_load),
    "jlyric": (r"jlyric_(a[0-9a-f]+)_(l[0-9a-f]+)", "https://j-lyric.net/artist/{}/{}.html", _jlyric_load),
    "utaten": (r"utaten_([0-9a-z]+)", "https://utaten.com/lyric/{}/", _utaten_load),
    "netease": (r"netease_(\d+)", "https://music.163.com/#/song?id={}", _netease_load),
    "qqmusic": (r"qqmusic_([0-9A-Za-z]{6,20})", "https://y.qq.com/n/ryqq/songDetail/{}", _qq_load),
    "kugou": (r"kugou_(\d+)_([0-9A-Za-z]+)", "https://www.kugou.com/", _kugou_load),
}


def known_id(cid: str) -> bool:
    source = str(cid).split("_", 1)[0]
    if source == "vocadb":
        return bool(re.fullmatch(r"vocadb_\d+", cid))
    return source in _PAGES and bool(re.fullmatch(_PAGES[source][0], cid))


def refetch(cid: str, check: Callable | None = None, base: dict | None = None) -> dict:
    """Reload a candidate from its identifier, ignoring any URL supplied with it."""
    query = Query(check=check)
    source = cid.split("_", 1)[0]
    if source == "vocadb":
        item = _vocadb_item(_dict(query.json(f"https://vocadb.net/api/songs/{cid.split('_')[1]}", {"fields": "Lyrics"})))
    else:
        pattern, url, loader = _PAGES[source]
        base = base or {}
        item = _candidate(cid, source, base.get("title"), base.get("artist"), url.format(*re.fullmatch(pattern, cid).groups()),
                          web.number(base.get("duration")), base.get("album"))
        fill(item, loader(query, item))
        item["version"] = web.version_of(item["title"], item["album"])
    if not item or not item["text"]:
        raise web.WebError("找不到這份歌詞")
    return public(item)


def from_url(url: str, check: Callable | None = None) -> dict:
    """Read lyrics from a page the user pasted."""
    parts = urlsplit(url)
    host, path = (parts.hostname or "").lower(), parts.path
    for hosts, pattern, prefix in (
        (("www.uta-net.com", "uta-net.com"), r"/song/(\d+)", "utanet_{}"),
        (("j-lyric.net", "www.j-lyric.net", "search.j-lyric.net"), r"/artist/(a[0-9a-f]+)/(l[0-9a-f]+)\.html", "jlyric_{}_{}"),
        (("utaten.com", "www.utaten.com"), r"/lyric/([0-9a-z]+)", "utaten_{}"),
        (("vocadb.net", "www.vocadb.net"), r"/S/(\d+)", "vocadb_{}"),
    ):
        match = re.match(pattern, path)
        if host in hosts and match:
            return refetch(prefix.format(*match.groups()), check)
    data, kind, final = web.safe_get(url, check=check)
    page = web.decode(data, kind)
    text = web.extract_lyrics(data, kind, guess=True)
    title = re.split(r"\s+[-|–—]\s+|｜", page_title(page))[0] if "<" in page[:2000] else ""
    item = fill(_candidate(web._web_id(final), "web", title or host, "", final), text)
    if len(web.normalize(item["text"])) < 20:
        raise web.WebError("無法從這個網頁取出歌詞，請改用「匯入字幕」貼上內容")
    return item


def public(item: dict) -> dict:
    return {k: v for k, v in item.items() if not k.startswith("_")}


def enabled(settings: dict) -> list[str]:
    chosen = settings.get("sources")
    if chosen is None:
        chosen = os.environ.get("AUTO_AMV_LYRICS_SOURCES")
    if chosen is None or chosen == "":
        return list(SOURCES)
    if isinstance(chosen, str):
        chosen = [c.strip().lower() for c in chosen.split(",")]
    return [name for name in SOURCES if name in chosen] if isinstance(chosen, (list, tuple, set)) else list(SOURCES)


_failed: dict[str, float] = {}
_failed_lock = threading.Lock()


def _plan(query: Query, names: list[str]) -> list[str]:
    sample = query.fragment or f"{query.title} {query.artist}"
    script = _script(sample)
    japanese = query.language == "ja" or script in {"ja", "han"} or (script == "latin" and query.language in {"", "auto"})
    if query.fragment:
        order = [n for n in _FRAGMENT if n in names and (japanese or n not in _JAPANESE)]
    else:
        order = [n for n in names if n != "utaten" and (japanese or n not in _JAPANESE)]
        if script != "latin" or not query.singer:
            order = [n for n in order if n != "lyricsovh"]
    now = time.monotonic()
    with _failed_lock:
        return [n for n in order if _failed.get(n, 0) <= now]


def search(query: Query, settings: dict, budget: float = BUDGET) -> tuple[list[dict], int, int]:
    """Ask every enabled source at once. Returns candidates, sources tried, and failures."""
    names = _plan(query, enabled(settings))
    if not names or not (query.fragment or query.main):
        return [], 0, 0
    query.deadline = time.monotonic() + budget

    def run(name: str) -> list[dict] | None:
        try:
            return SOURCES[name](query)
        except web.WebError as exc:
            if time.monotonic() <= query.deadline:
                with _failed_lock:
                    _failed[name] = time.monotonic() + COOLDOWN
            logger.info("Lyric source %s unavailable: %s", name, exc)
        except Exception as exc:  # A changed response format must not break the search.
            logger.warning("Lyric source %s failed (%s)", name, type(exc).__name__)
        return None

    pool = ThreadPoolExecutor(max_workers=len(names), thread_name_prefix="lyrics")
    futures = [pool.submit(copy_context().run, run, name) for name in names]
    try:
        pending = set(futures)
        while pending and time.monotonic() < query.deadline + 2:
            _, pending = wait(pending, timeout=0.25)
            if query.check:
                query.check()
    finally:
        query.deadline = 0.001
        pool.shutdown(wait=False, cancel_futures=True)
    found, failures = [], 0
    for future in futures:
        result = future.result() if future.done() and not future.cancelled() else None
        if result is None:
            failures += 1
        else:
            found.extend(result)
    return found, len(names), failures


def dedupe(items: list[dict]) -> list[dict]:
    """Keep the best-ranked copies when one source lists the same song repeatedly."""
    result, seen, counts = [], set(), {}
    for item in items:
        key = (item.get("source"), _fold(item.get("text") or "")[:400])
        song = (item.get("source"), _fold(clean_title(item.get("title") or "")), _fold(item.get("artist") or ""))
        if key in seen or counts.get(song, 0) >= 3:
            continue
        seen.add(key)
        counts[song] = counts.get(song, 0) + 1
        result.append(item)
    return result
