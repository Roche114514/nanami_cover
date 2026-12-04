"""实时歌词拉取、干声偏移校准与对话框/立绘气泡展示仲裁。

设计要点：
1. 只依赖标准库 + requests，绝不引入 torch/numpy/librosa；
2. 主对话框显示时保持 speaker 为精确角色名（前端立绘高亮靠全等匹配），
   animate=False 瞬切且不传 dialog_id，避免污染聊天历史与回放；
3. 聊天活跃时（用户刚发话 / 生成中 / TTS 播报 / 选项确认 / 阅读保护期）
   主动让出主对话框并切到立绘旁气泡（post_sprite_reaction），且让权时不调用
   update_dialog 以免清掉前端 optimisticSubmission 与 options；
4. 单句超时、间奏、暂停或播完后自动消失并无痕还原歌词前的正常对话。
"""

from __future__ import annotations

import array
import base64
import bisect
import html as _html
import json
import logging
import math
import os
import re
import struct
import threading
import time
import unicodedata
import wave
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)
try:  # 规范 12：插件日志走 SDK 门面
    from sdk.logging import get_logger as _sdk_get_logger

    logger = _sdk_get_logger(__name__, plugin_id="community.nanami.cover")
except Exception:  # noqa: BLE001  # 子进程/独立运行时没有 sdk
    pass

_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
)

_LRC_TIME_RE = r"\[(\d{1,3}):(\d{1,2})(?:[.:](\d{1,3}))?\]"
_LRC_OFFSET_RE = r"\[offset:\s*([+-]?\d+)\s*\]"
_LRC_CREDIT_RE = (
    r"^(?:作词|作曲|编曲|词|曲|混音|制作人|演唱|歌手|统筹|监制|和声|录音|母带|出品|发行|纯音乐|LRC|Lyric(?:ist)?|Composer|Arranger)\s*[:：]"
)
_SRT_TIME_RE = (
    r"(?:(\d{1,2}):)?(\d{1,2}):(\d{2})[,.](\d{1,3})\s*-->\s*(?:(\d{1,2}):)?(\d{1,2}):(\d{2})[,.](\d{1,3})"
)
_HTML_TAG_RE = r"<[^>]+>"
_NOISE_TAG_RE = (
    r"(?:【[^】]*】|\[[^\]]*\]|（(?:[^）]*(?:MV|PV|官方|高音质|无损|完整版|翻唱|Cover|Live|Hi-Res|FLAC|字幕|歌词|4K|60FPS|1080P)[^）]*)）"
    r"|\((?:[^)]*(?:MV|PV|Official|官方|高音质|无损|完整版|翻唱|Cover|Live|Hi-Res|FLAC|字幕|歌词|4K|60FPS|1080P)[^)]*)\))"
)
_NOISE_WORD_RE = (
    r"\b(?:official\s*(?:mv|pv|video|audio)|mv|pv|cover|live|hi-res|flac|4k|60fps|1080p)\b"
    r"|(?:完整版|高音质|无损|官方版|双语字幕|中日字幕|中文字幕|歌词版)"
)


CALIBRATION_VERSION = "envelope_v2"


@dataclass
class LyricLine:
    start: float
    end: float = 0.0
    text: str = ""
    translation: str = ""


@dataclass
class LyricTrack:
    lines: list[LyricLine] = field(default_factory=list)
    source: str = ""
    offset: float = 0.0
    title: str = ""
    artist: str = ""
    duration: float = 0.0
    raw_offset: float = 0.0
    calibration: str = ""


@dataclass
class DialogSnapshot:
    speaker: str
    text: str
    color: str
    is_system: bool = False


def sidecar_lyrics_path(audio_path: str | Path) -> Path:
    """Return the lyrics file next to an audio file, independent of its format."""
    return Path(audio_path).with_suffix(".lyrics.json")


def save_lyrics(path: str | Path, track: LyricTrack) -> None:
    target = Path(path)
    payload = {
        "version": 1,
        "source": track.source,
        "offset": float(track.offset or 0.0),
        "raw_offset": float(track.raw_offset or 0.0),
        "calibration": str(track.calibration or ""),
        "title": track.title,
        "artist": track.artist,
        "duration": float(track.duration or 0.0),
        "lines": [asdict(line) for line in track.lines],
    }
    text = json.dumps(payload, ensure_ascii=False, indent=2)
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(target.suffix + ".tmp")
        tmp.write_text(text, encoding="utf-8")
        try:
            os.replace(tmp, target)
        except PermissionError:
            target.write_text(text, encoding="utf-8")
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
    except OSError:
        logger.debug("nanami_cover: 写入歌词缓存失败 %s", target, exc_info=True)


def load_lyrics(path: str | Path) -> LyricTrack | None:
    target = Path(path)
    if not target.is_file():
        return None
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return None
        lines: list[LyricLine] = []
        for item in raw.get("lines") or []:
            if not isinstance(item, dict):
                continue
            text = str(item.get("text") or "").strip()
            if not text:
                continue
            lines.append(
                LyricLine(
                    start=float(item.get("start") or 0.0),
                    end=float(item.get("end") or 0.0),
                    text=text,
                    translation=str(item.get("translation") or "").strip(),
                )
            )
        if not lines:
            return None
        lines.sort(key=lambda item: item.start)
        return LyricTrack(
            lines=lines,
            source=str(raw.get("source") or ""),
            offset=float(raw.get("offset") or 0.0),
            title=str(raw.get("title") or ""),
            artist=str(raw.get("artist") or ""),
            duration=float(raw.get("duration") or 0.0),
            raw_offset=float(raw.get("raw_offset") or 0.0),
            calibration=str(raw.get("calibration") or ""),
        )
    except Exception:  # noqa: BLE001
        logger.debug("nanami_cover: 读取歌词缓存失败 %s", target, exc_info=True)
        return None


def _parse_lrc_entries(raw_text: str) -> tuple[list[tuple[int, str]], float]:
    """返回整数毫秒时间戳和以秒为单位的 LRC 偏移。"""
    offset_s = 0.0
    entries: list[tuple[int, str]] = []
    for raw_line in str(raw_text or "").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        off_m = re.search(_LRC_OFFSET_RE, line, re.I)
        if off_m:
            try:
                offset_s = int(off_m.group(1)) / 1000.0
            except ValueError:
                pass
        matches = list(re.finditer(_LRC_TIME_RE, line))
        if not matches:
            continue
        lyric_body = re.sub(_LRC_TIME_RE, "", line).strip()
        if not lyric_body or re.match(_LRC_CREDIT_RE, lyric_body, re.I):
            continue
        for match in matches:
            minutes = int(match.group(1))
            seconds = int(match.group(2))
            millis = int((match.group(3) or "").ljust(3, "0"))
            entries.append(((minutes * 60 + seconds) * 1000 + millis, lyric_body))
    entries.sort(key=lambda item: item[0])
    return entries, offset_s


def _lrc_script(text: str) -> str:
    letters = [unicodedata.name(char, "") for char in text if char.isalpha()]
    kana_names = ("HIRAGANA LETTER ", "KATAKANA LETTER ", "HALFWIDTH KATAKANA LETTER ")
    if any(name.startswith(kana_names) for name in letters):
        return "foreign"
    if sum(name.startswith("LATIN ") for name in letters) * 2 > len(letters):
        return "foreign"
    if sum(name.startswith("CJK ") for name in letters) * 2 > len(letters):
        return "han"
    return ""


def parse_lrc(lrc_text: str, tlyric_text: str = "") -> tuple[list[LyricLine], float]:
    base_entries, offset_s = _parse_lrc_entries(lrc_text)
    if not base_entries:
        return [], offset_s
    trans_entries, _ = _parse_lrc_entries(tlyric_text) if tlyric_text else ([], 0.0)
    trans_times = [item[0] for item in trans_entries]
    groups: list[tuple[int, list[str]]] = []
    previous_ts = 0
    for ts, body in base_entries:
        if not groups or ts - previous_ts >= 20:
            groups.append((ts, []))
        bodies = groups[-1][1]
        if body not in bodies:
            bodies.append(body)
        previous_ts = ts

    lines: list[LyricLine] = []
    for ts, bodies in groups:
        body = bodies[0]
        translation = bodies[1] if len(bodies) > 1 else ""
        if translation and _lrc_script(body) == "han" and _lrc_script(translation) == "foreign":
            body, translation = translation, body
        if trans_entries:
            idx = bisect.bisect_left(trans_times, ts)
            best_diff = 360
            for cand in (idx - 1, idx):
                if 0 <= cand < len(trans_entries):
                    trans_ts, trans_body = trans_entries[cand]
                    diff = abs(trans_ts - ts)
                    if diff < best_diff and trans_body != body:
                        best_diff = diff
                        translation = trans_body
        lines.append(LyricLine(start=ts / 1000, text=body, translation=translation))
    return lines, offset_s


def _srt_seconds(h: str | None, m: str, s: str, ms: str) -> float:
    hours = int(h) if h else 0
    minutes = int(m)
    seconds = int(s)
    millis = int((ms + "000")[:3])
    return round(hours * 3600.0 + minutes * 60.0 + seconds + millis / 1000.0, 3)


def parse_srt(text: str) -> list[LyricLine]:
    blocks = re.split(r"\r?\n\s*\r?\n", str(text or "").strip())
    lines: list[LyricLine] = []
    for block in blocks:
        raw_rows = [row.strip() for row in block.splitlines() if row.strip()]
        if not raw_rows:
            continue
        time_idx = -1
        tm = None
        for i, row in enumerate(raw_rows):
            tm = re.search(_SRT_TIME_RE, row)
            if tm:
                time_idx = i
                break
        if time_idx < 0 or tm is None:
            continue
        start = _srt_seconds(tm.group(1), tm.group(2), tm.group(3), tm.group(4))
        end = _srt_seconds(tm.group(5), tm.group(6), tm.group(7), tm.group(8))
        cue_rows = []
        for row in raw_rows[time_idx + 1:]:
            cleaned = _html.unescape(re.sub(_HTML_TAG_RE, "", row)).strip()
            if cleaned:
                cue_rows.append(cleaned)
        if not cue_rows:
            continue
        primary = cue_rows[0]
        translation = cue_rows[1] if len(cue_rows) >= 2 and cue_rows[1] != primary else ""
        if len(cue_rows) > 2:
            primary = " ".join(cue_rows[:1])
        lines.append(LyricLine(start=start, end=max(start + 0.5, end), text=primary, translation=translation))
    lines.sort(key=lambda item: item.start)
    return lines


def _clean_title_piece(raw: str) -> str:
    text = str(raw or "").strip()
    if not text:
        return ""
    text = re.sub(_NOISE_TAG_RE, " ", text, flags=re.I)
    text = re.sub(_NOISE_WORD_RE, " ", text, flags=re.I)
    text = re.sub(r"[《》「」\"“”]", " ", text)
    text = re.sub(r"\s+", " ", text).strip(" -_—|·")
    return text.strip()


def clean_song_queries(query: str, title_hint: str = "") -> list[str]:
    candidates: list[str] = []
    raw_query = str(query or "").strip()
    raw_hint = str(title_hint or "").strip()

    is_url = bool(re.match(r"^https?://", raw_query, re.I))
    is_bvid = bool(re.fullmatch(r"BV[A-Za-z0-9]+", raw_query, re.I))
    is_path = any(sep in raw_query for sep in ("/", "\\")) and Path(raw_query).suffix.lower() in {
        ".wav", ".mp3", ".flac", ".m4a", ".aac", ".ogg", ".opus", ".wma",
    }

    if raw_query and not is_url and not is_bvid:
        base = Path(raw_query).stem if is_path else raw_query
        cleaned = _clean_title_piece(base)
        if cleaned:
            candidates.append(cleaned)
        if base and base != cleaned and not is_path:
            candidates.append(base)

    for source_text in (raw_hint, raw_query if not is_url else ""):
        for m in re.finditer(r"[《「]([^》」]{1,60})[》」]", source_text):
            inner = _clean_title_piece(m.group(1))
            if inner:
                candidates.append(inner)

    if raw_hint:
        cleaned_hint = _clean_title_piece(raw_hint)
        if cleaned_hint:
            candidates.append(cleaned_hint)

    deduped: list[str] = []
    seen: set[str] = set()
    for item in candidates:
        key = item.casefold()
        if item and key not in seen:
            seen.add(key)
            deduped.append(item)
    return deduped


def _title_similarity(query: str, title: str, artist: str = "") -> float:
    q = re.sub(r"\s+", "", str(query or "").casefold())
    t = re.sub(r"\s+", "", str(title or "").casefold())
    a = re.sub(r"\s+", "", str(artist or "").casefold())
    if not q or not t:
        return 0.0
    if q == t:
        return 1.0
    if q in t or t in q:
        return 0.85
    if a and (q in f"{a}{t}" or q in f"{t}{a}"):
        return 0.78
    q_chars = set(q)
    t_chars = set(t)
    overlap = len(q_chars & t_chars) / max(1, len(q_chars | t_chars))
    return overlap * 0.65


def _score_candidate(query: str, title: str, artist: str, cand_duration: float, target_duration: float) -> float:
    score = _title_similarity(query, title, artist) * 100.0
    if target_duration > 10.0 and cand_duration > 10.0:
        diff = abs(cand_duration - target_duration)
        if diff <= 3.0:
            score += 35.0
        elif diff <= 8.0:
            score += 20.0
        elif diff <= 18.0:
            score += 5.0
        elif diff > 45.0:
            score -= 40.0
    return score


def _new_session(*, trust_env: bool = False):
    import requests

    session = requests.Session()
    session.trust_env = trust_env
    session.headers.update({"User-Agent": _UA})
    return session


def _fetch_netease(query: str, duration: float, timeout: float) -> LyricTrack | None:
    session = _new_session(trust_env=False)
    session.headers.update({"Referer": "https://music.163.com/"})
    songs: list[dict[str, Any]] = []
    per_req = (min(3.0, timeout), timeout)
    try:
        resp = session.post(
            "https://music.163.com/api/cloudsearch/pc",
            data={"s": query, "type": 1, "limit": 8, "offset": 0},
            timeout=per_req,
        )
        if resp.ok:
            songs = ((resp.json().get("result") or {}).get("songs")) or []
    except Exception:
        songs = []
    if not songs:
        try:
            resp = session.get(
                "https://music.163.com/api/search/get/web",
                params={"s": query, "type": 1, "limit": 8, "offset": 0},
                timeout=per_req,
            )
            if resp.ok:
                songs = ((resp.json().get("result") or {}).get("songs")) or []
        except Exception:
            return None
    if not songs:
        return None

    ranked: list[tuple[float, dict[str, Any]]] = []
    for song in songs:
        if not isinstance(song, dict) or not song.get("id"):
            continue
        title = str(song.get("name") or "")
        artists = song.get("ar") or song.get("artists") or []
        artist = ", ".join(str(a.get("name") or "") for a in artists if isinstance(a, dict))
        dur_ms = float(song.get("dt") or song.get("duration") or 0.0)
        cand_dur = dur_ms / 1000.0 if dur_ms > 0 else 0.0
        ranked.append((_score_candidate(query, title, artist, cand_dur, duration), {
            "id": song["id"], "title": title, "artist": artist, "duration": cand_dur,
        }))
    ranked.sort(key=lambda item: item[0], reverse=True)

    for _score, item in ranked[:3]:
        try:
            r = session.get(
                "https://music.163.com/api/song/lyric",
                params={"id": item["id"], "lv": 1, "tv": 1, "kv": -1},
                timeout=per_req,
            )
            if not r.ok:
                continue
            payload = r.json()
            lrc_raw = str(((payload.get("lrc") or {}).get("lyric")) or "")
            tlyric_raw = str(((payload.get("tlyric") or {}).get("lyric")) or "")
            lines, offset_s = parse_lrc(lrc_raw, tlyric_raw)
            if len(lines) >= 3:
                return LyricTrack(
                    lines=lines,
                    source="netease",
                    offset=offset_s,
                    raw_offset=offset_s,
                    title=item["title"],
                    artist=item["artist"],
                    duration=item["duration"],
                )
        except Exception:
            continue
    return None


def _fetch_kugou(query: str, duration: float, timeout: float) -> LyricTrack | None:
    session = _new_session(trust_env=False)
    per_req = (min(3.0, timeout), timeout)
    try:
        resp = session.get(
            "http://mobilecdn.kugou.com/api/v3/search/song",
            params={"format": "json", "keyword": query, "page": 1, "pagesize": 8},
            timeout=per_req,
        )
        if not resp.ok:
            return None
        songs = ((resp.json().get("data") or {}).get("info")) or []
    except Exception:
        return None
    if not songs:
        return None

    ranked: list[tuple[float, dict[str, Any]]] = []
    for song in songs:
        if not isinstance(song, dict) or not song.get("hash"):
            continue
        title = str(song.get("songname") or song.get("filename") or "")
        artist = str(song.get("singername") or "")
        cand_dur = float(song.get("duration") or 0.0)
        ranked.append((_score_candidate(query, title, artist, cand_dur, duration), {
            "hash": str(song["hash"]), "title": title, "artist": artist, "duration": cand_dur,
        }))
    ranked.sort(key=lambda item: item[0], reverse=True)

    for _score, item in ranked[:3]:
        try:
            dur_ms = int(item["duration"] * 1000) if item["duration"] > 0 else 0
            sr = session.get(
                "http://krcs.kugou.com/search",
                params={
                    "ver": 1, "man": "yes", "client": "mobi",
                    "keyword": f"{item['artist']} - {item['title']}".strip(" -"),
                    "duration": dur_ms, "hash": item["hash"],
                },
                timeout=per_req,
            )
            if not sr.ok:
                continue
            candidates = sr.json().get("candidates") or []
            if not candidates:
                continue
            cand = candidates[0]
            dl = session.get(
                "http://lyrics.kugou.com/download",
                params={
                    "ver": 1, "client": "pc",
                    "id": cand.get("id"), "accesskey": cand.get("accesskey"),
                    "fmt": "lrc", "charset": "utf8",
                },
                timeout=per_req,
            )
            if not dl.ok:
                continue
            content_b64 = str(dl.json().get("content") or "")
            if not content_b64:
                continue
            lrc_raw = base64.b64decode(content_b64).decode("utf-8", errors="replace")
            lines, offset_s = parse_lrc(lrc_raw)
            if len(lines) >= 3:
                return LyricTrack(
                    lines=lines,
                    source="kugou",
                    offset=offset_s,
                    raw_offset=offset_s,
                    title=item["title"],
                    artist=item["artist"],
                    duration=item["duration"],
                )
        except Exception:
            continue
    return None


def _fetch_lrclib(query: str, duration: float, timeout: float) -> LyricTrack | None:
    per_req = (min(3.0, timeout), timeout)
    rows: list[dict[str, Any]] = []
    for trust_env in (True, False):
        try:
            session = _new_session(trust_env=trust_env)
            resp = session.get("https://lrclib.net/api/search", params={"q": query}, timeout=per_req)
            if resp.ok:
                data = resp.json()
                if isinstance(data, list) and data:
                    rows = data
                    break
        except Exception:
            continue
    if not rows:
        return None

    ranked: list[tuple[float, dict[str, Any]]] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        synced = str(row.get("syncedLyrics") or "").strip()
        if not synced:
            continue
        title = str(row.get("trackName") or row.get("name") or "")
        artist = str(row.get("artistName") or "")
        cand_dur = float(row.get("duration") or 0.0)
        ranked.append((_score_candidate(query, title, artist, cand_dur, duration), {
            "synced": synced, "title": title, "artist": artist, "duration": cand_dur,
        }))
    ranked.sort(key=lambda item: item[0], reverse=True)

    for _score, item in ranked[:3]:
        lines, offset_s = parse_lrc(item["synced"])
        if len(lines) >= 3:
            return LyricTrack(
                lines=lines,
                source="lrclib",
                offset=offset_s,
                raw_offset=offset_s,
                title=item["title"],
                artist=item["artist"],
                duration=item["duration"],
            )
    return None


def _load_local_sidecar(audio_path: str | Path) -> LyricTrack | None:
    raw = str(audio_path or "").strip()
    if not raw:
        return None
    target = Path(raw)
    for ext, kind in ((".lrc", "local_lrc"), (".srt", "local_srt"), (".vtt", "local_vtt")):
        cand = target.with_suffix(ext)
        if not cand.is_file():
            continue
        try:
            text = cand.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if kind == "local_lrc":
            lines, offset_s = parse_lrc(text)
        else:
            lines, offset_s = parse_srt(text), 0.0
        if lines:
            return LyricTrack(lines=lines, source=kind, offset=offset_s, raw_offset=offset_s, title=target.stem)
    return None


def fetch_lyrics(
    query: str,
    *,
    title_hint: str = "",
    local_audio: str = "",
    duration: float = 0.0,
    timeout: float = 6.0,
) -> LyricTrack | None:
    for probe in (local_audio, query):
        if probe and any(sep in str(probe) for sep in ("/", "\\")):
            sidecar = _load_local_sidecar(probe)
            if sidecar is not None:
                return sidecar

    queries = clean_song_queries(query, title_hint)
    if not queries:
        return None

    for kw in queries[:2]:
        for fetcher in (_fetch_netease, _fetch_kugou, _fetch_lrclib):
            try:
                track = fetcher(kw, duration, timeout)
                if track is not None and track.lines:
                    return track
            except Exception:  # noqa: BLE001
                logger.debug("nanami_cover: 拉取歌词异常 (%s, %s)", fetcher.__name__, kw, exc_info=True)
    return None


def estimate_vocal_onset(vocal_wav: str | Path, *, max_scan_seconds: float = 90.0) -> float:
    path = Path(str(vocal_wav or ""))
    if not path.is_file():
        return 0.0
    try:
        with wave.open(str(path), "rb") as wf:
            sampwidth = wf.getsampwidth()
            channels = wf.getnchannels() or 1
            rate = wf.getframerate() or 44100
            if sampwidth != 2:
                return 0.0
            win_frames = max(1, int(rate * 0.1))
            max_windows = int(max_scan_seconds / 0.1)
            rms_list: list[float] = []
            for _ in range(max_windows):
                raw = wf.readframes(win_frames)
                if not raw:
                    break
                count = len(raw) // 2
                if count <= 0:
                    break
                samples = struct.unpack(f"<{count}h", raw[:count * 2])
                if channels > 1:
                    samples = samples[::channels]
                total = sum(s * s for s in samples)
                rms = math.sqrt(total / max(1, len(samples))) / 32768.0
                rms_list.append(rms)
    except (OSError, EOFError, wave.Error, struct.error):
        return 0.0

    if len(rms_list) < 3:
        return 0.0
    peak = max(rms_list)
    thresh = max(0.015, peak * 0.12)
    for idx in range(len(rms_list) - 2):
        if rms_list[idx] >= thresh and rms_list[idx + 1] >= thresh and rms_list[idx + 2] >= thresh:
            return round(idx * 0.1, 2)
    return 0.0


def _extract_vocal_envelope(vocal_wav: str | Path, *, win_s: float = 0.1) -> tuple[list[float], float]:
    path = Path(str(vocal_wav or ""))
    if not path.is_file():
        return [], 0.0
    try:
        with wave.open(str(path), "rb") as wf:
            if wf.getsampwidth() != 2:
                return [], 0.0
            channels = wf.getnchannels() or 1
            rate = wf.getframerate() or 44100
            nframes = wf.getnframes()
            duration_s = nframes / float(rate)
            win_frames = max(1, int(rate * win_s))
            stride = max(1, rate // 2205) * channels
            rms_list: list[float] = []
            while True:
                raw = wf.readframes(win_frames)
                if not raw:
                    break
                samples = array.array("h")
                samples.frombytes(raw)
                sub = samples[::stride]
                if not sub:
                    break
                total = sum(s * s for s in sub)
                rms_list.append(math.sqrt(total / len(sub)) / 32768.0)
            return rms_list, duration_s
    except (OSError, EOFError, wave.Error, ValueError):
        return [], 0.0


def calibrate_offset(track: LyricTrack, vocal_wav: str | Path, *, max_shift: float = 20.0) -> float:
    if not track.lines or track.source in ("local_lrc", "local_srt", "local_vtt"):
        return track.offset
    if len(track.lines) < 3:
        track.calibration = CALIBRATION_VERSION
        return track.offset
    rms, audio_dur = _extract_vocal_envelope(vocal_wav, win_s=0.1)
    n = len(rms)
    if n < 20 or audio_dur <= 1.0:
        track.calibration = CALIBRATION_VERSION
        return track.offset
    p90 = sorted(rms)[int(n * 0.90)]
    if p90 < 0.005:
        track.calibration = CALIBRATION_VERSION
        return track.offset

    low_t = max(0.004, p90 * 0.10)
    high_t = max(0.012, p90 * 0.35)
    act = [0.0 if r <= low_t else (1.0 if r >= high_t else (r - low_t) / (high_t - low_t)) for r in rms]
    base_offset = float(track.offset or 0.0)
    lines = track.lines

    def eval_shift(shift_s: float) -> float:
        total = 0.0
        weight = 0.0
        covered = 0
        for i, line in enumerate(lines):
            st = line.start + shift_s
            if st < -1.0 or st > audio_dur - 0.5:
                continue
            covered += 1
            nxt = (lines[i + 1].start + shift_s) if i + 1 < len(lines) else (st + 5.0)
            a0 = max(0, int(round((st + 0.05) * 10)))
            a1 = min(n, int(round(min(nxt - 0.05, st + 1.8) * 10)))
            if a1 > a0:
                total += sum(act[a0:a1]) / (a1 - a0)
                weight += 1.0
            gap_before = st if i == 0 else (st - (lines[i - 1].start + shift_s))
            if i == 0 or gap_before >= 4.5:
                b0 = max(0, int(round((st - 1.5) * 10)))
                b1 = min(n, int(round((st - 0.15) * 10)))
                if b1 > b0:
                    pre = sum(act[b0:b1]) / (b1 - b0)
                    total += 1.4 * (1.0 - pre)
                    weight += 1.4
            gap_after = nxt - st
            if gap_after >= 7.0 and st + 4.0 < audio_dur:
                g0 = max(0, int(round((st + 4.0) * 10)))
                g1 = min(n, int(round((nxt - 0.5) * 10)))
                if g1 > g0:
                    mid = sum(act[g0:g1]) / (g1 - g0)
                    total += 1.0 * (1.0 - mid)
                    weight += 1.0
        if covered < min(3, len(lines)):
            return -1.0
        return total / max(1.0, weight)

    base_score = eval_shift(base_offset)
    best_shift = base_offset
    best_score = base_score
    low_steps = -int(min(15.0, float(max_shift)) / 0.2)
    high_steps = int(float(max_shift) / 0.2)
    for k in range(low_steps, high_steps + 1):
        cand = round(base_offset + k * 0.2, 2)
        sc = eval_shift(cand)
        if sc > best_score:
            best_score = sc
            best_shift = cand
    coarse = best_shift
    for k in range(-6, 7):
        cand = round(coarse + k * 0.05, 2)
        sc = eval_shift(cand)
        if sc > best_score:
            best_score = sc
            best_shift = cand

    delta = best_shift - base_offset
    gain = best_score - base_score
    dur_diff = abs(audio_dur - float(track.duration or 0.0)) if (audio_dur > 0 and track.duration > 0) else 999.0
    min_gain = 0.03 if abs(delta) <= 2.5 else (0.07 if dur_diff > 3.0 else 0.12)
    if abs(delta) >= 0.4 and gain >= min_gain:
        track.offset = round(best_shift, 2)
    else:
        track.offset = round(base_offset, 2)
    track.calibration = CALIBRATION_VERSION
    return track.offset


def active_line_at(
    track: LyricTrack,
    position: float,
    *,
    hold_seconds: float = 6.5,
) -> tuple[int, LyricLine, float] | None:
    if not track.lines:
        return None
    t = float(position) - float(track.offset or 0.0)
    starts = [line.start for line in track.lines]
    idx = bisect.bisect_right(starts, t) - 1
    if idx < 0:
        return None
    line = track.lines[idx]
    hold = max(2.0, float(hold_seconds or 6.5))
    next_start = track.lines[idx + 1].start if idx + 1 < len(track.lines) else None
    if line.end > line.start:
        line_end = min(line.end, line.start + hold)
        if next_start is not None:
            line_end = min(line_end, next_start)
    elif next_start is not None:
        line_end = min(next_start, line.start + hold)
    else:
        line_end = line.start + hold
    if t >= line_end:
        return None
    return idx, line, max(0.5, line_end - t)


def format_dialog_lyric(track: LyricTrack, index: int, *, hold_seconds: float = 6.5) -> str:
    line = track.lines[index]
    first = f"♪ {line.text}"
    if line.translation:
        return f"{first}\n{line.translation}"
    if index + 1 < len(track.lines):
        gap = track.lines[index + 1].start - line.start
        if gap <= max(2.0, float(hold_seconds or 6.5)) + 3.0:
            return f"{first}\n　 {track.lines[index + 1].text}"
    return first


def format_bubble_lyric(track: LyricTrack, index: int) -> str:
    line = track.lines[index]
    primary = f"♪ {line.text}"
    if line.translation:
        combined = f"{primary} / {line.translation}"
        if len(combined) <= 76:
            return combined
    if len(primary) > 78:
        return primary[:77] + "…"
    return primary


class HostLyricAdapter:
    """安全封装宿主运行时，读状态、写主对话框、弹立绘气泡。"""

    def _runtime(self) -> Any:
        try:
            from application.runtime.context import try_get_app_runtime

            return try_get_app_runtime()
        except Exception:  # noqa: BLE001
            return None

    def is_generating(self) -> bool:
        rt = self._runtime()
        service = getattr(rt, "chat_turn_service", None) if rt else None
        return bool(service is not None and service.is_active())

    def is_tts_playing(self) -> bool:
        rt = self._runtime()
        playback = getattr(rt, "ui_playback", None) if rt else None
        ctrl = getattr(playback, "playback_controller", None) if playback else None
        return bool(ctrl is not None and ctrl.is_active())

    def stage_snapshot(self) -> dict[str, Any]:
        rt = self._runtime()
        ui = getattr(rt, "ui_update_manager", None) if rt else None
        sink = getattr(ui, "_sink", None) if ui else None
        if sink is None or not hasattr(sink, "snapshot"):
            return {}
        try:
            snap = sink.snapshot()
            return snap if isinstance(snap, dict) else {}
        except Exception:  # noqa: BLE001
            return {}

    def has_blocking_ui(self) -> bool:
        snap = self.stage_snapshot()
        return bool(snap.get("options")) or snap.get("toolConfirmation") is not None

    def character_color(self, character_name: str) -> str:
        try:
            from application.chat.presentation.updates import get_character_by_name

            cfg = get_character_by_name(character_name)
            color = str(getattr(cfg, "color", "") or "").strip() if cfg else ""
            return color or "#84C2D5"
        except Exception:  # noqa: BLE001
            return "#84C2D5"

    def current_dialog(self) -> DialogSnapshot | None:
        snap = self.stage_snapshot()
        if not snap:
            return None
        is_sys = bool(snap.get("isSystemDialog"))
        speaker = str(snap.get("characterName") or "").strip()
        raw_text = str(snap.get("systemMessageText") or "") if is_sys else str(snap.get("dialogText") or "")
        text = _html.unescape(raw_text).replace("\r\n", "\n").strip()
        if speaker:
            for sep in ("：", ":"):
                prefix = f"{speaker}{sep}"
                if text.startswith(prefix):
                    text = text[len(prefix):].lstrip()
                    break
        if not speaker and not text:
            return None
        return DialogSnapshot(
            speaker=speaker,
            text=text,
            color=self.character_color(speaker) if speaker else "#84C2D5",
            is_system=is_sys and not speaker,
        )

    def show_dialog(self, speaker: str, text: str, color: str, *, is_system: bool = False) -> None:
        rt = self._runtime()
        ui = getattr(rt, "ui_update_manager", None) if rt else None
        if ui is None or not hasattr(ui, "update_dialog"):
            return
        ui.update_dialog(speaker, text, color, is_system=is_system, animate=False)

    def clear_dialog(self) -> None:
        rt = self._runtime()
        ui = getattr(rt, "ui_update_manager", None) if rt else None
        if ui is None:
            return
        emit = getattr(ui, "_emit", None)
        if callable(emit):
            emit({
                "type": "dialog.end",
                "speaker": "",
                "color": "",
                "isSystem": True,
                "fullHtml": "",
                "animate": False,
            })

    def show_bubble(self, character_name: str, text: str, duration_ms: int) -> None:
        rt = self._runtime()
        ui = getattr(rt, "ui_update_manager", None) if rt else None
        if ui is None or not hasattr(ui, "post_sprite_reaction"):
            return
        ui.post_sprite_reaction(character_name, text, duration_ms=max(800, int(duration_ms)))

    def clear_bubble(self) -> None:
        rt = self._runtime()
        ui = getattr(rt, "ui_update_manager", None) if rt else None
        if ui is None:
            return
        emit = getattr(ui, "_emit", None)
        if callable(emit):
            emit({
                "type": "sprite.reaction",
                "characterName": "",
                "text": "",
                "durationMs": 800,
            })


def _norm_text(text: str) -> str:
    return str(text or "").replace("\r\n", "\n").strip()


class LyricDisplayController:
    """主对话框 + 立绘旁气泡的实时歌词状态机。"""

    def __init__(self, adapter: Any) -> None:
        self._adapter = adapter
        self._lock = threading.RLock()
        self._tracks: dict[str, LyricTrack] = {}
        self._mode: str = "idle"  # idle | dialog | bubble
        self._saved_dialog: DialogSnapshot | None = None
        self._last_lyric_dialog_text: str = ""
        self._last_lyric_speaker: str = ""
        self._active_key: tuple[str, int, str] | None = None
        self._current_text: str = ""
        self._chat_quiet_until: float = 0.0

    def attach_track(self, track_id: str, lyric_track: LyricTrack | None) -> None:
        with self._lock:
            if lyric_track is None or not lyric_track.lines:
                self._tracks.pop(str(track_id), None)
            else:
                self._tracks[str(track_id)] = lyric_track

    def notify_user_chat(self, cooldown_s: float = 8.0) -> None:
        with self._lock:
            now = time.time()
            self._chat_quiet_until = max(self._chat_quiet_until, now + max(1.0, float(cooldown_s)))
            if self._mode == "dialog":
                # 用户刚发话：只让出所有权，绝不发 dialog.end 以免清掉前端 optimisticSubmission
                self._mode = "idle"
                self._last_lyric_dialog_text = ""
                self._last_lyric_speaker = ""
                self._active_key = None

    def notify_delivery_speech(self, grace_s: float = 2.5) -> None:
        with self._lock:
            self._chat_quiet_until = max(self._chat_quiet_until, time.time() + max(0.5, float(grace_s)))

    def current_text(self) -> str:
        with self._lock:
            return self._current_text

    def sync(
        self,
        state: str,
        track_id: str,
        position: float,
        *,
        enabled: bool,
        character_name: str,
        hold_seconds: float = 6.5,
        chat_cooldown: float = 8.0,
    ) -> None:
        with self._lock:
            now = time.time()
            # 1. 若当前主对话框由歌词占用，先检测期间是否有真实新对话落盘
            if self._mode == "dialog":
                cur = self._adapter.current_dialog()
                cur_text = cur.text if cur is not None else ""
                cur_speaker = cur.speaker if cur is not None else ""
                if (
                    _norm_text(cur_text) != _norm_text(self._last_lyric_dialog_text)
                    or cur_speaker != self._last_lyric_speaker
                ):
                    self._saved_dialog = cur
                    self._chat_quiet_until = max(self._chat_quiet_until, now + max(1.0, float(chat_cooldown)))
                    self._mode = "idle"
                    self._last_lyric_dialog_text = ""
                    self._last_lyric_speaker = ""
                    self._active_key = None

            chat_busy = (
                self._adapter.is_generating()
                or self._adapter.is_tts_playing()
                or self._adapter.has_blocking_ui()
                or now < self._chat_quiet_until
            )

            track = self._tracks.get(str(track_id)) if track_id else None
            hit = (
                active_line_at(track, position, hold_seconds=hold_seconds)
                if (enabled and state == "playing" and track is not None)
                else None
            )

            if hit is None:
                self._clear_active_locked(chat_busy=chat_busy)
                return

            line_idx, line, remain_s = hit
            if chat_busy:
                if self._mode == "dialog":
                    self._mode = "idle"
                    self._last_lyric_dialog_text = ""
                    self._last_lyric_speaker = ""
                    self._active_key = None
                key = (str(track_id), line_idx, "bubble")
                if self._active_key != key:
                    bubble_text = format_bubble_lyric(track, line_idx)
                    duration_ms = min(max(1800, int(remain_s * 1000)), int(max(2.0, hold_seconds) * 1000))
                    self._adapter.show_bubble(character_name, bubble_text, duration_ms)
                    self._mode = "bubble"
                    self._active_key = key
                    self._current_text = line.text
                return

            if self._mode == "bubble":
                clear_fn = getattr(self._adapter, "clear_bubble", None)
                if callable(clear_fn):
                    clear_fn()
            if self._mode != "dialog":
                self._saved_dialog = self._adapter.current_dialog()

            key = (str(track_id), line_idx, "dialog")
            if self._active_key != key:
                dialog_text = format_dialog_lyric(track, line_idx, hold_seconds=hold_seconds)
                color = self._adapter.character_color(character_name)
                self._adapter.show_dialog(character_name, dialog_text, color, is_system=False)
                self._mode = "dialog"
                self._last_lyric_dialog_text = dialog_text
                self._last_lyric_speaker = character_name
                self._active_key = key
                self._current_text = line.text

    def reset(self) -> None:
        with self._lock:
            chat_busy = (
                self._adapter.is_generating()
                or self._adapter.is_tts_playing()
                or self._adapter.has_blocking_ui()
                or time.time() < self._chat_quiet_until
            )
            self._clear_active_locked(chat_busy=chat_busy)
            self._tracks.clear()
            self._saved_dialog = None
            self._chat_quiet_until = 0.0

    def _clear_active_locked(self, *, chat_busy: bool) -> None:
        if self._mode == "dialog":
            if not chat_busy:
                saved = self._saved_dialog
                if saved is not None and (saved.speaker or saved.text):
                    self._adapter.show_dialog(
                        saved.speaker,
                        saved.text,
                        saved.color or "#84C2D5",
                        is_system=saved.is_system,
                    )
                else:
                    self._adapter.clear_dialog()
            self._last_lyric_dialog_text = ""
            self._last_lyric_speaker = ""
        elif self._mode == "bubble":
            clear_fn = getattr(self._adapter, "clear_bubble", None)
            if callable(clear_fn):
                clear_fn()
        self._mode = "idle"
        self._active_key = None
        self._current_text = ""
