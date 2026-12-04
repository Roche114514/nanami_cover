"""在**能 import torch 的那个解释器**里跑翻唱，用 JSON 行跟插件对话。

由 `cover.py` 起子进程调用：
    <runner_python> runner.py --app-root <那个安装的根>

请求（stdin，一行 JSON）：
    {"query": "...", "source": "local|url|bilibili|youtube", "pick_index": 0, "skip_rvc": false}

输出（stdout，一行一个 JSON）：
    {"type":"log","text":"..."}                                    过程日志
    {"type":"done","final":".../final_mix.wav","job_dir":"..."}      成品
    {"type":"error","message":"..."}                               失败原因

## 为什么这里**调用现成的两个 runner 脚本**，而不是复用宿主的函数

宿主 `live/music_cover_pipeline.py` 里有 `_separate_audio_separator()` 与 `run_rvc_with_rvc_python()`，
但它们盯的是老版库的 API（`Separator(...).separate()` 少了 `load_model()`；`RVCInference` 的调用约定也不一样）。
实测直接调会炸：

    ValueError: Initialization failed or model not loaded.

而这个安装里有**作者自己写好、跑通过**的两个入口：

    live/uvr_runner.py   --input X --output-dir Y --model 3_HP-Vocal-UVR.pth
    live/rvc_runner.py   --input X --output Y --model ... --index ... --device cuda:0

所以这里改成"编排"：下载（或本地文件）→ 这两个脚本 → 混音。
好处是：谁的那套 API 变了都不影响我们；坏处是：脚本的参数名变了要跟着改（失败时会明确报出来）。
"""

from __future__ import annotations

import argparse
import contextlib
import importlib
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import threading      # run_script / run_sep_subprocess 的心跳线程要用（漏了就是 NameError）
import time
import traceback
import unicodedata
from pathlib import Path
from typing import Any, Callable, Mapping

try:  # 规范 12：插件日志走 SDK 门面
    from sdk.logging import get_logger as _sdk_get_logger

    logger = _sdk_get_logger(__name__, plugin_id="community.nanami.cover")
except Exception:  # noqa: BLE001  # 子进程/独立运行时没有 sdk
    logger = logging.getLogger(__name__)

if __name__ == "__main__":
    # torch imports the standard library's queue, which shares our queue.py filename.
    sys.path.append(sys.path.pop(0))

_FFMPEG_CACHE: str = ""

# ── 协议输出：只认"真 stdout" ──────────────────────────────────────────
# 阶段代码（audio-separator / rvc_python）会直接 print，如果不隔离，
# 它会和我们写的 JSON 行抢同一个管道，轻则日志里混进怪行，重则把一行 JSON 截断。
_REAL_STDOUT = sys.stdout
_EMIT_LOCK = threading.Lock()


class _StagePrinter:
    """接住阶段代码的 print：凑成整行后当成普通日志发出去。"""

    _NOISE = ("gin_channels",)   # rvc_python 的调试输出，没必要写进歌单日志

    def __init__(self) -> None:
        self._buffer = ""

    def write(self, text: str) -> int:
        self._buffer += str(text)
        while "\n" in self._buffer:
            line, self._buffer = self._buffer.split("\n", 1)
            self._emit_line(line)
        return len(str(text))

    def flush(self) -> None:
        if self._buffer:
            line, self._buffer = self._buffer, ""
            self._emit_line(line)

    def _emit_line(self, line: str) -> None:
        body = line.strip()
        if not body or len(body) > 240:
            return
        if body.startswith(self._NOISE):
            return
        emit(type="log", text=body)


_STAGE_PRINTER = _StagePrinter()


def ffmpeg_bin(system_config: object | None = None) -> str:
    """混音/转码用的 ffmpeg。

    Windows 上装了 ffmpeg 就有 PATH，Mac 便携环境经常没有，所以顺序是：
    宿主配置（music_cover_ffmpeg_exe）-> PATH -> imageio-ffmpeg 自带的那份副本。
    """
    global _FFMPEG_CACHE
    svc = _sibling_module("svc.py")
    configured = ""
    if system_config is not None:
        configured = str(getattr(system_config, "music_cover_ffmpeg_exe", "") or "").strip()
    if configured and Path(configured).is_file() and svc.ffmpeg_usable(configured):
        _FFMPEG_CACHE = configured
        return configured
    if _FFMPEG_CACHE and Path(_FFMPEG_CACHE).is_file():
        return _FFMPEG_CACHE
    # 统一走 svc.resolve_ffmpeg：逐个候选验版本（>= 4.4），GPT-SoVITS 自带的 n4.3.2 没有 amix normalize，会被跳过
    found = svc.resolve_ffmpeg(app_root=Path.cwd())
    if not found:
        try:
            import imageio_ffmpeg

            candidate = imageio_ffmpeg.get_ffmpeg_exe()
            if svc.ffmpeg_usable(candidate):
                found = candidate
        except Exception:
            found = ""
    if not found:
        raise RuntimeError(
            "找不到可用的 ffmpeg（需要 4.4 及以上版本）。请在设置页点「一键配置 SVC 翻唱环境」，"
            "运行时包内自带 FFmpeg 8.x；或自行安装新版 ffmpeg 并加入 PATH。"
        )
    _FFMPEG_CACHE = found
    return found

AUDIO_SUFFIXES = {".wav", ".mp3", ".flac", ".m4a", ".aac", ".ogg", ".opus", ".wma"}
# 设置页算"这个模型下没下"时要问的几个目录；插件会在调用前覆盖它（空 = 只看 root）。
# 给个默认值，别让它没被赋值时把下拉整条炸掉（NameError 一次就够记一辈子）。
MODEL_DIR_HINTS: list[str] = []

# ── 常驻模式（--serve）────────────────────────────────────────────────
# 为什么要它：每首歌都起新进程的话，光 import 就要付四次
# （实测：torch 12s、+audio_separator 17s、+fairseq+rvc_python 25s，
#  一首歌光"进场费"就是 40~70 秒，比换声本身还贵）。
# 常驻进程把 import 只付一次；**模型还是一个阶段一个**，用完就卸
# （8GB 卡上三个模型同时驻留反而更慢：实测融合模式 85s vs 分进程 42s）。
_SERVE = False
_INPROC = False          # True = 重活在本进程里跑（常驻模式的默认行为）
_JOB_ID: Any = ""
_SYSTEM_CONFIG: Any = None
_SVC_PYTHON = ""
_SEP_HEARTBEAT = 20.0    # 秒：推理中每隔这么久报一次"还在跑"
# 分离/去混响用 fp16 autocast（权重仍 fp32）。实测单块 238ms → 171ms（约 1.4×）。
# 想完全按 fp32 跑（比如怀疑音质变了）：设 NANAMI_COVER_FP32=1。
_FP16 = str(os.environ.get("NANAMI_COVER_FP32", "")).strip().lower() not in ("1", "true", "yes")
UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36"
)


def emit(**payload) -> None:
    # 常驻模式下每条输出都带请求号：插件靠它把"这一行属于哪一首"分清楚，
    # 预热线程、上一首的尾巴都不会串到当前任务里。
    if _JOB_ID and "id" not in payload:
        payload["id"] = _JOB_ID
    line = json.dumps(payload, ensure_ascii=False)
    # 写协议的永远是这个"真 stdout"：阶段代码里乱七八糟的 print 会被 _StagePrinter 收走，
    # 不会和 JSON 抢同一个管道（rvc_python 就爱直接 print）。
    with _EMIT_LOCK:
        _REAL_STDOUT.write(line + "\n")
        _REAL_STDOUT.flush()


def log(text: str) -> None:
    emit(type="log", text=str(text))


def slug(text: str, max_len: int = 60) -> str:
    body = unicodedata.normalize("NFKD", str(text or ""))
    body = re.sub(r"[^\w\s\-_.]", "", body, flags=re.UNICODE)
    body = re.sub(r"\s+", "_", body.strip())
    return (body or "track")[:max_len]


# ── B 站搜索补丁：不需要登录 cookie，但要 buvid3 + UA + Referer ─────────────
def _bili_headers() -> dict[str, str]:
    return {"User-Agent": UA, "Referer": "https://www.bilibili.com/"}


def _seed_buvid(session: Any) -> None:
    try:
        spi = session.get("https://api.bilibili.com/x/frontend/finger/spi", timeout=(3, 5))
        data = (spi.json().get("data") or {}) if spi.ok else {}
        b3 = str(data.get("b_3") or "").strip()
        b4 = str(data.get("b_4") or "").strip()
        if b3:
            session.cookies.set("buvid3", b3, domain=".bilibili.com")
            if b4:
                session.cookies.set("buvid4", b4, domain=".bilibili.com")
            return
    except Exception:  # noqa: BLE001
        pass
    try:
        session.get("https://www.bilibili.com/", timeout=(4, 8))   # 兜底拿 buvid3
    except Exception as exc:  # noqa: BLE001
        log(f"（拿 buvid3 失败，继续试）{type(exc).__name__}: {exc}")


def _bili_session(*, refresh: bool = False):
    """带 buvid3 的会话（不需要登录）。进程内复用，省掉每次握手耗时。"""
    global _BILI_SESSION
    if _BILI_SESSION is not None and not refresh:
        return _BILI_SESSION
    import requests

    session = requests.Session()
    session.trust_env = False
    session.headers.update(_bili_headers())
    _seed_buvid(session)
    _BILI_SESSION = session
    return session


def patched_bilibili_search(query: str, limit: int = 8) -> list[dict]:
    import time as _time

    started = _time.time()
    session = _bili_session()
    response = session.get(
        "https://api.bilibili.com/x/web-interface/search/type",
        params={"search_type": "video", "keyword": query, "page": 1},
        timeout=(4, 10),
    )
    if response.status_code in (403, 412):
        session = _bili_session(refresh=True)
        response = session.get(
            "https://api.bilibili.com/x/web-interface/search/type",
            params={"search_type": "video", "keyword": query, "page": 1},
            timeout=(4, 10),
        )
    log(f"搜索「{query}」用时 {_time.time() - started:.1f}s")
    response.raise_for_status()
    rows = ((response.json().get("data") or {}).get("result")) or []
    out: list[dict] = []
    for row in rows:
        bvid = str(row.get("bvid") or "").strip()
        if not bvid:
            continue
        import html as _html

        title = _html.unescape(re.sub(r"<[^>]+>", "", str(row.get("title") or ""))).strip() or bvid
        out.append({"title": title, "url": f"https://www.bilibili.com/video/{bvid}", "bvid": bvid})

    kept = _filter_clean(out)
    dropped = [it for it in out if it not in kept]
    instrumental = set(_instrumental_hits(dropped))
    for it in dropped[:6]:
        title = str(it.get("title") or "")
        reason = "纯伴奏" if title in instrumental else "live/DJ 版"
        log(f"  跳过（{reason}）：{title[:40]}")
    if not dropped:
        log("  候选里没有 live/DJ/伴奏版，直接用")
    return kept[:limit]


# ── 音高：自动把成品拉到她的舒适区 ─────────────────────────────────────────
# 她的声线（XC5）在中音区最稳。源曲若是初音那种 700–800 Hz 的旋律，原样换声会挤成
# 嘶哑的喊叫；反过来男声源（140 Hz）直接换又太闷。所以按"源人声的中位音高"算一个整数半音位移。
def estimate_median_f0(path: Path, *, window_seconds: float = 45.0) -> float:
    """估源人声的中位 f0（Hz）。估不出来返回 0。"""
    try:
        import librosa
        import numpy as np

        signal, rate = librosa.load(str(path), sr=22050, mono=True, duration=window_seconds)
        if signal is None or len(signal) == 0:
            return 0.0
        f0 = librosa.yin(signal, fmin=55, fmax=1400, sr=rate)
        rms = librosa.feature.rms(y=signal)[0]
        n = min(len(f0), len(rms))
        f0, rms = f0[:n], rms[:n]
        thresh = max(float(np.percentile(rms, 30)), 1e-4)
        values = f0[(rms > thresh) & (f0 > 55) & (f0 < 1350)]
        if len(values) < 50:
            return 0.0
        return float(np.median(values))
    except Exception as exc:  # noqa: BLE001
        log(f"  音高估计失败（跳过移调）：{type(exc).__name__}: {exc}")
        return 0.0


def choose_pitch(median_hz: float, target_hz: float, max_shift: int) -> int:
    """源中位 → 目标中位，折成整数半音，并夹在 ±max_shift 内。"""
    import math

    if median_hz <= 0 or target_hz <= 0:
        return 0
    semitones = 12.0 * math.log2(float(target_hz) / float(median_hz))
    steps = int(round(semitones))
    limit = max(0, int(max_shift))
    return max(-limit, min(limit, steps))


# ── 小工具 ────────────────────────────────────────────────────────────────
def to_wav(source: Path, target: Path) -> Path:
    if source.suffix.lower() == ".wav":
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    done = subprocess.run(
        [ffmpeg_bin(), "-y", "-i", str(source), "-vn", "-ac", "2", "-ar", "44100", str(target)],
        capture_output=True, text=True, errors="replace",
    )
    if done.returncode != 0 or not target.is_file():
        raise RuntimeError(f"ffmpeg 转 wav 失败：{(done.stderr or '')[-300:]}")
    return target


# ── 搜索过滤：不拿 live 版 / DJ 版 ─────────────────────────────────────────
# 这两张表是从原项目**升级备份里的旧版管线**搬来的（现文件里被删掉了）：
#   .upgrade-backup/20260914-213616/live/music_cover_pipeline.py::_LIVE_BLOCKLIST
# 为什么重要：搜"恋爱循环"，前几条常常是演唱会现场版——现场人声有观众、混响、掌声，
# 分离出来再换声就会"发闷、发哑、带噪声"。过滤掉是第一步，比后期去混响便宜得多。
_LIVE_BLOCKLIST = [
    "live", "ライブ", "现场", "演唱会", "音乐", "音楽",
    "festival", "concert", "live at", "live in", "live ver",
    "公演", "実況", "实况", "生配信", "生放送",
]
_DJ_BLOCKLIST = [
    "dj", "dj版", "dj remix", "remix", "混音", "电音",
    "重低音", "夜店", "蹦迪", "舞曲", "慢摇", "劲爆",
    "敲击乐", "鼓点", "变速版", "加快", "tropical",
    "bootleg", "mashup", "club mix", "extended mix",
    "vip mix", "flip", "edit", "cover remix",
]


# 纯伴奏 / 卡拉OK 版：没有主唱，换声出来就是空洞的"哼"，白做一首（2026-11-13 实测点到过）。
# 注意"伴唱/和声"也一起挡——那是垫底的伴唱轨，不是主唱。
_INSTRUMENTAL_BLOCKLIST = [
    "伴奏", "純伴奏", "纯伴奏", "伴唱", "和声伴奏", "无伴奏",
    "off vocal", "off-vocal", "offvocal", "inst ver", "inst.", "instrumental",
    "karaoke", "カラオケ", "インスト", "オフボーカル", "没有主唱",
    "去人声", "消音版", "无人声版", "只剩伴奏", "backing track", "minus one",
]


def _filter_by(items: list[dict], blocklist: list[str]) -> list[dict]:
    """命中的剔掉；**全被剔光就退回原列表**（照原项目的写法：宁可给个 live 版，也别给空）。"""
    clean = [it for it in items if not any(kw in str(it.get("title") or "").lower() for kw in blocklist)]
    return clean if clean else items


def _filter_clean(items: list[dict]) -> list[dict]:
    return _filter_by(_filter_by(_filter_by(items, _LIVE_BLOCKLIST), _DJ_BLOCKLIST),
                      _INSTRUMENTAL_BLOCKLIST)


def _instrumental_hits(items: list[dict]) -> list[str]:
    """哪些标题是纯伴奏（只用于日志，方便核对闸门有没有生效）。"""
    return [str(it.get("title") or "") for it in items
            if any(kw in str(it.get("title") or "").lower() for kw in _INSTRUMENTAL_BLOCKLIST)]


_BILI_SESSION = None


def _bili_ids(session, url: str) -> tuple[str, str, str]:
    """视频页 → (aid, cid, title)。优先走轻量 JSON API，失败再抓 HTML。"""
    import re as _re

    bv = _re.search(r"(BV[A-Za-z0-9]+)", url, _re.I)
    if bv:
        try:
            view = session.get(
                "https://api.bilibili.com/x/web-interface/view",
                params={"bvid": bv.group(1)},
                timeout=(4, 8),
            )
            payload = view.json() if view.ok else {}
            data = payload.get("data") or {}
            if payload.get("code") == 0 and data.get("aid") and data.get("cid"):
                return str(data["aid"]), str(data["cid"]), str(data.get("title") or "").strip()[:80]
        except Exception:  # noqa: BLE001
            pass

    page = session.get(url, timeout=(5, 15))
    page.raise_for_status()
    match = _re.search(r'"aid":(\d+).*?"bvid":"(BV[^"]+)".*?"cid":(\d+)', page.text, _re.S)
    if not match:
        raise RuntimeError(f"视频页里找不到 aid/cid：{url}")
    title = _re.search(r'<h1[^>]*title="([^"]+)"', page.text) or _re.search(r'"title":"([^"]{1,80})"', page.text)
    return match.group(1), match.group(3), (title.group(1) if title else "").strip()



def reuse_previous_source(bvid: str, work_root: Path, target_dir: Path) -> Path | None:
    """同一首歌以前下过就直接复用（B 站 CDN 现在动辄限速到 60~200 KB/s，重下很亏）。

    只在 `<work_root>/<BV...>_*/download/source.wav` 里找：目录名带 BV 号、
    文件够大、而且能被 ffmpeg 读出来，才算数。
    """
    pattern = r"^(BV[A-Za-z0-9]+)_\d+$"
    best: Path | None = None
    best_mtime = 0.0
    try:
        candidates = list(Path(work_root).iterdir())
    except OSError:
        return None
    for entry in candidates:
        if not entry.is_dir():
            continue
        match = re.match(pattern, entry.name)
        if not match or match.group(1).lower() != str(bvid).lower():
            continue
        source = entry / "download" / "source.wav"
        if not source.is_file() or source.stat().st_size < 1_000_000:
            continue
        if source.stat().st_mtime > best_mtime:
            best, best_mtime = source, source.stat().st_mtime
    if best is None:
        return None
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / "source.wav"
    import shutil

    shutil.copy2(best, target)
    return target if target.is_file() else None


def bili_download(bvid_or_url: str, out_dir: Path) -> tuple[Path, str]:
    """直接走 B 站的 playurl 接口取音频流。

    为什么不 yt-dlp：B 站现在对视频页也上风控，yt-dlp 实测 412；而"访问首页拿 buvid3 +
    带 UA/Referer 请求 playurl"这条路是通的，也不需要登录 cookie。
    """
    import re as _re

    out_dir.mkdir(parents=True, exist_ok=True)
    session = _bili_session()
    raw = bvid_or_url.strip()
    bvid = ""
    if _re.fullmatch(r"BV[A-Za-z0-9]+", raw, _re.I):
        bvid = raw
    else:
        match = _re.search(r"(BV[A-Za-z0-9]+)", raw)
        if match:
            bvid = match.group(1)
        else:
            resolved = session.get(raw, timeout=20, allow_redirects=True)
            found = _re.search(r"(BV[A-Za-z0-9]+)", resolved.url + " " + resolved.text[:2000])
            if not found:
                raise RuntimeError(f"认不出这个链接里的 BV 号：{raw}")
            bvid = found.group(1)
    page_url = f"https://www.bilibili.com/video/{bvid}/"
    aid, cid, title = _bili_ids(session, page_url)
    log(f"B站：{bvid}（aid={aid} cid={cid}）{('《' + title + '》') if title else ''}")

    play = session.get(
        "https://api.bilibili.com/x/player/playurl"
        f"?fnval=16&fnver=0&fourk=1&avid={aid}&cid={cid}&qn=80",
        timeout=20,
    ).json()
    audio = ((play.get("data") or {}).get("dash") or {}).get("audio") or []
    if not audio:
        raise RuntimeError(f"playurl 没给音频轨（code={play.get('code')} {play.get('message')}）")
    # B 站会给一个 baseUrl + 若干 backupUrl，落在不同 CDN 上；有的 CDN 从这边连不上（实测超时）。
    # 所以按"码率从高到低、每个轨的 baseUrl 和 backupUrl 都试一遍"的顺序来。
    candidates: list[tuple[int, str]] = []
    for track in sorted(audio, key=lambda one: -(one.get("bandwidth") or 0)):
        for key in ("baseUrl", "base_url"):
            if track.get(key):
                candidates.append((track.get("bandwidth") or 0, track[key]))
        for extra in track.get("backupUrl") or track.get("backup_url") or []:
            if extra:
                candidates.append((track.get("bandwidth") or 0, extra))
    if not candidates:
        raise RuntimeError("音频轨里没有可用的 baseUrl")

    target = out_dir / "source.m4s"
    last_error = ""
    # 实测过：B 站会给 12 个候选，落在不同 CDN 上，**能连上的那个也可能只有 60 KB/s**
    # （8 MB 花 136 秒）。所以先各取 128 KB 测速，再挑快的下，别一头扎进慢节点。
    ranked = _rank_by_speed(session, candidates, page_url)
    for index, (speed, stream) in enumerate(ranked, start=1):
        host = _host_of(stream)
        for attempt in (1, 2):
            try:
                log(f"下载第 {index}/{len(ranked)} 个音源（{host}，测速 {speed / 1024:.0f} KB/s"
                    + ("，重试）" if attempt > 1 else "）"))
                written = _download_stream(session, stream, target, page_url)
                if written < 20000:
                    raise RuntimeError(f"太小（{written} 字节）")
                log(f"音频流已下载：{written} 字节")
                return to_wav(target, out_dir / "source.wav"), title
            except Exception as exc:  # noqa: BLE001
                last_error = f"{type(exc).__name__}: {str(exc)[:160]}"
                log(f"  这个源不行：{last_error}")
                # 567 是 B 站的偶发风控，等两秒重一次往往就好了；"太慢"就直接换节点
                retryable = "567" in str(exc) or "5" == str(getattr(getattr(exc, "response", None), "status_code", ""))[:1]
                if attempt == 1 and retryable:
                    import time as _t
                    _t.sleep(2.0)
                    continue
                break
    raise RuntimeError(f"所有音源都拿不到（{len(ranked)} 个）：{last_error}")


def _host_of(stream: str) -> str:
    return stream.split("/")[2] if "//" in stream else stream[:24]


def _rank_by_speed(session, candidates: list[tuple[int, str]], page_url: str) -> list[tuple[float, str]]:
    """并行对前几个不同 host 各取 128 KB 测速，按速度从高到低排序。"""
    import time as _time
    from concurrent.futures import ThreadPoolExecutor

    targets: list[tuple[str, str]] = []
    seen: set[str] = set()
    for _bandwidth, stream in candidates:
        host = _host_of(stream)
        if host in seen:
            continue
        seen.add(host)
        targets.append((host, stream))
        if len(targets) >= 4:
            break

    cookies = session.cookies.get_dict() if hasattr(session, "cookies") else {}

    def probe(item: tuple[str, str]) -> tuple[float, str] | None:
        import requests

        host, stream = item
        started = _time.time()
        try:
            with requests.Session() as probe_sess:
                probe_sess.trust_env = False
                if cookies:
                    probe_sess.cookies.update(cookies)
                response = probe_sess.get(
                    stream,
                    headers={"Referer": page_url, "User-Agent": UA, "Range": "bytes=0-131071"},
                    timeout=(3, 5),
                )
            body = response.content or b""
            elapsed = max(0.001, _time.time() - started)
            speed = len(body) / elapsed
            if len(body) < 8192:
                return None
            log(f"  测速 {host}：{speed / 1024:.0f} KB/s")
            return speed, stream
        except Exception:  # noqa: BLE001
            log(f"  测速失败 {host}（跳过）")
            return None

    probed: list[tuple[float, str]] = []
    if targets:
        with ThreadPoolExecutor(max_workers=len(targets)) as pool:
            for item in pool.map(probe, targets):
                if item is not None:
                    probed.append(item)

    if not probed:
        return [(0.0, stream) for _bandwidth, stream in candidates]
    probed.sort(key=lambda pair: -pair[0])
    chosen_urls = {one for _speed, one in probed}
    rest = [(0.0, stream) for _bandwidth, stream in candidates if stream not in chosen_urls]
    return probed + rest


def _download_stream(session, stream: str, target: Path, page_url: str) -> int:
    """流式下载 + 速度监控：太慢就早点放弃，换下一个节点。"""
    import time as _time

    # 一首歌的音轨只有 3~8 MB，所以"慢"根本不该是淘汰理由——只要能在时限内下完就行。
    # 之前设 90 KB/s + 6 秒热身，把 479 KB/s 的好节点判死过（实测：同一节点下一轮测速 520 KB/s）。
    slow_floor = 20 * 1024          # 低于 20 KB/s 才认为真死了
    watch_window = 15.0             # 给 15 秒热身（CDN 冷启动前几秒经常只有几十 KB/s）
    budget = 240.0                  # 单个节点的总时限
    written = 0
    started = _time.time()
    next_report = 2 * 1024 * 1024
    with session.get(
        stream, headers={"Referer": page_url, "User-Agent": UA},
        stream=True, timeout=(5, 30),
    ) as resp:
        resp.raise_for_status()
        with target.open("wb") as handle:
            for chunk in resp.iter_content(262144):
                if not chunk:
                    continue
                handle.write(chunk)
                written += len(chunk)
                elapsed = _time.time() - started
                if elapsed > budget:
                    raise RuntimeError(f"超过 {budget:.0f}s 还没下完（{written / 1048576:.1f} MB），换节点")
                if elapsed > watch_window and written / elapsed < slow_floor:
                    raise RuntimeError(f"太慢（{written / elapsed / 1024:.0f} KB/s），换节点")
                if written >= next_report:
                    log(f"  已下载 {written // 1048576} MB（{written / max(elapsed, 0.001) / 1024:.0f} KB/s）")
                    next_report += 2 * 1024 * 1024
    return written


# ── 融合模式：三步在同一个进程里跑 ────────────────────────────────────────
# 为什么要融合：每起一个子进程都要重新 import torch（2.8s）+ rvc_python（3.6s），
# 实测 uvr_runner 冷启 4.6s、deecho_runner 4.6s、rvc_runner 7.1s——
# 一首歌光"启动"就烧掉 15 秒左右。融合后只付一次。
def plan_pitch(median_hz: float, target_hz: float, max_shift: int,
               band: tuple[float, float] = (170.0, 450.0),
               max_down: int = 2, max_up: int = 5) -> int:
    """舒适带内不动；带外只"微调"，绝不把整首往下压。

    为什么不按目标一路拉：源中位 511 Hz 的歌，按 300 Hz 目标算就是 **-10 半音**，
    整首被压到低音区，副歌的高音全没了（2026-11-13 实测，主人原话"高音反而被压得很低"）。

    现在的规矩：
      * 带内（170–450）→ 不移；
      * 偏高 → 最多下移 `max_down`（默认 2 半音），保留原调的高音；
      * 偏低 → 最多上移 `max_up`（默认 5 半音），别把男声硬拽成女声。
    """
    if median_hz <= 0:
        return 0
    low, high = band
    if low <= median_hz <= high:
        return 0
    needed = choose_pitch(median_hz, target_hz, max_shift)
    if median_hz > high:
        return -min(max(0, int(max_down)), abs(min(0, needed)))
    return min(max(0, int(max_up)), max(0, needed))


def transpose_audio(source: Path, target: Path, semitones: int, ffmpeg: str) -> Path:
    """整轨移调（时长不变，rubberband）。semitones=0 直接复制。"""
    import shutil
    import subprocess

    target.parent.mkdir(parents=True, exist_ok=True)
    if semitones == 0:
        shutil.copy2(source, target)
        return target
    ratio = 2 ** (semitones / 12.0)
    done = subprocess.run(
        [ffmpeg, "-y", "-v", "error", "-i", str(source),
         "-filter:a", f"rubberband=pitch={ratio:.6f}",
         "-ac", "2", "-ar", "44100", str(target)],
        capture_output=True, text=True, errors="replace",
    )
    if done.returncode != 0 or not target.is_file():
        raise RuntimeError(f"伴奏移调失败：{(done.stderr or '')[-300:]}")
    return target


def _free_gpu() -> None:
    """把这一阶段占的显存真还回去。

    只调 `torch.cuda.empty_cache()` 是不够的：audio-separator / rvc-python 内部有
    循环引用（Separator ↔ model_instance 之类），`del` 之后引用计数归不了零，
    模型仍然"已分配"——实测每个阶段结束后还挂着 **886 MB**，
    `empty_cache()` 一块也拿不回来。先 `gc.collect()` 破掉环，再清缓存池，
    就能降到 8 MB。这直接影响下一步的显存峰值（之前 8 GB 卡上能顶到 7.4 GB）。
    """
    try:
        import gc

        gc.collect()
    except Exception:  # noqa: BLE001
        pass
    try:
        import torch

        torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001
        pass


def uvr_inprocess(audio: Path, out_dir: Path, model: str, model_dir: Path) -> tuple[Path, Path]:
    from audio_separator.separator import Separator

    out_dir.mkdir(parents=True, exist_ok=True)
    sep = Separator(output_dir=str(out_dir), model_file_dir=str(model_dir))
    device = getattr(sep, "torch_device", "?")
    log(f"UVR 设备：{device}（模型 {model}）")
    sep.load_model(model_filename=model)
    sep.separate(str(audio))
    # 及时把 UVR 的显存还回去：后面还要装去混响和 RVC 两个模型，
    # 8GB 的笔记本卡上三个模型同时驻留会把速度拖垮（实测融合模式反而更慢）。
    del sep
    _free_gpu()
    return find_uvr_outputs(out_dir)


def deecho_inprocess(vocals: Path, output: Path, model_dir: Path, device: str) -> None:
    from live.deecho_runner import run_deecho

    output.parent.mkdir(parents=True, exist_ok=True)
    log(f"去混响设备：{device}")
    run_deecho(str(vocals), str(output), str(model_dir), device)


def rvc_inprocess(
    source: Path,
    output: Path,
    model: str,
    index: str,
    device: str,
    version: str,
    params: dict,
) -> None:
    from rvc_python.infer import RVCInference

    output.parent.mkdir(parents=True, exist_ok=True)
    log(f"换声设备：{device}")
    rvc = RVCInference(device=device)
    rvc.load_model(model_path_or_name=model, version=version, index_path=index)
    rvc.set_params(**params)
    rvc.infer_file(str(source), str(output))


# ── 常驻模式：在同一个进程里跑重活（import 只付一次，模型用完就卸）──────────
def _with_heartbeat(label: str, func: Callable[[], Any], *, timeout: float) -> Any:
    """在后台线程里跑一段重活，主线程每 _SEP_HEARTBEAT 秒报一句"还在跑"。

    为什么不用同步调用：一个 913MB 模型要跑几十秒，界面靠这些心跳才知道
    "它没死，只是慢"。超时抛出后线程留在那儿——进程会被插件整个杀掉，
    这是常驻模式下的取舍（分进程那套能精确 kill 单步，但要多付 17 秒 import）。
    """
    box: dict[str, Any] = {}

    def work() -> None:
        try:
            box["value"] = func()
        except BaseException as exc:  # noqa: BLE001
            box["error"] = exc

    started = time.time()
    thread = threading.Thread(target=work, name=f"nanami-{label}", daemon=True)
    thread.start()
    while thread.is_alive():
        thread.join(_SEP_HEARTBEAT)
        if thread.is_alive():
            emit(type="log", text=f"  仍在{label}（已 {time.time() - started:.0f}s）…")
            if time.time() - started > timeout:
                raise RuntimeError(f"{label}超时（>{int(timeout)}s）")
    if "error" in box:
        raise box["error"]
    return box.get("value")


def _check_stems(files: list[Path], stage: str, *, min_bytes: int = 4096) -> list[Path]:
    """阶段产出验收：缺文件 / 0 字节 / 没有 WAV 头，都当面报错。

    必须验：audio-separator 写文件失败时**只 log 不抛**（实测磁盘满了打一句
    `[Errno 28] No space left on device` 之后照样返回"成功"），0 字节的 wav 会一路流到
    换声，最后变成一句莫名其妙的 `av.error.InvalidDataError`。
    在这里拦下来，上层就能按原来的兜底走（退回 UVR / 跳过去混响）。
    """
    good: list[Path] = []
    bad: list[str] = []
    for one in files:
        path = Path(one)
        try:
            size = path.stat().st_size
        except OSError:
            size = -1
        if size < min_bytes:
            bad.append(f"{path.name}（{size} 字节）")
            continue
        if path.suffix.lower() == ".wav":
            try:
                with path.open("rb") as handle:
                    head = handle.read(4)
            except OSError as exc:
                bad.append(f"{path.name}（读不了：{exc}）")
                continue
            if head != b"RIFF":
                bad.append(f"{path.name}（不是 WAV 头）")
                continue
        good.append(path)
    if bad:
        raise RuntimeError(f"{stage}产出不完整：{'；'.join(bad)}（磁盘满了？）")
    return good


def _tune_cuda() -> None:
    """打开 TF32（实测值 5~10%）。

    注意**不要**打开 `cudnn.benchmark`：它是进程级开关，而换声那一步的形状每首都不一样，
    一开就变成"每个新形状都去试几种卷积算法"，实测把换声从 33s 拖到 53s。
    分离那边形状固定，由 `_sep_inproc` 自己临时开、用完还原。
    """
    try:
        import torch

        if not torch.cuda.is_available():
            return
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    except Exception:  # noqa: BLE001
        logger.debug("nanami_cover: 设置 GPU 开关失败", exc_info=True)


@contextlib.contextmanager
def _benchmark_mode(enabled: bool):
    """临时改 cudnn.benchmark，退出时还原（别把换声那一步带进 autotune 地狱）。"""
    try:
        import torch

        previous = torch.backends.cudnn.benchmark
        torch.backends.cudnn.benchmark = bool(enabled)
    except Exception:  # noqa: BLE001
        yield
        return
    try:
        yield
    finally:
        try:
            torch.backends.cudnn.benchmark = previous
        except Exception:  # noqa: BLE001
            pass


def _wrap_autocast(sep: Any) -> bool:
    """给分离/去混响模型套一层 fp16 autocast（实测单块 238ms → 171ms，约 1.4×）。

    只对前向包 autocast、权重仍是 fp32：autocast 会自己决定哪步用半精度，
    不像 `.half()` 那样把 STFT 的窗函数也半精度化（那样会直接报 dtype 不匹配）。
    任何一步出错都不影响功能——最坏情况是慢回去，不会算错。
    """
    net = getattr(getattr(sep, "model_instance", None), "model_run", None)
    if net is None:
        return False
    try:
        import torch

        if not torch.cuda.is_available():
            return False
        original = net.forward

        def forward(*args: Any, **kwargs: Any) -> Any:
            with torch.autocast("cuda", dtype=torch.float16):
                return original(*args, **kwargs)

        net.forward = forward
        return True
    except Exception:  # noqa: BLE001
        logger.debug("nanami_cover: 套 autocast 失败，回退 fp32", exc_info=True)
        return False


def _sep_inproc(mode: str, source: Path, out_dir: Path, model: str, model_dir: Path,
                *, lean: bool = False, sep_overlap: int = 2) -> list[Path]:
    """在本进程里跑 audio-separator，跑完把模型卸掉（别让它和下一阶段的模型一起挤显存）。"""
    from audio_separator.separator import Separator

    _sibling_module("sep_runner.py").register_extra_models(Separator)
    out_dir.mkdir(parents=True, exist_ok=True)
    kwargs: dict[str, Any] = {"output_dir": str(out_dir)}
    if model_dir:
        kwargs["model_file_dir"] = str(model_dir)
    # 和 sep_runner.py 的 lean 参数保持一致：窗口小一点、重叠少一点，速度换质量
    kwargs["mdxc_params"] = {
        "segment_size": 128 if lean else 256,
        "override_model_segment_size": bool(lean),
        "batch_size": 1 if lean else 2,
        "overlap": min(sep_overlap, 2) if lean else sep_overlap,
        "pitch_shift": 0,
    }
    _tune_cuda()
    sep = None
    try:
        sep = Separator(**kwargs)
        emit(type="log", text=f"  设备：{getattr(sep, 'torch_device', '?')}（{mode}）")
        sep.load_model(model_filename=model)
        if _FP16 and _wrap_autocast(sep):
            emit(type="log", text="  精度：fp16 autocast + TF32（快 ~1.4×，权重仍 fp32）")
        with _benchmark_mode(True), contextlib.redirect_stdout(_STAGE_PRINTER):
            produced = sep.separate(str(source)) or []
    finally:
        del sep
        _free_gpu()
    files: list[Path] = []
    for one in produced:
        path = Path(str(one))
        files.append(path if path.is_absolute() else out_dir / path.name)
    return files


def _sep_run(mode: str, source: Path, out_dir: Path, model: str, model_dir: Path,
             *, timeout: float = 1800.0, lean: bool = False, sep_overlap: int = 2) -> list[Path]:
    """分离 / 去混响的统一入口：常驻模式在本进程里跑，否则起 sep_runner.py。"""
    if _INPROC:
        return _with_heartbeat(
            "推理",
            lambda: _sep_inproc(mode, source, out_dir, model, model_dir, lean=lean, sep_overlap=sep_overlap),
            timeout=timeout,
        )
    return run_sep_subprocess(mode, source, out_dir, model, model_dir, timeout=timeout,
                              lean=lean, sep_overlap=sep_overlap)


def _rvc_load_model(rvc: Any, model: str, index: str, version: str) -> None:
    """rvc-python 各版本 `load_model` 的参数名不一样（0.1.x 之间就换过），挑它认识的那个。"""
    import inspect

    params = set(inspect.signature(rvc.load_model).parameters) - {"self"}
    kwargs: dict[str, Any] = {}
    for name in ("model_path_or_name", "model_path", "pth_path", "path"):
        if name in params:
            kwargs[name] = model
            break
    else:
        if len(params) == 1:
            rvc.load_model(model)
            return
        kwargs["model_path"] = model
    if index:
        for alias in ("index_path", "index", "index_file", "feature_index_path"):
            if alias in params:
                kwargs[alias] = index
                break
    for alias in ("version", "model_version", "rvc_version"):
        if alias in params:
            kwargs[alias] = version
            break
    rvc.load_model(**kwargs)


def _rvc_inproc(source: Path, output: Path, model: str, index: str, device: str,
                version: str, params: dict) -> None:
    """在本进程里跑换声，跑完把 net_g / hubert 放掉。"""
    from rvc_python.infer import RVCInference

    output.parent.mkdir(parents=True, exist_ok=True)
    rvc = RVCInference(device=device)
    try:
        emit(type="log", text=f"  设备：{device}")
        with contextlib.redirect_stdout(_STAGE_PRINTER):
            _rvc_load_model(rvc, model, index, version)
            rvc.set_params(**params)
            rvc.infer_file(str(source), str(output))
    finally:
        try:
            vc = getattr(rvc, "vc", None)
            if vc is not None:
                vc.net_g = None
                vc.hubert_model = None
        except Exception:  # noqa: BLE001
            logger.debug("nanami_cover: 释放换声模型失败", exc_info=True)
        del rvc
        _free_gpu()


def _rvc_run(source: Path, output: Path, model: str, index: str, device: str,
             version: str, params: dict, rvc_script: Path, root: Path,
             *, timeout: float = 1800.0) -> None:
    """换声的统一入口：常驻模式在本进程里跑，否则起 rvc_runner.py。"""
    if _INPROC:
        _with_heartbeat(
            "换声",
            lambda: _rvc_inproc(source, output, model, index, device, version, params),
            timeout=timeout,
        )
        return
    args = [
        "--input", str(source), "--output", str(output),
        "--model", model, "--index", index, "--device", device, "--version", version,
        "--f0-method", str(params.get("f0method", "rmvpe")),
        "--pitch", str(params.get("f0up_key", 0.0)),
        "--index-rate", str(params.get("index_rate", 0.3)),
        "--filter-radius", str(params.get("filter_radius", 3)),
        "--resample-sr", str(params.get("resample_sr", 0)),
        "--rms-mix-rate", str(params.get("rms_mix_rate", 0.25)),
        "--protect", str(params.get("protect", 0.33)),
    ]
    run_script(sys.executable, rvc_script, args, root)


_MUSIC_COVER_DEFAULTS: dict[str, Any] = {
    "music_cover_work_dir": "./data/music_cover",
    "music_cover_yt_dlp_exe": "",
    "music_cover_ffmpeg_exe": "",
    "music_cover_uvr_cmd_template": "",
    "music_cover_rvc_cmd_template": "",
    "music_cover_rvc_model_path": "",
    "music_cover_rvc_index_path": "",
    "music_cover_rvc_device": "cuda:0",
    "music_cover_rvc_model_version": "v2",
    "music_cover_rvc_f0_method": "rmvpe",
    "music_cover_rvc_pitch": 0.0,
    "music_cover_rvc_index_rate": 0.75,
    "music_cover_rvc_filter_radius": 3,
    "music_cover_rvc_resample_sr": 0,
    "music_cover_rvc_rms_mix_rate": 0.25,
    "music_cover_rvc_protect": 0.33,
    "music_cover_models_dir": "",
}


# ── 直接读 system_config.yaml（绕开 ConfigManager 的全量校验与公网 IP 测速）──
def _sys_config() -> Any:
    global _SYSTEM_CONFIG
    if _SYSTEM_CONFIG is None:
        from types import SimpleNamespace

        values = dict(_MUSIC_COVER_DEFAULTS)
        cfg_path = Path("data/config/system_config.yaml")
        if cfg_path.is_file():
            try:
                import yaml

                raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
                if isinstance(raw, dict):
                    for key in values:
                        if raw.get(key) is not None:
                            values[key] = raw[key]
            except Exception as exc:  # noqa: BLE001
                logger.warning("nanami_cover: 读取 %s 失败（改用默认）：%s", cfg_path, exc)
        _SYSTEM_CONFIG = SimpleNamespace(**values)
    return _SYSTEM_CONFIG


# ── TensorRT 快速通道检测 & 去混响（audio-separator 通道：可按模型名换）──────
def _trt_fast_path(env_key: str, module_name: str, model_name: str, root: Path) -> Any | None:
    if os.environ.get(env_key, "1").strip().lower() in ("0", "false", "no", "off"):
        return None
    try:
        module = _sibling_module(module_name)
        if model_name == module.TARGET_MODEL and bool(module.available(root)):
            return module
    except Exception:  # noqa: BLE001
        pass
    return None


def _managed_trt(root: Path, component: str, model_name: str) -> Any | None:
    if os.environ.get("NANAMI_COVER_TRT", "1").strip().lower() in ("0", "false", "no", "off"):
        return None
    from importlib import import_module

    module = import_module(".trt_worker", __package__) if __package__ else import_module("trt_worker")
    if model_name == module.COMPONENTS[component]["model"] and module.enabled(root, component):
        return module
    return None


def _managed_trt_sep(root: Path, model_name: str) -> Any | None:
    return _managed_trt(root, "sep", model_name)


def _managed_trt_dereverb(root: Path, model_name: str) -> Any | None:
    return _managed_trt(root, "dereverb", model_name)


def _legacy_roformer(root: Path, component: str, model_name: str) -> Any | None:
    if os.environ.get("NANAMI_COVER_TRT", "1").strip().lower() in ("0", "false", "no", "off"):
        return None
    # A managed disable or circuit breaker also suppresses the legacy engine for the same model.
    trt = _sibling_module("trt_worker.py")
    runtime_id = trt.active_runtime(root)
    if ((trt.install_dir(root, runtime_id) / "disabled").exists()
            or trt.is_blacklisted(root, component, runtime_id=runtime_id)):
        return None
    return _trt_fast_path(f"NANAMI_COVER_{component.upper()}_TRT", f"{component}_trt.py", model_name, root)


def dereverb_trt_available(root: Path, model_name: str) -> bool:
    return bool(_managed_trt_dereverb(root, model_name) or _legacy_roformer(root, "dereverb", model_name))


def sep_trt_available(root: Path, model_name: str) -> bool:
    return bool(_managed_trt_sep(root, model_name) or _legacy_roformer(root, "sep", model_name))


def _run_trt_worker(module: Any, component: str, source: Path, out_dir: Path, root: Path) -> list[Path]:
    svc = _sibling_module("svc.py")
    python = svc.resolve_svc_python(_SVC_PYTHON, root)
    cmd = [str(python), "-B", "-u", str(module.__file__), component, "--root", str(root.resolve()),
           "--input", str(source.resolve()), "--output-dir", str(out_dir.resolve())]
    env = svc.python_environment(python, root)
    payload = _run_stream_worker(cmd, f"TensorRT {component}", timeout=1800.0, heartbeat=_SEP_HEARTBEAT, env=env)
    return [Path(name) for name in payload["files"]]


def _run_managed_trt(module: Any, component: str, source: Path, out_dir: Path, root: Path) -> list[Path]:
    runtime_id = module.active_runtime(root)
    signature = module.read_ready(root, component, runtime_id).get("gpu_sig")
    previous = module.read_blacklist(root, runtime_id).get(component, {}).get(signature)
    ort = sys.modules.get("onnxruntime")
    ort_file = getattr(ort, "__file__", "")
    ort_dir = module.install_dir(root, runtime_id) / "ort"
    compatible = ort is None or (ort_file and Path(ort_file).resolve().is_relative_to(ort_dir.resolve()))
    try:
        if _INPROC and sys.version_info[:2] == (3, 11) and compatible:
            say = lambda text: emit(type="log", text=f"  {text}")
            if component == "sep":
                files = list(module.run_sep(root, source, out_dir, log=say))
            else:
                files = [module.run_dereverb(root, source, out_dir, log=say)]
        else:
            files = _run_trt_worker(module, component, source, out_dir, root)
        if len(files) != (2 if component == "sep" else 1):
            raise RuntimeError("TensorRT 产物数量不符")
        return _check_stems(files, module.COMPONENTS[component]["label"])
    except Exception as exc:
        current = module.read_blacklist(root, runtime_id).get(component, {}).get(signature)
        # The worker records inference failures. The runner covers worker crashes and invalid output files.
        unavailable = isinstance(exc, module.TRTUnavailable) or str(exc).startswith("TRTUnavailable:")
        if signature and current == previous and not unavailable:
            try:
                module.record_failure(root, component, signature, str(exc), runtime_id=runtime_id)
            except OSError as error:
                emit(type="log", text=f"TensorRT 保护状态写入失败：{error}")
        raise


def _run_trt_sep(module: Any, source: Path, out_dir: Path, root: Path) -> tuple[Path, Path]:
    vocals, instrumental = _run_managed_trt(module, "sep", source, out_dir, root)
    return vocals, instrumental


def _run_trt_dereverb(module: Any, source: Path, out_dir: Path, root: Path) -> Path:
    return _run_managed_trt(module, "dereverb", source, out_dir, root)[0]


# 产物的两个 stem 是 noreverb / reverb，取 noreverb（干声）。
def dereverb_with_separator(
    source: Path,
    out_dir: Path,
    model_name: str,
    model_dir: Path,
    app_root: Path | None = None,
    *,
    sep_overlap: int = 2,
) -> Path:
    root = app_root or Path(".")
    managed = _managed_trt_dereverb(root, model_name)
    trt_mod = managed or _legacy_roformer(root, "dereverb", model_name)
    if trt_mod is not None:
        try:
            emit(type="log", text=f"去混响（TensorRT 加速）：{model_name}")
            if managed:
                return _run_trt_dereverb(managed, source, out_dir, root)
            dry = trt_mod.dereverb(
                source,
                out_dir,
                log=lambda text: emit(type="log", text=f"  {text}"),
                app_root=root,
            )
            return _check_stems([dry], "去混响")[0]
        except Exception as exc:  # noqa: BLE001
            emit(type="log", text=f"去混响 TRT 加速失败，回退 audio-separator：{type(exc).__name__}: {exc}")
            _free_gpu()

    emit(type="log", text=f"去混响（audio-separator）：{model_name}")
    roomy, note = _gpu_headroom(3200)
    emit(type="log", text=f"  显存预检：{note}" + ("" if roomy else " → 用省显存参数（会慢一些）"))
    files_from_script = _sep_run("dereverb", source, out_dir, model_name, model_dir,
                                 timeout=1800.0, lean=not roomy, sep_overlap=sep_overlap)
    produced = _check_stems(files_from_script, "去混响")
    # 子进程已经把路径都拼好了（绝对路径）；这里只挑干声。
    files = [Path(one) for one in produced]
    emit(type="log", text="去混响产物：" + ", ".join(one.name for one in files))
    return _sibling_module("sep_runner.py").pick_dry(files)


DEREVERB_CATALOG: tuple[tuple[str, str, str, str], ...] = (
    ("dereverb_bs_roformer_anvuew_sdr_22.5050.ckpt", "BS-Roformer（推荐轻量）", "很干净", "较快"),
    ("dereverb_mel_band_roformer_less_aggressive_anvuew_sdr_18.8050.ckpt",
     "Roformer 温和", "最自然", "慢"),
    ("dereverb_mel_band_roformer_anvuew_sdr_19.1729.ckpt", "Roformer 标准", "更彻底", "慢"),
    ("MDX23C-De-Reverb-aufr33-jarredou.ckpt", "MDX23C", "一般", "中"),
    ("UVR-DeEcho-DeReverb.pth", "FoxJoy", "削得狠", "快"),
    ("UVR-De-Reverb-aufr33-jarredou.pth", "VR DeReverb", "一般", "快"),
)
# 注意：这里的 value 必须是 **audio-separator 认识的文件名**，不是别处见过的简称。
# 以前写成 "MDX23C-De-Reverb" / "UVR-De-Reverb" 这类简称，下载和推理都会报"找不到模型"
# （设置页现在会把失败原因显示出来，所以这类错名会当场露出来）。


def dereverb_model_choices(
    root: Path,
    current: str = "",
    *,
    progress: Mapping[str, float] | None = None,
    model_dirs: list[str] | None = None,
) -> list[dict[str, str]]:
    """设置页下拉：去混响模型，同样标质量与速度（下载中带百分比）。"""

    folders = dict.fromkeys((
        root / "data/models/uvr_models", root / "data/models/uvr_deecho",
        *(Path(hint) for hint in (MODEL_DIR_HINTS if model_dirs is None else model_dirs)),
    ))

    def _downloaded(value: str) -> bool:
        candidates = [root / value]
        for folder in folders:
            for suffix in ("", ".pth", ".ckpt"):
                candidates.append(folder / f"{value}{suffix}")
        return any(one.is_file() for one in candidates)

    def _label(value: str, name: str, quality: str, speed: str) -> str:
        return _model_label(
            name, quality, speed,
            downloaded=_downloaded(value),
            percent=(progress or {}).get(value),
        )

    options = [{"value": "", "label": "不做去混响（录音室源可以关）"}]
    options += [
        {
            "value": value,
            "label": _label(value, name, quality, speed),
        }
        for value, name, quality, speed in DEREVERB_CATALOG
    ]
    if current and all(option["value"] != current for option in options):
        options.insert(1, {
            "value": current,
            "label": _label(current, "自定义", "未知", "未知"),
        })
    return options


class StageTimer:
    """记每一步的墙钟耗时，最后一行把账算清楚（不然只能说"感觉慢"）。"""

    def __init__(self) -> None:
        import time as _time

        self._time = _time
        self.started = _time.time()
        self._last = self.started
        self.rows: list[tuple[str, float]] = []

    def mark(self, name: str) -> None:
        now = self._time.time()
        self.rows.append((name, now - self._last))
        self._last = now

    def summary(self) -> str:
        total = self._time.time() - self.started
        body = "｜".join(f"{name} {seconds:.1f}s" for name, seconds in self.rows)
        return f"耗时明细：{body}｜合计 {total:.1f}s"


def _no_window() -> dict:
    """Windows 上别弹出黑框（子进程用）。"""
    import os as _os

    if _os.name != "nt":
        return {}
    import subprocess as _sp

    return {"creationflags": getattr(_sp, "CREATE_NO_WINDOW", 0x08000000)}


# ── audio-separator 的统一调用（子进程）─────────────────────────────────────
def _sep_script() -> Path:
    return Path(__file__).resolve().parent / "sep_runner.py"


class HeavyLock:
    """跨进程互斥：同一时刻只允许一个"重活"（分离/去混响/换声）在跑。

    为什么要它：插件自己的队列是串行的，但**手动跑一次 CLI**（或重开一个会话）
    就会变成两个 913MB 模型同时抢 8GB 显存——实测 GPU 直接 100%/7.7GB，
    两边都慢十几倍，看起来就是"卡住"。
    """

    def __init__(self, path: Path, timeout: float = 1800.0) -> None:
        self.path = Path(path)
        self.timeout = timeout
        self._held = False

    def __enter__(self) -> "HeavyLock":
        import time as _time

        self.path.parent.mkdir(parents=True, exist_ok=True)
        started = _time.time()
        while True:
            try:
                handle = open(self.path, "x")
                handle.write(f"{os.getpid()}\n")
                handle.close()
                self._held = True
                return self
            except FileExistsError:
                # 老锁没人清（进程被杀）：超过 stale 时间就抢过来
                try:
                    age = _time.time() - self.path.stat().st_mtime
                    if age > 6 * 3600:
                        self.path.unlink(missing_ok=True)
                        continue
                except OSError:
                    pass
                if _time.time() - started >= self.timeout:
                    raise RuntimeError("等另一个重任务等太久了（6 分钟），先不跑")
                emit(type="log", text="  另一个重任务在跑，等它结束…")
                _time.sleep(10)

    def __exit__(self, *exc_info) -> None:
        if self._held:
            try:
                self.path.unlink(missing_ok=True)
            except OSError:
                pass
            self._held = False


def run_sep_subprocess(
    mode: str,
    source: Path,
    out_dir: Path,
    model: str,
    model_dir: Path,
    *,
    timeout: float = 1800.0,
    heartbeat: float = 20.0,
    lean: bool = False,
    sep_overlap: int = 2,
) -> list[Path]:
    payload = _run_sep_worker(mode, source, out_dir, model, model_dir, timeout=timeout,
                              heartbeat=heartbeat, lean=lean, sep_overlap=sep_overlap)
    return [Path(one) for one in payload["files"]]


def _run_sep_worker(mode: str, source: Path, out_dir: Path, model: str, model_dir: Path, *,
                    timeout: float = 1800.0, heartbeat: float = 20.0, lean: bool = False,
                    sep_overlap: int = 2, stage_args: tuple[str, ...] = ()) -> dict:
    """Run the isolated separator and forward its stage logs while it works."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, str(_sep_script()),
           "--mode", mode, "--input", str(source), "--output-dir", str(out_dir),
           "--model", model, "--timeout", str(timeout),
           "--overlap", str(min(sep_overlap, 2) if lean else sep_overlap), *stage_args]
    if model_dir:
        cmd.extend(["--model-dir", str(model_dir)])
    if lean:
        # 显存被宿主占满时：窗口小一点、重叠少一点，速度换质量（默认不动）
        cmd.extend(["--segment-size", "128"])

    return _run_stream_worker(cmd, mode, timeout=timeout, heartbeat=heartbeat, env=os.environ)


def _run_stream_worker(cmd: list[str], mode: str, *, timeout: float, heartbeat: float,
                       env: Mapping[str, str]) -> dict:
    # stderr 必须并进 stdout：audio-separator 用 tqdm 往 stderr 刷进度条，
    # 我们只读 stdout 的话，64KB 管道一满子进程就卡死在 write 上——
    # 表现就是"模型明明算完了（文件都写出来了），父进程还在等"。
    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        encoding="utf-8", errors="replace", bufsize=1, **_no_window(),
        env={**env, "PYTHONIOENCODING": "utf-8"},
    )
    started = time.monotonic()
    stop = threading.Event()
    expired = threading.Event()

    def _watch() -> None:
        deadline = started + timeout + 5  # 给子进程留时间报出自己的超时错误
        while not stop.wait(min(heartbeat, max(0.0, deadline - time.monotonic()))):
            if time.monotonic() >= deadline:
                if proc.poll() is None:
                    expired.set()
                    proc.kill()
                return
            emit(type="log", text=f"  仍在推理（已 {time.monotonic() - started:.0f}s）…")

    watcher = threading.Thread(target=_watch, daemon=True)
    watcher.start()

    payload: dict = {}
    assert proc.stdout is not None
    try:
        with proc.stdout:
            for line in proc.stdout:
                line = line.strip()
                if not line.startswith("{"):
                    if line and len(line) <= 120 and "%|" not in line:
                        emit(type="log", text=line)
                    continue
                try:
                    data = json.loads(line)
                except ValueError:
                    continue
                if data.get("status") == "log":
                    emit(type="log", text=f"  {data.get('message')}")
                elif data.get("status") in ("ok", "error"):
                    payload = data
        code = proc.wait()
    finally:
        stop.set()
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    if expired.is_set():
        raise RuntimeError(f"{mode} 超时（>{int(timeout)}s），已杀掉子进程")
    if code != 0 or payload.get("status") != "ok":
        raise RuntimeError(payload.get("message") or f"{mode} 退出码 {code}")
    emit(type="log", text=f"  {mode} 用时 {payload.get('elapsed', '?')}s，产物 {len(payload['files'])} 个")
    return payload


def _gpu_headroom(need_mb: int = 2500) -> tuple[bool, str]:
    """起大模型前先看看显存够不够（宿主自己的 TTS/LLM 常年占着几个 G）。"""
    """起大模型前先看看显存够不够，别等它无声无息地消失。"""
    try:
        import torch

        if not torch.cuda.is_available():
            return True, "无 CUDA（走 CPU）"
        free, total = torch.cuda.mem_get_info()
        free_mb = free / 1048576
        if free_mb < need_mb:
            return False, f"显存只剩 {free_mb:.0f} MB（大模型要 ~{need_mb} MB）"
        return True, f"显存空闲 {free_mb:.0f} MB"
    except Exception:  # noqa: BLE001
        return True, "查不到显存（跳过预检）"


# ── 分离（人声 / 伴奏）：audio-separator 通道，可换成 Roformer 族 ────────────
# ── 三轨分离（主唱 / 伴唱 / 伴奏）────────────────────────────────────────
def _sibling_module(filename: str) -> Any:
    """按文件加载同目录的模块（runner.py 是被当脚本执行的，用不了相对 import）。"""
    cache = globals().setdefault("_SIBLING_MODULES", {})
    if filename in cache:
        return cache[filename]
    import importlib.util as _util

    path = Path(__file__).resolve().parent / filename
    spec = _util.spec_from_file_location(f"cover_{Path(filename).stem}", path)
    module = _util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    cache[filename] = module
    return module


def duality_available(root: Path) -> bool:
    try:
        return bool(_sibling_module("duality.py").available(root))
    except Exception:  # noqa: BLE001
        return False


def split_triple(audio: Path, out_dir: Path, root: Path) -> tuple[Path, Path]:
    """三轨分离 → (主唱, 伴奏)。伴唱丢弃：换声只该唱主唱那条。"""
    module = _sibling_module("duality.py")
    stems = module.split(audio, out_dir, log=lambda text: emit(type="log", text=f"  {text}"),
                         app_root=root)
    return stems["lead"], stems["instrumental"]


def _separator_dir(filename: str, default: Path, root: Path) -> Path:
    for directory in (default, root / "data/models/uvr_models", root / "tmp/svc_test/cache/uvr_models"):
        if (directory / filename).is_file() and not (directory / f"{filename}.nanami-partial").is_file():
            return directory
    return default


def separate_cover_stems(audio, job_dir, root, system_config, uvr_script, *,
                         sep_model, model_dir, harmony_mode, karaoke_model, fused,
                         sep_overlap=2, degraded=None):
    """Retain the two-stem instrumental when refining lead and backing vocals."""
    if degraded is None:
        degraded = []
    triple = harmony_mode in ("keep", "triple")
    use_duality = triple and duality_available(root)
    karaoke_ckpt = triple and karaoke_model.lower().endswith(".ckpt")
    karaoke_dir = _separator_dir(karaoke_model, model_dir, root) if karaoke_ckpt else model_dir
    if karaoke_ckpt and not (karaoke_dir / karaoke_model).is_file():
        log(f"和声分离模型未下载：{karaoke_model}，改用 "
            + ("Duality 原始混音" if use_duality else "完整人声"))
        karaoke_ckpt = False
        karaoke_model = "duality_mix"
        degraded.append("karaoke")

    vocals = instrumental = None
    uvr_out, stems_dir = job_dir / "separated", job_dir / "stems"
    sep_dir = _separator_dir(sep_model, model_dir, root) if sep_model else model_dir
    legacy_duality = use_duality and karaoke_model == "duality_vocals"
    if sep_model and (not legacy_duality or (sep_dir / sep_model).is_file()):
        try:
            vocals, instrumental = separate_with_separator(
                audio, uvr_out, sep_model, sep_dir, app_root=root, sep_overlap=sep_overlap,
            )
        except Exception as exc:  # noqa: BLE001
            log(f"Roformer 分离失败：{type(exc).__name__}: {exc}")
            degraded.append("separator")
            _free_gpu()

    def uvr_stems():
        if not uvr_script.is_file():
            raise FileNotFoundError(f"找不到 {uvr_script}")
        model = str(getattr(system_config, "music_cover_uvr_model", "") or "3_HP-Vocal-UVR.pth")
        log("分离人声/伴奏（UVR）…")
        if fused:
            return uvr_inprocess(audio, uvr_out, model, model_dir)
        run_script(sys.executable, uvr_script,
                   ["--input", str(audio), "--output-dir", str(uvr_out), "--model", model], root)
        return find_uvr_outputs(uvr_out)

    if vocals is None and (karaoke_ckpt or not use_duality):
        vocals, instrumental = uvr_stems()
    if karaoke_ckpt:
        try:
            log(f"和声分离（两段分离）：{karaoke_model}")
            lead, backing = separate_with_separator(
                vocals, stems_dir, karaoke_model, karaoke_dir, app_root=root,
                sep_overlap=sep_overlap, karaoke=True,
            )
            lead_target, backing_target = stems_dir / "lead.wav", stems_dir / "backing.wav"
            lead.replace(lead_target)
            backing.replace(backing_target)
            return lead_target, instrumental, backing_target
        except Exception as exc:  # noqa: BLE001
            log(f"和声分离失败：{type(exc).__name__}: {exc}，改用 "
                + ("Duality 原始混音" if use_duality else "完整人声"))
            degraded.append("karaoke")
            _free_gpu()

    if use_duality:
        split_source = vocals if legacy_duality and vocals is not None else audio
        for candidate in dict.fromkeys((split_source, audio)):
            try:
                log(f"和声分离（Duality {'完整人声' if candidate != audio else '原始混音'}）…")
                lead, residual = split_triple(candidate, stems_dir, root)
                backing = stems_dir / "backing.wav"
                mix_stem = residual if legacy_duality and candidate == audio else instrumental or residual
                return lead, mix_stem, backing if backing.is_file() else None
            except Exception as exc:  # noqa: BLE001
                log(f"Duality 和声分离失败：{type(exc).__name__}: {exc}")
                _free_gpu()
        degraded.append("duality")
    if vocals is None:
        vocals, instrumental = uvr_stems()
    return vocals, instrumental, None


def _run_cover_sep_pipeline(audio: Path, job_dir: Path, sep_model: str, sep_dir: Path, *,
                            karaoke_model: str, karaoke_dir: Path, dereverb_model: str,
                            dereverb_dir: Path, sep_overlap: int) -> dict:
    roomy, note = _gpu_headroom(3200)
    log(f"显存预检：{note}" + ("" if roomy else " → 用省显存参数"))
    stage_args = (
        "--karaoke-model", karaoke_model, "--karaoke-model-dir", str(karaoke_dir),
        "--karaoke-out-dir", str(job_dir / "stems"),
        "--dereverb-model", dereverb_model, "--dereverb-model-dir", str(dereverb_dir),
        "--dereverb-out-dir", str(job_dir / "dereverb"),
    )
    result = _run_sep_worker("pipeline", audio, job_dir / "separated", sep_model, sep_dir,
                             lean=not roomy, sep_overlap=sep_overlap, stage_args=stage_args)
    _check_stems([Path(result[name]) for name in ("vocals", "instrumental", "backing", "dereverb")
                  if result.get(name)], "分离与去混响")
    return result


def _dereverb_cover_vocals(vocals: Path, job_dir: Path, root: Path, system_config, *,
                           model: str, model_dir: Path, legacy: bool, fused: bool,
                           sep_overlap: int) -> Path | None:
    try:
        if model:
            dry = dereverb_with_separator(vocals, job_dir / "dereverb", model, model_dir,
                                          app_root=root, sep_overlap=sep_overlap)
            log(f"已去混响（{model}）")
            return dry
        if legacy:
            out = job_dir / "deecho" / "vocals_deecho.wav"
            out.parent.mkdir(parents=True, exist_ok=True)
            legacy_dir = root / "data/models/uvr_deecho"
            device = device_of(system_config)
            if fused:
                deecho_inprocess(vocals, out, legacy_dir, device)
            else:
                run_script_raw(sys.executable, root / "live/deecho_runner.py", [
                    "--input", str(vocals), "--output", str(out),
                    "--model-dir", str(legacy_dir), "--device", device,
                ], root, expect=out)
            log("已去混响（VR-DeEchoAggressive）")
            return out
    except Exception as exc:  # noqa: BLE001
        log(f"去混响失败，改用原人声：{type(exc).__name__}: {exc}")
    finally:
        if model or legacy:
            _free_gpu()
    return None


def _prepare_cover_stems(audio: Path, job_dir: Path, root: Path, system_config, uvr_script: Path,
                        request: dict, *, harmony_mode: str, karaoke_model: str,
                        sep_overlap: int) -> tuple[Path, Path | None, Path | None, Path | None, bool]:
    """Resolve cached stems or run the requested separation and dereverb stages."""
    svc = _sibling_module("svc.py")
    skip_uvr = bool(request.get("skip_uvr"))
    skip_deecho = bool(request.get("skip_deecho"))
    fused = bool(request.get("fused", False))
    model_dir_setting = str(request.get("model_dir") or "").strip()
    model_dir = svc.rooted_path(model_dir_setting or "data/models/uvr_models", root)
    sep_model = str(request.get("separator_model") or "").strip()
    dereverb_model = str(request.get("dereverb_model") or "").strip()
    dry_model = "" if skip_deecho else dereverb_model
    dry_dir = _separator_dir(dry_model, svc.rooted_path(
        model_dir_setting or system_config_music_models(system_config), root), root)
    legacy_dry = (not skip_deecho and not dry_model and (root / "live/deecho_runner.py").is_file()
                  and (root / "data/models/uvr_deecho").is_dir())
    triple = not skip_uvr and harmony_mode in ("keep", "triple")
    use_duality = triple and duality_available(root)
    wants_karaoke = triple and karaoke_model.lower().endswith(".ckpt")
    karaoke_dir = _separator_dir(karaoke_model, model_dir, root) if wants_karaoke else model_dir
    has_karaoke = wants_karaoke and (karaoke_dir / karaoke_model).is_file()
    wants_dry = bool(dry_model or legacy_dry)

    cache_module = _sibling_module("stem_cache.py")
    cache = cache_module.StemCache(job_dir.parent)
    key = ""
    if svc._cache_drive_allowed(job_dir) and (not skip_uvr or wants_dry):
        identity = {
            "separator_model": sep_model, "harmony_mode": harmony_mode, "karaoke_model": karaoke_model,
            "sep_overlap": sep_overlap, "skip_deecho": skip_deecho, "dereverb_model": dereverb_model,
            "skip_uvr": skip_uvr, "duality": use_duality and not has_karaoke, "legacy_deecho": legacy_dry,
            "legacy_uvr_model": getattr(system_config, "music_cover_uvr_model", "") if not sep_model else "",
        }
        try:
            key = cache_module.cache_key(audio, identity)
        except OSError as exc:
            log(f"计算干声缓存键失败：{exc}")
    if key:
        required = {"vocals"}
        if not skip_uvr:
            required.add("instrumental")
        if wants_karaoke:
            required.add("backing")
        if wants_dry:
            required.add("dereverb")
        cached = cache.restore(key, job_dir / "cached_stems", required)
        if cached is not None:
            log("命中同曲干声缓存（跳过分离与去混响）")
            return cached["vocals"], cached.get("instrumental"), cached.get("backing"), cached.get("dereverb"), True

    result = None
    if (not skip_uvr and sep_model and (not use_duality or has_karaoke)
            and not sep_trt_available(root, sep_model)
            and not (dry_model and dereverb_trt_available(root, dry_model))):
        try:
            output = _run_cover_sep_pipeline(
                audio, job_dir, sep_model, _separator_dir(sep_model, model_dir, root),
                karaoke_model=karaoke_model if has_karaoke else "", karaoke_dir=karaoke_dir,
                dereverb_model=dry_model, dereverb_dir=dry_dir, sep_overlap=sep_overlap,
            )
            if not (output.get("karaoke_error") and use_duality):
                result = output
        except Exception as exc:  # noqa: BLE001
            log(f"合并分离失败，回退分步推理：{type(exc).__name__}: {exc}")

    degraded: list[str] = []
    dry = None
    if result is not None:
        vocals = Path(result["vocals"])
        instrumental = Path(result["instrumental"])
        backing = Path(result["backing"]) if result.get("backing") else None
        dry = Path(result["dereverb"]) if result.get("dereverb") else None
        if wants_karaoke and backing is None:
            degraded.append("karaoke")
            if not has_karaoke:
                log(f"和声分离模型未下载：{karaoke_model}，改用完整人声")
    elif skip_uvr:
        vocals, instrumental, backing = audio, None, None
        log("已跳过人声分离（整首当人声，成品没有伴奏）")
    else:
        vocals, instrumental, backing = separate_cover_stems(
            audio, job_dir, root, system_config, uvr_script, sep_model=sep_model, model_dir=model_dir,
            harmony_mode=harmony_mode, karaoke_model=karaoke_model, fused=fused,
            sep_overlap=sep_overlap, degraded=degraded,
        )
        log(f"人声：{vocals.name}｜伴奏：{instrumental.name}")
    if legacy_dry or (result is None and dry_model):
        dry = _dereverb_cover_vocals(vocals, job_dir, root, system_config, model=dry_model,
                                     model_dir=dry_dir, legacy=legacy_dry, fused=fused, sep_overlap=sep_overlap)
    if key and not degraded and (not wants_dry or dry is not None):
        try:
            cache.store(key, {"vocals": vocals, "instrumental": instrumental,
                              "backing": backing, "dereverb": dry})
        except (OSError, ValueError) as exc:
            log(f"写入干声缓存失败：{exc}")
    return vocals, instrumental, backing, dry, False


def normalize_for_mix(vocal: Path, instrumental: Path | None, out: Path,
                      log_: Callable[[str], None] | None = None) -> Path:
    """把干声电平归一到「0.59 × 伴奏」，再保一个峰值安全帽。

    为什么需要：三轨分离吐出的主唱电平只有老链路的一半（实测 0.0340 vs 0.0626），
    不归一的话同一套 `vocal_gain 1.3` 混出来人声会小一半。
    0.59 是老链路上测出来的「干声/伴奏」比例，用它做目标能跨歌自适应。
    """
    import wave

    import numpy as np

    def read(path: Path) -> tuple[Any, int]:
        with wave.open(str(path), "rb") as reader:
            channels = reader.getnchannels()
            rate = reader.getframerate()
            raw = reader.readframes(reader.getnframes())
        data = np.frombuffer(raw, dtype=np.int16).astype("float32") / 32768.0
        if channels > 1:
            return data.reshape(-1, channels), rate
        return data.reshape(-1, 1), rate

    vocal_data, rate = read(vocal)
    current = float(np.sqrt(np.mean(vocal_data ** 2)))
    if current <= 1e-6:
        return vocal
    target = 0.0626
    if instrumental is not None and instrumental.is_file():
        inst_data, _ = read(instrumental)
        inst_rms = float(np.sqrt(np.mean(inst_data ** 2)))
        if inst_rms > 1e-6:
            target = 0.59 * inst_rms
    scale = target / current
    peak = float(np.abs(vocal_data).max()) * scale
    if peak > 0.95:
        scale *= 0.95 / peak
    if abs(scale - 1.0) < 0.05:
        return vocal
    scaled = vocal_data * scale
    out.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out), "wb") as writer:
        writer.setnchannels(scaled.shape[1])
        writer.setsampwidth(2)
        writer.setframerate(rate)
        writer.writeframes((np.clip(scaled, -1.0, 1.0) * 32767).astype("int16").tobytes())
    if log_:
        log_(f"干声电平归一：{current:.4f} → {float(np.sqrt(np.mean(scaled ** 2))):.4f}"
             f"（×{scale:.2f}，目标 = 0.59 × 伴奏）")
    return out



def separate_with_separator(
    audio: Path,
    out_dir: Path,
    model_name: str,
    model_dir: Path,
    app_root: Path | None = None,
    *,
    sep_overlap: int = 2,
    karaoke: bool = False,
) -> tuple[Path, Path]:
    """用 audio-separator 的任意两轨模型分离 → (人声, 伴奏)。"""
    root = app_root or Path(".")
    managed = _managed_trt_sep(root, model_name)
    trt_mod = managed or _legacy_roformer(root, "sep", model_name)
    if trt_mod is not None:
        try:
            emit(type="log", text=f"分离人声/伴奏（TensorRT 加速）：{model_name}")
            if managed:
                return _run_trt_sep(managed, audio, out_dir, root)
            vocals, instrumental = trt_mod.separate(
                audio,
                out_dir,
                log=lambda text: emit(type="log", text=f"  {text}"),
                app_root=root,
            )
            _free_gpu()
            _check_stems([vocals, instrumental], "分离")
            return vocals, instrumental
        except Exception as exc:  # noqa: BLE001
            emit(type="log", text=f"分离人声/伴奏 TRT 加速失败，回退 audio-separator：{type(exc).__name__}: {exc}")
            _free_gpu()

    emit(type="log", text=f"分离人声/伴奏（audio-separator）：{model_name}")
    roomy, note = _gpu_headroom(3200)
    emit(type="log", text=f"  显存预检：{note}" + ("" if roomy else " → 用省显存参数（会慢一些）"))
    files = _sep_run("separate", audio, out_dir, model_name, model_dir,
                     timeout=1800.0, lean=not roomy, sep_overlap=sep_overlap)
    files = _check_stems(files, "分离")
    emit(type="log", text="分离产物：" + ", ".join(one.name for one in files))

    return _sibling_module("sep_runner.py").pick_pair(files, karaoke=karaoke)


# 名字 | 质量 | 速度（短标签，避免下拉里被截断）
def _model_label(
    name: str,
    quality: str,
    speed: str,
    *,
    downloaded: bool | None,
    percent: float | None = None,
) -> str:
    label = f"{name} | {quality} | {speed}"
    # 下载中就把百分比顶上去：设置页不刷新也能看出"它真的在动"
    if percent is not None:
        return label + f" ⬇ {percent:.0f}%"
    # 用短记号，别让"（已下载）"这种把标签再撑长一截
    if downloaded is True:
        return label + " ✓"
    if downloaded is False:
        return label + " ⬇"
    return label


SEPARATOR_CATALOG: tuple[tuple[str, str, str, str], ...] = (
    ("vocals_mel_band_roformer.ckpt", "MelBand Roformer", "最干净", "慢"),
    ("melband_roformer_big_beta4.ckpt", "MelBand Beta4", "很干净", "中"),
    ("model_bs_roformer_ep_317_sdr_12.9755.ckpt", "BS-Roformer", "很干净", "中"),
    ("htdemucs_ft.yaml", "htdemucs_ft", "一般", "中"),
    ("3_HP-Vocal-UVR.pth", "3_HP-Vocal", "一般", "快"),
)


def separator_model_choices(
    root: Path,
    current: str = "",
    *,
    progress: Mapping[str, float] | None = None,
    model_dirs: list[str] | None = None,
) -> list[dict[str, str]]:
    """设置页下拉：两轨分离模型，标签里直接写清质量与速度。

    `progress` 是 {模型名: 百分比}：正在下载的那些标 `⬇ 46%`，比干巴巴一个 ⬇ 有用。
    """

    folders = dict.fromkeys((
        root, root / "data/models/uvr_models",
        *(Path(hint) for hint in (MODEL_DIR_HINTS if model_dirs is None else model_dirs)),
    ))

    def _downloaded(value: str) -> bool:
        # 模型可能放在好几个地方（设置里的 model_dir、app_root、插件本级），
        # 只扫其中一处会全标成"需下载"（实测：明明下好了，下拉里全是 ⬇）。
        return any((folder / value).is_file() for folder in folders)

    def _label(value: str, name: str, quality: str, speed: str) -> str:
        return _model_label(
            name, quality, speed,
            downloaded=_downloaded(value),
            percent=(progress or {}).get(value),
        )

    options = [
        {
            "value": value,
            "label": _label(value, name, quality, speed),
        }
        for value, name, quality, speed in SEPARATOR_CATALOG
    ]
    if current and all(option["value"] != current for option in options):
        options.insert(1, {
            "value": current,
            "label": _label(current, "自定义", "未知", "未知"),
        })
    return options


KARAOKE_ROFORMER = "mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt"


def karaoke_model_choices(root: Path, current: str = "", *,
                          progress: Mapping[str, float] | None = None,
                          model_dirs: list[str] | None = None) -> list[dict[str, str]]:
    state = "已就绪" if duality_available(root) else "本地没有"
    options = [
        {"value": "duality_mix", "label": f"Duality | 原始混音（{state}）"},
        {"value": "duality_vocals", "label": f"Duality | 完整人声（{state}）"},
    ]
    directories = dict.fromkeys((
        root / "data/models/uvr_models", root / "tmp/svc_test/cache/uvr_models",
        *(Path(hint) for hint in (MODEL_DIR_HINTS if model_dirs is None else model_dirs)),
    ))
    model_names = dict.fromkeys([KARAOKE_ROFORMER, *(
        path.name for directory in directories for path in sorted(directory.glob("*.ckpt"))
        if "karaoke" in path.name.lower()
    )])
    if current and current not in ("duality_mix", "duality_vocals"):
        model_names[current] = None
    for name in model_names:
        label = _model_label(
            "Roformer Karaoke" if name == KARAOKE_ROFORMER else name, "两段分离", "慢",
            downloaded=any((directory / name).is_file() for directory in directories),
            percent=(progress or {}).get(name),
        )
        options.append({"value": name, "label": label})
    return options


def download(url: str, out_dir: Path) -> Path:
    """用 yt-dlp 下载成 wav（视频也行，只要音轨）。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    template = str(out_dir / "source.%(ext)s")
    cmd = [
        "yt-dlp", "-x", "--audio-format", "wav", "--audio-quality", "0",
        "--no-playlist", "-o", template, url,
    ]
    log("下载：" + " ".join(cmd))
    done = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
    if done.returncode != 0:
        raise RuntimeError(f"yt-dlp 失败：{(done.stderr or done.stdout or '')[-400:]}")
    for candidate in sorted(out_dir.glob("source.*")):
        if candidate.suffix.lower() == ".wav":
            return candidate
    raise RuntimeError("yt-dlp 没产出 wav")


def find_uvr_outputs(out_dir: Path) -> tuple[Path, Path]:
    """UVR 产出里挑出"人声"和"伴奏"。"""
    wavs = sorted(out_dir.rglob("*.wav"))
    if not wavs:
        raise RuntimeError(f"UVR 没有产出：{out_dir}")
    # 注意别把 "Instrumental" 当成 "Vocal"：两个关键词要互斥地看
    def _is_vocal(name: str) -> bool:
        low = name.lower()
        return "vocal" in low and "instrument" not in low

    vocals = next((p for p in wavs if _is_vocal(p.name)), None)
    inst = next((p for p in wavs if "instrument" in p.name.lower()), None)
    if vocals is None or inst is None:
        raise RuntimeError(
            f"UVR 没分离出两轨（人声={vocals and vocals.name}，伴奏={inst and inst.name}）："
            f"{[p.name for p in wavs]}"
        )
    return vocals, inst


def system_config_music_models(system_config) -> str:
    """audio-separator 的模型缓存目录（和 UVR 分离共用一处，省一次下载）。"""
    return "data/models/uvr_models"


def device_of(system_config) -> str:
    return str(getattr(system_config, "music_cover_rvc_device", "") or "cuda:0")


def run_script_raw(python: str, script: Path, args: list[str], cwd: Path, *, expect: Path) -> None:
    """跑一个只会打印纯文本的脚本（比如 deecho_runner），只验退出码和产物。"""
    cmd = [python, str(script), *args]
    log("执行：" + " ".join([Path(script).name, *args]))
    done = subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True, errors="replace")
    if done.returncode != 0 or not expect.is_file():
        detail = (done.stderr or done.stdout or "").strip()[-400:]
        raise RuntimeError(f"{Path(script).name} 失败（退出码 {done.returncode}）：{detail}")


def run_script(python: str, script: Path, args: list[str], cwd: Path, *,
               timeout: float = 1800.0, heartbeat: float = 30.0) -> dict:
    """跑 uvr_runner / rvc_runner，返回它最后那行 JSON。

    为什么不用 `subprocess.run(capture_output=True)`：那条路要等 pipe **EOF** 才算完，
    子进程的句柄一旦被别的进程（conhost / torch 内部进程）继承，EOF 就永远不来——
    实测卡在这里：父进程 0% CPU 干等，子进程早就没了，界面看起来就是"卡死在换声"。
    所以改成：stderr 并进 stdout、逐行读、带心跳、超时就杀。
    """
    cmd = [python, str(script), *args]
    log("执行：" + " ".join([Path(script).name, *args]))
    proc = subprocess.Popen(
        cmd, cwd=str(cwd), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace", bufsize=1, **_no_window(),
    )
    started = time.time()
    stop = threading.Event()

    def _watch() -> None:
        while not stop.wait(heartbeat):
            emit(type="log", text=f"  仍在跑（{Path(script).name}，已 {time.time() - started:.0f}s）…")

    threading.Thread(target=_watch, daemon=True).start()

    payload: dict = {}
    tail: list[str] = []
    assert proc.stdout is not None
    for line in proc.stdout:
        line = line.strip()
        if not line or chr(13) in line:
            continue
        if line.startswith("{"):
            try:
                payload = json.loads(line)
            except ValueError:
                pass
            continue
        tail.append(line[:160])
        if len(tail) > 40:
            tail.pop(0)
        if "%|" not in line and len(line) <= 160:
            emit(type="log", text=f"  {line}")
    stop.set()

    remaining = max(5.0, timeout - (time.time() - started))
    try:
        code = proc.wait(timeout=remaining)
    except subprocess.TimeoutExpired:
        proc.kill()
        raise RuntimeError(f"{Path(script).name} 超时（>{int(timeout)}s），已杀掉")
    if code != 0 or str(payload.get("status") or "") != "ok":
        detail = " | ".join(tail[-3:]) or "（没有输出）"
        raise RuntimeError(f"{Path(script).name} 失败（退出码 {code}）：{detail}")
    return payload


def mix(vocals: Path, instrumental: Path | None, final: Path, log_, vocal_gain: float = 1.0,
        system_config: object | None = None, backing: Path | None = None) -> Path:
    """人声 + 伴奏（+ 可选原曲和声）。用 ffmpeg 混，不依赖 pydub 的版本差异。

    `normalize=0` 很关键：默认的 amix 会把每路都除以路数（两路就各降 6 dB），
    混出来整体发闷、她的声音被伴奏压住。这里保留原始电平，只按 vocal_gain 微调人声。
    """
    final.parent.mkdir(parents=True, exist_ok=True)
    gain = max(0.2, min(3.0, float(vocal_gain or 1.0)))
    exe = ffmpeg_bin(system_config)
    if instrumental is None:
        # 没做人声分离就没有伴奏，直接把干声整成成品（只调增益，别叠音轨）
        cmd = [
            exe, "-y", "-i", str(vocals),
            "-filter:a", f"volume={gain}", "-ac", "2", "-ar", "44100", str(final),
        ]
    elif backing is not None and Path(backing).is_file():
        cmd = [
            exe, "-y", "-i", str(vocals), "-i", str(instrumental), "-i", str(backing),
            "-filter_complex",
            f"[0:a]volume={gain}[v];[1:a][2:a][v]amix=inputs=3:duration=longest:dropout_transition=0:normalize=0[a]",
            "-map", "[a]", "-ac", "2", "-ar", "44100", str(final),
        ]
    else:
        cmd = [
            exe, "-y", "-i", str(vocals), "-i", str(instrumental),
            "-filter_complex",
            f"[0:a]volume={gain}[v];[1:a][v]amix=inputs=2:duration=longest:dropout_transition=0:normalize=0[a]",
            "-map", "[a]", "-ac", "2", "-ar", "44100", str(final),
        ]
    done = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
    if done.returncode != 0 or not final.is_file():
        raise RuntimeError(f"混音失败：{(done.stderr or '')[-300:]}")
    return final


def mix_loudness(vocals: Path, instrumental: Path | None, final: Path, log_,
                 vocal_gain: float = 1.0, system_config: object | None = None,
                 backing: Path | None = None) -> Path:
    audio = _sibling_module("svc_audio.py")
    ffmpeg = ffmpeg_bin(system_config)
    voice = audio.mono(audio.read_audio(vocals, ffmpeg=ffmpeg))
    song = audio.stereo(audio.read_audio(instrumental, ffmpeg=ffmpeg)) if instrumental else None
    length = len(song) if song is not None else len(voice)
    if not length:
        raise ValueError("响度匹配需要非空音轨")
    voice = audio.fit(voice, length)
    gain = max(0.2, min(3.0, float(vocal_gain)))
    accompaniment_level = audio.active_rms(song) if song is not None else 0
    if accompaniment_level > 1e-9:
        voice, matched_gain = audio.match_active_rms(voice, 0.95 * accompaniment_level * gain)
    else:
        voice, matched_gain = audio.soft_limit(voice * gain), gain
    log_(f"响度匹配：人声增益 {matched_gain:.2f}×")

    work = final.parent / "loudness_mix"
    work.mkdir(parents=True, exist_ok=True)
    inputs = [("vocals", audio.stereo(voice))]
    if song is not None:
        inputs.append(("instrumental", song))
    if backing and backing.is_file():
        inputs.append(("backing", audio.fit(audio.stereo(audio.read_audio(backing, ffmpeg=ffmpeg)), length)))
    cmd = [ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-y"]
    for label, samples in inputs:
        wav = work / f"{label}.wav"
        audio.write_audio(wav, samples, pcm=False)
        cmd.extend(("-i", str(wav)))
    premaster = work / "premaster.wav"
    streams = "".join(f"[{idx}:a]" for idx in range(len(inputs)))
    cmd += ["-filter_complex", f"{streams}amix=inputs={len(inputs)}:duration=first:normalize=0[a]",
            "-map", "[a]", "-ar", str(audio.RATE), "-ac", "2", "-c:a", "pcm_f32le", str(premaster)]
    done = subprocess.run(cmd, capture_output=True, text=True, errors="replace", **_no_window())
    if done.returncode:
        raise RuntimeError(f"响度匹配混音失败：{done.stderr.strip()[-400:]}")
    mixed = audio.read_audio(premaster)
    if mixed.shape != (length, 2):
        raise RuntimeError("响度匹配混音改变了采样数或声道")
    master = min(10 ** (-16 / 20) / max(audio.rms(mixed), 1e-9),
                 audio.CEILING / max(audio.peak(mixed), 1e-9))
    audio.write_audio(final, mixed * master)
    return final


# ── 主流程 ────────────────────────────────────────────────────────────────
def resolve_source(root: Path, system_config, request: dict) -> tuple[Path | None, str, str]:
    """Return the local audio file or download URL, with a display title."""
    source = str(request.get("source") or "bilibili").strip().lower()
    query = str(request.get("query") or "").strip().strip('"')
    if not query:
        raise ValueError("没说唱哪首")
    emit(type="log", text=f"正在找音源（{source}）：{query}")

    if source == "local":
        path = Path(query).expanduser()
        if not path.is_absolute():
            path = Path.cwd() / path
        if not path.is_file():
            raise FileNotFoundError(f"找不到这个音频文件：{path}")
        if path.suffix.lower() not in AUDIO_SUFFIXES:
            raise ValueError(f"不支持的格式：{path.suffix}")
        return path, path.stem, ""

    if source in ("bilibili",):
        if re.fullmatch(r"BV[A-Za-z0-9]+", query, re.I):
            return None, query, query
        if query.startswith("http"):
            return None, Path(query).name or query, query
        rows = patched_bilibili_search(query, limit=8)
        if not rows:
            raise RuntimeError("B站没搜到")
        index = max(0, min(int(request.get("pick_index") or 0), len(rows) - 1))
        chosen = rows[index]
        log(f"选用 B站：{chosen['title']}（{chosen['url']}）")
        return None, chosen["title"], chosen["url"]

    raise ValueError(f"未知来源：{source}")


def finalize_mix(wav: Path, request: dict, manifest: dict, system_config) -> Path:
    artifacts = _sibling_module("cache_manager.py")
    audio_format = artifacts.output_format(request.get("output_format"))
    retention = artifacts.artifact_retention(request.get("artifact_retention"))
    if not wav.is_file() or not wav.stat().st_size:
        raise RuntimeError("混音成品为空")
    duration = _sibling_module("player.py").audio_seconds(wav)
    final = wav.with_suffix(f".{audio_format}")
    if final != wav:
        codec = ["-c:a", "flac"] if audio_format == "flac" else ["-c:a", "libmp3lame", "-b:a", "320k"]
        try:
            result = subprocess.run(
                [ffmpeg_bin(system_config), "-nostdin", "-loglevel", "error", "-y", "-i", str(wav),
                 "-vn", *codec, str(final)],
                capture_output=True, text=True, errors="replace", timeout=300, **_no_window(),
            )
            if result.returncode or not final.is_file() or not final.stat().st_size:
                raise RuntimeError(f"{audio_format.upper()} 转码失败：{result.stderr.strip()[-400:]}")
        except Exception:
            final.unlink(missing_ok=True)
            raise
        wav.unlink()

    artifacts.write_json(final.parent / "manifest.json", {
        **manifest, "singer": str(request.get("singer") or ""), "created_at": time.time(),
        "duration": duration, "output_format": audio_format, "artifact_retention": retention,
        "final_mix": str(final),
    })
    if retention == "final_only":
        artifacts.prune_artifacts(final)
    return final


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--app-root", required=True)
    parser.add_argument("--serve", action="store_true",
                        help="常驻模式：一个进程连着接活（import 只付一次），插件默认用它")
    parser.add_argument("--engine", choices=("svc", "rvc"), default="rvc")
    args = parser.parse_args(argv)

    root = Path(os.path.abspath(args.app_root))
    pipeline = root / "live" / "music_cover_pipeline.py"
    uvr_script = root / "live" / "uvr_runner.py"
    rvc_script = root / "live" / "rvc_runner.py"
    if not pipeline.is_file():
        emit(type="error", message=f"这个目录里没有 live/music_cover_pipeline.py：{root}")
        return 2

    sys.path.insert(0, str(root))
    os.chdir(root)

    global _SERVE, _INPROC
    _SERVE = bool(args.serve)
    # 常驻模式下重活直接在本进程里跑（省掉每步一次 import）；
    # 想看"分进程"那套的表现就设 NANAMI_COVER_ISOLATE=1（对比用）。
    isolated = str(os.environ.get("NANAMI_COVER_ISOLATE", "")).strip().lower() in ("1", "true", "yes")
    _INPROC = _SERVE and not isolated
    if _SERVE:
        return _serve(root, pipeline, uvr_script, rvc_script, args.engine)

    try:
        raw = sys.stdin.readline()
        request = json.loads(raw) if raw.strip() else {}
    except Exception as exc:  # noqa: BLE001
        emit(type="error", message=f"读不到请求：{type(exc).__name__}: {exc}")
        return 2
    return run_request(request, root, pipeline, uvr_script, rvc_script)


def prefer_onnxruntime_gpu(root: Path) -> None:
    """把独立装的 onnxruntime-gpu 放到 sys.path 最前面（必须在别人 import 之前）。

    audio-separator 在初始化时就会 import onnxruntime（它那份是 CPU/DirectML 的），
    一旦它先 import 成功，后面再插路径也没用了——三轨分离会掉回 CPU（实测 418s vs 55s）。
    所以要在 worker 启动、任何重活 import 之前就插。
    """
    try:
        ort_dir = Path(root) / "data" / "models" / "nanami_cover" / "ort-gpu"
        if ort_dir.is_dir() and str(ort_dir) not in sys.path:
            sys.path.insert(0, str(ort_dir))
    except Exception:  # noqa: BLE001
        logger.debug("nanami_cover: 挂 onnxruntime-gpu 目录失败", exc_info=True)


def _serve(root: Path, pipeline: Path, uvr_script: Path, rvc_script: Path, engine: str = "rvc") -> int:
    """常驻模式：一行一个请求，处理完继续等下一行；stdin 关了（插件退出）就收工。"""
    global _JOB_ID
    prefer_onnxruntime_gpu(root)
    emit(type="ready", inproc=_INPROC, pid=os.getpid())
    threading.Thread(target=_warmup, args=(engine,), name="nanami-warmup", daemon=True).start()

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            message = json.loads(line)
        except ValueError:
            logger.warning("nanami_cover: 收到看不懂的一行，跳过：%s", line[:120])
            continue
        if not isinstance(message, dict):
            continue
        op = str(message.get("op") or "cover")
        if op == "ping":
            emit(id="", type="pong", pid=os.getpid())
            continue
        if op == "unload":
            _free_gpu()
            emit(id="", type="log", text="已清掉显存缓存")
            continue
        if op == "quit":
            emit(id="", type="bye")
            return 0
        _JOB_ID = message.get("id") or ""
        request = message.get("request")
        if not isinstance(request, dict):
            request = {key: value for key, value in message.items() if key not in ("op", "id")}
        try:
            run_request(request, root, pipeline, uvr_script, rvc_script)
        except BaseException as exc:  # noqa: BLE001  # 一个任务崩了不能带走常驻进程
            traceback.print_exc(file=sys.stderr)
            emit(type="error", message=f"{type(exc).__name__}: {exc}")
            if _is_oom(exc):
                # 显存爆过之后这个进程的 CUDA 上下文不一定还干净（Windows 上尤其），
                # 直接退出去让插件重起一个；不然下一首还会在同一处失败。
                emit(id="", type="log", text="显存爆了，重活进程重启（下一首会重来）")
                os._exit(3)
        finally:
            _JOB_ID = ""
    return 0


def _is_oom(exc: BaseException) -> bool:
    text = f"{type(exc).__name__}: {exc}".lower()
    return "outofmemory" in text or "out of memory" in text


def _warmup(engine: str = "rvc") -> None:
    """提前把常驻要用到的重依赖 import 掉（TensorRT 主链路不依赖 audio_separator）。"""
    started = time.time()
    for module in (("torch", "rvc_python.infer") if engine == "rvc" else ("torch",)):
        try:
            importlib.import_module(module)
        except Exception as exc:  # noqa: BLE001
            emit(id="", type="log",
                 text=f"预热 {module} 失败（不影响点歌）：{type(exc).__name__}: {exc}")
    emit(id="", type="log", text=f"预热完成（import 用了 {time.time() - started:.0f}s，只这一次）")


def run_request(request: dict, root: Path, pipeline: Path,
                uvr_script: Path, rvc_script: Path) -> int:
    """跑一首歌（一次请求）。返回 0/1 只是为了给一次性模式当退出码。"""
    global _SVC_PYTHON
    _SVC_PYTHON = str(request.get("svc_python") or "")
    timer = StageTimer()
    heavy_lock = HeavyLock(Path(".heavy.lock"), timeout=1.0)   # 占位，真正的锁在下完载后拿
    try:
        system_config = _sys_config()
        svc = _sibling_module("svc.py")
        engine = "svc" if request.get("conversion_engine") == "svc" else "rvc"
        if engine == "svc":
            ffmpeg = Path(ffmpeg_bin(system_config))
            if ffmpeg.is_absolute() and ffmpeg.name.lower() in ("ffmpeg.exe", "ffmpeg"):
                folder = str(ffmpeg.parent)
                current_path = os.environ.get("PATH", "")
                if folder not in current_path.split(os.pathsep):
                    os.environ["PATH"] = folder + os.pathsep + current_path
        svc_root = Path(request.get("svc_app_root") or root)
        svc_ref = str(request.get("svc_ref_audio") or "").strip()
        svc_steps = int(svc.bounded_number(request.get("svc_steps"), svc.DEFAULT_STEPS, 10, 50))
        svc_cfg_rate = svc.bounded_number(request.get("svc_cfg_rate"), svc.DEFAULT_CFG_RATE, 0, 1.5)
        svc_f0_clean = bool(request.get("svc_f0_clean", True))
        mix_mode = request.get("svc_mix_mode") or ("auto_loudness" if engine == "svc" else "fixed_gain")
        karaoke_model = str(request.get("karaoke_model") or ("duality_mix" if engine == "svc" else "duality_vocals"))
        if engine == "svc" and not request.get("skip_rvc"):
            reference = svc.resolve_ref_audio(svc_ref, svc_root)
            if reference is None or not reference.is_file():
                raise FileNotFoundError("找不到 SVC 参考音色，请在唱歌设置中选择参考音色或一键合成参考干声")
            svc_ref = str(reference)
        # 工作目录优先用插件给的绝对路径：宿主的 music_cover_work_dir 是相对路径，
        # 而我们 cwd 在"跑流水线的那个安装"里，直接用会把成品写到那边去（实测发生过）。
        given = str(request.get("work_dir") or "").strip()
        work_root = Path(given).expanduser().resolve() if given else             Path(system_config.music_cover_work_dir or "./data/music_cover").resolve()
        work_root.mkdir(parents=True, exist_ok=True)

        audio, title, url = resolve_source(root, system_config, request)
        timer.mark("找音源")
        if audio is None:
            bvid = re.search(r"(BV[A-Za-z0-9]+)", url, re.I)
            label = bvid.group(1) if bvid else "remote"
        else:
            label = audio.stem
        job_dir = work_root / f"{slug(label)}_{time.time_ns()}"
        job_dir.mkdir()
        emit(type="log", text=f"工作目录：{job_dir}")

        if audio is None:
            if "bilibili" in url or "/video/BV" in url or url.upper().startswith("BV"):
                found = re.search(r"(BV[A-Za-z0-9]+)", url, re.I)
                reused = None
                if found:
                    try:
                        reused = reuse_previous_source(found.group(1), work_root, job_dir / "download")
                    except Exception as exc:  # noqa: BLE001
                        log(f"（复用上次的源音频失败）{type(exc).__name__}: {exc}")
                if reused is not None:
                    emit(type="log", text=f"复用上次下载的源音频：{reused.parent.parent.name}")
                    audio = reused
                else:
                    audio, downloaded_title = bili_download(url, job_dir / "download")
                    title = downloaded_title or title
            else:
                audio = download(url, job_dir / "download")
        else:
            audio = to_wav(audio, job_dir / "download" / "source.wav")
        emit(type="log", text=f"源音频：{audio}")
        timer.mark("下载")

        # 重活互斥：同一时刻只允许一个任务在这台机器上跑。
        # 两个 913MB 的 Roformer 同时抢 8GB 显存会互相拖死（实测 GPU 100%/7.7GB，两边都慢十几倍）。
        heavy_lock = HeavyLock(work_root / ".heavy.lock", timeout=360.0)
        heavy_lock.__enter__()

        harmony_mode = str(request.get("harmony_mode") or "keep").strip().lower()
        sep_overlap = _sibling_module("sep_runner.py").validate_overlap(request.get("sep_overlap"))
        vocals, instrumental, backing_stem, dry, stem_cache_hit = _prepare_cover_stems(
            audio, job_dir, root, system_config, uvr_script, request,
            harmony_mode=harmony_mode, karaoke_model=karaoke_model, sep_overlap=sep_overlap,
        )
        backing_for_mix = backing_stem if harmony_mode == "keep" else None
        vocal_for_rvc = dry or vocals
        timer.mark("分离与去混响")

        # 干声电平归一：三轨分离的产物比老链路小一半，不归一会让人声在混音里偏小
        if instrumental is not None:
            try:
                vocal_for_rvc = normalize_for_mix(
                    vocal_for_rvc, instrumental, job_dir / "norm" / "vocal_norm.wav",
                    lambda text: emit(type="log", text=f"  {text}"),
                )
            except Exception as exc:  # noqa: BLE001
                emit(type="log", text=f"电平归一化跳过：{type(exc).__name__}: {exc}")

        timer.mark("电平归一")
        # ② 换声
        # 注意：pitch 在这后面才可能被赋值，但混音那步要用它——先给个默认值，
        # 否则 skip_rvc 时会 UnboundLocalError（实测踩过）。
        pitch = 0
        if request.get("skip_rvc"):
            converted = vocal_for_rvc
            emit(type="log", text="已跳过换声")
        elif engine == "svc":
            _free_gpu()
            log("准备参考音色…")
            mode = str(request.get("pitch_mode") or "auto").strip().lower()
            if mode == "auto":
                median = estimate_median_f0(vocal_for_rvc)
                pitch = plan_pitch(
                    median, float(request.get("pitch_target", 280.0)), int(request.get("pitch_max_shift", 24)),
                    max_down=int(request.get("pitch_max_down", 2)), max_up=int(request.get("pitch_max_up", 5)),
                ) if median > 0 else 0
                log(f"SVC：源人声中位音高 {median:.0f} Hz，移调 {pitch:+d} 半音")
            elif mode != "off":
                pitch = int(svc.bounded_number(mode, 0, -48, 48))
                log(f"SVC：手动移调 {pitch:+d} 半音")
            converted = svc.run_svc_convert(
                vocal_for_rvc, svc_ref, job_dir / "svc_out" / "vocals_converted.wav",
                app_root=svc_root, svc_python=request.get("svc_python") or "",
                svc_repo=request.get("svc_repo") or "", svc_cache_dir=request.get("svc_cache_dir") or "",
                steps=svc_steps, cfg_rate=svc_cfg_rate, pitch_shift=pitch, f0_clean=svc_f0_clean,
                backing=backing_stem, log_fn=log,
            )
        else:
            if not rvc_script.is_file():
                raise FileNotFoundError(f"找不到 {rvc_script}（跳过换声请设置 skip_rvc）")
            rvc_model = str(request.get("model") or getattr(system_config, "music_cover_rvc_model_path", "") or "")
            rvc_index = str(request.get("index") or getattr(system_config, "music_cover_rvc_index_path", "") or "")
            device = str(getattr(system_config, "music_cover_rvc_device", "") or "cuda:0")
            if not rvc_model:
                raise ValueError("没配 music_cover_rvc_model_path（换声模型）")
            def _pick_num(cast, *values, default):
                for val in values:
                    if val is not None and val != "":
                        return cast(val)
                return default

            converted = job_dir / "rvc_out" / "vocals_converted.wav"
            converted.parent.mkdir(parents=True, exist_ok=True)
            pitch = _pick_num(int, request.get("pitch"), default=0)
            if str(request.get("pitch_mode") or "auto") == "auto" and not pitch:
                target = _pick_num(float, request.get("pitch_target"), default=280.0)
                limit = _pick_num(int, request.get("pitch_max_shift"), default=24)
                max_down = _pick_num(int, request.get("pitch_max_down"), default=2)
                max_up = _pick_num(int, request.get("pitch_max_up"), default=5)
                median = estimate_median_f0(vocal_for_rvc)
                if median > 0:
                    pitch = plan_pitch(median, target, limit, max_down=max_down, max_up=max_up)
                    if pitch == 0:
                        if 170.0 <= median <= 450.0:
                            emit(type="log", text=f"源人声中位 {median:.0f} Hz 落在舒适带 170–450 Hz 内"
                                                  f" → 不移调（原调最自然）")
                        else:
                            emit(type="log", text=f"源人声中位 {median:.0f} Hz，移调上限设为 0 → 保持原调")
                    elif median > 450:
                        emit(type="log", text=f"源人声中位 {median:.0f} Hz 偏高 → 只降 {abs(pitch)} 半音"
                                              f"（高音保留，不往下压；伴奏同步）")
                    else:
                        emit(type="log", text=f"源人声中位 {median:.0f} Hz 偏低 → 升 {pitch} 半音"
                                              f"（伴奏同步移调）")
                else:
                    emit(type="log", text="估不出源音高，这次不移调")
            else:
                emit(type="log", text=f"移调：{pitch:+d} 半音（手动/关闭自动）")
            # 参数与原项目配置一致：原项目的 music_cover_rvc_* 与 rvc_runner.py 的默认值
            # 有一处关键差异——index_rate 原项目是 0.3，而脚本默认 0.75。
            # 0.75 会把音色往模型那边拉得更狠（更像她的录音、但更"糊"），0.3 更贴近源唱腔。
            rvc_version = str(getattr(system_config, "music_cover_rvc_model_version", "") or "v2")
            rvc_f0_method = str(getattr(system_config, "music_cover_rvc_f0_method", "") or "rmvpe")
            rvc_index_rate = _pick_num(
                float, request.get("index_rate"),
                getattr(system_config, "music_cover_rvc_index_rate", None), default=0.3,
            )
            rvc_filter_radius = _pick_num(
                int, getattr(system_config, "music_cover_rvc_filter_radius", None), default=3,
            )
            rvc_resample_sr = _pick_num(
                int, getattr(system_config, "music_cover_rvc_resample_sr", None), default=0,
            )
            rvc_rms_mix_rate = _pick_num(
                float, getattr(system_config, "music_cover_rvc_rms_mix_rate", None), default=0.25,
            )
            rvc_protect = _pick_num(
                float, request.get("protect"),
                getattr(system_config, "music_cover_rvc_protect", None), default=0.33,
            )
            rvc_args = {
                "--version": rvc_version,
                "--f0-method": rvc_f0_method,
                "--pitch": str(pitch),
                "--index-rate": str(rvc_index_rate),
                "--filter-radius": str(rvc_filter_radius),
                "--resample-sr": str(rvc_resample_sr),
                "--rms-mix-rate": str(rvc_rms_mix_rate),
                "--protect": str(rvc_protect),
            }
            emit(type="log", text=f"换声模型：{rvc_model}")
            emit(type="log", text="换声参数（跟原项目配置一致）："
                                  + " ".join(f"{k}={v}" for k, v in rvc_args.items()))
            params = {
                "f0up_key": float(pitch),
                "f0method": rvc_f0_method,
                "index_rate": rvc_index_rate,
                "filter_radius": rvc_filter_radius,
                "resample_sr": rvc_resample_sr,
                "rms_mix_rate": rvc_rms_mix_rate,
                "protect": rvc_protect,
            }
            # 常驻模式在本进程里跑（import 只付一次）；否则起 rvc_runner.py 子进程
            _rvc_run(vocal_for_rvc, converted, rvc_model, rvc_index, device,
                     str(rvc_args["--version"]), params, rvc_script, root)
            _check_stems([converted], "换声")

        # ③ 混音
        timer.mark("换声")
        # 人声被 RVC 移了调，伴奏与保留的原曲和声也必须跟着移——只移人声＝和声直接崩（"突然跑调"就是这么来的）
        instrumental_for_mix = instrumental
        if pitch != 0 and instrumental is not None:
            try:
                shifted = job_dir / "instrumental_shifted.wav"
                transpose_audio(instrumental, shifted, pitch, ffmpeg_bin(system_config))
                instrumental_for_mix = shifted
                emit(type="log", text=f"伴奏已同步移调 {pitch:+d} 半音（与人声同调）")
            except Exception as exc:  # noqa: BLE001
                emit(type="log", text=f"伴奏移调失败，改用原调伴奏（可能不和谐）：{exc}")
        backing_shifted = backing_for_mix
        if pitch != 0 and backing_for_mix is not None:
            try:
                b_shifted = job_dir / "backing_shifted.wav"
                transpose_audio(backing_for_mix, b_shifted, pitch, ffmpeg_bin(system_config))
                backing_shifted = b_shifted
                emit(type="log", text=f"原曲和声已同步移调 {pitch:+d} 半音")
            except Exception as exc:  # noqa: BLE001
                emit(type="log", text=f"原曲和声移调失败，改用原调和声：{exc}")
        mix_audio = mix_loudness if mix_mode == "auto_loudness" else mix
        final = mix_audio(converted, instrumental_for_mix, job_dir / "final_mix.wav", log,
                          vocal_gain=float(request.get("vocal_gain") or 1.0),
                          system_config=system_config, backing=backing_shifted)
        manifest = {
            "title": title,
            "source_audio": str(audio),
            "vocals": str(vocals),
            "instrumental": str(instrumental),
            "backing": str(backing_for_mix) if backing_for_mix else "",
            "dereverb": str(dry) if dry else "",
            "converted_vocals": str(converted),
            "harmony_mode": harmony_mode,
            "karaoke_model": karaoke_model,
            "conversion_engine": engine,
            "svc_ref_audio": svc_ref,
            "svc_steps": svc_steps,
            "svc_cfg_rate": svc_cfg_rate,
            "svc_f0_clean": svc_f0_clean,
            "svc_mix_mode": mix_mode,
            "separator_model": str(request.get("separator_model") or ""),
            "sep_overlap": sep_overlap,
            "stem_cache_hit": stem_cache_hit,
            "dereverb_model": str(request.get("dereverb_model") or ""),
            "rvc_model": str(request.get("model") or ""),
            "rvc_index_rate": request.get("index_rate"),
            "pitch": pitch,
            "vocal_gain": request.get("vocal_gain"),
        }
        final = finalize_mix(final, request, manifest, system_config)
        timer.mark("混音")
        heavy_lock.__exit__(None, None, None)
        emit(type="log", text=timer.summary())
        emit(type="done", final=str(final), job_dir=str(job_dir))
        return 0
    except Exception as exc:  # noqa: BLE001
        try:
            heavy_lock.__exit__(None, None, None)   # 出错也要放锁，否则下次全卡住
        except Exception:  # noqa: BLE001
            pass
        traceback.print_exc(file=sys.stderr)
        emit(type="error", message=f"{type(exc).__name__}: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
