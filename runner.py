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
import json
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

_FFMPEG_CACHE: str = ""


def ffmpeg_bin(system_config: object | None = None) -> str:
    """混音/转码用的 ffmpeg。

    Windows 上装了 ffmpeg 就有 PATH，Mac 便携环境经常没有，所以顺序是：
    宿主配置（music_cover_ffmpeg_exe）-> PATH -> imageio-ffmpeg 自带的那份副本。
    """
    global _FFMPEG_CACHE
    configured = ""
    if system_config is not None:
        configured = str(getattr(system_config, "music_cover_ffmpeg_exe", "") or "").strip()
    if configured and Path(configured).is_file():
        _FFMPEG_CACHE = configured
        return configured
    if _FFMPEG_CACHE and Path(_FFMPEG_CACHE).is_file():
        return _FFMPEG_CACHE
    found = shutil.which("ffmpeg") or ""
    if not found:
        try:
            import imageio_ffmpeg

            found = imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:
            found = "ffmpeg"
    _FFMPEG_CACHE = found
    return found

AUDIO_SUFFIXES = {".wav", ".mp3", ".flac", ".m4a", ".aac", ".ogg", ".opus", ".wma"}
UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36"
)


def emit(**payload) -> None:
    print(json.dumps(payload, ensure_ascii=False), flush=True)


def log(text: str) -> None:
    emit(type="log", text=str(text))


def slug(text: str, max_len: int = 60) -> str:
    body = unicodedata.normalize("NFKD", str(text or ""))
    body = re.sub(r"[^\w\s\-_.]", "", body, flags=re.UNICODE)
    body = re.sub(r"\s+", "_", body.strip())
    return (body or "track")[:max_len]


# ── B 站搜索补丁：不需要登录 cookie，但要 buvid3 + UA + Referer ─────────────
def patched_bilibili_search(query: str, limit: int = 8) -> list[dict]:
    import requests

    session = requests.Session()
    session.trust_env = False
    session.headers.update({"User-Agent": UA, "Referer": "https://www.bilibili.com/"})
    try:
        session.get("https://www.bilibili.com/", timeout=15)  # 拿 buvid3
    except Exception as exc:  # noqa: BLE001
        log(f"（拿 buvid3 失败，继续试搜索）{type(exc).__name__}: {exc}")
    import time as _time

    started = _time.time()
    response = session.get(
        "https://api.bilibili.com/x/web-interface/search/type",
        params={"search_type": "video", "keyword": query, "page": 1},
        timeout=20,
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
        f0, _voiced, _prob = librosa.pyin(signal, fmin=60, fmax=1400, sr=rate)
        values = f0[~np.isnan(f0)]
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


def _bili_session():
    """带 buvid3 的会话（不需要登录）。进程内复用，省掉每次去首页握手的那一两秒。"""
    global _BILI_SESSION
    if _BILI_SESSION is not None:
        return _BILI_SESSION
    import requests

    session = requests.Session()
    session.trust_env = False
    session.headers.update({"User-Agent": UA, "Referer": "https://www.bilibili.com/"})
    try:
        session.get("https://www.bilibili.com/", timeout=15)   # 拿 buvid3
    except Exception as exc:  # noqa: BLE001
        log(f"（拿 buvid3 失败）{type(exc).__name__}: {exc}")
    _BILI_SESSION = session
    return session


def _bili_ids(session, url: str) -> tuple[str, str, str]:
    """视频页 → (aid, cid, title)。"""
    import re as _re

    page = session.get(url, timeout=20)
    page.raise_for_status()
    match = _re.search(r'"aid":(\d+).*?"bvid":"(BV[^"]+)".*?"cid":(\d+)', page.text, _re.S)
    if not match:
        raise RuntimeError(f"视频页里找不到 aid/cid：{url}")
    title = _re.search(r'<h1[^>]*title="([^"]+)"', page.text) or _re.search(r'"title":"([^"]{1,80})"', page.text)
    return match.group(1), match.group(3), (title.group(1) if title else "").strip()


def bili_download(bvid_or_url: str, out_dir: Path) -> Path:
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
        try:
            log(f"下载第 {index}/{len(ranked)} 个音源（{host}，测速 {speed / 1024:.0f} KB/s）")
            written = _download_stream(session, stream, target, page_url)
            if written < 20000:
                raise RuntimeError(f"太小（{written} 字节）")
            log(f"音频流已下载：{written} 字节")
            return to_wav(target, out_dir / "source.wav")
        except Exception as exc:  # noqa: BLE001
            last_error = f"{type(exc).__name__}: {str(exc)[:160]}"
            log(f"  这个源不行：{last_error}")
            continue
    raise RuntimeError(f"所有音源都拿不到（{len(ranked)} 个）：{last_error}")


def _host_of(stream: str) -> str:
    return stream.split("/")[2] if "//" in stream else stream[:24]


def _rank_by_speed(session, candidates: list[tuple[int, str]], page_url: str) -> list[tuple[float, str]]:
    """对前几个不同 host 各取 128 KB 测速，按速度从高到低排序。

    host 去重：同一台机器上的 baseUrl/backupUrl 速度基本一样，没必要挨个测。
    """
    import time as _time

    probed: list[tuple[float, str]] = []
    seen: set[str] = set()
    for _bandwidth, stream in candidates:
        host = _host_of(stream)
        if host in seen or len(probed) >= 5:
            continue
        seen.add(host)
        started = _time.time()
        try:
            response = session.get(
                stream, headers={"Referer": page_url, "User-Agent": UA, "Range": "bytes=0-131071"},
                timeout=(4, 8),
            )
            body = response.content or b""
            elapsed = max(0.001, _time.time() - started)
            speed = len(body) / elapsed
            if len(body) < 8192:
                continue
            probed.append((speed, stream))
            log(f"  测速 {host}：{speed / 1024:.0f} KB/s")
        except Exception:  # noqa: BLE001
            log(f"  测速失败 {host}（跳过）")
            continue
        if len(probed) >= 3:
            break
    if not probed:
        # 一个都测不出来就用原始顺序
        return [(0.0, stream) for _bandwidth, stream in candidates]
    probed.sort(key=lambda pair: -pair[0])
    rest = [(0.0, stream) for _bandwidth, stream in candidates
            if stream not in {one for _speed, one in probed}]
    return probed + rest


def _download_stream(session, stream: str, target: Path, page_url: str) -> int:
    """流式下载 + 速度监控：太慢就早点放弃，换下一个节点。"""
    import time as _time

    slow_floor = 90 * 1024          # 低于 90 KB/s 视为这个节点不行
    watch_window = 6.0              # 先给 6 秒热身，再判断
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


# ── 去混响（audio-separator 通道：可按模型名换）────────────────────────────
# 产物的两个 stem 是 noreverb / reverb，取 noreverb（干声）。
def dereverb_with_separator(
    source: Path,
    out_dir: Path,
    model_name: str,
    model_dir: Path,
) -> Path:
    emit(type="log", text=f"去混响（audio-separator）：{model_name}")
    roomy, note = _gpu_headroom(3200)
    emit(type="log", text=f"  显存预检：{note}" + ("" if roomy else " → 用省显存参数（会慢一些）"))
    files_from_script = run_sep_subprocess("dereverb", source, out_dir, model_name, model_dir,
                                          timeout=1800.0, lean=not roomy)
    produced = files_from_script
    sep = None          # 下面统一按 files/produced 处理
    # 子进程已经把路径都拼好了（绝对路径）；这里只挑干声。
    files = [Path(one) for one in produced]
    emit(type="log", text="去混响产物：" + ", ".join(one.name for one in files))
    for path in files:
        if "noreverb" in path.name.lower() and path.is_file():
            return path
    for path in files:
        low = path.name.lower()
        if ("dry" in low or "no_reverb" in low) and path.is_file():
            return path
    for path in files:
        if path.is_file() and "reverb" not in path.name.lower().replace("noreverb", ""):
            return path
    raise RuntimeError(f"去混响没有产出干声：{[one.name for one in files]}")


DEREVERB_CATALOG: tuple[tuple[str, str, str, str], ...] = (
    ("dereverb_mel_band_roformer_less_aggressive_anvuew_sdr_18.8050.ckpt",
     "Roformer 温和", "最自然", "慢"),
    ("dereverb_mel_band_roformer_anvuew_sdr_19.1729.ckpt", "Roformer 标准", "更彻底", "慢"),
    ("MDX23C-De-Reverb", "MDX23C", "一般", "中"),
    ("UVR-DeEcho-DeReverb", "FoxJoy", "削得狠", "快"),
    ("UVR-De-Reverb", "VR DeReverb", "一般", "快"),
)


def dereverb_model_choices(root: Path, current: str = "") -> list[dict[str, str]]:
    """设置页下拉：去混响模型，同样标质量与速度。"""

    def _downloaded(value: str) -> bool:
        folders = [root / "data" / "models" / "uvr_models", root / "data" / "models" / "uvr_deecho"]
        folders += [Path(hint) for hint in MODEL_DIR_HINTS]
        candidates = [root / value]
        for folder in folders:
            for suffix in ("", ".pth", ".ckpt"):
                candidates.append(folder / f"{value}{suffix}")
        return any(one.is_file() for one in candidates)

    options = [{"value": "", "label": "不做去混响（录音室源可以关）"}]
    options += [
        {
            "value": value,
            "label": _model_label(name, quality, speed, downloaded=_downloaded(value)),
        }
        for value, name, quality, speed in DEREVERB_CATALOG
    ]
    if current and all(option["value"] != current for option in options):
        options.insert(1, {
            "value": current,
            "label": _model_label(current, "自定义", "未知", downloaded=_downloaded(current)),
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
                handle.write(str(__import__("os").getpid()) + chr(10))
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
                if _time.time() - started > self.timeout:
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
) -> list[Path]:
    """跑 sep_runner.py，返回产物路径列表。期间每 heartbeat 秒吐一行心跳。"""
    import subprocess
    import threading
    import time as _time

    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, str(_sep_script()),
           "--mode", mode, "--input", str(source), "--output-dir", str(out_dir),
           "--model", model, "--timeout", str(timeout)]
    if model_dir:
        cmd.extend(["--model-dir", str(model_dir)])
    if lean:
        # 显存被宿主占满时：窗口小一点、重叠少一点，速度换质量（默认不动）
        cmd.extend(["--segment-size", "128", "--overlap", "2"])

    # stderr 必须并进 stdout：audio-separator 用 tqdm 往 stderr 刷进度条，
    # 我们只读 stdout 的话，64KB 管道一满子进程就卡死在 write 上——
    # 表现就是"模型明明算完了（文件都写出来了），父进程还在等"。
    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        encoding="utf-8", errors="replace", bufsize=1, **_no_window(),
    )
    started = _time.time()
    stop = threading.Event()

    def _watch() -> None:
        while not stop.wait(heartbeat):
            emit(type="log", text=f"  仍在推理（已 {_time.time() - started:.0f}s）…")

    watcher = threading.Thread(target=_watch, daemon=True)
    watcher.start()

    payload: dict = {}
    assert proc.stdout is not None
    for line in proc.stdout:
        line = line.strip()
        if not line.startswith("{"):
            # tqdm 进度条会刷出成百上千行，挑有信息量的记
            if line and chr(13) not in line and len(line) <= 120 and "%|" not in line:
                emit(type="log", text=line)
            continue
        try:
            data = json.loads(line)
        except ValueError:
            continue
        if data.get("status") == "log":
            emit(type="log", text=f"  {data.get('message')}")
        elif data.get("status") == "ok":
            payload = data
        elif data.get("status") == "error":
            payload = data
    stop.set()
    try:
        code = proc.wait(timeout=max(5.0, timeout - (_time.time() - started)))
    except subprocess.TimeoutExpired:
        proc.kill()
        raise RuntimeError(f"{mode} 超时（>{int(timeout)}s），已杀掉子进程")
    if code != 0 or payload.get("status") != "ok":
        raise RuntimeError(payload.get("message") or f"{mode} 退出码 {code}")
    files = [Path(one) for one in payload.get("files") or []]
    emit(type="log", text=f"  {mode} 用时 {payload.get('elapsed', '?')}s，产物 {len(files)} 个")
    return files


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
_SEP_STEM_ALIASES = {
    "vocals": ("vocal", "vocals", "voice"),
    "instrumental": ("instrumental", "instrument", "other", "accompaniment"),
}


def separate_with_separator(
    audio: Path,
    out_dir: Path,
    model_name: str,
    model_dir: Path,
) -> tuple[Path, Path]:
    """用 audio-separator 的任意两轨模型分离 → (人声, 伴奏)。"""
    emit(type="log", text=f"分离人声/伴奏（audio-separator）：{model_name}")
    roomy, note = _gpu_headroom(3200)
    emit(type="log", text=f"  显存预检：{note}" + ("" if roomy else " → 用省显存参数（会慢一些）"))
    files = run_sep_subprocess("separate", audio, out_dir, model_name, model_dir,
                               timeout=1800.0, lean=not roomy)
    emit(type="log", text="分离产物：" + ", ".join(one.name for one in files))

    def pick(kind: str) -> Path | None:
        """只认文件名里**括号中的 stem 名**。

        踩过的坑：模型名本身含 "vocals"（`source_(other)_vocals_mel_band_roformer.wav`），
        拿子串去匹配会把伴奏当成人生（人声和伴奏取成同一个文件）。
        """
        import re as _re

        aliases = _SEP_STEM_ALIASES[kind]
        for path in files:
            match = _re.search(r"\(([^)]+)\)", path.name)
            stem = (match.group(1).strip().lower() if match else "")
            if stem in aliases and path.is_file():
                return path
        return None

    vocals = pick("vocals")
    instrumental = pick("instrumental")
    if vocals is None or instrumental is None:
        raise RuntimeError(f"分离产物认不出来（要 vocals + instrumental）：{[one.name for one in files]}")
    return vocals, instrumental


# 名字 · 质量 · 速度（短标签，避免下拉里被截断）
def _model_label(name: str, quality: str, speed: str, *, downloaded: bool | None) -> str:
    label = f"{name} · {quality} · {speed}"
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


def separator_model_choices(root: Path, current: str = "") -> list[dict[str, str]]:
    """设置页下拉：两轨分离模型，标签里直接写清质量与速度。"""

    def _downloaded(value: str) -> bool:
        # 模型可能放在好几个地方（设置里的 model_dir、app_root、插件本级），
        # 只扫其中一处会全标成"需下载"（实测：明明下好了，下拉里全是 ⬇）。
        candidates = [root / value, root / "data" / "models" / "uvr_models" / value]
        candidates += [Path(hint) / value for hint in MODEL_DIR_HINTS]
        return any(one.is_file() for one in candidates)

    options = [
        {
            "value": value,
            "label": _model_label(name, quality, speed, downloaded=_downloaded(value)),
        }
        for value, name, quality, speed in SEPARATOR_CATALOG
    ]
    if current and all(option["value"] != current for option in options):
        options.insert(1, {
            "value": current,
            "label": _model_label(current, "自定义", "未知", downloaded=_downloaded(current)),
        })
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
        system_config: object | None = None) -> Path:
    """人声 + 伴奏。用 ffmpeg 混，不依赖 pydub 的版本差异。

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


# ── 主流程 ────────────────────────────────────────────────────────────────
def resolve_source(root: Path, system_config, request: dict) -> tuple[Path, str]:
    """→ (音频文件, 歌名)。本地文件直接用；远程先下载。"""
    source = str(request.get("source") or "bilibili").strip().lower()
    query = str(request.get("query") or "").strip().strip('"')
    if not query:
        raise ValueError("没说唱哪首")

    if source == "local":
        path = Path(query).expanduser()
        if not path.is_absolute():
            path = Path.cwd() / path
        if not path.is_file():
            raise FileNotFoundError(f"找不到这个音频文件：{path}")
        if path.suffix.lower() not in AUDIO_SUFFIXES:
            raise ValueError(f"不支持的格式：{path.suffix}")
        return path, path.stem

    if source in ("bilibili",):
        if re.fullmatch(r"BV[A-Za-z0-9]+", query, re.I):
            return None, query  # type: ignore[return-value]  # 交给下面下载
        if query.startswith("http"):
            return None, query  # type: ignore[return-value]
        rows = patched_bilibili_search(query, limit=8)
        if not rows:
            raise RuntimeError("B站没搜到")
        index = max(0, min(int(request.get("pick_index") or 0), len(rows) - 1))
        chosen = rows[index]
        log(f"选用 B站：{chosen['title']}（{chosen['url']}）")
        return None, chosen["url"]  # type: ignore[return-value]

    raise ValueError(f"未知来源：{source}")


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--app-root", required=True)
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

    try:
        raw = sys.stdin.readline()
        request = json.loads(raw) if raw.strip() else {}
    except Exception as exc:  # noqa: BLE001
        emit(type="error", message=f"读不到请求：{type(exc).__name__}: {exc}")
        return 2

    timer = StageTimer()
    heavy_lock = HeavyLock(Path(".heavy.lock"), timeout=1.0)   # 占位，真正的锁在下完载后拿
    try:
        from config.config_manager import ConfigManager

        system_config = ConfigManager().config.system_config
        # 工作目录优先用插件给的绝对路径：宿主的 music_cover_work_dir 是相对路径，
        # 而我们 cwd 在"跑流水线的那个安装"里，直接用会把成品写到那边去（实测发生过）。
        given = str(request.get("work_dir") or "").strip()
        work_root = Path(given).expanduser().resolve() if given else             Path(system_config.music_cover_work_dir or "./data/music_cover").resolve()
        work_root.mkdir(parents=True, exist_ok=True)

        audio, title = resolve_source(root, system_config, request)
        timer.mark("找音源")
        if audio is None:
            bvid = re.search(r"(BV[A-Za-z0-9]+)", title or "")
            label = bvid.group(1) if bvid else "remote"
        else:
            label = audio.stem
        job_dir = work_root / f"{slug(label)}_{int(time.time())}"
        job_dir.mkdir(parents=True, exist_ok=True)
        emit(type="log", text=f"工作目录：{job_dir}")

        if audio is None:
            url = title
            if "bilibili" in url or "/video/BV" in url or url.upper().startswith("BV"):
                audio = bili_download(url, job_dir / "download")
            else:
                audio = download(url, job_dir / "download")
            title = Path(url).name or title
        else:
            audio = to_wav(audio, job_dir / "download" / "source.wav")
        emit(type="log", text=f"源音频：{audio}")

        # 重活互斥：同一时刻只允许一个任务在这台机器上跑。
        # 两个 913MB 的 Roformer 同时抢 8GB 显存会互相拖死（实测 GPU 100%/7.7GB，两边都慢十几倍）。
        heavy_lock = HeavyLock(work_root / ".heavy.lock", timeout=360.0)
        heavy_lock.__enter__()

        # 融合模式默认关：实测在 8GB 的笔记本卡上，三个模型挤在一个进程里反而更慢
        # （90 秒的歌：分进程 42s，融合 85s/168s 两次）。留着开关方便以后换大卡再试。
        fused = bool(request.get("fused", False))

        # ① 分离（可以关：关掉就整首当人声，不调 UVR，也不混伴奏）
        vocals: Path
        instrumental: Path | None = None
        uvr_out = job_dir / "separated"
        if bool(request.get("skip_uvr")):
            vocals = audio
            emit(type="log", text="已跳过人声分离（整首当人声，成品没有伴奏）")
        else:
            if not uvr_script.is_file():
                raise FileNotFoundError(f"找不到 {uvr_script}")
            model = str(getattr(system_config, "music_cover_uvr_model", "") or "3_HP-Vocal-UVR.pth")
            model_dir = Path(str(request.get("model_dir") or "").strip() or "data/models/uvr_models")
            emit(type="log", text="分离人声/伴奏…")
            sep_model = str(request.get("separator_model") or "").strip()
            used_roformer = False
            if sep_model:
                # Roformer 通道：人声 SDR 比 VR 老模型高一大截（12.6 vs 同代 8–9）
                try:
                    vocals, instrumental = separate_with_separator(audio, uvr_out, sep_model, model_dir)
                    used_roformer = True
                except Exception as exc:  # noqa: BLE001
                    emit(type="log", text=f"Roformer 分离失败，退回 UVR：{type(exc).__name__}: {exc}")
            if not used_roformer and fused:
                vocals, instrumental = uvr_inprocess(audio, uvr_out, model, model_dir)
            elif not used_roformer:
                run_script(sys.executable, uvr_script,
                           ["--input", str(audio), "--output-dir", str(uvr_out), "--model", model], root)
                vocals, instrumental = find_uvr_outputs(uvr_out)
            emit(type="log", text=f"人声：{vocals.name}｜伴奏：{instrumental.name}")

        timer.mark("分离")
        # ①.5 去混响/去延迟（FoxJoy DeEcho）——原项目里这是一步独立的模型，
        # MV 的人声带混响，不去掉的话 RVC 会把混响也一起"换声"，听起来发闷、发哑。
        deecho_script = root / "live" / "deecho_runner.py"
        deecho_dir = Path("data/models/uvr_deecho")
        vocal_for_rvc = vocals
        dereverb_model = str(request.get("dereverb_model") or "").strip()
        if dereverb_model and not request.get("skip_deecho"):
            # audio-separator 通道：换模型就能换掉"削太狠"的那个
            try:
                out_dir = job_dir / "dereverb"
                model_dir = Path(str(request.get("model_dir") or "").strip()
                                 or system_config_music_models(system_config))
                vocal_for_rvc = dereverb_with_separator(
                    vocals, out_dir, dereverb_model, model_dir,
                )
                emit(type="log", text=f"已去混响（{dereverb_model}）")
            except Exception as exc:  # noqa: BLE001
                emit(type="log", text=f"去混响（{dereverb_model}）失败，改用原人声：{type(exc).__name__}: {exc}")
                vocal_for_rvc = vocals
            _free_gpu()
        elif deecho_script.is_file() and deecho_dir.is_dir() and not request.get("skip_deecho"):
            deecho_out = job_dir / "deecho" / "vocals_deecho.wav"
            deecho_out.parent.mkdir(parents=True, exist_ok=True)
            try:
                if fused:
                    deecho_inprocess(vocals, deecho_out, deecho_dir, device_of(system_config))
                else:
                    run_script_raw(sys.executable, deecho_script, [
                        "--input", str(vocals), "--output", str(deecho_out),
                        "--model-dir", str(deecho_dir), "--device", device_of(system_config),
                    ], root, expect=deecho_out)
                vocal_for_rvc = deecho_out
                emit(type="log", text="已去混响（VR-DeEchoAggressive）")
            except Exception as exc:  # noqa: BLE001
                emit(type="log", text=f"去混响失败，跳过这一步：{type(exc).__name__}: {exc}")
            _free_gpu()
        else:
            emit(type="log", text="没找到 deecho_runner.py / 模型目录，跳过去混响")

        timer.mark("去混响")
        # ② 换声
        # 注意：pitch 在这后面才可能被赋值，但混音那步要用它——先给个默认值，
        # 否则 skip_rvc 时会 UnboundLocalError（实测踩过）。
        pitch = 0
        if request.get("skip_rvc"):
            converted = vocal_for_rvc
            emit(type="log", text="已跳过换声")
        else:
            if not rvc_script.is_file():
                raise FileNotFoundError(f"找不到 {rvc_script}（跳过换声请设置 skip_rvc）")
            rvc_model = str(request.get("model") or getattr(system_config, "music_cover_rvc_model_path", "") or "")
            rvc_index = str(request.get("index") or getattr(system_config, "music_cover_rvc_index_path", "") or "")
            device = str(getattr(system_config, "music_cover_rvc_device", "") or "cuda:0")
            if not rvc_model:
                raise ValueError("没配 music_cover_rvc_model_path（换声模型）")
            converted = job_dir / "rvc_out" / "vocals_converted.wav"
            converted.parent.mkdir(parents=True, exist_ok=True)
            pitch = int(request.get("pitch") or 0)
            if str(request.get("pitch_mode") or "auto") == "auto" and not pitch:
                target = float(request.get("pitch_target") or 280.0)
                limit = int(request.get("pitch_max_shift") or 24)
                max_down = int(request.get("pitch_max_down") or 2)
                max_up = int(request.get("pitch_max_up") or 5)
                median = estimate_median_f0(vocal_for_rvc)
                if median > 0:
                    pitch = plan_pitch(median, target, limit, max_down=max_down, max_up=max_up)
                    if pitch == 0:
                        emit(type="log", text=f"源人声中位 {median:.0f} Hz 落在舒适带 170–450 Hz 内"
                                              f" → 不移调（原调最自然）")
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
            rvc_args = {
                "--version": str(getattr(system_config, "music_cover_rvc_model_version", "") or "v2"),
                "--f0-method": str(getattr(system_config, "music_cover_rvc_f0_method", "") or "rmvpe"),
                "--pitch": str(pitch),
                "--index-rate": str(request.get("index_rate")
                                      or getattr(system_config, "music_cover_rvc_index_rate", 0.3) or 0.3),
                "--filter-radius": str(getattr(system_config, "music_cover_rvc_filter_radius", 3) or 3),
                "--resample-sr": str(getattr(system_config, "music_cover_rvc_resample_sr", 0) or 0),
                "--rms-mix-rate": str(getattr(system_config, "music_cover_rvc_rms_mix_rate", 0.25) or 0.25),
                "--protect": str(getattr(system_config, "music_cover_rvc_protect", 0.33) or 0.33),
            }
            emit(type="log", text=f"换声模型：{rvc_model}")
            emit(type="log", text="换声参数（跟原项目配置一致）："
                                  + " ".join(f"{k}={v}" for k, v in rvc_args.items()))
            if fused:
                params = {
                    "f0up_key": float(pitch),
                    "f0method": str(getattr(system_config, "music_cover_rvc_f0_method", "") or "rmvpe"),
                    "index_rate": float(request.get("index_rate")
                                        or getattr(system_config, "music_cover_rvc_index_rate", 0.3) or 0.3),
                    "filter_radius": int(getattr(system_config, "music_cover_rvc_filter_radius", 3) or 3),
                    "resample_sr": int(getattr(system_config, "music_cover_rvc_resample_sr", 0) or 0),
                    "rms_mix_rate": float(getattr(system_config, "music_cover_rvc_rms_mix_rate", 0.25) or 0.25),
                    "protect": float(getattr(system_config, "music_cover_rvc_protect", 0.33) or 0.33),
                }
                rvc_inprocess(vocal_for_rvc, converted, rvc_model, rvc_index, device,
                              str(rvc_args["--version"]), params)
            else:
                run_script(sys.executable, rvc_script, [
                    "--input", str(vocal_for_rvc), "--output", str(converted),
                    "--model", rvc_model, "--index", rvc_index, "--device", device,
                    *[part for kv in rvc_args.items() for part in kv],
                ], root)

        # ③ 混音
        timer.mark("换声")
        # 人声被 RVC 移了调，伴奏必须跟着移——只移人声＝和声直接崩（"突然跑调"就是这么来的）
        instrumental_for_mix = instrumental
        if pitch != 0 and instrumental is not None:
            try:
                shifted = job_dir / "instrumental_shifted.wav"
                transpose_audio(instrumental, shifted, pitch, ffmpeg_bin(system_config))
                instrumental_for_mix = shifted
                emit(type="log", text=f"伴奏已同步移调 {pitch:+d} 半音（与人声同调）")
            except Exception as exc:  # noqa: BLE001
                emit(type="log", text=f"伴奏移调失败，改用原调伴奏（可能不和谐）：{exc}")
        final = mix(converted, instrumental_for_mix, job_dir / "final_mix.wav", log,
                    vocal_gain=float(request.get("vocal_gain") or 1.0), system_config=system_config)
        (job_dir / "manifest.json").write_text(
            json.dumps(
                {"title": title, "source_audio": str(audio), "vocals": str(vocals),
                 "instrumental": str(instrumental), "converted_vocals": str(converted),
                 "final_mix": str(final),
                 # 记下这次到底用了什么，方便以后对比"为什么这一版不一样"
                 "separator_model": str(request.get("separator_model") or ""),
                 "dereverb_model": str(request.get("dereverb_model") or ""),
                 "rvc_model": str(request.get("model") or ""),
                 "rvc_index_rate": request.get("index_rate"),
                 "pitch": pitch,
                 "vocal_gain": request.get("vocal_gain")},
                ensure_ascii=False, indent=2,
            ),
            encoding="utf-8",
        )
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
