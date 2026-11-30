"""Resolve model assets and publish live progress from background transfers."""

from __future__ import annotations

import base64
import hashlib
import importlib.util
import json
import logging
import math
import os
import re
import select
import socket
import ssl
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping
from urllib.parse import parse_qs, urlsplit

import requests
from urllib3.exceptions import HTTPError as StreamError

from .sep_runner import EXTRA_MODELS

try:  # 规范 12：插件日志走 SDK 门面
    from sdk.logging import get_logger as _sdk_get_logger

    logger = _sdk_get_logger(__name__, plugin_id="community.nanami.cover")
except Exception:  # noqa: BLE001  # 子进程/独立运行时没有 sdk
    logger = logging.getLogger(__name__)

PARTIAL_SUFFIX = ".nanami-partial"
MIN_BYTES = 1024
_KEEP_PARTIAL = 64 * 1024
_BUFFER = 256 * 1024
_PARALLEL_MIN = 4 * 1024 * 1024
_CONNECTIONS = 8
_UPDATE_INTERVAL = 0.25
_HTTP_TIMEOUT = 8.0
_PROXY_TIMEOUT = 4.0

_PUBLIC = "https://github.com/TRvlvr/model_repo/releases/download/all_public_uvr_models"
_VIP = "https://github.com/Anjok0109/ai_magic/releases/download/v5"
_AUDIO_SEPARATOR = "https://github.com/nomadkaraoke/python-audio-separator/releases/download/model-configs"
_UVR_CONFIGS = "https://raw.githubusercontent.com/TRvlvr/application_data/main/mdx_model_data/mdx_c_configs"
_MS_AUDIO_SEP = "https://modelscope.cn/models/OhMyDearAI/audio-separator-models/resolve/master"
_MS_ROCHE_DEREVERB = "https://modelscope.cn/models/Roche233/dereverb-bs-roformer-anvuew-sdr-22-5050/resolve/master"
_GH_PROXIES = ("https://ghfast.top", "https://v6.gh-proxy.com", "https://gh-proxy.com")
_HF_MIRRORS = ("https://hf-mirror.com", "https://hf-cdn.sufy.com")
_DIRECT_DOMESTIC_HOSTS = frozenset({"modelscope.cn", "www.modelscope.cn"})
_SLOW_FALLBACK_BPS = 150 * 1024
_SLOW_STREAM_BPS = 300 * 1024
_SLOW_CHECK_SEC = 10.0
_SLOW_STREAM_CHECK_SEC = 6.0
_KARAOKE = "mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt"
_ANVUEW = "https://huggingface.co/anvuew/dereverb_mel_band_roformer/resolve/main"
_BETA4 = "https://huggingface.co/pcunwa/Mel-Band-Roformer-big/resolve/main"

# ModelScope (Alibaba Cloud domestic CDN) direct mirror for audio-separator catalog assets.
_MODELSCOPE_FILES = {
    "vocals_mel_band_roformer.ckpt": f"{_MS_AUDIO_SEP}/roformers/vocals_mel_band_roformer.ckpt",
    "vocals_mel_band_roformer.yaml": f"{_MS_AUDIO_SEP}/roformers/vocals_mel_band_roformer.yaml",
    "melband_roformer_big_beta4.ckpt": f"{_MS_AUDIO_SEP}/roformers/melband_roformer_big_beta4.ckpt",
    "config_melbandroformer_big_beta4.yaml": f"{_MS_AUDIO_SEP}/roformers/config_melbandroformer_big_beta4.yaml",
    "model_bs_roformer_ep_317_sdr_12.9755.ckpt": f"{_MS_AUDIO_SEP}/roformers/model_bs_roformer_ep_317_sdr_12.9755.ckpt",
    "model_bs_roformer_ep_317_sdr_12.9755.yaml": f"{_MS_AUDIO_SEP}/roformers/model_bs_roformer_ep_317_sdr_12.9755.yaml",
    _KARAOKE: f"{_MS_AUDIO_SEP}/roformers/{_KARAOKE}",
    "mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956_config.yaml":
        f"{_MS_AUDIO_SEP}/roformers/mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956_config.yaml",
    "dereverb_mel_band_roformer_less_aggressive_anvuew_sdr_18.8050.ckpt":
        f"{_MS_AUDIO_SEP}/roformers/dereverb_mel_band_roformer_less_aggressive_anvuew_sdr_18.8050.ckpt",
    "dereverb_mel_band_roformer_anvuew_sdr_19.1729.ckpt":
        f"{_MS_AUDIO_SEP}/roformers/dereverb_mel_band_roformer_anvuew_sdr_19.1729.ckpt",
    "dereverb_mel_band_roformer_anvuew.yaml": f"{_MS_AUDIO_SEP}/roformers/dereverb_mel_band_roformer_anvuew.yaml",
    "MDX23C-De-Reverb-aufr33-jarredou.ckpt": f"{_MS_AUDIO_SEP}/mdx23c/MDX23C-De-Reverb-aufr33-jarredou.ckpt",
    "config_dereverb_mdx23c.yaml": f"{_MS_AUDIO_SEP}/mdx23c/config_dereverb_mdx23c.yaml",
    "UVR-DeEcho-DeReverb.pth": f"{_MS_AUDIO_SEP}/vr-arch/UVR-DeEcho-DeReverb.pth",
    "UVR-De-Reverb-aufr33-jarredou.pth": f"{_MS_AUDIO_SEP}/vr-arch/UVR-De-Reverb-aufr33-jarredou.pth",
    "dereverb_bs_roformer_anvuew_sdr_22.5050.ckpt":
        f"{_MS_ROCHE_DEREVERB}/dereverb_bs_roformer_anvuew_sdr_22.5050.ckpt",
    "dereverb_bs_roformer_anvuew_sdr_22.5050.yaml":
        f"{_MS_ROCHE_DEREVERB}/dereverb_bs_roformer_anvuew_sdr_22.5050.yaml",
}

# Keep the settings catalog usable even on a fresh install with no registry yet.
_CATALOG_CONFIGS = {
    "vocals_mel_band_roformer.ckpt": "vocals_mel_band_roformer.yaml",
    "melband_roformer_big_beta4.ckpt": "config_melbandroformer_big_beta4.yaml",
    "model_bs_roformer_ep_317_sdr_12.9755.ckpt": "model_bs_roformer_ep_317_sdr_12.9755.yaml",
    _KARAOKE: "mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956_config.yaml",
    "dereverb_mel_band_roformer_less_aggressive_anvuew_sdr_18.8050.ckpt": "dereverb_mel_band_roformer_anvuew.yaml",
    "dereverb_mel_band_roformer_anvuew_sdr_19.1729.ckpt": "dereverb_mel_band_roformer_anvuew.yaml",
    "MDX23C-De-Reverb-aufr33-jarredou.ckpt": "config_dereverb_mdx23c.yaml",
}
_CATALOG_VR = {"3_HP-Vocal-UVR.pth", "UVR-DeEcho-DeReverb.pth", "UVR-De-Reverb-aufr33-jarredou.pth"}
_DEMUCS = {
    f"{name}.th": f"https://dl.fbaipublicfiles.com/demucs/hybrid_transformer/{name}.th"
    for name in ("f7e0c4bc-ba3fe64a", "d12395a8-e57c48e6", "92cfc3b6-ef3bcb9c", "04573f0d-f3cf25b2")
}
_DEMUCS["htdemucs_ft.yaml"] = f"{_PUBLIC}/htdemucs_ft.yaml"
_HF_FILES = {
    "vocals_mel_band_roformer.ckpt": "https://huggingface.co/KimberleyJSN/melbandroformer/resolve/main/MelBandRoformer.ckpt",
    "melband_roformer_big_beta4.ckpt": f"{_BETA4}/melband_roformer_big_beta4.ckpt",
    "config_melbandroformer_big_beta4.yaml": f"{_BETA4}/config_melbandroformer_big_beta4.yaml",
    "dereverb_mel_band_roformer_less_aggressive_anvuew_sdr_18.8050.ckpt":
        f"{_ANVUEW}/dereverb_mel_band_roformer_less_aggressive_anvuew_sdr_18.8050.ckpt",
    "dereverb_mel_band_roformer_anvuew_sdr_19.1729.ckpt": f"{_ANVUEW}/dereverb_mel_band_roformer_anvuew_sdr_19.1729.ckpt",
    "dereverb_mel_band_roformer_anvuew.yaml": f"{_ANVUEW}/dereverb_mel_band_roformer_anvuew.yaml",
}
# Verify bytes from third-party proxies even if audio-separator is unavailable.
_CATALOG_SHA256 = {
    "3_HP-Vocal-UVR.pth": "7d3f9be265b2f2c3d684f23a9905674627c2552e0f6b5f36325cef8dc1f0ff6b",
    "UVR-DeEcho-DeReverb.pth": "e644028ec82865dc0fe082bc6fea85a43f7c71cfe375caee2da2d154aa661ee7",
    "UVR-De-Reverb-aufr33-jarredou.pth": "fff726b0adf09f2eadc2151645557db81e1a01fe15d91f9bbbfa9b50a007f1fd",
    "MDX23C-De-Reverb-aufr33-jarredou.ckpt": "eae2471b707758d74db38ac1b1d5800e12f57c4e9d1ebbb2faf004b8e086e914",
    "config_dereverb_mdx23c.yaml": "a0cf11216913ab8941afb96fa7ab333390d1740b4a74a5d2f4b81ca8a218c756",
    "htdemucs_ft.yaml": "69470b8c1bbd674437b51bc9fb491327a10ab0396b702c93389b9cf750016346",
    "vocals_mel_band_roformer.ckpt": "87201f4d31afb5bc79993230fc49446918425574db48c01c405e44f365c7559e",
    "vocals_mel_band_roformer.yaml": "b958b29c8f7195f0d86bee6759a33980db675c4ecaf2fcaa80fa125828e6cd38",
    "melband_roformer_big_beta4.ckpt": "700a9bd3831d4f7f44cc0019b238774e31045bcbc361fbb69235535c40fc1454",
    "model_bs_roformer_ep_317_sdr_12.9755.ckpt": "5b84f37e8d444c8cb30c79d77f613a41c05868ff9c9ac6c7049c00aefae115aa",
    "model_bs_roformer_ep_317_sdr_12.9755.yaml": "2bfdd16c656bd9519aba757cc4f8834b7ede675eb1e00ec4772d74ae1c41af7f",
    _KARAOKE: "1de20d459332fe8869aeb01327a31df0032262706e1365114e852dc271779813",
    _CATALOG_CONFIGS[_KARAOKE]: "b35077d94861f068097cce1a5e54633c055e7dcc2613eade4e4dc7c7c9c3f48b",
    "dereverb_bs_roformer_anvuew_sdr_22.5050.ckpt": "b4dfa4c4aa251c0afc303e5d512d904a1c2255e51d8d0dbfbddb18d740563d42",
    "dereverb_bs_roformer_anvuew_sdr_22.5050.yaml": "5022524393c946974ec160df81b82299cd0055fb1f1b51058cb251098d9a01b7",
}

_LOCK = threading.Lock()
_TASKS: dict[str, DownloadTask] = {}
_WORKERS: dict[str, _Transfer] = {}
_FILE_LOCKS: dict[Path, threading.Lock] = {}
_snapshot_path: Path | None = None
_updated_at = time.time()


@dataclass
class DownloadTask:
    model: str
    target_dir: str
    started_at: float
    status: str = "running"
    percent: float = 0.0
    done_bytes: int = 0
    total_bytes: int = 0
    speed_bps: float = 0.0
    rate: str = ""
    eta_seconds: float | None = None
    source_host: str = ""
    connections: int = 0
    message: str = "正在准备下载…"
    error: str = ""
    bytes_on_disk: int = 0
    finished_at: float = 0.0
    label: str = ""

    @property
    def running(self) -> bool:
        return self.status == "running"

    @property
    def elapsed(self) -> float:
        return max(0.0, (self.finished_at or time.time()) - self.started_at)


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    stream = tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp",
                                         mode="w", encoding="utf-8", delete=False)
    temp = Path(stream.name)
    try:
        with stream:
            json.dump(payload, stream, ensure_ascii=False)
        for attempt in range(4):
            try:
                os.replace(temp, path)
                return
            except PermissionError:
                if attempt == 3:
                    raise
                time.sleep(0.01)
    finally:
        temp.unlink(missing_ok=True)


def _snapshot_locked() -> dict[str, Any]:
    rows = []
    for item in _TASKS.values():
        row = vars(item).copy()
        row.pop("bytes_on_disk")
        row["elapsed"] = round(item.elapsed, 1)
        rows.append(row)
    return {"updated_at": _updated_at, "active_count": sum(item.running for item in _TASKS.values()), "tasks": rows}


def _publish_locked() -> None:
    global _updated_at
    _updated_at = time.time()
    if _snapshot_path is not None:
        try:
            _atomic_json(_snapshot_path, _snapshot_locked())
        except OSError:
            logger.warning("nanami_cover: 写下载快照失败 %s", _snapshot_path, exc_info=True)


def set_snapshot_path(path: Path | str | None) -> None:
    global _snapshot_path
    with _LOCK:
        _snapshot_path = Path(path) if path is not None else None
        if _snapshot_path is not None:
            _snapshot_path.parent.mkdir(parents=True, exist_ok=True)
            # The chat host and frontend bridge can initialize independently.
            if _TASKS or not _snapshot_path.exists():
                _publish_locked()


def snapshot() -> dict[str, Any]:
    with _LOCK:
        return _snapshot_locked()


def task(model: str) -> DownloadTask | None:
    with _LOCK:
        found = _TASKS.get(str(model or "").strip())
        return replace(found) if found is not None else None


def tasks() -> list[DownloadTask]:
    with _LOCK:
        return [replace(item) for item in _TASKS.values()]


def running_models() -> list[str]:
    with _LOCK:
        return [item.model for item in _TASKS.values() if item.running]


def progress_map() -> dict[str, float]:
    with _LOCK:
        return {item.model: item.percent for item in _TASKS.values() if item.running}


def clear_finished() -> None:
    with _LOCK:
        for name in [item.model for item in _TASKS.values() if not item.running]:
            del _TASKS[name]
        _publish_locked()


def _human(num: float, *, speed: bool = False) -> str:
    for unit, scale in (("GB", 1024 ** 3), ("MB", 1024 ** 2), ("KB", 1024)):
        if num >= scale:
            return f"{num / scale:.1f} {unit}" if speed and scale >= 1024 ** 2 else f"{num / scale:.0f} {unit}"
    return f"{num:.0f} B"


def describe(item: DownloadTask) -> str:
    if item.running:
        speed = f"，{item.rate}" if item.rate else ""
        if item.total_bytes:
            return f"下载中 {item.percent:.0f}%（{_human(item.done_bytes)}/{_human(item.total_bytes)}{speed}）"
        if item.done_bytes:
            return f"下载中（已 {_human(item.done_bytes)}{speed}）"
        return item.message
    if item.status == "done":
        return f"下好了（{_human(item.total_bytes)}，用时 {item.elapsed:.0f}s）"
    if item.status == "cancelled":
        return "已取消下载"
    return f"下载失败：{item.error or item.message}"


def safe_filename(name: str) -> bool:
    return bool(name and not re.search(r'[<>:"/\\|?*\x00-\x1f]', name)
                and not name.endswith((".", " ")) and not Path(name).is_reserved()
                and not name.lower().endswith((".part", ".part.meta", PARTIAL_SUFFIX)))


def partial_marker(target_dir: str | Path, model: str) -> Path:
    return Path(target_dir) / f"{model}{PARTIAL_SUFFIX}"


def has_partial_marker(target_dir: str | Path, model: str) -> bool:
    return partial_marker(target_dir, model).is_file()


def _file_bytes(path: Path) -> int:
    try:
        return path.stat().st_size if path.is_file() else 0
    except OSError:
        return 0


def _minimum(filename: str) -> int:
    return 1 if Path(filename).suffix.lower() in {".yaml", ".yml", ".json"} else MIN_BYTES


def _is_html(data: bytes) -> bool:
    return data.removeprefix(b"\xef\xbb\xbf").lstrip().lower().startswith(
        (b"<!doctype html", b"<html", b"<head", b"<body", b"<?xml")
    )


def usable_file(path: Path) -> bool:
    if _file_bytes(path) < _minimum(path.name) or has_partial_marker(path.parent, path.name):
        return False
    try:
        with path.open("rb") as stream:
            return not _is_html(stream.read(512))
    except OSError:
        return False


def _read_json(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
        return payload if isinstance(payload, dict) else {}
    except (OSError, ValueError):
        return {}


@lru_cache(maxsize=32)
def _read_registry(path: Path, modified_ns: int) -> dict[str, Any]:
    return _read_json(path)


def _registry_json(path: Path) -> dict[str, Any]:
    try:
        return _read_registry(path, path.stat().st_mtime_ns) if path.is_file() else {}
    except OSError:
        return {}


def registry_paths(python: str | Path, env: Mapping[str, str] | None = None) -> list[Path]:
    exe = Path(python).resolve()
    roots = [exe.parent, exe.parent.parent]
    sites = [root / "Lib" / "site-packages" for root in roots]
    sites.extend(Path(p) for p in (env if env is not None else os.environ).get("PYTHONPATH", "").split(os.pathsep) if p)
    packages = [site / "audio_separator" for site in sites]
    if exe == Path(sys.executable).resolve():
        spec = importlib.util.find_spec("audio_separator")
        if spec is not None:
            packages.extend(Path(path) for path in spec.submodule_search_locations or ())
    return list(dict.fromkeys(path for path in packages if path.is_dir()))


def _registry_entries(data: dict[str, Any], model: str) -> Iterable[tuple[dict[str, str], bool]]:
    for group, entries in data.items():
        if not isinstance(entries, dict):
            continue
        for label, files in entries.items():
            vip = "_vip_" in group or "VIP" in label
            base = _VIP if vip else _PUBLIC
            if files == model:
                yield {model: f"{base}/{model}"}, vip
            elif isinstance(files, dict) and model in files:
                assets = {}
                for name, value in files.items():
                    if not isinstance(value, str):
                        break
                    if value.startswith(("http://", "https://")):
                        assets[name] = value
                    elif safe_filename(value):
                        assets[name] = f"{base}/{name}"
                        assets[value] = f"{_UVR_CONFIGS}/{value}"
                    else:
                        break
                else:
                    yield assets, vip


def _expand_urls(urls: Iterable[str], hf_endpoint: str | None) -> list[str]:
    expanded = []
    endpoint = (hf_endpoint if hf_endpoint is not None else os.environ.get("HF_ENDPOINT", "")).strip().rstrip("/")
    for url in urls:
        parsed = urlsplit(url)
        if parsed.hostname == "huggingface.co":
            suffix = url[len(f"{parsed.scheme}://{parsed.netloc}"):]
            if endpoint:
                expanded.append(f"{endpoint}{suffix}")
            for mirror in _HF_MIRRORS:
                expanded.append(f"{mirror}{suffix}")
        expanded.append(url)
    return list(dict.fromkeys(expanded))


def resolve_model_files(
    model: str, target_dir: str | Path | None = None, *,
    packages: Iterable[Path] = (), hf_endpoint: str | None = None,
) -> list[tuple[str, list[str]]]:
    """Resolve local filenames and ordered sources without importing audio-separator."""
    if not safe_filename(model):
        return []
    if model in EXTRA_MODELS:
        out = []
        for name, url in EXTRA_MODELS[model].items():
            sources = [url]
            if name in _MODELSCOPE_FILES:
                sources.insert(0, _MODELSCOPE_FILES[name])
            out.append((name, _expand_urls(sources, hf_endpoint)))
        return out

    registries = [_registry_json(path / "models.json") for path in packages]
    entries = [entry for registry in registries for entry in _registry_entries(registry, model)]
    catalog = _CATALOG_CONFIGS.get(model)
    if catalog:
        entries.append(({model: f"{_PUBLIC}/{model}", catalog: f"{_UVR_CONFIGS}/{catalog}"}, False))
    elif model in _CATALOG_VR:
        entries.append(({model: f"{_PUBLIC}/{model}"}, False))
    elif model == "htdemucs_ft.yaml":
        entries.append((_DEMUCS, False))
    if target_dir:
        entries.extend(_registry_entries(_registry_json(Path(target_dir) / "download_checks.json"), model))
    if not entries:
        return []

    # Use the bundled registry's sidecar names, then add domestic ModelScope + upstream sources.
    primary, vip = entries[0]
    result = []
    for name in primary:
        if not safe_filename(name):
            return []
        upstream = [files[name] for files, _ in entries if name in files]
        release = f"{_AUDIO_SEPARATOR}/{name}"
        sources = [*upstream, release] if vip or name.endswith(".th") else [release, *upstream]
        if name in _HF_FILES:
            sources.insert(0, _HF_FILES[name])
        if name in _MODELSCOPE_FILES:
            sources.insert(0, _MODELSCOPE_FILES[name])
        result.append((name, _expand_urls(sources, hf_endpoint)))
    return result


def _checksums(packages: Iterable[Path]) -> dict[str, str]:
    result = _CATALOG_SHA256.copy()
    for package in reversed(tuple(packages)):
        hashes = _registry_json(package / "model-checksums.json").get("sha256")
        if isinstance(hashes, dict):
            result.update({name: value.lower() for name, value in hashes.items()
                           if isinstance(value, str) and re.fullmatch(r"[a-fA-F0-9]{64}", value)})
    return result


class _Cancelled(Exception):
    pass


class _SlowSource(ValueError):
    pass


def _is_direct_domestic(url: str) -> bool:
    host = (urlsplit(url).hostname or "").lower()
    return host in _DIRECT_DOMESTIC_HOSTS or host.endswith(".modelscope.cn") or host.endswith(".aliyuncs.com")


class _CancellableSocket:
    """Poll a response socket without discarding buffered HTTP or TLS data."""

    def __init__(self, sock: socket.socket, check: Callable[[], None]) -> None:
        self.sock = sock
        self.check = check
        self.timeout = sock.gettimeout() or _HTTP_TIMEOUT

    def __getattr__(self, name: str) -> Any:
        return getattr(self.sock, name)

    def recv_into(self, buffer) -> int:
        deadline = time.monotonic() + self.timeout
        while True:
            self.check()
            try:
                return self.sock.recv_into(buffer)
            except (BlockingIOError, ssl.SSLWantReadError):
                readers, writers = [self.sock], []
            except ssl.SSLWantWriteError:
                readers, writers = [], [self.sock]
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("HTTP response stalled")
            select.select(readers, writers, [], min(0.15, remaining))


def _kill(proc: subprocess.Popen) -> None:
    try:
        proc.kill()
    except OSError:
        logger.debug("nanami_cover: 停止下载子进程失败", exc_info=True)


class _Transfer:
    def __init__(self, item: DownloadTask, timeout: float) -> None:
        self.item = item
        self.cancel_event = threading.Event()
        self.finished = threading.Event()
        self.deadline = time.monotonic() + max(1.0, timeout)
        self.process: subprocess.Popen | None = None
        self.failed_proxies: set[str] = set()
        self._sockets: set[socket.socket] = set()
        self._socket_lock = threading.Lock()
        self._last_at = time.monotonic()
        self._last_bytes = 0
        self._received = 0

    def check(self) -> None:
        if self.cancel_event.is_set():
            raise _Cancelled
        if time.monotonic() >= self.deadline:
            raise TimeoutError("模型下载超时，已停掉")

    def interrupt(self) -> None:
        with self._socket_lock:
            for sock in self._sockets:
                try:
                    sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass

    @contextmanager
    def reading(self, response: requests.Response, check: Callable[[], None]):
        raw = response.raw
        transport = getattr(getattr(getattr(raw, "_fp", None), "fp", None), "raw", None)
        response_socket = getattr(transport, "_sock", None)
        sock = response_socket or getattr(raw.connection, "sock", None)
        with self._socket_lock:
            check()
            if sock is not None:
                self._sockets.add(sock)
        with _LOCK:
            if self.item.running:
                self.item.connections += 1
        try:
            if response_socket is None:
                yield
            else:
                # On Windows shutdown alone may leave a pending timed recv blocked.
                wrapped = _CancellableSocket(response_socket, check)
                original_timeout = response_socket.gettimeout()
                response_socket.setblocking(False)
                transport._sock = wrapped
                try:
                    yield
                finally:
                    if getattr(transport, "_sock", None) is wrapped:
                        transport._sock = response_socket
                    if response_socket.fileno() != -1:
                        response_socket.settimeout(original_timeout)
        finally:
            with _LOCK:
                if self.item.running:
                    self.item.connections -= 1
            with self._socket_lock:
                self._sockets.discard(sock)

    def progress_locked(self, done: int, total: int, received: int = 0, *, force: bool = False) -> None:
        if not self.item.running:
            return
        item = self.item
        item.done_bytes = done
        item.total_bytes = total
        item.percent = min(99.9, round(done * 100 / total, 1)) if total else 0.0
        if not total or item.eta_seconds is None:
            item.eta_seconds = 0.0 if total else None
        self._received += received
        if force:
            self._sample_locked()
            _publish_locked()

    def _sample_locked(self) -> None:
        item = self.item
        now = time.monotonic()
        interval = now - self._last_at
        if interval >= _UPDATE_INTERVAL:
            sample = (self._received - self._last_bytes) / interval
            if item.speed_bps:
                item.speed_bps += (sample - item.speed_bps) * (1 - math.exp(-interval / 2.0))
            else:
                item.speed_bps = sample
            if item.speed_bps < 1.0:
                item.speed_bps = 0.0
            self._last_at, self._last_bytes = now, self._received
        item.rate = f"{_human(item.speed_bps, speed=True)}/s" if item.speed_bps else ""
        item.eta_seconds = round(max(0, item.total_bytes - item.done_bytes) / item.speed_bps, 1) if (
            item.total_bytes and item.speed_bps
        ) else (
            0.0 if item.total_bytes else None
        )

    def tick(self) -> None:
        while not self.finished.wait(_UPDATE_INTERVAL):
            with _LOCK:
                if not self.item.running:
                    return
                if self.item.speed_bps or self._received != self._last_bytes:
                    self._sample_locked()
                    _publish_locked()

    def set_status(self, message: str, percent: float | None = None) -> None:
        with _LOCK:
            if not self.item.running:
                return
            self.item.message = message
            if percent is not None:
                self.item.percent = min(99.9, max(0.0, round(float(percent), 1)))
            self.item.connections = 0
            self.item.speed_bps = 0.0
            self.item.rate = ""
            self.item.eta_seconds = None
            _publish_locked()

    def finish_locked(self, status: str, message: str, *, size: int = 0) -> None:
        if not self.item.running:
            return
        item = self.item
        item.status = status
        item.message = message
        item.error = message if status == "error" else ""
        item.connections = 0
        item.speed_bps = 0.0
        item.rate = ""
        item.eta_seconds = 0.0 if item.total_bytes or status == "done" else None
        item.finished_at = time.time()
        if status == "done":
            item.done_bytes = item.total_bytes = item.bytes_on_disk = size
            item.percent = 100.0


def start(
    models: Iterable[str], target_dir: str, *, python: str, script: str, cwd: str | None = None,
    timeout: float = 3600.0, env: dict[str, str] | None = None, packages: Iterable[Path] = (),
    fallback_env: Callable[[], dict[str, str]] | None = None,
) -> list[str]:
    pending = []
    packages = tuple(packages)
    with _LOCK:
        for model in models:
            name = str(model or "").strip()
            if not safe_filename(name) or (_TASKS.get(name) is not None and _TASKS[name].running):
                continue
            item = DownloadTask(name, Path(target_dir or ".").as_posix(), time.time())
            transfer = _Transfer(item, timeout)
            pending.append((transfer, _WORKERS.get(name)))
            _TASKS[name] = item
            _WORKERS[name] = transfer
        if pending:
            _publish_locked()
    for transfer, previous in pending:
        threading.Thread(target=transfer.tick, name="nanami-cover-download-progress", daemon=True).start()
        threading.Thread(target=_worker, args=(transfer, previous, python, script, cwd, env, packages, fallback_env),
                         name="nanami-cover-download", daemon=True).start()
    return [transfer.item.model for transfer, _ in pending]


def start_custom(
    task_id: str,
    target_dir: str | Path,
    assets: list[tuple[str, list[str]]],
    *,
    checksums: Mapping[str, str] | None = None,
    label: str = "",
    timeout: float = 3600.0,
    post_process: Callable[[_Transfer, Path], int | None] | None = None,
) -> bool:
    """Download custom multi-file assets (e.g. SVC runtime zip or weights) via the shared queue."""
    name = str(task_id or "").strip()
    if not name or not assets:
        return False
    with _LOCK:
        if _TASKS.get(name) is not None and _TASKS[name].running:
            return False
        item = DownloadTask(name, Path(target_dir).as_posix(), time.time(), label=str(label or name))
        transfer = _Transfer(item, timeout)
        previous = _WORKERS.get(name)
        _TASKS[name] = item
        _WORKERS[name] = transfer
        _publish_locked()
    checksum_map = {str(k): str(v).lower() for k, v in (checksums or {}).items() if v}
    threading.Thread(target=transfer.tick, name="nanami-cover-download-progress", daemon=True).start()
    threading.Thread(
        target=_custom_worker,
        args=(transfer, previous, list(assets), checksum_map, post_process),
        name="nanami-cover-custom-download",
        daemon=True,
    ).start()
    return True


def cancel(model: str) -> bool:
    with _LOCK:
        targets = [transfer for name, transfer in _WORKERS.items()
                   if transfer.item.running and model in ("*", name)]
        for transfer in targets:
            transfer.cancel_event.set()
            transfer.finish_locked("cancelled", "已取消下载")
        _publish_locked()
    for transfer in targets:
        transfer.interrupt()
        if transfer.process is not None:
            _kill(transfer.process)
    return bool(targets)


def reset() -> None:
    cancel("*")
    clear_finished()


@dataclass(frozen=True)
class _Probe:
    source: str
    url: str
    total: int
    supports_range: bool
    validator: str


_CONTENT_RANGE = re.compile(r"bytes (\d+)-(\d+)/(\d+)", re.IGNORECASE)


def _validate_response(response: requests.Response) -> None:
    if response.status_code not in (200, 206):
        raise ValueError(f"HTTP {response.status_code}")
    kind = response.headers.get("Content-Type", "").split(";", 1)[0].strip().lower()
    if kind in {"text/html", "application/xhtml+xml"}:
        raise ValueError("服务器返回了 HTML 页面")
    if response.headers.get("Content-Encoding", "identity").strip().lower() != "identity":
        raise ValueError("服务器返回了压缩响应")


def _validator(response: requests.Response) -> str:
    etag = response.headers.get("ETag", "")
    return etag if etag and not etag.startswith("W/") else response.headers.get("Last-Modified", "")


def _redirect_is_range_bound(url: str) -> bool:
    query = parse_qs(urlsplit(url).query)
    if "range" in query.get("X-Amz-SignedHeaders", [""])[0].lower().split(";"):
        return True
    # Hugging Face's CloudFront policy can sign a specific Range header.
    policy = query.get("Policy", [""])[0]
    if policy:
        try:
            value = base64.b64decode(policy.translate(str.maketrans("-_~", "+=/")))
            return b"byterange" in value.lower()
        except ValueError:
            return True
    return False


def _get(transfer: _Transfer, url: str, *, byte_range: str | None = None,
         timeout: float = _HTTP_TIMEOUT) -> requests.Response:
    transfer.check()
    headers = {"Accept-Encoding": "identity"}
    if byte_range is not None:
        headers["Range"] = byte_range
    limit = min(timeout, max(0.1, transfer.deadline - time.monotonic()))
    if _is_direct_domestic(url):
        session = requests.Session()
        session.trust_env = False
        return session.get(url, headers=headers, stream=True, timeout=limit)
    return requests.get(url, headers=headers, stream=True, timeout=limit)


def _probe(response: requests.Response, url: str, filename: str) -> _Probe:
    _validate_response(response)
    supports_range = response.status_code == 206
    total = int(response.headers.get("Content-Length") or 0)
    if supports_range:
        match = _CONTENT_RANGE.fullmatch(response.headers.get("Content-Range", ""))
        if match is None or match.group(1, 2) != ("0", "0"):
            raise ValueError("服务器返回了错误的探测范围")
        total = int(match[3])
    if (total and total < _minimum(filename)) or (not total and "Content-Length" in response.headers):
        raise ValueError(f"文件太小（{total} B）")
    endpoint = url if _redirect_is_range_bound(response.url) else response.url
    return _Probe(url, endpoint, total, supports_range, _validator(response))


class _FileProgress:
    def __init__(self, transfer: _Transfer, offset: int, probe: _Probe, connections: int,
                 *, show_total: bool, resumed: int = 0) -> None:
        self.transfer = transfer
        self.done = offset + resumed
        self.total = offset + probe.total if probe.total and show_total else 0
        with _LOCK:
            item = transfer.item
            if item.running:
                item.source_host = urlsplit(probe.source).hostname or ""
                item.message = f"{connections} 线程并发下载中" if connections > 1 else "下载中"
                transfer.progress_locked(self.done, self.total, force=True)

    def add(self, size: int) -> None:
        with _LOCK:
            self.done += size
            self.transfer.progress_locked(self.done, self.total, size)


def _copy_response(response: requests.Response, stream, progress: _FileProgress,
                   limit: int, check: Callable[[], None], advance: Callable[[int], None] | None = None) -> None:
    raw = response.raw
    read = getattr(raw, "read1", raw.read)
    written = 0
    with progress.transfer.reading(response, check):
        while True:
            check()
            chunk = read(_BUFFER)
            check()
            if not chunk:
                break
            if limit and written + len(chunk) > limit:
                raise ValueError("服务器返回的数据超出预期长度")
            stream.write(chunk)
            written += len(chunk)
            if advance is not None:
                advance(len(chunk))
            progress.add(len(chunk))
    if limit and written != limit:
        raise ValueError(f"响应提前结束（{written}/{limit} B）")


def _range_response(transfer: _Transfer, probe: _Probe, start: int, end: int,
                    timeout: float) -> requests.Response:
    for url in dict.fromkeys((probe.url, probe.source)):
        try:
            response = _get(transfer, url, byte_range=f"bytes={start}-{end}", timeout=timeout)
            try:
                _validate_response(response)
                expected = f"bytes {start}-{end}/{probe.total}"
                if response.status_code != 206 or response.headers.get("Content-Range", "").lower() != expected:
                    raise ValueError("服务器返回了错误的下载范围")
                validator = _validator(response)
                if probe.validator and validator and validator != probe.validator:
                    raise ValueError("服务器文件版本已变化")
            except ValueError:
                response.close()
                raise
        except (requests.RequestException, ValueError):
            if url == probe.source:
                raise
        else:
            return response
    raise ValueError("服务器不支持所需的下载范围")


def _chunk_size(total: int) -> int:
    if total < _PARALLEL_MIN:
        return total
    # Keep eight chunks even on smaller files. Large files use a rolling queue of 4 MiB chunks.
    return min(4 * 1024 * 1024, (total + _CONNECTIONS - 1) // _CONNECTIONS)


def _ranged(transfer: _Transfer, probe: _Probe, part: Path, meta: Path, offset: int,
            *, show_total: bool, timeout: float, allow_slow_failover: bool = False) -> None:
    total = probe.total
    size = _chunk_size(total)
    spans = [(start, min(start + size, total)) for start in range(0, total, size)]
    identity = {"url": probe.source, "total": total, "chunk_size": size, "validator": probe.validator}
    stored = _read_json(meta)
    received: dict[str, int] = {}
    if stored.get("identity") == identity and _file_bytes(part) == total:
        records = stored.get("received")
        if isinstance(records, dict):
            received = {str(i): count for i, (start, stop) in enumerate(spans)
                        if type(count := records.get(str(i))) is int and 0 < count <= stop - start}
    if not received:
        with _LOCK:
            transfer.check()
            transfer.item.source_host = urlsplit(probe.source).hostname or ""
            if show_total:
                transfer.item.total_bytes = offset + total
            transfer.item.message = f"已连接，正在准备文件空间（{_human(total)}）…"
            _publish_locked()
        with part.open("wb") as stream:
            stream.truncate(total)
    _atomic_json(meta, {"identity": identity, "received": received})
    pending = [(str(i), start, stop) for i, (start, stop) in enumerate(spans)
               if received.get(str(i), 0) < stop - start]
    connections = min(_CONNECTIONS, len(pending))
    progress = _FileProgress(transfer, offset, probe, connections, show_total=show_total,
                             resumed=sum(received.values()))
    if not pending:
        return

    meta_lock = threading.Lock()
    failed = threading.Event()
    slow_reason: list[str] = []
    started_at = time.monotonic()
    initial_done = progress.done

    def check() -> None:
        transfer.check()
        if failed.is_set():
            raise _Cancelled
        if allow_slow_failover and total >= _PARALLEL_MIN:
            elapsed = time.monotonic() - started_at
            if elapsed >= _SLOW_CHECK_SEC:
                avg_bps = max(0, progress.done - initial_done) / elapsed
                if avg_bps < _SLOW_FALLBACK_BPS:
                    slow_reason.append(f"速度过慢（{_human(avg_bps, speed=True)}），自动切换镜像")
                    failed.set()
                    transfer.interrupt()
                    raise _SlowSource(slow_reason[-1])

    def fetch(key: str, start: int, stop: int) -> None:
        with meta_lock:
            count = received.get(key, 0)

        def advance(amount: int) -> None:
            nonlocal count
            count += amount

        for attempt in range(4):
            check()
            previous = count
            try:
                with _range_response(transfer, probe, start + count, stop - 1, timeout) as response:
                    with part.open("r+b") as stream:
                        stream.seek(start + count)
                        _copy_response(response, stream, progress, stop - start - count, check, advance)
            except _SlowSource:
                raise
            except (requests.RequestException, OSError, ValueError, StreamError):
                check()
                if attempt == 3 or count == stop - start:
                    failed.set()
                    transfer.interrupt()
                    raise
                transfer.cancel_event.wait(0.25 * 2 ** attempt)
            finally:
                if count != previous:
                    with meta_lock:
                        received[key] = count
                        _atomic_json(meta, {"identity": identity, "received": received})
            if count == stop - start:
                return

    if connections == 1:
        fetch(*pending[0])
        return
    with ThreadPoolExecutor(max_workers=connections, thread_name_prefix="nanami-cover-range") as pool:
        futures = [pool.submit(fetch, *chunk) for chunk in pending]
        errors = []
        for future in futures:
            try:
                future.result()
            except _Cancelled:
                pass
            except Exception as exc:
                errors.append(exc)
        transfer.check()
        if slow_reason:
            raise _SlowSource(slow_reason[0])
        if errors:
            raise errors[0]


def _streamed(transfer: _Transfer, probe: _Probe, response: requests.Response, part: Path,
              meta: Path, offset: int, *, show_total: bool, allow_slow_failover: bool = False) -> None:
    progress = _FileProgress(transfer, offset, probe, 1, show_total=show_total)
    started_at = time.monotonic()
    initial_done = progress.done

    def check() -> None:
        transfer.check()
        if allow_slow_failover and (probe.total == 0 or probe.total >= _PARALLEL_MIN):
            elapsed = time.monotonic() - started_at
            if elapsed >= _SLOW_STREAM_CHECK_SEC:
                avg_bps = max(0, progress.done - initial_done) / elapsed
                if avg_bps < _SLOW_STREAM_BPS:
                    raise _SlowSource(f"单线程过慢（{_human(avg_bps, speed=True)}），自动切换镜像")

    with part.open("wb") as stream:
        try:
            _copy_response(response, stream, progress, probe.total, check)
        finally:
            _atomic_json(meta, {"stream_bytes": progress.done - offset})


def _validate_file(transfer: _Transfer, part: Path, filename: str, total: int,
                   checksum: str | None) -> int:
    size = _file_bytes(part)
    if size < _minimum(filename) or (total and size != total):
        raise ValueError(f"文件大小不符（{size}/{total} B）")
    with part.open("rb") as stream:
        if _is_html(stream.read(512)):
            raise ValueError("服务器返回了 HTML 页面")
        if checksum:
            stream.seek(0)
            digest = hashlib.sha256()
            while block := stream.read(1024 * 1024):
                transfer.check()
                digest.update(block)
            if digest.hexdigest() != checksum:
                raise ValueError("SHA-256 校验失败")
    return size


def _download_file(transfer: _Transfer, target: Path, urls: list[str], offset: int,
                   *, show_total: bool, checksum: str | None) -> int:
    part = target.with_name(target.name + ".part")
    meta = part.with_name(part.name + ".meta")
    errors = []
    expanded: list[tuple[str, str]] = []
    added_gh_proxies = False
    for url in urls:
        if (checksum and not added_gh_proxies and urlsplit(url).hostname == "github.com"
                and "/releases/download/" in url):
            for proxy_base in _GH_PROXIES:
                if proxy_base not in transfer.failed_proxies:
                    expanded.append((f"{proxy_base}/{url}", proxy_base))
            added_gh_proxies = True
        expanded.append((url, ""))

    try:
        total_candidates = len(expanded)
        for index, (source, proxy_base) in enumerate(expanded):
            transfer.check()
            has_fallback = index < total_candidates - 1
            timeout = _PROXY_TIMEOUT if proxy_base else _HTTP_TIMEOUT
            host = urlsplit(source).hostname or source
            is_small_meta = target.suffix.lower() in {".yaml", ".yml", ".json"}
            try:
                probe_range = None if is_small_meta else "bytes=0-0"
                with _get(transfer, source, byte_range=probe_range, timeout=timeout) as response:
                    probe = _probe(response, source, target.name)
                    if probe.supports_range and not is_small_meta:
                        response.close()
                        _ranged(transfer, probe, part, meta, offset, show_total=show_total,
                                timeout=timeout, allow_slow_failover=has_fallback)
                    else:
                        _streamed(transfer, probe, response, part, meta, offset,
                                  show_total=show_total, allow_slow_failover=has_fallback)
                try:
                    size = _validate_file(transfer, part, target.name, probe.total, checksum)
                except ValueError:
                    part.unlink(missing_ok=True)
                    meta.unlink(missing_ok=True)
                    raise
                with _LOCK:
                    transfer.check()
                    os.replace(part, target)
                    meta.unlink(missing_ok=True)
                    partial_marker(target.parent, target.name).unlink(missing_ok=True)
                return size
            except (requests.RequestException, OSError, ValueError, StreamError) as exc:
                transfer.check()
                if proxy_base:
                    transfer.failed_proxies.add(proxy_base)
                detail = str(exc) if isinstance(exc, ValueError) else type(exc).__name__
                errors.append(f"{host}：{detail}")
                logger.info("nanami_cover: %s 切换下载源（%s）", target.name, errors[-1])
        raise ValueError(f"{target.name} 下载失败：" + "；".join(errors))
    finally:
        if transfer.cancel_event.is_set():
            stored = _read_json(meta)
            completed = stored.get("received")
            kept = sum(size for size in completed.values() if type(size) is int) if isinstance(completed, dict) else 0
            if type(stored.get("stream_bytes")) is int:
                kept = stored["stream_bytes"]
            if kept < _KEEP_PARTIAL:
                part.unlink(missing_ok=True)
                meta.unlink(missing_ok=True)


def _download_assets(transfer: _Transfer, folder: Path, assets: list[tuple[str, list[str]]],
                     checksums: dict[str, str]) -> int:
    size = 0
    # Install sidecars before the main file so it becomes usable as soon as it lands.
    ordered = sorted(assets, key=lambda asset: asset[0] == transfer.item.model)
    for index, (name, urls) in enumerate(ordered):
        target = folder / name
        with _LOCK:
            file_lock = _FILE_LOCKS.setdefault(target.resolve(), threading.Lock())
        while not file_lock.acquire(timeout=0.1):
            transfer.check()
        try:
            transfer.check()
            if usable_file(target):
                size += _file_bytes(target)
            else:
                size += _download_file(transfer, target, urls, size, show_total=index == len(ordered) - 1,
                                       checksum=checksums.get(name))
        finally:
            file_lock.release()
    return size


def _fallback(transfer: _Transfer, folder: Path, python: str, script: str, cwd: str | None,
              env: dict[str, str] | None) -> int:
    item = transfer.item
    target = folder / item.model
    marker = partial_marker(folder, item.model)
    with _LOCK:
        transfer.check()
        if marker.is_file() or (target.is_file() and not usable_file(target)):
            target.unlink(missing_ok=True)
        marker.write_text(item.model, encoding="utf-8")
        item.connections = 1
        item.message = "使用 audio-separator 下载"
        _publish_locked()
        command = [python, "-B", "-u", script, "--mode", "download", "--model", item.model, "--model-dir", str(folder)]
        proc = subprocess.Popen(command, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, encoding="utf-8", errors="replace",
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        transfer.process = proc
    watchdog = threading.Timer(max(0.0, transfer.deadline - time.monotonic()), _kill, args=(proc,))
    watchdog.daemon = True
    watchdog.start()
    payload = {}
    try:
        with proc.stdout:
            for line in proc.stdout:
                transfer.check()
                try:
                    row = json.loads(line) if line.startswith("{") else None
                except ValueError:
                    row = None
                if isinstance(row, dict) and row.get("status") != "log":
                    payload = row
                sample = parse_progress(line)
                if sample:
                    with _LOCK:
                        done = sample.get("done_bytes", item.done_bytes)
                        total = sample.get("total_bytes", item.total_bytes)
                        if done >= item.done_bytes and total >= item.total_bytes:
                            transfer.progress_locked(done, total, done - item.done_bytes)
        code = proc.wait()
        transfer.check()
        if code != 0 or payload.get("status") != "ok":
            raise ValueError(payload.get("message") or f"sep_runner 退出码 {code}")
        size = _validate_file(transfer, target, target.name, 0, None)
        with _LOCK:
            transfer.check()
            marker.unlink(missing_ok=True)
        return size
    finally:
        watchdog.cancel()
        if proc.poll() is None:
            _kill(proc)
            proc.wait()
        transfer.process = None
        if transfer.cancel_event.is_set() and _file_bytes(target) < _KEEP_PARTIAL:
            target.unlink(missing_ok=True)
            marker.unlink(missing_ok=True)


def _custom_worker(
    transfer: _Transfer,
    previous: _Transfer | None,
    assets: list[tuple[str, list[str]]],
    checksums: dict[str, str],
    post_process: Callable[[_Transfer, Path], int | None] | None,
) -> None:
    item = transfer.item
    try:
        if previous is not None:
            previous.finished.wait()
        transfer.check()
        folder = Path(item.target_dir).resolve()
        folder.mkdir(parents=True, exist_ok=True)
        size = _download_assets(transfer, folder, assets, checksums)
        transfer.check()
        if post_process is not None:
            result_size = post_process(transfer, folder)
            if isinstance(result_size, int) and result_size > 0:
                size = result_size
        with _LOCK:
            transfer.finish_locked("done", "已安装就绪", size=size)
            _publish_locked()
    except _Cancelled:
        pass
    except Exception as exc:
        logger.warning("nanami_cover: 自定义资产任务失败 %s（%s）", item.model, exc)
        with _LOCK:
            if item.running:
                transfer.finish_locked("error", str(exc)[:400])
                _publish_locked()
    finally:
        with _LOCK:
            if _WORKERS.get(item.model) is transfer:
                del _WORKERS[item.model]
        transfer.finished.set()


def _worker(transfer: _Transfer, previous: _Transfer | None, python: str, script: str, cwd: str | None,
            env: dict[str, str] | None, packages: tuple[Path, ...],
            fallback_env: Callable[[], dict[str, str]] | None) -> None:
    item = transfer.item
    try:
        if previous is not None:
            # Keep this link in the worker chain until the previous writer has released its files.
            previous.finished.wait()
        transfer.check()
        folder = Path(item.target_dir).resolve()
        folder.mkdir(parents=True, exist_ok=True)
        packages = packages or tuple(registry_paths(python, env))
        endpoint = (env or {}).get("HF_ENDPOINT")
        assets = resolve_model_files(item.model, folder, packages=packages, hf_endpoint=endpoint)
        if assets:
            size = _download_assets(transfer, folder, assets, _checksums(packages))
        else:
            if fallback_env is not None:
                env = {**(env if env is not None else os.environ), **fallback_env()}
            size = _fallback(transfer, folder, python, script, cwd, env)
        with _LOCK:
            transfer.finish_locked("done", "下载完成", size=size)
            _publish_locked()
    except _Cancelled:
        pass
    except Exception as exc:
        logger.warning("nanami_cover: 模型下载失败 %s（%s）", item.model, exc)
        with _LOCK:
            if item.running:
                transfer.finish_locked("error", str(exc)[:400])
                _publish_locked()
    finally:
        with _LOCK:
            if _WORKERS.get(item.model) is transfer:
                del _WORKERS[item.model]
        transfer.finished.set()


_PERCENT_RE = re.compile(r"(\d{1,3})%\|")
_SIZE_RE = re.compile(r"([\d.]+)\s*([KMGT]?i?B?)/\s*([\d.]+)\s*([KMGT]?i?B?)", re.IGNORECASE)
_RATE_RE = re.compile(r"([\d.]+)\s*([KMGT]?i?B?)/s", re.IGNORECASE)


def parse_progress(line: str) -> dict[str, Any] | None:
    """Read legacy tqdm output from the unresolved-model fallback."""
    percent = _PERCENT_RE.search(line)
    size = _SIZE_RE.search(line)
    if percent is None and (size is None or not (size[2] or size[4])):
        return None
    result: dict[str, Any] = {}
    if percent:
        result["percent"] = min(100.0, float(percent[1]))
    if size:
        units = {"": 1, "K": 1024, "M": 1024 ** 2, "G": 1024 ** 3, "T": 1024 ** 4}
        for key, amount, unit in (("done_bytes", size[1], size[2]), ("total_bytes", size[3], size[4])):
            try:
                result[key] = int(float(amount) * units[unit.upper().rstrip("IB")])
            except ValueError:
                return None
    rate = _RATE_RE.search(line)
    if rate:
        result["rate"] = f"{rate[1]} {rate[2]}/s"
    return result
