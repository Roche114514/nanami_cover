"""唱过的歌就别再唱第二遍：成品索引 + 命中回放。

键怎么定：

    query:<音源>:<规范化歌名>      ← 同一句"唱一首恋爱循环"再点一次
    bvid:<BV 号>                  ← 同一个视频换了说法（BV 号 / 链接 / 标题指向同一首）

再加一层 **profile 签名**（换声模型 + index_rate + 是否跳过换声/去混响 + 人声增益）：
设置一改，签名就变，缓存自动失效——否则会拿旧嗓子、旧参数的成品糊弄人。

落盘是 `data/nanami_cover/cache.json`，与插件目录无关：升级插件不丢缓存。
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import threading
import time
from pathlib import Path
from typing import Any, Iterable

from .cache_manager import file_lock, write_json

logger = logging.getLogger(__name__)


def normalize(text: str) -> str:
    """歌名规范化：去掉书名号/空格/大小写差异，只留可用于匹配的骨架。"""
    body = str(text or "").lower()
    body = re.sub(r"[《》「」\"“”'()（）\[【】]", "", body)
    body = re.sub(r"\s+", "", body)
    body = re.sub(r"^.*[/\\]", "", body)          # 本地路径只留文件名
    body = re.sub(r"\.(wav|mp3|flac|m4a|aac|ogg|opus|wma)$", "", body)
    return body[:120]


def bvid_of(text: str) -> str:
    match = re.search(r"(BV[A-Za-z0-9]+)", str(text or ""), re.I)
    return match.group(1) if match else ""


def _profile_key(key: str, profile: str) -> str:
    digest = hashlib.sha1(str(profile or "").encode("utf-8", "replace")).hexdigest()[:12]
    return f"{key}@{digest}"


class CoverCache:
    """成品索引。所有写操作都加锁 + 原子替换。"""

    def __init__(self, path: Path, *, max_entries: int = 60) -> None:
        self._path = Path(path)
        self._lock_path = self._path.with_suffix(".lock")
        self._lock = threading.Lock()
        self._max = max(10, int(max_entries))
        self._entries: dict[str, dict[str, Any]] = {}
        self._load()

    # ── 键 ──────────────────────────────────────────────────────────────
    @staticmethod
    def keys_for(query: str, source: str) -> list[str]:
        keys = [f"query:{source}:{normalize(query)}"]
        bvid = bvid_of(query)
        if bvid:
            keys.append(f"bvid:{bvid.upper()}")
        return [key for key in keys if key.split(":")[-1]]

    # ── 查 ──────────────────────────────────────────────────────────────
    def lookup(self, keys: Iterable[str], profile: str) -> dict[str, Any] | None:
        """命中就返回那条记录（并确认成品文件还在）。"""
        with self._lock, file_lock(self._lock_path):
            self._load()
            for key in keys:
                for slot in (_profile_key(key, profile), key):
                    entry = self._entries.get(slot)
                    if not entry:
                        continue
                    if str(entry.get("profile") or "") != profile:
                        continue
                    path = Path(str(entry.get("output") or ""))
                    if not path.is_file():
                        logger.info("nanami_cover: 缓存记录指向的成品没了，丢掉 %s", path)
                        self._entries.pop(slot, None)
                        self._save_locked()
                        continue
                    entry["hits"] = int(entry.get("hits") or 0) + 1
                    entry["last_hit_at"] = time.time()
                    self._save_locked()
                    return dict(entry)
        return None

    # ── 存 ──────────────────────────────────────────────────────────────
    def store(self, keys: Iterable[str], profile: str, output: str, *, title: str = "",
              source: str = "", lyrics_path: str = "", singer: str = "") -> None:
        path = Path(str(output or ""))
        if not path.is_file():
            return
        record = {
            "output": str(path),
            "profile": profile,
            "title": str(title or path.stem),
            "source": str(source or ""),
            "lyrics_path": str(lyrics_path or ""),
            "singer": str(singer or ""),
            "created_at": time.time(),
            "hits": 0,
        }
        with self._lock, file_lock(self._lock_path):
            self._load()
            if not path.is_file():
                return
            for key in keys:
                if key.split(":")[-1]:
                    self._entries[_profile_key(key, profile)] = dict(record)
            self._trim_locked()
            self._save_locked()
        logger.info("nanami_cover: 已记入缓存 %s", path.name)

    def stats(self) -> dict[str, int]:
        with self._lock:
            self._load()
            return {"entries": len(self._entries)}

    def remove_paths(self, paths: Iterable[Path | str]) -> int:
        removed_paths = {Path(path).resolve() for path in paths}
        if not removed_paths:
            return 0
        with self._lock, file_lock(self._lock_path):
            self._load()
            keys = []
            for key, entry in self._entries.items():
                output = entry.get("output")
                if isinstance(output, str) and output:
                    try:
                        path = Path(output).resolve()
                    except (OSError, RuntimeError, ValueError):
                        continue
                    if any(path.is_relative_to(removed) for removed in removed_paths):
                        keys.append(key)
            for key in keys:
                del self._entries[key]
            if keys:
                self._save_locked()
            return len(keys)

    # ── 内部 ────────────────────────────────────────────────────────────
    def _load(self) -> None:
        try:
            raw = json.loads(self._path.read_text(encoding="utf-8"))
            self._entries = {}
            if isinstance(raw, dict):
                entries = raw.get("entries")
                if isinstance(entries, dict):
                    self._entries = {str(k): v for k, v in entries.items() if isinstance(v, dict)}
        except FileNotFoundError:
            self._entries = {}
        except Exception:
            logger.exception("nanami_cover: 缓存文件读坏了，重新开始")

    def _save_locked(self) -> None:
        payload = {"version": 1, "entries": self._entries}
        try:
            write_json(self._path, payload)
        except OSError:
            logger.warning("nanami_cover: 写缓存失败 %s", self._path)

    def _trim_locked(self) -> None:
        overflow = len(self._entries) - self._max
        if overflow <= 0:
            return
        ordered = sorted(self._entries.items(), key=lambda item: float(item[1].get("created_at") or 0))
        for key, _entry in ordered[:overflow]:
            self._entries.pop(key, None)
