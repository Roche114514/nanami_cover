"""Content-addressed WAV stems, shared by jobs under one work directory."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
from pathlib import Path

_STEMS = ("vocals", "instrumental", "backing", "dereverb")
_MAX_ENTRIES = 20
_CACHE_KEY = re.compile(r"[0-9a-f]{64}")


def cache_key(source: Path, settings: dict) -> str:
    fingerprint = hashlib.sha256()
    with source.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            fingerprint.update(chunk)
    identity = {"source_audio_fingerprint": fingerprint.hexdigest(), "settings": settings}
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode("utf-8")).hexdigest()


def _wav_size(path: Path) -> int:
    with path.open("rb") as stream:
        header = stream.read(12)
        size = os.fstat(stream.fileno()).st_size
    if size <= 44 or header[:4] != b"RIFF" or header[8:12] != b"WAVE":
        raise ValueError(f"无效的 WAV 缓存文件：{path}")
    return size


def _transfer(source: Path, target: Path) -> None:
    try:
        os.link(source, target)
    except OSError:
        shutil.copyfile(source, target)


class StemCache:
    """Call under the runner's work-directory lock, including all LRU updates."""

    def __init__(self, work_dir: Path) -> None:
        self.root = work_dir / "_stem_cache"

    def _entry(self, key: str) -> Path:
        if not _CACHE_KEY.fullmatch(key):
            raise ValueError("无效的干声缓存键")
        return self.root / key

    def restore(self, key: str, dest: Path, required: set[str]) -> dict[str, Path] | None:
        entry = self._entry(key)
        try:
            meta = entry / "meta.json"
            sizes = json.loads(meta.read_text(encoding="utf-8"))["sizes"]
            if not isinstance(sizes, dict) or not required <= sizes.keys() <= set(_STEMS):
                return None
            paths = {name: entry / f"{name}.wav" for name in sizes}
            if any(_wav_size(path) != sizes[name] for name, path in paths.items()):
                return None
            with tempfile.TemporaryDirectory(dir=dest.parent) as staging:
                ready = Path(staging) / "stems"
                ready.mkdir()
                for path in paths.values():
                    _transfer(path, ready / path.name)
                os.rename(ready, dest)
        except (OSError, ValueError, TypeError, KeyError):
            return None
        try:
            os.utime(meta, None)
        except OSError:
            pass
        return {name: dest / path.name for name, path in paths.items()}

    def store(self, key: str, stems: dict[str, Path | None]) -> None:
        entry = self._entry(key)
        self.root.mkdir(parents=True, exist_ok=True)
        # A killed runner can leave staging directories behind. The lock makes
        # it safe to discard them on the next successful store.
        for pending in self.root.glob(".pending-*"):
            self._remove(pending)
        with tempfile.TemporaryDirectory(dir=self.root, prefix=".pending-") as staging:
            ready = Path(staging) / "entry"
            ready.mkdir()
            sizes = {}
            for name in _STEMS:
                source = stems.get(name)
                if source is not None:
                    target = ready / f"{name}.wav"
                    _transfer(source, target)
                    sizes[name] = _wav_size(target)
            (ready / "meta.json").write_text(json.dumps({"sizes": sizes}), encoding="utf-8")
            if entry.exists():
                self._remove(entry)
            os.rename(ready, entry)
        entries = [path for path in self.root.iterdir() if _CACHE_KEY.fullmatch(path.name) and path.is_dir()]
        entries.sort(key=self._last_used, reverse=True)
        for old in entries[_MAX_ENTRIES:]:
            self._remove(old)

    @staticmethod
    def _last_used(entry: Path) -> int:
        try:
            return (entry / "meta.json").stat().st_mtime_ns
        except OSError:
            return 0

    def _remove(self, entry: Path) -> None:
        if entry.is_dir() and not entry.is_symlink() and entry.resolve().parent == self.root.resolve():
            shutil.rmtree(entry)
