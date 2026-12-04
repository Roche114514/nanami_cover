"""Inventory and maintenance for generated covers and the shared stem cache."""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import stat
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path, PureWindowsPath


OUTPUT_FORMATS = ("wav", "flac", "mp3")
STEM_CACHE = "_stem_cache"


@contextmanager
def file_lock(path: Path, *, timeout: float = 3.0):
    """Serialize cache operations across the bridge and chat processes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as stream:
        if os.name == "nt":
            import msvcrt

            def lock():
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            def lock():
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)

        deadline = time.monotonic() + timeout
        while True:
            try:
                lock()
                break
            except OSError as exc:
                if time.monotonic() >= deadline:
                    raise TimeoutError("音乐缓存正在使用，请稍后重试") from exc
                time.sleep(0.05)
        yield


def output_format(value: object) -> str:
    value = str(value or "").strip().lower()
    return value if value in OUTPUT_FORMATS else "wav"


def artifact_retention(value: object) -> str:
    return "full_project" if str(value or "").strip().lower() == "full_project" else "final_only"


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def read_json(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _stat(path: Path) -> os.stat_result | None:
    try:
        info = path.lstat()
        if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
            return None
        return info
    except OSError:
        return None


def is_safe_directory(path: Path) -> bool:
    info = _stat(path)
    return info is not None and stat.S_ISDIR(info.st_mode)


def is_safe_file(path: Path) -> bool:
    info = _stat(path)
    return info is not None and stat.S_ISREG(info.st_mode)


def _children(path: Path) -> list[Path]:
    if is_safe_directory(path):
        try:
            return list(path.iterdir())
        except FileNotFoundError:
            pass
    return []


def _files(path: Path):
    info = _stat(path)
    if info is None:
        return
    if stat.S_ISREG(info.st_mode):
        yield path, info
    elif stat.S_ISDIR(info.st_mode):
        for child in _children(path):
            yield from _files(child)


def _bytes(files, seen=None) -> int:
    seen = set() if seen is None else seen
    total = 0
    for path, info in files:
        key = (info.st_dev, info.st_ino) if info.st_ino else path
        if key not in seen:
            seen.add(key)
            total += info.st_size
    return total


def _preserved(path: Path, final: Path) -> bool:
    return (path == final or path == final.parent / "manifest.json"
            or path.name.lower().endswith(".lyrics.json")) and is_safe_file(path)


def _remove(path: Path) -> None:
    if is_safe_directory(path):
        shutil.rmtree(path)
    elif getattr(path.lstat(), "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_DIRECTORY:
        # Windows directory junctions must be removed as links.
        path.rmdir()
    else:
        path.unlink()


def prune_artifacts(final: Path) -> None:
    """Keep the finalized audio, manifest and lyrics sidecars in its job directory."""
    if not is_safe_directory(final.parent) or not is_safe_file(final):
        raise ValueError("找不到已合成的成品")
    _prune_directory(final.parent, final)


def _prune_directory(directory: Path, final: Path) -> None:
    for child in _children(directory):
        if _preserved(child, final):
            continue
        if is_safe_directory(child):
            _prune_directory(child, final)
            if not _children(child):
                child.rmdir()
        else:
            _remove(child)


def _has_project_entries(directory: Path, final: Path) -> bool:
    for child in _children(directory):
        if is_safe_directory(child):
            if not _children(child) or _has_project_entries(child, final):
                return True
        elif not _preserved(child, final):
            return True
    return False


def validate_item_id(item_id: str) -> str:
    if (not isinstance(item_id, str) or not item_id or item_id.startswith(".")
            or item_id.rstrip(" .") != item_id or item_id.casefold() == STEM_CACHE
            or re.search(r'[<>:"/\\|?*\x00-\x1f]', item_id) or PureWindowsPath(item_id).is_reserved()):
        raise ValueError("无效的歌曲缓存名称")
    return item_id


def _valid_id(path: Path) -> bool:
    try:
        validate_item_id(path.name)
        return True
    except ValueError:
        return False


def _final_path(item: Path, manifest: dict) -> Path | None:
    if is_safe_file(item) and item.suffix.lower().lstrip(".") in OUTPUT_FORMATS:
        return item
    if not is_safe_directory(item):
        return None
    names = [f"final_mix.{ext}" for ext in OUTPUT_FORMATS]
    recorded = PureWindowsPath(str(manifest.get("final_mix") or "")).name
    if recorded in names:
        names.remove(recorded)
        names.insert(0, recorded)
    return next((item / name for name in names if is_safe_file(item / name)), None)


def cached_final(work_dir: Path, path: str) -> Path:
    root = Path(work_dir).absolute()
    candidate = Path(path)
    if not is_safe_directory(root) or not candidate.is_absolute() or not candidate.is_relative_to(root):
        raise ValueError("无效的缓存音频路径")
    parts = candidate.relative_to(root).parts
    if not 1 <= len(parts) <= 2:
        raise ValueError("无效的缓存音频路径")
    item = root / validate_item_id(parts[0])
    manifest_path = item / "manifest.json"
    manifest = read_json(manifest_path) if is_safe_directory(item) and is_safe_file(manifest_path) else {}
    if _final_path(item, manifest) != candidate:
        raise ValueError("找不到缓存音频")
    return candidate


def _number(value: object) -> float:
    try:
        number = float(value)
        return number if math.isfinite(number) and number > 0 else 0.0
    except (TypeError, ValueError, OverflowError):
        return 0.0


def _active(item: Path, active_dirs) -> bool:
    return any(path == item or path.is_relative_to(item) or item.is_relative_to(path) for path in active_dirs)


def _inventory(work_dir: Path, active_dirs=(), *, probe_duration: bool = True) -> dict:
    from .lyrics import sidecar_lyrics_path
    from .player import audio_seconds

    work_dir = Path(work_dir).absolute()
    active = {Path(path).absolute() for path in active_dirs if path}
    children = [child for child in _children(work_dir) if child.name != ".heavy.lock"]
    files = {child: list(_files(child)) for child in children}
    stem_root = work_dir / STEM_CACHE
    final_files, project_files, songs = [], [], []
    for item in children:
        if not _valid_id(item):
            continue
        manifest_path = item / "manifest.json"
        manifest = read_json(manifest_path) if is_safe_directory(item) and is_safe_file(manifest_path) else {}
        final = _final_path(item, manifest)
        if final is None:
            project_files.extend(files[item] if is_safe_directory(item) else [])
            continue
        info = _stat(final)
        if info is None or not info.st_size:
            continue
        lyrics = sidecar_lyrics_path(final)
        has_lyrics = lyrics != work_dir / "final_mix.lyrics.json" and is_safe_file(lyrics)
        project = [(path, st) for path, st in files[item] if not _preserved(path, final)]
        final_files.append((final, info))
        project_files.extend(project)
        related = files[item] + (files.get(lyrics, []) if item == final and has_lyrics else [])
        project_bytes = _bytes(project)
        songs.append({
            "id": item.name,
            "title": str(manifest.get("title") or re.sub(r"_\d{10,}$", "", item.stem if item == final else item.name)),
            "singer": str(manifest.get("singer") or ""),
            "engine": str(manifest.get("conversion_engine") or manifest.get("engine") or ""),
            "output_format": final.suffix.lower().lstrip("."),
            "duration": _number(manifest.get("duration")) or (audio_seconds(final) if probe_duration else 0.0),
            "created_at": _number(manifest.get("created_at")) or info.st_mtime,
            "final_path": str(final),
            "lyrics_path": str(lyrics) if has_lyrics else "",
            "has_lyrics": has_lyrics,
            "final_bytes": info.st_size,
            "project_bytes": project_bytes,
            "total_bytes": _bytes(related),
            "has_project_files": item != final and (bool(project) or _has_project_entries(item, final)),
            "is_active": _active(item, active),
        })
    # Attribute shared inodes to the stem cache before counting project files.
    seen = set()
    final_bytes = _bytes(final_files, seen)
    stem_bytes = _bytes(files.get(stem_root, []), seen)
    project_bytes = _bytes(project_files, seen)
    songs.sort(key=lambda song: (-song["created_at"], song["id"]))
    return {
        "songs": songs,
        "total_disk_bytes": _bytes(file for group in files.values() for file in group),
        "final_total_bytes": final_bytes,
        "project_total_bytes": project_bytes,
        "stem_cache_bytes": stem_bytes,
        "song_count": len(songs),
        "songs_with_project_count": sum(song["has_project_files"] for song in songs),
        "stem_cache_count": sum(is_safe_directory(child) and not child.name.startswith(".") for child in _children(stem_root)),
    }


def scan_music_cache(work_dir: Path, active_dirs=()) -> dict:
    return _inventory(work_dir, active_dirs)


def _targets(scan: dict, item_ids) -> list[dict]:
    ids = {validate_item_id(item_id) for item_id in item_ids}
    songs = [song for song in scan["songs"] if song["id"] in ids]
    if ids != {song["id"] for song in songs}:
        raise ValueError("歌曲缓存已不存在，请刷新列表")
    if any(song["is_active"] for song in songs):
        raise ValueError("选中的歌曲正在合成、播放或等待播放")
    return songs


def _result(work_dir: Path, before: dict, active_dirs=(), **extra) -> dict:
    after = scan_music_cache(work_dir, active_dirs)
    return {"freed_bytes": max(0, before["total_disk_bytes"] - after["total_disk_bytes"]),
            "scan": after, **extra}


def prune_project_files(work_dir: Path, item_id: str | None = None, *, all: bool = False,
                        item_ids=None, active_dirs=()) -> dict:
    active_dirs = tuple(active_dirs)
    before = _inventory(work_dir, active_dirs, probe_duration=False)
    protected_ids = []
    if all:
        songs = [song for song in before["songs"] if song["has_project_files"]]
        protected_ids = [song["id"] for song in songs if song["is_active"]]
        songs = [song for song in songs if not song["is_active"]]
    else:
        songs = _targets(before, item_ids if item_ids is not None else [item_id])
    for song in songs:
        if song["has_project_files"]:
            prune_artifacts(Path(song["final_path"]))
    return _result(work_dir, before, active_dirs, protected_ids=protected_ids)


def delete_songs(work_dir: Path, item_ids, *, cover_cache=None, active_dirs=()) -> dict:
    active_dirs = tuple(active_dirs)
    root = Path(work_dir).absolute()
    before = _inventory(root, active_dirs, probe_duration=False)
    deleted = []
    try:
        for song in _targets(before, item_ids):
            item = root / song["id"]
            _remove(item)
            deleted.append(item)
            if str(item) == song["final_path"] and song["has_lyrics"]:
                lyrics = Path(song["lyrics_path"])
                # Flat legacy outputs with different extensions can share a sidecar.
                if not any(is_safe_file(item.with_suffix(f".{ext}")) for ext in OUTPUT_FORMATS):
                    lyrics.unlink(missing_ok=True)
    finally:
        if cover_cache is not None and deleted:
            cover_cache.remove_paths(deleted)
    return _result(root, before, active_dirs)


def clear_stem_cache(work_dir: Path, *, is_job_running=False, active_dirs=()) -> dict:
    running = is_job_running() if callable(is_job_running) else is_job_running
    if running:
        raise ValueError("歌曲正在合成，请在合成结束后清空干声缓存")
    work_dir = Path(work_dir)
    before = _inventory(work_dir, active_dirs, probe_duration=False)
    target = work_dir / STEM_CACHE
    if is_safe_directory(work_dir) and is_safe_directory(target):
        _remove(target)
    return _result(work_dir, before, active_dirs)
