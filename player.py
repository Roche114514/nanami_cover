"""插件内置的播放器：自己解码、自己出声，一次只放一首。

（之前试过"另起一个进程 + 端口放网页播放器"，但那是两套东西，反而更绕。
这里按"播放器该有的样子"做成一个模块，直接挂在插件里，不占端口、不另开进程。）

结构：

    Player            ← 播放器：播放列表、当前曲、进度、暂停、切歌、音量
      └─ Backend       ← 出声的底座，可替换
           ├─ PygameBackend   真出声（pygame.mixer 专用一条 channel）
           └─ NullBackend     测试用（记录调用、虚拟进度）

几条硬规则（前几版翻车都在这上面）：

1. **一条专用声道**：宿主自己的语音走别的 channel，我们只占一条，且同一时刻只放一首；
2. **时长与进度自己算**：时长由音频头或解码器读取，进度根据声道起播时间和跳转位置计算；
3. **状态只有一份**（`_tracks` / `_current` / `_state`），界面读的就是它；
4. **状态回调在状态锁外**：回调可以读取播放器快照；
5. **看门狗**每 0.1 秒检查是否需要开始播放或切到下一首。
"""

from __future__ import annotations

import functools
import io
import logging
import math
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
import wave
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol

logger = logging.getLogger(__name__)

STATE_IDLE = "idle"
STATE_PLAYING = "playing"
STATE_PAUSED = "paused"
STATE_DONE = "done"


def audio_seconds(path: str | Path) -> float:
    if not path:
        return 0.0
    path = Path(path)
    try:
        info = path.stat()
    except OSError:
        return 0.0
    return _probe_seconds(str(path.absolute()), info.st_size, info.st_mtime_ns)


def _subprocess_options() -> dict:
    return {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}


@functools.lru_cache(maxsize=256)
def _probe_seconds(path: str, size: int, mtime_ns: int) -> float:
    try:
        with wave.open(path, "rb") as handle:
            rate = handle.getframerate() or 1
            return handle.getnframes() / float(rate)
    except (OSError, EOFError, wave.Error):
        pass
    exe = "ffprobe.exe" if os.name == "nt" else "ffprobe"
    bundled = Path(sys.executable).with_name(exe)
    ffprobe = str(bundled) if bundled.is_file() else shutil.which(exe)
    if ffprobe:
        try:
            probe = subprocess.run(
                [ffprobe, "-v", "error", "-show_entries", "format=duration", "-of",
                 "default=noprint_wrappers=1:nokey=1", path],
                capture_output=True, text=True, check=True, timeout=10, **_subprocess_options(),
            )
            duration = float(probe.stdout.strip())
            if math.isfinite(duration) and duration > 0:
                return duration
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
    try:
        # Bundled ffmpeg installations sometimes omit ffprobe.
        probe = subprocess.run(
            [_ffmpeg_executable(), "-hide_banner", "-nostdin", "-i", path],
            capture_output=True, text=True, errors="replace", timeout=10, **_subprocess_options(),
        )
        match = re.search(r"Duration:\s+(\d+):(\d+):(\d+(?:\.\d+)?)", probe.stderr)
        if match:
            hours, minutes, seconds = match.groups()
            return int(hours) * 3600 + int(minutes) * 60 + float(seconds)
    except (OSError, subprocess.SubprocessError):
        pass
    try:
        import pygame

        if pygame.mixer.get_init() is not None:
            return float(pygame.mixer.Sound(path).get_length())
    except Exception:  # duration is optional when no decoder is available
        pass
    return 0.0


@functools.lru_cache(maxsize=1)
def _ffmpeg_executable() -> str:
    try:
        from . import svc

        ffmpeg = svc.resolve_ffmpeg(sys.executable)
        if ffmpeg:
            return ffmpeg
    except ImportError:  # runner.py may load this module directly from disk
        pass

    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except (ImportError, RuntimeError):
        return shutil.which("ffmpeg") or "ffmpeg"


class Backend(Protocol):
    """出声底座：只要能"放一首 / 暂停 / 继续 / 停"，剩下的播放器自己管。"""

    def load(self, path: str) -> float:
        """载入并返回时长（秒，0 表示不知道）。"""

    def play(self) -> None: ...
    def pause(self) -> None: ...
    def resume(self) -> None: ...
    def seek(self, position: float) -> bool: ...
    def stop(self) -> None: ...
    def is_busy(self) -> bool:
        """还在响吗？（播放器用它判断"这一首放完了没"）"""

    def position(self) -> float:
        """已经放了多久（秒）。"""

    def set_volume(self, volume: float) -> None: ...


class NullBackend:
    """测试用：不出声，但把调用和进度都记下来。"""

    def __init__(self) -> None:
        self.calls: list[str] = []
        self.loaded: str = ""
        self._started = 0.0
        self._offset = 0.0
        self._playing = False
        self.volume = 1.0
        self.duration = 0.0

    def load(self, path: str) -> float:
        self.calls.append(f"load:{Path(path).name}")
        self.loaded = path
        self._started = time.time()
        self._offset = 0.0
        self._playing = False
        self.duration = audio_seconds(path)
        return self.duration

    def play(self) -> None:
        self.calls.append("play")
        self._started = time.time()
        self._playing = True

    def pause(self) -> None:
        self.calls.append("pause")
        if self._playing:
            self._offset += time.time() - self._started
            self._playing = False

    def resume(self) -> None:
        self.calls.append("resume")
        self._started = time.time()
        self._playing = True

    def stop(self) -> None:
        self.calls.append("stop")
        self._playing = False
        self._offset = 0.0

    def seek(self, position: float) -> bool:
        if not self.loaded or not math.isfinite(position):
            return False
        self.calls.append("seek")
        self._offset = max(0.0, min(self.duration, position)) if self.duration > 0 else max(0.0, position)
        self._started = time.time()
        return True

    def is_busy(self) -> bool:
        return self._playing and (self.duration <= 0 or self.position() < self.duration)

    def position(self) -> float:
        position = self._offset + (max(0.0, time.time() - self._started) if self._playing else 0.0)
        return min(self.duration, position) if self.duration > 0 else position

    def set_volume(self, volume: float) -> None:
        self.volume = max(0.0, min(1.0, float(volume)))


class PygameBackend:
    """真出声：pygame.mixer 里申请一条**专用 channel**，和宿主语音互不干扰。"""

    def __init__(self, channel_index: int = 31) -> None:
        import pygame

        self._pygame = pygame
        if pygame.mixer.get_init() is None:
            pygame.mixer.init()
        channels = max(channel_index + 1, pygame.mixer.get_num_channels())
        if channels != pygame.mixer.get_num_channels():
            pygame.mixer.set_num_channels(channels)
        self._channel = pygame.mixer.Channel(channel_index)
        self._sound = None
        self._segment = None
        self._raw_pcm: bytes | None = None
        self._seek_pending = False
        self._duration = 0.0
        self._volume = 0.9
        self._started = 0.0
        self._offset = 0.0
        self._paused_at = 0.0
        self._paused = False

    def load(self, path: str) -> float:
        self.stop()
        self._sound = None
        try:
            self._sound = self._pygame.mixer.Sound(str(path))
        except self._pygame.error:
            decode = subprocess.run(
                [_ffmpeg_executable(), "-nostdin", "-loglevel", "error", "-i", str(path),
                 "-vn", "-c:a", "pcm_s16le", "-f", "wav", "pipe:1"],
                capture_output=True, timeout=120, check=True, **_subprocess_options(),
            )
            self._sound = self._pygame.mixer.Sound(file=io.BytesIO(decode.stdout))
        self._duration = float(self._sound.get_length() or 0.0)
        self._sound.set_volume(self._volume)
        return self._duration

    def play(self) -> None:
        if self._sound is None:
            return
        self.stop()
        self._channel.play(self._sound)
        self._started = time.time()

    def pause(self) -> None:
        if self._started and not self._paused:
            self._paused_at = self.position()
            self._paused = True
            self._channel.pause()

    def resume(self) -> None:
        if not self._paused:
            return
        if self._seek_pending:
            if self._segment is not None:
                self._channel.play(self._segment)
        else:
            self._channel.unpause()
        self._seek_pending = False
        self._offset = self._paused_at
        self._started = time.time()
        self._paused = False

    def seek(self, position: float) -> bool:
        if self._sound is None or self._duration <= 0 or not math.isfinite(position):
            return False
        position = max(0.0, min(self._duration, position))
        if self._raw_pcm is None:
            self._raw_pcm = self._sound.get_raw()
        _freq, fmt, channels = self._pygame.mixer.get_init()
        frame_bytes = max(1, channels * (abs(fmt) // 8))
        total_frames = len(self._raw_pcm) // frame_bytes
        target_frame = int(position / self._duration * total_frames)
        segment = None
        if target_frame < total_frames:
            segment = self._pygame.mixer.Sound(buffer=self._raw_pcm[target_frame * frame_bytes:])
            segment.set_volume(self._volume)
        self._channel.stop()
        self._segment = segment
        self._offset = position
        if self._paused:
            self._paused_at = position
            self._seek_pending = True
        else:
            if segment is not None:
                self._channel.play(segment)
            self._started = time.time()
        return True

    def stop(self) -> None:
        self._paused = False
        self._channel.stop()
        self._started = 0.0
        self._offset = 0.0
        self._paused_at = 0.0
        self._segment = None
        self._raw_pcm = None
        self._seek_pending = False

    def is_busy(self) -> bool:
        if self._seek_pending and self._paused:
            return self._segment is not None
        if self._channel.get_busy():
            return True
        # SDL may not report busy until its first mixer callback after play/seek.
        return bool(self._started and time.time() - self._started < 0.1 and self.position() < self._duration)

    def position(self) -> float:
        if self._paused:
            return max(0.0, self._paused_at)
        if self._started <= 0:
            return 0.0
        return min(self._duration, self._offset + max(0.0, time.time() - self._started))

    def set_volume(self, volume: float) -> None:
        self._volume = max(0.0, min(1.0, float(volume)))
        if self._sound is not None:
            self._sound.set_volume(self._volume)
        if self._segment is not None:
            self._segment.set_volume(self._volume)


@dataclass
class Track:
    path: str
    title: str
    duration: float = 0.0
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])
    added_at: float = field(default_factory=time.time)
    state: str = STATE_IDLE
    lyrics_path: str = ""
    singer: str = ""
    autoplay: bool = True

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


class Player:
    """播放器本体：列表 + 播放 + 进度 + 暂停 + 切歌 + 音量。"""

    RECENT_LIMIT = 20

    def __init__(self, backend: Backend, *, on_change=None, on_tick=None) -> None:
        self._backend = backend
        self._on_change = on_change
        self._on_tick = on_tick
        self._lock = threading.RLock()
        self._tick_lock = threading.RLock()
        self._tracks: list[Track] = []
        self._current: Track | None = None
        self._state = STATE_IDLE          # 唯一的状态来源
        self._volume = 0.9
        self._closed = False
        self._wake = threading.Event()
        self._thread: threading.Thread | None = None
        try:
            self._backend.set_volume(self._volume)
        except Exception:  # noqa: BLE001
            logger.debug("nanami_cover: 初始音量设置失败", exc_info=True)

    def set_on_tick(self, callback) -> None:
        self._on_tick = callback

    def set_on_change(self, callback) -> None:
        self._on_change = callback

    # ── 列表 / 播放 ───────────────────────────────────────────────────
    def enqueue(self, path: str, title: str = "", *, lyrics_path: str = "", singer: str = "",
                autoplay: bool = True) -> Track:
        """加一首；如果当前空闲，立刻开始放。"""
        track = Track(path=str(path), title=str(title or Path(path).name),
                      duration=audio_seconds(path), lyrics_path=str(lyrics_path or ""),
                      singer=str(singer or ""), autoplay=autoplay)
        with self._lock:
            self._tracks.append(track)
            # 上一轮放完了（DONE）或还没开过张：新来的这首就是当前曲，
            # 不要从列表第一首重新放一遍（实测过：点新歌却从头播旧歌）。
            if self._state == STATE_DONE or (self._state == STATE_IDLE and self._current is None):
                self._current = track
                self._state = STATE_IDLE
        self._notify()
        self._kick()
        return track

    def play_now(self, path: str, title: str = "", *, lyrics_path: str = "", singer: str = "") -> Track:
        """清空列表、立刻放这一首（点歌用）。"""
        track = Track(path=str(path), title=str(title or Path(path).name), duration=audio_seconds(path),
                      lyrics_path=str(lyrics_path or ""), singer=str(singer or ""))
        with self._lock:
            self._safe_stop()
            self._tracks = [track]
            self._current = track
            self._state = STATE_IDLE
        self._notify()
        self._kick()
        return track

    def skip(self) -> bool:
        """切歌：停掉当前、放下一首（没有下一首就停）。"""
        with self._lock:
            if not self._tracks or self._state == STATE_DONE:
                return False
            index = self._index_locked()
            if index + 1 >= len(self._tracks):
                self._stop_locked(STATE_DONE)
            else:
                self._current = self._tracks[index + 1]
                self._state = STATE_IDLE
            self._safe_stop()
        self._notify()
        return True

    def prev(self) -> bool:
        with self._lock:
            if not self._tracks:
                return False
            index = max(0, self._index_locked() - 1)
            self._current = self._tracks[index]
            self._state = STATE_IDLE
            self._safe_stop()
        self._kick()
        self._notify()
        return True

    def pause(self) -> bool:
        return self._playback_state(STATE_PAUSED)

    def resume(self) -> bool:
        return self._playback_state(STATE_PLAYING)

    def toggle(self) -> bool:
        """播放/暂停开关。"""
        return self._playback_state()

    def _playback_state(self, target: str = "") -> bool:
        with self._tick_lock:
            with self._lock:
                if self._state not in (STATE_PLAYING, STATE_PAUSED) or self._state == target:
                    return False
                if self._state == STATE_PAUSED:
                    self._backend.resume()
                    self._state = STATE_PLAYING
                else:
                    self._backend.pause()
                    self._state = STATE_PAUSED
                tick = self._tick_state_locked()
            self._emit_tick(*tick)
            self._notify()
            return True

    def seek(self, position: float, *, track_id: str = "") -> bool:
        if not math.isfinite(position):
            return False
        with self._tick_lock:
            with self._lock:
                if self._state not in (STATE_PLAYING, STATE_PAUSED) or self._current is None:
                    return False
                if track_id and self._current.id != track_id:
                    return False
                if not self._backend.seek(position):
                    return False
                tick = self._tick_state_locked()
            self._emit_tick(*tick)
            self._notify()
            return True

    def stop(self) -> None:
        with self._lock:
            self._stop_locked(STATE_IDLE)
            self._tracks.clear()
            self._safe_stop()
        self._notify()

    def set_volume(self, volume: float) -> None:
        with self._lock:
            self._volume = max(0.0, min(1.0, float(volume)))
            self._backend.set_volume(self._volume)
        self._notify()

    def remove(self, track_id: str) -> bool:
        with self._lock:
            before = len(self._tracks)
            self._tracks = [one for one in self._tracks if one.id != track_id]
            if len(self._tracks) == before:
                return False
            if self._current is not None and self._current.id == track_id:
                self._stop_locked(STATE_IDLE)
                self._safe_stop()
        self._notify()
        return True

    def close(self) -> None:
        self._closed = True
        self.stop()
        self._wake.set()

    # ── 查询 ──────────────────────────────────────────────────────────
    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            current = self._current.as_dict() if self._current else None
            index = self._index_locked() if self._current else -1
            return {
                "tracks": [one.as_dict() for one in self._tracks],
                "current": current,
                "index": index,
                "state": self._state,
                "playing": self._state == STATE_PLAYING,
                "volume": self._volume,
                "position": round(float(self._backend.position()), 1),
                "duration": round(float(current["duration"]), 1) if current else 0.0,
                "waiting": [one.as_dict() for one in self._tracks[index + 1:]] if index >= 0 else [],
            }

    def current_title(self) -> str:
        with self._lock:
            return self._current.title if self._current else ""

    def pending(self) -> int:
        with self._lock:
            return 0 if self._state == STATE_DONE else len(self._tracks) - max(0, self._index_locked())

    # ── 内部 ──────────────────────────────────────────────────────────
    def _index_locked(self) -> int:
        if self._current is None:
            return -1
        for index, track in enumerate(self._tracks):
            if track.id == self._current.id:
                return index
        return -1

    def _stop_locked(self, state: str) -> None:
        self._state = state
        self._current = None

    def _kick(self) -> None:
        """确保播放线程在跑，并且立刻叫它一声。"""
        with self._lock:
            alive = self._thread is not None and self._thread.is_alive()
            if not alive:
                self._thread = threading.Thread(target=self._run, name="nanami-cover-player", daemon=True)
                self._thread.start()
        self._wake.set()

    def _run(self) -> None:
        """每 0.1 秒对一次账：该开唱就开唱，放完了就换下一首。

        以前用"嵌套等待 + 时长余量"，切歌/暂停时会撞上好几个分支，实测出现过
        "切了歌但还在放上一首"。改成拍子驱动后，状态只有一个来源，一眼能看懂。
        """
        while not self._closed:
            try:
                self._tick()
            except Exception:  # noqa: BLE001
                logger.exception("nanami_cover: 播放器 tick 出错")
            time.sleep(0.1)

    def _tick(self) -> None:
        with self._tick_lock:
            changed = False
            with self._lock:
                if self._state == STATE_IDLE and self._tracks:
                    self._start_locked(self._current or self._tracks[0])
                    changed = True
                elif self._state == STATE_PLAYING and self._current is not None:
                    duration = self._current.duration
                    if (duration > 0 and self._backend.position() >= duration) or not self._backend.is_busy():
                        self._advance_locked()
                        changed = True
                tick = self._tick_state_locked()
            self._emit_tick(*tick)
            if changed:
                self._notify()

    def _tick_state_locked(self) -> tuple[str, Track | None, float]:
        return self._state, self._current, float(self._backend.position())

    def _emit_tick(self, state: str, current: "Track | None", position: float) -> None:
        callback = self._on_tick
        if callback is None:
            return
        try:
            callback(state, current, position)
        except Exception:  # noqa: BLE001
            logger.debug("nanami_cover: 播放 tick 回调失败", exc_info=True)

    def _start_locked(self, track: Track) -> None:
        self._current = track
        try:
            duration = self._backend.load(track.path) or track.duration
            if duration:
                track.duration = duration
            self._backend.set_volume(self._volume)
            self._backend.play()
            self._state = STATE_PLAYING
            if not track.autoplay:
                self._backend.pause()
                self._state = STATE_PAUSED
        except Exception:  # noqa: BLE001
            logger.exception("nanami_cover: 播放《%s》失败，跳过", track.title)
            self._advance_locked()
            return
        logger.info("nanami_cover: 播放《%s》（%.0fs）", track.title, track.duration)

    def _advance_locked(self) -> None:
        index = self._index_locked()
        if index + 1 < len(self._tracks):
            self._current = self._tracks[index + 1]
            self._state = STATE_IDLE
        else:
            self._stop_locked(STATE_DONE)
        self._safe_stop()

    def _safe_stop(self) -> None:
        try:
            self._backend.stop()
        except Exception:  # noqa: BLE001
            logger.debug("nanami_cover: 停止播放失败", exc_info=True)

    def _notify(self) -> None:
        callback = self._on_change
        if callback is None:
            return
        try:
            callback()
        except Exception:  # noqa: BLE001
            logger.debug("nanami_cover: 播放状态回调失败", exc_info=True)
