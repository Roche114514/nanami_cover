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
2. **时长与进度自己算**：时长来自 wav 头，进度来自声道的播放位置，不依赖任何回调；
3. **状态只有一份**（`_tracks` / `_current_id` / `_state`），界面读的就是它；
4. **回调一律在锁外**：回调里再取状态也不会死锁；
5. **看门狗**每 0.5 秒对一次账：该响就该响，该停就停，超时长自己收尾。
"""

from __future__ import annotations

import logging
import threading
import time
import uuid
import wave
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol

try:  # 规范 12：插件日志走 SDK 门面
    from sdk.logging import get_logger as _sdk_get_logger

    logger = _sdk_get_logger(__name__, plugin_id="community.nanami.cover")
except Exception:  # noqa: BLE001  # 子进程/独立运行时没有 sdk
    logger = logging.getLogger(__name__)

STATE_IDLE = "idle"
STATE_PLAYING = "playing"
STATE_PAUSED = "paused"
STATE_DONE = "done"


def audio_seconds(path: str | Path) -> float:
    """读 wav 头拿时长；读不到就返回 0（播放器会退化成"不可知时长"，照样能放）。"""
    try:
        with wave.open(str(path), "rb") as handle:
            rate = handle.getframerate() or 1
            return handle.getnframes() / float(rate)
    except (OSError, EOFError, wave.Error):
        return 0.0


class Backend(Protocol):
    """出声底座：只要能"放一首 / 暂停 / 继续 / 停"，剩下的播放器自己管。"""

    def load(self, path: str) -> float:
        """载入并返回时长（秒，0 表示不知道）。"""

    def play(self) -> None: ...
    def pause(self) -> None: ...
    def resume(self) -> None: ...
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

    def is_busy(self) -> bool:
        return self._playing and (self.duration <= 0 or self.position() < self.duration)

    def position(self) -> float:
        if not self._playing:
            return self._offset
        return self._offset + (time.time() - self._started)

    def set_volume(self, volume: float) -> None:
        self.volume = max(0.0, min(1.0, float(volume)))


class PygameBackend:
    """真出声：pygame.mixer 里申请一条**专用 channel**，和宿主语音互不干扰。"""

    def __init__(self, channel_index: int = 31) -> None:
        import pygame

        self._pygame = pygame
        if pygame.mixer.get_init() is None:
            pygame.mixer.init()
        pygame.mixer.set_num_channels(max(32, pygame.mixer.get_num_channels()))
        self._channel = pygame.mixer.Channel(channel_index)
        self._sound = None
        self._duration = 0.0
        self._volume = 0.9
        self._started = 0.0
        self._paused_at = 0.0
        self._paused = False

    def load(self, path: str) -> float:
        self.stop()
        self._sound = self._pygame.mixer.Sound(str(path))
        self._duration = float(self._sound.get_length() or 0.0)
        self._sound.set_volume(self._volume)
        return self._duration

    def play(self) -> None:
        if self._sound is None:
            return
        self._paused = False
        self._channel.play(self._sound)
        self._started = time.time()

    def pause(self) -> None:
        if self._channel.get_busy():
            self._paused_at = self.position()
            self._paused = True
            self._channel.pause()

    def resume(self) -> None:
        if self._sound is None:
            return
        self._paused = False
        self._channel.unpause()
        self._started = time.time() - self._paused_at

    def stop(self) -> None:
        self._paused = False
        self._channel.stop()
        self._started = 0.0
        self._paused_at = 0.0

    def is_busy(self) -> bool:
        return bool(self._channel.get_busy())

    def position(self) -> float:
        if self._paused:
            return max(0.0, self._paused_at)
        if self._started <= 0:
            return 0.0
        return max(0.0, time.time() - self._started)

    def set_volume(self, volume: float) -> None:
        self._volume = max(0.0, min(1.0, float(volume)))
        if self._sound is not None:
            self._sound.set_volume(self._volume)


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

    # ── 列表 / 播放 ───────────────────────────────────────────────────
    def enqueue(self, path: str, title: str = "", *, lyrics_path: str = "", singer: str = "") -> Track:
        """加一首；如果当前空闲，立刻开始放。"""
        track = Track(path=str(path), title=str(title or Path(path).name),
                      duration=audio_seconds(path), lyrics_path=str(lyrics_path or ""),
                      singer=str(singer or ""))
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
        with self._lock:
            self._tracks = [Track(path=str(path), title=str(title or Path(path).name),
                                  duration=audio_seconds(path), lyrics_path=str(lyrics_path or ""),
                                  singer=str(singer or ""))]
            self._current = None
            self._state = STATE_IDLE
        self._kick()
        self._notify()
        return self._tracks[0]

    def skip(self) -> bool:
        """切歌：停掉当前、放下一首（没有下一首就停）。"""
        with self._lock:
            if not self._tracks:
                return False
            index = self._index_locked()
            if index + 1 >= len(self._tracks):
                self._stop_locked(STATE_DONE)
                return True
            self._current = self._tracks[index + 1]
            self._state = STATE_IDLE
        self._safe_stop()
        self._kick()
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
        with self._lock:
            if self._state != STATE_PLAYING:
                return False
            self._state = STATE_PAUSED
        self._backend.pause()
        self._notify()
        return True

    def resume(self) -> bool:
        with self._lock:
            if self._state != STATE_PAUSED:
                return False
            self._state = STATE_PLAYING
        self._backend.resume()
        self._notify()
        return True

    def toggle(self) -> bool:
        """播放/暂停开关。"""
        return self.resume() if self._state == STATE_PAUSED else self.pause()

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
            return len(self._tracks)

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
        with self._lock:
            state = self._state
            current = self._current
            tracks = list(self._tracks)

        if state == STATE_IDLE:
            if tracks:
                target = current or tracks[0]
                self._start(target)
        elif state == STATE_PLAYING and current is not None:
            finished = False
            if current.duration > 0 and self._backend.position() >= current.duration:
                finished = True
            elif not self._backend.is_busy():
                finished = True
            if finished:
                self._advance(current)

        with self._lock:
            tick_state = self._state
            tick_current = self._current
        self._emit_tick(tick_state, tick_current, float(self._backend.position()))

    def _emit_tick(self, state: str, current: "Track | None", position: float) -> None:
        callback = self._on_tick
        if callback is None:
            return
        try:
            callback(state, current, position)
        except Exception:  # noqa: BLE001
            logger.debug("nanami_cover: 播放 tick 回调失败", exc_info=True)

    def _start(self, track: "Track") -> None:
        with self._lock:
            self._current = track
            self._state = STATE_PLAYING
        try:
            duration = self._backend.load(track.path) or track.duration
            if duration:
                track.duration = duration
            self._backend.set_volume(self._volume)
            self._backend.play()
        except Exception:  # noqa: BLE001
            logger.exception("nanami_cover: 播放《%s》失败，跳过", track.title)
            with self._lock:
                self._state = STATE_IDLE
                self._current = None
            self._notify()
            return
        logger.info("nanami_cover: 播放《%s》（%.0fs）", track.title, track.duration)
        self._notify()

    def _advance(self, finished: "Track") -> None:
        with self._lock:
            if self._current is not finished:
                return
            index = self._index_locked()
            if index + 1 < len(self._tracks):
                self._current = self._tracks[index + 1]
                self._state = STATE_IDLE
            else:
                self._current = None
                self._state = STATE_DONE
        self._safe_stop()
        self._notify()
        logger.info("nanami_cover: 放完《%s》", finished.title)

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
