"""点歌队列：按顺序做，并把「现在排到谁、做到哪一步」写成一份可被前端页面读取的快照。

为什么要有队列：UVR + RVC 一首歌就要几分钟，用户顺手点两三首是很正常的。
之前是"忙就拒绝"，体验上像是她把话咽回去了；改成排队，并且把队伍显示出来。

状态流转：

    queued ──→ running ──→ done
       │           └─────→ failed
       └─────→ cancelled

快照落在 `web/queue.json`（前端 iframe 页直接 `fetch('./queue.json')` 轮询）。
写文件用"临时文件 + 替换"，避免前端读到写了一半的 JSON。
"""

from __future__ import annotations

import logging
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

from .cache_manager import file_lock, read_json, write_json

logger = logging.getLogger(__name__)

STATE_QUEUED = "queued"
STATE_RUNNING = "running"
STATE_DONE = "done"
STATE_FAILED = "failed"
STATE_CANCELLED = "cancelled"

# 日志关键词 → 阶段（用于把子进程的输出翻译成"她做到哪一步了"）
_STAGE_HINTS: tuple[tuple[str, str], ...] = (
    ("SVC：", "SVC 换声"),
    ("准备参考音色", "准备参考音色"),
    ("Seed-VC", "SVC 换声"),
    ("参考音色", "准备参考音色"),
    ("净化音高", "SVC 换声"),
    ("响度匹配", "混音"),
    ("和声分离", "分离人声/伴奏"),
    ("正在找音源", "取音源"),
    ("搜索「", "取音源"),
    ("B站：", "取音源"),
    ("测速 ", "取音源"),
    ("复用上次下载", "取音源"),
    ("音频流已下载", "取音源"),
    ("源音频：", "取音源"),
    ("本地文件", "取音源"),
    # audio-separator 与 TensorRT 两条通道的日志都要命中，避免界面一直停在「准备 / 取音源」。
    ("两段分离", "分离人声/伴奏"),
    ("三轨分离", "分离人声/伴奏"),
    ("人声分离", "分离人声/伴奏"),
    ("分离人声/伴奏", "分离人声/伴奏"),
    ("分离产物", "分离人声/伴奏"),
    ("uvr_runner", "分离人声/伴奏"),
    ("人声：", "分离人声/伴奏"),
    ("去混响", "去混响"),
    ("deecho", "去混响"),
    ("已去混响", "去混响"),
    ("仍在推理", "推理中"),
    ("显存预检", "推理中"),
    ("换声模型", "换声"),
    ("混音", "混音"),
)


@dataclass
class QueueItem:
    id: str
    title: str
    source: str
    state: str = STATE_QUEUED
    stage: str = "排队中"
    progress: float = 0.0
    message: str = ""
    output: str = ""
    queued_at: float = field(default_factory=time.time)
    started_at: float = 0.0
    finished_at: float = 0.0
    engine: str = ""
    voice_label: str = ""

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


class CoverQueue:
    """串行执行 + 快照导出。

    `runner` 只要求有 `start(query, on_done=..., on_log=..., source=..., ...) -> (ok, note)`。
    """

    def __init__(
        self,
        *,
        snapshot_path: Path | None = None,
        playback_path: Path | None = None,
        max_keep: int = 20,
    ) -> None:
        self._lock = threading.Lock()
        self._items: list[QueueItem] = []
        self._snapshot_path = Path(snapshot_path) if snapshot_path else None
        self._playback_path = playback_path
        self._max_keep = max(3, int(max_keep))
        self._worker: threading.Thread | None = None
        self._running_id = ""
        self._extra: dict[str, Any] = {}

    # ── 对外 ────────────────────────────────────────────────────────────
    def submit(self, *, title: str, source: str, run: Callable[[str], tuple[bool, str]],
               engine: str = "", voice_label: str = "") -> QueueItem:
        """入队。`run(item_id) -> (ok, note)` 在轮到它时被执行。"""
        item = QueueItem(id=uuid.uuid4().hex[:8], title=str(title or "").strip(), source=str(source or ""),
                         engine=engine, voice_label=voice_label)
        item.run = run  # type: ignore[attr-defined]
        with self._lock:
            self._items.append(item)
            position = len([one for one in self._items if one.state == STATE_QUEUED])
            self._trim_locked()
            self._write_snapshot_locked()
        logger.info("nanami_cover: 队列+1 《%s》（第 %d 位）", item.title, position)
        self._ensure_worker()
        return item

    def refresh_snapshot(self, *, extra: dict[str, Any] | None = None) -> None:
        """外部状态（比如播放队列）变了，就地刷新快照。"""
        with self._lock:
            if extra is not None:
                self._extra = dict(extra)
            self._write_snapshot_locked(playback_only=extra is not None and self._playback_path is not None)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return self._snapshot_locked()

    def pending_count(self) -> int:
        with self._lock:
            return len([one for one in self._items if one.state in (STATE_QUEUED, STATE_RUNNING)])

    def item_snapshot(self, item: QueueItem) -> dict[str, Any]:
        with self._lock:
            if self._find_locked(item.id) is not item:
                raise KeyError(item.id)
            return item.as_dict()

    def cancel(self, item_id: str) -> bool:
        """只取消**还在排队**的；正在跑的那首要么等它结束，要么直接丢成品。"""
        with self._lock:
            for item in self._items:
                if item.id == item_id and item.state == STATE_QUEUED:
                    item.state = STATE_CANCELLED
                    item.stage = "已取消"
                    item.finished_at = time.time()
                    self._write_snapshot_locked()
                    return True
        return False

    def record_replay(self, *, title: str, source: str, output: str, note: str = "缓存命中",
                      engine: str = "", voice_label: str = "") -> QueueItem:
        """记一条"直接放出来"的记录（不做流水线），让它也出现在页面的最近列表里。"""
        item = QueueItem(id=uuid.uuid4().hex[:8], title=str(title or "").strip(), source=str(source or ""),
                         engine=engine, voice_label=voice_label)
        item.state = STATE_DONE
        item.stage = note
        item.progress = 1.0
        item.message = note
        item.output = str(output or "")
        item.started_at = item.queued_at
        item.finished_at = time.time()
        with self._lock:
            self._items.append(item)
            self._trim_locked()
            self._write_snapshot_locked()
        return item

    def update(self, item_id: str, **fields: Any) -> None:
        with self._lock:
            item = self._find_locked(item_id)
            if item is None:
                return
            for key, value in fields.items():
                if hasattr(item, key):
                    setattr(item, key, value)
            self._write_snapshot_locked()

    def note_log(self, item_id: str, text: str) -> None:
        """把子进程的一行日志翻译成阶段/进度。"""
        body = str(text or "").strip()
        if not body:
            return
        stage = ""
        for hint, name in _STAGE_HINTS:
            if hint in body:
                stage = name
                break
        with self._lock:
            item = self._find_locked(item_id)
            if item is None:
                return
            changed = False
            if stage and item.stage != stage:
                item.stage = stage
                changed = True
            item.message = body[:200]
            progress = _progress_of(item.stage)
            if progress > item.progress:
                item.progress = progress
                changed = True
            if changed or item.stage == "SVC 换声":
                self._write_snapshot_locked()

    # ── 内部 ────────────────────────────────────────────────────────────
    def _ensure_worker(self) -> None:
        with self._lock:
            if self._worker is not None and self._worker.is_alive():
                return
            self._worker = threading.Thread(target=self._loop, name="nanami-cover-queue", daemon=True)
            self._worker.start()

    def _loop(self) -> None:
        while True:
            with self._lock:
                item = next((one for one in self._items if one.state == STATE_QUEUED), None)
                if item is None:
                    self._worker = None
                    return
                item.state = STATE_RUNNING
                item.stage = "准备"
                item.started_at = time.time()
                self._running_id = item.id
                self._write_snapshot_locked()
                run = getattr(item, "run", None)
            ok, note = False, "任务函数丢失"
            try:
                if run is not None:
                    ok, note = run(item.id)
            except Exception as exc:  # noqa: BLE001
                ok, note = False, f"{type(exc).__name__}: {exc}"
            with self._lock:
                item.state = STATE_DONE if ok else STATE_FAILED
                item.stage = "完成" if ok else "失败"
                item.progress = 1.0 if ok else item.progress
                item.finished_at = time.time()
                item.message = str(note or "")[:200]
                self._running_id = ""
                self._trim_locked()
                self._write_snapshot_locked()
            logger.info("nanami_cover: 队列《%s》%s %s", item.title, item.state, note)

    def _find_locked(self, item_id: str) -> QueueItem | None:
        return next((one for one in self._items if one.id == item_id), None)

    def _trim_locked(self) -> None:
        finished = [one for one in self._items if one.state in (STATE_DONE, STATE_FAILED, STATE_CANCELLED)]
        overflow = len(finished) - self._max_keep
        if overflow <= 0:
            return
        drop = {one.id for one in sorted(finished, key=lambda one: one.finished_at)[:overflow]}
        self._items = [one for one in self._items if one.id not in drop]

    def _snapshot_locked(self) -> dict[str, Any]:
        running = next((one for one in self._items if one.state == STATE_RUNNING), None)
        queued = [one for one in self._items if one.state == STATE_QUEUED]
        return {
            "updated_at": time.time(),
            "running": running.as_dict() if running else None,
            "queued": [one.as_dict() for one in queued],
            "recent": [one.as_dict() for one in self._items if one.state != STATE_QUEUED and one is not running][-10:],
            "pending": len(queued) + (1 if running else 0),
            **self._extra,
            **({"playback": read_json(self._playback_path)} if self._playback_path else {}),
        }

    def _write_snapshot_locked(self, *, playback_only: bool = False) -> None:
        if self._snapshot_path is None:
            return
        try:
            if self._playback_path is None:
                write_json(self._snapshot_path, self._snapshot_locked())
                return
            with file_lock(self._playback_path.with_name("queue.lock")):
                payload = read_json(self._snapshot_path) if playback_only else {}
                if payload:
                    # The bridge may own the synthesis queue while chat owns playback.
                    payload.update(updated_at=time.time(), playback=read_json(self._playback_path))
                else:
                    payload = self._snapshot_locked()
                write_json(self._snapshot_path, payload)
        except OSError:
            logger.warning("nanami_cover: 写队列快照失败 %s", self._snapshot_path)


def _progress_of(stage: str) -> float:
    return {
        "排队中": 0.0,
        "准备": 0.05,
        "取音源": 0.2,
        "分离人声/伴奏": 0.45,
        "去混响": 0.6,
        "准备参考音色": 0.68,
        "SVC 换声": 0.80,
        "推理中": 0.35,
        "换声": 0.8,
        "混音": 0.95,
        "完成": 1.0,
    }.get(stage, 0.0)
