"""供同进程插件使用的翻唱接口。"""
from __future__ import annotations

from weakref import WeakValueDictionary

from .cover import match_character_name
from .queue import STATE_DONE

_active = None


def get_client() -> CoverClient:
    """在宿主加载完插件后调用，保留返回的客户端以查询自己的任务。"""
    return CoverClient(_active)


def _text(value: str) -> str:
    if not isinstance(value, str) or not value.isprintable():
        raise ValueError("请提供单行文本")
    value = value.strip()
    if not value or value.startswith("-") or any(c in value for c in "/\\:"):
        raise ValueError("仅支持搜索词和角色名")
    return value


class CoverClient:
    def __init__(self, plugin):
        self._plugin = plugin
        self._items = WeakValueDictionary()
        self._check()

    def _check(self):
        if _active is None or self._plugin is not _active or not _active._store.get().enabled:
            raise RuntimeError("翻唱插件未启用或已重新加载")

    def submit_cover(self, query: str, singer: str = "", *, source: str = "",
                     deliver: bool = False) -> str:
        self._check()
        plugin = self._plugin
        source = source or plugin._store.get().source
        if source not in ("bilibili", "youtube"):
            raise ValueError("请选择 bilibili 或 youtube 音源")
        if singer:
            singer = _text(singer)
            singer = match_character_name(singer, plugin._runtime_character_records()) or singer
        items = []
        ok, note = plugin._submit(_text(query), source, singer=singer, explicit_singer=bool(singer),
                                  deliver=deliver, on_item=items.append)
        if not ok:
            raise RuntimeError(note)
        item = items[0]
        self._items[item.id] = item
        return item.id

    def _snapshot(self, task_id: str) -> dict:
        self._check()
        return self._plugin._queue.item_snapshot(self._items[task_id])

    def get_status(self, task_id: str) -> dict:
        item = self._snapshot(task_id)
        return {key: item[key] for key in ("state", "stage", "progress")}

    def cancel_cover(self, task_id: str) -> bool:
        self._snapshot(task_id)
        return self._plugin._queue.cancel(task_id)

    def _songs(self):
        self._check()
        result = self._plugin._list_music_cache()
        if "scan" not in result:
            raise RuntimeError("无法读取翻唱缓存")
        return {"cache:" + song["id"]: song for song in result["scan"]["songs"]}

    def list_covers(self) -> list[dict]:
        return [{"id": key, "title": song["title"], "singer": song["singer"]}
                for key, song in self._songs().items()]

    def get_result(self, result_id: str) -> tuple[str, bytes]:
        """返回格式和成品音频，不接受文件路径。"""
        from .plugin import _work_dir, cache_manager

        if result_id.startswith("cache:"):
            path = self._songs()[result_id]["final_path"]
        else:
            item = self._snapshot(result_id)
            if item["state"] != STATE_DONE:
                raise RuntimeError("翻唱尚未成功完成")
            path = item["output"]
        with self._plugin._cache_lock():
            audio = cache_manager.cached_final(_work_dir(), path)
            return audio.suffix[1:].lower(), audio.read_bytes()
