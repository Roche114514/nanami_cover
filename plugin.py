"""七海千秋 · 唱歌：在对话里点歌，她在后台做完，再把成品当"语音"推回聊天。

它做的事情很少——这是刻意的：

    before_chat  看用户这句是不是"唱一首X" → 是就起任务，并往提示词里塞一句"你已经答应了"
    LLM tool     sing_cover(query)        → 她在对话里自己决定唱（模型支持工具调用时）
    后台         子进程跑 live/music_cover_pipeline（UVR + RVC + 混音）
    完成         emit 一条 PresentationMessage，audio_path = 成品 wav

流水线本身一行没改（那是原作者的活）；这里只补"对话入口"和"把声音递回聊天"。
"""

from __future__ import annotations

import json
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
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable

from sdk.plugin import PluginBase

from .cover import (
    CoverJob, CoverRunner, CoverSettings, SettingsStore,
    character_aliases, match_character_name, parse_sing_request, resolve_alias_overrides, sing_query_of,
)
from .cover import _SVC_KEYS, _conversion_engine, _looks_like_path, wants_original_pitch
from .cache import CoverCache
from . import cache_manager, downloads, svc, svc_setup, trt_setup
from .lyrics import (
    CALIBRATION_VERSION,
    HostLyricAdapter,
    LyricDisplayController,
    calibrate_offset,
    fetch_lyrics,
    load_lyrics,
    save_lyrics,
    sidecar_lyrics_path,
)
from .player import Player, PygameBackend, audio_seconds
from . import client
from .queue import CoverQueue, QueueItem, STATE_QUEUED
from .sep_runner import validate_overlap

try:  # 规范 12：插件日志走 SDK 门面
    from sdk.logging import get_logger as _sdk_get_logger

    logger = _sdk_get_logger(__name__, plugin_id="community.nanami.cover")
except Exception:  # noqa: BLE001  # 子进程/独立运行时没有 sdk
    logger = logging.getLogger(__name__)

PLUGIN_ID = "community.nanami.cover"
PLUGIN_DESCRIPTION = (
    "在对话里点歌：她说一句「好，我去找谱子」，后台跑人声分离、Seed-VC 或 RVC 换声及混音，"
    "做完把成品当她的语音推回聊天。重活交给能跑 torch 的那个解释器，插件本身不带依赖。"
)

class NanamiCoverPlugin(PluginBase):
    plugin_id = PLUGIN_ID
    plugin_version = "0.9.7"
    plugin_name = "七海千秋 · 唱歌"

    def __init__(self) -> None:
        self._store: SettingsStore | None = None
        self._runner: CoverRunner | None = None
        self._queue: CoverQueue | None = None
        self._cache: CoverCache | None = None
        self._active = False
        # 播放是一条独立队列：一首放完（或被切）才出队，下一首才接上
        self._player: "Player | None" = None
        self._play_lock: threading.Lock = threading.Lock()
        self._snapshot_lock = threading.Lock()
        self._playback_stop = threading.Event()
        self._ticker_started = False
        self._consumer_lock_handle: Any = None
        self._consumer_lock_guard = threading.Lock()
        self._titles: dict[str, str] = {}
        self._play_until: float = 0.0
        self._started_turn: str = ""
        self._last_title: str = ""
        self._last_request_key: tuple[str, str] = ("", "")
        self._last_submit_at: float = 0.0
        self._handled_message: str = ""
        self._session_characters: tuple[str, ...] = ()
        self._lyrics: LyricDisplayController = LyricDisplayController(HostLyricAdapter())

    @property
    def plugin_description(self) -> str:
        return PLUGIN_DESCRIPTION

    @property
    def plugin_author(self) -> str:
        return "Roche114514"

    # ── 生命周期 ────────────────────────────────────────────────────────
    def initialize(self, register, plugin_root: Path, host) -> None:
        code_dir = Path(__file__).resolve().parent
        downloads.set_snapshot_path(code_dir / "web" / "downloads.json")
        state_root = _state_root(host, code_dir)
        self._store = SettingsStore(_settings_path(code_dir, state_root))
        self._state_root = state_root
        settings = self._store.get()
        if not settings.enabled:
            logger.info("nanami_cover: settings.enabled=false，不接线")
            return
        self._runner = CoverRunner(lambda: self._store.get())
        self._queue = CoverQueue(snapshot_path=code_dir / "web" / "queue.json",
                                 playback_path=_control_dir(state_root) / "playback.json")
        self._cache = CoverCache(state_root / "cache.json", max_entries=60)

        _write_runtime_hint(code_dir)
        register.register_init_chat_hook(self._on_init_chat, label="nanami_cover", weight=0.3, critical=False)
        register.register_before_chat_hook(self._on_before_chat)
        register.register_llm_tool(self._register_tools)
        self._register_page(register, code_dir)
        self._register_settings(register)
        client._active = self
        logger.info("nanami_cover: 接线完成（character=%s, source=%s）", settings.character_name, settings.source)

    def _on_init_chat(self, context) -> None:
        _cleanup_stale_runners()
        names = tuple(
            str(n).strip()
            for n in (getattr(context, "character_names", None) or ())
            if str(n).strip()
        )
        if names:
            self._session_characters = names
        try:
            self._ensure_player().stop()   # 上一次会话的声音清掉
        except Exception:  # noqa: BLE001
            logger.debug("nanami_cover: 清理旧播放失败", exc_info=True)
        self._lyrics.reset()
        self._start_playback_ticker()
        self._apply_player_settings()
        self._write_snapshot_safe()
        self._started_turn = ""
        settings = self._store.get() if self._store else None
        if settings is None or self._runner is None:
            return
        ok, detail = self._runner.check_deps()
        if ok:
            logger.info("nanami_cover: 依赖自检通过")
            if os.environ.get("NANAMI_COVER_PREWARM", "1").strip().lower() not in ("0", "false", "no", "off"):
                threading.Thread(target=self._runner.prewarm, name="nanami-cover-prewarm", daemon=True).start()
        else:
            logger.warning("nanami_cover: 依赖自检没过，点歌会失败：%s", detail)

    def shutdown(self) -> None:
        """宿主退出时收掉常驻的重活进程（不然它会带着 1~3 GB 显存留在那儿）。

        正常退出时 worker 自己也会因为 stdin 关掉而退出；这里只是提前一点，
        顺便停播放器。
        """
        if client._active is self:
            client._active = None
        self._playback_stop.set()
        self._release_consumer_lock()
        try:
            if self._runner is not None:
                self._runner.stop()
        except Exception:  # noqa: BLE001
            logger.debug("nanami_cover: 停常驻进程失败", exc_info=True)
        try:
            if getattr(self, "_player", None) is not None:
                self._player.stop()
        except Exception:  # noqa: BLE001
            logger.debug("nanami_cover: 停播放器失败", exc_info=True)
        try:
            self._lyrics.reset()
        except Exception:  # noqa: BLE001
            logger.debug("nanami_cover: 清理歌词状态失败", exc_info=True)

    # ── 对话入口 ①：从用户那句话里认出来 ───────────────────────────────
    def _on_before_chat(self, context: Any) -> None:
        settings = self._store.get() if self._store else None
        if settings is None or self._runner is None or not settings.enabled:
            return
        if _skip_requested(context.messages):
            if self._skip_song():
                _append_system(context.messages,
                               "（他把这一首切了。你只需要一句话带过去——就说好、或者问他要听哪首，别解释播放机制。）")
            return

        if getattr(self, "_player", None) is not None and self._player.pending() > 0:
            self._lyrics.notify_user_chat(settings.lyrics_chat_cooldown)

        roster = self._runtime_character_records()
        title, matched_singer, fingerprint = _pick_song(context.messages, roster)
        if not title:
            return
        if fingerprint and fingerprint == self._handled_message:
            return            # 同一条消息只处理一次（before_chat 可能被调多次）
        self._handled_message = fingerprint
        explicit_singer = bool(matched_singer)
        singer = matched_singer or self._default_singer(settings)
        request_key = (title, singer)
        # 同一角色点同一首歌还在队列里就不重复排（避免一句话被拆成两次触发）
        if request_key == self._last_request_key and self._queue is not None and self._queue.pending_count() > 0:
            return
        # 防抖 20 秒：按 (歌名, 歌手) 区分，允许紧接着点同一首歌给不同角色唱
        if request_key == self._last_request_key and time.time() - self._last_submit_at < 20.0:
            return
        source = "local" if _looks_like_path(title) else settings.source
        if wants_original_pitch(str(context.messages[-1].get("content") or "")) or wants_original_pitch(title):
            accepted, note = self._submit(title, source, pitch_mode="off",
                                          singer=singer, explicit_singer=explicit_singer)
        else:
            accepted, note = self._submit(title, source, singer=singer, explicit_singer=explicit_singer)
        self._started_turn = title
        self._last_title = title
        self._last_request_key = (title, singer)
        self._last_submit_at = time.time()
        if accepted:
            logger.info("nanami_cover: %s (singer=%s)", note, singer)
            if len(self._session_characters) > 1 or explicit_singer:
                prompt_note = (
                    f"（他点了一首歌让{singer}唱：《{title}》。由{singer}用一句话应下来——"
                    "别承诺要多长时间，也别说做不到。真正做好还要一会儿。）"
                )
            else:
                prompt_note = (
                    f"（他点了一首歌：《{title}》。你已经答应下来了——这一轮只用一句话应下来，"
                    "别承诺要多长时间，也别说做不到。真正做好还要一会儿。）"
                )
            _append_system(context.messages, prompt_note)
        else:
            logger.warning("nanami_cover: 没进队列：%s", note)

    # ── 对话入口 ②：让模型自己决定唱 ───────────────────────────────────
    def _register_tools(self, tool_manager) -> None:
        settings = self._store.get() if self._store else None
        if settings is None or self._runner is None:
            return

        def sing_cover(
            query: str,
            singer: str = "",
            source: str = "",
            pick_index: int = 0,
            skip_rvc: bool = False,
        ) -> str:
            """点一首歌让指定角色（或当前角色）翻唱。会立刻返回，几分钟后成品会自己出现在聊天里。

            Args:
                query: 歌名、BV 号或音频直链。
                singer: 指定演唱的角色名（多人对话时可填）；留空用当前对话角色。
                source: 音源，local / bilibili / youtube；留空用插件设置。
                pick_index: 搜索结果里选第几个（0 起）。
                skip_rvc: 传 true 表示这次只想试听、跳过换声；不传就跟插件设置里的开关走。
            """
            raw_singer = str(singer or "").strip()
            roster = self._runtime_character_records()
            if raw_singer:
                resolved = match_character_name(raw_singer, roster) or raw_singer
                explicit = True
            else:
                resolved = self._default_singer(settings)
                explicit = False
            accepted, note = self._submit(
                str(query or ""),
                source or settings.source,
                pick_index=int(pick_index or 0),
                skip_rvc=True if skip_rvc else None,
                singer=resolved,
                explicit_singer=explicit,
            )
            return _json({"accepted": accepted, "note": note, "singer": resolved})

        def skip_song() -> str:
            """切歌：立刻停掉正在放的那首，接着放队列里的下一首。"""
            return _json({"skipped": self._skip_song()})

        tool_manager.register_function(
            sing_cover, name="sing_cover", description="点一首歌让她翻唱（后台跑，完成后成品会出现在聊天里）",
            group="character", risk="low",
        )
        tool_manager.register_function(
            skip_song, name="skip_song", description="切歌：停掉正在播放的翻唱，播放队列里的下一首",
            group="character", risk="low",
        )

    # ── 统一入口：入队（顺带把排队情况告诉她/用户）──────────────────────
    def _runtime_character_records(self) -> list[dict[str, Any]]:
        """收集宿主配置、当前会话与舞台上的角色信息及无歧义别名表。"""
        records_by_name: dict[str, dict[str, Any]] = {}
        stage_names: set[str] = set()
        rt = None
        try:
            from application.runtime.context import try_get_app_runtime

            rt = try_get_app_runtime()
        except Exception:  # noqa: BLE001
            rt = None

        if rt is not None:
            ui = getattr(rt, "ui_update_manager", None)
            sink = getattr(ui, "_sink", None) if ui else None
            if sink is not None and hasattr(sink, "snapshot"):
                try:
                    snap = sink.snapshot() or {}
                    for sp in snap.get("sprites") or ():
                        if isinstance(sp, dict):
                            cname = str(sp.get("characterName") or sp.get("label") or "").strip()
                            if cname:
                                stage_names.add(cname)
                    active_speaker = str(snap.get("characterName") or "").strip()
                    if active_speaker:
                        stage_names.add(active_speaker)
                except Exception:  # noqa: BLE001
                    pass

            cfg_root = getattr(rt, "config", None)
            cfg_obj = getattr(cfg_root, "config", cfg_root) if cfg_root else None
            for ch in (getattr(cfg_obj, "characters", None) or ()):
                name = str(getattr(ch, "name", "") or "").strip()
                if not name:
                    continue
                prefix = str(getattr(ch, "sprite_prefix", "") or "").strip()
                ref_audio = str(getattr(ch, "refer_audio_path", "") or "").strip()
                voice_paths: list[str] = []
                if ref_audio:
                    voice_paths.append(ref_audio)
                for sp in (getattr(ch, "sprites", None) or ()):
                    vp = sp.get("voice_path") if isinstance(sp, dict) else getattr(sp, "voice_path", "")
                    if str(vp or "").strip():
                        voice_paths.append(str(vp).strip())
                records_by_name[name] = {
                    "name": name,
                    "prefix": prefix,
                    "voice_paths": voice_paths,
                    "in_session": (name in self._session_characters) or (name in stage_names),
                    "raw_aliases": character_aliases(name, extra_aliases=[prefix] if prefix else ()),
                }

        for cname in (*self._session_characters, *stage_names):
            if cname and cname not in records_by_name:
                records_by_name[cname] = {
                    "name": cname,
                    "prefix": "",
                    "voice_paths": [],
                    "in_session": True,
                    "raw_aliases": character_aliases(cname),
                }

        alias_owners: dict[str, set[str]] = {}
        for rec in records_by_name.values():
            for alias in rec["raw_aliases"]:
                alias_owners.setdefault(alias.casefold(), set()).add(rec["name"])

        settings = self._store.get() if self._store else CoverSettings()
        canonical_names = {name.casefold(): name for name in records_by_name}
        overrides: dict[str, tuple[str, str]] = {}
        for alias, target in resolve_alias_overrides(settings.singer_aliases):
            target_key = target.casefold()
            name = target if target in records_by_name else canonical_names.get(target_key)
            if name is None:
                owners = alias_owners.get(target_key, set()) | {
                    rec["name"] for rec in records_by_name.values() if rec["prefix"].casefold() == target_key
                }
                if len(owners) > 1:
                    continue
                name = next(iter(owners), target)
            if name not in records_by_name:
                records_by_name[name] = {
                    "name": name,
                    "prefix": "",
                    "voice_paths": [],
                    "in_session": False,
                    "raw_aliases": [name],
                }
                canonical_names[name.casefold()] = name
            overrides[alias.casefold()] = (alias, name)

        out: list[dict[str, Any]] = []
        for rec in records_by_name.values():
            name = rec["name"]
            unique_aliases = [
                a for a in rec["raw_aliases"]
                if a.casefold() not in overrides
                and (a.casefold() == name.casefold() or len(alias_owners.get(a.casefold(), ())) == 1)
            ]
            unique_aliases.extend(alias for alias, owner in overrides.values() if owner == name)
            out.append({**rec, "aliases": unique_aliases})
        return out

    def _default_singer(self, settings: CoverSettings) -> str:
        """推断当前轮次默认唱歌角色：单人对话用该角色，多人对话看当前舞台/主说话人，否则回退设置。"""
        if len(self._session_characters) == 1:
            return self._session_characters[0]
        try:
            from application.runtime.context import try_get_app_runtime

            rt = try_get_app_runtime()
            ui = getattr(rt, "ui_update_manager", None) if rt else None
            sink = getattr(ui, "_sink", None) if ui else None
            snap = sink.snapshot() if (sink is not None and hasattr(sink, "snapshot")) else {}
        except Exception:  # noqa: BLE001
            snap = {}

        if isinstance(snap, dict):
            speaker = str(snap.get("characterName") or "").strip()
            if speaker and (not self._session_characters or speaker in self._session_characters):
                return speaker
            for sp in reversed(snap.get("sprites") or ()):
                if isinstance(sp, dict):
                    cname = str(sp.get("characterName") or sp.get("label") or "").strip()
                    if cname and (not self._session_characters or cname in self._session_characters):
                        return cname

        if self._session_characters:
            return self._session_characters[0]
        return settings.character_name

    def _resolve_singer_ref(
        self,
        singer: str,
        explicit_singer: bool,
        raw_ref: str,
        root: Path,
    ) -> tuple[str, str]:
        """按演唱角色解析 SVC 参考干声路径与展示标签。"""
        if raw_ref and not explicit_singer:
            ref_path = svc.resolve_ref_audio(raw_ref, root, character_name=singer)
            ref = svc.display_path(ref_path, root) if ref_path else ""
            label = svc.ref_display_label(raw_ref, root, character_name=singer)
            return ref, label

        catalog = svc.reference_catalog(root)
        records = {rec["name"]: rec for rec in self._runtime_character_records()}
        rec = records.get(singer) or {}
        selectors: list[str] = []
        for cand in (singer, rec.get("prefix", "")):
            if cand and cand not in selectors:
                selectors.append(cand)
        for vp in rec.get("voice_paths") or ():
            parent = Path(vp).parent.name
            if parent and parent not in selectors:
                selectors.append(parent)

        for sel in selectors:
            found = svc.resolve_character_ref(sel, root, catalog=catalog)
            if found and found.get("path"):
                return svc.display_path(found["path"], root), singer

        for vp in rec.get("voice_paths") or ():
            cand_path = svc.rooted_path(vp, root)
            if cand_path.is_file() and _audio_seconds(str(cand_path)) >= 1.0:
                return svc.display_path(cand_path, root), singer

        ref_path = svc.resolve_ref_audio(raw_ref, root, character_name=singer, catalog=catalog)
        ref = svc.display_path(ref_path, root) if ref_path else ""
        label = singer or svc.ref_display_label(raw_ref, root, character_name=singer)
        return ref, label

    def _submit(
        self,
        title: str,
        source: str,
        *,
        pick_index: int = 0,
        skip_rvc: bool | None = None,
        pitch_mode: str = "",
        conversion_engine: str = "",
        svc_ref_audio: str | None = None,
        bypass_cache: bool = False,
        singer: str = "",
        explicit_singer: bool = False,
        deliver: bool = True,
        on_item: Callable[[QueueItem], None] | None = None,
    ) -> tuple[bool, str]:
        settings = self._store.get() if self._store else None
        if settings is None or self._queue is None or self._runner is None:
            return False, "插件还没接好"
        title = str(title or "").strip()
        if not title:
            return False, "没说唱哪首"

        effective_singer = str(singer or "").strip() or self._default_singer(settings)
        effective_skip_rvc = settings.skip_rvc if skip_rvc is None else skip_rvc
        engine = _conversion_engine(conversion_engine, settings.conversion_engine)
        root = _installed_root(settings)
        raw_ref = settings.svc_ref_audio if svc_ref_audio is None else svc_ref_audio
        ref = raw_ref
        if engine == "svc" and not effective_skip_rvc:
            ref, voice_label = self._resolve_singer_ref(effective_singer, explicit_singer, raw_ref, root)
        elif effective_skip_rvc:
            voice_label = ""
        else:
            voice_label = Path(settings.rvc_model).stem
        settings = replace(
            settings,
            character_name=effective_singer,
            conversion_engine=engine,
            svc_ref_audio=ref,
            skip_rvc=effective_skip_rvc,
        )
        profile = _profile(settings, source, effective_skip_rvc, pitch_mode)
        keys = CoverCache.keys_for(title, source)
        if settings.cache and not bypass_cache and self._cache is not None:
            hit = self._cache.lookup(keys, profile)
            if hit is None and settings.output_format == "wav":
                hit = self._cache.lookup(keys, profile.removesuffix("|output_format=wav"))
            if hit:
                output = str(hit.get("output") or "")
                logger.info("nanami_cover: 缓存命中《%s》→ %s (singer=%s)", title, output, effective_singer)
                item = self._queue.record_replay(title=title, source=source, output=output,
                                                 engine=engine, voice_label=voice_label)
                if on_item:
                    on_item(item)
                if not deliver:
                    return True, "缓存命中"
                display = str(hit.get("title") or title)
                self._deliver(CoverJob(query=title, source=source, pick_index=0,
                                       skip_rvc=effective_skip_rvc,
                                       final=output, job_dir=str(Path(output).parent),
                                       lyrics_path=str(hit.get("lyrics_path") or ""),
                                       singer=effective_singer,
                                       title_hint=display))
                return True, f"《{title}》唱过，直接放给你听"

        def generate(item_id: str) -> tuple[bool, str]:
            self._queue.update(item_id, stage="准备")
            outcome: dict[str, object] = {}
            completed = threading.Event()

            def on_done(job: CoverJob) -> None:
                # 交付前把 B 站原标题补上：日志里已经抓到过，晚一步就只剩 BV 号可显示
                if not job.title_hint:
                    job.title_hint = self._titles.get(item_id, "")
                job.singer = job.singer or effective_singer
                outcome["job"] = job
                try:
                    if deliver:
                        self._deliver(job)
                finally:
                    completed.set()

            started, note = self._runner.start(
                title,
                on_done=on_done,
                work_dir=str(_work_dir()),
                pitch_mode=pitch_mode,
                source=source,
                pick_index=pick_index,
                skip_rvc=skip_rvc,
                conversion_engine=engine,
                svc_ref_audio=ref,
                bypass_cache=bypass_cache,
                settings_snapshot=settings,
                on_log=lambda text: self._track(item_id, text),
            )
            if not started:
                return False, note
            completed.wait(settings.timeout + 10)
            job = outcome.get("job")
            if isinstance(job, CoverJob) and not job.title_hint:
                job.title_hint = self._titles.pop(item_id, "")
            if isinstance(job, CoverJob) and job.final:
                self._queue.update(item_id, output=job.final)
                if settings.cache and self._cache is not None:
                    extra = []
                    bvid = _bvid_in(job.job_dir or job.final)
                    if bvid:
                        extra.append(f"bvid:{bvid.upper()}")
                    self._cache.store(
                        [*keys, *extra], profile, job.final, title=job.title_hint or title,
                        source=source, lyrics_path=job.lyrics_path, singer=effective_singer,
                    )
                return True, f"成品：{job.final}"
            error = getattr(job, "error", "") or "没出成品"
            return False, str(error)[:180]

        def run(item_id: str) -> tuple[bool, str]:
            marker = self._job_marker(item_id)
            guard = marker.with_suffix(".lock")
            try:
                with cache_manager.file_lock(guard):
                    cache_manager.write_json(marker, {})
                    try:
                        return generate(item_id)
                    finally:
                        marker.unlink(missing_ok=True)
                        with self._play_lock:
                            self._titles.pop(item_id, None)
            finally:
                guard.unlink(missing_ok=True)

        item = self._queue.submit(title=title, source=source, run=run, engine=engine, voice_label=voice_label)
        if on_item:
            on_item(item)
        position = self._queue.snapshot().get("pending") or 1
        if position > 1:
            return True, f"《{title}》已排队（前面还有 {int(position) - 1} 首）"
        return True, f"《{title}》开始做了"

    def _register_page(self, register, code_dir: Path) -> None:
        """在程序里挂一个「点歌台」页面（iframe），显示队列与进度。"""
        from sdk.types import FrontendPageContribution

        entry = code_dir / "web" / "index.html"
        if not entry.is_file():
            logger.warning("nanami_cover: 找不到 %s，跳过页面注册", entry)
            return
        # 聊天工具条上的「切歌」按钮：点击会回到后端 action（比页面更直接）
        try:
            from sdk.types import FrontendChatUIContribution

            register.register_frontend_chat_ui(
                FrontendChatUIContribution(
                    contribution_id="cover_skip",
                    slot="chat-toolbar",
                    title="切歌",
                    description="停掉正在放的翻唱，接着放队列里的下一首",
                    icon="play",
                    variant="ghost",
                    presentation="button",
                    action=lambda: {"skipped": self._skip_song()},
                    action_label="切歌",
                )
            )
            logger.info("nanami_cover: 已加「切歌」按钮")
        except Exception:  # noqa: BLE001
            logger.exception("nanami_cover: 注册切歌按钮失败（不影响播放）")

        register.register_frontend_page(
            FrontendPageContribution(
                page_id="cover_queue",
                title="点歌台",
                entry=str(entry),
                kind="tools",
                description="正在做的歌、排队中的歌、最近做完的成品路径。",
                order=60.0,
            )
        )
        logger.info("nanami_cover: 已注册「点歌台」页面")

        register.register_frontend_page(
            FrontendPageContribution(
                page_id="cover_cache",
                title="音乐缓存",
                entry=str(code_dir / "web" / "cache.html"),
                kind="tools",
                description="浏览和播放已合成的翻唱歌曲，查看占用体积并清理工程中间文件或历史缓存。",
                order=60.5,
            )
        )

        # 「唱歌设置」也是自己写的 HTML：宿主那套 schema 页面把保存/动作按钮全塞进
        # 底部一条固定栏里，改不动。用自己的页面才能做到"保存固定在右上角、
        # 下载/刷新放进「处理步骤」卡片内"。
        settings_entry = code_dir / "web" / "settings.html"
        if settings_entry.is_file():
            register.register_frontend_page(
                FrontendPageContribution(
                    page_id="cover_settings",
                    title="唱歌设置",
                    entry=str(settings_entry),
                    kind="settings",
                    # description 留空：页头那段话移到了 iframe 里（顶栏副标题），
                    # 否则宿主的说明段会把"保存"挤到圈外去
                    description="",
                    order=61.0,
                )
            )
            logger.info("nanami_cover: 已注册「唱歌设置」页面（自带 HTML）")
        else:
            logger.warning("nanami_cover: 找不到 %s，设置页退回宿主渲染", settings_entry)

    # ── 插件设置页：自带 HTML（宿主只负责 iframe），schema 仍然是字段的唯一来源 ──
    def _register_settings(self, register) -> None:
        from sdk.types import FrontendConfigAction, FrontendConfigContribution

        try:
            schema = self._settings_schema()
        except Exception:  # noqa: BLE001
            logger.exception("nanami_cover: 设置页 schema 构建失败，跳过注册")
            return
        self._schema_ref = schema
        register.register_frontend_config_page(
            FrontendConfigContribution(
                page_id="cover_settings",
                title="唱歌设置",
                # description 必须留空：宿主会把配置页的 description 补给同 id 的前端页面，
                # 那一段会把 iframe 往下推，保存按钮就落不到右上角了。
                # 说明文案在 web/settings.html 的顶栏里。
                description="",
                order=61.0,
                schema=schema,
                load_values=self._settings_values,
                save_values=self._settings_save,
                actions=[
                    FrontendConfigAction(
                        id="download_model",
                        label="下载选中的模型",
                        description="把下拉里标着 ⬇ 的模型下到本地；下完点「刷新模型状态」",
                        variant="primary",
                        order=10.0,
                        run=self._download_selected_model,
                    ),
                    FrontendConfigAction(
                        id="refresh_models",
                        label="刷新模型状态",
                        description="重新扫一遍模型目录和下载进度（不用重启，也不用刷新页面）",
                        variant="ghost",
                        order=11.0,
                        run=self._refresh_model_status,
                    ),
                    FrontendConfigAction(id="cancel_download", label="取消下载", order=10.1,
                                         run=self._cancel_download),
                    FrontendConfigAction(id="clear_downloads", label="清除下载记录", order=10.2,
                                         run=self._clear_downloads),
                    FrontendConfigAction(id="probe_svc", label="检查 Seed-VC", order=12.0,
                                         run=self._probe_svc),
                    FrontendConfigAction(id="svc_setup_status", label="检查一键配置状态", order=12.1,
                                         run=self._svc_setup_status),
                    FrontendConfigAction(id="trt_status", label="检查 TensorRT 状态", order=12.3,
                                         run=self._trt_status),
                    FrontendConfigAction(id="setup_trt", label="一键配置 TensorRT", order=12.4,
                                         run=self._setup_trt),
                    FrontendConfigAction(id="disable_trt", label="停用 TensorRT", order=12.5,
                                         run=self._disable_trt),
                    FrontendConfigAction(id="enable_trt", label="启用 TensorRT", order=12.6,
                                         run=self._enable_trt),
                    FrontendConfigAction(id="setup_svc_env", label="一键配置 SVC 环境", variant="primary", order=12.2,
                                         run=self._setup_svc_env),
                    FrontendConfigAction(id="build_svc_ref", label="一键合成参考干声", order=13.0,
                                         run=self._build_svc_ref),
                    FrontendConfigAction(id="submit_cover", label="点歌", order=14.0,
                                         run=self._submit_cover),
                    FrontendConfigAction(id="cancel_cover", label="取消排队", order=15.0,
                                         run=self._cancel_cover),
                    FrontendConfigAction(id="skip_cover", label="切歌", order=16.0,
                                         run=self._skip_cover),
                    FrontendConfigAction(id="toggle_pause_cover", label="暂停 / 继续", run=self._toggle_pause_cover),
                    FrontendConfigAction(id="seek_cover", label="跳转播放位置", run=self._seek_cover),
                    FrontendConfigAction(id="list_music_cache", label="读取音乐缓存", run=self._list_music_cache),
                    FrontendConfigAction(id="play_cached_cover", label="播放缓存歌曲", run=self._play_cached_cover),
                    FrontendConfigAction(id="prune_cached_project", label="清理工程文件", run=self._prune_cached_project),
                    FrontendConfigAction(id="delete_cached_song", label="删除缓存歌曲", run=self._delete_cached_song),
                    FrontendConfigAction(id="clear_stem_cache", label="清空干声缓存", run=self._clear_stem_cache),
                ],
            )
        )
        logger.info("nanami_cover: 已注册「唱歌设置」页面")

    def _settings_schema(self, cfg=None, *, root=None, catalog=None, ref=None) -> list[dict[str, Any]]:
        cfg = cfg if cfg is not None else (self._store.get() if self._store else CoverSettings())
        root = root if root is not None else _installed_root(cfg)
        catalog = catalog if catalog is not None else svc.reference_catalog(root)
        ref = ref if ref is not None else _reference_value(cfg, root, catalog=catalog)
        model_dirs = self._model_dirs()
        progress = downloads.progress_map()
        pth = _model_choices(root, cfg.rvc_model if cfg else "", ".pth")
        idx = _model_choices(root, cfg.rvc_index if cfg else "", ".index")
        current = cfg
        svc_visible = {"rvc": True, "conversion_engine": "svc"}
        rvc_visible = {"rvc": True, "conversion_engine": "rvc"}
        return [
            {
                # 没有字段的"状态卡"：宿主把 group.description 当普通正文渲染，
                # 而它每次读页面都会重建（_settings_values → _refresh_schema），
                # 所以点一下「刷新模型状态」这里就是最新的 ⬇/✓/百分比。
                "id": "models",
                "title": "模型状态",
                "description": self._model_status_text(cfg=cfg, root=root, model_dirs=model_dirs, catalog=catalog),
                "fields": [],
            },
            {
                "id": "engine",
                "title": "换声引擎与音色",
                "fields": [
                    {"key": "rvc", "label": "启用换声", "type": "checkbox", "defaultValue": current.rvc},
                    {"key": "conversion_engine", "label": "换声引擎", "type": "select",
                     "defaultValue": current.conversion_engine, "visibleWhen": {"rvc": True},
                     "options": [
                         {"value": "svc", "label": "Seed-VC（参考干声）"},
                         {"value": "rvc", "label": "RVC（训练模型）"},
                     ]},
                    {"key": "svc_ref_audio", "label": "参考音色", "type": "select",
                     "defaultValue": ref, "visibleWhen": svc_visible, "span": "full",
                     "options": [{"value": "", "label": "自动选择"},
                                 *svc.list_ref_audio_choices(root, ref, catalog=catalog)]},
                    {"key": "svc_ref_preset_dir", "label": "参考干声来源", "type": "select",
                     "defaultValue": "", "visibleWhen": svc_visible, "span": "full",
                     "options": [{"value": "", "label": "选择角色语音目录"},
                                 *svc.list_ref_source_dirs(root, catalog=catalog)]},
                    {"key": "svc_steps", "label": "扩散步数", "type": "integer",
                     "defaultValue": current.svc_steps, "min": 10, "max": 50, "step": 1,
                     "visibleWhen": svc_visible},
                    {"key": "svc_cfg_rate", "label": "引导强度", "type": "number",
                     "defaultValue": current.svc_cfg_rate, "min": 0.0, "max": 1.5, "step": 0.05,
                     "visibleWhen": svc_visible},
                    {"key": "svc_f0_clean", "label": "净化音高", "type": "checkbox",
                     "defaultValue": current.svc_f0_clean, "visibleWhen": svc_visible},
                    {"key": "rvc_model", "label": "模型（.pth）", "type": "select",
                     "defaultValue": current.rvc_model, "options": pth, "visibleWhen": rvc_visible},
                    {"key": "rvc_index", "label": "特征索引（.index）", "type": "select",
                     "defaultValue": current.rvc_index, "options": idx, "visibleWhen": rvc_visible},
                    {"key": "rvc_index_rate", "label": "音色贴合度", "type": "number",
                     "defaultValue": current.rvc_index_rate, "min": 0.0, "max": 1.0, "step": 0.05,
                     "description": "0.3 更贴原唱腔、更清楚；0.75 更像她本人录音但更糊。",
                     "visibleWhen": rvc_visible},
                ],
            },
            {
                "id": "stage",
                "title": "纯净干音与分离",
                "description": "每一道都可以单独关掉；关掉就不调用那个模型。",
                "fields": [
                    {"key": "uvr", "label": "人声分离（UVR）", "type": "checkbox",
                     "defaultValue": current.uvr,
                     "description": "关掉就整首当人声处理，成品没有伴奏。"},
                    {"key": "harmony_mode", "label": "和声处理", "type": "select",
                     "description": "三轨分离可拆出原曲伴唱（可选保留原声混入成品，或丢弃）；老链路会把和声一起进换声",
                     "defaultValue": cfg.harmony_mode or "keep",
                     "options": [
                         {"value": "keep", "label": "三轨分离（保留原曲和声不换声，推荐）"},
                         {"value": "triple", "label": "三轨分离（丢弃伴唱）"},
                         {"value": "off", "label": "老链路（两轨，和声进换声）"},
                     ],
                     "span": "full"},
                    {"key": "karaoke_model", "label": "和声分离模型", "type": "select",
                     "defaultValue": current.karaoke_model,
                     "options": _runner_module().karaoke_model_choices(
                         root, current.karaoke_model, model_dirs=model_dirs, progress=progress),
                     "span": "full"},
                    {"key": "separator_model", "label": "分离模型", "type": "select",
                     "description": "质量和速度见标签",
                     "defaultValue": cfg.separator_model or "",
                     "options": _separator_options(root, cfg.separator_model, model_dirs, progress),
                     "span": "full"},
                    {"key": "sep_overlap", "label": "分离速度档位", "type": "select",
                     "defaultValue": str(cfg.sep_overlap),
                     "options": [
                         {"value": "2", "label": "快速（overlap=2，推荐，快约 3 倍）"},
                         {"value": "4", "label": "均衡（overlap=4）"},
                         {"value": "8", "label": "精细（overlap=8，最慢）"},
                     ]},
                    {"key": "deecho", "label": "去混响", "type": "checkbox",
                     "defaultValue": current.deecho},
                    {"key": "dereverb_model", "label": "去混响模型", "type": "select",
                     "description": "质量和速度见标签",
                     "defaultValue": cfg.dereverb_model or "",
                     "options": _dereverb_options(root, cfg.dereverb_model, model_dirs, progress),
                     "span": "full"},
                ],
            },
            {
                "id": "voice",
                "title": "音高与混音",
                "fields": [
                    {"key": "pitch_mode", "label": "音高", "type": "select",
                     "defaultValue": current.pitch_mode,
                     "options": [
                         {"value": "auto", "label": "auto：按源人声自动移调"},
                         {"value": "off", "label": "off：不移调，完全照原曲"},
                     ]},
                    {"key": "pitch_target_hz", "label": "舒适区中心（Hz）", "type": "number",
                     "defaultValue": current.pitch_target_hz, "min": 100, "max": 500, "step": 5,
                     "description": "280 只移 2 到 3 个半音，保留原来的亮度。",
                     "visibleWhen": {"pitch_mode": "auto"}},
                    {"key": "pitch_max_down", "label": "偏高最多降", "type": "integer",
                     "defaultValue": cfg.pitch_max_down, "min": 0, "max": 12, "step": 1,
                     "description": "半音，0＝不动"},
                    {"key": "pitch_max_up", "label": "偏低最多升", "type": "integer",
                     "defaultValue": cfg.pitch_max_up, "min": 0, "max": 12, "step": 1,
                     "description": "半音"},
                    {"key": "svc_mix_mode", "label": "混音方式", "type": "select",
                     "defaultValue": current.svc_mix_mode,
                     "options": [
                         {"value": "auto_loudness", "label": "自动响度匹配"},
                         {"value": "fixed_gain", "label": "固定人声增益"},
                     ]},
                    {"key": "vocal_gain", "label": "人声音量", "type": "number",
                     "defaultValue": current.vocal_gain, "min": 0.2, "max": 3.0, "step": 0.1,
                     "description": "1.0 为自动匹配的基准。可在 0.6 到 1.6 之间微调。"},
                ],
            },
            {
                "id": "source",
                "title": "音源",
                "fields": [
                    {"key": "source", "label": "默认来源", "type": "select",
                     "defaultValue": current.source,
                     "options": [
                         {"value": "bilibili", "label": "B 站"},
                         {"value": "youtube", "label": "YouTube"},
                         {"value": "local", "label": "本地文件 / 直链"},
                     ]},
                    {"key": "pick_index", "label": "搜索结果选第几个", "type": "integer",
                     "defaultValue": current.pick_index, "min": 0, "max": 7, "step": 1},
                ],
            },
            {
                "id": "delivery",
                "title": "交付与播放",
                "fields": [
                    {"key": "artifact_retention", "label": "工程保留", "type": "select",
                     "defaultValue": current.artifact_retention,
                     "options": [{"value": "final_only", "label": "仅保留成品（默认）"},
                                 {"value": "full_project", "label": "保留完整工程文件"}]},
                    {"key": "output_format", "label": "成品格式", "type": "select",
                     "defaultValue": current.output_format,
                     "options": [{"value": "wav", "label": "WAV（默认）"}, {"value": "flac", "label": "FLAC"},
                                 {"value": "mp3", "label": "MP3（320 kbps）"}]},
                    {"key": "deliver_audio", "label": "做完推回聊天", "type": "checkbox",
                     "defaultValue": current.deliver_audio,
                     "description": "当成她的语音发出来，不是只给个文件路径。"},
                    {"key": "lyrics_enabled", "label": "实时显示歌词", "type": "checkbox",
                     "defaultValue": current.lyrics_enabled,
                     "description": "放歌时在对话框极简两行实时显示歌词；聊天时自动让位到立绘气泡。"},
                    {"key": "player_volume", "label": "播放音量", "type": "number",
                     "defaultValue": cfg.player_volume, "min": 0, "max": 1, "step": 0.05,
                     "description": "内置播放器，0–1"},
                    {"key": "player_autoplay", "label": "做完自动播放", "type": "checkbox",
                     "defaultValue": cfg.player_autoplay,
                     "description": "关掉只排进列表"},
                    {"key": "cache", "label": "复用做过的歌", "type": "checkbox",
                     "defaultValue": current.cache,
                     "description": "模型或贴合度变了会自动失效重做。"},
                    {"key": "timeout", "label": "单首上限（秒）", "type": "number",
                     "defaultValue": current.timeout, "min": 60, "max": 7200, "step": 60},
                ],
            },
            {
                "id": "runtime",
                "title": "运行环境",
                "description": "换机器才需要动这里。留空 app_root 就自动探测。",
                "fields": [
                    {"key": "character_name", "label": "角色名", "type": "text",
                     "defaultValue": current.character_name},
                    {"key": "singer_aliases", "label": "角色别名映射", "type": "text", "span": "full",
                     "defaultValue": current.singer_aliases,
                     "description": "点歌时用别名指定歌手。支持「别名=正式角色名」或「正式角色名: 别名1, 别名2」，多条用分号隔开。",
                     "placeholder": "希耶尔=谜之代行者C.I.E.L; 公主=爱尔奎特·布伦史塔德"},
                    {"key": "app_root", "label": "流水线安装目录", "type": "text",
                     "defaultValue": current.app_root, "span": "full",
                     "placeholder": "里面要有 live/music_cover_pipeline.py"},
                    {"key": "runner_python", "label": "跑流水线的解释器", "type": "text",
                     "defaultValue": current.runner_python, "span": "full",
                     "placeholder": "留空 = <app_root>/runtime/python"},
                    {"key": "svc_python", "label": "Seed-VC 解释器", "type": "text",
                     "defaultValue": current.svc_python, "span": "full", "placeholder": "留空自动探测"},
                    {"key": "svc_repo", "label": "Seed-VC 仓库目录", "type": "text",
                     "defaultValue": current.svc_repo, "span": "full", "placeholder": "留空自动探测"},
                    {"key": "svc_cache_dir", "label": "Seed-VC 缓存目录", "type": "text",
                     "defaultValue": current.svc_cache_dir, "span": "full", "placeholder": "留空自动探测 F 盘缓存"},
                ],
            },
        ]

    def _refresh_schema(self, cfg=None, *, root=None, catalog=None, ref=None) -> None:
        cached = getattr(self, "_schema_ref", None)
        if not cached:
            return
        try:
            fresh = self._settings_schema(cfg, root=root, catalog=catalog, ref=ref)
        except Exception:  # noqa: BLE001
            logger.exception("nanami_cover: 刷新设置页 schema 失败，沿用旧的")
            return
        if fresh and cached != fresh:
            cached[:] = fresh

    def _settings_values(self) -> dict[str, Any]:
        # 宿主读页面时先调 load_values，再读 schema，所以在这里原地刷新模型列表：
        # 新放进 data/models/rvc/ 的模型不用重载插件就能出现在下拉里。
        cfg = self._store.get() if self._store else CoverSettings()
        root = _installed_root(cfg)
        catalog = svc.reference_catalog(root)
        ref = _reference_value(cfg, root, catalog=catalog)
        self._refresh_schema(cfg, root=root, catalog=catalog, ref=ref)
        return {
            "character_name": cfg.character_name,
            "singer_aliases": cfg.singer_aliases,
            "app_root": cfg.app_root,
            "runner_python": cfg.runner_python,
            **{key: getattr(cfg, key) for key in _SVC_KEYS},
            "svc_ref_audio": ref,
            "svc_ref_preset_dir": "",
            "uvr": cfg.uvr,
            "rvc": cfg.rvc,
            "deecho": cfg.deecho,
            "rvc_model": cfg.rvc_model,
            "rvc_index": cfg.rvc_index,
            "rvc_index_rate": cfg.rvc_index_rate,
            "pitch_mode": cfg.pitch_mode,
            "pitch_max_down": cfg.pitch_max_down,
            "pitch_max_up": cfg.pitch_max_up,
            "pitch_target_hz": cfg.pitch_target_hz,
            "vocal_gain": cfg.vocal_gain,
            "source": cfg.source,
            "pick_index": cfg.pick_index,
            "deliver_audio": cfg.deliver_audio,
            "artifact_retention": cfg.artifact_retention,
            "output_format": cfg.output_format,
            "lyrics_enabled": cfg.lyrics_enabled,
            "cache": cfg.cache,
            "player_volume": cfg.player_volume,
            "player_autoplay": cfg.player_autoplay,
            "dereverb_model": cfg.dereverb_model,
            "separator_model": cfg.separator_model,
            "sep_overlap": str(cfg.sep_overlap),
            "harmony_mode": cfg.harmony_mode,
            "timeout": cfg.timeout,
        }

    def _settings_save(self, values: Any) -> None:
        if self._store is None or not isinstance(values, dict):
            return

        def _bool(key: str, default: bool) -> bool:
            return _as_bool(values.get(key, default))

        def _num(key: str, default: float, lo: float, hi: float) -> float:
            return svc.bounded_number(values.get(key), default, lo, hi)

        patch = {
            "character_name": str(values.get("character_name") or "").strip(),
            "singer_aliases": values.get("singer_aliases"),
            "app_root": str(values.get("app_root") or "").strip(),
            "runner_python": str(values.get("runner_python") or "").strip(),
            "skip_uvr": not _bool("uvr", True),
            "skip_rvc": not _bool("rvc", True),
            "skip_deecho": not _bool("deecho", True),
            "rvc_model": str(values.get("rvc_model") or "").strip(),
            "rvc_index": str(values.get("rvc_index") or "").strip(),
            "rvc_index_rate": round(_num("rvc_index_rate", 0.3, 0.0, 1.0), 3),
            "vocal_gain": round(_num("vocal_gain", 1.0, 0.2, 3.0), 2),
            "pitch_mode": str(values.get("pitch_mode") or "auto").strip().lower(),
            "pitch_max_down": int(_num("pitch_max_down", 2, 0, 12)),
            "pitch_max_up": int(_num("pitch_max_up", 5, 0, 12)),
            "pitch_target_hz": round(_num("pitch_target_hz", 280.0, 100.0, 500.0), 1),
            "source": str(values.get("source") or "bilibili").strip().lower(),
            "pick_index": int(_num("pick_index", 0, 0, 7)),
            "deliver_audio": _bool("deliver_audio", True),
            "artifact_retention": cache_manager.artifact_retention(values.get("artifact_retention")),
            "output_format": cache_manager.output_format(values.get("output_format")),
            "lyrics_enabled": _bool("lyrics_enabled", True),
            "cache": _bool("cache", True),
            "player_volume": _num_clamp(values.get("player_volume"), 0.9),
            "player_autoplay": _bool("player_autoplay", True),
            "dereverb_model": str(values.get("dereverb_model") or "").strip(),
            "separator_model": str(values.get("separator_model") or "").strip(),
            "sep_overlap": validate_overlap(values.get("sep_overlap")),
            "harmony_mode": str(values.get("harmony_mode") or "keep").strip().lower(),
            "conversion_engine": _conversion_engine(values.get("conversion_engine")),
            "svc_ref_audio": str(values.get("svc_ref_audio") or "").strip(),
            "svc_steps": int(_num("svc_steps", svc.DEFAULT_STEPS, 10, 50)),
            "svc_cfg_rate": round(_num("svc_cfg_rate", svc.DEFAULT_CFG_RATE, 0.0, 1.5), 3),
            "svc_f0_clean": _bool("svc_f0_clean", True),
            "svc_mix_mode": "fixed_gain" if values.get("svc_mix_mode") == "fixed_gain" else "auto_loudness",
            "karaoke_model": str(values.get("karaoke_model") or "").strip() or "duality_mix",
            "svc_python": str(values.get("svc_python") or "").strip(),
            "svc_repo": str(values.get("svc_repo") or "").strip(),
            "svc_cache_dir": str(values.get("svc_cache_dir") or "").strip(),
            "timeout": round(_num("timeout", 900.0, 60.0, 7200.0), 1),
        }
        source_keys = {"skip_uvr": "uvr", "skip_rvc": "rvc", "skip_deecho": "deecho"}
        submitted = {key: value for key, value in patch.items() if source_keys.get(key, key) in values}
        cfg = self._store.get()
        if (not cfg.svc_ref_audio and submitted.get("svc_ref_audio") == _reference_value(cfg, _installed_root(cfg))):
            submitted["svc_ref_audio"] = ""
        if submitted:
            self._store.save(submitted)
            env_fields = ("app_root", "runner_python", "svc_python", "svc_repo", "svc_cache_dir")
            if any(key in submitted and submitted[key] != getattr(cfg, key) for key in env_fields):
                svc.invalidate_probe_cache()
                svc_setup.invalidate_setup_cache()
                if "app_root" in submitted and submitted["app_root"] != cfg.app_root:
                    svc.invalidate_ref_cache()
        if self._runner is None:
            self._runner = CoverRunner(self._store.get)
        self._apply_player_settings()      # 音量改了立刻生效，不用重开会话
        logger.info("nanami_cover: 设置已更新")

    def _svc_probe_config(self, values: Any) -> CoverSettings:
        cfg = self._store.get() if self._store else CoverSettings()
        return replace(cfg, **{
            key: str(values.get(key) or "").strip()
            for key in ("app_root", "runner_python", "svc_python", "svc_repo", "svc_cache_dir", "svc_ref_audio")
            if isinstance(values, dict) and key in values
        })

    def _inspect_svc_setup(self, cfg: CoverSettings, *, root=None, force=False, catalog=None) -> dict[str, Any]:
        root = root if root is not None else _installed_root(cfg)
        return svc_setup.inspect_setup(
            cfg, root, self._model_dirs(), model_state_fn=_model_state, force=force, catalog=catalog,
        )

    def _probe_svc(self, values: Any = None) -> dict[str, Any]:
        cfg = self._svc_probe_config(values)
        root = _installed_root(cfg)
        catalog = svc.reference_catalog(root)
        force = isinstance(values, dict) and _as_bool(values.get("force", False))
        setup = self._inspect_svc_setup(cfg, root=root, force=force, catalog=catalog)
        result = setup["probe"]
        return {"kind": "success" if result["ready"] else "error", "message": result["detail"],
                "svc": result, "setup": setup, "trt": trt_setup.inspect_trt(cfg, root, force=force),
                "ref_sources": svc.list_ref_source_dirs(root, catalog=catalog)}

    def _svc_setup_status(self, values: Any = None) -> dict[str, Any]:
        result = self._probe_svc(values)
        setup = result["setup"]
        msg = "SVC 翻唱环境已全部就绪" if setup["overall_ready"] else (
            f"尚缺 {setup['missing_count']} 项，可点击一键配置" if setup["missing_count"] else setup["probe"]["detail"]
        )
        return {**result, "kind": "success" if setup["overall_ready"] else "info", "message": msg,
                "downloads": downloads.snapshot()}

    def _setup_svc_env(self, values: Any = None) -> dict[str, Any]:
        picked = values if isinstance(values, dict) else {}
        cfg = self._svc_probe_config(picked)
        root = _installed_root(cfg)
        target_dir = str(svc.rooted_path(cfg.model_dir or "data/models/uvr_models", root))
        scope = str(picked.get("scope") or "all").strip().lower()
        task_id = str(picked.get("task_id") or "").strip()

        def save_ref(rel_path: str) -> None:
            if self._store:
                self._store.save({"svc_ref_audio": rel_path})
            svc.invalidate_ref_cache()

        def on_runtime_ready() -> None:
            if self._runner is not None:
                self._runner.invalidate_cache()
            svc.invalidate_ref_cache()

        result = svc_setup.start_setup(
            cfg,
            root,
            [target_dir, *self._model_dirs()],
            model_state_fn=_model_state,
            start_sep_models_fn=lambda models: self._start_model_download(models, target_dir),
            save_ref=save_ref,
            on_runtime_ready=on_runtime_ready,
            scope=scope,
            task_id=task_id,
        )
        setup = self._inspect_svc_setup(self._store.get() if self._store else cfg)
        result["setup"] = setup
        result["svc"] = setup["probe"]
        result["trt"] = trt_setup.inspect_trt(cfg, root)
        return result

    def _trt_status(self, values: Any = None) -> dict[str, Any]:
        cfg = self._svc_probe_config(values)
        root = _installed_root(cfg)
        force = isinstance(values, dict) and _as_bool(values.get("force", False))
        if force:
            trt_setup.get_manifest(allow_remote=True, force=True)
        status = trt_setup.inspect_trt(cfg, root, force=force)
        return {"kind": "info", "message": status["detail"], "trt": status, "downloads": downloads.snapshot()}

    def _setup_trt(self, values: Any = None) -> dict[str, Any]:
        chosen = values if isinstance(values, dict) else {}
        cfg = self._svc_probe_config(chosen)
        root = _installed_root(cfg)
        result = trt_setup.start(cfg, root, _work_dir(), rebuild=_as_bool(chosen.get("rebuild", False)),
                                 experimental=_as_bool(chosen.get("experimental", False)))
        return {**result, "trt": trt_setup.inspect_trt(cfg, root)}

    def _disable_trt(self, values: Any = None) -> dict[str, Any]:
        cfg = self._svc_probe_config(values)
        root = _installed_root(cfg)
        return {**trt_setup.disable(root), "trt": trt_setup.inspect_trt(cfg, root)}

    def _enable_trt(self, values: Any = None) -> dict[str, Any]:
        cfg = self._svc_probe_config(values)
        root = _installed_root(cfg)
        return {**trt_setup.enable(root), "trt": trt_setup.inspect_trt(cfg, root)}

    def _build_svc_ref(self, values: Any = None) -> dict[str, Any]:
        values = values if isinstance(values, dict) else {}
        selected = str(values.get("ref_source") or values.get("svc_ref_preset_dir") or "").strip()
        root = _installed_root(self._svc_probe_config(values))
        try:
            if not selected:
                raise ValueError("请先选择参考干声来源")
            custom_name = str(values.get("ref_name") or "").strip() or None
            result = svc.build_reference_audio(
                svc.rooted_path(selected, root), root / svc.REF_ROOT, name=custom_name,
            )
            ref_path = svc.display_path(result["path"], root)
            if self._store and _as_bool(values.get("auto_select", True)):
                self._store.save({"svc_ref_audio": ref_path})
            duration = result["duration_s"]
            return {"kind": "success", "message": f"参考干声已生成（{duration:.1f} 秒）",
                    "ref_path": ref_path, "duration_s": duration}
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            return {"kind": "error", "message": f"合成参考干声失败：{exc}", "ref_path": "", "duration_s": 0.0}

    def _submit_cover(self, values: Any = None) -> dict[str, Any]:
        values = values if isinstance(values, dict) else {}
        cfg = self._store.get() if self._store else CoverSettings()
        query = str(values.get("query") or "").strip()
        source = str(values.get("source") or "").strip().lower()
        if source not in ("local", "bilibili", "youtube"):
            source = "local" if _looks_like_path(query) else cfg.source
        raw_singer = str(values.get("singer") or "").strip()
        roster = self._runtime_character_records()
        singer = (match_character_name(raw_singer, roster) or raw_singer) if raw_singer else self._default_singer(cfg)
        accepted, note = self._submit(
            query, source, pick_index=cfg.pick_index,
            conversion_engine=str(values.get("conversion_engine") or "").strip(),
            svc_ref_audio=str(values.get("svc_ref_audio") or "").strip() if "svc_ref_audio" in values else None,
            pitch_mode=str(values.get("pitch_mode") or "").strip().lower(),
            skip_rvc=_as_bool(values["skip_rvc"]) if values.get("skip_rvc") is not None else None,
            bypass_cache=_as_bool(values.get("bypass_cache", False)),
            singer=singer,
            explicit_singer=bool(raw_singer),
        )
        return {"kind": "success" if accepted else "error", "message": note, "accepted": accepted,
                "queue": self._queue.snapshot() if self._queue else {}}

    def _cancel_cover(self, values: Any = None) -> dict[str, Any]:
        item_id = str(values.get("item_id") or "") if isinstance(values, dict) else ""
        ok = self._queue.cancel(item_id) if self._queue else False
        return {"kind": "success" if ok else "info", "message": "已取消排队" if ok else "这首歌当前无法取消",
                "cancelled": ok, "queue": self._queue.snapshot() if self._queue else {}}

    def _skip_cover(self, _values: Any = None) -> dict[str, Any]:
        ok = self._skip_song()
        return {"kind": "success" if ok else "info", "message": "已切歌" if ok else "当前没有可切换的歌曲",
                "skipped": ok}

    def _toggle_pause_cover(self, _values: Any = None) -> dict[str, Any]:
        ok = self._dispatch_playback({"action": "toggle_pause"})
        return {"kind": "success" if ok else "error", "message": "播放状态已更新" if ok else "当前没有可暂停的歌曲"}

    def _seek_cover(self, values: Any = None) -> dict[str, Any]:
        values = values if isinstance(values, dict) else {}
        try:
            position = _seek_position(values.get("position"))
        except ValueError as exc:
            return {"kind": "error", "message": str(exc)}
        ok = self._dispatch_playback({"action": "seek", "position": position,
                                      "track_id": str(values.get("track_id") or "")})
        return {"kind": "success" if ok else "error", "message": "已跳转" if ok else "当前歌曲无法跳转"}

    def _cache_lock(self):
        return cache_manager.file_lock(_control_dir(self._state_root) / "cache-actions.lock")

    def _job_marker(self, item_id: str) -> Path:
        return _control_dir(self._state_root) / "jobs" / f"{item_id}.json"

    def _cache_activity(self) -> tuple[set[str], bool]:
        control = _control_dir(self._state_root)
        playback = cache_manager.read_json(control / "playback.json")
        if self._player is not None and (self._ticker_started or self._player.pending()):
            playback = self._player_snapshot()
        tracks = [playback.get("current"), *(playback.get("waiting") or [])]
        paths = {str(track["path"]) for track in tracks if isinstance(track, dict) and track.get("path")}
        for command_path in _command_paths(self._state_root):
            command = cache_manager.read_json(command_path)
            if command.get("action") == "play_file" and command.get("path"):
                paths.add(str(command["path"]))
        running = bool((self._queue and self._queue.snapshot().get("running"))
                       or (self._runner and self._runner.busy))
        for marker in (control / "jobs").glob("*.json"):
            try:
                with cache_manager.file_lock(marker.with_suffix(".lock"), timeout=0):
                    pass  # The owning process has already exited.
            except TimeoutError:
                running = True
                job_dir = cache_manager.read_json(marker).get("job_dir")
                if job_dir:
                    paths.add(str(job_dir))
        return paths, running

    def _run_cache_action(self, operation, values: Any = None) -> dict[str, Any]:
        values = values if isinstance(values, dict) else {}
        try:
            with self._cache_lock():
                active_dirs, running = self._cache_activity()
                return operation(_work_dir(), values, active_dirs, running)
        except (ValueError, OSError, RuntimeError) as exc:
            return {"kind": "error", "message": str(exc)}

    def _list_music_cache(self, values: Any = None) -> dict[str, Any]:
        return self._run_cache_action(lambda root, _values, active, running: {
            "scan": cache_manager.scan_music_cache(root, active), "is_job_running": running,
        }, values)

    def _play_cached_cover(self, values: Any = None) -> dict[str, Any]:
        def play(root, options, active, running):
            item_id = cache_manager.validate_item_id(options.get("item_id"))
            mode = options.get("mode", "enqueue")
            if mode not in ("now", "enqueue"):
                raise ValueError("无效的播放方式")
            song = next((song for song in cache_manager.scan_music_cache(root, active)["songs"]
                         if song["id"] == item_id), None)
            if song is None:
                raise ValueError("歌曲缓存已不存在，请刷新列表")
            ok = self._dispatch_playback({"action": "play_file", "mode": mode, "path": song["final_path"],
                                          "title": song["title"], "singer": song["singer"],
                                          "lyrics_path": song["lyrics_path"]})
            if not ok:
                raise ValueError("无法发送播放请求")
            message = "已推到点歌台" if mode == "now" else "已加入播放队列"
            return {"kind": "success", "message": message, "is_job_running": running}

        return self._run_cache_action(play, values)

    def _prune_cached_project(self, values: Any = None) -> dict[str, Any]:
        def prune(root, options, active, running):
            result = cache_manager.prune_project_files(
                root, options.get("item_id"), all=options.get("all") is True,
                item_ids=_item_ids(options), active_dirs=active,
            )
            return {**result, "kind": "success", "is_job_running": running, "message": "已清理工程文件"}

        return self._run_cache_action(prune, values)

    def _delete_cached_song(self, values: Any = None) -> dict[str, Any]:
        def delete(root, options, active, running):
            result = cache_manager.delete_songs(
                root, _item_ids(options) or [options.get("item_id")], cover_cache=self._cache, active_dirs=active,
            )
            return {**result, "kind": "success", "is_job_running": running, "message": "已删除歌曲缓存"}

        return self._run_cache_action(delete, values)

    def _clear_stem_cache(self, values: Any = None) -> dict[str, Any]:
        def clear(root, _options, active, running):
            if running:
                raise ValueError("歌曲正在合成，请在合成结束后清空干声缓存")
            if cache_manager.is_safe_directory(root):
                # Use the runner's lock so a new job cannot use the stems during cleanup.
                with _runner_module().HeavyLock(root / ".heavy.lock", timeout=0):
                    result = cache_manager.clear_stem_cache(root, active_dirs=active)
            else:
                result = cache_manager.clear_stem_cache(root, active_dirs=active)
            return {**result, "kind": "success", "is_job_running": False, "message": "已清空干声缓存"}

        return self._run_cache_action(clear, values)

    def _track(self, item_id: str, text: str) -> None:
        """吃日志：更新阶段，顺便把 B 站原标题抓下来（页面和台词都用它，比 BV 号好读）。"""
        if text.startswith("工作目录："):
            cache_manager.write_json(self._job_marker(item_id), {"job_dir": text.partition("：")[2]})
        if self._queue is not None:
            self._queue.note_log(item_id, text)
        found = _title_in(text)
        if found:
            with self._play_lock:
                self._titles[item_id] = found
            if self._queue is not None:
                self._queue.update(item_id, title=found)

    # ── 播放：交给内置播放器（player.py）─────────────────────────────────
    def _apply_player_settings(self) -> None:
        """把设置里的音量/自动播放同步给播放器（初始化、保存设置后都调一次）。"""
        try:
            settings = self._store.get() if self._store else None
            if settings is None:
                return
            if self._player is not None:
                self._player.set_volume(float(settings.player_volume))
        except Exception:  # noqa: BLE001
            logger.debug("nanami_cover: 同步播放器设置失败", exc_info=True)

    def _ensure_player(self) -> "Player":
        """拿播放器；没有就地建一个（初始化出岔子也能自愈）。"""
        if getattr(self, "_player", None) is None:
            self._player = _shared_player(self._write_snapshot_safe, on_tick=self._on_player_tick)
        else:
            self._player.set_on_tick(self._on_player_tick)
        return self._player

    def _write_snapshot_safe(self) -> None:
        """播放器状态变了就刷新 queue.json（点歌台页面读它）。"""
        try:
            if self._queue is not None and self._player is not None:
                with self._snapshot_lock:
                    playback = self._player_snapshot()
                    cache_manager.write_json(_control_dir(self._state_root) / "playback.json", playback)
                    self._queue.refresh_snapshot(extra={"playback": playback})
        except Exception:  # noqa: BLE001
            logger.debug("nanami_cover: 刷新播放快照失败", exc_info=True)

    def _player_snapshot(self) -> dict:
        """播放器状态 → 点歌台页面认识的样子。"""
        try:
            snap = self._ensure_player().snapshot()
        except Exception:  # noqa: BLE001
            logger.debug("nanami_cover: 读播放器状态失败", exc_info=True)
            return {"current": None, "waiting": [], "recent": []}
        current = snap.get("current")
        return {
            "current": {
                "id": current.get("id", ""),
                "path": current.get("path", ""),
                "title": current.get("title", ""),
                "duration": float(snap.get("duration") or 0.0),
                "started_at": float(current.get("added_at") or 0.0),
                "state": snap.get("state", ""),
                "position": float(snap.get("position") or 0.0),
                "singer": current.get("singer", ""),
                "lyric": self._lyrics.current_text() if snap.get("playing") else "",
                "updatedAt": float(time.time()),
            } if current else None,
            "waiting": [{"title": one.get("title", ""), "path": one.get("path", ""),
                         "duration": float(one.get("duration") or 0.0),
                         "queued_at": float(one.get("added_at") or 0.0)} for one in snap.get("waiting") or []],
            "recent": [],
        }

    def _start_playback_ticker(self) -> None:
        """Consume bridge commands in chat and periodically refresh playback progress."""
        if self._ticker_started:
            return
        self._acquire_consumer_lock()
        self._ticker_started = True

        def consume() -> None:
            while not self._playback_stop.is_set():
                try:
                    self._consume_playback_commands()
                except Exception:  # noqa: BLE001
                    logger.debug("nanami_cover: 处理播放指令失败", exc_info=True)
                self._playback_stop.wait(0.2)

        def tick() -> None:
            last = None
            while not self._playback_stop.is_set():
                try:
                    player = getattr(self, "_player", None)
                    if player is not None:
                        snap = player.snapshot()
                        settings = self._store.get() if self._store else None
                        if settings and settings.player_volume != snap["volume"]:
                            player.set_volume(settings.player_volume)
                        signature = (snap.get("index"), snap.get("state"), snap.get("position"))
                        if player.pending() > 0 and signature != last:
                            last = signature
                            self._write_snapshot_safe()
                except Exception:  # noqa: BLE001
                    logger.debug("nanami_cover: 刷新播放进度失败", exc_info=True)
                self._playback_stop.wait(1.0)

        threading.Thread(target=consume, name="nanami-cover-controls", daemon=True).start()
        threading.Thread(target=tick, name="nanami-cover-progress", daemon=True).start()

    # ── 模型：状态 / 下载 / 刷新（设置页那两颗按钮的后端）────────────────
    def _model_rows(self, values: Any = None, *, cfg=None, root=None, model_dirs=None) -> list[dict[str, Any]]:
        """分离、去混响两个模型现在各是什么状态。

        页面文案、按钮动作、日志都读这一份，省得三处各判一次、判出三个结论。
        `values` 是表单当前值（点按钮时宿主会把草稿传过来），没给就用已保存的设置。
        """
        cfg = cfg if cfg is not None else (self._store.get() if self._store else CoverSettings())
        picked = values if isinstance(values, dict) else {}
        dirs = model_dirs if model_dirs is not None else self._model_dirs()
        rows: list[dict[str, Any]] = []
        for label, key, fallback in (
            ("分离模型", "separator_model", getattr(cfg, "separator_model", "")),
            ("和声分离", "karaoke_model", cfg.karaoke_model),
            ("去混响模型", "dereverb_model", getattr(cfg, "dereverb_model", "")),
        ):
            # 表单里明确写了（哪怕是空串）就以表单为准——空串表示"这项不选"
            raw = picked[key] if key in picked else fallback
            name = str(raw or "").strip()
            row: dict[str, Any] = {"label": label, "key": key, "model": name, "state": "none"}
            if key == "karaoke_model" and not name.lower().endswith(".ckpt"):
                available = name in ("duality_mix", "duality_vocals") and _runner_module().duality_available(
                    root if root is not None else _installed_root(cfg),
                )
                row.update(builtin=True, state="ok" if available else "missing")
                rows.append(row)
                continue
            if name:
                row.update(_model_state(name, dirs))
                task = downloads.task(name)
                if task is not None and task.running:
                    row["state"] = "downloading"
                    row["task"] = task
                elif task is not None and task.status == "error":
                    # 下载失败比"文件不在"更值得说，原因带在 error 里
                    row["state"] = "failed"
                    row["task"] = task
            rows.append(row)
        return rows

    def _model_status_text(self, values: Any = None, *, cfg=None, root=None, model_dirs=None,
                           catalog=None, probe=None) -> str:
        """一行给人看的状态；重建页面时现算，所以永远是最新的。"""
        try:
            rows = self._model_rows(values, cfg=cfg, root=root, model_dirs=model_dirs)
        except Exception:  # noqa: BLE001
            logger.debug("nanami_cover: 读模型状态失败", exc_info=True)
            rows = []
        parts: list[str] = []
        if not rows:
            parts.append("模型状态读取失败")
        for row in rows:
            label = row["label"]
            if not row.get("model"):
                parts.append(f"{label}：没选")
                continue
            state = row.get("state")
            if row.get("builtin"):
                parts.append(f"{label}：Duality " + ("✓ 已就绪" if state == "ok" else "未就绪，使用完整人声"))
            elif state == "ok":
                size_text = _size_text(row.get("bytes"))
                parts.append(f"{label} ✓ 已就绪（{size_text}）")
            elif state == "downloading":
                task = row.get("task")
                parts.append(f"{label} ⬇ {downloads.describe(task) if task else '下载中'}")
            elif state == "failed":
                task = row.get("task")
                parts.append(f"{label} ✗ {downloads.describe(task) if task else '下载失败'}")
            elif state == "partial":
                parts.append(f"{label} ⬇ {row.get('detail') or '上次没下完'}")
            else:
                parts.append(f"{label} ⬇ 本地没有")
        shown = {row["model"] for row in rows if row.get("state") == "downloading"}
        parts.extend(f"{item.model} ⬇ {downloads.describe(item)}"
                     for item in downloads.tasks() if item.running and item.model not in shown)
        if probe is None:
            cfg = cfg if cfg is not None else self._svc_probe_config(values)
            root = root if root is not None else _installed_root(cfg)
            probe = svc.probe_svc_env(cfg, root, catalog=catalog)
        parts.append(f"SVC：{probe['detail']}")
        if probe["ref_ok"] and not probe["ready"]:
            parts.append(f"参考音色：{Path(probe['ref_path']).stem}（{probe['ref_duration_s']:.1f} 秒）")
        return " ｜ ".join(parts)

    def _refresh_model_status(self, values: Any = None) -> dict[str, Any]:
        """「刷新模型状态」：重扫目录 + 读下载进度。

        以前只有重开插件（= 重启应用）才能看到 ⬇ 变 ✓，这按钮就是把那件事
        挪到页面上：动作返回的页面本身也会重建，所以下拉里的记号一起刷新。
        """
        svc.invalidate_ref_cache()
        svc.invalidate_probe_cache()
        svc_setup.invalidate_setup_cache()
        result = self._probe_svc(values)
        return {
            **result,
            "kind": "info" if downloads.running_models() else "success",
            "message": self._model_status_text(values, probe=result["svc"]),
            "downloads": downloads.snapshot(),
        }

    def _download_selected_model(self, values: Any) -> dict[str, Any]:
        picked = values if isinstance(values, dict) else {}
        explicit = str(picked.get("model") or "").strip()
        if explicit == trt_setup.TASK_ID:
            return self._setup_trt(picked)
        if explicit and svc_setup.is_setup_task(explicit):
            return self._setup_svc_env({**picked, "task_id": explicit})
        if explicit and not downloads.safe_filename(explicit):
            return {"kind": "error", "message": f"请输入可下载的模型文件名：{explicit}",
                    "downloads": downloads.snapshot()}
        cfg = self._store.get() if self._store else CoverSettings()
        root = _installed_root(cfg)
        target_dir = str(svc.rooted_path(cfg.model_dir or "data/models/uvr_models", root))
        if explicit:
            state = _model_state(explicit, [target_dir, *self._model_dirs()])
            rows = [{"model": explicit, **state}]
        else:
            rows = self._model_rows(picked)

        wanted: list[str] = []
        busy: list[str] = []
        running = set(downloads.running_models())
        for row in rows:
            name = str(row.get("model") or "")
            if not name or row.get("builtin"):
                continue
            if not downloads.safe_filename(name):
                return {"kind": "error", "message": f"请输入可下载的模型文件名：{name}",
                        "downloads": downloads.snapshot()}
            if name in running or row.get("state") == "downloading":
                busy.append(name)
                continue
            if row.get("state") == "ok":
                continue
            if name not in wanted:
                wanted.append(name)

        started = self._start_model_download(wanted, target_dir) if wanted else []
        if started:
            return {"kind": "success", "message": f"已开始高速下载：{'、'.join(started)}",
                    "started": started, "downloads": downloads.snapshot()}
        busy = list(dict.fromkeys([*busy, *wanted]))
        message = "正在下载：" + "、".join(busy) if busy else "选中的模型本地都有了，不用下载。"
        return {"kind": "info", "message": message, "started": [], "downloads": downloads.snapshot()}

    def _cancel_download(self, values: Any) -> dict[str, Any]:
        picked = values if isinstance(values, dict) else {}
        model = str(picked.get("model") or "").strip()
        ok = downloads.cancel(model)
        return {"kind": "success" if ok else "info",
                "message": "已取消下载" if ok else "没有正在下载的匹配模型",
                "cancelled": ok, "downloads": downloads.snapshot()}

    def _clear_downloads(self, values: Any) -> dict[str, Any]:
        downloads.clear_finished()
        return {"kind": "success", "message": "已清除下载记录", "downloads": downloads.snapshot()}

    def _start_model_download(self, models: list[str], target_dir: str) -> list[str]:
        cfg = self._store.get() if self._store else CoverSettings()
        root = _installed_root(cfg)
        runner_cfg = replace(cfg, conversion_engine="svc", skip_uvr=False)
        candidates = self._runner.candidates(runner_cfg) if self._runner else []
        python, runner_root = candidates[0] if candidates else (Path(sys.executable), root)
        for candidate, candidate_root in candidates:
            if downloads.registry_paths(candidate, svc.python_environment(candidate, candidate_root)):
                python, runner_root = candidate, candidate_root
                break
        script = Path(__file__).resolve().parent / "sep_runner.py"
        env = svc.python_environment(python, runner_root)
        return downloads.start(
            models,
            target_dir,
            python=str(python),
            script=str(script),
            cwd=str(runner_root),
            timeout=3600.0,
            env=env,
            fallback_env=lambda: svc.cache_environment(svc.resolve_svc_cache(cfg.svc_cache_dir, root)),
        )

    def _model_dirs(self) -> list[str]:
        """模型实际会在哪些目录：设置里的 model_dir、流水线那套安装、本插件安装。

        流水线安装是**动态**的（`resolve_runner()` 挑一个依赖齐的），模型就在它下面，
        所以这里真的去问一遍，而不是按本插件目录猜（猜就是全标"需下载"）。
        """
        roots: list[str] = []
        settings = self._store.get() if self._store else None
        if settings is not None:
            raw = str(getattr(settings, "model_dir", "") or "").strip()
            if raw:
                roots.append(str(Path(raw).expanduser()))
        root = _installed_root(settings)
        is_isolated_svc = (settings is None or settings.conversion_engine == "svc") and not (
            settings and str(getattr(settings, "app_root", "") or "").strip()
        )
        if not is_isolated_svc:
            try:
                for _python, cand_root in self._runner.candidates() if self._runner else []:
                    roots.append(str(Path(cand_root) / "data" / "models" / "uvr_models"))
                    roots.append(str(Path(cand_root) / "data" / "models" / "uvr_deecho"))
            except Exception:  # noqa: BLE001
                logger.debug("nanami_cover: 探测流水线安装失败", exc_info=True)
            try:
                from plugins.nanami_cover.cover import _candidate_app_roots

                for cand_root in _candidate_app_roots():
                    if not (Path(cand_root) / "live" / "music_cover_pipeline.py").is_file():
                        continue        # 不像安装目录（比如回收站、别的项目），跳过
                    roots.append(str(Path(cand_root) / "data" / "models" / "uvr_models"))
                    roots.append(str(Path(cand_root) / "data" / "models" / "uvr_deecho"))
            except Exception:  # noqa: BLE001
                logger.debug("nanami_cover: 罗列候选安装失败", exc_info=True)
        roots.extend((
            str(root / "data/models/uvr_models"),
            str(root / "data/models/uvr_deecho"),
            str(root / "tmp/svc_test/cache/uvr_models"),
        ))
        seen: list[str] = []
        for item in roots:
            if item not in seen:
                seen.append(item)
        return seen

    def _skip_song(self) -> bool:
        return self._dispatch_playback({"action": "skip"})

    def _consumer_lock_path(self) -> Path:
        return _control_dir(self._state_root) / "player-consumer.lock"

    def _acquire_consumer_lock(self) -> bool:
        with self._consumer_lock_guard:
            if self._consumer_lock_handle is not None:
                return True
            path = self._consumer_lock_path()
            stream = None
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                stream = path.open("a+b")
                if os.name == "nt":
                    import msvcrt

                    stream.seek(0)
                    msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
                self._consumer_lock_handle = stream
                return True
            except OSError:
                if stream is not None:
                    try:
                        stream.close()
                    except OSError:
                        pass
                return False

    def _release_consumer_lock(self) -> None:
        with self._consumer_lock_guard:
            handle = self._consumer_lock_handle
            self._consumer_lock_handle = None
        if handle is not None:
            try:
                handle.close()
            except OSError:
                pass

    def _has_remote_consumer(self) -> bool:
        with self._consumer_lock_guard:
            if self._consumer_lock_handle is not None:
                return False
        try:
            with cache_manager.file_lock(self._consumer_lock_path(), timeout=0):
                return False
        except TimeoutError:
            return True
        except OSError:
            return False

    def _ensure_local_playback_owner(self) -> bool:
        if self._ticker_started or (self._player is not None and self._player.pending() > 0):
            return True
        if self._has_remote_consumer():
            return False
        if not self._acquire_consumer_lock():
            return False
        self._ensure_player()
        self._apply_player_settings()
        self._start_playback_ticker()
        return True

    def _dispatch_playback(self, command: dict) -> bool:
        if self._ticker_started or (self._player is not None and self._player.pending() > 0):
            return self._execute_playback_command(command)
        if command.get("action") == "play_file":
            if self._ensure_local_playback_owner():
                return self._execute_playback_command(command)
            return _request_playback(self._state_root, command)
        if self._has_remote_consumer():
            return _request_playback(self._state_root, command)
        return False

    def _consume_playback_commands(self) -> None:
        if not _control_dir(self._state_root).is_dir():
            return
        with self._cache_lock():
            if _consume_skip_request(self._state_root):
                self._execute_playback_command({"action": "skip"})
            for path in _command_paths(self._state_root):
                command = cache_manager.read_json(path)
                try:
                    path.unlink()
                    self._execute_playback_command(command)
                except (OSError, ValueError, RuntimeError):
                    logger.debug("nanami_cover: 播放指令执行失败", exc_info=True)

    def _execute_playback_command(self, command: dict) -> bool:
        action = command.get("action")
        if action == "play_file":
            mode = command.get("mode")
            if mode not in ("now", "enqueue"):
                raise ValueError("无效的播放方式")
            audio = cache_manager.cached_final(_work_dir(), str(command.get("path") or ""))
            sidecar = sidecar_lyrics_path(audio)
            query = str(command.get("query") or "")
            has_sidecar = cache_manager.is_safe_file(sidecar) and (command.get("lyrics_path") or "") in ("", str(sidecar))
            lyrics_file = str(sidecar) if (query or has_sidecar) and not _is_shared_legacy_lyrics_path(sidecar) else ""
            self._queue_cover_audio(
                str(audio), str(command.get("title") or ""), str(command.get("singer") or ""),
                lyrics_file=lyrics_file, mode=mode, autoplay=command.get("autoplay") is not False,
                query=query, job_dir=str(audio.parent),
            )
            return True
        player = self._player
        if player is None:
            return False
        if action == "skip":
            return player.skip()
        if action == "toggle_pause":
            return player.toggle()
        if action == "seek":
            return player.seek(_seek_position(command.get("position")), track_id=str(command.get("track_id") or ""))
        return False

    def _enqueue_playback(self, character: str, speech: str, audio: str) -> None:
        if audio:
            self._ensure_player().enqueue(audio, speech)
        _emit(character, speech, "", system=False)

    # ── 完成：把成品当"她的语音"推回聊天 ───────────────────────────────
    def _on_player_tick(self, state: str, current: Any, position: float) -> None:
        settings = self._store.get() if self._store else None
        if settings is None:
            return
        track_id = str(getattr(current, "id", "") or "")
        singer = str(getattr(current, "singer", "") or "").strip() or self._default_singer(settings)
        self._lyrics.sync(
            state,
            track_id,
            position,
            enabled=bool(settings.lyrics_enabled),
            character_name=singer,
            hold_seconds=settings.lyrics_hold_seconds,
            chat_cooldown=settings.lyrics_chat_cooldown,
        )

    def _prepare_lyrics_async(
        self,
        *,
        track_id: str,
        query: str,
        title: str,
        duration: float,
        lyrics_file: Path,
        vocal_path: str,
        audio: str,
    ) -> None:
        def worker() -> None:
            try:
                local_audio = query if _looks_like_path(query) else ""
                fetched = fetch_lyrics(
                    query,
                    title_hint=title,
                    local_audio=local_audio,
                    duration=duration,
                )
                if fetched is None or not fetched.lines:
                    logger.info("nanami_cover: 未找到《%s》的同步歌词", title)
                    return
                if vocal_path and Path(vocal_path).is_file():
                    calibrate_offset(fetched, vocal_path)
                with self._cache_lock():
                    if not Path(audio).is_file():
                        return
                    save_lyrics(lyrics_file, fetched)
                self._lyrics.attach_track(track_id, fetched)
                logger.info(
                    "nanami_cover: 歌词就绪《%s》（来源=%s, %d句, 偏移=%.2fs）",
                    title, fetched.source, len(fetched.lines), fetched.offset,
                )
            except Exception:  # noqa: BLE001
                logger.debug("nanami_cover: 后台拉取歌词失败《%s》", title, exc_info=True)

        threading.Thread(target=worker, name="nanami-cover-lyrics", daemon=True).start()

    def _queue_cover_audio(self, audio: str, title: str, singer: str, *, lyrics_file: str,
                           mode: str = "enqueue", autoplay: bool = True, query: str = "", job_dir: str = "") -> None:
        player = self._ensure_player()
        if mode == "now":
            track = player.play_now(audio, title, lyrics_path=lyrics_file, singer=singer)
        else:
            track = player.enqueue(audio, title, lyrics_path=lyrics_file, singer=singer, autoplay=autoplay)
        settings = self._store.get() if self._store else None
        if not lyrics_file or not settings or not settings.lyrics_enabled:
            return
        path = Path(lyrics_file)
        loaded = load_lyrics(path) if cache_manager.is_safe_file(path) else None
        if loaded is not None:
            if query and loaded.source not in ("local_lrc", "local_srt", "local_vtt") and loaded.calibration != CALIBRATION_VERSION:
                vocal_path = _manifest_vocal_path(job_dir)
                if vocal_path:
                    loaded.offset = loaded.raw_offset
                    calibrate_offset(loaded, vocal_path)
                    save_lyrics(path, loaded)
            self._lyrics.attach_track(track.id, loaded)
        elif query:
            self._prepare_lyrics_async(track_id=track.id, query=query, title=title, duration=track.duration,
                                       lyrics_file=path, vocal_path=_manifest_vocal_path(job_dir), audio=audio)

    def _deliver(self, job: CoverJob) -> None:
        settings = self._store.get() if self._store else None
        if settings is None:
            return
        singer = str(job.singer or "").strip() or self._default_singer(settings)
        if job.error and not job.final:
            logger.warning("nanami_cover: 《%s》失败：%s", job.query, job.error)
            _emit(singer, f"《{job.query}》没做成……{job.error[:60]}", "", system=True)
            return
        title = job.title or job.query
        speech = settings.done_speech.replace("{title}", title)
        audio = _localize(job.final) if settings.deliver_audio else ""
        logger.info("nanami_cover: 交付《%s》 singer=%s audio=%s 时长=%.1fs", title, singer, bool(audio), _audio_seconds(audio))
        if audio:
            lyrics_file = sidecar_lyrics_path(audio)
            job.lyrics_path = "" if _is_shared_legacy_lyrics_path(lyrics_file) else str(lyrics_file)
            with self._cache_lock():
                if self._ensure_local_playback_owner():
                    self._queue_cover_audio(audio, title, singer, lyrics_file=job.lyrics_path,
                                            autoplay=settings.player_autoplay, query=job.query, job_dir=job.job_dir)
                else:
                    self._dispatch_playback({"action": "play_file", "mode": "enqueue", "path": str(Path(audio).resolve()),
                                             "title": title, "singer": singer, "lyrics_path": job.lyrics_path,
                                             "autoplay": settings.player_autoplay, "query": job.query})
        self._lyrics.notify_delivery_speech(grace_s=2.5)
        _emit(singer, speech, "", system=False)


def _installed_root(cfg: object) -> Path:
    """模型目录相对谁：优先 settings 里的 app_root，留空就用插件所在安装。"""
    raw = str(getattr(cfg, "app_root", "") or "").strip()
    if raw:
        path = svc.rooted_path(raw, svc.INSTALL_ROOT)
        if path.is_dir():
            return path
    return _app_root()


def _display_path(path: Path, root: Path) -> str:
    """能给下拉框用、也能直接喂给 runner 的路径：在 root 下面就用相对路径。"""
    try:
        resolved = path.resolve()
    except OSError:
        return str(path)
    try:
        return resolved.relative_to(root.resolve()).as_posix()
    except (ValueError, OSError):
        return resolved.as_posix()


def _reference_value(cfg: CoverSettings, root: Path, *, catalog=None) -> str:
    if cfg.svc_ref_audio:
        return cfg.svc_ref_audio
    catalog = catalog if catalog is not None else svc.reference_catalog(root)
    char_ref = svc.resolve_character_ref(cfg.character_name, root, catalog=catalog)
    if char_ref:
        return char_ref["value"]
    ref = svc.default_ref_audio(root, catalog=catalog)
    return svc.display_path(ref, root) if ref else ""


def _as_bool(value: object) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes", "on")
    return bool(value)


def _model_choices(root: Path, current: str, suffix: str) -> list[dict[str, str]]:
    """扫模型文件生成 select 选项。

    `current` 即使磁盘上没有也保留一条，否则用户一进设置页保存，配置里的模型就被清空了
    （模型文件放在别处、或者还没拷进来的时候很容易踩）。
    """
    text = str(current or "").strip()
    dirs: list[Path] = [root / "data" / "models" / "rvc"]
    if text:
        probe = Path(text).expanduser()
        dirs.append((probe if probe.is_absolute() else root / probe).parent)
    found: dict[str, str] = {}
    for dir_ in dirs:
        try:
            if not dir_.is_dir():
                continue
            for entry in sorted(dir_.iterdir()):
                if entry.is_file() and entry.suffix.lower() == suffix:
                    found.setdefault(_display_path(entry, root), entry.name)
        except OSError:
            continue
    if text and text not in found:
        found[text] = f"{Path(text).name}（配置里有，磁盘上没有）"
    options: list[dict[str, str]] = [{"value": "", "label": "（不指定）"}]
    options.extend({"value": value, "label": label} for value, label in found.items())
    return options


def _app_root() -> Path:
    """当前这个程序（插件所在的那个安装）的根目录。

    注意别用 `config.project_root`：子进程的 cwd 在"跑流水线的那个安装"里，
    配置解析出来的 root 可能是那边，成品就跟着跑偏了（实测发生过）。
    """
    return Path(__file__).resolve().parents[2]


def _work_dir() -> Path:
    """成品工作目录：当前程序的 data/music_cover。"""
    return _app_root() / "data" / "music_cover"


def _is_shared_legacy_lyrics_path(path: str | Path) -> bool:
    path = Path(path)
    return path.parent.resolve() == _work_dir().resolve() and path.name.lower() == "final_mix.lyrics.json"


def _localize(path: str) -> str:
    """保留宿主数据目录内的成品，只复制来自其他目录的成品。

    为什么：成品落在跑流水线的那个安装下面（`<旧安装>/data/music_cover/…`），
    对当前宿主来说是"项目外的绝对路径"——前端要额外审批（`approve_external_media_path`）才肯播。
    复制到 `<当前项目>/data/music_cover/` 里就没有这个问题，也方便用户按聊天记录找回。
    """
    source = Path(str(path or ""))
    if not source.is_file():
        return ""
    target_dir = _work_dir()
    try:
        resolved_source = source.resolve()
        if resolved_source.is_relative_to(target_dir.resolve()):
            return str(source)
        target_dir.mkdir(parents=True, exist_ok=True)
        parent_name = source.parent.name or resolved_source.parent.name or "external"
        target = target_dir / f"{parent_name}_{source.name}"
        shutil.copy2(source, target)
        lyrics = sidecar_lyrics_path(source)
        if cache_manager.is_safe_file(lyrics):
            shutil.copy2(lyrics, sidecar_lyrics_path(target))
        return str(target)
    except OSError:
        logger.warning("nanami_cover: 复制成品失败，直接用原路径 %s", source)
        return str(source)


# ── 宿主侧小工具（都用 try/except 包住：宿主升级时宁可少一个功能，也不许把聊天弄崩）──
def _emit(character: str, speech: str, audio_path: str, *, system: bool) -> None:
    from application.runtime.context import emit_presentation_message

    emit_presentation_message(character, speech, None, audio_path, is_system_message=system)


def _append_system(messages: list[dict[str, Any]], text: str) -> None:
    """插在开场那几条 system 之后：既不是"最后的指令"，也不会被模型当成用户的话。"""
    if any(str(m.get("content") or "") == text for m in messages):
        return
    index = 0
    while index < len(messages) and str(messages[index].get("role") or "") == "system":
        index += 1
    messages.insert(index, {"role": "system", "content": text})


_SKIP_RE = r"切歌|别唱了|不要唱了|停一下歌|下一首|跳过这首|换一首"


def _skip_requested(messages: list[dict[str, Any]]) -> bool:
    for message in reversed(messages):
        if str(message.get("role") or "") != "user":
            continue
        body = _strip_injected(str(message.get("content") or ""))
        return bool(re.search(_SKIP_RE, body))
    return False


def _pick_song(
    messages: list[dict[str, Any]],
    roster: list[dict[str, Any]] | tuple[dict[str, Any], ...] = (),
) -> tuple[str, str, str]:
    """只认**这一轮最新那条**用户消息 → (歌名, 指定歌手, 那条消息的指纹)。

    为什么不往回看：以前为了躲"别的插件在我后面追加 user 消息"往回看三条，
    结果这一轮说「darling dance」（没匹配上）时，它退上去把上一轮的「唱一首 雨爱」
    又认了一遍——她就跑去唱雨爱了（实测踩过）。
    现在的口径：只看最新那条；认不出来就这一轮不做，绝不吃回头草。
    拿指纹是为了同一句话不被重复处理（before_chat 一轮可能被调多次）。
    """
    for message in reversed(messages):
        if str(message.get("role") or "") != "user":
            continue
        raw = str(message.get("content") or "")
        body = _strip_injected(raw, keep_plain_lines=True)
        if not body:
            return "", "", ""
        query, singer = parse_sing_request(body, roster)
        return query or "", singer, _fingerprint(body)
    return "", "", ""


def _strip_injected(text: str, *, keep_plain_lines: bool = False) -> str:
    """去掉可能被别的插件拼进用户消息里的外壳（时间戳、卡片行），只留人话。"""
    body = str(text or "")
    # 去掉开头的「[本地时间 …]」这类前缀
    while body.startswith("["):
        end = body.find("]")
        if end < 0:
            break
        body = body[end + 1:].lstrip("\n 　")
    # 卡片是整段括号说明时，取最后一行（她的话/他的话通常贴在最末）
    lines = [line.strip() for line in body.splitlines() if line.strip()]
    card_prefixes = ("（", "(", "【", "[")
    if len(lines) > 1 and (not keep_plain_lines or lines[0].startswith(card_prefixes)):
        for line in reversed(lines):
            if not line.startswith(card_prefixes):
                return line
        return lines[-1]
    return body.strip()


def _fingerprint(text: str) -> str:
    import hashlib

    return hashlib.sha1(str(text or "").encode("utf-8", "replace")).hexdigest()[:16]


def _last_user_text(messages: list[dict[str, Any]]) -> str:
    for message in reversed(messages):
        if str(message.get("role") or "") == "user":
            return str(message.get("content") or "").strip()
    return ""


def _separator_options(root, current: str, model_dirs, progress) -> list[dict[str, str]]:
    try:
        return _runner_module().separator_model_choices(root, current, model_dirs=model_dirs, progress=progress)
    except Exception:  # noqa: BLE001
        return [{"value": "vocals_mel_band_roformer.ckpt",
                 "label": "MelBand Roformer | 最干净 | 慢"}]

# 模型名的写法多种多样（带/不带后缀），两种都要认
_MODEL_SUFFIXES = ("", ".pth", ".ckpt", ".onnx", ".yaml", ".pt")


def _model_file(name: str, dirs: list[str]) -> Path | None:
    """模型文件到底在哪儿（名字可能是文件名，也可能省略了 .pth/.ckpt/.onnx/.yaml 后缀）。"""
    for folder in dirs:
        base = Path(folder)
        for suffix in _MODEL_SUFFIXES:
            candidate = base / f"{name}{suffix}"
            try:
                if candidate.is_file():
                    return candidate
            except OSError:
                continue
    return None


def _file_bytes(path: Path | str | None) -> int:
    """文件多少字节（给状态文案用；读不到就当 0）。"""
    if not path:
        return 0
    try:
        return int(Path(path).stat().st_size)
    except OSError:
        return 0


def _size_text(size: Any) -> str:
    """多少字节写成人话（1 MB 以下改用 KB / B："0 MB"读起来像根本没下）。"""
    try:
        total = max(0, int(size or 0))
    except (TypeError, ValueError):
        return "大小未知"
    if total >= 1048576:
        return f"{total / 1048576:.0f} MB"
    if total >= 1024:
        return f"{total / 1024:.0f} KB"
    return f"{total} B"


def _model_state(name: str, dirs: list[str]) -> dict[str, Any]:
    """Check that the model and its sidecars are usable in the same directory."""
    result: dict[str, Any] = {"state": "missing", "path": "", "bytes": 0}
    if not downloads.safe_filename(name):
        return result
    for directory in dict.fromkeys(dirs):
        folder = Path(directory)
        found = _model_file(name, [directory])
        if found is not None:
            size = _file_bytes(found)
            files = downloads.resolve_model_files(found.name, folder)
            if downloads.usable_file(found) and all(downloads.usable_file(folder / file) for file, _ in files):
                return {"state": "ok", "path": str(found), "bytes": size}
            result = {"state": "partial", "path": str(found), "bytes": size, "detail": "模型文件不完整"}
        elif result["state"] == "missing" and (
            downloads.has_partial_marker(folder, name) or (folder / f"{name}.part").is_file()
        ):
            result = {"state": "partial", "path": "", "bytes": 0, "detail": "上次没下完"}
    return result


def _runner_module():
    from . import runner
    return runner


def _dereverb_options(root, current: str, model_dirs, progress) -> list[dict[str, str]]:
    try:
        return _runner_module().dereverb_model_choices(root, current, model_dirs=model_dirs, progress=progress)
    except Exception:  # noqa: BLE001
        return [{"value": "dereverb_mel_band_roformer_less_aggressive_anvuew_sdr_18.8050.ckpt",
                 "label": "Roformer 温和 | 最自然 | 慢"}]


def _profile(settings, source: str, skip_rvc: bool, pitch_mode: str = "") -> str:
    """参数签名：任何会影响"听感"的设置变一下，缓存就换一份新的。"""
    root = _installed_root(settings)
    reference = _reference_value(settings, root)
    ref_version = ""
    if reference and settings.conversion_engine == "svc" and not skip_rvc:
        try:
            path = svc.resolve_ref_audio(reference, root, character_name=settings.character_name)
            if path:
                stat = path.stat()
                ref_version = f"{path}:{stat.st_size}:{stat.st_mtime_ns}"
        except OSError:
            pass
    return "|".join([
        str(settings.rvc_model),
        str(settings.rvc_index),
        f"ir={settings.rvc_index_rate}",
        f"gain={settings.vocal_gain}",
        f"deecho={not settings.skip_deecho}:{settings.dereverb_model}",
        f"sep={settings.separator_model}",
        f"sep_overlap={settings.sep_overlap}",
        f"harmony={settings.harmony_mode}",
        f"karaoke_model={settings.karaoke_model}",
        f"conversion_engine={settings.conversion_engine}",
        f"svc_ref_audio={reference}:{ref_version}",
        f"svc_steps={settings.svc_steps}",
        f"svc_cfg_rate={settings.svc_cfg_rate}",
        f"svc_f0_clean={settings.svc_f0_clean}",
        f"svc_mix_mode={settings.svc_mix_mode}",
        f"uvr={not settings.skip_uvr}",
        f"rvc={not skip_rvc}",
        f"source={source}",
        f"pitch={pitch_mode or settings.pitch_mode}:{settings.pitch_target_hz:g}:{settings.pitch_max_shift}"
        f":{settings.pitch_max_down}:{settings.pitch_max_up}",
        f"output_format={settings.output_format}",
    ])


def _title_in(text: str) -> str:
    """从 `B站：BVxxx（aid=… cid=…）《歌名》` 里取歌名。"""
    line = str(text or "")
    match = re.search(r"（aid=[^）]+）《(.+)》\s*$", line)
    if match:
        return match.group(1).strip()
    match = re.search(r"《(.+)》", line)
    return match.group(1).strip()[:120] if match else ""


def _bvid_in(text: str) -> str:
    import re as _re

    match = _re.search(r"(BV[A-Za-z0-9]+)", str(text or ""), _re.I)
    return match.group(1) if match else ""


CONTROL_DIR_NAME = "control"
SKIP_REQUEST = "skip.request"


def _control_dir(state_root: Path) -> Path:
    return Path(state_root) / CONTROL_DIR_NAME


def _command_paths(state_root: Path) -> list[Path]:
    return sorted(path for path in _control_dir(state_root).glob("cmd_*.json") if cache_manager.is_safe_file(path))


def _request_playback(state_root: Path, command: dict) -> bool:
    try:
        name = f"cmd_{time.time_ns():020d}_{uuid.uuid4().hex}.json"
        cache_manager.write_json(_control_dir(state_root) / name, command)
        return True
    except (OSError, ValueError):
        logger.debug("nanami_cover: 写播放指令失败", exc_info=True)
        return False


def _consume_skip_request(state_root: Path) -> bool:
    """看到请求就消费掉（删文件），返回是否真的有请求。

    （名字不能叫 `_skip_requested`——那是"用户这句话是不是在说切歌"，会撞车。）
    """
    marker = _control_dir(state_root) / SKIP_REQUEST
    try:
        marker.unlink()
        return True
    except OSError:
        return False


def _seek_position(value: Any) -> float:
    try:
        position = float(value)
        if math.isfinite(position):
            return position
    except (TypeError, ValueError, OverflowError):
        pass
    raise ValueError("无效的播放位置")


def _item_ids(values: dict) -> list | None:
    item_ids = values.get("item_ids")
    if item_ids is not None and (not isinstance(item_ids, list) or not item_ids):
        raise ValueError("请选择要清理的歌曲")
    return item_ids


_PLAYER: "Player | None" = None


def _num_clamp(raw: object, default: float) -> float:
    """0–1 的数值（音量这类），乱填就落回默认。"""
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return default
    return max(0.0, min(1.0, value))


def _manifest_vocal_path(job_dir: str) -> str:
    if not job_dir:
        return ""
    manifest = Path(job_dir) / "manifest.json"
    if not manifest.is_file():
        return ""
    try:
        data = json.loads(manifest.read_text(encoding="utf-8"))
        if isinstance(data, dict) and data.get("artifact_retention") != "final_only":
            for key in ("vocals", "dereverb"):
                cand = str(data.get(key) or "").strip()
                if cand and cache_manager.is_safe_file(Path(cand)):
                    return cand
    except Exception:  # noqa: BLE001
        pass
    return ""


def _shared_player(on_change, *, on_tick=None) -> "Player":
    """整个进程只有一台播放器（插件重载也不会变成两台抢声卡）。"""
    global _PLAYER
    if _PLAYER is None:
        logger.info("nanami_cover: 建立内置播放器（pygame 专用声道）")
        _PLAYER = Player(PygameBackend(), on_change=on_change, on_tick=on_tick)
    else:
        _PLAYER.set_on_change(on_change)
        if on_tick is not None:
            _PLAYER.set_on_tick(on_tick)
    return _PLAYER


SKIP_ROUTE = "/api/plugins/community.nanami.cover/chat-ui/cover_skip/run"


def _no_window() -> dict[str, Any]:
    """Windows 上别给子进程弹黑框。"""
    if os.name != "nt":
        return {}
    return {"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)}


def _write_runtime_hint(code_dir: Path) -> None:
    """把页面用得上的信息写进 `web/runtime.json`。

    为什么需要它：iframe 里发不出自定义请求头，而宿主的**写接口**要求 token
    （读接口对本机是放行的，所以页面能看 queue.json，一点切歌就 403）。
    出于安全，插件不读取、不落盘宿主的鉴权 token（也不读取其他进程的命令行）：
    页面依赖同源 cookie 或宿主在 URL 里传入的 token；拿不到时，还能在聊天里说「切歌」。
    """
    ui_route = f"/api/plugins/{PLUGIN_ID}/ui"
    payload = {"skipRoute": SKIP_ROUTE, "uiRoute": ui_route,
               "actionBase": f"{ui_route}/cover_settings/actions",
               "configRoute": f"{ui_route}/cover_settings/config"}
    try:
        target = Path(code_dir) / "web" / "runtime.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    except OSError:
        logger.debug("nanami_cover: 写 runtime.json 失败", exc_info=True)


def _cleanup_stale_runners(*, older_than_min: float = 20.0) -> None:
    """清理上一次留下的、我们自己的推理进程。

    为什么要这一步：任务结束/被取消时，`sep_runner.py`（913MB 模型）有几率留在后台，
    一直占着显存——下一次跑就会变成"理论 25 秒、实际 380 秒还没完"（实测踩过）。
    只动命令行里带本插件路径的那些，绝不碰宿主自己的进程。
    """
    import os
    import subprocess

    if os.name != "nt":
        return
    try:
        script = (
            "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | "
            "Where-Object { $_.CommandLine -like '*nanami_cover*sep_runner*' -or "
            "$_.CommandLine -like '*nanami_cover\runner.py*' } | "
            "ForEach-Object { $age = ((Get-Date) - $_.CreationDate).TotalMinutes; "
            "if ($age -gt " + str(float(older_than_min)) + ") { "
            "Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue; "
            "$_.ProcessId } }"
        )
        done = subprocess.run(
            ["powershell", "-NoProfile", "-Command", script],
            capture_output=True, text=True, timeout=30, **_no_window(),
        )
        killed = [line.strip() for line in (done.stdout or "").splitlines() if line.strip()]
        if killed:
            logger.warning("nanami_cover: 清掉了 %d 个残留推理进程（%s），它们一直占着显存",
                           len(killed), ", ".join(killed))
    except Exception:  # noqa: BLE001
        logger.debug("nanami_cover: 残留进程检查跳过", exc_info=True)


def _play_sound_effect(path: str) -> bool:
    """把成品丢进宿主的**音效通道**（一次性播放、不占语音队列）。

    为什么不用语音通道：那边有 300 秒播放上限、而且她和别人说话会打断它
    （实测就是"放一半突然停"）。音效通道是一次性的，放完为止。
    """
    try:
        from application.runtime.context import try_get_app_runtime

        runtime = try_get_app_runtime()
        ui = getattr(runtime, "ui_update_manager", None)
        if ui is None or not hasattr(ui, "play_sound_effect"):
            return False
        ui.play_sound_effect(str(path))
        return True
    except Exception:  # noqa: BLE001
        logger.exception("nanami_cover: 走音效通道失败，退回语音通道")
        return False


def _playback_active() -> bool:
    """宿主此刻有没有在放对话语音。拿不到状态就当"没在放"。"""
    try:
        from application.runtime.context import try_get_app_runtime

        runtime = try_get_app_runtime()
        playback = getattr(runtime, "ui_playback", None)
        controller = getattr(playback, "playback_controller", None) if playback else None
        return bool(controller is not None and controller.is_active())
    except Exception:  # noqa: BLE001
        return False


def _wait_playback_idle(*, settings_timeout: float) -> bool:
    """等宿主把上一条（包括别的插件的对话语音）播完。"""
    deadline = time.time() + max(1.0, settings_timeout)
    while time.time() < deadline:
        if not _playback_active():
            return True
        time.sleep(0.2)
    return False


def _audio_seconds(path: str) -> float:
    return audio_seconds(path)


def _wait_played(duration: float) -> None:
    """等这一首播完。

    优先看宿主的播放状态（前端播完会回报，controller 变回空闲）；
    如果 5 秒内都没看到"开始播放"，说明拿不到状态，就按音频时长自己等。
    """
    duration = max(0.0, float(duration or 0.0))
    started = time.time()
    seen_active = False
    # 探测窗口别太长：拿不到播放状态时（比如前端没回报），要按音频时长兜底，
    # 之前写成 max(3.0, duration) 导致 0.8 秒的歌也要空等 3 秒才放下一条。
    probe_deadline = started + min(2.0, max(0.5, duration * 0.4))
    while time.time() < probe_deadline:
        if _playback_active():
            seen_active = True
            break
        time.sleep(0.1)
    if not seen_active:
        _sleep(max(0.0, duration - (time.time() - started)))
        return
    hard_deadline = time.time() + duration + 120.0
    while time.time() < hard_deadline:
        if not _playback_active():
            return
        time.sleep(0.25)
    logger.warning("nanami_cover: 等这首播完超时（%.0fs）", duration)


def _sleep(seconds: float) -> None:
    import time as _time

    _time.sleep(seconds)


def _json(payload: dict[str, Any]) -> str:
    import json

    return json.dumps(payload, ensure_ascii=False)


def _settings_path(code_dir: Path, state_root: Path) -> Path:
    """优先用数据目录那份（升级插件不丢配置），没有就把包内默认复制过去。"""
    live = state_root / "settings.yaml"
    packaged = code_dir / "settings.yaml"
    if live.is_file():
        return live
    try:
        live.parent.mkdir(parents=True, exist_ok=True)
        live.write_bytes(packaged.read_bytes())
        logger.info("nanami_cover: 已把默认设置复制到 %s", live)
        return live
    except OSError:
        return packaged


def _state_root(host: Any, code_dir: Path) -> Path:
    base = getattr(host, "project_data_dir", None) or ""
    if base:
        return Path(str(base)) / "nanami_cover"
    return code_dir.parents[1] / "data" / "nanami_cover"
