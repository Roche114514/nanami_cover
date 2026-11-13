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
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

from sdk.plugin import PluginBase

from .cover import CoverJob, CoverRunner, CoverSettings, SettingsStore, sing_query_of
from .cover import _looks_like_path, wants_original_pitch
from .cache import CoverCache
from .player import Player, PygameBackend
from .queue import CoverQueue, STATE_QUEUED

logger = logging.getLogger(__name__)

PLUGIN_ID = "community.nanami.cover"
PLUGIN_DESCRIPTION = (
    "在对话里点歌：她说一句「好，我去找谱子」，后台跑 UVR 分离 + RVC 换声 + 混音，"
    "做完把成品当她的语音推回聊天。重活交给能跑 torch 的那个解释器，插件本身不带依赖。"
)


class NanamiCoverPlugin(PluginBase):
    plugin_id = PLUGIN_ID
    plugin_version = "0.5.0"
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
        self._titles: dict[str, str] = {}
        self._play_until: float = 0.0
        self._started_turn: str = ""
        self._last_title: str = ""
        self._last_submit_at: float = 0.0
        self._handled_message: str = ""

    @property
    def plugin_description(self) -> str:
        return PLUGIN_DESCRIPTION

    @property
    def plugin_author(self) -> str:
        return "Roche114514"

    # ── 生命周期 ────────────────────────────────────────────────────────
    def initialize(self, register, plugin_root: Path, host) -> None:
        code_dir = Path(__file__).resolve().parent
        state_root = _state_root(host, code_dir)
        self._store = SettingsStore(_settings_path(code_dir, state_root))
        self._state_root = state_root
        settings = self._store.get()
        if not settings.enabled:
            logger.info("nanami_cover: settings.enabled=false，不接线")
            return
        self._runner = CoverRunner(lambda: self._store.get())
        self._queue = CoverQueue(snapshot_path=code_dir / "web" / "queue.json")
        self._cache = CoverCache(state_root / "cache.json", max_entries=60)
        self._player = _shared_player(self._write_snapshot_safe)

        logger.info("nanami_cover: 内置播放器就绪（%s）", type(self._player).__name__)
        self._apply_player_settings()
        _write_runtime_hint(code_dir)
        register.register_init_chat_hook(self._on_init_chat, label="nanami_cover", weight=0.3, critical=False)
        register.register_before_chat_hook(self._on_before_chat)
        register.register_llm_tool(self._register_tools)
        self._register_page(register, code_dir)
        self._register_settings(register)
        logger.info("nanami_cover: 接线完成（character=%s, source=%s）", settings.character_name, settings.source)

    def _on_init_chat(self, context) -> None:
        _cleanup_stale_runners()
        try:
            self._ensure_player().stop()   # 上一次会话的声音清掉
        except Exception:  # noqa: BLE001
            logger.debug("nanami_cover: 清理旧播放失败", exc_info=True)
        self._start_playback_ticker()
        if self._queue is not None:
            self._queue.update("", stage="")  # 触发一次快照写入（页面第一次打开就有内容）
        self._started_turn = ""
        settings = self._store.get() if self._store else None
        if settings is None or self._runner is None:
            return
        ok, detail = self._runner.check_deps()
        if ok:
            logger.info("nanami_cover: 依赖自检通过")
        else:
            logger.warning("nanami_cover: 依赖自检没过，点歌会失败：%s", detail)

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

        title, fingerprint = _pick_song(context.messages)
        if not title:
            return
        if fingerprint and fingerprint == self._handled_message:
            return            # 同一条消息只处理一次（before_chat 可能被调多次）
        self._handled_message = fingerprint
        # 同一首歌还在队列里就不重复排（避免一句话被拆成两次触发）
        if title == self._last_title and self._queue is not None and self._queue.pending_count() > 0:
            return
        # 防抖 20 秒：以前写的是"同一首永久忽略"，导致过一会儿再点同一首毫无反应
        if title == self._last_title and time.time() - self._last_submit_at < 20.0:
            return
        source = "local" if _looks_like_path(title) else settings.source
        if wants_original_pitch(str(context.messages[-1].get("content") or "")) or wants_original_pitch(title):
            title = re.sub(r"(原调|原key|不要移调|别移调|别降调|保留原调)", "", title, flags=re.I).strip() or title
            accepted, note = self._submit(title, source, pitch_mode="off")
        else:
            accepted, note = self._submit(title, source)
        self._started_turn = title
        self._last_title = title
        self._last_submit_at = time.time()
        if accepted:
            logger.info("nanami_cover: %s", note)
            _append_system(
                context.messages,
                "（他点了一首歌：《" + title + "》。你已经答应下来了——这一轮只用一句话应下来，"
                "别承诺要多长时间，也别说做不到。真正做好还要一会儿。）",
            )
        else:
            logger.warning("nanami_cover: 没进队列：%s", note)

    # ── 对话入口 ②：让模型自己决定唱 ───────────────────────────────────
    def _register_tools(self, tool_manager) -> None:
        settings = self._store.get() if self._store else None
        if settings is None or self._runner is None:
            return

        def sing_cover(query: str, source: str = "", pick_index: int = 0, skip_rvc: bool = False) -> str:
            """点一首歌让她翻唱。会立刻返回，几分钟后成品会自己出现在聊天里。

            Args:
                query: 歌名、BV 号或音频直链。
                source: 音源，local / bilibili / youtube；留空用插件设置。
                pick_index: 搜索结果里选第几个（0 起）。
                skip_rvc: 传 true 表示这次只想试听、跳过换声；不传就跟插件设置里的开关走。
            """
            accepted, note = self._submit(
                str(query or ""),
                source or settings.source,
                pick_index=int(pick_index or 0),
                skip_rvc=True if skip_rvc else None,
            )
            return _json({"accepted": accepted, "note": note})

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
    def _submit(
        self,
        title: str,
        source: str,
        *,
        pick_index: int = 0,
        skip_rvc: bool | None = None,
        pitch_mode: str = "",
    ) -> tuple[bool, str]:
        settings = self._store.get() if self._store else None
        if settings is None or self._queue is None or self._runner is None:
            return False, "插件还没接好"
        title = str(title or "").strip()
        if not title:
            return False, "没说唱哪首"

        # None = 交给设置页决定；只有显式传值才覆盖
        effective_skip_rvc = settings.skip_rvc if skip_rvc is None else skip_rvc
        profile = _profile(settings, source, effective_skip_rvc, pitch_mode)
        keys = CoverCache.keys_for(title, source)
        if settings.cache and self._cache is not None:
            hit = self._cache.lookup(keys, profile)
            if hit:
                output = str(hit.get("output") or "")
                logger.info("nanami_cover: 缓存命中《%s》→ %s", title, output)
                self._queue.record_replay(title=title, source=source, output=output)
                display = str(hit.get("title") or title)
                self._deliver(CoverJob(query=title, source=source, pick_index=0,
                                       skip_rvc=effective_skip_rvc,
                                       final=output, job_dir=str(Path(output).parent),
                                       title_hint=display))
                return True, f"《{title}》唱过，直接放给你听"

        def run(item_id: str) -> tuple[bool, str]:
            self._queue.update(item_id, stage="准备")
            outcome: dict[str, object] = {}

            def on_done(job: CoverJob) -> None:
                # 交付前把 B 站原标题补上：日志里已经抓到过，晚一步就只剩 BV 号可显示
                if not job.title_hint:
                    job.title_hint = self._titles.get(item_id, "")
                outcome["job"] = job
                self._deliver(job)

            started, note = self._runner.start(
                title,
                on_done=on_done,
                work_dir=str(_work_dir()),
                pitch_mode=pitch_mode,
                source=source,
                pick_index=pick_index,
                skip_rvc=skip_rvc,
                on_log=lambda text: self._track(item_id, text),
            )
            if not started:
                return False, note
            for _ in range(9000):                      # 最多等 15 分钟（runner 自己也有超时）
                if "job" in outcome:
                    break
                _sleep(0.2)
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
                    self._cache.store([*keys, *extra], profile, job.final, title=title, source=source)
                return True, f"成品：{job.final}"
            error = getattr(job, "error", "") or "没出成品"
            return False, str(error)[:180]

        item = self._queue.submit(title=title, source=source, run=run)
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

    # ── 插件设置页（宿主用 schema 渲染，不用自己写 HTML）────────────────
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
                description=(
                    "选换声模型、开关每一道处理、调音色。保存后下一首生效。"
                    "模型列表在打开本页时扫描 data/models/rvc/，新放进去的模型要重载插件才会出现。"
                ),
                order=61.0,
                schema=schema,
                load_values=self._settings_values,
                save_values=self._settings_save,
                actions=[
                    FrontendConfigAction(
                        id="download_model",
                        label="下载选中的模型",
                        description="把下拉里标着 ⬇ 的模型下到本地（进度看日志）",
                        variant="primary",
                        order=10.0,
                        run=self._download_selected_model,
                    ),
                ],
            )
        )
        logger.info("nanami_cover: 已注册「唱歌设置」页面")

    def _settings_schema(self) -> list[dict[str, Any]]:
        global _SETTINGS_HINT, _MODEL_DIRS_HINT
        cfg = self._store.get() if self._store else None
        _SETTINGS_HINT = cfg
        _MODEL_DIRS_HINT = self._model_dirs()
        root = _installed_root(cfg)
        pth = _model_choices(root, cfg.rvc_model if cfg else "", ".pth")
        idx = _model_choices(root, cfg.rvc_index if cfg else "", ".index")
        current = cfg or CoverSettings()
        return [
            {
                "id": "stage",
                "title": "处理步骤",
                "description": "每一道都可以单独关掉；关掉就不调用那个模型。",
                "fields": [
                    {"key": "uvr", "label": "人声分离（UVR）", "type": "checkbox",
                     "defaultValue": current.uvr,
                     "description": "关掉就整首当人声处理，成品没有伴奏。"},
                    {"key": "separator_model", "label": "分离模型", "type": "select",
                     "description": "质量·速度见标签",
                     "defaultValue": cfg.separator_model or "",
                     "options": _separator_options(root, cfg.separator_model),
                     "span": "full"},
                    {"key": "rvc", "label": "换声（RVC）", "type": "checkbox",
                     "defaultValue": current.rvc,
                     "description": "关掉只做分离，保留原唱腔。用来快速试听。"},
                    {"key": "dereverb_model", "label": "去混响模型", "type": "select",
                     "description": "质量·速度见标签",
                     "defaultValue": cfg.dereverb_model or "",
                     "options": _dereverb_options(root, cfg.dereverb_model),
                     "span": "full"},
                    {"key": "deecho", "label": "去混响", "type": "checkbox",
                     "defaultValue": current.deecho,
                     "description": "需要 live/deecho_runner.py 和 data/models/uvr_deecho/，缺了会自动跳过。"},
                ],
            },
            {
                "id": "model",
                "title": "换声模型",
                "description": "列表来源：<app_root>/data/models/rvc/ 与当前模型所在目录。",
                "fields": [
                    {"key": "rvc_model", "label": "模型（.pth）", "type": "select",
                     "defaultValue": current.rvc_model, "options": pth,
                     "visibleWhen": {"rvc": True}},
                    {"key": "rvc_index", "label": "特征索引（.index）", "type": "select",
                     "defaultValue": current.rvc_index, "options": idx,
                     "description": "有就更好，没有也能换声。", "visibleWhen": {"rvc": True}},
                    {"key": "rvc_index_rate", "label": "音色贴合度", "type": "number",
                     "defaultValue": current.rvc_index_rate, "min": 0.0, "max": 1.0, "step": 0.05,
                     "description": "0.3 更贴原唱腔、更清楚；0.75 更像她本人录音但更糊。",
                     "visibleWhen": {"rvc": True}},
                ],
            },
            {
                "id": "voice",
                "title": "音色与混音",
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
                    {"key": "vocal_gain", "label": "人声音量", "type": "number",
                     "defaultValue": current.vocal_gain, "min": 0.2, "max": 3.0, "step": 0.1,
                     "description": "伴奏固定 1.0。她的声音被伴奏压住就调到 1.3 到 1.6。"},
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
                "title": "交付",
                "fields": [
                    {"key": "deliver_audio", "label": "做完推回聊天", "type": "checkbox",
                     "defaultValue": current.deliver_audio,
                     "description": "当成她的语音发出来，不是只给个文件路径。"},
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
                    {"key": "app_root", "label": "流水线安装目录", "type": "text",
                     "defaultValue": current.app_root, "span": "full",
                     "placeholder": "里面要有 live/music_cover_pipeline.py"},
                    {"key": "runner_python", "label": "跑流水线的解释器", "type": "text",
                     "defaultValue": current.runner_python, "span": "full",
                     "placeholder": "留空 = <app_root>/runtime/python"},
                ],
            },
        ]

    def _refresh_schema(self) -> None:
        cached = getattr(self, "_schema_ref", None)
        if not cached:
            return
        try:
            fresh = self._settings_schema()
        except Exception:  # noqa: BLE001
            logger.exception("nanami_cover: 刷新设置页 schema 失败，沿用旧的")
            return
        if fresh and cached != fresh:
            cached[:] = fresh

    def _settings_values(self) -> dict[str, Any]:
        # 宿主读页面时先调 load_values，再读 schema，所以在这里原地刷新模型列表：
        # 新放进 data/models/rvc/ 的模型不用重载插件就能出现在下拉里。
        self._refresh_schema()
        cfg = self._store.get() if self._store else CoverSettings()
        return {
            "character_name": cfg.character_name,
            "app_root": cfg.app_root,
            "runner_python": cfg.runner_python,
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
            "cache": cfg.cache,
            "player_volume": cfg.player_volume,
            "player_autoplay": cfg.player_autoplay,
            "dereverb_model": cfg.dereverb_model,
            "separator_model": cfg.separator_model,
            "timeout": cfg.timeout,
        }

    def _settings_save(self, values: Any) -> None:
        if self._store is None:
            return

        def _bool(key: str, default: bool) -> bool:
            raw = values.get(key, default)
            if isinstance(raw, str):
                return raw.strip().lower() in ("1", "true", "yes", "on")
            return bool(raw)

        def _num(key: str, default: float, lo: float, hi: float) -> float:
            try:
                return max(lo, min(hi, float(values.get(key, default))))
            except (TypeError, ValueError):
                return default

        patch = {
            "character_name": str(values.get("character_name") or "").strip(),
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
            "cache": _bool("cache", True),
            "player_volume": _num_clamp(values.get("player_volume"), 0.9),
            "player_autoplay": _bool("player_autoplay", True),
            "dereverb_model": str(values.get("dereverb_model") or "").strip(),
            "separator_model": str(values.get("separator_model") or "").strip(),
            "timeout": round(_num("timeout", 900.0, 60.0, 7200.0), 1),
        }
        self._store.save(patch)

        # 缓存签名里带模型和贴合度，换了就得失效，否则会听到旧嗓子的成品
        self._runner = CoverRunner(lambda: self._store.get())
        self._apply_player_settings()      # 音量改了立刻生效，不用重开会话
        logger.info("nanami_cover: 设置已更新（uvr=%s rvc=%s deecho=%s model=%s）",
                    not patch["skip_uvr"], not patch["skip_rvc"], not patch["skip_deecho"],
                    patch["rvc_model"])

    def _track(self, item_id: str, text: str) -> None:
        """吃日志：更新阶段，顺便把 B 站原标题抓下来（页面和台词都用它，比 BV 号好读）。"""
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
            self._ensure_player().set_volume(float(settings.player_volume))
        except Exception:  # noqa: BLE001
            logger.debug("nanami_cover: 同步播放器设置失败", exc_info=True)

    def _ensure_player(self) -> "Player":
        """拿播放器；没有就地建一个（初始化出岔子也能自愈）。"""
        if getattr(self, "_player", None) is None:
            self._player = _shared_player(self._write_snapshot_safe)
        return self._player

    def _write_snapshot_safe(self) -> None:
        """播放器状态变了就刷新 queue.json（点歌台页面读它）。"""
        try:
            if self._queue is not None:
                self._queue.refresh_snapshot(extra={"playback": self._player_snapshot()})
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
                "title": current.get("title", ""),
                "duration": float(snap.get("duration") or 0.0),
                "started_at": float(current.get("added_at") or 0.0),
                "state": snap.get("state", ""),
                "position": float(snap.get("position") or 0.0),
                "updatedAt": float(time.time()),
            } if current else None,
            "waiting": [{"title": one.get("title", ""), "duration": float(one.get("duration") or 0.0),
                         "queued_at": float(one.get("added_at") or 0.0)} for one in snap.get("waiting") or []],
            "recent": [],
        }

    def _start_playback_ticker(self) -> None:
        """两个守护线程：消费别处发来的切歌请求；每 1 秒刷新一次播放进度。"""
        if getattr(self, "_ticker_started", False):
            return
        self._ticker_started = True
        state_root = self._state_root

        def consume() -> None:
            while True:
                try:
                    if _consume_skip_request(state_root):
                        player = self._ensure_player()
                        if player.pending() > 0:
                            player.skip()
                            logger.info("nanami_cover: 收到切歌请求，已切")
                except Exception:  # noqa: BLE001
                    logger.debug("nanami_cover: 处理切歌请求失败", exc_info=True)
                time.sleep(0.4)

        def tick() -> None:
            last = ""
            while True:
                try:
                    player = getattr(self, "_player", None)
                    if player is not None and player.pending() > 0:
                        snap = player.snapshot()
                        signature = f"{snap.get('index')}:{snap.get('state')}:{snap.get('position')}"
                        if signature != last:
                            last = signature
                            self._write_snapshot_safe()
                except Exception:  # noqa: BLE001
                    logger.debug("nanami_cover: 刷新播放进度失败", exc_info=True)
                time.sleep(1.0)

        threading.Thread(target=consume, name="nanami-cover-skip-watch", daemon=True).start()
        threading.Thread(target=tick, name="nanami-cover-progress", daemon=True).start()

    def _download_selected_model(self, values: Any) -> dict[str, Any]:
        """把当前选中的、本地还没有的模型下回来。"""
        settings = self._store.get() if self._store else None
        values = values if isinstance(values, dict) else {}

        def _pick(key: str, fallback: str) -> str:
            # 表单里明确写了（哪怕是空串）就以表单为准——空串表示"这项不选"
            if key in values:
                return str(values.get(key) or "").strip()
            return str(fallback or "").strip()

        separator = _pick("separator_model", getattr(settings, "separator_model", ""))
        dereverb = _pick("dereverb_model", getattr(settings, "dereverb_model", ""))

        dirs = self._model_dirs()
        existing = [folder for folder in dirs if Path(folder).is_dir()]
        target_dir = existing[0] if existing else str(_app_root() / "data" / "models" / "uvr_models")
        wanted: list[str] = []
        for name in (separator, dereverb):
            if not name:
                continue
            if _model_exists(name, dirs):
                continue
            if name in wanted:
                continue
            wanted.append(name)

        if not wanted:
            return {"kind": "info", "message": "选中的模型本地都有了，不用下载。"}

        started = self._start_model_download(wanted, target_dir)
        if started:
            return {
                "kind": "success",
                "message": "开始下载：" + "、".join(wanted) + "（进度看日志，装好后重开本页刷新 ⬇/✓）",
            }
        return {"kind": "info", "message": "这几个模型正在下载，等它下完就行：" + "、".join(wanted)}

    def _start_model_download(self, models: list[str], target_dir: str) -> bool:
        """起后台线程下载（同一个模型不会重复起）。"""
        running = getattr(self, "_downloading", None)
        if running is None:
            running = set()
            self._downloading = running
        pending = [name for name in models if name not in running]
        if not pending:
            return False
        for name in pending:
            running.add(name)
        python = self._runner_python()
        script = Path(__file__).resolve().parent / "sep_runner.py"
        if not script.is_file():
            logger.warning("nanami_cover: 找不到 sep_runner.py，下载不了模型")
            return False

        def worker() -> None:
            for name in pending:
                try:
                    logger.info("nanami_cover: 开始下载模型 %s → %s", name, target_dir)
                    import subprocess as _sp

                    done = _sp.run(
                        [str(python), str(script), "--mode", "download",
                         "--model", name, "--model-dir", str(target_dir)],
                        cwd=str(_app_root()), capture_output=True, text=True,
                        encoding="utf-8", errors="replace", timeout=3600,
                    )
                    tail = (done.stdout or "").strip().splitlines()[-1:] or [""]
                    if done.returncode == 0:
                        logger.info("nanami_cover: 模型下好了 %s %s", name, tail[0][:120])
                    else:
                        logger.warning("nanami_cover: 模型下载失败 %s（退出码 %s）%s",
                                       name, done.returncode, (done.stderr or "")[-200:])
                except Exception:  # noqa: BLE001
                    logger.exception("nanami_cover: 下载模型 %s 时出错", name)
                finally:
                    running.discard(name)

        threading.Thread(target=worker, name="nanami-cover-download", daemon=True).start()
        return True

    def _runner_python(self) -> str:
        """用哪个解释器下载：和跑流水线的是同一个（要能 import audio_separator）。"""
        try:
            python, _root = self._runner.resolve_runner()
            if python:
                return str(python)
        except Exception:  # noqa: BLE001
            logger.debug("nanami_cover: 解析流水线解释器失败", exc_info=True)
        return sys.executable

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
        try:
            for _python, root in self._runner.candidates() if self._runner else []:
                roots.append(str(Path(root) / "data" / "models" / "uvr_models"))
                roots.append(str(Path(root) / "data" / "models" / "uvr_deecho"))
        except Exception:  # noqa: BLE001
            logger.debug("nanami_cover: 探测流水线安装失败", exc_info=True)
        try:
            from plugins.nanami_cover.cover import _candidate_app_roots

            for root in _candidate_app_roots():
                if not (Path(root) / "live" / "music_cover_pipeline.py").is_file():
                    continue        # 不像安装目录（比如回收站、别的项目），跳过
                roots.append(str(Path(root) / "data" / "models" / "uvr_models"))
                roots.append(str(Path(root) / "data" / "models" / "uvr_deecho"))
        except Exception:  # noqa: BLE001
            logger.debug("nanami_cover: 罗列候选安装失败", exc_info=True)
        roots.append(str(_app_root() / "data" / "models" / "uvr_models"))
        seen: list[str] = []
        for item in roots:
            if item not in seen:
                seen.append(item)
        return seen

    def _skip_song(self) -> bool:
        """切歌：本进程有歌在放就自己切；否则把请求写进控制文件，让放歌那个进程切。

        为什么需要这一手：页面的按钮动作在 **bridge 进程**里跑，而播放器在**聊天进程**里，
        直接 `player.skip()` 那边是空列表，等于什么都没做（实测：点一下只是界面重刷）。
        """
        player = self._ensure_player()
        if player.pending() > 0:
            return player.skip()
        if _request_skip(self._state_root):
            logger.info("nanami_cover: 本进程没在放，切歌请求已转给聊天进程")
            return True
        return False

    def _enqueue_playback(self, character: str, speech: str, audio: str) -> None:
        if audio:
            self._ensure_player().enqueue(audio, speech)
        _emit(character, speech, "", system=False)

    # ── 完成：把成品当"她的语音"推回聊天 ───────────────────────────────
    def _deliver(self, job: CoverJob) -> None:
        settings = self._store.get() if self._store else None
        if settings is None:
            return
        if job.error and not job.final:
            logger.warning("nanami_cover: 《%s》失败：%s", job.query, job.error)
            _emit(settings.character_name, f"《{job.query}》没做成……{job.error[:60]}", "", system=True)
            return
        title = job.title or job.query
        speech = settings.done_speech.replace("{title}", title)
        audio = _localize(job.final) if settings.deliver_audio else ""
        logger.info("nanami_cover: 交付《%s》 audio=%s 时长=%.1fs", title, bool(audio), _audio_seconds(audio))
        if audio:
            # 投给内置播放器（它自己排队、自己放、自己切）；投不进去也别拦着台词
            player = self._ensure_player()
            player.enqueue(audio, title)
            if not settings.player_autoplay:
                player.pause()      # 只排进列表，等主人说"放吧"
        _emit(settings.character_name, speech, "", system=False)


def _installed_root(cfg: object) -> Path:
    """模型目录相对谁：优先 settings 里的 app_root，留空就用插件所在安装。"""
    raw = str(getattr(cfg, "app_root", "") or "").strip()
    if raw:
        path = Path(raw).expanduser()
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


def _localize(path: str) -> str:
    """把成品复制进**宿主自己的数据目录**再交给它。

    为什么：成品落在跑流水线的那个安装下面（`<旧安装>/data/music_cover/…`），
    对当前宿主来说是"项目外的绝对路径"——前端要额外审批（`approve_external_media_path`）才肯播。
    复制到 `<当前项目>/data/music_cover/` 里就没有这个问题，也方便用户按聊天记录找回。
    """
    source = Path(str(path or ""))
    if not source.is_file():
        return ""
    target_dir = _work_dir()
    try:
        target_dir.mkdir(parents=True, exist_ok=True)
        target = target_dir / source.name
        if source.resolve() != target.resolve():
            shutil.copy2(source, target)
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


_SKIP_RE = __import__("re").compile(r"切歌|别唱了|不要唱了|停一下歌|下一首|跳过这首|换一首")


def _skip_requested(messages: list[dict[str, Any]]) -> bool:
    for message in reversed(messages):
        if str(message.get("role") or "") != "user":
            continue
        body = _strip_injected(str(message.get("content") or ""))
        return bool(_SKIP_RE.search(body))
    return False


def _pick_song(messages: list[dict[str, Any]]) -> tuple[str, str]:
    """只认**这一轮最新那条**用户消息 → (歌名, 那条消息的指纹)。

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
        body = _strip_injected(raw)
        if not body:
            return "", ""
        return sing_query_of(body) or "", _fingerprint(body)
    return "", ""


def _strip_injected(text: str) -> str:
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
    if len(lines) > 1:
        for line in reversed(lines):
            if not line.startswith(("（", "(", "【", "[")):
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


def _separator_options(root, current: str) -> list[dict[str, str]]:
    try:
        from pathlib import Path as _P

        module = _runner_module()
        module.MODEL_DIR_HINTS = _model_dir_hints()
        return module.separator_model_choices(root, current)
    except Exception:  # noqa: BLE001
        return [{"value": "vocals_mel_band_roformer.ckpt",
                 "label": "MelBand Roformer · 最干净 · 慢"}]


_SETTINGS_HINT: Any = None
_MODEL_DIRS_HINT: list[str] = []


def _model_exists(name: str, dirs: list[str]) -> bool:
    """模型在不在（名字可能是文件名，也可能是 .pth/.ckpt/.onnx/.yaml 省略了后缀）。"""
    suffixes = ("", ".pth", ".ckpt", ".onnx", ".yaml", ".pt")
    for folder in dirs:
        base = Path(folder)
        for suffix in suffixes:
            if (base / f"{name}{suffix}").is_file():
                return True
    return False


def _model_dir_hints() -> list[str]:
    """模型可能在哪儿（下拉里的"已下载"就是按这些目录判断的）。"""
    return list(_MODEL_DIRS_HINT) or [str(_app_root() / "data" / "models" / "uvr_models")]


def _runner_module():
    import importlib.util as _u
    from pathlib import Path as _P

    spec = _u.spec_from_file_location(
        "cover_runner_sep", _P(__file__).resolve().parent / "runner.py"
    )
    module = _u.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _dereverb_options(root, current: str) -> list[dict[str, str]]:
    try:
        module = _runner_module()
        module.MODEL_DIR_HINTS = _model_dir_hints()
        return module.dereverb_model_choices(root, current)
    except Exception:  # noqa: BLE001
        return [{"value": "dereverb_mel_band_roformer_less_aggressive_anvuew_sdr_18.8050.ckpt",
                 "label": "Roformer 温和 · 最自然 · 慢"}]


def _profile(settings, source: str, skip_rvc: bool, pitch_mode: str = "") -> str:
    """参数签名：任何会影响"听感"的设置变一下，缓存就换一份新的。"""
    return "|".join([
        str(settings.rvc_model),
        str(settings.rvc_index),
        f"ir={settings.rvc_index_rate}",
        f"gain={settings.vocal_gain}",
        f"deecho={not settings.skip_deecho}:{settings.dereverb_model}",
        f"sep={settings.separator_model}",
        f"rvc={not skip_rvc}",
        f"source={source}",
        f"pitch={pitch_mode or settings.pitch_mode}:{settings.pitch_target_hz:g}:{settings.pitch_max_shift}",
    ])


def _title_in(text: str) -> str:
    """从 `B站：BVxxx（aid=… cid=…）《歌名》` 里取歌名。"""
    import re as _re

    match = _re.search(r"《([^》]{1,80})》", str(text or ""))
    return match.group(1).strip() if match else ""


def _bvid_in(text: str) -> str:
    import re as _re

    match = _re.search(r"(BV[A-Za-z0-9]+)", str(text or ""), _re.I)
    return match.group(1) if match else ""


CONTROL_DIR_NAME = "control"
SKIP_REQUEST = "skip.request"
SKIP_ACK = "skip.done"


def _control_dir(state_root: Path) -> Path:
    return Path(state_root) / CONTROL_DIR_NAME


def _request_skip(state_root: Path) -> bool:
    """把"切歌"写成一个请求文件（给拥有播放器的那个进程看）。"""
    try:
        target = _control_dir(state_root)
        target.mkdir(parents=True, exist_ok=True)
        (target / SKIP_REQUEST).write_text(str(time.time()), encoding="utf-8")
        return True
    except OSError:
        logger.debug("nanami_cover: 写切歌请求失败", exc_info=True)
        return False


def _consume_skip_request(state_root: Path) -> bool:
    """看到请求就消费掉（删文件），返回是否真的有请求。

    （名字不能叫 `_skip_requested`——那是"用户这句话是不是在说切歌"，会撞车。）
    """
    marker = _control_dir(state_root) / SKIP_REQUEST
    try:
        if not marker.is_file():
            return False
        marker.unlink(missing_ok=True)
        return True
    except OSError:
        return False


_PLAYER: "Player | None" = None


def _num_clamp(raw: object, default: float) -> float:
    """0–1 的数值（音量这类），乱填就落回默认。"""
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return default
    return max(0.0, min(1.0, value))


def _shared_player(on_change) -> "Player":
    """整个进程只有一台播放器（插件重载也不会变成两台抢声卡）。"""
    global _PLAYER
    if _PLAYER is None:
        logger.info("nanami_cover: 建立内置播放器（pygame 专用声道）")
        _PLAYER = Player(PygameBackend(), on_change=on_change)
    return _PLAYER


SKIP_ROUTE = "/api/plugins/community.nanami.cover/chat-ui/cover_skip/run"


def _no_window() -> dict[str, Any]:
    """Windows 上别给子进程弹黑框。"""
    if os.name != "nt":
        return {}
    return {"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)}


def _bridge_token() -> str:
    """找出 bridge 的鉴权 token。

    优先环境变量（宿主启动聊天进程时会传 `SHINSEKAI_MEMORY_SERVICE_TOKEN`）；
    拿不到就从 frontend_bridge 的命令行里读 `--auth-token`——同机同用户，
    本来就在自己的进程表里（比让页面猜要靠谱）。
    """
    token = str(os.environ.get("SHINSEKAI_MEMORY_SERVICE_TOKEN") or "").strip()
    if token:
        return token
    if os.name != "nt":
        return ""
    try:
        script = (
            "Get-CimInstance Win32_Process -Filter \"Name='pythonw.exe'\" | "
            "ForEach-Object { if ($_.CommandLine -match 'frontend_bridge\.py') { $_.CommandLine } }"
        )
        done = subprocess.run(["powershell", "-NoProfile", "-Command", script],
                              capture_output=True, text=True, timeout=30, **_no_window())
        found = re.search(r"--auth-token\s+(\S+)", done.stdout or "")
        return found.group(1) if found else ""
    except Exception:  # noqa: BLE001
        logger.debug("nanami_cover: 读 bridge token 失败", exc_info=True)
        return ""


def _write_runtime_hint(code_dir: Path) -> None:
    """把页面用得上的信息写进 `web/runtime.json`。

    为什么需要它：iframe 里发不出自定义请求头，而宿主的**写接口**要求 token
    （读接口对本机是放行的，所以页面能看 queue.json，一点切歌就 403）。
    bridge 的 token 由宿主通过环境变量交给聊天进程，这里取出来放在页面同目录，
    页面读它再带上 —— 文件只在本机可读（localhost 路由）。

    写失败就算了：页面会退回"靠 cookie"那条路，实在不行还能在聊天里说「切歌」。
    """
    token = _bridge_token()
    payload = {"skipRoute": SKIP_ROUTE, "token": token}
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
    if not path:
        return 0.0
    try:
        import wave

        with wave.open(str(path), "rb") as handle:
            frames = handle.getnframes()
            rate = handle.getframerate() or 1
            return float(frames) / float(rate)
    except Exception:  # noqa: BLE001
        return 0.0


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
