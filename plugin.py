"""七海千秋 · 唱歌：在对话里点歌，她在后台做完，再把成品当"语音"推回聊天。

它做的事情很少——这是刻意的：

    before_chat  看用户这句是不是"唱一首X" → 是就起任务，并往提示词里塞一句"你已经答应了"
    LLM tool     sing_cover(query)        → 她在对话里自己决定唱（模型支持工具调用时）
    后台         子进程跑 live/music_cover_pipeline（UVR + RVC + 混音）
    完成         emit 一条 PresentationMessage，audio_path = 成品 wav

流水线本身一行没改（那是原作者的活）；这里只补"对话入口"和"把声音递回聊天"。
"""

from __future__ import annotations

import logging
import shutil
import threading
import time
from pathlib import Path
from typing import Any

from sdk.plugin import PluginBase

from .cover import CoverJob, CoverRunner, CoverSettings, SettingsStore, sing_query_of
from .cover import _looks_like_path, wants_original_pitch
from .cache import CoverCache
from .queue import CoverQueue, STATE_QUEUED

logger = logging.getLogger(__name__)

PLUGIN_ID = "community.nanami.cover"
PLUGIN_DESCRIPTION = (
    "在对话里点歌：她说一句「好，我去找谱子」，后台跑 UVR 分离 + RVC 换声 + 混音，"
    "做完把成品当她的语音推回聊天。重活交给能跑 torch 的那个解释器，插件本身不带依赖。"
)


class NanamiCoverPlugin(PluginBase):
    plugin_id = PLUGIN_ID
    plugin_version = "0.3.0"
    plugin_name = "七海千秋 · 唱歌"

    def __init__(self) -> None:
        self._store: SettingsStore | None = None
        self._runner: CoverRunner | None = None
        self._queue: CoverQueue | None = None
        self._cache: CoverCache | None = None
        self._active = False
        self._play_queue: list[tuple[str, str]] = []
        self._play_lock: threading.Lock = threading.Lock()
        self._play_thread: threading.Thread | None = None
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
        settings = self._store.get()
        if not settings.enabled:
            logger.info("nanami_cover: settings.enabled=false，不接线")
            return
        self._runner = CoverRunner(lambda: self._store.get())
        self._queue = CoverQueue(snapshot_path=code_dir / "web" / "queue.json")
        self._cache = CoverCache(state_root / "cache.json", max_entries=60)

        register.register_init_chat_hook(self._on_init_chat, label="nanami_cover", weight=0.3, critical=False)
        register.register_before_chat_hook(self._on_before_chat)
        register.register_llm_tool(self._register_tools)
        self._register_page(register, code_dir)
        self._register_settings(register)
        logger.info("nanami_cover: 接线完成（character=%s, source=%s）", settings.character_name, settings.source)

    def _on_init_chat(self, context) -> None:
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

        tool_manager.register_function(
            sing_cover, name="sing_cover", description="点一首歌让她翻唱（后台跑，完成后成品会出现在聊天里）",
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
        from sdk.types import FrontendConfigContribution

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
            )
        )
        logger.info("nanami_cover: 已注册「唱歌设置」页面")

    def _settings_schema(self) -> list[dict[str, Any]]:
        cfg = self._store.get() if self._store else None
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
                     "defaultValue": cfg.separator_model or "",
                     "options": _separator_options(root, cfg.separator_model),
                     "description": "留空＝3_HP-Vocal-UVR（老）", "span": "full"},
                    {"key": "rvc", "label": "换声（RVC）", "type": "checkbox",
                     "defaultValue": current.rvc,
                     "description": "关掉只做分离，保留原唱腔。用来快速试听。"},
                    {"key": "dereverb_model", "label": "去混响模型", "type": "select",
                     "defaultValue": cfg.dereverb_model or "",
                     "options": _dereverb_options(root, cfg.dereverb_model),
                     "description": "留空＝原 FoxJoy 那个（压得狠）", "span": "full"},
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
            "pitch_target_hz": cfg.pitch_target_hz,
            "vocal_gain": cfg.vocal_gain,
            "source": cfg.source,
            "pick_index": cfg.pick_index,
            "deliver_audio": cfg.deliver_audio,
            "cache": cfg.cache,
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
            "pitch_target_hz": round(_num("pitch_target_hz", 280.0, 100.0, 500.0), 1),
            "source": str(values.get("source") or "bilibili").strip().lower(),
            "pick_index": int(_num("pick_index", 0, 0, 7)),
            "deliver_audio": _bool("deliver_audio", True),
            "cache": _bool("cache", True),
            "dereverb_model": str(values.get("dereverb_model") or "").strip(),
            "separator_model": str(values.get("separator_model") or "").strip(),
            "timeout": round(_num("timeout", 900.0, 60.0, 7200.0), 1),
        }
        self._store.save(patch)

        # 缓存签名里带模型和贴合度，换了就得失效，否则会听到旧嗓子的成品
        self._runner = CoverRunner(lambda: self._store.get())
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

    # ── 播放也排队：一首唱完再放下一条 ─────────────────────────────────
    def _enqueue_playback(self, character: str, speech: str, audio: str) -> None:
        with self._play_lock:
            self._play_queue.append((character, speech, audio))
            if self._play_thread is None or not self._play_thread.is_alive():
                self._play_thread = threading.Thread(
                    target=self._play_loop, name="nanami-cover-play", daemon=True
                )
                self._play_thread.start()

    def _play_loop(self) -> None:
        """按顺序把成品放出来。**点歌只排队，不切歌。**

        为什么不直接 emit 两条：宿主把 PresentationMessage 直接交给前端播放器，
        新的一条会把当前那首顶掉（听起来就是"被切歌了"），所以必须自己等前一首播完。

        两层等待缺一不可：
          1. `_play_until`：我们自己记的"这首歌要放到几点"——即使宿主拿不到播放状态，
             也不会在它还在响的时候推下一条；
          2. `_wait_playback_idle`：宿主的真实播放状态（含别的插件的对话语音）。
        """
        while True:
            with self._play_lock:
                if not self._play_queue:
                    self._play_thread = None
                    return
                character, speech, audio = self._play_queue.pop(0)
                play_until = self._play_until
            try:
                # ① 等自己记的那首放完（不让新歌顶掉它）
                while play_until > time.time():
                    time.sleep(min(0.25, max(0.05, play_until - time.time())))
                # ② 再等宿主真的空闲（她可能在说话、别的插件可能也在放）
                if not _wait_playback_idle(settings_timeout=900.0):
                    logger.warning("nanami_cover: 等播放空闲超时，仍然尝试推送")
                duration = _audio_seconds(audio) if audio else 0.0
                with self._play_lock:
                    self._play_until = time.time() + duration
                _emit(character, speech, audio, system=False)
                _wait_played(duration)
            except Exception:  # noqa: BLE001
                logger.exception("nanami_cover: 播放队列出错，跳过这一条")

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
        logger.info("nanami_cover: 排队推送成品 %s（audio=%s）", title, bool(audio))
        self._enqueue_playback(settings.character_name, speech, audio)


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

        return _runner_module().separator_model_choices(root, current)
    except Exception:  # noqa: BLE001
        return [{"value": "", "label": "留空＝3_HP-Vocal-UVR"}]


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
        import importlib.util as _u
        from pathlib import Path as _P

        spec = _u.spec_from_file_location(
            "cover_runner_dereverb", _P(__file__).resolve().parent / "runner.py"
        )
        module = _u.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.dereverb_model_choices(root, current)
    except Exception:  # noqa: BLE001
        return [{"value": "", "label": "留空＝原 FoxJoy"}]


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
