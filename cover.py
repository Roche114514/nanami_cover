"""让她在对话里唱歌：把「翻唱流水线」搬成插件里的一个后台任务。

分工（这是整个设计的关键）：

    聊天进程（Shinsekai 2.6.0，轻）        重活进程（能 import torch 的解释器）
    ───────────────────────────────        ──────────────────────────────────
    插件：识别"唱一首X" / 工具调用            runner.py
      → 起子进程，stdin 发一条 JSON  ───────→  cm = ConfigManager()
      → 逐行读 stdout 的 JSON 进度  ←───────   run_pipeline(...)  # UVR / RVC / 混音
      → 收到 done → 把成品当"她的语音"推回聊天

为什么不让插件直接 import `live.music_cover_pipeline`：
  2.6.0 的 runtime 里没有 torch / audio-separator / rvc-python（实测），
  而宿主进程里塞一套 6–8 GB 的依赖既慢又容易把聊天拖死。子进程还顺便做到了"崩了不影响聊天"。
"""

from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

logger = logging.getLogger(__name__)

# "唱一首 X" / "给我唱 X" / "来首 X" —— 只有在**这一轮用户这句**里出现才算
# 只认"动词 + 量词"的完整形态：唱一首 / 来首 / 点个……
# 早先写成 (?:唱|来|点)(?:一|个|首)? 会把"首"剩进歌名里（"唱一首X" → "首X"）。
# 点歌的动词短语。光有「唱一首」不够——实测用户会说「再唱一遍 雨爱司凤版」「唱雨爱」，
# 这两种以前都不认，表现就是「说了点歌没反应」。
_SING_RE = re.compile(
    r"(?P<verb>再唱一遍|再唱一次|唱一遍|唱一次|唱一首|唱首|唱一个|唱个|唱一下|唱唱看"
    r"|来一首|来首|来一段|点一首|点首|点个|点歌|想听|唱)"
    r"\s*[《「\"“]?([^》」\"”，。！？!?\n]{1,40})"
    r"(?:[》」\"”]|吧|呗|好不好|可以吗|吗|$)",
)
# 本地文件："唱这首 D:/music/x.mp3" / "把 D:/music/x.mp3 唱一下"
_LOCAL_RE = re.compile(r"([A-Za-z]:[\/][^\s，。！？!?\"”」]+?\.(?:wav|mp3|flac|m4a|aac|ogg|opus|wma))", re.I)

# 明显不是在点歌（问能力、问好不好听、问原因）
_NOT_SING_RE = re.compile(
    r"会唱|能唱|爱唱|喜欢唱|好听|怎么样|为什么|可以吗|会不会|能不能|唱得|唱过|唱什么|唱哪"
)
# 带量词的说法本身就够明确，不需要再过一遍否定表；
# 只有光秃秃一个「唱」字时才要求整句没有疑问口径。
# 「原调」「别降调」——用户明确要求保持原曲音高时，这次不移调
_PITCH_OFF_RE = re.compile(r"原调|原key|原\s*key|不要移调|别移调|别降调|不用降|保留原调", re.I)

_ORDER_RE = re.compile(
    r"(?:再唱一遍|再唱一次|唱一遍|唱一次|唱一首|唱首|唱一个|唱个|唱一下|唱唱看"
    r"|来一首|来首|来一段|点一首|点首|点个|点歌|想听)"
)


def _skip_flag(raw: dict[str, Any], on_key: str, off_key: str, default_skip: bool) -> bool:
    """把正开关（uvr/rvc/deecho）和老的 skip_* 统一成 skip_*。

    设置页写正开关，老配置文件写 skip_*，两种都得认，不然用户升级插件就掉设置。
    """
    if on_key in raw and raw.get(on_key) is not None:
        return not bool(raw.get(on_key))
    if off_key in raw and raw.get(off_key) is not None:
        return bool(raw.get(off_key))
    return default_skip


def _clamp(raw: object, default: float) -> float:
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return default
    return max(0.0, min(1.0, value))


def _play_channel(raw: object, default: str) -> str:
    value = str(raw or default).strip().lower()
    return value if value in ("effect", "voice") else default


@dataclass(frozen=True)
class CoverSettings:
    """插件设置（`settings.yaml`，热加载）。"""

    enabled: bool = True
    character_name: str = "七海千秋"
    # 跑重活的那个安装目录（里面有 live/music_cover_pipeline.py 和它的依赖）
    app_root: str = ""
    # 那个安装用的解释器；留空＝自动找 <app_root>/runtime/python.exe
    runner_python: str = ""
    # 音源：local（本地文件/直链）｜bilibili｜youtube
    source: str = "bilibili"
    pick_index: int = 0
    # 三道模型处理各自可以单独关掉；关掉哪道就不调那个模型
    skip_uvr: bool = False
    skip_rvc: bool = False
    # 换声用的 RVC 模型（相对 app_root 或绝对路径）。默认用作者自己训练的 XC5
    rvc_model: str = "data/models/rvc/XC5.pth"
    rvc_index: str = "data/models/rvc/XC5.index"
    # 音色贴合度：0.3 = 跟原项目配置一致（更贴原唱腔、更清楚）
    rvc_index_rate: float = 0.3
    # 混音时人声的增益（伴奏固定 1.0）。觉得她的声音被伴奏压住就调到 1.3–1.6
    vocal_gain: float = 1.0
    # 去混响（独立模型）。MV 人声带混响，不去掉换声后就发闷/发哑。
    skip_deecho: bool = False
    # 换成 audio-separator 的去混响模型（更温和）：留空 = 用原来那个 FoxJoy VR-DeEchoAggressive。
    # FoxJoy 的 aggressive 版压得狠，容易把人声也削薄；Roformer 的"温和版"保真好得多。
    dereverb_model: str = "dereverb_mel_band_roformer_less_aggressive_anvuew_sdr_18.8050.ckpt"
    # 去混响用的模型缓存目录（和 UVR 分离共用）
    model_dir: str = ""
    # 分离（去伴奏）用的模型：留空＝沿用 3_HP-Vocal-UVR（VR 老模型）；
    # 填 Roformer 名＝走 audio-separator（人声 SDR 12.6 vs 8–9，明显更干净）
    separator_model: str = "vocals_mel_band_roformer.ckpt"
    # 音高：auto 按源人声自动移到舒适区；off 不移调；数字 = 手动半音
    pitch_mode: str = "auto"
    pitch_target_hz: float = 300.0
    pitch_max_shift: int = 24
    # 偏高最多降几半音（保住高音），偏低最多升几半音（别把男声硬拽成女声）
    pitch_max_down: int = 2
    pitch_max_up: int = 5
    # 成品走哪条通道放：
    #   effect = 宿主的音效通道（一次性、放完为止、不挡她说话）← 默认
    #   voice  = 当成她的一条语音（和台词共用通道，会被 300s 上限/她自己说话打断）
    play_channel: str = "effect"
    # 播放器（插件内置）：音量 0–1，做完自动播放
    player_volume: float = 0.9
    player_autoplay: bool = True
    # 唱过的歌直接放（不重跑流水线）
    cache: bool = True
    # 单次任务的时间上限（秒）：UVR+RVC 在 3060 上一首歌 2–5 分钟
    timeout: float = 900.0
    # 完成后要不要把成品当"她的语音"推进聊天
    deliver_audio: bool = True
    # 完成时她说的话；{title} 会被换成歌名
    done_speech: str = "唱好了……《{title}》。你听着。"

    # 设置页用的是正开关（开=调这个模型）；yaml 里写 uvr/rvc/deecho 或 skip_* 都认。
    @property
    def uvr(self) -> bool:
        return not self.skip_uvr

    @property
    def rvc(self) -> bool:
        return not self.skip_rvc

    @property
    def deecho(self) -> bool:
        return not self.skip_deecho

    @staticmethod
    def from_dict(raw: dict[str, Any]) -> "CoverSettings":
        base = CoverSettings()
        source = str(raw.get("source") or base.source).strip().lower()
        if source not in ("local", "bilibili", "youtube"):
            source = base.source
        return CoverSettings(
            enabled=bool(raw.get("enabled", base.enabled)),
            character_name=str(raw.get("character_name") or base.character_name).strip() or base.character_name,
            app_root=str(raw.get("app_root") or "").strip(),
            runner_python=str(raw.get("runner_python") or "").strip(),
            source=source,
            pick_index=max(0, min(7, int(raw.get("pick_index", base.pick_index) or 0))),
            skip_uvr=_skip_flag(raw, "uvr", "skip_uvr", base.skip_uvr),
            skip_rvc=_skip_flag(raw, "rvc", "skip_rvc", base.skip_rvc),
            rvc_model=str(raw.get("rvc_model") or base.rvc_model).strip(),
            rvc_index=str(raw.get("rvc_index") or base.rvc_index).strip(),
            rvc_index_rate=max(0.0, min(1.0, float(raw.get("rvc_index_rate", base.rvc_index_rate) or 0.0))),
            vocal_gain=max(0.2, min(3.0, float(raw.get("vocal_gain", base.vocal_gain) or 1.0))),
            skip_deecho=_skip_flag(raw, "deecho", "skip_deecho", base.skip_deecho),
            # 空 = 用出厂默认（Roformer 温和版）。想关掉去混响用 `deecho: false`，
            # 不要靠填空——留空就掉回旧模型是之前质量变差的元凶（2026-11-13 实测）。
            dereverb_model=(base.dereverb_model if "dereverb_model" not in raw
                            else (str(raw.get("dereverb_model") or "").strip()
                                  or base.dereverb_model)),
            model_dir=str(raw.get("model_dir") or "").strip(),
            # 没写＝用出厂默认（Roformer）；显式写 "" ＝退回旧的 3_HP-Vocal-UVR
            separator_model=(base.separator_model if "separator_model" not in raw
                             else (str(raw.get("separator_model") or "").strip()
                                   or base.separator_model)),
            cache=bool(raw.get("cache", base.cache)),
            player_volume=_clamp(raw.get("player_volume"), base.player_volume),
            player_autoplay=bool(raw.get("player_autoplay", base.player_autoplay)),
            play_channel=_play_channel(raw.get("play_channel"), base.play_channel),
            pitch_mode=str(raw.get("pitch_mode") or base.pitch_mode).strip().lower(),
            pitch_target_hz=float(raw.get("pitch_target_hz", base.pitch_target_hz) or base.pitch_target_hz),
            pitch_max_shift=max(0, min(48, int(raw.get("pitch_max_shift", base.pitch_max_shift) or 0))),
            pitch_max_down=max(0, min(12, int(raw.get("pitch_max_down", base.pitch_max_down) or 0))),
            pitch_max_up=max(0, min(12, int(raw.get("pitch_max_up", base.pitch_max_up) or 0))),
            timeout=max(60.0, float(raw.get("timeout", base.timeout))),
            deliver_audio=bool(raw.get("deliver_audio", base.deliver_audio)),
            done_speech=str(raw.get("done_speech") or base.done_speech),
        )


class SettingsStore:
    """按 mtime 重新读 settings.yaml；读坏了继续用手上这份。"""

    def __init__(self, path: Path) -> None:
        self._path = path
        self._mtime = -1.0
        self._settings = CoverSettings()

    def get(self) -> CoverSettings:
        try:
            mtime = os.stat(self._path).st_mtime
        except OSError:
            return self._settings
        if mtime == self._mtime:
            return self._settings
        self._mtime = mtime
        try:
            import yaml

            raw = yaml.safe_load(self._path.read_text(encoding="utf-8")) or {}
            if not isinstance(raw, dict):
                raise ValueError("settings.yaml 顶层必须是映射")
            self._settings = CoverSettings.from_dict(raw)
            logger.info("nanami_cover: 设置已加载 %s", self._path)
        except Exception:
            logger.exception("nanami_cover: 设置读取失败，继续用上一份")
        return self._settings


    # ── 写回 ────────────────────────────────────────────────────────────
    def save(self, values: dict[str, Any]) -> None:
        """把设置写回 settings.yaml。

        不用 yaml.safe_dump：那会把注释和顺序全冲掉，而这份文件的注释就是说明书。
        所以按行改：找到顶层 `key:` 就换值，保留缩进和行尾注释；找不到就追加。
        """
        path = self._path
        try:
            text = path.read_text(encoding="utf-8")
        except OSError:
            text = ""
        lines = text.splitlines()
        for key, value in _flatten_settings(values).items():
            lines = _set_scalar(lines, key, _yaml_scalar(value))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
        self._mtime = -1.0
        logger.info("nanami_cover: 设置已保存 %s", path)


# 设置页能写的顶层键。嵌套段（mind: 之类）一律不碰。
_SETTING_KEYS: tuple[str, ...] = (
    "enabled",
    "character_name",
    "app_root",
    "runner_python",
    "source",
    "pick_index",
    "skip_uvr",
    "skip_rvc",
    "skip_deecho",
    "rvc_model",
    "rvc_index",
    "rvc_index_rate",
    "vocal_gain",
    "pitch_mode",
    "pitch_target_hz",
    "pitch_max_shift",
    "pitch_max_down",
    "pitch_max_up",
    "cache",
    "timeout",
    "deliver_audio",
    "done_speech",
    "player_volume",
    "player_autoplay",
    "separator_model",
    "dereverb_model",
    "play_channel",
)


def _flatten_settings(values: dict[str, Any]) -> dict[str, Any]:
    """只留本插件认识的顶层键，避免把页面上的临时字段写进配置。"""
    return {key: values[key] for key in _SETTING_KEYS if key in values}


def _yaml_scalar(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    return json.dumps(str(value), ensure_ascii=False)


def _set_scalar(lines: list[str], key: str, rendered: str) -> list[str]:
    """替换顶层 `key: value`，保留缩进与行尾注释；没有这个键就追加到最后。"""
    pattern = re.compile(r"^(\s*)" + re.escape(key) + r":(\s*)(.*)$")
    for index, line in enumerate(lines):
        found = pattern.match(line)
        if not found:
            continue
        tail = found.group(3)
        comment = ""
        hash_at = tail.find(" #")
        if hash_at >= 0:
            comment = tail[hash_at:]
        lines[index] = f"{found.group(1)}{key}: {rendered}{comment}"
        return lines
    lines.append(f"{key}: {rendered}")
    return lines


@dataclass
class CoverJob:
    query: str
    source: str
    pick_index: int
    skip_uvr: bool = False
    skip_rvc: bool = False
    model: str = ""
    index: str = ""
    index_rate: float = 0.3
    skip_deecho: bool = False
    vocal_gain: float = 1.0
    # 去混响（独立模型）。MV 人声带混响，不去掉换声后就发闷/发哑。
    skip_deecho: bool = False
    # 换成 audio-separator 的去混响模型（更温和）：留空 = 用原来那个 FoxJoy VR-DeEchoAggressive。
    # FoxJoy 的 aggressive 版压得狠，容易把人声也削薄；Roformer 的"温和版"保真好得多。
    dereverb_model: str = "dereverb_mel_band_roformer_less_aggressive_anvuew_sdr_18.8050.ckpt"
    # 去混响用的模型缓存目录（和 UVR 分离共用）
    model_dir: str = ""
    # 分离（去伴奏）用的模型：留空＝沿用 3_HP-Vocal-UVR（VR 老模型）；
    # 填 Roformer 名＝走 audio-separator（人声 SDR 12.6 vs 8–9，明显更干净）
    separator_model: str = "vocals_mel_band_roformer.ckpt"
    # 音高：auto 按源人声自动移到舒适区；off 不移调；数字 = 手动半音
    pitch_mode: str = "auto"
    pitch_target_hz: float = 300.0
    pitch_max_shift: int = 24
    # 成品走哪条通道放：
    #   effect = 宿主的音效通道（一次性、放完为止、不挡她说话）← 默认
    #   voice  = 当成她的一条语音（和台词共用通道，会被 300s 上限/她自己说话打断）
    play_channel: str = "effect"
    # 播放器（插件内置）：音量 0–1，做完自动播放
    player_volume: float = 0.9
    player_autoplay: bool = True
    # 唱过的歌直接放（不重跑流水线）
    cache: bool = True
    started_at: float = field(default_factory=time.time)
    log: list[str] = field(default_factory=list)
    final: str = ""
    job_dir: str = ""
    error: str = ""
    # 显示用的歌名（B站的原标题 / 缓存里记的标题），比 job_dir 里的 BV 号好读
    title_hint: str = ""
    # 成品工作目录（绝对路径，插件给）
    work_dir: str = ""
    pitch_mode: str = "auto"
    pitch_target: float = 220.0
    pitch_max_shift: int = 24
    pitch_max_down: int = 2
    pitch_max_up: int = 5

    @property
    def title(self) -> str:
        if self.title_hint:
            return self.title_hint
        if self.job_dir:
            return Path(self.job_dir).name.rsplit("_", 1)[0]
        return self.query


class CoverRunner:
    """起子进程跑流水线；同一时刻只允许一首（省显存，也免得用户听不清哪首是哪首）。"""

    def __init__(self, settings_provider: Callable[[], CoverSettings], *, script: Path | None = None) -> None:
        self._settings = settings_provider
        # 跑流水线的脚本；默认用插件自带那份，自测时换成假的
        self._script = Path(script) if script else (Path(__file__).resolve().parent / "runner.py")
        self._lock = threading.Lock()
        self._busy = False
        self._last_error = ""
        self._deps_ok: bool | None = None
        self._chosen: tuple[Path, Path] | None = None

    # ── 环境探测 ────────────────────────────────────────────────────────
    def candidates(self) -> list[tuple[Path, Path]]:
        """所有"看起来能跑"的 (解释器, app_root)，按优先级排序。"""
        cfg = self._settings()
        roots: list[Path] = []
        if cfg.app_root:
            roots.append(Path(cfg.app_root))
        roots.extend(_candidate_app_roots())
        out: list[tuple[Path, Path]] = []
        seen: set[tuple[str, str]] = set()
        for root in roots:
            if not (root / "live" / "music_cover_pipeline.py").is_file():
                continue
            exe = Path(cfg.runner_python) if cfg.runner_python else _default_python(root)
            if not exe or not Path(exe).is_file():
                continue
            key = (str(exe).lower(), str(root).lower())
            if key in seen:
                continue
            seen.add(key)
            out.append((Path(exe), root))
        return out

    def resolve_runner(self) -> tuple[Path | None, Path | None]:
        """→ (解释器, app_root)。优先返回**依赖探测通过**的那个（结果缓存）。"""
        with self._lock:
            chosen = self._chosen
        if chosen is not None:
            return chosen
        candidates = self.candidates()
        if not candidates:
            return None, None
        for python, root in candidates:
            ok, _detail = self._probe_deps(python, root)
            if ok:
                with self._lock:
                    self._chosen = (python, root)
                logger.info("nanami_cover: 用 %s 跑流水线（%s）", python, root)
                return python, root
        # 一个都不行：返回第一个，好让报错落到具体那个解释器上
        return candidates[0]

    def _probe_deps(self, python: Path, root: Path) -> tuple[bool, str]:
        code = "import audio_separator, rvc_python, torch; print('ok')"
        try:
            done = subprocess.run(
                [str(python), "-c", code], cwd=str(root), capture_output=True,
                text=True, encoding="utf-8", errors="replace", timeout=180,
            )
            if "ok" in (done.stdout or ""):
                return True, ""
            return False, (done.stderr or done.stdout or "").strip()[-300:]
        except Exception as exc:  # noqa: BLE001
            return False, f"{type(exc).__name__}: {exc}"

    def check_deps(self, *, force: bool = False) -> tuple[bool, str]:
        """那个解释器能不能 import 三件套。结果缓存（第一次问要几秒）。"""
        with self._lock:
            if self._deps_ok is not None and not force:
                return self._deps_ok, self._last_error
        python, root = self.resolve_runner()
        if python is None or root is None:
            self._deps_ok = False
            self._last_error = "找不到能跑翻唱流水线的解释器（settings 里的 app_root / runner_python）"
            return False, self._last_error
        ok, detail = self._probe_deps(python, root)
        with self._lock:
            self._deps_ok = ok
            self._last_error = detail
        if not ok:
            logger.warning("nanami_cover: 依赖自检没过（%s）：%s", python, detail)
        return ok, detail

    # ── 跑 ──────────────────────────────────────────────────────────────
    @property
    def busy(self) -> bool:
        with self._lock:
            return self._busy

    def start(
        self,
        query: str,
        *,
        on_done: Callable[[CoverJob], None],
        source: str = "",
        pick_index: int | None = None,
        skip_rvc: bool | None = None,
        on_log: Callable[[str], None] | None = None,
        work_dir: str = "",
        pitch_mode: str = "",
    ) -> tuple[bool, str]:
        cfg = self._settings()
        query = str(query or "").strip()
        if not query:
            return False, "没说要唱哪首"
        with self._lock:
            if self._busy:
                return False, "上一首还在做"
            self._busy = True
        python, root = self.resolve_runner()
        if python is None or root is None:
            with self._lock:
                self._busy = False
            return False, "这台机器上没找到能跑流水线的解释器"

        job = CoverJob(
            query=query,
            source=(source or cfg.source),
            pick_index=cfg.pick_index if pick_index is None else pick_index,
            skip_uvr=cfg.skip_uvr,
            skip_rvc=cfg.skip_rvc if skip_rvc is None else skip_rvc,
            model=cfg.rvc_model,
            index=cfg.rvc_index,
            pitch_mode=(pitch_mode or cfg.pitch_mode),
            pitch_target=cfg.pitch_target_hz,
            pitch_max_shift=cfg.pitch_max_shift,
            pitch_max_down=cfg.pitch_max_down,
            pitch_max_up=cfg.pitch_max_up,
            index_rate=cfg.rvc_index_rate,
            vocal_gain=cfg.vocal_gain,
            skip_deecho=cfg.skip_deecho,
            dereverb_model=cfg.dereverb_model,
            model_dir=cfg.model_dir,
            separator_model=cfg.separator_model,
        )
        job.work_dir = work_dir
        thread = threading.Thread(target=self._run, args=(job, python, root, cfg, on_done, on_log),
                                  name="nanami-cover", daemon=True)
        thread.start()
        return True, f"开始做《{query}》"

    def _run(self, job: CoverJob, python: Path, root: Path, cfg: CoverSettings,
             on_done: Callable[[CoverJob], None], on_log: Callable[[str], None] | None = None) -> None:
        request = json.dumps(
            {"query": job.query, "source": job.source, "pick_index": job.pick_index,
             "skip_uvr": job.skip_uvr, "skip_rvc": job.skip_rvc,
             "model": job.model, "index": job.index,
             "vocal_gain": job.vocal_gain, "skip_deecho": job.skip_deecho,
             "dereverb_model": job.dereverb_model, "model_dir": job.model_dir,
             "separator_model": job.separator_model,
             "index_rate": job.index_rate, "work_dir": job.work_dir,
             "pitch_mode": job.pitch_mode, "pitch_target": job.pitch_target,
             "pitch_max_shift": job.pitch_max_shift,
             "pitch_max_down": job.pitch_max_down, "pitch_max_up": job.pitch_max_up},
            ensure_ascii=False,
        )
        logger.info("nanami_cover: 开始 %r（source=%s, skip_rvc=%s）", job.query, job.source, job.skip_rvc)
        try:
            proc = subprocess.Popen(
                [str(python), str(self._script), "--app-root", str(root)],
                cwd=str(root), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                text=True, encoding="utf-8", errors="replace", bufsize=1,
                **_no_window(),
            )
        except Exception as exc:  # noqa: BLE001
            job.error = f"起不来子进程：{type(exc).__name__}: {exc}"
            self._finish(job, on_done)
            return

        deadline = time.time() + cfg.timeout
        try:
            if proc.stdin is not None:
                proc.stdin.write(request + "\n")
                proc.stdin.flush()
                proc.stdin.close()
            assert proc.stdout is not None
            for line in proc.stdout:
                line = line.strip()
                if not line:
                    continue
                try:
                    payload = json.loads(line)
                except ValueError:
                    job.log.append(line)
                    continue
                kind = str(payload.get("type") or "")
                if kind == "log":
                    text = str(payload.get("text") or "")
                    job.log.append(text)
                    logger.info("nanami_cover: %s", text)
                    if on_log is not None:
                        try:
                            on_log(text)
                        except Exception:  # noqa: BLE001
                            logger.exception("nanami_cover: on_log 回调出错")
                elif kind == "done":
                    job.final = str(payload.get("final") or "")
                    job.job_dir = str(payload.get("job_dir") or "")
                elif kind == "error":
                    job.error = str(payload.get("message") or "未知错误")
                if time.time() > deadline:
                    break
            code = proc.wait(timeout=max(5.0, deadline - time.time()))
            if code != 0 and not job.error:
                stderr = ""
                if proc.stderr is not None:
                    stderr = (proc.stderr.read() or "").strip()[-400:]
                job.error = f"流水线退出码 {code}：{stderr or '（无输出）'}"
        except subprocess.TimeoutExpired:
            job.error = f"超时（>{int(cfg.timeout)}s）"
            proc.kill()
        except Exception as exc:  # noqa: BLE001
            job.error = f"{type(exc).__name__}: {exc}"
        finally:
            try:
                proc.kill()
            except Exception:  # noqa: BLE001
                pass
        self._finish(job, on_done)

    def _finish(self, job: CoverJob, on_done: Callable[[CoverJob], None]) -> None:
        # 无论如何先把闸门松开：早先 runner 里漏了 import threading 崩过一次，
        # 结果 _busy 一直是 True，后面每首歌都被"上一首还在做"挡回去（实测踩过）。
        with self._lock:
            self._busy = False
        if job.final and Path(job.final).is_file():
            logger.info("nanami_cover: 完成 %s（%s）", job.final, job.job_dir)
        else:
            logger.warning("nanami_cover: 没出成品（%s）：%s", job.error or "未知", job.log[-3:])
        try:
            on_done(job)
        except Exception:
            logger.exception("nanami_cover: 完成回调出错")


def _default_python(root: Path) -> Path | None:
    names = ("python.exe", "python") if os.name == "nt" else ("python",)
    for name in names:
        candidate = root / "runtime" / name
        if candidate.is_file():
            return candidate
    return None


def _candidate_app_roots() -> list[Path]:
    """常见位置：环境变量 → 同级目录里带 live/music_cover_pipeline.py 的安装。"""
    roots: list[Path] = []
    for env in ("SHINSEKAI_COVER_APP_ROOT", "SHINSEKAI_COVER_HOME"):
        raw = os.environ.get(env, "").strip()
        if raw:
            roots.append(Path(raw))
    here = Path(__file__).resolve().parents[2]          # plugins/<pkg> → 项目根
    # 同级目录先看：通常是"旧的那个装好依赖的安装"。本项目自己放最后——
    # 2.6.0 里也有 live/music_cover_pipeline.py，但它的 runtime 没装 torch/UVR/RVC（实测）。
    try:
        for sibling in sorted(here.parent.iterdir()):
            if sibling.is_dir() and sibling != here:
                roots.append(sibling)
    except OSError:
        pass
    roots.append(here)
    return roots


def _no_window() -> dict[str, Any]:
    if os.name != "nt":
        return {}
    return {"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)}


def wants_original_pitch(text: str) -> bool:
    """用户是不是明确要「原调」——那就别动音高。"""
    return bool(_PITCH_OFF_RE.search(str(text or "")))


def _looks_like_path(text: str) -> bool:
    """「唱这首 D:/music/x.mp3」——带路径分隔符 + 音频后缀，就当本地文件。"""
    body = str(text or "").strip()
    if not body or not any(sep in body for sep in ("/", "\\")):
        return False
    return Path(body).suffix.lower() in {
        ".wav", ".mp3", ".flac", ".m4a", ".aac", ".ogg", ".opus", ".wma",
    }


def sing_query_of(text: str) -> str | None:
    """从用户这句话里取"要唱的歌"；不是点歌就 None。

    「唱一首《千本樱》吧」→ 千本樱
    「给我来首 群青」→ 群青
    「你会唱歌吗」→ None
    """
    body = str(text or "").strip()
    if not body:
        return None
    local = _LOCAL_RE.search(body)
    if local:
        return local.group(1).strip()
    match = _SING_RE.search(body)
    if not match:
        return None
    verb = str(match.group("verb") or "")
    bare = verb in ("唱", "想听")
    if bare and _NOT_SING_RE.search(body):
        return None
    if _NOT_SING_RE.search(body) and not _ORDER_RE.search(body):
        return None
    title = match.group(2).strip(" 　《》「」\"“”")
    if verb == "想听" and title[:1] in ("你", "他", "她", "它", "说"):
        return None       # 「我想听你说…」不是点歌
    # 「恋爱循环 原调」→ 歌名只留歌名，"原调"是要求不是歌名的一部分
    title = re.sub(r"(原调|原\s*key|不要移调|别移调|别降调|不用降|保留原调)", "", title, flags=re.I)
    title = re.sub(r"(吧|呗|好不好|可以吗|啊|呀)$", "", title).strip()
    return title.strip() or None
