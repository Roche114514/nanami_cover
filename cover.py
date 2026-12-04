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
import queue
import re
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable

from . import svc
from .cache_manager import artifact_retention, output_format
from .sep_runner import validate_overlap

try:  # 规范 12：插件日志走 SDK 门面
    from sdk.logging import get_logger as _sdk_get_logger

    logger = _sdk_get_logger(__name__, plugin_id="community.nanami.cover")
except Exception:  # noqa: BLE001  # 子进程/独立运行时没有 sdk
    logger = logging.getLogger(__name__)

# "唱一首 X" / "给我唱 X" / "来首 X" —— 只有在**这一轮用户这句**里出现才算
# 只认"动词 + 量词"的完整形态：唱一首 / 来首 / 点个……
# 早先写成 (?:唱|来|点)(?:一|个|首)? 会把"首"剩进歌名里（"唱一首X" → "首X"）。
# 点歌的动词短语。光有「唱一首」不够——实测用户会说「再唱一遍 雨爱司凤版」「唱雨爱」，
# 这两种以前都不认，表现就是「说了点歌没反应」。
_SING_RE = (
    # 先锁定动词，避免完整点歌短语回退成单字「唱」。
    r"(?=(?P<verb>再唱一遍|再唱一次|唱一遍|唱一次|唱一首|唱首|唱一个|唱个|唱一下|唱唱看"
    r"|来一首|来首|来一段|点一首|点首|点个|点歌|想听|唱))(?P=verb)[^\S\r\n]*"
    r'(?:(?P<quoted>《[^》\r\n]{1,80}》|「[^」\r\n]{1,80}」|"[^"\r\n]{1,80}"|“[^”\r\n]{1,80}”)'
    r'|(?P<unquoted>(?![\s《「“])[^，,》」"”\r\n]{1,60})'
    r'(?=[，,》」"”。！？!?\r\n]|吧|呗|好不好|可以吗|行不行|行吗|好吗|吗|呢|啊|呀|$))'
)
# 本地文件："唱这首 <盘符>:/music/x.mp3" / "把 <盘符>:/music/x.mp3 唱一下"
_LOCAL_RE = r"([A-Za-z]:[\/][^\s，。！？!?\"”」]+?\.(?:wav|mp3|flac|m4a|aac|ogg|opus|wma))"

# 明显不是在点歌（问能力、问好不好听、问原因）
_NOT_SING_RE = (
    r"会唱|能唱|爱唱|喜欢唱|好听|怎么样|为什么|可以吗|会不会|能不能"
    r"|唱得|唱的|唱完|唱着|唱了|唱错|唱跑|唱崩|唱走|唱过|唱什么|唱哪"
    r"|很棒|真棒|太棒|真好|不错"
)
# 带量词的说法本身就够明确，不需要再过一遍否定表；
# 只有光秃秃一个「唱」字时才要求整句没有疑问口径。
# 「原调」「别降调」——用户明确要求保持原曲音高时，这次不移调
_PITCH_OFF_RE = r"原调|原key|原\s*key|不要移调|别移调|别降调|不用降|保留原调"

_ORDER_RE = (
    r"(?:再唱一遍|再唱一次|唱一遍|唱一次|唱一首|唱首|唱一个|唱个|唱一下|唱唱看"
    r"|来一首|来首|来一段|点一首|点首|点个|点歌|想听)"
)



def _harmony_mode(value: Any) -> str:
    text = str(value or "").strip().lower()
    if text in ("off", "triple", "keep"):
        return text
    return "keep"


def _conversion_engine(value: Any, default: str = "svc") -> str:
    engine = str(value or "").strip().lower()
    return engine if engine in ("svc", "rvc") else default


_SVC_KEYS = (
    "conversion_engine", "svc_ref_audio", "svc_steps", "svc_cfg_rate", "svc_f0_clean",
    "svc_mix_mode", "karaoke_model", "svc_python", "svc_repo", "svc_cache_dir",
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


def resolve_alias_overrides(raw: Any) -> list[tuple[str, str]]:
    """返回按配置顺序排列的 (别名, 角色名) 对。"""
    pairs: list[tuple[Any, Any]] = []
    if isinstance(raw, str):
        for entry in re.split(r"[;；\r\n]", raw):
            parts = re.split(r"(=>|->|[=＝:：])", entry, maxsplit=1)
            if len(parts) != 3:
                continue
            left, separator, right = parts
            if separator in (":", "："):
                pairs.extend((alias, left) for alias in re.split(r"[,，、/]", right))
            else:
                pairs.append((left, right))
    elif isinstance(raw, dict):
        for key, value in raw.items():
            if isinstance(value, list):
                pairs.extend((alias, key) for alias in value)
            else:
                pairs.append((key, value))

    return [
        (alias.strip(), name.strip()) for alias, name in pairs
        if isinstance(alias, str) and isinstance(name, str) and alias.strip() and name.strip()
    ]


def parse_singer_aliases(raw: Any) -> dict[str, list[str]]:
    """按正式角色名归组别名。"""
    grouped: dict[str, list[str]] = {}
    for alias, name in dict.fromkeys(resolve_alias_overrides(raw)):
        grouped.setdefault(name, []).append(alias)
    return grouped


def _singer_aliases_text(raw: Any) -> str:
    if isinstance(raw, str):
        return raw.strip()
    return "; ".join(f"{alias}={name}" for alias, name in resolve_alias_overrides(raw))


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
    conversion_engine: str = "svc"
    svc_ref_audio: str = ""
    svc_steps: int = svc.DEFAULT_STEPS
    svc_cfg_rate: float = svc.DEFAULT_CFG_RATE
    svc_f0_clean: bool = True
    svc_mix_mode: str = "auto_loudness"
    karaoke_model: str = "duality_mix"
    svc_python: str = ""
    svc_repo: str = ""
    svc_cache_dir: str = ""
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
    dereverb_model: str = "dereverb_bs_roformer_anvuew_sdr_22.5050.ckpt"
    # 去混响用的模型缓存目录（和 UVR 分离共用）
    model_dir: str = ""
    # 分离（去伴奏）用的模型：留空＝沿用 3_HP-Vocal-UVR（VR 老模型）；
    # 填 Roformer 名＝走 audio-separator（人声 SDR 12.6 vs 8–9，明显更干净）
    separator_model: str = "vocals_mel_band_roformer.ckpt"
    sep_overlap: int = 2
    # 和声处理：keep = 三轨分离（原曲伴唱不换声直接混入成品）；triple = 三轨丢弃伴唱；off = 老链路
    harmony_mode: str = "keep"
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
    artifact_retention: str = "final_only"
    output_format: str = "wav"
    # 完成时她说的话；{title} 会被换成歌名
    done_speech: str = "唱好了……《{title}》。你听着。"
    # 实时歌词：播放时显示在主对话框，聊天期间自动让位到立绘气泡
    lyrics_enabled: bool = True
    lyrics_hold_seconds: float = 6.5
    lyrics_chat_cooldown: float = 8.0
    singer_aliases: str = ""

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
            singer_aliases=_singer_aliases_text(raw.get("singer_aliases")),
            app_root=str(raw.get("app_root") or "").strip(),
            runner_python=str(raw.get("runner_python") or "").strip(),
            source=source,
            pick_index=max(0, min(7, int(raw.get("pick_index", base.pick_index) or 0))),
            skip_uvr=_skip_flag(raw, "uvr", "skip_uvr", base.skip_uvr),
            skip_rvc=_skip_flag(raw, "rvc", "skip_rvc", base.skip_rvc),
            conversion_engine=_conversion_engine(raw.get("conversion_engine")),
            svc_ref_audio=str(raw.get("svc_ref_audio") or "").strip(),
            svc_steps=int(svc.bounded_number(raw.get("svc_steps"), base.svc_steps, 10, 50)),
            svc_cfg_rate=svc.bounded_number(raw.get("svc_cfg_rate"), base.svc_cfg_rate, 0, 1.5),
            svc_f0_clean=bool(raw.get("svc_f0_clean", base.svc_f0_clean)),
            svc_mix_mode="fixed_gain" if raw.get("svc_mix_mode") == "fixed_gain" else base.svc_mix_mode,
            karaoke_model=str(raw.get("karaoke_model") or "").strip() or base.karaoke_model,
            svc_python=str(raw.get("svc_python") or "").strip(),
            svc_repo=str(raw.get("svc_repo") or "").strip(),
            svc_cache_dir=str(raw.get("svc_cache_dir") or "").strip(),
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
            sep_overlap=validate_overlap(raw.get("sep_overlap")),
            harmony_mode=_harmony_mode(raw.get("harmony_mode", base.harmony_mode)),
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
            artifact_retention=artifact_retention(raw.get("artifact_retention")),
            output_format=output_format(raw.get("output_format")),
            done_speech=str(raw.get("done_speech") or base.done_speech),
            lyrics_enabled=bool(raw.get("lyrics_enabled", base.lyrics_enabled)),
            lyrics_hold_seconds=svc.bounded_number(raw.get("lyrics_hold_seconds"), base.lyrics_hold_seconds, 2.0, 20.0),
            lyrics_chat_cooldown=svc.bounded_number(raw.get("lyrics_chat_cooldown"), base.lyrics_chat_cooldown, 1.0, 30.0),
        )


class SettingsStore:
    """按 mtime 重新读 settings.yaml；读坏了继续用手上这份。"""

    def __init__(self, path: Path) -> None:
        self._path = path
        self._mtime = -1
        self._settings = CoverSettings()
        self._lock = threading.Lock()

    def get(self) -> CoverSettings:
        with self._lock:
            return self._reload()

    def _reload(self) -> CoverSettings:
        try:
            mtime = self._path.stat().st_mtime_ns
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
        with self._lock:
            self._save(values)

    def _save(self, values: dict[str, Any]) -> None:
        path = self._path
        try:
            text = path.read_text(encoding="utf-8")
        except OSError:
            text = ""
        lines = text.splitlines()
        patch = _flatten_settings(values)
        for positive, negative in (("uvr", "skip_uvr"), ("rvc", "skip_rvc"), ("deecho", "skip_deecho")):
            if negative in patch and any(line.startswith(f"{positive}:") for line in lines):
                patch[positive] = not patch[negative]
        for key, value in patch.items():
            if key == "singer_aliases":
                value = _singer_aliases_text(value)
            lines = _set_scalar(lines, key, _yaml_scalar(value), replace_block=key == "singer_aliases")
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
        try:
            temporary.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
        self._mtime = -1
        logger.info("nanami_cover: 设置已保存 %s", path)


# 设置页能写的顶层键。嵌套段（mind: 之类）一律不碰。
_SETTING_KEYS: tuple[str, ...] = (
    "enabled",
    "character_name",
    "singer_aliases",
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
    "artifact_retention",
    "output_format",
    "done_speech",
    "player_volume",
    "player_autoplay",
    "separator_model",
    "sep_overlap",
    "harmony_mode",
    "dereverb_model",
    "play_channel",
    "lyrics_enabled",
    "lyrics_hold_seconds",
    "lyrics_chat_cooldown",
    *_SVC_KEYS,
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


def _set_scalar(lines: list[str], key: str, rendered: str, *, replace_block: bool = False) -> list[str]:
    """替换顶层 `key: value`，保留缩进与行尾注释；没有这个键就追加到最后。"""
    pattern = r"^(\s*)" + re.escape(key) + r":(\s*)(.*)$"
    block_indent = min(
        (len(line) - len(line.lstrip()) for line in lines if line.strip() and not line.lstrip().startswith("#")),
        default=0,
    ) if replace_block else 0
    for index, line in enumerate(lines):
        found = re.match(pattern, line)
        if not found or (replace_block and len(found.group(1)) != block_indent):
            continue
        tail = found.group(3)
        comment = ""
        quoted = re.match(r"""(?:"(?:[^"\\]|\\.)*"|'(?:[^']|'')*')""", tail)
        hash_at = tail.find(" #", quoted.end() if quoted else 0)
        if tail.startswith("#"):
            comment = f" {tail}"
        elif hash_at >= 0:
            comment = tail[hash_at:]
        end = index + 1
        indent = found.group(1)
        if replace_block:
            # 手写的别名映射或多行字符串在保存时换成单个标量。
            for offset in range(end, len(lines)):
                child = lines[offset].lstrip()
                if not child or child.startswith("#"):
                    continue
                if len(lines[offset]) - len(child) <= len(indent):
                    break
                end = offset + 1
        lines[index:end] = [f"{indent}{key}: {rendered}{comment}"]
        return lines
    lines.append(f"{' ' * block_indent}{key}: {rendered}")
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
    dereverb_model: str = "dereverb_bs_roformer_anvuew_sdr_22.5050.ckpt"
    # 去混响用的模型缓存目录（和 UVR 分离共用）
    model_dir: str = ""
    # 分离（去伴奏）用的模型：留空＝沿用 3_HP-Vocal-UVR（VR 老模型）；
    # 填 Roformer 名＝走 audio-separator（人声 SDR 12.6 vs 8–9，明显更干净）
    separator_model: str = "vocals_mel_band_roformer.ckpt"
    sep_overlap: int = 2
    # 和声处理：keep = 三轨保留原曲和声直接混入；triple = 三轨丢弃伴唱；off = 老链路
    harmony_mode: str = "keep"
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
    lyrics_path: str = ""
    singer: str = ""
    artifact_retention: str = "final_only"
    output_format: str = "wav"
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
    conversion_engine: str = "svc"
    svc_ref_audio: str = ""
    svc_steps: int = svc.DEFAULT_STEPS
    svc_cfg_rate: float = svc.DEFAULT_CFG_RATE
    svc_f0_clean: bool = True
    svc_mix_mode: str = "auto_loudness"
    karaoke_model: str = "duality_mix"
    svc_python: str = ""
    svc_repo: str = ""
    svc_cache_dir: str = ""
    bypass_cache: bool = False

    @property
    def title(self) -> str:
        if self.title_hint:
            return self.title_hint
        if self.job_dir:
            return Path(self.job_dir).name.rsplit("_", 1)[0]
        return self.query


class CoverRunner:
    """跑流水线；同一时刻只允许一首（省显存，也免得用户听不清哪首是哪首）。

    进程模型（0.6 起）：插件里留**一个常驻的重活 worker**（`runner.py --serve`），
    一首接一首地喂给它。以前是"每首歌起一个新进程"，而光 import
    torch / audio_separator / rvc_python 就要 12～25 秒，一首歌白等好几次；
    现在 import 只付一次，模型仍然一个阶段一个（跑完就卸，8GB 卡上别硬塞）。
    worker 死了（OOM / 被超时杀掉）下一首会自动重起。
    """

    def __init__(self, settings_provider: Callable[[], CoverSettings], *, script: Path | None = None) -> None:
        self._settings = settings_provider
        # 跑流水线的脚本；默认用插件自带那份，自测时换成假的
        self._script = Path(script) if script else (Path(__file__).resolve().parent / "runner.py")
        self._lock = threading.Lock()
        self._busy = False
        self._last_error = ""
        self._deps_ok: bool | None = None
        self._deps_config: CoverSettings | None = None
        self._chosen: tuple[Path, Path] | None = None
        self._chosen_config: CoverSettings | None = None
        # 常驻 worker：进程、输出队列、流水号
        self._worker: subprocess.Popen | None = None
        self._worker_key: tuple | None = None
        self._worker_lock = threading.Lock()
        self._lines: "queue.Queue[str | None]" = queue.Queue()
        self._seq = 0

    # ── 环境探测 ────────────────────────────────────────────────────────
    def candidates(self, cfg: CoverSettings | None = None) -> list[tuple[Path, Path]]:
        """所有"看起来能跑"的 (解释器, app_root)，按优先级排序。"""
        cfg = cfg or self._settings()
        roots: list[Path] = []
        if cfg.app_root:
            roots.append(Path(cfg.app_root).expanduser().resolve())
        if cfg.conversion_engine == "svc":
            roots.append(svc.INSTALL_ROOT.resolve())
        else:
            roots.extend(_candidate_app_roots())
        out: list[tuple[Path, Path]] = []
        seen: set[tuple[str, str]] = set()
        for root in roots:
            is_svc_install = cfg.conversion_engine == "svc" and root == svc.INSTALL_ROOT.resolve()
            if not is_svc_install and not (root / "live" / "music_cover_pipeline.py").is_file():
                continue
            executables: list[Path | None] = []
            if cfg.conversion_engine == "svc":
                executables.append(svc.resolve_svc_python(cfg.svc_python, root))
            executables.append(svc.rooted_path(cfg.runner_python, root) if cfg.runner_python else _default_python(root))
            for exe in executables:
                if not exe or not exe.is_file():
                    continue
                key = (str(exe).lower(), str(root).lower())
                if key not in seen:
                    seen.add(key)
                    out.append((exe, root))
        return out

    def invalidate_cache(self) -> None:
        with self._lock:
            self._deps_ok = None
            self._deps_config = None
            self._chosen = None
            self._chosen_config = None

    def resolve_runner(self, cfg: CoverSettings | None = None) -> tuple[Path | None, Path | None]:
        """→ (解释器, app_root)。优先返回**依赖探测通过**的那个（结果缓存）。"""
        cfg = cfg or self._settings()
        with self._lock:
            chosen = self._chosen if self._chosen_config == cfg else None
        if chosen is not None:
            return chosen
        candidates = self.candidates(cfg)
        if not candidates:
            return None, None
        for python, root in candidates:
            ok, _detail = self._probe_deps(python, root, cfg)
            if ok:
                with self._lock:
                    self._chosen = (python, root)
                    self._chosen_config = cfg
                logger.info("nanami_cover: 用 %s 跑流水线（%s）", python, root)
                return python, root
        # 一个都不行：返回第一个，好让报错落到具体那个解释器上
        return candidates[0]

    def _probe_deps(self, python: Path, root: Path, cfg: CoverSettings | None = None) -> tuple[bool, str]:
        cfg = cfg or self._settings()
        if cfg.conversion_engine == "rvc" and not cfg.skip_rvc:
            code = "import audio_separator, rvc_python, torch; print('ok')"
            timeout = 180
        else:
            modules = ("numpy", "scipy") if cfg.skip_uvr and cfg.skip_deecho else ("audio_separator", "torch")
            code = ("from importlib.util import find_spec; "
                    f"missing = [name for name in {modules!r} if find_spec(name) is None]; "
                    "print('缺少依赖: ' + ', '.join(missing) if missing else 'ok')")
            timeout = 5
        try:
            done = subprocess.run(
                [str(python), "-B", "-X", "utf8", "-c", code], cwd=str(root), capture_output=True,
                env=svc.python_environment(python, root),
                text=True, encoding="utf-8", errors="replace", timeout=timeout, **_no_window(),
            )
            if done.returncode == 0 and "ok" in done.stdout.splitlines():
                return True, ""
            return False, (done.stderr or done.stdout or "").strip()[-300:]
        except Exception as exc:  # noqa: BLE001
            return False, f"{type(exc).__name__}: {exc}"

    def check_deps(self, *, force: bool = False) -> tuple[bool, str]:
        """那个解释器能不能 import 三件套。结果缓存（第一次问要几秒）。"""
        cfg = self._settings()
        with self._lock:
            if self._deps_ok is not None and self._deps_config == cfg and not force:
                return self._deps_ok, self._last_error
        python, root = self.resolve_runner(cfg)
        if python is None or root is None:
            self._deps_ok = False
            self._last_error = "找不到能跑翻唱流水线的解释器（settings 里的 app_root / runner_python）"
            return False, self._last_error
        ok, detail = self._probe_deps(python, root, cfg)
        if ok and cfg.conversion_engine == "svc" and not cfg.skip_rvc:
            svc_root = svc.rooted_path(cfg.app_root, svc.INSTALL_ROOT) if cfg.app_root else svc.INSTALL_ROOT
            probe = svc.probe_svc_env(cfg, svc_root)
            ok = probe["python_ok"] and probe["repo_ok"]
            detail = "" if ok else probe["detail"]
        with self._lock:
            self._deps_ok = ok
            self._last_error = detail
            self._deps_config = cfg
        if not ok:
            logger.warning("nanami_cover: 依赖自检没过（%s）：%s", python, detail)
        return ok, detail

    def prewarm(self) -> None:
        """提前起好常驻 worker，让 torch / rvc_python 在后台先完成 import。"""
        cfg = self._settings()
        python, root = self.resolve_runner(cfg)
        if python is None or root is None:
            return
        try:
            with self._worker_lock:
                self._ensure_worker(python, root, cfg, lambda text: logger.debug("nanami_cover(prewarm): %s", text))
        except Exception as exc:  # noqa: BLE001
            logger.debug("nanami_cover: 后台预热常驻进程跳过：%s", exc)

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
        conversion_engine: str = "",
        svc_ref_audio: str | None = None,
        bypass_cache: bool = False,
        settings_snapshot: CoverSettings | None = None,
    ) -> tuple[bool, str]:
        cfg = settings_snapshot or self._settings()
        cfg = replace(
            cfg, conversion_engine=_conversion_engine(conversion_engine, cfg.conversion_engine),
            svc_ref_audio=cfg.svc_ref_audio if svc_ref_audio is None else svc_ref_audio,
            skip_rvc=cfg.skip_rvc if skip_rvc is None else skip_rvc,
        )
        query = str(query or "").strip()
        if not query:
            return False, "没说要唱哪首"
        with self._lock:
            if self._busy:
                return False, "上一首还在做"
            self._busy = True
        python, root = self.resolve_runner(cfg)
        if python is None or root is None:
            with self._lock:
                self._busy = False
            return False, "这台机器上没找到能跑流水线的解释器"

        job = CoverJob(
            query=query,
            source=(source or cfg.source),
            pick_index=cfg.pick_index if pick_index is None else pick_index,
            skip_uvr=cfg.skip_uvr,
            skip_rvc=cfg.skip_rvc,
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
            sep_overlap=cfg.sep_overlap,
            harmony_mode=cfg.harmony_mode,
            singer=cfg.character_name,
            artifact_retention=cfg.artifact_retention,
            output_format=cfg.output_format,
            bypass_cache=bypass_cache,
            **{key: getattr(cfg, key) for key in _SVC_KEYS},
        )
        job.work_dir = work_dir
        thread = threading.Thread(target=self._run, args=(job, python, root, cfg, on_done, on_log),
                                  name="nanami-cover", daemon=True)
        thread.start()
        return True, f"开始做《{query}》"

    def _run(self, job: CoverJob, python: Path, root: Path, cfg: CoverSettings,
             on_done: Callable[[CoverJob], None], on_log: Callable[[str], None] | None = None) -> None:
        request = {
            "query": job.query, "source": job.source, "pick_index": job.pick_index,
            "singer": job.singer, "artifact_retention": job.artifact_retention,
            "output_format": job.output_format,
            "skip_uvr": job.skip_uvr, "skip_rvc": job.skip_rvc,
            "model": job.model, "index": job.index,
            "vocal_gain": job.vocal_gain, "skip_deecho": job.skip_deecho,
            "dereverb_model": job.dereverb_model, "model_dir": job.model_dir,
            "separator_model": job.separator_model,
            "sep_overlap": job.sep_overlap,
            "harmony_mode": job.harmony_mode,
            **{key: getattr(job, key) for key in _SVC_KEYS},
            "svc_app_root": str(svc.rooted_path(cfg.app_root, svc.INSTALL_ROOT) if cfg.app_root else svc.INSTALL_ROOT),
            "index_rate": job.index_rate, "work_dir": job.work_dir,
            "pitch_mode": job.pitch_mode, "pitch_target": job.pitch_target,
            "pitch_max_shift": job.pitch_max_shift,
            "pitch_max_down": job.pitch_max_down, "pitch_max_up": job.pitch_max_up,
        }
        logger.info("nanami_cover: 开始 %r（source=%s, skip_rvc=%s）", job.query, job.source, job.skip_rvc)
        deadline = time.time() + cfg.timeout

        def log_line(text: str) -> None:
            job.log.append(text)
            logger.info("nanami_cover: %s", text)
            if on_log is not None:
                try:
                    on_log(text)
                except Exception:  # noqa: BLE001
                    logger.exception("nanami_cover: on_log 回调出错")

        try:
            job_id = self._submit_to_worker(python, root, cfg, request, job, log_line)
            if job_id is None:
                raise RuntimeError(job.error or "没能把任务交给常驻进程")
            self._read_job_output(job_id, job, log_line, deadline)
        except subprocess.TimeoutExpired:
            job.error = f"超时（>{int(cfg.timeout)}s）"
            self._kill_worker()
        except Exception as exc:  # noqa: BLE001
            job.error = job.error or f"{type(exc).__name__}: {exc}"
        self._finish(job, on_done)

    # ── 常驻 worker ────────────────────────────────────────────────────
    def _submit_to_worker(self, python: Path, root: Path, cfg: CoverSettings, request: dict,
                          job: CoverJob, log_line: Callable[[str], None]) -> int | None:
        """把请求写进常驻进程；连不上就重起一个。返回这次的请求号。"""
        with self._worker_lock:
            for attempt in (1, 2):
                proc = self._ensure_worker(python, root, cfg, log_line)
                self._seq += 1
                job_id = self._seq
                try:
                    assert proc.stdin is not None
                    proc.stdin.write(json.dumps({"op": "cover", "id": job_id, "request": request},
                                                ensure_ascii=False) + "\n")
                    proc.stdin.flush()
                    return job_id
                except (BrokenPipeError, OSError) as exc:
                    # 常驻进程在两次任务之间悄悄死了：这一首重起一个再发一次
                    logger.warning("nanami_cover: 常驻进程不在了（%s），重起一个重试", exc)
                    self._kill_worker()
                    if attempt == 2:
                        raise RuntimeError(f"常驻进程起不来或写不进去：{exc}") from exc
        return None

    def _ensure_worker(self, python: Path, root: Path, cfg: CoverSettings,
                       log_line: Callable[[str], None]) -> subprocess.Popen:
        cache = None
        if cfg.conversion_engine == "svc":
            svc_root = svc.rooted_path(cfg.app_root, svc.INSTALL_ROOT) if cfg.app_root else svc.INSTALL_ROOT
            cache = svc.resolve_svc_cache(cfg.svc_cache_dir, svc_root)
        key = (python, root, cfg.conversion_engine, cache)
        proc = self._worker
        if proc is not None and proc.poll() is None and self._worker_key == key:
            return proc
        if proc is not None:
            self._kill_worker()
        logger.info("nanami_cover: 起常驻重活进程（%s）", python)
        started = time.time()
        env = svc.python_environment(python, root)
        if cache is not None:
            env.update(svc.cache_environment(cache))
        proc = subprocess.Popen(
            [str(python), "-B", str(self._script), "--app-root", str(root), "--serve", "--engine", cfg.conversion_engine],
            cwd=str(root), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, encoding="utf-8", errors="replace", bufsize=1, env=env,
            **_no_window(),
        )
        self._worker = proc
        self._worker_key = key
        self._lines = queue.Queue()
        self._start_reader(proc)
        self._start_stderr_drain(proc)
        # 等 ready：说明路径、cwd、协议都通了（import 是之后在后台预热的）。
        # 中途要是先冒出别的行（比如某个库的欢迎语），当日志记下来继续等。
        deadline = time.time() + 300
        while True:
            try:
                first = self._lines.get(timeout=max(0.5, deadline - time.time()))
            except queue.Empty:
                self._kill_worker()
                raise RuntimeError("常驻进程 300 秒都没回话") from None
            if first is None:
                self._kill_worker()
                raise RuntimeError("常驻进程起来就退出了（看日志里的 worker stderr）")
            text = first.strip()
            if not text:
                continue
            try:
                payload = json.loads(text)
            except ValueError:
                payload = {}
            if str(payload.get("type") or "") == "ready":
                logger.info("nanami_cover: 常驻进程就绪（pid=%s，进程内推理=%s，%.1fs）",
                            payload.get("pid"), payload.get("inproc"), time.time() - started)
                return proc
            log_line(text)
            if time.time() > deadline:
                self._kill_worker()
                raise RuntimeError("常驻进程一直没发 ready")

    def _start_reader(self, proc: subprocess.Popen) -> None:
        """专用线程读 stdout：主线程按 deadline 取，不会被 readline 卡死。"""
        lines = self._lines

        def pump() -> None:
            assert proc.stdout is not None
            try:
                for raw in proc.stdout:
                    lines.put(raw)
            except Exception:  # noqa: BLE001
                logger.debug("nanami_cover: 读常驻进程输出失败", exc_info=True)
            finally:
                lines.put(None)   # EOF：进程没了

        threading.Thread(target=pump, name="nanami-worker-reader", daemon=True).start()

    def _start_stderr_drain(self, proc: subprocess.Popen) -> None:
        """stderr 必须有人读：audio-separator 的 tqdm 刷的是 stderr，
        64 KB 管道灌满会把子进程卡死在 write 上（以前踩过）。"""
        def drain() -> None:
            assert proc.stderr is not None
            try:
                for raw in proc.stderr:
                    line = raw.rstrip("\r\n")
                    if not line.strip():
                        continue
                    # 进度条一行能刷几百次，只留"有信息量"的
                    if "%|" in line or "\r" in line:
                        continue
                    logger.info("nanami_cover(worker): %s", line[-400:])
            except Exception:  # noqa: BLE001
                logger.debug("nanami_cover: 读常驻进程 stderr 失败", exc_info=True)

        threading.Thread(target=drain, name="nanami-worker-stderr", daemon=True).start()

    def _read_job_output(self, job_id: int, job: CoverJob, log_line: Callable[[str], None],
                         deadline: float) -> None:
        """收这一首的输出，直到 done / error / 进程死掉 / 超时。"""
        while True:
            remain = deadline - time.time()
            if remain <= 0:
                self._kill_worker()
                raise subprocess.TimeoutExpired("runner", 0)
            try:
                raw = self._lines.get(timeout=min(1.0, max(0.1, remain)))
            except queue.Empty:
                if self._worker is not None and self._worker.poll() is not None:
                    job.error = f"流水线进程退出（退出码 {self._worker.returncode}）"
                    self._kill_worker()
                    return
                continue
            if raw is None:
                code = self._worker.returncode if self._worker is not None else "?"
                job.error = job.error or f"流水线进程退出（退出码 {code}）"
                self._kill_worker()
                return
            line = raw.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except ValueError:
                log_line(line)
                continue
            if not isinstance(payload, dict):
                continue
            owner = payload.get("id")
            kind = str(payload.get("type") or "")
            if owner != "" and owner is not None and owner != job_id:
                # 别的任务的尾巴 / 预热线程的话：记一笔就好，别混进这一首
                if kind == "log":
                    logger.info("nanami_cover(worker): %s", str(payload.get("text") or "")[:200])
                continue
            if kind == "log":
                log_line(str(payload.get("text") or ""))
            elif kind == "done":
                job.final = str(payload.get("final") or "")
                job.job_dir = str(payload.get("job_dir") or "")
                return
            elif kind == "error":
                job.error = str(payload.get("message") or "未知错误")
                return

    def _kill_worker(self) -> None:
        proc = self._worker
        self._worker = None
        self._worker_key = None
        if proc is None:
            return
        try:
            if proc.stdin is not None and not proc.stdin.closed:
                proc.stdin.close()
        except Exception:  # noqa: BLE001
            pass
        try:
            proc.kill()
        except Exception:  # noqa: BLE001
            pass
        logger.info("nanami_cover: 常驻重活进程已停")

    def stop(self) -> None:
        """插件卸载/会话结束时可调：把常驻进程收掉。"""
        with self._worker_lock:
            self._kill_worker()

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
    return bool(re.search(_PITCH_OFF_RE, str(text or ""), re.I))


def _looks_like_path(text: str) -> bool:
    """「唱这首 <盘符>:/music/x.mp3」——带路径分隔符 + 音频后缀，就当本地文件。"""
    body = str(text or "").strip()
    if not body or not any(sep in body for sep in ("/", "\\")):
        return False
    return Path(body).suffix.lower() in {
        ".wav", ".mp3", ".flac", ".m4a", ".aac", ".ogg", ".opus", ".wma",
    }


def character_aliases(name: str, *, extra_aliases: tuple[str, ...] | list[str] = ()) -> list[str]:
    """为角色名生成用于点歌识别的别名表（含分段简称、英文缩写和 2 字前缀）。"""
    raw = str(name or "").strip()
    out: list[str] = []
    if raw:
        out.append(raw)
        parts = [p.strip() for p in re.split(r"[·・\s_\-]+", raw) if len(p.strip()) >= 2]
        out.extend(parts)
        for token in re.findall(r"[A-Za-z][A-Za-z0-9._-]*[A-Za-z0-9]", raw):
            if len(token) >= 2:
                out.append(token)
            compact = re.sub(r"[._-]+", "", token)
            if len(compact) >= 3:
                out.append(compact)
        if not any(sep in raw for sep in ("·", "・", " ")) and 3 <= len(raw) <= 4:
            if all("\u4e00" <= ch <= "\u9fff" for ch in raw):
                out.append(raw[:2])
    for alias in extra_aliases:
        item = str(alias or "").strip()
        if len(item) >= 2:
            out.append(item)
            compact = re.sub(r"[._-]+", "", item)
            if len(compact) >= 3 and compact.isascii():
                out.append(compact)
    deduped: list[str] = []
    seen: set[str] = set()
    for item in out:
        key = item.casefold()
        if item and key not in seen:
            seen.add(key)
            deduped.append(item)
    return deduped


def match_character_name(hint: str, roster: list[dict[str, Any]] | tuple[dict[str, Any], ...]) -> str:
    """按别名表把口语里的称呼匹配回规范角色名（优先当前会话在场角色）。"""
    raw = str(hint or "").strip()
    if not raw or not roster:
        return ""
    key = raw.casefold()
    best: tuple[int, int, str] | None = None
    for entry in roster:
        canonical = str(entry.get("name") or "").strip()
        if not canonical:
            continue
        in_session = 1 if entry.get("in_session") else 0
        aliases = entry.get("aliases") or ()
        for alias in aliases:
            a_str = str(alias or "").strip()
            if not a_str:
                continue
            a_low = a_str.casefold()
            if key == a_low:
                score = (in_session, 1000 + len(a_str), canonical)
                if best is None or score > best:
                    best = score
    return best[2] if best is not None else ""


def _sorted_roster_aliases(roster: list[dict[str, Any]] | tuple[dict[str, Any], ...]) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str, int]] = []
    for entry in roster:
        canonical = str(entry.get("name") or "").strip()
        if not canonical:
            continue
        in_session = 1 if entry.get("in_session") else 0
        for alias in entry.get("aliases") or ():
            a_str = str(alias or "").strip()
            if a_str:
                pairs.append((a_str, canonical, in_session))
    pairs.sort(key=lambda item: (item[2], len(item[0])), reverse=True)
    return [(a, c) for a, c, _ in pairs]


_SINGER_PRE_VERB = r"(?:让|请|叫|由|换|轮到|该|交给)"
_SINGER_LEAD_FILLER = (
    r"(?:[,，:：、\s]|你|您|也|再|先|快|顺便|一起|接着|继续|重新|换你|"
    r"来|去|帮我|给我|替我|帮忙|麻烦|可以|能不能|能|可不可以|要不要|试着|试试){0,6}"
)
_SINGER_TAIL_FILLER = r"(?:也|再|先|来|去|帮我|给我|替我|一起|接着|继续){0,4}"
_SING_VERB_LOOKAHEAD = (
    r"(?:再唱一遍|再唱一次|唱一遍|唱一次|唱一首|唱首|唱一个|唱个|唱一下|唱唱看"
    r"|来一首|来首|来一段|点一首|点首|点个|点歌|想听|唱)"
)


def parse_sing_request(
    text: str,
    roster: list[dict[str, Any]] | tuple[dict[str, Any], ...] = (),
) -> tuple[str | None, str]:
    """从用户话里同时拆出「歌名/路径」和「指定由谁来唱」。

    支持：
      - 「让爱尔奎特唱恋爱循环」 / 「请七海唱一首《千本樱》」
      - 「爱尔奎特，来首群青」 / 「点一首千本樱让爱尔奎特唱」
      - 「爱尔奎特也唱一下ぴ」 / 「让爱尔奎特也唱一首ぴ」
      - 「让爱尔奎特唱这首 <盘符>:/music/a.wav」
    """
    body = str(text or "").strip()
    if not body:
        return None, ""

    matched_singer = ""
    aliases = _sorted_roster_aliases(roster) if roster else []
    initial = re.search(_SING_RE, body)
    quoted_start, quoted_end = initial.span("quoted") if initial else (-1, -1)

    local = re.search(_LOCAL_RE, body, re.I)
    if local and not quoted_start <= local.start() < quoted_end:
        if aliases:
            prefix_text = body[:local.start()]
            suffix_text = body[local.end():]
            for alias, canonical in aliases:
                if re.search(rf"(?:{_SINGER_PRE_VERB})?\s*{re.escape(alias)}\s*{_SINGER_TAIL_FILLER}", prefix_text + " " + suffix_text, re.I):
                    matched_singer = canonical
                    break
        return local.group(1).strip(), matched_singer

    cleaned_body = body
    if aliases:
        alias_alt = "|".join(re.escape(a) for a, _ in aliases)
        # 1) 后置点名：「点一首千本樱让爱尔奎特唱」「唱一首恋爱循环，请七海唱」
        tail_body = re.search(
            rf"[，,\s]*{_SINGER_PRE_VERB}\s*(?P<who>{alias_alt})\s*{_SINGER_TAIL_FILLER}"
            r"\s*唱(?:一下|一遍|一次|一首)?\s*(?:吧|呗|好不好|可以吗|吗)?[。！？!?]*$",
            cleaned_body,
            re.I,
        )
        if tail_body and re.search(_ORDER_RE, cleaned_body[:tail_body.start()]):
            matched_singer = match_character_name(tail_body.group("who"), roster)
            cleaned_body = cleaned_body[:tail_body.start()].strip()
        else:
            # 2) 前置点名：「让爱尔奎特唱…」「爱尔奎特也唱一下…」「请七海帮我来首…」
            lead = re.search(
                rf"(?:{_SINGER_PRE_VERB}\s*)?(?P<who>{alias_alt})\s*{_SINGER_LEAD_FILLER}(?={_SING_VERB_LOOKAHEAD})",
                cleaned_body[:quoted_start] if quoted_start >= 0 else cleaned_body,
                re.I,
            )
            if lead:
                matched_singer = match_character_name(lead.group("who"), roster)
                cleaned_body = (cleaned_body[:lead.start()] + cleaned_body[lead.end():]).strip()

    match = initial if cleaned_body == body else re.search(_SING_RE, cleaned_body)
    if not match:
        return None, ""
    verb = match.group("verb")
    bare = verb in ("唱", "想听")
    quoted = match.group("quoted")
    guard_text = (
        cleaned_body[:match.start("quoted")] + " " + cleaned_body[match.end("quoted"):]
        if quoted else cleaned_body
    )
    if re.search(_NOT_SING_RE, guard_text) and (bare or not re.search(_ORDER_RE, guard_text)):
        return None, ""
    if quoted:
        return (quoted[1:-1], matched_singer) if quoted[1:-1].strip() else (None, "")

    title = match.group("unquoted").strip()
    if verb == "想听" and title[:1] in ("你", "他", "她", "它", "说"):
        return None, ""       # 「我想听你说…」不是点歌

    if aliases and not matched_singer:
        tail = re.search(
            rf"[，,\s]*{_SINGER_PRE_VERB}\s*(?P<who>{alias_alt})\s*{_SINGER_TAIL_FILLER}\s*(?:唱(?:一下|一遍|一次|一首|吧|吗)?)?$",
            title,
            re.I,
        )
        if tail:
            matched_singer = match_character_name(tail.group("who"), roster)
            title = title[:tail.start()].rstrip()

    # 「恋爱循环 原调」→ 歌名只留歌名，"原调"是要求不是歌名的一部分
    title = re.sub(_PITCH_OFF_RE, "", title, flags=re.I).strip()
    title = re.sub(r"(?:吧|呗|好不好|可以吗|行不行|行吗|好吗|吗|呢|啊|呀)+\s*[。！？!?]*$", "", title).rstrip()
    # 假名标题保留句号，ASCII 感叹号可直接作为歌名的一部分。
    sentence_end = "！？?" if re.search(r"[\u3041-\u30fa]", title) else "。！？?"
    title = title.rstrip(sentence_end).rstrip()
    return (title, matched_singer) if title else (None, "")


def sing_query_of(text: str) -> str | None:
    """从用户这句话里取"要唱的歌"；不是点歌就 None。

    「唱一首《千本樱》吧」→ 千本樱
    「给我来首 群青」→ 群青
    「你会唱歌吗」→ None
    """
    return parse_sing_request(text, ())[0]
