"""One-click portable SVC runtime & weights setup via ModelScope."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import threading
import time
import zipfile
from copy import deepcopy
from pathlib import Path
from typing import Any, Callable

import requests

from . import downloads, svc

try:  # 规范 12：插件日志走 SDK 门面
    from sdk.logging import get_logger as _sdk_get_logger

    logger = _sdk_get_logger(__name__, plugin_id="community.nanami.cover")
except Exception:  # noqa: BLE001  # 子进程/独立运行时没有 sdk
    logger = logging.getLogger(__name__)

MODELSCOPE_SVC_REPO = "Roche233/nanami-cover-svc"
MODELSCOPE_SVC_BASE = f"https://modelscope.cn/models/{MODELSCOPE_SVC_REPO}/resolve/master"

RUNTIME_TASK_ID = "svc:runtime"
WEIGHT_TASK_PREFIX = "svc:weight:"
DEFAULT_SEP_MODEL = "vocals_mel_band_roformer.ckpt"
DEFAULT_DEREVERB_MODEL = "dereverb_bs_roformer_anvuew_sdr_22.5050.ckpt"

# Built-in fallback manifest synced with tools/nanami/pack_svc_bundle.py.
# Remote manifest.json from ModelScope overrides this when reachable.
_DEFAULT_MANIFEST: dict[str, Any] = {
    "schema_version": 1,
    "repo_id": MODELSCOPE_SVC_REPO,
    "bundle_version": "cu124-v1",
    "runtime": {
        "filename": "svc_runtime_win_cu124_v1.zip",
        "remote_path": "runtime/svc_runtime_win_cu124_v1.zip",
        "size": 2902281331,
        "uncompressed_bytes": 5563192748,
        "file_count": 39700,
        "sha256": "9711a0ddd8b34b0207afe1054dcf43c98e065b180030a4293535b9645ebe464b",
        "version": "cu124-v1",
    },
    "weights": [
        {
            "group": "seed_vc",
            "label": "Seed-VC 主模型（DiT 44.1 kHz）",
            "repo": "Plachta/Seed-VC",
            "revision": "257283f9f41585055e8f858fba4fd044e5caed6e",
            "total_bytes": 820867902,
            "files": [
                {
                    "filename": "config_dit_mel_seed_uvit_whisper_base_f0_44k.yml",
                    "remote_path": "weights/Plachta--Seed-VC/config_dit_mel_seed_uvit_whisper_base_f0_44k.yml",
                    "size": 2408,
                    "sha256": "ff86f343b08c2def405f075022eeb10dafba23c4eda36d151010f4ca6d7a1a0a",
                },
                {
                    "filename": "DiT_seed_v2_uvit_whisper_base_f0_44k_bigvgan_pruned_ft_ema_v2.pth",
                    "remote_path": "weights/Plachta--Seed-VC/DiT_seed_v2_uvit_whisper_base_f0_44k_bigvgan_pruned_ft_ema_v2.pth",
                    "size": 820865494,
                    "sha256": "42aef93ffe65857c840d270252fa040f7ba04514945ec460f3ac1ac2a96de684",
                },
            ],
        },
        {
            "group": "bigvgan",
            "label": "BigVGAN v2 声码器（44.1 kHz）",
            "repo": "nvidia/bigvgan_v2_44khz_128band_512x",
            "revision": "95a9d1dcb12906c03edd938d77b9333d6ded7dfb",
            "total_bytes": 489042694,
            "files": [
                {
                    "filename": "config.json",
                    "remote_path": "weights/nvidia--bigvgan_v2_44khz_128band_512x/config.json",
                    "size": 1403,
                    "sha256": "65b7f487bfaf15256056a75f6667ef5f640214c981922a111927873705ea4ddb",
                },
                {
                    "filename": "bigvgan_generator.pt",
                    "remote_path": "weights/nvidia--bigvgan_v2_44khz_128band_512x/bigvgan_generator.pt",
                    "size": 489041291,
                    "sha256": "d9fe7ec6bd0b44ed9d66973d5012d8181c1570b01e5c72df51973e241dccd357",
                },
            ],
        },
        {
            "group": "whisper",
            "label": "Whisper-small 语义编码器",
            "repo": "openai/whisper-small",
            "revision": "973afd24965f72e36ca33b3055d56a652f456b4d",
            "total_bytes": 967182037,
            "files": [
                {
                    "filename": "config.json",
                    "remote_path": "weights/openai--whisper-small/config.json",
                    "size": 1967,
                    "sha256": "e6a2b489da1b5aed65a8eb8d1e7466fa867ad5643a8bc138ba708bd56b2875c4",
                },
                {
                    "filename": "preprocessor_config.json",
                    "remote_path": "weights/openai--whisper-small/preprocessor_config.json",
                    "size": 184990,
                    "sha256": "9b5cd03a36fbb8a627c64d98a5b5b126ead95a77720723944487311f0110b666",
                },
                {
                    "filename": "model.safetensors",
                    "remote_path": "weights/openai--whisper-small/model.safetensors",
                    "size": 966995080,
                    "sha256": "1d7734884874f1a1513ed9aa760a4f8e97aaa02fd6d93a3a85d27b2ae9ca596b",
                },
            ],
        },
        {
            "group": "rmvpe",
            "label": "RMVPE 音高提取器",
            "repo": "lj1995/VoiceConversionWebUI",
            "revision": "e6d0c1a17da07c33557852f9dfa2bd44cc75737d",
            "total_bytes": 181184272,
            "files": [
                {
                    "filename": "rmvpe.pt",
                    "remote_path": "weights/lj1995--VoiceConversionWebUI/rmvpe.pt",
                    "size": 181184272,
                    "sha256": "6d62215f4306e3ca278246188607209f09af3dc77ed4232efdd069798c4ec193",
                },
            ],
        },
        {
            "group": "campplus",
            "label": "CAMPPlus 音色编码器",
            "repo": "funasr/campplus",
            "revision": "e4b6ede7ce16997aff4ae69fbca1f0175e2afede",
            "total_bytes": 28036335,
            "files": [
                {
                    "filename": "campplus_cn_common.bin",
                    "remote_path": "weights/funasr--campplus/campplus_cn_common.bin",
                    "size": 28036335,
                    "sha256": "3388cf5fd3493c9ac9c69851d8e7a8badcfb4f3dc631020c4961371646d5ada8",
                },
            ],
        },
    ],
}

_MANIFEST_CACHE: tuple[float, dict[str, Any]] | None = None
_MANIFEST_LOCK = threading.Lock()
_SHA_CACHE: dict[tuple[str, int, int], str] = {}
_SETUP_LOCK = threading.Lock()
_SETUP_CACHE: dict = {}


def invalidate_setup_cache() -> None:
    with _SETUP_LOCK:
        _SETUP_CACHE.clear()


def _cached_sha256(path: Path) -> str:
    try:
        st = path.stat()
    except OSError:
        return ""
    key = (str(path), st.st_size, st.st_mtime_ns)
    hit = _SHA_CACHE.get(key)
    if hit is not None:
        return hit
    h = hashlib.sha256()
    try:
        with path.open("rb") as stream:
            while chunk := stream.read(2 * 1024 * 1024):
                h.update(chunk)
    except OSError:
        return ""
    digest = h.hexdigest().lower()
    _SHA_CACHE[key] = digest
    return digest


def _link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def scan_gpt_sovits_reusable(
    app_root: Path,
    manifest: dict[str, Any],
    required_sep_models: list[str],
    *,
    force: bool = False,
) -> dict[str, Any]:
    """Scan installed GPT-SoVITS folders for strictly SHA-256 compatible reusable assets."""
    gsv_dirs = svc.discover_gpt_sovits_dirs(app_root)
    key = Path(app_root), tuple(gsv_dirs), json.dumps(manifest.get("weights", ()), sort_keys=True), tuple(required_sep_models)
    with _SETUP_LOCK:
        cached = _SETUP_CACHE.get(key)
        if (not force and cached and time.monotonic() < cached[0]
                and all(svc._stat_signature(p) == sig for p, sig in cached[1].items())):
            return deepcopy(cached[2])
        watched = {}
        result = _scan_gpt_sovits_reusable(gsv_dirs, manifest, required_sep_models, watched)
        _SETUP_CACHE[key] = time.monotonic() + 30, watched, result
        return deepcopy(result)


def _scan_gpt_sovits_reusable(gsv_dirs, manifest, required_sep_models, watched):
    if not gsv_dirs:
        return {
            "found": False,
            "dirs": [],
            "reusable_weights": [],
            "reusable_sep": [],
            "reusable_bytes": 0,
            "ffmpeg": "",
            "ref_count": 0,
            "incompatible": [],
            "summary": "",
        }

    # Build lookup maps for wanted files
    weight_targets: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = {}
    for group in manifest.get("weights", ()):
        for fmeta in group.get("files", ()):
            weight_targets.setdefault(str(fmeta["filename"]).casefold(), []).append((group, fmeta))

    sep_wanted_files: dict[str, tuple[str, str]] = {}
    for model in required_sep_models:
        sha = str(downloads._CATALOG_SHA256.get(model) or "").lower()
        if sha:
            sep_wanted_files[model.casefold()] = (model, sha)
        for asset_name, _urls in downloads.resolve_model_files(model):
            asha = str(downloads._CATALOG_SHA256.get(asset_name) or "").lower()
            if asha:
                sep_wanted_files[asset_name.casefold()] = (asset_name, asha)

    matched_weights: dict[tuple[str, str], dict[str, Any]] = {}
    matched_sep: dict[str, dict[str, Any]] = {}
    incompatible: list[str] = []
    ffmpeg_found = ""
    ref_count = 0

    for gsv in gsv_dirs:
        ff = gsv / "runtime" / ("ffmpeg.exe" if os.name == "nt" else "ffmpeg")
        watched[ff] = svc._stat_signature(ff)
        if not ffmpeg_found and ff.is_file():
            ffmpeg_found = str(ff)
        refs_dir = gsv / "refs"
        watched[refs_dir] = svc._stat_signature(refs_dir)
        if refs_dir.is_dir():
            ref_count += len([p for p in refs_dir.glob("*") if p.is_file() and p.suffix.lower() == ".wav"])

        # Only scan model/weights folders (never crawl runtime/Lib/site-packages)
        search_dirs = [
            gsv / "tools" / "uvr5" / "uvr5_weights",
            gsv / "GPT_SoVITS" / "pretrained_models",
            gsv / "data" / "models" / "uvr_models",
        ]
        for sdir in search_dirs:
            watched[sdir] = svc._stat_signature(sdir)
            for folder, _, names in os.walk(sdir):
                directory = Path(folder)
                watched[directory] = svc._stat_signature(directory)
                for name in names:
                    low = name.casefold()
                    if low not in weight_targets and low not in sep_wanted_files:
                        continue
                    cand = directory / name
                    watched[cand] = svc._stat_signature(cand)
                    if not cand.is_file():
                        continue
                    if low in weight_targets:
                        try:
                            csize = cand.stat().st_size
                        except OSError:
                            continue
                        for group, fmeta in weight_targets[low]:
                            key = (group["group"], fmeta["filename"])
                            if key in matched_weights:
                                continue
                            exp_size = int(fmeta.get("size") or 0)
                            exp_sha = str(fmeta.get("sha256") or "").lower()
                            if exp_size and csize != exp_size:
                                incompatible.append(f"{cand.name}（规格不同，已跳过）")
                                continue
                            if exp_sha and _cached_sha256(cand) == exp_sha:
                                matched_weights[key] = {
                                    "group": group["group"],
                                    "repo": group["repo"],
                                    "revision": group["revision"],
                                    "filename": fmeta["filename"],
                                    "src": str(cand),
                                    "size": csize,
                                }
                    if low in sep_wanted_files and low not in matched_sep:
                        canonical, exp_sha = sep_wanted_files[low]
                        if _cached_sha256(cand) == exp_sha:
                            matched_sep[low] = {
                                "filename": canonical,
                                "src": str(cand),
                                "size": cand.stat().st_size,
                            }
                        else:
                            incompatible.append(f"{cand.name}（版本/量化不同，已跳过）")

    reusable_weights = list(matched_weights.values())
    reusable_sep = list(matched_sep.values())
    reusable_bytes = sum(x["size"] for x in reusable_weights) + sum(x["size"] for x in reusable_sep)
    incompatible = list(dict.fromkeys(incompatible))

    parts = []
    if reusable_weights or reusable_sep:
        parts.append(f"可复用 {len(reusable_weights) + len(reusable_sep)} 个模型文件（省 {reusable_bytes / 1024**2:.0f} MB）")
    if ffmpeg_found:
        parts.append("可复用自带 FFmpeg")
    if ref_count:
        parts.append(f"发现 {ref_count} 段参考音频")
    if not parts:
        summary = f"已检测 GPT-SoVITS（{gsv_dirs[0].name}），未发现与 SVC 44.1 kHz 完全兼容的权重"
    else:
        summary = f"已检测 GPT-SoVITS（{gsv_dirs[0].name}）：" + "、".join(parts)

    return {
        "found": True,
        "dirs": [str(d) for d in gsv_dirs],
        "reusable_weights": reusable_weights,
        "reusable_sep": reusable_sep,
        "reusable_bytes": reusable_bytes,
        "ffmpeg": ffmpeg_found,
        "ref_count": ref_count,
        "incompatible": incompatible,
        "summary": summary,
    }


def import_reusable_from_gpt_sovits(
    app_root: Path,
    cache_dir: Path,
    uvr_model_dir: Path,
    manifest: dict[str, Any],
    required_sep_models: list[str],
) -> dict[str, Any]:
    """Hardlink/copy SHA-256 verified files from GPT-SoVITS before downloading."""
    scan = scan_gpt_sovits_reusable(app_root, manifest, required_sep_models)
    imported_files: list[str] = []
    saved_bytes = 0
    touched_groups: set[str] = set()

    for item in scan["reusable_weights"]:
        repo_dir = cache_dir / "hf" / "hub" / ("models--" + item["repo"].replace("/", "--"))
        dst = repo_dir / "snapshots" / item["revision"] / item["filename"]
        if not dst.is_file() or dst.stat().st_size != item["size"]:
            try:
                _link_or_copy(Path(item["src"]), dst)
                imported_files.append(item["filename"])
                saved_bytes += int(item["size"])
                touched_groups.add(item["group"])
            except OSError as exc:
                logger.warning("nanami_cover: 复用 GPT-SoVITS 权重失败 %s：%s", item["filename"], exc)

    # Write refs/main for any group whose files are now all present
    for group in manifest.get("weights", ()):
        if group["group"] not in touched_groups:
            continue
        repo_dir = cache_dir / "hf" / "hub" / ("models--" + group["repo"].replace("/", "--"))
        snap_dir = repo_dir / "snapshots" / group["revision"]
        if all((snap_dir / f["filename"]).is_file() for f in group.get("files", ())):
            refs_file = repo_dir / "refs" / "main"
            refs_file.parent.mkdir(parents=True, exist_ok=True)
            refs_file.write_text(group["revision"], encoding="utf-8")

    for item in scan["reusable_sep"]:
        dst = uvr_model_dir / item["filename"]
        if not dst.is_file() or dst.stat().st_size != item["size"]:
            try:
                _link_or_copy(Path(item["src"]), dst)
                imported_files.append(item["filename"])
                saved_bytes += int(item["size"])
            except OSError as exc:
                logger.warning("nanami_cover: 复用 GPT-SoVITS 分离模型失败 %s：%s", item["filename"], exc)

    invalidate_setup_cache()
    return {"imported": imported_files, "saved_bytes": saved_bytes, "scan": scan}


def is_setup_task(task_id: str) -> bool:
    name = str(task_id or "").strip()
    return name == RUNTIME_TASK_ID or name.startswith(WEIGHT_TASK_PREFIX)


def get_manifest(*, allow_remote: bool = False) -> dict[str, Any]:
    global _MANIFEST_CACHE
    if not allow_remote:
        with _MANIFEST_LOCK:
            return _MANIFEST_CACHE[1] if _MANIFEST_CACHE else _DEFAULT_MANIFEST
    now = time.monotonic()
    with _MANIFEST_LOCK:
        if _MANIFEST_CACHE and now - _MANIFEST_CACHE[0] < 300:
            return _MANIFEST_CACHE[1]
    url = f"{MODELSCOPE_SVC_BASE}/manifest.json"
    try:
        with requests.Session() as session:
            session.trust_env = False
            resp = session.get(url, timeout=4.0, headers={"User-Agent": "nanami-cover/1.0"})
            if resp.status_code == 200:
                payload = resp.json()
                if isinstance(payload, dict) and isinstance(payload.get("runtime"), dict) and isinstance(payload.get("weights"), list):
                    with _MANIFEST_LOCK:
                        _MANIFEST_CACHE = (now, payload)
                    return payload
    except Exception as exc:  # noqa: BLE001
        logger.debug("nanami_cover: 拉取远程 SVC manifest 失败，沿用内建清单（%s）", exc)
    return _DEFAULT_MANIFEST


def install_base_dir(app_root: Path) -> Path:
    return (Path(app_root).resolve() / svc.MODEL_ROOT).resolve()


def _weight_group_ready(repo: Path | None, cache_dir: Path, group: dict[str, Any]) -> bool:
    files = svc.CHECKPOINTS.get(group["repo"])
    if not files:
        files = tuple(item["filename"] for item in group.get("files", ()))
    return svc.cached_snapshot(repo, cache_dir, group["repo"], files) is not None


def _sep_model_ready(model_name: str, model_dirs: list[str], state_fn: Callable[[str, list[str]], dict[str, Any]]) -> bool:
    return state_fn(model_name, model_dirs).get("state") == "ok"


def _preferred_ref_source(app_root: Path, *, catalog=None) -> str:
    sources = svc.list_ref_source_dirs(app_root, catalog=catalog)
    if not sources:
        return ""
    for item in sources:
        if "nanami" in str(item.get("value", "")).lower():
            return str(item["value"])
    return str(sources[0]["value"])


def try_auto_build_default_ref(app_root: Path, *, save_ref: Callable[[str], None] | None = None) -> dict[str, Any] | None:
    """Automatically synthesize a ~9s default reference WAV if none exists yet."""
    existing = svc.default_ref_audio(app_root)
    if existing is not None:
        return {"path": str(existing), "created": False}
    source_rel = _preferred_ref_source(app_root)
    if not source_rel:
        return None
    if not svc.resolve_ffmpeg(app_root=app_root):
        return None
    try:
        source_path = svc.rooted_path(source_rel, app_root)
        name = "nanami_ref_9s" if source_path.name.lower() == "nanami" else f"{source_path.name}_ref_9s"
        result = svc.build_reference_audio(source_path, Path(app_root) / svc.REF_ROOT, name=name)
        rel = svc.display_path(result["path"], app_root)
        if save_ref is not None:
            save_ref(rel)
        return {**result, "rel_path": rel, "created": True}
    except Exception as exc:  # noqa: BLE001
        logger.warning("nanami_cover: 自动合成默认参考干声失败：%s", exc)
        return None


def inspect_setup(
    cfg: Any,
    app_root: Path,
    model_dirs: list[str],
    *,
    model_state_fn: Callable[[str, list[str]], dict[str, Any]],
    force: bool = False,
    catalog: svc.ReferenceCatalog | None = None,
) -> dict[str, Any]:
    app_root = Path(app_root).resolve()
    manifest = get_manifest(allow_remote=False)
    catalog = catalog if catalog is not None else svc.reference_catalog(app_root)
    probe = svc.probe_svc_env(cfg, app_root, force=force, catalog=catalog)
    base_dir = install_base_dir(app_root)
    cache_dir = Path(probe["cache_dir"])
    repo_path = Path(probe["repo"]) if probe.get("repo") else None

    runtime_ok = bool(probe["python_ok"] and probe["repo_ok"] and probe["ffmpeg_ok"])
    runtime_task = downloads.task(RUNTIME_TASK_ID)
    runtime_running = runtime_task is not None and runtime_task.running

    missing_weight_groups = []
    ready_weight_count = 0
    missing_repos = set(probe["missing_checkpoints"])
    for group in manifest["weights"]:
        ready = (group["repo"] not in missing_repos if group["repo"] in svc.CHECKPOINTS
                 else _weight_group_ready(repo_path, cache_dir, group))
        if ready:
            ready_weight_count += 1
        else:
            missing_weight_groups.append(group)
    total_weights = len(manifest["weights"])
    weights_ok = len(missing_weight_groups) == 0

    sep_model = str(getattr(cfg, "separator_model", "") or "").strip() or DEFAULT_SEP_MODEL
    dereverb_model = str(getattr(cfg, "dereverb_model", "") or "").strip() or DEFAULT_DEREVERB_MODEL
    required_sep = [m for m in dict.fromkeys((sep_model, dereverb_model)) if m]
    missing_sep = [m for m in required_sep if not _sep_model_ready(m, model_dirs, model_state_fn)]
    sep_ok = len(missing_sep) == 0

    ref_ok = bool(probe["ref_ok"])
    default_ref_source = _preferred_ref_source(app_root, catalog=catalog)
    can_auto_ref = (not ref_ok) and bool(default_ref_source)

    gpu = probe.get("gpu") or svc.probe_gpu()
    disk = svc.disk_status(base_dir)
    gsv_scan = scan_gpt_sovits_reusable(app_root, manifest, required_sep, force=force)

    missing_bytes = 0
    missing_labels: list[str] = []
    if not runtime_ok:
        missing_bytes += int(manifest["runtime"].get("size") or 0)
        missing_labels.append("SVC 绿色运行环境")
    for group in missing_weight_groups:
        missing_bytes += int(group.get("total_bytes") or 0)
        missing_labels.append(group["label"])
    if not sep_ok:
        # Approximate size for missing separator/dereverb models
        for m in missing_sep:
            missing_bytes += 205 * 1024 * 1024 if "dereverb_bs_roformer" in m else 913 * 1024 * 1024
            missing_labels.append(m)

    runtime_parts = []
    if not probe["python_ok"]:
        runtime_parts.append("缺 Python 依赖")
    if not probe["repo_ok"]:
        runtime_parts.append("缺 Seed-VC")
    if not probe["ffmpeg_ok"]:
        runtime_parts.append("缺 ffmpeg")

    if runtime_ok:
        runtime_detail = "Python 3.11 + CUDA + Seed-VC + FFmpeg 已就绪"
    elif runtime_running:
        runtime_detail = "正在下载/部署绿色运行环境…"
    else:
        runtime_detail = "未就绪（" + "、".join(runtime_parts) + "）"

    if weights_ok:
        weights_detail = f"全部 {total_weights}/{total_weights} 组权重已就绪"
    else:
        weights_detail = f"已就绪 {ready_weight_count}/{total_weights} 组（缺 {len(missing_weight_groups)} 组）"

    if sep_ok:
        sep_detail = f"默认分离与去混响已就绪（{len(required_sep)}/{len(required_sep)}）"
    else:
        sep_detail = f"缺少 {len(missing_sep)} 个模型（" + "、".join(missing_sep) + "）"

    if ref_ok:
        dur = float(probe.get("ref_duration_s") or 0.0)
        ref_name = Path(probe["ref_path"]).stem if probe.get("ref_path") else "已选"
        ref_detail = f"{ref_name}（{dur:.1f} 秒）" if dur else ref_name
    elif can_auto_ref:
        ref_detail = f"尚未生成（一键配置时将自动从 {default_ref_source} 合成 9 秒干声）"
    else:
        ref_detail = "尚未配置，请在下方「换声引擎与音色」选择或合成参考干声"

    checks = [
        {
            "id": "gpu",
            "title": "NVIDIA 显卡与显存",
            "ok": bool(gpu.get("ok")),
            "level": "ok" if gpu.get("ok") else "bad",
            "detail": str(gpu.get("detail") or ""),
        },
        {
            "id": "disk",
            "title": "磁盘空间与安装盘",
            "ok": bool(disk.get("ok")),
            "level": "ok" if disk.get("ok") else ("warn" if not disk.get("is_c_drive") else "bad"),
            "detail": str(disk.get("detail") or ""),
        },
        {
            "id": "runtime",
            "title": "SVC 绿色运行环境",
            "ok": runtime_ok,
            "level": "ok" if runtime_ok else "warn",
            "detail": runtime_detail,
        },
        {
            "id": "weights",
            "title": "Seed-VC 基础权重",
            "ok": weights_ok,
            "level": "ok" if weights_ok else "warn",
            "detail": weights_detail,
        },
        {
            "id": "sep_models",
            "title": "分离与去混响模型",
            "ok": sep_ok,
            "level": "ok" if sep_ok else "warn",
            "detail": sep_detail,
        },
        {
            "id": "reference",
            "title": "默认参考干声",
            "ok": ref_ok,
            "level": "ok" if ref_ok else "warn",
            "detail": ref_detail,
        },
    ]

    active_ids = set(downloads.running_models())
    setup_running = any(is_setup_task(tid) or tid in required_sep for tid in active_ids)
    overall_ready = bool(runtime_ok and weights_ok and sep_ok and ref_ok)

    return {
        "overall_ready": overall_ready,
        "any_running": setup_running,
        "install_root": str(base_dir),
        "cache_dir": str(cache_dir),
        "missing_count": len(missing_labels),
        "missing_bytes": missing_bytes,
        "missing_labels": missing_labels,
        "missing_sep_models": missing_sep,
        "missing_weight_groups": [g["group"] for g in missing_weight_groups],
        "runtime_ok": runtime_ok,
        "weights_ok": weights_ok,
        "sep_ok": sep_ok,
        "ref_ok": ref_ok,
        "can_auto_ref": can_auto_ref,
        "default_ref_source": default_ref_source,
        "repo_id": MODELSCOPE_SVC_REPO,
        "gpt_sovits": gsv_scan,
        "probe": probe,
        "checks": checks,
    }


def _safe_extract_zip(zip_path: Path, staging_dir: Path, transfer: Any, *,
                      label: str = "SVC 运行环境", percent_from: float = 0.0, percent_to: float = 100.0) -> int:
    if staging_dir.exists():
        shutil.rmtree(staging_dir, ignore_errors=True)
    staging_dir.mkdir(parents=True, exist_ok=True)
    staging_resolved = staging_dir.resolve()
    total_written = 0
    with zipfile.ZipFile(zip_path, "r") as zf:
        members = zf.infolist()
        total_members = len(members)
        total_bytes = max(1, sum(info.file_size for info in members))
        last_report = 0.0

        def report(index: int, *, force: bool = False) -> None:
            nonlocal last_report
            now = time.monotonic()
            if force or now - last_report >= 0.35:
                fraction = min(1.0, total_written / total_bytes)
                pct = percent_from + fraction * (percent_to - percent_from)
                transfer.set_status(f"正在解压 {label}（{fraction:.0%}，{index}/{total_members} 文件）…", percent=pct)
                last_report = now

        for index, info in enumerate(members, start=1):
            transfer.check()
            target = (staging_dir / info.filename).resolve()
            if not target.is_relative_to(staging_resolved):
                raise ValueError(f"压缩包包含非法路径：{info.filename}")
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info, "r") as src, target.open("wb") as dst:
                    while block := src.read(1024 * 1024):
                        transfer.check()
                        dst.write(block)
                        total_written += len(block)
                        report(index)
            report(index, force=index == total_members)
    return total_written


def _swap_dir(staging_sub: Path, final_dir: Path) -> None:
    backup = final_dir.with_name(final_dir.name + ".old")
    if backup.exists():
        shutil.rmtree(backup, ignore_errors=True)
    moved_old = False
    try:
        if final_dir.exists():
            os.replace(final_dir, backup)
            moved_old = True
        os.replace(staging_sub, final_dir)
    except Exception:
        if moved_old and not final_dir.exists() and backup.exists():
            try:
                os.replace(backup, final_dir)
            except OSError:
                pass
        raise
    if backup.exists():
        shutil.rmtree(backup, ignore_errors=True)


def _start_runtime_task(
    app_root: Path,
    manifest: dict[str, Any],
    *,
    save_ref: Callable[[str], None] | None = None,
    on_ready: Callable[[], None] | None = None,
) -> bool:
    rt = manifest["runtime"]
    filename = str(rt["filename"])
    remote_path = str(rt["remote_path"]).lstrip("/")
    sha = str(rt.get("sha256") or "").strip().lower()
    base_dir = install_base_dir(app_root)
    dl_dir = base_dir / "_downloads"
    urls = [f"{MODELSCOPE_SVC_BASE}/{remote_path}"]

    def post_process(transfer: Any, folder: Path) -> int:
        zip_path = folder / filename
        staging = base_dir / "_staging_runtime"
        transfer.set_status("压缩包校验通过，正在解压 SVC 绿色运行环境…", percent=0.0)
        try:
            extracted_bytes = _safe_extract_zip(zip_path, staging, transfer)
            transfer.check()
            py_exe = staging / "svc_venv" / "python.exe"
            seed_py = staging / "seed-vc" / "inference.py"
            if not py_exe.is_file() or not seed_py.is_file():
                raise ValueError("解压后的运行时包不完整（缺少 svc_venv/python.exe 或 seed-vc/inference.py）")
            transfer.set_status("正在部署运行环境到 data/models/nanami_cover/…", percent=99.0)
            _swap_dir(staging / "svc_venv", base_dir / "svc_venv")
            _swap_dir(staging / "seed-vc", base_dir / "seed-vc")
            marker_src = staging / "svc_runtime_manifest.json"
            if marker_src.is_file():
                shutil.copy2(marker_src, base_dir / "svc_runtime_manifest.json")
            zip_path.unlink(missing_ok=True)
            svc.invalidate_probe_cache()
            invalidate_setup_cache()
            if on_ready is not None:
                on_ready()
            try_auto_build_default_ref(app_root, save_ref=save_ref)
            return extracted_bytes
        finally:
            shutil.rmtree(staging, ignore_errors=True)

    checksums = {filename: sha} if sha else {}
    return downloads.start_custom(
        RUNTIME_TASK_ID,
        dl_dir,
        [(filename, urls)],
        checksums=checksums,
        label="SVC 绿色运行环境（Python 3.11 + CUDA + FFmpeg）",
        timeout=7200.0,
        post_process=post_process,
    )


def _start_weight_group_task(cache_dir: Path, group: dict[str, Any]) -> bool:
    repo = str(group["repo"])
    revision = str(group["revision"])
    repo_dir = cache_dir / "hf" / "hub" / ("models--" + repo.replace("/", "--"))
    snap_dir = repo_dir / "snapshots" / revision
    refs_file = repo_dir / "refs" / "main"
    task_id = f"{WEIGHT_TASK_PREFIX}{group['group']}"

    # Keep small config files first and largest weight file last so progress bar tracks the main weight.
    ordered_files = sorted(group["files"], key=lambda item: int(item.get("size") or 0))
    assets: list[tuple[str, list[str]]] = []
    checksums: dict[str, str] = {}
    for fmeta in ordered_files:
        fname = str(fmeta["filename"])
        rpath = str(fmeta["remote_path"]).lstrip("/")
        ms_url = f"{MODELSCOPE_SVC_BASE}/{rpath}"
        hf_url = f"https://huggingface.co/{repo}/resolve/{revision}/{fname}"
        urls = [ms_url, *downloads._expand_urls([hf_url], None)]
        assets.append((fname, urls))
        sha = str(fmeta.get("sha256") or "").strip().lower()
        if sha:
            checksums[fname] = sha

    def post_process(_transfer: Any, _folder: Path) -> None:
        refs_file.parent.mkdir(parents=True, exist_ok=True)
        refs_file.write_text(revision, encoding="utf-8")

    return downloads.start_custom(
        task_id,
        snap_dir,
        assets,
        checksums=checksums,
        label=str(group.get("label") or repo),
        timeout=7200.0,
        post_process=post_process,
    )


def start_setup(
    cfg: Any,
    app_root: Path,
    model_dirs: list[str],
    *,
    model_state_fn: Callable[[str, list[str]], dict[str, Any]],
    start_sep_models_fn: Callable[[list[str]], list[str]],
    save_ref: Callable[[str], None] | None = None,
    on_runtime_ready: Callable[[], None] | None = None,
    scope: str = "all",
    task_id: str = "",
) -> dict[str, Any]:
    invalidate_setup_cache()
    app_root = Path(app_root).resolve()
    base_dir = install_base_dir(app_root)
    disk = svc.disk_status(base_dir)
    cache_dir = svc.resolve_svc_cache(getattr(cfg, "svc_cache_dir", ""), app_root)

    if disk["is_c_drive"] and disk["free_gb"] < 12.0:
        return {
            "kind": "error",
            "message": f"当前安装目录位于 C 盘且仅剩 {disk['free_gb']:.1f} GB，一键配置需要约 10 GB 空间，请先将程序移到其他盘。",
            "started": [],
            "downloads": downloads.snapshot(),
        }

    manifest = get_manifest(allow_remote=True)
    started: list[str] = []
    notes: list[str] = []

    target_task = str(task_id or "").strip()
    if not target_task and scope in ("all", "weights", "models"):
        sep_model = str(getattr(cfg, "separator_model", "") or "").strip() or DEFAULT_SEP_MODEL
        dereverb_model = str(getattr(cfg, "dereverb_model", "") or "").strip() or DEFAULT_DEREVERB_MODEL
        required_sep = [m for m in dict.fromkeys((sep_model, dereverb_model)) if m]
        uvr_dir = Path(model_dirs[0]) if model_dirs else (app_root / "data" / "models" / "uvr_models")
        reused = import_reusable_from_gpt_sovits(app_root, cache_dir, uvr_dir, manifest, required_sep)
        if reused["imported"]:
            notes.append(
                f"已从 GPT-SoVITS 复用 {len(reused['imported'])} 个兼容文件（省 {reused['saved_bytes'] / 1024**2:.0f} MB）"
            )

    status = inspect_setup(cfg, app_root, model_dirs, model_state_fn=model_state_fn)
    if target_task:
        if target_task == RUNTIME_TASK_ID:
            if _start_runtime_task(app_root, manifest, save_ref=save_ref, on_ready=on_runtime_ready):
                started.append("SVC 绿色运行环境")
        elif target_task.startswith(WEIGHT_TASK_PREFIX):
            gname = target_task[len(WEIGHT_TASK_PREFIX):]
            group = next((g for g in manifest["weights"] if g["group"] == gname), None)
            if group and _start_weight_group_task(cache_dir, group):
                started.append(group["label"])
        else:
            return {
                "kind": "error",
                "message": f"未知的安装任务：{target_task}",
                "started": [],
                "downloads": downloads.snapshot(),
            }
        return {
            "kind": "success" if started else "info",
            "message": ("已重新开始：" + "、".join(started)) if started else "该任务已在下载队列中。",
            "started": started,
            "downloads": downloads.snapshot(),
        }

    want_runtime = scope in ("all", "runtime")
    want_weights = scope in ("all", "weights")
    want_models = scope in ("all", "models")

    if want_runtime and not status["runtime_ok"]:
        if _start_runtime_task(app_root, manifest, save_ref=save_ref, on_ready=on_runtime_ready):
            started.append("SVC 绿色运行环境")

    if want_weights and not status["weights_ok"]:
        missing_groups = set(status["missing_weight_groups"])
        for group in manifest["weights"]:
            if group["group"] in missing_groups:
                if _start_weight_group_task(cache_dir, group):
                    started.append(group["label"])

    if want_models and not status["sep_ok"]:
        sep_started = start_sep_models_fn(list(status["missing_sep_models"]))
        started.extend(sep_started)

    if scope == "all" and not status["ref_ok"] and status["can_auto_ref"]:
        built = try_auto_build_default_ref(app_root, save_ref=save_ref)
        if built and built.get("created"):
            notes.append(f"已自动合成默认参考干声（{built['duration_s']:.1f} 秒）")

    if started:
        msg = f"已启动一键配置（{len(started)} 项，ModelScope 高速多线程下载中）"
        if notes:
            msg += "；" + "；".join(notes)
        return {"kind": "success", "message": msg, "started": started, "downloads": downloads.snapshot()}
    if notes:
        return {"kind": "success", "message": "；".join(notes), "started": [], "downloads": downloads.snapshot()}
    if status["any_running"]:
        return {"kind": "info", "message": "一键配置任务正在下载或解压中，请在上方实时队列查看进度。",
                "started": [], "downloads": downloads.snapshot()}
    if status["overall_ready"]:
        return {"kind": "success", "message": "SVC 翻唱环境已全部就绪，可以直接去点歌啦！",
                "started": [], "downloads": downloads.snapshot()}
    return {"kind": "info", "message": "运行环境与模型均已就绪，请在下方选择或合成一条参考干声即可开唱。",
            "started": [], "downloads": downloads.snapshot()}
