"""One-click installation of the ModelScope TensorRT runtime and models."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import requests

from . import downloads, svc, svc_setup, trt_worker as worker

MODELSCOPE_TRT_REPO = "Roche233/trt_accel"
MODELSCOPE_TRT_BASE = f"https://modelscope.cn/models/{MODELSCOPE_TRT_REPO}/resolve/master"
TASK_ID = "setup:tensorrt"
_DEFAULT_MANIFEST = {'schema_version': 1,
 'repo_id': 'Roche233/trt_accel',
 'bundle_version': 'trt108-v1',
 'profiles': {'ampere_ada': {'label': 'RTX 30/40 系（Ampere / Ada）',
                             'sm_min': 80,
                             'sm_max': 99,
                             'runtime': 'win-cu124-trt10',
                             'supported': True,
                             'precision': 'fp16',
                             'vram_tiers': [{'max_vram_mb': 8192,
                                             'workspace_mb': 1536,
                                             'builder_opt_level': 1},
                                            {'max_vram_mb': 13312,
                                             'workspace_mb': 2560,
                                             'builder_opt_level': 2},
                                            {'max_vram_mb': 999999,
                                             'workspace_mb': 4096,
                                             'builder_opt_level': 3}]},
              'blackwell': {'label': 'RTX 50 系（Blackwell，实验性）',
                            'sm_min': 120,
                            'sm_max': 129,
                            'runtime': 'win-cu128-trt10',
                            'supported': False,
                            'experimental': True,
                            'min_cuda': [12, 8],
                            'min_driver_major': 570,
                            'precision': 'fp16',
                            'vram_tiers': [{'max_vram_mb': 8192,
                                            'workspace_mb': 1536,
                                            'builder_opt_level': 1},
                                           {'max_vram_mb': 13312,
                                            'workspace_mb': 2560,
                                            'builder_opt_level': 2},
                                           {'max_vram_mb': 999999,
                                            'workspace_mb': 4096,
                                            'builder_opt_level': 3}],
                            'note': 'RTX 50 系（sm_120+）提供 CUDA 12.8 / TensorRT 实验性运行库（尚未经作者 50 系真机实测）。需 CUDA '
                                    '12.8 SVC 环境与 R570+ 驱动，可在设置页点击「尝试 50 系实验加速」自行测试，失败会自动回退 PyTorch，不影响翻唱。'}},
 'runtimes': {'win-cu124-trt10': {'filename': 'win-cu124-trt10.zip',
                                  'remote_path': 'runtimes/win-cu124-trt10.zip',
                                  'size': 1858737688,
                                  'sha256': 'd1b75be35a3b81e608c19325e3e3f67241ae4d07311016b8ef3a65ed140baa0f',
                                  'file_count': 312,
                                  'uncompressed_bytes': 2819186152,
                                  'ort_version': '1.21.1',
                                  'trt_version': '10.8.0.43',
                                  'cuda_major': 12,
                                  'python_version': '3.11'},
              'win-cu128-trt10': {'filename': 'win-cu128-trt10.zip',
                                  'remote_path': 'runtimes/win-cu128-trt10.zip',
                                  'size': 1805603582,
                                  'sha256': '579732ab39e587fc3f8fa37c544acd5f02872e443528fd1b5cf9b98182e9e663',
                                  'file_count': 324,
                                  'uncompressed_bytes': 2816342138,
                                  'ort_version': '1.24.4',
                                  'trt_version': '10.9.0.34',
                                  'cuda_major': 12,
                                  'python_version': '3.11'}},
 'models': {'sep': {'component': 'sep',
                    'model': 'vocals_mel_band_roformer.ckpt',
                    'arch': 'mel_band_roformer',
                    'onnx': 'vocals_mel_band_roformer_core_t1101_safe.onnx',
                    'meta': 'vocals_mel_band_roformer_meta.npz',
                    'frames': 1101,
                    'hop': 441,
                    'step': 352800,
                    'max_peak': 0.9,
                    'label': '人声/伴奏分离',
                    'files': [{'filename': 'vocals_mel_band_roformer_core_t1101_safe.onnx',
                               'remote_path': 'onnx/sep/vocals_mel_band_roformer_core_t1101_safe.onnx',
                               'size': 917177339,
                               'sha256': '070a6f32b105c064fdce3d4555412a271da16ed61fd49a1fd22dc19443029482'},
                              {'filename': 'vocals_mel_band_roformer_meta.npz',
                               'remote_path': 'onnx/sep/vocals_mel_band_roformer_meta.npz',
                               'size': 40410,
                               'sha256': '0e6fdc7eeee48af7bc850ef6736b5e3b3ad69857617758527eba6f9bb6dfe691'}]},
            'dereverb': {'component': 'dereverb',
                         'model': 'dereverb_bs_roformer_anvuew_sdr_22.5050.ckpt',
                         'arch': 'bs_roformer',
                         'onnx': 'dereverb_bs_roformer_anvuew_sdr_22_core_t876_safe.onnx',
                         'meta': '',
                         'frames': 876,
                         'hop': 512,
                         'step': 352800,
                         'max_peak': None,
                         'label': '去混响',
                         'files': [{'filename': 'dereverb_bs_roformer_anvuew_sdr_22_core_t876_safe.onnx',
                                    'remote_path': 'onnx/dereverb/dereverb_bs_roformer_anvuew_sdr_22_core_t876_safe.onnx',
                                    'size': 211022906,
                                    'sha256': '5893d1640f3ec39ab98ac98792b4be98951c29b3aca2045e3ac11ad337980c8b'}]}}}
_MANIFEST_CACHE: tuple[float, dict] | None = None
_GPU_CACHE: dict[tuple[Path, Path], tuple[float, dict]] = {}
_PROBE_LOCK = threading.Lock()
_START_LOCK = threading.Lock()
_TOGGLE_LOCK = threading.Lock()


def _platform_ok() -> bool:
    return os.name == "nt" and platform.machine().lower() in ("amd64", "x86_64")


def _asset_valid(entry: dict, remote_path: str) -> bool:
    filename = entry["filename"]
    return (downloads.safe_filename(filename) and entry["remote_path"] == remote_path
            and type(entry["size"]) is int and entry["size"] > 0
            and bool(re.fullmatch(r"[0-9a-f]{64}", entry["sha256"])))


def _manifest_valid(manifest: dict) -> bool:
    try:
        if manifest["schema_version"] != 1 or manifest["repo_id"] != MODELSCOPE_TRT_REPO:
            return False
        profiles = manifest["profiles"]
        for profile in profiles.values():
            if (type(profile["sm_min"]) is not int or type(profile["sm_max"]) is not int
                    or profile["sm_min"] > profile["sm_max"] or type(profile["supported"]) is not bool):
                return False
            experimental = profile.get("experimental", False)
            min_cuda = profile.get("min_cuda")
            min_driver = profile.get("min_driver_major", 0)
            if type(experimental) is not bool or type(min_driver) is not int or min_driver < 0:
                return False
            if "min_cuda" in profile and (type(min_cuda) is not list or len(min_cuda) != 2
                                          or any(type(part) is not int or part <= 0 for part in min_cuda)):
                return False
            runtime = profile.get("runtime", "")
            if (profile["supported"] or (experimental and runtime)) and runtime not in manifest["runtimes"]:
                return False
            if profile.get("precision", "fp16") not in ("fp16", "fp32"):
                return False
            for tier in profile.get("vram_tiers", []):
                if (any(type(tier[key]) is not int for key in ("max_vram_mb", "workspace_mb", "builder_opt_level"))
                        or tier["max_vram_mb"] <= 0 or not 0 < tier["workspace_mb"] <= 65536
                        or not 0 <= tier["builder_opt_level"] <= 5):
                    return False
        for runtime_id, entry in manifest["runtimes"].items():
            if (not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", runtime_id)
                    or entry["filename"] != f"{runtime_id}.zip"
                    or not _asset_valid(entry, f"runtimes/{entry['filename']}")
                    or entry["cuda_major"] != 12 or entry["python_version"] != "3.11"
                    or type(entry["file_count"]) is not int or entry["file_count"] <= 0
                    or type(entry["uncompressed_bytes"]) is not int or entry["uncompressed_bytes"] <= 0
                    or not re.fullmatch(r"\d+(?:\.\d+)+", entry["ort_version"])
                    or not re.fullmatch(r"\d+(?:\.\d+)+", entry["trt_version"])):
                return False
        for component, spec in worker.COMPONENTS.items():
            model = manifest["models"][component]
            if any(model[key] != spec[key] for key in spec if key != "label"):
                return False
            files = {entry["filename"]: entry for entry in model["files"]}
            if len(files) != len(model["files"]) or set(files) != {name for name in (spec["onnx"], spec["meta"]) if name}:
                return False
            if not all(_asset_valid(entry, f"onnx/{component}/{name}") for name, entry in files.items()):
                return False
        return bool(profiles and manifest["runtimes"])
    except (AttributeError, KeyError, TypeError, ValueError):
        return False


def get_manifest(allow_remote: bool = False, *, force: bool = False) -> dict:
    global _MANIFEST_CACHE
    now = time.monotonic()
    with _PROBE_LOCK:
        cached = _MANIFEST_CACHE
    if cached and now < cached[0] and not (allow_remote and force):
        return cached[1]
    if not allow_remote:
        return _DEFAULT_MANIFEST
    try:
        with requests.Session() as client:
            client.trust_env = False
            response = client.get(f"{MODELSCOPE_TRT_BASE}/manifest.json", timeout=4)
            response.raise_for_status()
            remote = response.json()
        manifest = remote if _manifest_valid(remote) else cached[1] if cached else _DEFAULT_MANIFEST
    except (requests.RequestException, ValueError):
        manifest = cached[1] if cached else _DEFAULT_MANIFEST
    with _PROBE_LOCK:
        _MANIFEST_CACHE = (time.monotonic() + 300, manifest)
    return manifest


def _python(cfg, root: Path) -> Path:
    python = svc.resolve_svc_python(getattr(cfg, "svc_python", ""), root)
    runner_python = getattr(cfg, "runner_python", "")
    if python == Path(sys.executable) and runner_python:
        python = svc.resolve_svc_python(runner_python, root)
    return python


def probe_gpu_detail(cfg, root: Path, force: bool = False) -> dict:
    root = Path(root)
    python = _python(cfg, root)
    key = root.resolve(), python
    with _PROBE_LOCK:
        cached = _GPU_CACHE.get(key)
    if not force and cached and time.monotonic() < cached[0]:
        return cached[1].copy()
    gpu = {}
    try:
        if python.is_file() and (python != Path(sys.executable) or sys.version_info[:2] == (3, 11)):
            probe = subprocess.run(
                [str(python), "-B", "-u", str(worker.__file__), "probe"], cwd=root,
                env={**svc.python_environment(python, root), "PYTHONIOENCODING": "utf-8"},
                capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=25,
                **svc._windows_flags(),
            )
            if probe.returncode == 0:
                gpu = json.loads(probe.stdout.splitlines()[-1])["gpu"]
                if gpu.get("runtime_ok"):
                    error = svc._probe_python(python, root, force)
                    if error:
                        gpu.update(runtime_ok=False, detail=error)
    except (OSError, ValueError, KeyError, IndexError, subprocess.SubprocessError):
        pass
    if not gpu.get("ok"):
        fallback = svc.probe_gpu(force=force)
        gpu = {**fallback, "runtime_ok": False, "detail": gpu.get("detail") or (
            "请先配置 Python 3.11 SVC 环境。" if fallback["ok"] else fallback["detail"]
        )}
    with _PROBE_LOCK:
        _GPU_CACHE[key] = (time.monotonic() + (300 if gpu.get("runtime_ok") else 30), gpu)
    return gpu.copy()


def invalidate_probe_cache() -> None:
    with _PROBE_LOCK:
        _GPU_CACHE.clear()


def _profile(gpu: dict, manifest: dict, *, allow_experimental: bool = False) -> dict:
    if not gpu.get("ok") or "major" not in gpu:
        return {"supported": False, "profile": "", "profile_label": "", "runtime": "",
                "experimental": False, "experimental_available": False, "cuda_ok": True, "driver_ok": True,
                "min_cuda": [], "min_driver_major": 0,
                "reason": gpu.get("detail") or "尚未检测到显卡架构。"}
    return worker.select_gpu_profile(
        gpu["name"], gpu["major"], gpu["minor"], gpu["vram_mb"], manifest,
        allow_experimental=allow_experimental, cuda=str(gpu.get("cuda") or ""),
        driver_version=str(gpu.get("driver_version") or ""),
    )


def _asset_matches(path: Path, entry: dict) -> bool:
    try:
        return path.stat().st_size == entry["size"] and svc_setup._cached_sha256(path) == entry["sha256"]
    except OSError:
        return False


def _runtime_matches(base: Path, entry: dict) -> bool:
    marker = worker.read_json(base / "runtime.json")
    return worker.runtime_ready(base) and bool(entry) and marker.get("sha256") == entry["sha256"]


def _asset_plan(root: Path, profile: dict, gpu: dict, manifest: dict, rebuild: bool = False) -> tuple:
    runtime_id = profile["runtime"]
    base = worker.install_dir(root, runtime_id)
    runtime = manifest["runtimes"][runtime_id]
    needs_runtime = not _runtime_matches(base, runtime)
    pending = []
    assets = [runtime] if needs_runtime else []
    for component in worker.COMPONENTS:
        folder = worker.component_dir(root, component, runtime_id)
        missing = [entry for entry in manifest["models"][component]["files"]
                   if not _asset_matches(folder / entry["filename"], entry)]
        marker = worker.read_ready(root, component, runtime_id)
        if (needs_runtime or missing or rebuild
                or not worker.ready(root, gpu, component, runtime_id)
                or any(marker.get(key) != profile.get(key) for key in ("precision", "workspace_mb", "builder_opt_level"))
                or marker.get("trt_version") != runtime["trt_version"]
                or worker.is_blacklisted(root, component, marker.get("gpu_sig"), runtime_id)):
            pending.append(component)
            assets.extend(missing)
    return needs_runtime, pending, assets


def inspect_trt(cfg, root: Path, *, force: bool = False) -> dict:
    root = Path(root)
    gpu = probe_gpu_detail(cfg, root, force)
    active = worker.active_runtime(root)
    installed = worker.read_json(worker.install_dir(root, active) / "manifest.json")
    if not _manifest_valid(installed):
        installed = {}
    active_ready = worker.ready_components(root, gpu, active)
    installed_experimental = bool(active_ready) and (
        any(worker.read_ready(root, component, active).get("experimental") is True for component in active_ready)
        or any(profile.get("runtime") == active and profile.get("experimental") is True
               for profile in installed.get("profiles", {}).values())
    )
    manifest = get_manifest()
    profile = _profile(gpu, manifest, allow_experimental=installed_experimental)
    if not profile["supported"] and installed:
        installed_profile = _profile(gpu, installed, allow_experimental=installed_experimental)
        if installed_profile["runtime"] == active and (installed_profile["supported"] or installed_experimental):
            manifest, profile = installed, installed_profile
    runtime_id = profile["runtime"] or active
    base = worker.install_dir(root, runtime_id)
    supported = _platform_ok() and profile["supported"]
    disabled = (base / "disabled").exists()
    running = TASK_ID in downloads.running_models()
    ready = (active_ready if runtime_id == active else worker.ready_components(root, gpu, runtime_id)) if supported else []
    signature = worker.gpu_signature(gpu)
    blacklisted = [name for name in worker.COMPONENTS if worker.is_blacklisted(root, name, signature, runtime_id)]
    enabled = not disabled and runtime_id == active and bool(set(ready) - set(blacklisted))
    pending = [component for component in worker.COMPONENTS if component not in ready or component in blacklisted]
    estimated = 0
    exp_profile = _profile(gpu, manifest, allow_experimental=True) if profile["experimental_available"] else {}
    can_try_experimental = bool(_platform_ok() and profile["experimental_available"] and exp_profile.get("supported")
                                and gpu.get("runtime_ok") and not running)
    if supported and runtime_id in manifest["runtimes"]:
        _, pending, assets = _asset_plan(root, profile, gpu, manifest)
        estimated = sum(entry["size"] for entry in assets)
    elif can_try_experimental:
        _, pending, assets = _asset_plan(root, exp_profile, gpu, manifest)
        estimated = sum(entry["size"] for entry in assets)
    detail = (profile["reason"] if not profile["supported"] else
              "TensorRT 加速包目前支持 Windows x64。" if not supported else
              gpu.get("detail") if not gpu.get("runtime_ok") else
              "正在部署 TensorRT 加速包。" if running else
              "加速已停用。" if disabled else
              "部分引擎已触发保护，可重建引擎恢复。" if blacklisted else
              "分离与去混响引擎已就绪。" if enabled and not pending else
              "部分引擎已就绪，可继续部署。" if enabled else "可一键安装并构建本机引擎。")
    return {**profile, "supported": supported, "runtime_id": runtime_id, "enabled": enabled, "disabled": disabled,
            "running": running, "ready_components": ready, "pending_components": pending, "blacklisted": blacklisted,
            "estimated_download_bytes": estimated, "repo_id": MODELSCOPE_TRT_REPO, "gpu": gpu,
            "detail": detail, "can_enable": supported and bool(gpu.get("runtime_ok")) and not running,
            "can_try_experimental": can_try_experimental}


def _result(kind: str, message: str) -> dict:
    return {"kind": kind, "message": message, "downloads": downloads.snapshot()}


def disable(root: Path) -> dict:
    with _TOGGLE_LOCK:
        downloads.cancel(TASK_ID)
        base = worker.install_dir(root, worker.active_runtime(root))
        base.mkdir(parents=True, exist_ok=True)
        (base / "disabled").touch()
    return _result("success", "TensorRT 加速已停用。")


def enable(root: Path) -> dict:
    runtime_id = worker.active_runtime(root)
    with _TOGGLE_LOCK:
        if TASK_ID in downloads.running_models():
            return _result("info", "TensorRT 正在部署。")
        if not any(not worker.is_blacklisted(root, name, runtime_id=runtime_id)
                   for name in worker.ready_components(root, runtime_id=runtime_id)):
            return _result("error", "没有可用的 TensorRT 引擎，请先安装或重建。")
        (worker.install_dir(root, runtime_id) / "disabled").unlink(missing_ok=True)
    return _result("success", "TensorRT 加速已启用。")


def _beat(transfer, text: str, percent: float, started: float) -> None:
    elapsed = int(time.monotonic() - started)
    transfer.set_status(f"部署进度：{text}（已用 {elapsed} 秒，可取消）", percent=percent)


def _build(transfer, python: Path, root: Path, env: dict, component: str, runtime_id: str,
           profile_file: Path, percent: float) -> None:
    folder = worker.component_dir(root, component, runtime_id)
    log = folder / "build.log"
    started = time.monotonic()
    label = worker.COMPONENTS[component]["label"]
    command = [str(python), "-B", "-u", str(worker.__file__), "build", "--root", str(root),
               "--component", component, "--profile", str(profile_file)]
    with log.open("w", encoding="utf-8") as stream, subprocess.Popen(
        command, cwd=root, env=env, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
        **svc._windows_flags(),
    ) as process:
        try:
            while process.poll() is None:
                transfer.check()
                if time.monotonic() - started > 1800:
                    raise RuntimeError(f"{label}引擎构建超时")
                _beat(transfer, f"构建 {label} TensorRT 引擎", percent, started)
                time.sleep(1)
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
    if process.returncode or not worker.ready(root, component=component, runtime_id=runtime_id):
        lines = log.read_text(encoding="utf-8", errors="replace").splitlines()
        raise RuntimeError(next((line for line in reversed(lines) if line.strip()), "引擎未就绪")[:250])


def _install(transfer, folder: Path, root: Path, work_dir: Path, python: Path, profile: dict, gpu: dict,
             manifest: dict, needs_runtime: bool, pending: list[str], assets: list[dict]) -> int:
    from .runner import HeavyLock

    runtime_id = profile["runtime"]
    base = worker.install_dir(root, runtime_id)
    runtime = manifest["runtimes"][runtime_id]
    experimental = bool(profile.get("experimental"))
    started = time.monotonic()
    lock = HeavyLock(work_dir / ".heavy.lock", timeout=0)
    while True:
        transfer.check()
        _beat(transfer, "等待合成任务释放 GPU", 2, started)
        try:
            lock.__enter__()
            break
        except RuntimeError:
            if time.monotonic() - started > 900:
                raise RuntimeError("等待 GPU 超时，请在合成任务结束后重试") from None
            time.sleep(1)
    try:
        transfer.set_status("部署进度：核对运行库与模型", percent=5)
        for entry in assets:
            transfer.check()
            if not _asset_matches(folder / entry["filename"], entry):
                raise RuntimeError(f"TensorRT 文件校验失败：{entry['filename']}")
        if needs_runtime:
            archive = folder / runtime["filename"]
            with TemporaryDirectory(prefix="runtime-stage-", dir=base) as directory:
                stage = Path(directory) / "runtime"
                svc_setup._safe_extract_zip(archive, stage, transfer, label="TensorRT 运行库",
                                            percent_from=8, percent_to=38)
                if not worker.runtime_ready(stage):
                    raise RuntimeError("TensorRT 运行库 ZIP 缺少 ONNX Runtime 或 TensorRT DLL")
                (base / "runtime.json").unlink(missing_ok=True)
                for component in worker.COMPONENTS:
                    (worker.component_dir(root, component, runtime_id) / "ready.json").unlink(missing_ok=True)
                for name in ("ort", "trt_libs"):
                    svc_setup._swap_dir(stage / name, base / name)
                worker.write_json(base / "runtime.json", runtime)
            archive.unlink(missing_ok=True)

        env = {**svc.python_environment(python, root), "PYTHONIOENCODING": "utf-8", "NANAMI_COVER_TRT": "1"}
        cache_dir = base / "cache"
        cache_dir.mkdir(exist_ok=True)
        env["CUDA_CACHE_PATH"] = str(cache_dir)
        profile_file = base / "build_profile.json"
        worker.write_json(profile_file, {"profile": profile, "trt_version": runtime["trt_version"], "experimental": experimental,
                                         "gpu_sig": worker.gpu_signature(gpu)})
        errors = []
        for index, component in enumerate(pending):
            transfer.check()
            model_dir = worker.component_dir(root, component, runtime_id)
            model_dir.mkdir(parents=True, exist_ok=True)
            (model_dir / "ready.json").unlink(missing_ok=True)
            for entry in manifest["models"][component]["files"]:
                target = model_dir / entry["filename"]
                if not _asset_matches(target, entry):
                    os.replace(folder / entry["filename"], target)
            # Delete only the current GPU/version cache so rebuilding cannot reuse a stale engine.
            cache = worker.engine_dir(model_dir, gpu, runtime["trt_version"])
            if cache.is_dir() and cache.resolve().is_relative_to(model_dir.resolve() / "engines"):
                shutil.rmtree(cache)
            worker.clear_blacklist(root, component, runtime_id)
            try:
                _build(transfer, python, root, env, component, runtime_id,
                       profile_file, 40 + 50 * index / len(pending))
            except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
                errors.append(f"{worker.COMPONENTS[component]['label']}：{exc}")
                if experimental:
                    worker.record_failure(root, component, worker.gpu_signature(gpu), str(exc), fatal=True,
                                          runtime_id=runtime_id)

        with _TOGGLE_LOCK:
            transfer.check()
            if errors and experimental:
                (base / "disabled").touch()
            elif worker.ready_components(root, gpu, runtime_id):
                worker.write_json(base / "manifest.json", manifest)
                worker.write_json(base.parent / "active_runtime.json", {"runtime_id": runtime_id})
                (base / "disabled").unlink(missing_ok=True)
        if errors:
            suffix = "（实验性 50 系加速未通过校验，已自动保持 PyTorch 路径，不影响正常翻唱）" if experimental else ""
            raise RuntimeError("；".join(errors) + suffix)
        return sum(entry["size"] for entry in assets)
    finally:
        lock.__exit__()
        invalidate_probe_cache()


def start(cfg, root: Path, work_dir: Path, *, rebuild: bool = False, experimental: bool = False) -> dict:
    root = Path(root).resolve()
    with _START_LOCK:
        try:
            return _start(cfg, root, Path(work_dir), rebuild, experimental=experimental)
        except (OSError, ValueError, KeyError) as exc:
            return _result("error", f"TensorRT 部署检查失败：{exc}")


def _start(cfg, root: Path, work_dir: Path, rebuild: bool, *, experimental: bool = False) -> dict:
    if not _platform_ok():
        return _result("error", "TensorRT 加速包目前支持 Windows x64 和 NVIDIA 显卡。")
    if TASK_ID in downloads.running_models():
        return _result("info", "TensorRT 正在安装，进度和取消按钮在下载队列中。")
    gpu = probe_gpu_detail(cfg, root)
    profile = _profile(gpu, get_manifest(), allow_experimental=experimental)
    check_remote = (profile["profile"] == "blackwell" or
                    (profile["experimental_available"] and (experimental or worker.experimental_requested())))
    if not profile["supported"] and not (check_remote and gpu.get("runtime_ok")):
        return _result("error", profile["reason"])
    if not gpu.get("runtime_ok"):
        return _result("error", gpu.get("detail") or "请先配置 Python 3.11 SVC 环境。")
    manifest = get_manifest(allow_remote=True)
    profile = _profile(gpu, manifest, allow_experimental=experimental)
    if not profile["supported"]:
        return _result("error", profile["reason"])
    if not _manifest_valid(manifest) or profile["runtime"] not in manifest["runtimes"]:
        return _result("error", "TensorRT 资产清单不完整，请稍后重试。")
    runtime_id = profile["runtime"]
    base = worker.install_dir(root, runtime_id)
    needs_runtime, pending, missing = _asset_plan(root, profile, gpu, manifest, rebuild)
    if not pending:
        with _TOGGLE_LOCK:
            worker.write_json(base.parent / "active_runtime.json", {"runtime_id": runtime_id})
        return enable(root)
    needed_bytes = int((4.5 if needs_runtime else 1.5) * 1024**3)
    if needs_runtime:
        needed_bytes = max(needed_bytes, sum(entry["size"] for entry in missing)
                           + manifest["runtimes"][runtime_id]["uncompressed_bytes"])
    if shutil.disk_usage(root).free < needed_bytes:
        return _result("error", f"磁盘空间不足，需要约 {needed_bytes / 1024**3:.1f} GB 可用空间。")

    bundle_sig = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()[:16]
    dl_dir = base / "downloads" / bundle_sig
    assets = []
    checksums = {}
    for entry in missing:
        name = entry["filename"]
        target = dl_dir / name
        if target.is_file() and not _asset_matches(target, entry):
            target.unlink()
        assets.append((name, [f"{MODELSCOPE_TRT_BASE}/{entry['remote_path']}"]))
        checksums[name] = entry["sha256"]
    python = _python(cfg, root)

    def install(transfer, folder: Path) -> int:
        return _install(transfer, folder, root, work_dir, python, profile, gpu, manifest, needs_runtime, pending, missing)

    started = downloads.start_custom(
        TASK_ID, dl_dir, assets, checksums=checksums, label="TensorRT 加速包（人声分离 + 去混响）",
        timeout=5400.0, post_process=install,
    )
    return _result("success" if started else "info", "TensorRT 安装进度和取消按钮在下载队列中。")
