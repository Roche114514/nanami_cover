"""Managed TensorRT engine build, probing and inference."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import RLock

DEFAULT_RUNTIME_ID = "win-cu124-trt10"
TRT_VERSION = "10.8.0.43"
DEFAULT_COMPONENT = "dereverb"
COMPONENTS = {
    "sep": {
        "component": "sep", "model": "vocals_mel_band_roformer.ckpt",
        "arch": "mel_band_roformer", "onnx": "vocals_mel_band_roformer_core_t1101_safe.onnx",
        "meta": "vocals_mel_band_roformer_meta.npz", "frames": 1101, "hop": 441,
        "step": 352800, "max_peak": 0.9, "label": "人声/伴奏分离",
    },
    "dereverb": {
        "component": "dereverb", "model": "dereverb_bs_roformer_anvuew_sdr_22.5050.ckpt",
        "arch": "bs_roformer", "onnx": "dereverb_bs_roformer_anvuew_sdr_22_core_t876_safe.onnx",
        "meta": "", "frames": 876, "hop": 512, "step": 352800, "max_peak": None, "label": "去混响",
    },
}
DEFAULT_PROFILES = {
    "ampere_ada": {
        "label": "RTX 30/40 系（Ampere / Ada）", "sm_min": 80, "sm_max": 99,
        "runtime": DEFAULT_RUNTIME_ID, "supported": True, "precision": "fp16",
        "vram_tiers": [
            {"max_vram_mb": 8192, "workspace_mb": 1536, "builder_opt_level": 1},
            {"max_vram_mb": 13312, "workspace_mb": 2560, "builder_opt_level": 2},
            {"max_vram_mb": 999999, "workspace_mb": 4096, "builder_opt_level": 3},
        ],
    },
    "blackwell": {
        "label": "RTX 50 系（Blackwell，实验性）", "sm_min": 120, "sm_max": 129,
        "runtime": "", "supported": False, "experimental": True,
        "min_cuda": [12, 8], "min_driver_major": 570, "precision": "fp16",
        "vram_tiers": [
            {"max_vram_mb": 8192, "workspace_mb": 1536, "builder_opt_level": 1},
            {"max_vram_mb": 13312, "workspace_mb": 2560, "builder_opt_level": 2},
            {"max_vram_mb": 999999, "workspace_mb": 4096, "builder_opt_level": 3},
        ],
        "note": "RTX 50 系（sm_120+）提供 CUDA 12.8 / TensorRT 实验性运行库（尚未经作者 50 系真机实测）。"
                "需 CUDA 12.8 SVC 环境与 R570+ 驱动，可在设置页点击「尝试 50 系实验加速」自行测试，失败会自动回退 PyTorch，不影响翻唱。",
    },
}
OFF = ("0", "false", "no", "off")
_BLACKLIST_LOCK = RLock()
_FATAL = r"\b(?:nans?|infs?|infinity)\b|non[- ]?finite|illegal\s+memory|invalid\s+engine|corrupt|cublas|cudnn|非有限"


class TRTUnavailable(RuntimeError):
    """The current GPU has no enabled engine."""


def parse_cuda_version(value: str) -> tuple[int, int]:
    match = re.fullmatch(r"(\d+)\.(\d+)(?:\.\d+)*", value.strip())
    return (int(match[1]), int(match[2])) if match else (0, 0)


def parse_driver_major(value: str) -> int:
    match = re.match(r"(\d+)", value.strip())
    return int(match[1]) if match else 0


def experimental_requested() -> bool:
    return os.environ.get("NANAMI_COVER_TRT_EXPERIMENTAL", "").strip().lower() in ("1", "true", "yes", "on")


def select_gpu_profile(name: str, major: int, minor: int, vram_mb: int, manifest: dict | None = None, *,
                       allow_experimental: bool = False, cuda: str = "", driver_version: str = "") -> dict:
    sm = major * 10 + minor
    profiles = {**DEFAULT_PROFILES, **(manifest or {}).get("profiles", {})}
    for key, profile in profiles.items():
        if not profile.get("sm_min", 120 if key == "blackwell" else 80) <= sm <= profile.get("sm_max", 129 if key == "blackwell" else 99):
            continue
        runtime = str(profile.get("runtime") or "")
        runtime_listed = bool(runtime) and (manifest is None or not manifest.get("runtimes")
                                            or runtime in manifest["runtimes"])
        min_cuda = tuple(int(x) for x in (profile.get("min_cuda") or ())[:2])
        cuda_ok = not (min_cuda and cuda) or parse_cuda_version(cuda) >= min_cuda
        min_driver_major = int(profile.get("min_driver_major") or 0)
        driver_ok = not (min_driver_major and driver_version) or parse_driver_major(driver_version) >= min_driver_major
        ga_supported = bool(profile.get("supported")) and runtime_listed
        experimental_available = not ga_supported and bool(profile.get("experimental")) and runtime_listed
        opted_in = experimental_available and (allow_experimental or experimental_requested())
        supported = (ga_supported or opted_in) and cuda_ok and driver_ok
        reason = ""
        if not supported:
            if (ga_supported or experimental_available) and not cuda_ok:
                reason = (f"RTX 50 系需要 CUDA {min_cuda[0]}.{min_cuda[1]} 及以上的 SVC 运行环境"
                          f"（当前 PyTorch 为 CUDA {cuda}），请先更新或重新一键配置 SVC 运行环境。")
            elif (ga_supported or experimental_available) and not driver_ok:
                reason = f"RTX 50 系需要 NVIDIA R{min_driver_major}+ 显卡驱动（当前 {driver_version}），请先更新驱动。"
            elif experimental_available:
                reason = profile.get("note") or f"{name} 可在设置页尝试实验性 TensorRT 加速。"
            else:
                reason = profile.get("note") or f"{name} 的 TensorRT 运行库尚未适配，当前使用 PyTorch。"
        tiers = profile.get("vram_tiers") or DEFAULT_PROFILES["ampere_ada"]["vram_tiers"]
        tier = next((item for item in tiers if vram_mb <= item["max_vram_mb"]), tiers[-1])
        return {
            "supported": supported, "profile": key, "profile_label": profile.get("label", key),
            "runtime": runtime, "sm": sm, "vram_mb": vram_mb, "max_vram_mb": tier["max_vram_mb"],
            "workspace_mb": tier["workspace_mb"], "builder_opt_level": tier["builder_opt_level"],
            "precision": profile.get("precision", "fp16"), "reason": reason,
            "experimental": bool(opted_in or experimental_available), "experimental_available": experimental_available,
            "min_cuda": list(min_cuda), "min_driver_major": min_driver_major, "cuda_ok": cuda_ok, "driver_ok": driver_ok,
        }
    unavailable = {"supported": False, "runtime": "", "sm": sm, "experimental": False,
                   "experimental_available": False, "min_cuda": [], "min_driver_major": 0,
                   "cuda_ok": True, "driver_ok": True}
    if sm >= 120:
        return {**unavailable, "profile": "blackwell", "profile_label": DEFAULT_PROFILES["blackwell"]["label"],
                "reason": DEFAULT_PROFILES["blackwell"]["note"]}
    return {**unavailable, "profile": "unsupported", "profile_label": "",
            "reason": f"{name or '当前显卡'}（sm_{sm}）没有适配的 TensorRT 运行库，当前使用 PyTorch。"}


def _slug(value: str) -> str:
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", value):
        raise ValueError(f"无效的 TensorRT 标识：{value}")
    return value


def read_json(path: Path) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def install_dir(root: Path, runtime_id: str = DEFAULT_RUNTIME_ID) -> Path:
    return Path(root).resolve() / "data/models/nanami_cover/trt" / _slug(runtime_id)


def active_runtime(root: Path) -> str:
    value = read_json(install_dir(root).parent / "active_runtime.json").get("runtime_id")
    return value if isinstance(value, str) and re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", value) else DEFAULT_RUNTIME_ID


def component_dir(root: Path, component: str = DEFAULT_COMPONENT, runtime_id: str = DEFAULT_RUNTIME_ID) -> Path:
    if component not in COMPONENTS:
        raise ValueError(f"未知的 TensorRT 组件：{component}")
    return install_dir(root, runtime_id) / "models" / component


def gpu_signature(gpu: dict) -> str:
    identity = [gpu.get(key) for key in ("name", "major", "minor", "vram_mb", "uuid")]
    driver_major = int(gpu.get("driver_major") or 0) or parse_driver_major(str(gpu.get("driver_version") or ""))
    if driver_major > 0:
        identity.append(driver_major)
    return hashlib.sha256(json.dumps(identity, ensure_ascii=False).encode("utf-8")).hexdigest()[:16]


def engine_dir(folder: Path, gpu: dict, trt_version: str = TRT_VERSION, gpu_sig: str | None = None) -> Path:
    version = _slug(trt_version).replace(".", "_")
    signature = _slug(gpu_sig or gpu_signature(gpu))
    return folder / "engines" / f"sm{int(gpu['major'])}{int(gpu['minor'])}_trt{version}_{signature}"


def read_blacklist(root: Path, runtime_id: str = DEFAULT_RUNTIME_ID) -> dict:
    return read_json(install_dir(root, runtime_id) / "trt_blacklist.json")


def read_ready(root: Path, component: str, runtime_id: str = DEFAULT_RUNTIME_ID) -> dict:
    return read_json(component_dir(root, component, runtime_id) / "ready.json")


def is_blacklisted(root: Path, component: str, gpu_sig: str | None = None, runtime_id: str = DEFAULT_RUNTIME_ID) -> bool:
    entries = read_blacklist(root, runtime_id).get(component, {})
    if gpu_sig is None:
        gpu_sig = read_ready(root, component, runtime_id).get("gpu_sig")
    return bool(entries.get(gpu_sig, {}).get("blacklisted"))


def record_failure(root: Path, component: str, gpu_sig: str, reason: str, *, fatal: bool = False,
                   runtime_id: str = DEFAULT_RUNTIME_ID) -> dict:
    with _BLACKLIST_LOCK:
        entries = read_blacklist(root, runtime_id)
        component_entries = entries.setdefault(component, {})
        previous = component_entries.get(gpu_sig, {})
        count = previous.get("consecutive_failures", 0) + 1
        entry = {
            "consecutive_failures": count, "reason": str(reason)[:400],
            "blacklisted": bool(previous.get("blacklisted") or fatal or re.search(_FATAL, str(reason), re.I) or count >= 2),
        }
        component_entries[gpu_sig] = entry
        write_json(install_dir(root, runtime_id) / "trt_blacklist.json", entries)
        return entry


def record_success(root: Path, component: str, gpu_sig: str, runtime_id: str = DEFAULT_RUNTIME_ID) -> None:
    with _BLACKLIST_LOCK:
        entries = read_blacklist(root, runtime_id)
        if gpu_sig in entries.get(component, {}):
            del entries[component][gpu_sig]
            if not entries[component]:
                del entries[component]
            write_json(install_dir(root, runtime_id) / "trt_blacklist.json", entries)


def clear_blacklist(root: Path, component: str | None = None, runtime_id: str = DEFAULT_RUNTIME_ID) -> None:
    with _BLACKLIST_LOCK:
        path = install_dir(root, runtime_id) / "trt_blacklist.json"
        if component is None:
            path.unlink(missing_ok=True)
        else:
            entries = read_blacklist(root, runtime_id)
            if component in entries:
                del entries[component]
                write_json(path, entries)


def runtime_ready(base: Path) -> bool:
    return (base / "ort/onnxruntime").is_dir() and (base / "trt_libs/nvinfer_10.dll").is_file()


def ready(root: Path, gpu: dict | None = None, component: str = DEFAULT_COMPONENT,
          runtime_id: str = DEFAULT_RUNTIME_ID) -> bool:
    folder = component_dir(root, component, runtime_id)
    marker = read_ready(root, component, runtime_id)
    spec = COMPONENTS[component]
    try:
        return bool(marker.get("runtime_id") == runtime_id and marker.get("component") == component
                    and marker.get("model") == spec["model"]
                    and (gpu is None or marker["gpu_sig"] == gpu_signature(gpu))
                    and runtime_ready(install_dir(root, runtime_id))
                    and (folder / spec["onnx"]).is_file()
                    and (not spec["meta"] or (folder / spec["meta"]).is_file())
                    and any(path.is_file() for path in engine_dir(
                        folder, marker["gpu"], marker["trt_version"], marker["gpu_sig"]).glob("*.engine")))
    except (KeyError, TypeError, ValueError, OSError):
        return False


def ready_components(root: Path, gpu: dict | None = None, runtime_id: str = DEFAULT_RUNTIME_ID) -> list[str]:
    return [component for component in COMPONENTS if ready(root, gpu, component, runtime_id)]


def enabled(root: Path, component: str | None = None, runtime_id: str | None = None) -> bool:
    runtime_id = runtime_id or active_runtime(root)
    return not (install_dir(root, runtime_id) / "disabled").exists() and any(
        ready(root, component=name, runtime_id=runtime_id) and not is_blacklisted(root, name, runtime_id=runtime_id)
        for name in ([component] if component is not None else COMPONENTS)
    )


def gpu_detail(torch) -> dict:
    if not torch.cuda.is_available():
        return {"ok": False, "runtime_ok": False, "detail": "SVC Python 未检测到可用 CUDA 显卡。"}
    device = torch.cuda.get_device_properties(0)
    cuda = str(torch.version.cuda or "")
    runtime_ok = sys.version_info[:2] == (3, 11) and cuda.startswith("12.")
    driver_version = ""
    try:
        flags = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}
        smi = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, errors="replace", timeout=3, **flags,
        )
        if smi.returncode == 0 and smi.stdout.strip():
            driver_version = smi.stdout.strip().splitlines()[0].strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return {
        "ok": True, "name": device.name, "major": device.major, "minor": device.minor,
        "vram_mb": round(device.total_memory / 1024**2), "uuid": str(getattr(device, "uuid", "") or ""),
        "cuda": cuda, "runtime_ok": runtime_ok, "driver_version": driver_version,
        "driver_major": parse_driver_major(driver_version),
        "detail": "" if runtime_ok else "TensorRT 需要 Python 3.11 与 CUDA 12 的 SVC 环境。",
    }


def tensor_spec(component: str, folder: Path) -> tuple[str, str, tuple, tuple, tuple]:
    spec = COMPONENTS[component]
    frames = spec["frames"]
    if component == "sep":
        import numpy as np

        with np.load(folder / spec["meta"], allow_pickle=False) as meta:
            width = 2 * len(meta["freq_indices"])
        shape = (1, frames, width)
        return "band_in", "band_masks", shape, shape, (slice(None), slice(0, 8))
    return "stft_repr", "masks", (1, 2050, frames, 2), (1, 1, 2050, frames, 2), (..., slice(0, 8), slice(None))


def smoke_sample(component: str, folder: Path):
    import numpy as np

    _, _, shape, _, leading = tensor_spec(component, folder)
    sample = np.random.default_rng(333).standard_normal(shape, dtype=np.float32) * 0.05
    sample[leading] = 0
    return sample


def _modules():
    if __package__:
        from . import duality, sep_trt, dereverb_trt
    else:
        import duality
        import sep_trt
        import dereverb_trt
    return duality, sep_trt, dereverb_trt


def _free_gpu(torch) -> None:
    gc.collect()
    if torch.cuda.is_available():
        try:
            torch.cuda.empty_cache()
        except RuntimeError:
            pass


def _open_session(root, component, marker, *, cuda_only=False):
    runtime_id = marker["runtime_id"]
    base = install_dir(root, runtime_id)
    folder = component_dir(root, component, runtime_id)
    duality, _, _ = _modules()
    return duality.open_trt_session(
        folder / COMPONENTS[component]["onnx"], base / "ort", root, trt_libs=base / "trt_libs",
        require_trt=not cuda_only, cuda_only=cuda_only, disable_ort_opt=True, timing_cache=True,
        cache_dir=engine_dir(folder, marker["gpu"], marker["trt_version"], marker["gpu_sig"]),
        max_workspace_bytes=marker["workspace_mb"] << 20, builder_opt_level=marker["builder_opt_level"],
        fp16=marker["precision"] == "fp16",
    )


def build(root: Path, component: str, gpu: dict, profile: dict, trt_version: str = TRT_VERSION) -> None:
    import numpy as np
    import torch

    runtime_id = profile["runtime"]
    folder = component_dir(root, component, runtime_id)
    marker = {**profile, "runtime_id": runtime_id, "component": component, "model": COMPONENTS[component]["model"],
              "trt_version": trt_version, "gpu": gpu, "gpu_sig": gpu_signature(gpu)}
    cache = engine_dir(folder, gpu, trt_version)
    input_name, output_name, _, expected_shape, _ = tensor_spec(component, folder)
    print(f"正在构建 {COMPONENTS[component]['label']} TensorRT 引擎并验证输出", flush=True)
    started = time.perf_counter()
    session = None
    try:
        session, _, _ = _open_session(root, component, marker)
        output = session.run([output_name], {input_name: smoke_sample(component, folder)})[0]
        output_l2 = float(np.linalg.norm(output.ravel().astype(np.float64)))
        if output.shape != expected_shape or not np.isfinite(output_l2) or output_l2 <= 0:
            raise RuntimeError("TensorRT 自检失败：输出形状不符、含非有限值或全为零")
        engine_bytes = sum(path.stat().st_size for path in cache.glob("*.engine") if path.is_file())
        if not engine_bytes:
            raise RuntimeError("TensorRT 自检失败：未生成引擎文件")
        built_seconds = round(time.perf_counter() - started, 3)
    finally:
        del session
        _free_gpu(torch)
    experimental = bool(profile.get("experimental", False))
    marker.update(built_seconds=built_seconds, engine_bytes=engine_bytes, experimental=experimental)
    print(f"GPU={gpu['name']} | sm={profile['sm']} | VRAM={gpu['vram_mb']} MiB | CUDA={gpu.get('cuda', '')}"
          f" | driver_version={gpu.get('driver_version', '')} | runtime_id={runtime_id} | trt_version={trt_version}"
          f" | experimental={experimental} | opt_level={profile['builder_opt_level']}"
          f" | workspace_mb={profile['workspace_mb']} | built_seconds={built_seconds:.3f}"
          f" | engine_bytes={engine_bytes} | output_l2={output_l2:.6g}", flush=True)
    write_json(folder / "ready.json", marker)
    clear_blacklist(root, component, runtime_id)


def _run_provider(root, component, marker, source, out_dir, log, torch, *, cuda_only=False):
    session = None
    try:
        _, sep_trt, dereverb_trt = _modules()
        session, provider, use_cuda_io = _open_session(root, component, marker, cuda_only=cuda_only)
        spec = COMPONENTS[component]
        folder = component_dir(root, component, marker["runtime_id"])
        arguments = dict(session=session, provider=provider, use_cuda_io=use_cuda_io, step=spec["step"])
        if component == "sep":
            return sep_trt.separate(source, out_dir, log, root,
                                    model_assets=(folder / spec["onnx"], folder / spec["meta"]), **arguments)
        return dereverb_trt.dereverb(source, out_dir, log, root, model_onnx=folder / spec["onnx"], **arguments)
    finally:
        del session
        _free_gpu(torch)


def _run(root, component, source, out_dir, log):
    import torch

    runtime_id = active_runtime(root)
    gpu = gpu_detail(torch)
    if not gpu.get("runtime_ok") or not ready(root, gpu, component, runtime_id) or not enabled(root, component, runtime_id):
        raise TRTUnavailable("当前 GPU 的 TensorRT 引擎未就绪或已停用")
    marker = read_ready(root, component, runtime_id)
    signature = marker["gpu_sig"]
    say = log or (lambda message: None)
    try:
        result = _run_provider(root, component, marker, source, out_dir, say, torch)
    except Exception as exc:
        reason = f"{type(exc).__name__}: {exc}"
        try:
            record_failure(root, component, signature, reason, runtime_id=runtime_id)
        except OSError as error:
            say(f"TensorRT 保护状态写入失败：{error}")
    else:
        try:
            record_success(root, component, signature, runtime_id)
        except OSError as error:
            say(f"TensorRT 保护状态写入失败：{error}")
        return result
    # Let the failed call unwind before releasing allocator blocks referenced by its traceback.
    _free_gpu(torch)
    say(f"TensorRT 推理失败：{reason}")
    if os.environ.get("NANAMI_COVER_TRT_CUDA_FALLBACK", "1").strip().lower() in OFF:
        raise RuntimeError(reason)
    say("使用 CUDAExecutionProvider 重试 ONNX 推理")
    try:
        return _run_provider(root, component, marker, source, out_dir, say, torch, cuda_only=True)
    except Exception as exc:
        reason = f"{type(exc).__name__}: {exc}"
    _free_gpu(torch)
    raise RuntimeError(f"ONNX CUDA 推理失败：{reason}")


def run_sep(root: Path, source: Path, out_dir: Path, log=None) -> tuple[Path, Path]:
    return _run(root, "sep", source, out_dir, log)


def run_dereverb(root: Path, source: Path, out_dir: Path, log=None) -> Path:
    return _run(root, "dereverb", source, out_dir, log)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("probe", "build", "sep", "dereverb"))
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--component", choices=COMPONENTS, default=DEFAULT_COMPONENT)
    parser.add_argument("--profile", type=Path)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    try:
        import torch

        if args.operation == "probe":
            print(json.dumps({"gpu": gpu_detail(torch)}, ensure_ascii=False), flush=True)
        elif args.operation == "build":
            gpu = gpu_detail(torch)
            if not gpu["runtime_ok"]:
                raise RuntimeError(gpu["detail"])
            settings = read_json(args.profile) if args.profile else {}
            profile = settings.get("profile") or select_gpu_profile(
                gpu["name"], gpu["major"], gpu["minor"], gpu["vram_mb"],
                allow_experimental=bool(settings.get("experimental")), cuda=gpu.get("cuda", ""),
                driver_version=gpu.get("driver_version", ""),
            )
            if (not profile["supported"] or profile["sm"] != gpu["major"] * 10 + gpu["minor"]
                    or settings.get("gpu_sig", gpu_signature(gpu)) != gpu_signature(gpu)):
                raise RuntimeError("当前 GPU 与构建配置不匹配")
            build(args.root, args.component, gpu, profile, settings.get("trt_version", TRT_VERSION))
        else:
            if args.input is None or args.output_dir is None:
                parser.error("推理需要 --input 和 --output-dir")
            if args.operation == "sep":
                paths = run_sep(args.root, args.input, args.output_dir, log=print)
            else:
                paths = (run_dereverb(args.root, args.input, args.output_dir, log=print),)
            print(json.dumps({"status": "ok", "files": [str(path) for path in paths]}, ensure_ascii=False), flush=True)
        return 0
    except Exception as exc:
        print(json.dumps({"status": "error", "message": f"{type(exc).__name__}: {exc}"}, ensure_ascii=False), flush=True)
        return 1


if __name__ == "__main__":
    # Keep the standard-library queue ahead of the plugin's queue.py.
    sys.path.append(sys.path.pop(0))
    sys.exit(main())
