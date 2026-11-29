"""Lightweight Seed-VC discovery, reference preparation and worker orchestration."""

from __future__ import annotations

import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import wave
from collections import deque
from pathlib import Path

DEFAULT_STEPS = 30
DEFAULT_CFG_RATE = 0.55
MODEL_ROOT = Path("data/models/nanami_cover")
TEST_ROOT = Path("tmp/svc_test")
REF_ROOT = Path("data/nanami_cover/svc_refs")
INSTALL_ROOT = Path(__file__).resolve().parents[2]

SEED_MODEL = "Plachta/Seed-VC"
SEED_WEIGHTS = "DiT_seed_v2_uvit_whisper_base_f0_44k_bigvgan_pruned_ft_ema_v2.pth"
SEED_CONFIG = "config_dit_mel_seed_uvit_whisper_base_f0_44k.yml"
BIGVGAN_MODEL = "nvidia/bigvgan_v2_44khz_128band_512x"
WHISPER_MODEL = "openai/whisper-small"
CHECKPOINTS = {
    SEED_MODEL: (SEED_WEIGHTS, SEED_CONFIG),
    "lj1995/VoiceConversionWebUI": ("rmvpe.pt",),
    "funasr/campplus": ("campplus_cn_common.bin",),
    BIGVGAN_MODEL: ("config.json", "bigvgan_generator.pt"),
    WHISPER_MODEL: ("config.json", "preprocessor_config.json", ("model.safetensors", "pytorch_model.bin")),
}


def rooted_path(value, app_root):
    return (Path(app_root) / Path(str(value).strip()).expanduser()).resolve()


def display_path(path, app_root):
    path = Path(path).resolve()
    try:
        return path.relative_to(Path(app_root).resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def resolve_svc_python(configured, app_root):
    suffix = Path("Scripts/python.exe") if os.name == "nt" else Path("bin/python")
    direct = Path("python.exe") if os.name == "nt" else Path("bin/python")
    candidates = (
        configured,
        MODEL_ROOT / "svc_venv" / direct,
        MODEL_ROOT / "svc_venv" / suffix,
        TEST_ROOT / "venv" / suffix,
    )
    for item in candidates:
        if item:
            candidate = rooted_path(item, app_root)
            if candidate.is_file():
                if os.name == "nt" and candidate == rooted_path(TEST_ROOT / "venv" / suffix, app_root):
                    portable = rooted_path(TEST_ROOT / "cache/tmp/python311_v2/python.exe", app_root)
                    if portable.is_file() and not _venv_base_available(candidate):
                        return portable
                return candidate
    return Path(sys.executable)


def discover_gpt_sovits_dirs(app_root=None):
    """Locate configured or bundled GPT-SoVITS installations without importing host modules."""
    base = Path(app_root).resolve() if app_root else INSTALL_ROOT
    found = []
    seen = set()

    def add(candidate):
        try:
            resolved = Path(candidate).expanduser().resolve()
        except OSError:
            return
        key = str(resolved).casefold()
        if key not in seen and resolved.is_dir():
            seen.add(key)
            found.append(resolved)

    api_yaml = base / "data" / "config" / "api.yaml"
    if api_yaml.is_file():
        try:
            for line in api_yaml.read_text(encoding="utf-8", errors="ignore").splitlines():
                m = re.match(r"^\s*gpt_sovits_api_path\s*:\s*(.+?)\s*$", line)
                if m:
                    raw = m.group(1).strip().strip("'\"")
                    if raw:
                        p = Path(raw).expanduser()
                        add(p if p.is_absolute() else base / p)
        except OSError:
            pass

    bundles_root = base / "data" / "tts_bundles" / "installed"
    if bundles_root.is_dir():
        for key in ("gpt_sovits_v2pro", "gpt_sovits_nvidia50"):
            bdir = bundles_root / key
            if not bdir.is_dir():
                continue
            subs = [x for x in bdir.iterdir() if not x.name.startswith(".")]
            target = subs[0] if len(subs) == 1 and subs[0].is_dir() else bdir
            if (target / "api_v2.py").is_file() or (target / "GPT_SoVITS").is_dir():
                add(target)
    return found


def resolve_ffmpeg(python=None, app_root=None):
    exe_name = "ffmpeg.exe" if os.name == "nt" else "ffmpeg"
    env_ff = os.environ.get("SVC_FFMPEG", "").strip()
    if env_ff and Path(env_ff).is_file():
        return str(Path(env_ff).resolve())
    roots = []
    if python:
        p = Path(python).resolve()
        roots.extend((p.parent, p.parent.parent))
    base = Path(app_root).resolve() if app_root else INSTALL_ROOT
    roots.extend((
        base / MODEL_ROOT / "svc_venv",
        base / MODEL_ROOT / "svc_venv" / "Scripts",
        base / "runtime",
        INSTALL_ROOT / MODEL_ROOT / "svc_venv",
        INSTALL_ROOT / "runtime",
    ))
    for gsv in discover_gpt_sovits_dirs(base):
        roots.extend((gsv / "runtime", gsv))
    for folder in roots:
        candidate = folder / exe_name
        if candidate.is_file():
            return str(candidate.resolve())
    return shutil.which("ffmpeg") or ""


def _venv_base_available(python):
    try:
        for line in (python.parents[1] / "pyvenv.cfg").read_text(encoding="utf-8").splitlines():
            key, _, value = line.partition("=")
            if key.strip() == "home":
                return (Path(value.strip()) / "python.exe").is_file()
    except OSError:
        return False
    return True


def python_environment(python, app_root):
    """Prepare isolated PATH/PYTHONPATH for portable and legacy Seed-VC runtimes."""
    env = dict(os.environ)
    py_path = Path(python).resolve()
    portable = rooted_path(TEST_ROOT / "cache/tmp/python311_v2/python.exe", app_root)
    if py_path == portable:
        site = rooted_path(TEST_ROOT / "venv/Lib/site-packages", app_root)
        env.update({"PYTHONPATH": str(site), "PYTHONNOUSERSITE": "1", "PYTHONDONTWRITEBYTECODE": "1"})
    elif py_path.parent.name.lower() == "svc_venv":
        env.update({"PYTHONNOUSERSITE": "1", "PYTHONDONTWRITEBYTECODE": "1"})
    extra_dirs = [str(py_path.parent)]
    ffmpeg = resolve_ffmpeg(py_path, app_root)
    if ffmpeg:
        env["SVC_FFMPEG"] = ffmpeg
        ff_dir = str(Path(ffmpeg).parent)
        if ff_dir not in extra_dirs:
            extra_dirs.append(ff_dir)
    current_path = env.get("PATH", "")
    prefix = os.pathsep.join(d for d in extra_dirs if d and d not in current_path.split(os.pathsep))
    if prefix:
        env["PATH"] = f"{prefix}{os.pathsep}{current_path}" if current_path else prefix
    return env


def resolve_svc_repo(configured, app_root):
    for item in (configured, MODEL_ROOT / "seed-vc", TEST_ROOT / "seed-vc"):
        if item:
            candidate = rooted_path(item, app_root)
            if (candidate / "inference.py").is_file():
                return candidate
    return None


def _drive_free_gb(path):
    probe = Path(path).resolve()
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    try:
        return shutil.disk_usage(probe).free / (1024 ** 3)
    except OSError:
        return 0.0


def _cache_drive_allowed(path):
    target = Path(path).resolve()
    if os.name != "nt" or target.drive.casefold() != "c:":
        return True
    # Allow C: on machines with plenty of free space, while still protecting low-space C: drives.
    return _drive_free_gb(target) >= 12.0


def resolve_svc_cache(configured, app_root):
    if configured:
        candidate = rooted_path(configured, app_root)
        if _cache_drive_allowed(candidate) and (not candidate.exists() or candidate.is_dir()):
            return candidate
    for item in (MODEL_ROOT / "svc_cache", TEST_ROOT / "cache"):
        candidate = rooted_path(item, app_root)
        if _cache_drive_allowed(candidate) and candidate.is_dir():
            return candidate
    path = rooted_path(MODEL_ROOT / "svc_cache", app_root)
    return path if _cache_drive_allowed(path) else rooted_path(MODEL_ROOT / "svc_cache", INSTALL_ROOT)


def cache_environment(cache_dir):
    cache_dir = Path(cache_dir).resolve()
    if not _cache_drive_allowed(cache_dir):
        raise ValueError("当前 C 盘可用空间不足 12 GB，请在设置中指定其他盘的 svc_cache_dir")
    locations = {
        "HF_HOME": "hf", "HF_HUB_CACHE": "hf/hub", "HUGGINGFACE_HUB_CACHE": "hf/hub",
        "HF_XET_CACHE": "hf/xet", "HF_ASSETS_CACHE": "hf/assets", "TRANSFORMERS_CACHE": "hf/hub",
        "TORCH_HOME": "torch", "TORCHINDUCTOR_CACHE_DIR": "torch/inductor",
        "TRITON_CACHE_DIR": "torch/triton", "CUDA_CACHE_PATH": "torch/cuda",
        "PIP_CACHE_DIR": "pip", "MODELSCOPE_CACHE": "modelscope",
        "TEMP": "tmp", "TMP": "tmp", "TMPDIR": "tmp", "NUMBA_CACHE_DIR": "tmp/numba",
        "XDG_CACHE_HOME": "xdg", "MPLCONFIGDIR": "mpl",
    }
    paths = {key: rooted_path(value, cache_dir) for key, value in locations.items()}
    for path in set(paths.values()):
        if not path.is_relative_to(cache_dir):
            raise ValueError(f"SVC 缓存目录指向配置路径之外：{path}")
        path.mkdir(parents=True, exist_ok=True)
    return {**{key: str(path) for key, path in paths.items()},
            "PYTHONDONTWRITEBYTECODE": "1", "PYTHONUTF8": "1", "PYTHONUNBUFFERED": "1"}


def cached_snapshot(repo, cache_dir, model, files):
    """Read both production and legacy Seed-VC caches without copying weights."""
    cache_dir = Path(cache_dir)
    roots = [cache_dir / "hf" / "hub", cache_dir / "hf_cache", cache_dir]
    if repo:
        repo_path = Path(repo)
        roots.extend((repo_path / "checkpoints", repo_path / "checkpoints" / "hf_cache"))
    for root in roots:
        model_dir = root / ("models--" + model.replace("/", "--"))
        snapshots = model_dir / "snapshots"
        preferred = []
        try:
            revision = (model_dir / "refs" / "main").read_text(encoding="utf-8").strip()
            if re.fullmatch(r"[a-f0-9]{40}", revision):
                preferred = [snapshots / revision]
        except OSError:
            pass
        for folder in [*preferred, *sorted(snapshots.glob("*"), reverse=True)]:
            if all(any((folder / name).is_file() and (folder / name).stat().st_size > 0
                       for name in ((file,) if isinstance(file, str) else file)) for file in files):
                return folder
    return None


def missing_checkpoints(repo, cache_dir):
    return [model for model, files in CHECKPOINTS.items() if not cached_snapshot(repo, cache_dir, model, files)]


def _wav_files(directory):
    return sorted((p for p in directory.glob("*") if p.is_file() and p.suffix.lower() == ".wav"),
                  key=lambda p: (p.name.lower() != "ref.wav", p.name.lower()))


def _source_dirs(app_root):
    root = Path(app_root)
    for folder in (root / "data" / "speech", root / "data" / "models"):
        for directory in sorted(folder.glob("*")):
            if directory.is_dir():
                clips = _wav_files(directory)
                if clips:
                    yield directory, clips


def list_ref_source_dirs(app_root):
    return [
        {"value": display_path(directory, app_root),
         "label": f"{directory.name} · {'语音' if directory.parent.name == 'speech' else '模型音色'}（{len(clips)} 段）"}
        for directory, clips in _source_dirs(app_root)
    ]


def _ref_candidates(app_root):
    root = Path(app_root)
    for directory in (root / REF_ROOT, root / TEST_ROOT / "refs"):
        for path in _wav_files(directory):
            yield path, "参考音色"
    for directory, clips in _source_dirs(root):
        limit = 3 if directory.parent.name == "speech" else len(clips)
        for path in clips[:limit]:
            yield path, directory.name
    for gsv in discover_gpt_sovits_dirs(root):
        refs_dir = gsv / "refs"
        if refs_dir.is_dir():
            for path in _wav_files(refs_dir)[:5]:
                yield path, "GPT-SoVITS"


def _wave_info(path):
    try:
        with wave.open(str(path), "rb") as stream:
            return stream.getnframes(), stream.getframerate(), stream.getnchannels(), stream.getsampwidth()
    except (wave.Error, EOFError, OSError):
        return 0, 0, 0, 0


def _ref_status(path):
    frames, rate, _, _ = _wave_info(path)
    if frames and rate:
        return True, frames / rate
    try:
        with Path(path).open("rb") as stream:
            header = stream.read(12)
        return (header[:4] in (b"RIFF", b"RF64") and header[8:] == b"WAVE"
                and Path(path).stat().st_size > 44), 0.0
    except OSError:
        return False, 0.0


def list_ref_audio_choices(app_root, current_ref=""):
    options = {}
    for path, group in _ref_candidates(app_root):
        value = display_path(path, app_root)
        options[value] = _ref_choice(value, path, group)
    if current_ref and current_ref not in options:
        options[current_ref] = _ref_choice(current_ref, rooted_path(current_ref, app_root), "已选")
    return list(options.values())


def _ref_choice(value, path, group):
    _, duration = _ref_status(path)
    try:
        detail = f"{duration:.1f} 秒" if duration else f"{path.stat().st_size / 1024:.0f} KB"
    except OSError:
        detail = "文件不可用"
    return {"value": value, "label": f"{group} · {path.stem}（{detail}）"}


def default_ref_audio(app_root):
    for relative in (REF_ROOT / "nanami_ref_9s.wav", TEST_ROOT / "refs/nanami_ref_9s.wav",
                     Path("data/speech/nanami/ref.wav")):
        path = Path(app_root) / relative
        if _ref_status(path)[0]:
            return path.resolve()
    return next((path.resolve() for path, _ in _ref_candidates(app_root) if _ref_status(path)[0]), None)


def build_reference_audio(source_path, out_dir, name=None, target_min_s=6.0, target_max_s=12.0):
    import numpy as np
    from .svc_audio import RATE, active_rms, mono, peak, read_audio, trim_silence, write_audio

    source, out_dir = Path(source_path), Path(out_dir)
    if not 0 < target_min_s <= target_max_s <= 12:
        raise ValueError("参考音色的目标时长须在 0 至 12 秒内")
    if not source.exists():
        raise FileNotFoundError(f"找不到参考音色来源：{source}")
    ffmpeg = resolve_ffmpeg(app_root=INSTALL_ROOT) or None
    candidates = _wav_files(source) if source.is_dir() else [source]
    clips = []
    for path in candidates:
        try:
            clip = trim_silence(mono(read_audio(path, ffmpeg=ffmpeg)))
        except (ValueError, OSError, EOFError):
            if not source.is_dir():
                raise
            continue
        if len(clip) >= RATE // 4:
            # Favor the curated reference, then reject clipped recordings and rank by active level.
            score = (path.name.lower() == "ref.wav", peak(clip) < 0.995, active_rms(clip))
            clips.append((score, path, clip))
    if not clips:
        raise ValueError("没有找到可用的干声音频")
    maximum = round(target_max_s * RATE)
    target = min(maximum, round(max(8.5, target_min_s) * RATE))
    gap = np.zeros(round(0.10 * RATE), dtype=np.float32)
    parts, used, length = [], [], 0
    for _, path, clip in sorted(clips, key=lambda item: item[0], reverse=True):
        space = maximum - length - (len(gap) if parts else 0)
        if space < RATE // 4 or length >= target:
            break
        if parts:
            parts.append(gap)
            length += len(gap)
        parts.append(clip[:space])
        used.append(path.name)
        length += len(parts[-1])
    samples = trim_silence(np.concatenate(parts))
    samples *= 10 ** (-1 / 20) / peak(samples)
    slug = re.sub(r"[^\w-]+", "_", str(name or source.stem), flags=re.UNICODE).strip("_-")[:80] or "reference"
    out_dir.mkdir(parents=True, exist_ok=True)
    output = out_dir.resolve() / f"{slug}.wav"
    with tempfile.NamedTemporaryFile(dir=out_dir, suffix=".wav", delete=False) as temp:
        temporary = Path(temp.name)
    try:
        write_audio(temporary, samples)
        os.replace(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)
    return {"path": str(output), "duration_s": len(samples) / RATE, "clips": used, "peak_dbfs": -1.0}


def _windows_flags():
    return {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}


def probe_gpu():
    """Fast NVIDIA GPU & VRAM probe without importing torch."""
    smi = shutil.which("nvidia-smi")
    if not smi and os.name == "nt":
        fallback = Path(r"C:\Windows\System32\nvidia-smi.exe")
        if fallback.is_file():
            smi = str(fallback)
    if not smi:
        return {"ok": False, "name": "", "vram_mb": 0, "detail": "未检测到 NVIDIA 显卡驱动（nvidia-smi）"}
    try:
        done = subprocess.run(
            [smi, "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, errors="replace", timeout=3, **_windows_flags(),
        )
        if done.returncode != 0 or not done.stdout.strip():
            return {"ok": False, "name": "", "vram_mb": 0, "detail": "未检测到可用 NVIDIA GPU"}
        first = done.stdout.strip().splitlines()[0]
        parts = [p.strip() for p in first.split(",")]
        name = parts[0] if parts else "NVIDIA GPU"
        vram_mb = int(float(parts[1])) if len(parts) > 1 and parts[1].replace(".", "", 1).isdigit() else 0
        vram_gb = vram_mb / 1024 if vram_mb else 0.0
        detail = f"{name}（{vram_gb:.1f} GB 显存）" if vram_mb else name
        return {"ok": True, "name": name, "vram_mb": vram_mb, "detail": detail}
    except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
        return {"ok": False, "name": "", "vram_mb": 0, "detail": f"显卡探测失败（{exc}）"}


def disk_status(path, min_free_gb=10.0):
    target = Path(path).resolve()
    free_gb = _drive_free_gb(target)
    drive = target.drive or str(target)
    is_c = os.name == "nt" and drive.casefold() == "c:"
    need_gb = max(min_free_gb, 12.0) if is_c else min_free_gb
    ok = free_gb >= need_gb
    if is_c and not ok:
        detail = f"{drive} 仅剩 {free_gb:.1f} GB（空间紧张，建议移至其他盘或清理至 {need_gb:.0f} GB 以上）"
    elif not ok:
        detail = f"{drive} 剩余 {free_gb:.1f} GB（建议至少 {need_gb:.0f} GB）"
    elif is_c:
        detail = f"{drive} 剩余 {free_gb:.1f} GB（空间充足，可用）"
    else:
        detail = f"{drive} 剩余 {free_gb:.1f} GB"
    return {"path": str(target), "drive": drive, "free_gb": round(free_gb, 1),
            "is_c_drive": is_c, "ok": ok, "detail": detail}


def probe_svc_env(cfg, app_root):
    python = resolve_svc_python(cfg.svc_python, app_root)
    if python == Path(sys.executable) and getattr(cfg, "runner_python", ""):
        python = resolve_svc_python(cfg.runner_python, app_root)
    repo = resolve_svc_repo(cfg.svc_repo, app_root)
    cache = resolve_svc_cache(cfg.svc_cache_dir, app_root)
    ref = rooted_path(cfg.svc_ref_audio, app_root) if cfg.svc_ref_audio else default_ref_audio(app_root)
    ref_ok, duration = _ref_status(ref) if ref else (False, 0.0)
    ffmpeg = resolve_ffmpeg(python, app_root)
    ffmpeg_ok = bool(ffmpeg)
    python_ok = False
    errors = []
    try:
        check = subprocess.run(
            [str(python), "-B", "-c",
             "from importlib.util import find_spec; import sys; "
             "sys.exit(not all(find_spec(n) for n in ('torch','torchaudio','transformers','scipy','audio_separator')))"],
            cwd=app_root, env=python_environment(python, app_root), capture_output=True,
            text=True, errors="replace", timeout=4, **_windows_flags(),
        )
        python_ok = check.returncode == 0
        if not python_ok:
            errors.append(f"SVC Python 不可用（{check.stderr.strip() or '缺少 Seed-VC 或分离运行依赖'}）")
    except (OSError, subprocess.TimeoutExpired) as exc:
        errors.append(f"SVC Python 无法启动（{exc}）")
    if not repo:
        errors.append("找不到 Seed-VC 仓库")
    if not ffmpeg_ok:
        errors.append("找不到 ffmpeg")
    missing_ckpts = missing_checkpoints(repo, cache)
    checkpoints_ok = len(missing_ckpts) == 0
    if not checkpoints_ok:
        errors.append(f"Seed-VC 缺少 {len(missing_ckpts)}/{len(CHECKPOINTS)} 组核心权重")
    if not ref_ok:
        errors.append("参考音色不可用，请在设置中选择或合成参考干声")
    ready = python_ok and bool(repo) and checkpoints_ok and ref_ok and ffmpeg_ok
    return {
        "ready": ready, "python": str(python), "repo": str(repo or ""), "cache_dir": str(cache),
        "python_ok": python_ok, "repo_ok": bool(repo), "checkpoints_ok": checkpoints_ok,
        "missing_checkpoints": missing_ckpts, "total_checkpoints": len(CHECKPOINTS),
        "ffmpeg": ffmpeg, "ffmpeg_ok": ffmpeg_ok,
        "gpu": probe_gpu(), "disk": disk_status(cache),
        "ref_path": str(ref or ""), "ref_ok": ref_ok, "ref_duration_s": duration,
        "detail": "；".join(errors) or f"Seed-VC 已就绪，参考音色：{ref.stem}（{duration:.1f} 秒）",
    }


def bounded_number(value, default, minimum, maximum):
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return default
    return min(maximum, max(minimum, parsed)) if math.isfinite(parsed) else default


def run_svc_convert(source, reference, output, *, app_root, svc_python="", svc_repo="",
                    svc_cache_dir="", steps=DEFAULT_STEPS, cfg_rate=DEFAULT_CFG_RATE,
                    pitch_shift=0, f0_clean=True, backing=None, fp16=True, log_fn=print):
    app_root = Path(app_root).resolve()
    python = resolve_svc_python(svc_python, app_root)
    repo = resolve_svc_repo(svc_repo, app_root)
    if repo is None:
        raise FileNotFoundError("找不到 Seed-VC 仓库，请在设置中配置 svc_repo")
    cache = resolve_svc_cache(svc_cache_dir, app_root)
    source, reference, output = (rooted_path(value, app_root) for value in (source, reference, output))
    if not source.is_file() or not reference.is_file():
        raise FileNotFoundError("找不到源人声或参考音色，请检查 SVC 输入")
    output.parent.mkdir(parents=True, exist_ok=True)
    env = {**python_environment(python, app_root), **cache_environment(cache)}
    command = [
        str(python), "-B", "-u", str(Path(__file__).with_name("svc_worker.py")),
        "--source", str(source), "--reference", str(reference), "--output", str(output),
        "--repo", str(repo), "--cache-dir", str(cache),
        "--steps", str(int(bounded_number(steps, DEFAULT_STEPS, 10, 50))),
        "--cfg-rate", str(bounded_number(cfg_rate, DEFAULT_CFG_RATE, 0, 1.5)), "--pitch-shift", str(int(pitch_shift)),
        "--f0-clean" if f0_clean else "--no-f0-clean", "--fp16" if fp16 else "--no-fp16",
        "--parent-pid", str(os.getpid()),
    ]
    if backing:
        backing_path = rooted_path(backing, app_root)
        if backing_path.is_file() and backing_path.stat().st_size > 44:
            command.extend(("--backing", str(backing_path)))
    tail = deque(maxlen=6)
    with subprocess.Popen(command, cwd=cache, env=env, stdin=subprocess.DEVNULL,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                          encoding="utf-8", errors="replace", bufsize=1, **_windows_flags()) as process:
        try:
            for line in process.stdout:
                line = line.strip()
                if line:
                    tail.append(line)
                    log_fn(line)
            status = process.wait()
        except BaseException:
            process.kill()
            raise
    if status:
        raise RuntimeError(f"Seed-VC 退出码 {status}：{' '.join(tail)[-1000:]}")
    frames, rate, channels, width = _wave_info(output)
    source_frames, source_rate, _, _ = _wave_info(source)
    if not frames or (rate, channels, width) != (44100, 1, 2):
        raise RuntimeError("Seed-VC 未生成有效的 44.1 kHz 单声道 PCM16 WAV")
    if source_rate and frames != (source_frames * rate + source_rate - 1) // source_rate:
        raise RuntimeError("Seed-VC 输出时长与源人声采样数不符")
    return output
