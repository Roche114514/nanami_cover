"""Lightweight Seed-VC discovery, reference preparation and worker orchestration."""

from __future__ import annotations

import math
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import time
import wave
from collections import deque
from dataclasses import dataclass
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

_PROBE_LOCK = threading.RLock()
_GPU_CACHE = None
_PYTHON_CACHE = {}
_GSV_DIRS_CACHE = {}
_CHECKPOINT_CACHE = {}
_REF_LOCK = threading.RLock()
_WAVE_CACHE = {}
_CHARACTERS_CACHE = {}
_REF_CATALOG_CACHE = {}


def _stat_signature(path):
    try:
        st = os.stat(path)
        return st.st_mode, st.st_size, st.st_mtime_ns
    except OSError:
        return None


def invalidate_probe_cache():
    global _GPU_CACHE
    with _PROBE_LOCK:
        _GPU_CACHE = None
        _PYTHON_CACHE.clear()
        _GSV_DIRS_CACHE.clear()
        _CHECKPOINT_CACHE.clear()


def invalidate_ref_cache():
    with _REF_LOCK:
        _WAVE_CACHE.clear()
        _CHARACTERS_CACHE.clear()
        _REF_CATALOG_CACHE.clear()


def rooted_path(value, app_root):
    return (Path(app_root) / Path(str(value).strip()).expanduser()).resolve()


def display_path(path, app_root):
    path = Path(path).resolve()
    try:
        return path.relative_to(Path(app_root).resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def resolve_svc_python(configured, app_root):
    app_root = Path(app_root)
    suffix = Path("Scripts/python.exe") if os.name == "nt" else Path("bin/python")
    direct = Path("python.exe") if os.name == "nt" else Path("bin/python")
    candidates = (
        rooted_path(configured, app_root) if configured else None,
        app_root / MODEL_ROOT / "svc_venv" / direct,
        app_root / MODEL_ROOT / "svc_venv" / suffix,
        app_root / TEST_ROOT / "venv" / suffix,
    )
    legacy = candidates[-1]
    for candidate in candidates:
        if candidate and candidate.is_file():
            resolved = candidate.resolve()
            if os.name == "nt" and (candidate == legacy or (legacy.is_file() and resolved == legacy.resolve())):
                portable = app_root / TEST_ROOT / "cache/tmp/python311_v2/python.exe"
                if portable.is_file() and not _venv_base_available(resolved):
                    return portable.resolve()
            return resolved
    return Path(sys.executable)


def discover_gpt_sovits_dirs(app_root=None, *, force=False):
    """Locate configured or bundled GPT-SoVITS installations without importing host modules."""
    base = Path(os.path.abspath(app_root)) if app_root else INSTALL_ROOT
    with _PROBE_LOCK:
        cached = _GSV_DIRS_CACHE.get(base)
        if not force and cached and all(_stat_signature(p) == sig for p, sig in cached[0].items()):
            return list(cached[1])
        watched = {}
        found = _discover_gpt_sovits_dirs(base, watched)
        _GSV_DIRS_CACHE[base] = watched, found
        return list(found)


def _discover_gpt_sovits_dirs(base, watched):
    found = []
    seen = set()

    def add(candidate):
        watched[candidate] = sig = _stat_signature(candidate)
        if not sig or not stat.S_ISDIR(sig[0]):
            return
        try:
            resolved = Path(candidate).expanduser().resolve()
        except OSError:
            return
        key = str(resolved).casefold()
        if key not in seen and resolved.is_dir():
            seen.add(key)
            found.append(resolved)

    api_yaml = base / "data" / "config" / "api.yaml"
    watched[api_yaml] = _stat_signature(api_yaml)
    if watched[api_yaml]:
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
    watched[bundles_root] = _stat_signature(bundles_root)
    if bundles_root.is_dir():
        for key in ("gpt_sovits_v2pro", "gpt_sovits_nvidia50"):
            bdir = bundles_root / key
            watched[bdir] = _stat_signature(bdir)
            if not bdir.is_dir():
                continue
            subs = [x for x in bdir.iterdir() if not x.name.startswith(".")]
            target = subs[0] if len(subs) == 1 and subs[0].is_dir() else bdir
            watched[target] = _stat_signature(target)
            if (target / "api_v2.py").is_file() or (target / "GPT_SoVITS").is_dir():
                add(target)
    return found


MIN_FFMPEG = (4, 4)
_FFMPEG_VERSION_CACHE = {}


def ffmpeg_version(path):
    """Return (major, minor) of an ffmpeg binary, or None if it cannot be read. Cached by file stamp."""
    try:
        st = Path(path).stat()
    except OSError:
        return None
    key = (str(path), st.st_size, st.st_mtime_ns)
    if key in _FFMPEG_VERSION_CACHE:
        return _FFMPEG_VERSION_CACHE[key]
    version = None
    try:
        done = subprocess.run([str(path), "-version"], capture_output=True, text=True,
                              errors="replace", timeout=8, **_windows_flags())
        head = (done.stdout or "").splitlines()[0] if done.stdout else ""
        m = re.search(r"version\s+[nN]?(\d+)\.(\d+)", head)
        if m:
            version = (int(m.group(1)), int(m.group(2)))
        elif re.search(r"version\s+(N-|git-|\d{4}-\d{2}-\d{2})", head):
            version = (99, 0)  # nightly / git builds are always recent enough
    except (OSError, subprocess.SubprocessError, IndexError):
        version = None
    _FFMPEG_VERSION_CACHE[key] = version
    return version


def ffmpeg_usable(path):
    """The mix pipeline needs amix=normalize (ffmpeg >= 4.4). Reject older builds such as GPT-SoVITS' n4.3.2."""
    version = ffmpeg_version(path)
    return version is not None and version >= MIN_FFMPEG


def resolve_ffmpeg(python=None, app_root=None):
    """Pick the first ffmpeg that is new enough (>= 4.4, needed for amix normalize / rubberband flow)."""
    exe_name = "ffmpeg.exe" if os.name == "nt" else "ffmpeg"
    env_ff = os.environ.get("SVC_FFMPEG", "").strip()
    if env_ff and Path(env_ff).is_file() and ffmpeg_usable(env_ff):
        return str(Path(env_ff).resolve())
    roots = []
    if python:
        p = Path(python)
        roots.extend((p.parent, p.parent.parent))
    base = Path(os.path.abspath(app_root)) if app_root else INSTALL_ROOT
    roots.extend((
        base / MODEL_ROOT / "svc_venv",
        base / MODEL_ROOT / "svc_venv" / "Scripts",
        base / "runtime",
        INSTALL_ROOT / MODEL_ROOT / "svc_venv",
        INSTALL_ROOT / "runtime",
    ))
    for gsv in discover_gpt_sovits_dirs(base):
        roots.extend((gsv / "runtime", gsv))
    for folder in dict.fromkeys(roots):
        candidate = folder / exe_name
        if candidate.is_file() and ffmpeg_usable(candidate):
            return str(candidate.resolve())
    found = shutil.which("ffmpeg") or ""
    if found and ffmpeg_usable(found):
        return found
    return ""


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
    app_root = Path(app_root)
    candidates = (rooted_path(configured, app_root) if configured else None,
                  app_root / MODEL_ROOT / "seed-vc", app_root / TEST_ROOT / "seed-vc")
    for candidate in candidates:
        if candidate and (candidate / "inference.py").is_file():
            return candidate.resolve()
    return None


def _drive_free_gb(path):
    probe = Path(path)
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    try:
        return shutil.disk_usage(probe).free / (1024 ** 3)
    except OSError:
        return 0.0


def _cache_drive_allowed(path):
    target = Path(path)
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
        candidate = Path(app_root) / item
        if candidate.is_dir():
            candidate = candidate.resolve()
            if _cache_drive_allowed(candidate):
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


def _snapshot_ready(folder, files):
    return all(any(
        (sig := _stat_signature(folder / name)) and stat.S_ISREG(sig[0]) and sig[1] > 0
        for name in ((file,) if isinstance(file, str) else file)
    ) for file in files)


def cached_snapshot(repo, cache_dir, model, files):
    """Read both production and legacy Seed-VC caches without copying weights."""
    cache_dir = Path(cache_dir)
    roots = [cache_dir / "hf" / "hub", cache_dir / "hf_cache", cache_dir]
    if repo:
        repo_path = Path(repo)
        roots.extend((repo_path / "checkpoints", repo_path / "checkpoints" / "hf_cache"))
    for root in dict.fromkeys(roots):
        model_dir = root / ("models--" + model.replace("/", "--"))
        if not model_dir.is_dir():
            continue
        snapshots = model_dir / "snapshots"
        preferred = None
        try:
            revision = (model_dir / "refs" / "main").read_text(encoding="utf-8").strip()
            if re.fullmatch(r"[a-f0-9]{40}", revision):
                preferred = snapshots / revision
                if _snapshot_ready(preferred, files):
                    return preferred
        except OSError:
            pass
        for folder in sorted(snapshots.glob("*"), reverse=True):
            if folder != preferred and _snapshot_ready(folder, files):
                return folder
    return None


def missing_checkpoints(repo, cache_dir, *, force=False):
    missing = []
    with _PROBE_LOCK:
        for model, files in CHECKPOINTS.items():
            key = repo, cache_dir, model
            folder = _CHECKPOINT_CACHE.get(key)
            # A previously usable snapshot still counts even if refs/main now points elsewhere.
            if not force and folder is not None and _snapshot_ready(folder, files):
                continue
            folder = cached_snapshot(repo, cache_dir, model, files)
            if folder is None:
                _CHECKPOINT_CACHE.pop(key, None)
                missing.append(model)
            else:
                _CHECKPOINT_CACHE[key] = folder
    return missing


def _wav_files(directory):
    return sorted((p for p in directory.glob("*") if p.is_file() and p.suffix.lower() == ".wav"),
                  key=lambda p: (p.name.lower() != "ref.wav", p.name.lower()))


def _ref_sources(source_dirs, app_root):
    return tuple(
        {"value": display_path(directory, app_root),
         "label": f"{directory.name} | {'语音' if directory.parent.name == 'speech' else '模型音色'}（{len(clips)} 段）"}
        for directory, clips in source_dirs.items() if clips
    )


def _ref_candidates(source_dirs, generated_dirs, gsv_refs):
    for clips in generated_dirs.values():
        for path in clips:
            yield path, "参考音色"
    for directory, clips in source_dirs.items():
        limit = 3 if directory.parent.name == "speech" else len(clips)
        for path in clips[:limit]:
            yield path, directory.name
    for clips in gsv_refs.values():
        for path in clips[:5]:
            yield path, "GPT-SoVITS"


def _read_wave_info(path):
    try:
        with wave.open(str(path), "rb") as stream:
            return stream.getnframes(), stream.getframerate(), stream.getnchannels(), stream.getsampwidth()
    except (wave.Error, EOFError, OSError):
        return 0, 0, 0, 0


def _wave_metadata(path, signature):
    if not signature or not stat.S_ISREG(signature[0]):
        return (0, 0, 0, 0), (False, 0.0)
    key = signature[1:]  # size, mtime_ns
    with _REF_LOCK:
        cached = _WAVE_CACHE.get(path)
        if cached and cached[0] == key:
            return cached[1]
        info = _read_wave_info(path)
        frames, rate, _, _ = info
        status = (False, 0.0)
        if frames and rate:
            status = (True, frames / rate)
        elif signature[1] > 44:
            try:
                with path.open("rb") as stream:
                    header = stream.read(12)
                status = (header[:4] in (b"RIFF", b"RF64") and header[8:] == b"WAVE", 0.0)
            except OSError:
                pass
        details = info, status
        _WAVE_CACHE[path] = key, details
        return details


def _wave_info(path):
    path = Path(path).resolve()
    return _wave_metadata(path, _stat_signature(path))[0]


def _ref_status(path):
    path = Path(path).resolve()
    return _wave_metadata(path, _stat_signature(path))[1]


CHARACTER_REF_PREFIX = "character:"


def _load_characters_yaml(app_root):
    return _character_config(Path(app_root).resolve())[1]


def _character_config(root):
    path = root / "data" / "config" / "characters.yaml"
    with _REF_LOCK:
        signature = _stat_signature(path)
        cached = _CHARACTERS_CACHE.get(path)
        if cached and cached[0] == signature:
            return cached
        data, declared = [], {}
        if signature:
            try:
                import yaml
                loaded = yaml.safe_load(path.read_text(encoding="utf-8", errors="ignore"))
                if isinstance(loaded, list):
                    data = loaded
            except Exception:
                pass
        for item in data:
            if not isinstance(item, dict):
                continue
            paths = [item.get("refer_audio_path")]
            paths.extend(sp.get("voice_path") for sp in (item.get("sprites") or ()) if isinstance(sp, dict))
            for raw in paths:
                value = str(raw or "").strip()
                if value and value not in declared:
                    declared[value] = rooted_path(value, root)
        files = {path: path.parent for path in declared.values() if path.suffix.lower() == ".wav"}
        directories = tuple(dict.fromkeys(
            path.parent for path in declared.values() if path.parent.parent.name in ("speech", "models")
        ))
        cached = signature, data, declared, files, directories
        _CHARACTERS_CACHE[path] = cached
        return cached


def _list_character_refs(characters, declared, source_dirs, generated_dirs, media_dirs, fingerprints, resolved_paths):
    """Aggregate each character's dry-vocal WAVs and pick the longest valid clip."""
    buckets = {}
    order = []

    def ensure_bucket(key, name):
        norm = str(key or name or "").strip()
        if not norm:
            return None
        lk = norm.casefold()
        if lk not in buckets:
            buckets[lk] = {
                "key": norm,
                "name": str(name or norm).strip() or norm,
                "aliases": set(),
                "files": {},
            }
            order.append(lk)
        b = buckets[lk]
        if name and b["name"] == b["key"]:
            b["name"] = str(name).strip()
        b["aliases"].add(norm.casefold())
        b["aliases"].add(b["name"].casefold())
        return b

    def add_wav(bucket, wav_path):
        resolved = resolved_paths.get(wav_path)
        if not resolved or resolved.suffix.lower() != ".wav":
            return
        bucket["files"][str(resolved).casefold()] = (resolved, fingerprints[wav_path])

    def add_dir_wavs(bucket, directory):
        for wav in media_dirs.get(directory, ()):
            add_wav(bucket, wav)

    # 1. Characters declared in data/config/characters.yaml
    aliases_to_dirs = {}
    for directory in source_dirs:
        aliases_to_dirs.setdefault(directory.name.casefold(), []).append(directory)
    for item in characters:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or "").strip()
        prefix = str(item.get("sprite_prefix") or "").strip()
        if not (name or prefix):
            continue
        key = prefix or name
        bucket = ensure_bucket(key, name or key)
        if bucket is None:
            continue
        if prefix:
            bucket["aliases"].add(prefix.casefold())
        ref_raw = str(item.get("refer_audio_path") or "").strip()
        if ref_raw:
            ref_p = declared[ref_raw]
            add_wav(bucket, ref_p)
            if ref_p.parent in media_dirs and ref_p.parent.parent.name in ("models", "speech"):
                bucket["aliases"].add(ref_p.parent.name.casefold())
                add_dir_wavs(bucket, ref_p.parent)
        seen_dirs = set()
        for sp in item.get("sprites") or ():
            if not isinstance(sp, dict):
                continue
            vp = str(sp.get("voice_path") or "").strip()
            if not vp:
                continue
            vp_path = declared[vp]
            add_wav(bucket, vp_path)
            if vp_path.parent not in seen_dirs and vp_path.parent in media_dirs:
                seen_dirs.add(vp_path.parent)
                if vp_path.parent.parent.name in ("speech", "models"):
                    bucket["aliases"].add(vp_path.parent.name.casefold())
                    add_dir_wavs(bucket, vp_path.parent)
        for alias in list(bucket["aliases"]):
            for child in aliases_to_dirs.get(alias, ()):
                add_dir_wavs(bucket, child)

    # 2. Standalone folders under data/speech/* and data/models/* not listed in characters.yaml
    for directory, clips in source_dirs.items():
        if not clips:
            continue
        dlow = directory.name.casefold()
        matched = next((buckets[k] for k in order if dlow in buckets[k]["aliases"]), None)
        if matched is None:
            matched = ensure_bucket(directory.name, directory.name)
        if matched is not None:
            for wav in clips:
                add_wav(matched, wav)

    # 3. Synthesized reference clips under data/nanami_cover/svc_refs and legacy tmp/svc_test/refs
    for clips in generated_dirs.values():
        for wav in clips:
            stem_low = wav.stem.casefold()
            for k in order:
                b = buckets[k]
                if any(stem_low == a or stem_low.startswith(a + "_") or stem_low.startswith(a + "-")
                       for a in b["aliases"] if a):
                    add_wav(b, wav)

    results = []
    for k in order:
        b = buckets[k]
        scored = []
        for wav, signature in b["files"].values():
            _, (ok, duration) = _wave_metadata(wav, signature)
            if ok:
                scored.append(((duration, signature[1]), wav))
        if not scored:
            continue
        scored.sort(key=lambda item: item[0], reverse=True)
        (best_dur, _best_size), best_path = scored[0]
        results.append({
            "key": b["key"],
            "value": f"{CHARACTER_REF_PREFIX}{b['key']}",
            "name": b["name"],
            "aliases": frozenset(b["aliases"]),
            "path": best_path,
            "duration_s": best_dur,
            "clip_count": len(scored),
        })
    return results


@dataclass(frozen=True)
class ReferenceCatalog:
    characters: tuple
    choices: dict
    sources: tuple
    candidates: tuple


def _wav_inventory(directory):
    try:
        with os.scandir(directory) as entries:
            files = []
            for entry in entries:
                if not entry.name.lower().endswith(".wav"):
                    continue
                try:
                    st = entry.stat()
                except OSError:
                    files.append((entry.name, None))
                    continue
                if stat.S_ISREG(st.st_mode):
                    files.append((entry.name, (st.st_mode, st.st_size, st.st_mtime_ns)))
            return tuple(files)
    except OSError:
        return None


def _source_tree(parents):
    sources = {}
    for parent in parents:
        children = {}
        try:
            with os.scandir(parent) as entries:
                for entry in entries:
                    try:
                        st = entry.stat()
                    except OSError:
                        continue
                    if stat.S_ISDIR(st.st_mode):
                        children[parent / entry.name] = (st.st_mode, st.st_size, st.st_mtime_ns)
        except OSError:
            continue
        sources.update(sorted(children.items()))
    return sources


def reference_catalog(app_root):
    """Share one inventory across character, file and source selectors."""
    key = Path(os.path.abspath(app_root))
    with _REF_LOCK:
        cached = _REF_CATALOG_CACHE.get(key)
        root, previous_fingerprint, previous_inventory, previous_catalog = cached or (key.resolve(), None, {}, None)
        config_sig, characters, declared, declared_files, declared_dirs = _character_config(root)
        parents = (root / "data/speech", root / "data/models")
        directories = _source_tree(parents)
        source_paths = tuple(directories)
        generated_paths = (root / REF_ROOT, root / TEST_ROOT / "refs")
        gsv_paths = tuple(gsv / "refs" for gsv in discover_gpt_sovits_dirs(root))
        for directory in (*generated_paths, *gsv_paths, *declared_dirs):
            if directory not in directories:
                directories[directory] = _stat_signature(directory)
        inventory = {}
        for directory, sig in directories.items():
            if sig and stat.S_ISDIR(sig[0]):
                # Empty directories only need another scan when their entries change.
                entries = () if previous_inventory.get(directory) == (sig, ()) else _wav_inventory(directory)
                inventory[directory] = sig, entries
        explicit = {
            path: sig for path, parent in declared_files.items()
            if parent not in inventory and (sig := _stat_signature(path)) and stat.S_ISREG(sig[0])
        }
        fingerprint = config_sig, source_paths, generated_paths, gsv_paths, inventory, explicit
        if fingerprint == previous_fingerprint:
            return previous_catalog

        media_dirs = {}
        fingerprints = dict(explicit)
        for directory, (_, entries) in inventory.items():
            paths = []
            for name, signature in sorted(entries or (), key=lambda item: (item[0].lower() != "ref.wav", item[0].lower())):
                if not signature:
                    continue
                path = directory / name
                fingerprints[path] = signature
                paths.append(path)
            media_dirs[directory] = paths
        resolved_paths = {}
        for path in fingerprints:
            try:
                resolved_paths[path] = path.resolve()
            except OSError:
                continue
        source_dirs = {p: media_dirs.get(p, ()) for p in source_paths}
        generated_dirs = {p: media_dirs.get(p, ()) for p in generated_paths}
        gsv_refs = {p: media_dirs.get(p, ()) for p in gsv_paths}
        refs = tuple(_list_character_refs(
            characters, declared, source_dirs, generated_dirs, media_dirs, fingerprints, resolved_paths,
        ))
        candidates = tuple(_ref_candidates(source_dirs, generated_dirs, gsv_refs))
        choices = _ref_choices(root, refs, candidates, fingerprints, resolved_paths)
        catalog = ReferenceCatalog(refs, choices, _ref_sources(source_dirs, root), candidates)
        _REF_CATALOG_CACHE[key] = root, fingerprint, inventory, catalog
        return catalog


def list_character_refs(app_root):
    return [{**ref, "aliases": set(ref["aliases"])} for ref in reference_catalog(app_root).characters]


def list_ref_source_dirs(app_root, *, catalog=None):
    catalog = catalog if catalog is not None else reference_catalog(app_root)
    return [item.copy() for item in catalog.sources]


def resolve_character_ref(selector, app_root, *, catalog=None):
    raw = str(selector or "").strip()
    if raw.lower().startswith(CHARACTER_REF_PREFIX):
        raw = raw[len(CHARACTER_REF_PREFIX):].strip()
    if not raw:
        return None
    target = raw.casefold()
    catalog = catalog if catalog is not None else reference_catalog(app_root)
    for item in catalog.characters:
        if item["key"].casefold() == target or item["name"].casefold() == target or target in item["aliases"]:
            return {**item, "aliases": set(item["aliases"])}
    return None


def resolve_ref_audio(ref_value, app_root, character_name="", *, catalog=None):
    """Resolve either `character:<key>`, an explicit path, or automatic character longest dry vocal."""
    raw = str(ref_value or "").strip()
    if raw.lower().startswith(CHARACTER_REF_PREFIX):
        found = resolve_character_ref(raw, app_root, catalog=catalog)
        return found["path"] if found else None
    if raw:
        return rooted_path(raw, app_root)
    return default_ref_audio(app_root, character_name=character_name, catalog=catalog)


def ref_display_label(ref_value, app_root, character_name=""):
    raw = str(ref_value or "").strip()
    if raw.lower().startswith(CHARACTER_REF_PREFIX):
        found = resolve_character_ref(raw, app_root)
        return found["name"] if found else raw[len(CHARACTER_REF_PREFIX):]
    if not raw and character_name:
        found = resolve_character_ref(character_name, app_root)
        if found:
            return found["name"]
    path = resolve_ref_audio(raw, app_root, character_name=character_name)
    return path.stem if path else ""


def _ref_choices(root, refs, candidates, fingerprints, resolved_paths):
    options = {}
    for item in refs:
        dur_text = f"{item['duration_s']:.1f} 秒" if item["duration_s"] else "可用"
        label = f"角色最长干声 | {item['name']}（{dur_text}，{item['path'].stem}）"
        options[item["value"]] = {"value": item["value"], "label": label}
    for path, group in candidates:
        resolved = resolved_paths.get(path)
        if resolved is not None:
            value = resolved.relative_to(root).as_posix() if resolved.is_relative_to(root) else resolved.as_posix()
            options[value] = _ref_choice(value, resolved, group, fingerprints[path], stem=path.stem)
    return options


def list_ref_audio_choices(app_root, current_ref="", *, catalog=None):
    catalog = catalog if catalog is not None else reference_catalog(app_root)
    options = [item.copy() for item in catalog.choices.values()]
    if current_ref and current_ref not in catalog.choices:
        if str(current_ref).lower().startswith(CHARACTER_REF_PREFIX):
            name = str(current_ref)[len(CHARACTER_REF_PREFIX):]
            options.append({"value": current_ref, "label": f"角色最长干声 | {name}（未找到干声）"})
        else:
            path = rooted_path(current_ref, app_root)
            options.append(_ref_choice(current_ref, path, "已选", _stat_signature(path)))
    return options


def _ref_choice(value, path, group, signature, *, stem=None):
    _, (_, duration) = _wave_metadata(path, signature)
    detail = "文件不可用"
    if signature:
        detail = f"{duration:.1f} 秒" if duration else f"{signature[1] / 1024:.0f} KB"
    return {"value": value, "label": f"{group} | {stem or path.stem}（{detail}）"}


def default_ref_audio(app_root, character_name="", *, catalog=None):
    if character_name:
        catalog = catalog if catalog is not None else reference_catalog(app_root)
        found = resolve_character_ref(character_name, app_root, catalog=catalog)
        if found:
            return found["path"]
    for relative in (REF_ROOT / "nanami_ref_9s.wav", TEST_ROOT / "refs/nanami_ref_9s.wav",
                     Path("data/speech/nanami/ref.wav")):
        path = Path(app_root) / relative
        if _ref_status(path)[0]:
            return path.resolve()
    catalog = catalog if catalog is not None else reference_catalog(app_root)
    if catalog.characters:
        return catalog.characters[0]["path"]
    return next((path.resolve() for path, _ in catalog.candidates if _ref_status(path)[0]), None)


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
    invalidate_ref_cache()
    return {"path": str(output), "duration_s": len(samples) / RATE, "clips": used, "peak_dbfs": -1.0}


def _windows_flags():
    return {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}


def probe_gpu(force=False):
    global _GPU_CACHE
    with _PROBE_LOCK:
        if force or _GPU_CACHE is None or time.monotonic() >= _GPU_CACHE[0]:
            result = _probe_gpu()
            _GPU_CACHE = time.monotonic() + (600 if result["ok"] else 30), result
        return _GPU_CACHE[1].copy()


def _probe_gpu():
    """Fast NVIDIA GPU & VRAM probe without importing torch."""
    smi = shutil.which("nvidia-smi")
    system_root = os.environ.get("SystemRoot") if os.name == "nt" else None
    if not smi and system_root:
        fallback = Path(system_root) / "System32" / "nvidia-smi.exe"
        if fallback.is_file():
            smi = str(fallback)
    if not smi:
        return {"ok": False, "name": "", "vram_mb": 0, "detail": "未检测到 NVIDIA 显卡驱动（nvidia-smi）"}
    try:
        for columns in ("name,memory.total,compute_cap,driver_version", "name,memory.total,compute_cap", "name,memory.total"):
            done = subprocess.run(
                [smi, f"--query-gpu={columns}", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, errors="replace", timeout=3, **_windows_flags(),
            )
            if done.returncode == 0 and done.stdout.strip():
                break
        else:
            return {"ok": False, "name": "", "vram_mb": 0, "detail": "未检测到可用 NVIDIA GPU"}
        first = done.stdout.strip().splitlines()[0]
        parts = [p.strip() for p in first.split(",")]
        name = parts[0] if parts else "NVIDIA GPU"
        vram_mb = int(float(parts[1])) if len(parts) > 1 and parts[1].replace(".", "", 1).isdigit() else 0
        vram_gb = vram_mb / 1024 if vram_mb else 0.0
        detail = f"{name}（{vram_gb:.1f} GB 显存）" if vram_mb else name
        result = {"ok": True, "name": name, "vram_mb": vram_mb, "detail": detail}
        if len(parts) > 2:
            major, _, minor = parts[2].partition(".")
            if major.isdecimal() and minor.isdecimal():
                result.update(major=int(major), minor=int(minor))
        if len(parts) > 3 and parts[3]:
            driver_version = parts[3]
            driver = re.match(r"(\d+)", driver_version)
            result.update(driver_version=driver_version, driver_major=int(driver[1]) if driver else 0)
        return result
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


def _run_python_probe(python, app_root):
    try:
        check = subprocess.run(
            [str(python), "-B", "-c",
             "from importlib.util import find_spec; import sys; "
             "sys.exit(not all(find_spec(n) for n in ('torch','torchaudio','transformers','scipy','audio_separator')))"],
            cwd=app_root, env=python_environment(python, app_root), capture_output=True,
            text=True, errors="replace", timeout=4, **_windows_flags(),
        )
        if check.returncode == 0:
            return ""
        return f"SVC Python 不可用（{check.stderr.strip() or '缺少 Seed-VC 或分离运行依赖'}）"
    except (OSError, subprocess.TimeoutExpired) as exc:
        return f"SVC Python 无法启动（{exc}）"


def _probe_python(python, app_root, force):
    portable = Path(app_root) / TEST_ROOT / "cache/tmp/python311_v2/python.exe"
    bases = (python.parent, python.parent.parent)
    if python == portable:
        bases += (Path(app_root) / TEST_ROOT / "venv",)
    watched = [python]
    for base in dict.fromkeys(bases):
        watched.append(base / "pyvenv.cfg")
        if os.name == "nt":
            watched.append(base / "Lib/site-packages")
        else:
            watched.extend(lib / "site-packages" for lib in (base / "lib").glob("python*"))
    signature = tuple((p, _stat_signature(p)) for p in watched)
    key = python, Path(app_root)
    with _PROBE_LOCK:
        cached = _PYTHON_CACHE.get(key)
        if not force and cached and cached[0] == signature and time.monotonic() < cached[1]:
            return cached[2]
        error = _run_python_probe(python, app_root)
        _PYTHON_CACHE[key] = signature, time.monotonic() + 120, error
        return error


def probe_svc_env(cfg, app_root, force=False, *, catalog=None):
    app_root = Path(app_root).resolve()
    if force:
        discover_gpt_sovits_dirs(app_root, force=True)
    python = resolve_svc_python(cfg.svc_python, app_root)
    if python == Path(sys.executable) and getattr(cfg, "runner_python", ""):
        python = resolve_svc_python(cfg.runner_python, app_root)
    repo = resolve_svc_repo(cfg.svc_repo, app_root)
    cache = resolve_svc_cache(cfg.svc_cache_dir, app_root)
    ref = resolve_ref_audio(cfg.svc_ref_audio, app_root, character_name=getattr(cfg, "character_name", ""), catalog=catalog)
    ref_ok, duration = _wave_metadata(ref, _stat_signature(ref))[1] if ref else (False, 0.0)
    ffmpeg = resolve_ffmpeg(python, app_root)
    ffmpeg_ok = bool(ffmpeg)
    python_error = _probe_python(python, app_root, force)
    python_ok = not python_error
    errors = [python_error] if python_error else []
    if not repo:
        errors.append("找不到 Seed-VC 仓库")
    if not ffmpeg_ok:
        errors.append("找不到 ffmpeg")
    missing_ckpts = missing_checkpoints(repo, cache, force=force)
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
        "gpu": probe_gpu(force=force), "disk": disk_status(cache),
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
