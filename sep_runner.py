"""把 audio-separator 的重活挪到**独立子进程**里跑。

为什么非挪不可（2026-11-13 实测踩的坑）：

    19:06:53  源音频：…BV1JHLUz4EUy…/download/source.wav
    19:06:56  分离人声/伴奏（audio-separator）：vocals_mel_band_roformer.ckpt
    （然后就没了——没有 done，也没有 error）

Roformer 模型 913 MB，加上宿主自己的模型，在 8GB 的笔记本卡上一挤，进程直接没了；
**在同一个进程里跑**的话，陪葬的还有整个 runner：插件那边只看到"没有输出"，
既不知道是崩了还是还在算，界面就停在「取音源」上不动了。

所以：模型推理一律子进程。崩了能拿到退出码，慢了我们能超时杀掉。

用法（由 runner.py 调用）：
    python sep_runner.py --mode separate --input X --output-dir Y --model M [--model-dir D] [--timeout 900]
pipeline 模式在同一子进程里按顺序分离人声、分离和声和去混响。
stdout 逐行发送 JSON 日志，最后一行给出状态和产物路径。
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import re
import sys
import threading
import time
import traceback
from pathlib import Path

if __name__ == "__main__":
    sys.path.append(sys.path.pop(0))  # Let torch import the standard library queue.


def emit(**payload) -> None:
    print(json.dumps(payload, ensure_ascii=False), flush=True)


BS_DEREVERB_MODEL = "dereverb_bs_roformer_anvuew_sdr_22.5050.ckpt"
_BS_DEREVERB_REPO = (
    "https://huggingface.co/anvuew/dereverb_bs_roformer/resolve/5f92b826c1a8787131131cf3eb39ccf652917423"
)
EXTRA_MODELS = {
    BS_DEREVERB_MODEL: {
        BS_DEREVERB_MODEL: f"{_BS_DEREVERB_REPO}/{BS_DEREVERB_MODEL}",
        Path(BS_DEREVERB_MODEL).with_suffix(".yaml").name: f"{_BS_DEREVERB_REPO}/config.yaml",
    },
}


def validate_overlap(value: object) -> int:
    return {"2": 2, "4": 4, "8": 8}.get(str(value).strip(), 2)


def register_extra_models(separator_class) -> None:
    """Resolve the lightweight BS-Roformer checkpoint and its YAML sidecar."""
    if getattr(separator_class, "_nanami_extra_registered", False):
        return
    original = separator_class.download_model_files

    def download_model_files(self, model_filename):
        if model_filename != BS_DEREVERB_MODEL:
            return original(self, model_filename)
        directory = Path(self.model_file_dir)
        weights = directory / model_filename
        config = weights.with_suffix(".yaml")
        for filename, url in EXTRA_MODELS[model_filename].items():
            self.download_file_if_not_exists(url, str(directory / filename))
        return model_filename, "MDXC", "BS-Roformer Dereverb (anvuew)", str(weights), config.name

    separator_class.download_model_files = download_model_files
    separator_class._nanami_extra_registered = True


def _tune_gpu(sep, torch) -> bool:
    """打开 TF32，并给模型套 fp16 autocast（实测分离 41→24s、去混响 27→18s）。

    权重保持 fp32，只用 autocast 包前向：整模型 `.half()` 会把 STFT 的窗也半精度化，
    直接报 `mat1 and mat2 must have the same dtype`。
    想按 fp32 跑（怀疑音质变了）：设 NANAMI_COVER_FP32=1。
    """
    if str(os.environ.get("NANAMI_COVER_FP32", "")).strip().lower() in ("1", "true", "yes"):
        return False
    try:
        if not torch.cuda.is_available():
            return False
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        # 不开 cudnn.benchmark：进程级开关，形状一变就 autotune（换声那步会被拖慢）
        net = getattr(getattr(sep, "model_instance", None), "model_run", None)
        if net is None:
            return False
        original = net.forward

        def forward(*args, **kwargs):
            with torch.autocast("cuda", dtype=torch.float16):
                return original(*args, **kwargs)

        net.forward = forward
        return True
    except Exception:  # noqa: BLE001
        return False


def _download_only(args: argparse.Namespace) -> int:
    """只把模型准备好（缺了就下），不跑推理。

    下载进度由 audio-separator 用 tqdm 刷到 stderr，父进程按行解析。
    下载过程只准备文件与配置，避免占用换声任务的显存。
    这里负责三件事：说清楚要下什么、下完**确认文件真的在**、把字节数报回去。
    """
    try:
        from audio_separator.separator import Separator
        register_extra_models(Separator)
    except Exception as exc:  # noqa: BLE001
        emit(status="error", message=f"audio-separator 不可用：{type(exc).__name__}: {exc}")
        return 2

    folder = Path(args.model_dir) if args.model_dir else Path(".")
    started = time.time()
    try:
        import inspect

        folder.mkdir(parents=True, exist_ok=True)
        kwargs: dict = {"model_file_dir": str(folder)}
        if "info_only" in inspect.signature(Separator).parameters:
            kwargs["info_only"] = True
        emit(status="log", message=f"准备模型 {args.model}（目录 {folder}）")
        sep = Separator(**kwargs)
        download = getattr(sep, "download_model_and_data", None) or sep.download_model_files
        download(args.model)
        target = folder / args.model
        size = target.stat().st_size if target.is_file() else 0
        if size <= 0:
            # 有的模型要的是 sidecar（yaml + ckpt），落盘名字跟 model 参数不完全一样
            fresh = [one for one in folder.glob("*")
                     if one.is_file() and one.stat().st_mtime >= started - 5]
            size = max((one.stat().st_size for one in fresh), default=0)
        elapsed = time.time() - started
        emit(status="log", message=f"模型就绪 {args.model}（{size / 1048576:.0f} MB，{elapsed:.1f}s）")
        emit(
            status="ok",
            files=[str(target)] if target.is_file() else [],
            bytes=int(size),
            model=args.model,
            elapsed=round(elapsed, 1),
        )
        return 0
    except Exception as exc:  # noqa: BLE001
        traceback.print_exc(file=sys.stderr)
        emit(status="error", message=f"下载/加载失败：{type(exc).__name__}: {exc}")
        return 1


def pick_stem(files: list[Path], *aliases: str) -> Path | None:
    for path in files:
        # A downstream stage's filename can also contain earlier stem labels.
        labels = re.findall(r"\(([^)]+)\)_", path.name)
        if labels and labels[-1].strip().lower() in aliases and path.is_file():
            return path
    return None


def pick_pair(files: list[Path], *, karaoke: bool = False) -> tuple[Path, Path]:
    vocal_aliases = ("vocal", "vocals", "voice")
    other_aliases = ("instrumental", "instrument", "other", "accompaniment", "no vocals", "no_vocals")
    if karaoke:
        vocal_aliases += ("lead", "lead vocals", "lead_vocals", "main vocal", "main vocals")
        other_aliases += ("backing", "backing vocals", "backing_vocals", "karaoke")
    vocals = pick_stem(files, *vocal_aliases)
    other = pick_stem(files, *other_aliases)
    if vocals is None or other is None:
        raise RuntimeError(f"分离产物认不出来：{[path.name for path in files]}")
    return vocals, other


def pick_dry(files: list[Path]) -> Path:
    dry = pick_stem(files, "noreverb", "dry", "no_reverb", "no reverb", "no echo", "no_echo", "noecho")
    if dry is not None:
        return dry
    # Older deecho models can emit generic stem labels.
    for path in files:
        if path.is_file() and "reverb" not in path.name.lower():
            return path
    raise RuntimeError(f"去混响没有产出干声：{[path.name for path in files]}")


def _free_gpu(torch) -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _separate(source: Path, out_dir: Path, model: str, model_dir: str,
              args: argparse.Namespace, torch, separator_class) -> list[Path]:
    started = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    mdxc = {"segment_size": args.segment_size if args.segment_size > 0 else 256,
            "override_model_segment_size": args.segment_size > 0,
            "batch_size": 1, "overlap": args.overlap if args.overlap >= 0 else 2, "pitch_shift": 0}
    kwargs = {"output_dir": str(out_dir), "mdxc_params": mdxc}
    if model_dir:
        kwargs["model_file_dir"] = model_dir
    emit(status="log", message=f"mdxc 参数 segment={mdxc['segment_size']} overlap={mdxc['overlap']}")
    sep = None
    try:
        sep = separator_class(**kwargs)
        emit(status="log", message=f"加载模型 {model}")
        sep.load_model(model_filename=model)
        if _tune_gpu(sep, torch):
            emit(status="log", message="精度：fp16 autocast + TF32")
        emit(status="log", message=f"加载完成 {time.perf_counter() - started:.1f}s，开始推理")
        produced = sep.separate(str(source)) or []
    finally:
        del sep
        _free_gpu(torch)
    emit(status="log", message=f"推理完成 {time.perf_counter() - started:.1f}s")
    return [path if path.is_absolute() else out_dir / path.name for path in map(Path, produced)]


def _pipeline(source: Path, out_dir: Path, args: argparse.Namespace, torch, separator_class) -> dict:
    def run(stage_source: Path, stage_dir: Path, model: str, model_dir: str) -> list[Path]:
        return _separate(stage_source, stage_dir, model, model_dir or args.model_dir,
                         args, torch, separator_class)

    emit(status="log", message=f"分离人声/伴奏（audio-separator）：{args.model}")
    files = run(source, out_dir, args.model, args.model_dir)
    vocals, instrumental = pick_pair(files)
    backing = dry = None
    errors = {}
    if args.karaoke_model.lower().endswith(".ckpt"):
        emit(status="log", message=f"和声分离（两段分离）：{args.karaoke_model}")
        try:
            karaoke_out = Path(args.karaoke_out_dir) if args.karaoke_out_dir else out_dir.parent / "stems"
            stems = run(vocals, karaoke_out, args.karaoke_model, args.karaoke_model_dir)
            vocals, backing = pick_pair(stems, karaoke=True)
            files.extend(stems)
        except Exception as exc:  # noqa: BLE001
            errors["karaoke_error"] = f"{type(exc).__name__}: {exc}"
            emit(status="log", message=f"和声分离失败，改用完整人声：{errors['karaoke_error']}")
        if errors:
            _free_gpu(torch)
    if args.dereverb_model:
        emit(status="log", message=f"去混响（audio-separator）：{args.dereverb_model}")
        try:
            dereverb_out = Path(args.dereverb_out_dir) if args.dereverb_out_dir else out_dir.parent / "dereverb"
            stems = run(vocals, dereverb_out, args.dereverb_model, args.dereverb_model_dir)
            dry = pick_dry(stems)
            files.extend(stems)
        except Exception as exc:  # noqa: BLE001
            errors["dereverb_error"] = f"{type(exc).__name__}: {exc}"
            emit(status="log", message=f"去混响失败，改用原人声：{errors['dereverb_error']}")
    return {"vocals": str(vocals), "instrumental": str(instrumental),
            "backing": str(backing) if backing else None, "dereverb": str(dry) if dry else None,
            "files": [str(path) for path in files], **errors}


def _timeout(seconds: float) -> None:
    emit(status="error", message=f"推理超时（>{seconds:g}s）")
    os._exit(124)


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("separate", "dereverb", "pipeline", "download"), required=True)
    parser.add_argument("--input", default="")
    parser.add_argument("--output-dir", default="")
    parser.add_argument("--model", required=True)
    parser.add_argument("--model-dir", default="")
    parser.add_argument("--karaoke-model", default="")
    parser.add_argument("--karaoke-out-dir", default="")
    parser.add_argument("--karaoke-model-dir", default="")
    parser.add_argument("--dereverb-model", default="")
    parser.add_argument("--dereverb-out-dir", default="")
    parser.add_argument("--dereverb-model-dir", default="")
    parser.add_argument("--timeout", type=float, default=1800.0, help="这段推理自己的上限（秒）")
    parser.add_argument("--segment-size", type=int, default=0,
                        help="Roformer 的 segment_size；给 0 用库默认（256）。显存吃紧时调小更快")
    parser.add_argument("--overlap", type=int, default=-1,
                        help="Roformer 的 overlap；给 -1 用快速档（2）。调小更快、接缝略糙")
    args = parser.parse_args(argv)

    if args.mode == "download":
        return _download_only(args)

    source = Path(args.input)
    out_dir = Path(args.output_dir)
    if not source.is_file():
        emit(status="error", message=f"找不到输入：{source}")
        return 2
    started = time.perf_counter()
    watchdog = threading.Timer(args.timeout, _timeout, args=(args.timeout,))
    watchdog.daemon = True
    watchdog.start()
    try:
        import torch
        from audio_separator.separator import Separator

        cuda = torch.cuda.is_available()
        if cuda:
            emit(status="log", message=f"CUDA：{torch.cuda.get_device_name(0)}")
        register_extra_models(Separator)
        if args.mode == "pipeline":
            result = _pipeline(source, out_dir, args, torch, Separator)
        else:
            files = _separate(source, out_dir, args.model, args.model_dir, args, torch, Separator)
            result = {"files": [str(path) for path in files]}
        if cuda:
            result["peak_cuda_reserved_bytes"] = torch.cuda.max_memory_reserved()
        emit(status="ok", elapsed=round(time.perf_counter() - started, 3), **result)
        return 0
    except Exception as exc:  # noqa: BLE001
        traceback.print_exc(file=sys.stderr)
        emit(status="error", message=f"{type(exc).__name__}: {exc}")
        return 1
    finally:
        watchdog.cancel()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
