"""三轨分离（主唱 / 伴唱 / 伴奏）——duality kara2 student 的 ONNX 推理端。

模型：`musetric/mel-band-roformer-duality-kara2-student` 的 ONNX 导出
（`Acapellas/mel-band-roformer-duality-kara2-student-onnx`，Apache-2.0）。

它是"网络核心"：**STFT / iSTFT / 分块 / 复数打包都在我们这边做**，所以这个文件负责 host 端：

    11 秒一块 → stft → [1, 2050, 1100, 2] → ONNX → masks [2, 2050, 1100, 2]
      vocals       = stft * masks[0]
      backing      = vocals * masks[1]
      lead         = vocals - backing
      instrumental = mix - vocals

块之间按 25% 重叠 + 线性淡入淡出叠加，避免接缝。

为什么单独用一个文件：它依赖 onnxruntime，而 onnxruntime 的 CUDA 版装在独立目录
（`<app_root>/data/models/nanami_cover/ort-gpu`），只在跑这一步时才加进 sys.path，
不污染流水线环境（audio-separator 还在用系统那份 onnxruntime）。
"""

from __future__ import annotations

import os
import sys
import wave
from pathlib import Path
from typing import Any, Callable

MODEL_NAME = "duality_kara2_student_core_t1100.onnx"

FRAMES = 1100           # 图里写死的 T
N_FFT = 2048
HOP = 441
CHUNK = (FRAMES - 1) * HOP     # 485100 样点 ≈ 11.0 秒
OVERLAP = 0.25
PROVIDERS = ("CUDAExecutionProvider", "CPUExecutionProvider")
_TRT_DLL_HANDLES: dict[str, Any] = {}


def ort_libs_dir(app_root: Path) -> Path:
    return Path(app_root) / "data" / "models" / "nanami_cover" / "ort-gpu"


def assets(app_root: Path) -> tuple[Path, Path]:
    """→ (onnx 路径, onnxruntime-gpu 目录)"""
    onnx = Path(app_root) / "data" / "models" / "nanami_cover" / "duality" / MODEL_NAME
    return onnx, ort_libs_dir(app_root)


def _trt_libs_dir(app_root: Path) -> Path:
    return Path(app_root) / "data" / "models" / "nanami_cover" / "trt-libs"


def _attach_trt_libs(app_root: Path, trt_dir: Path | None = None) -> bool:
    trt_dir = Path(trt_dir) if trt_dir is not None else _trt_libs_dir(app_root)
    if not (trt_dir / "nvinfer_10.dll").is_file():
        return False
    path_str = str(trt_dir)
    cur = os.environ.get("PATH", "")
    if path_str.lower() not in cur.lower().split(os.pathsep):
        os.environ["PATH"] = path_str + os.pathsep + cur
    if hasattr(os, "add_dll_directory") and path_str not in _TRT_DLL_HANDLES:
        try:
            _TRT_DLL_HANDLES[path_str] = os.add_dll_directory(path_str)
        except OSError:
            pass
    return True


def available(app_root: Path) -> bool:
    onnx, ort_dir = assets(app_root)
    return onnx.is_file() and (onnx.with_suffix(".onnx.data").is_file()
                               or Path(str(onnx) + ".data").is_file()) and ort_dir.is_dir()


def _read(path: Path) -> tuple[Any, int]:
    import numpy as np

    with wave.open(str(path), "rb") as reader:
        channels = reader.getnchannels()
        rate = reader.getframerate()
        raw = reader.readframes(reader.getnframes())
    data = np.frombuffer(raw, dtype=np.int16).astype("float32") / 32768.0
    if channels > 1:
        return data.reshape(-1, channels).T, rate
    return data[None, :], rate


def _write(path: Path, data: Any, rate: int) -> None:
    import numpy as np

    path.parent.mkdir(parents=True, exist_ok=True)
    clean = np.nan_to_num(data, nan=0.0, posinf=1.0, neginf=-1.0)
    pcm = (np.clip(clean, -1.0, 1.0) * 32767).astype("int16")
    with wave.open(str(path), "wb") as writer:
        writer.setnchannels(data.shape[0])
        writer.setsampwidth(2)
        writer.setframerate(rate)
        writer.writeframes(pcm.T.tobytes())


def open_trt_session(
    onnx_path: Path,
    ort_dir: Path,
    app_root: Path,
    *,
    cache_dir: Path | None = None,
    disable_ort_opt: bool = False,
    builder_opt_level: int | None = None,
    timing_cache: bool = False,
    max_workspace_bytes: int = 2 << 30,
    trt_libs: Path | None = None,
    require_trt: bool = False,
    allow_cuda_fallback: bool = True,
    fp16: bool | None = None,
    cuda_only: bool = False,
) -> tuple[Any, str, bool]:
    """创建带 TensorRT 缓存与 CUDA 回退的 ONNX Runtime 会话。"""
    import torch

    if str(ort_dir) not in sys.path:
        sys.path.insert(0, str(ort_dir))
    trt_ready = not cuda_only and (
        require_trt or os.environ.get("NANAMI_COVER_TRT", "1").strip().lower() not in ("0", "false", "no", "off")
    ) and _attach_trt_libs(app_root, trt_libs)
    if require_trt and not trt_ready:
        raise RuntimeError("TensorRT 运行库缺少 nvinfer_10.dll")
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.graph_optimization_level = (
        ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        if disable_ort_opt
        else ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    )
    cuda_provider = ("CUDAExecutionProvider", {
        "arena_extend_strategy": "kSameAsRequested",
        "cudnn_conv_algo_search": "HEURISTIC",
    })
    base_providers = [
        cuda_provider if item == "CUDAExecutionProvider" else item
        for item in PROVIDERS
    ]
    providers: list[Any] = list(base_providers if allow_cuda_fallback or cuda_only else ("CPUExecutionProvider",))
    if require_trt:
        providers = []
    if trt_ready:
        trt_cache = cache_dir or (onnx_path.parent / "trt_cache")
        trt_cache.mkdir(parents=True, exist_ok=True)
        if fp16 is None:
            fp16 = os.environ.get("NANAMI_COVER_TRT_FP16", "1").strip().lower() not in ("0", "false", "no", "off")
        trt_opts: dict[str, Any] = {
            "trt_fp16_enable": fp16,
            "trt_engine_cache_enable": True,
            "trt_engine_cache_path": str(trt_cache),
            "trt_max_workspace_size": max_workspace_bytes,
        }
        if timing_cache:
            trt_opts["trt_timing_cache_enable"] = True
            trt_opts["trt_timing_cache_path"] = str(trt_cache)
        if builder_opt_level is not None:
            trt_opts["trt_builder_optimization_level"] = builder_opt_level
        providers = [("TensorrtExecutionProvider", trt_opts), *base_providers]
    # Disable ORT's constructor retry as well as its inference-time fallback.
    if require_trt or cuda_only:
        # ORT initializes the fallback flag in its constructor. A subclass
        # keeps the retry disabled when the provider initialization fails.
        class StrictSession(ort.InferenceSession):
            def __setattr__(self, name, value):
                super().__setattr__(name, False if name == "_enable_fallback" else value)

        session = StrictSession(str(onnx_path), sess_options=opts, providers=providers)
        session.disable_fallback()
    else:
        session = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=providers)
    provider = session.get_providers()[0]
    if require_trt and provider != "TensorrtExecutionProvider":
        raise RuntimeError(f"无法启用 TensorrtExecutionProvider（当前 {provider}）")
    if cuda_only and provider != "CUDAExecutionProvider":
        raise RuntimeError(f"无法启用 CUDAExecutionProvider（当前 {provider}）")
    use_cuda_io = provider in ("TensorrtExecutionProvider", "CUDAExecutionProvider") and torch.cuda.is_available()
    return session, provider, use_cuda_io


def run_onnx_io(
    session: Any,
    in_name: str,
    in_tensor: Any,
    out_name: str,
    out_tensor: Any,
    use_cuda_io: bool,
) -> Any:
    """运行单次 ONNX 推理（优先 CUDA IOBinding）并过滤异常值。"""
    import numpy as np
    import torch

    if use_cuda_io and out_tensor is not None:
        torch.cuda.current_stream().synchronize()
        io = session.io_binding()
        io.bind_input(in_name, "cuda", 0, np.float32, tuple(in_tensor.shape), in_tensor.data_ptr())
        io.bind_output(out_name, "cuda", 0, np.float32, tuple(out_tensor.shape), out_tensor.data_ptr())
        session.run_with_iobinding(io)
        io.synchronize_outputs()
        out = out_tensor
    else:
        out = torch.from_numpy(
            session.run(None, {in_name: in_tensor.cpu().numpy()})[0]).to(in_tensor.device)
    return torch.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def run_mask_onnx(session: Any, packed: Any, out_masks: Any, use_cuda_io: bool) -> Any:
    """运行单次 (1, 2050, T, 2) -> masks 推理并过滤异常值。"""
    return run_onnx_io(session, "stft_repr", packed, "masks", out_masks, use_cuda_io)


def split(source: Path, out_dir: Path, log: Callable[[str], None] | None = None,
          app_root: Path = Path(".")) -> dict[str, Path]:
    """把整首混音拆成主唱 / 伴唱 / 伴奏，返回三条 wav 的路径。

    失败会抛异常（调用方负责回退到老链路）。
    """
    import numpy as np
    import torch

    say = log or (lambda text: None)
    onnx_path, ort_dir = assets(app_root)
    session, provider, use_cuda_io = open_trt_session(onnx_path, ort_dir, app_root)
    say(f"三轨分离：{provider}" + ("（IOBinding）" if use_cuda_io else ""))

    audio, rate = _read(source)
    channels, total = audio.shape
    step = int(CHUNK * (1 - OVERLAP))
    ramp = max(int(CHUNK * OVERLAP * 0.5), 1)
    fade = np.ones(CHUNK, dtype="float32")
    fade[:ramp] = np.linspace(0, 1, ramp)
    fade[-ramp:] = np.linspace(1, 0, ramp)

    keys = ("lead", "backing", "instrumental")
    sums = {key: np.zeros((channels, total + CHUNK), dtype="float32") for key in keys}
    weights = np.zeros(total + CHUNK, dtype="float32")

    window = torch.hann_window(N_FFT).cuda()
    starts = list(range(0, max(total - CHUNK, 0) + step, step))
    say(f"三轨分离：{total / rate:.0f}s 的歌，{len(starts)} 块（每块 {CHUNK / rate:.1f}s）")

    out_masks = (
        torch.empty((2, channels * (N_FFT // 2 + 1), FRAMES, 2), device="cuda", dtype=torch.float32)
        if use_cuda_io else None
    )

    def to_audio(pack: torch.Tensor) -> torch.Tensor:
        freq = pack.shape[0] // 2
        shape = pack.reshape(freq, 2, pack.shape[1], 2).permute(1, 0, 2, 3).contiguous()
        return torch.istft(torch.view_as_complex(shape), n_fft=N_FFT, hop_length=HOP,
                           win_length=N_FFT, window=window, center=True, length=CHUNK)

    for index, start in enumerate(starts):
        block = audio[:, start:start + CHUNK]
        if block.shape[1] < CHUNK:
            block = np.pad(block, ((0, 0), (0, CHUNK - block.shape[1])))
        if float(np.sqrt(np.mean(block ** 2))) < 1e-4:
            weights[start:start + CHUNK] += fade
            continue
        mix = torch.from_numpy(block).cuda()
        with torch.inference_mode():
            spec = torch.stft(mix, n_fft=N_FFT, hop_length=HOP, win_length=N_FFT,
                              window=window, center=True, return_complex=True)
            real = torch.view_as_real(spec)
            packed = real.permute(1, 0, 2, 3).reshape(1, -1, real.shape[2], 2).contiguous()
            masks = run_mask_onnx(session, packed, out_masks, use_cuda_io)
            base = packed[0]
            vocals_pack = base * masks[0]
            backing_pack = vocals_pack * masks[1]
            lead_pack = vocals_pack - backing_pack

            vocals_audio = to_audio(vocals_pack)
            pieces = {"lead": to_audio(lead_pack),
                      "backing": to_audio(backing_pack),
                      "instrumental": mix - vocals_audio}
        for key, tensor in pieces.items():
            sums[key][:, start:start + CHUNK] += tensor.cpu().numpy() * fade
        weights[start:start + CHUNK] += fade
        if index % 5 == 0 or index == len(starts) - 1:
            say(f"  三轨分离：{index + 1}/{len(starts)} 块")

    weights[weights == 0] = 1.0
    out_dir.mkdir(parents=True, exist_ok=True)
    result: dict[str, Path] = {}
    for key, total_sum in sums.items():
        mixed = (total_sum / weights)[:, :total]
        path = out_dir / f"{key}.wav"
        _write(path, mixed, rate)
        result[key] = path
    say("三轨分离完成：" + "｜".join(f"{k}={_rms(v):.4f}" for k, v in result.items()))
    return result


def _rms(path: Path) -> float:
    import numpy as np

    data, _ = _read(path)
    mono = data.mean(axis=0) if data.ndim > 1 else data
    return float(np.sqrt(np.mean(mono ** 2)))


read_wav = _read
write_wav = _write
wav_rms = _rms

__all__ = [
    "assets",
    "available",
    "split",
    "ort_libs_dir",
    "open_trt_session",
    "run_onnx_io",
    "run_mask_onnx",
    "read_wav",
    "write_wav",
    "wav_rms",
    "MODEL_NAME",
    "CHUNK",
]
