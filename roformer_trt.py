"""BS-Roformer / Mel-Band-Roformer 共用的 TensorRT 分块推理骨架。

负责会话打开、44.1 kHz 校验、静音块跳过、GPU STFT、Hamming 窗 overlap-add 与峰值归一，
避免 `dereverb_trt.py` 与 `sep_trt.py` 重复实现同一套宿主端分块循环。
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any, Callable

SAMPLE_RATE = 44100
N_FFT = 2048
STEP = 8 * SAMPLE_RATE  # 352800 samples = 8.0s（对应 mdxc overlap=8）
FREQ_BINS = N_FFT // 2 + 1  # 1025


def load_duality() -> Any:
    """复用同目录下 duality.py 的 TRT 会话与 WAV 工具，避免重复加载 DLL。"""
    target = Path(__file__).with_name("duality.py").resolve()
    for mod in list(sys.modules.values()):
        mod_file = getattr(mod, "__file__", None)
        if mod_file and Path(mod_file).resolve() == target:
            return mod
    spec = importlib.util.spec_from_file_location("_nanami_cover_duality", target)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"无法加载 duality 模块：{target}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_nanami_cover_duality"] = mod
    spec.loader.exec_module(mod)
    return mod


def norm_peak(data: Any, max_peak: float = 0.9) -> Any:
    import numpy as np

    peak = float(np.max(np.abs(data)))
    return (data * (max_peak / peak)) if peak > max_peak else data


def run_hamming_roformer(
    source: Path,
    *,
    app_root: Path,
    onnx_path: Path,
    cache_dir: str,
    hop: int,
    frames: int,
    out_shape: tuple[int, ...],
    step_fn: Callable[[Any, Any, Any, Any, Any, Any, bool, Any], Any],
    stage_label: str,
    max_peak: float | None = None,
    log: Callable[[str], None] | None = None,
) -> tuple[Any, Any, int, int]:
    """按 MDXC Hamming overlap-add 分块跑 TensorRT Roformer 模型。

    返回 ``(stem_out, mix_orig, channels, rate)``。
    """
    import numpy as np
    import torch
    from scipy import signal

    d = load_duality()
    say = log or (lambda text: None)
    chunk = (frames - 1) * hop

    audio, rate = d.read_wav(source)
    if rate != SAMPLE_RATE:
        raise RuntimeError(f"{stage_label} TRT 仅支持 {SAMPLE_RATE}Hz 输入，当前 {rate}Hz")

    mix_orig = norm_peak(audio, max_peak) if max_peak is not None else audio
    channels, total = mix_orig.shape
    stereo = np.repeat(mix_orig, 2, axis=0) if channels == 1 else mix_orig[:2]
    padded_total = max(total, chunk)
    if padded_total > total:
        stereo = np.pad(stereo, ((0, 0), (0, padded_total - total)))

    session, provider, use_cuda_io = d.open_trt_session(
        onnx_path,
        d.ort_libs_dir(app_root),
        app_root,
        cache_dir=onnx_path.parent / cache_dir,
        disable_ort_opt=True,
        builder_opt_level=1,
        timing_cache=True,
    )
    say(f"{stage_label}（TRT）：{provider}" + ("（IOBinding）" if use_cuda_io else ""))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mix_t = torch.from_numpy(stereo).to(device=device, dtype=torch.float32)
    hann_win = torch.hann_window(N_FFT, device=device)
    hamming_win = torch.tensor(signal.windows.hamming(chunk), dtype=torch.float32, device=device)
    result = torch.zeros_like(mix_t)
    counter = torch.zeros_like(mix_t)
    out_buf = torch.empty(out_shape, dtype=torch.float32, device=device) if use_cuda_io else None

    starts = list(range(0, padded_total, STEP))
    for index, start in enumerate(starts):
        pos = padded_total - chunk if start + chunk > padded_total else start
        part = mix_t[:, pos : pos + chunk]
        if float(part.abs().max()) < 1e-4:
            counter[:, pos : pos + chunk] += hamming_win
            continue

        with torch.inference_mode():
            spec = torch.stft(
                part,
                n_fft=N_FFT,
                hop_length=hop,
                win_length=N_FFT,
                window=hann_win,
                center=True,
                return_complex=True,
            )
            real = torch.view_as_real(spec)  # (2, 1025, frames, 2)
            stft_repr = real.permute(1, 0, 2, 3).reshape(1, FREQ_BINS * 2, frames, 2).contiguous()
            recon = step_fn(session, stft_repr, hann_win, out_buf, use_cuda_io, d, device, chunk)

        result[:, pos : pos + chunk] += recon * hamming_win
        counter[:, pos : pos + chunk] += hamming_win
        if index % 8 == 0 or index == len(starts) - 1:
            say(f"  {stage_label}：{index + 1}/{len(starts)} 块")

    out = (result / counter.clamp(min=1e-10))[:, :total].cpu().numpy()
    if channels == 1:
        out = out.mean(axis=0, keepdims=True)
    return out, mix_orig, channels, rate


__all__ = ["SAMPLE_RATE", "N_FFT", "STEP", "FREQ_BINS", "load_duality", "norm_peak", "run_hamming_roformer"]
