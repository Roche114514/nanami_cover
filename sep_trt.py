"""Mel-Band-Roformer 人声/伴奏分离——FP16 安全版 ONNX + TensorRT 推理端。

对应模型：`vocals_mel_band_roformer.ckpt`
使用 `roformer_trt` 共用分块循环 + `TensorrtExecutionProvider（IOBinding）`：
将 4 分钟曲目的人声/伴奏分离从 ~33 秒压到 ~10 秒，与原 PyTorch 链路波形相关性 > 0.99999。
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any, Callable

TARGET_MODEL = "vocals_mel_band_roformer.ckpt"
ONNX_NAME = "vocals_mel_band_roformer_core_t1101_safe.onnx"
META_NAME = "vocals_mel_band_roformer_meta.npz"
CACHE_DIR = "trt_cache_safe"

HOP = 441
FRAMES = 1101
CHUNK = (FRAMES - 1) * HOP  # 485100 samples = 11.0s
MAX_PEAK = 0.9


def _roformer() -> Any:
    target = Path(__file__).with_name("roformer_trt.py").resolve()
    for mod in list(sys.modules.values()):
        mod_file = getattr(mod, "__file__", None)
        if mod_file and Path(mod_file).resolve() == target:
            return mod
    spec = importlib.util.spec_from_file_location("_nanami_cover_roformer_trt", target)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"无法加载 roformer_trt 模块：{target}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_nanami_cover_roformer_trt"] = mod
    spec.loader.exec_module(mod)
    return mod


def assets(app_root: Path) -> tuple[Path, Path, Path]:
    """→ (onnx 路径, meta 路径, onnxruntime-gpu 目录)"""
    d = _roformer().load_duality()
    base = Path(app_root) / "data" / "models" / "nanami_cover" / "sep"
    return base / ONNX_NAME, base / META_NAME, d.ort_libs_dir(app_root)


def available(app_root: Path) -> bool:
    onnx, meta, ort_dir = assets(app_root)
    return onnx.is_file() and meta.is_file() and ort_dir.is_dir()


def separate(
    source: Path,
    out_dir: Path,
    log: Callable[[str], None] | None = None,
    app_root: Path = Path("."),
    *,
    model_assets: tuple[Path, Path] | None = None,
    **backend: Any,
) -> tuple[Path, Path]:
    """使用 TensorRT/ONNX 分离人声与伴奏，返回 (vocals_path, other_path)。

    失败时抛异常（调用方负责回退到 audio-separator）。
    """
    import numpy as np
    import torch

    rt = _roformer()
    d = rt.load_duality()
    say = log or (lambda text: None)
    onnx_path, meta_path = model_assets if model_assets is not None else assets(app_root)[:2]

    with np.load(meta_path, allow_pickle=False) as meta:
        freq_np = meta["freq_indices"]
        bands_np = meta["num_bands_per_freq"]
    n_mel_bins = int(freq_np.shape[0])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    freq_idx_t = torch.from_numpy(freq_np).to(device=device, dtype=torch.long)
    scatter_idx = freq_idx_t.view(1, 1, -1, 1).expand(1, 1, -1, FRAMES)
    denom = (
        torch.from_numpy(bands_np)
        .to(device=device, dtype=torch.float32)
        .repeat_interleave(2)
        .view(1, 1, rt.FREQ_BINS * 2, 1)
        .clamp(min=1e-8)
    )

    def step_fn(session: Any, stft_repr: Any, hann_win: Any, out_buf: Any,
                use_cuda_io: bool, mod_d: Any, _dev: Any, chunk: int) -> Any:
        band_in = stft_repr[:, freq_idx_t].permute(0, 2, 1, 3).reshape(1, FRAMES, -1).contiguous()
        masks_flat = mod_d.run_onnx_io(session, "band_in", band_in, "band_masks", out_buf, use_cuda_io)
        masks = masks_flat.reshape(1, FRAMES, n_mel_bins, 2).permute(0, 2, 1, 3).unsqueeze(1).contiguous()

        stft_c = torch.view_as_complex(stft_repr.unsqueeze(1))
        masks_c = torch.view_as_complex(masks)
        masks_summed = torch.zeros_like(stft_c).scatter_add_(2, scatter_idx, masks_c)
        mod = (stft_c * (masks_summed / denom))[0].reshape(rt.FREQ_BINS, 2, FRAMES).permute(1, 0, 2).contiguous()
        return torch.istft(
            mod,
            n_fft=rt.N_FFT,
            hop_length=HOP,
            win_length=rt.N_FFT,
            window=hann_win,
            center=True,
            length=chunk,
        )

    vocals_raw, mix_norm, _, rate = rt.run_hamming_roformer(
        source,
        app_root=app_root,
        onnx_path=onnx_path,
        cache_dir=CACHE_DIR,
        hop=HOP,
        frames=FRAMES,
        out_shape=(1, FRAMES, n_mel_bins * 2),
        step_fn=step_fn,
        stage_label="人声分离",
        max_peak=MAX_PEAK,
        log=say,
        **backend,
    )

    vocals = rt.norm_peak(vocals_raw, MAX_PEAK)
    other = rt.norm_peak(mix_norm - vocals, MAX_PEAK)

    out_dir.mkdir(parents=True, exist_ok=True)
    vocals_path = out_dir / f"{source.stem}_(vocals)_vocals_mel_band_roformer_trt.wav"
    other_path = out_dir / f"{source.stem}_(other)_vocals_mel_band_roformer_trt.wav"
    d.write_wav(vocals_path, vocals, rate)
    d.write_wav(other_path, other, rate)
    say(f"人声分离完成：vocals={d.wav_rms(vocals_path):.4f}｜other={d.wav_rms(other_path):.4f}")
    return vocals_path, other_path


__all__ = ["TARGET_MODEL", "assets", "available", "separate", "ONNX_NAME", "META_NAME", "CHUNK"]
