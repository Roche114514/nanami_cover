"""BS-Roformer 人声去混响——FP16 安全版 ONNX + TensorRT 推理端。

对应模型：`dereverb_bs_roformer_anvuew_sdr_22.5050.ckpt`
对静默帧 / 大动态峰值做过 RMSNorm 重标定后再导出单一 ONNX，
配合 TensorRT FP16 引擎缓存，把 4 分钟曲目的去混响从 ~32 秒压到 ~9 秒，
与原 PyTorch 链路波形相关性 > 0.99999。
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any, Callable

TARGET_MODEL = "dereverb_bs_roformer_anvuew_sdr_22.5050.ckpt"
ONNX_NAME = "dereverb_bs_roformer_anvuew_sdr_22_core_t876_safe.onnx"
CACHE_DIR = "trt_cache_safe"

HOP = 512
FRAMES = 876
CHUNK = (FRAMES - 1) * HOP  # 448000 samples ≈ 10.16s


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


def assets(app_root: Path) -> tuple[Path, Path]:
    """→ (dereverb onnx 路径, onnxruntime-gpu 目录)"""
    d = _roformer().load_duality()
    onnx = Path(app_root) / "data" / "models" / "nanami_cover" / "dereverb" / ONNX_NAME
    return onnx, d.ort_libs_dir(app_root)


def available(app_root: Path) -> bool:
    onnx, ort_dir = assets(app_root)
    return onnx.is_file() and ort_dir.is_dir()


def dereverb(
    source: Path,
    out_dir: Path,
    log: Callable[[str], None] | None = None,
    app_root: Path = Path("."),
    *,
    model_onnx: Path | None = None,
    **backend: Any,
) -> Path:
    """使用 TensorRT/ONNX 对人声去混响，返回生成 wav 路径。失败抛异常由调用方回退。"""
    import torch

    rt = _roformer()
    d = rt.load_duality()
    say = log or (lambda text: None)
    onnx_path = model_onnx if model_onnx is not None else assets(app_root)[0]

    def step_fn(session: Any, stft_repr: Any, hann_win: Any, out_buf: Any,
                use_cuda_io: bool, mod_d: Any, device: Any, chunk: int) -> Any:
        masks = mod_d.run_mask_onnx(session, stft_repr, out_buf, use_cuda_io)
        stft_c = torch.view_as_complex(stft_repr[0])
        mask_c = torch.view_as_complex(masks[0, 0])
        mod = (stft_c * mask_c).reshape(rt.FREQ_BINS, 2, FRAMES).permute(1, 0, 2).contiguous()
        return torch.istft(
            mod,
            n_fft=rt.N_FFT,
            hop_length=HOP,
            win_length=rt.N_FFT,
            window=hann_win,
            center=True,
            length=chunk,
        )

    clean, _, _, rate = rt.run_hamming_roformer(
        source,
        app_root=app_root,
        onnx_path=onnx_path,
        cache_dir=CACHE_DIR,
        hop=HOP,
        frames=FRAMES,
        out_shape=(1, 1, rt.FREQ_BINS * 2, FRAMES, 2),
        step_fn=step_fn,
        stage_label="去混响",
        log=say,
        **backend,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{source.stem}_(noreverb)_dereverb_bs_roformer_trt.wav"
    d.write_wav(out_path, clean, rate)
    say(f"去混响完成：{out_path.name}（rms={d.wav_rms(out_path):.4f}）")
    return out_path


__all__ = ["TARGET_MODEL", "assets", "available", "dereverb", "ONNX_NAME", "CHUNK"]
