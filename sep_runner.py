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
输出（stdout 一行 JSON）：
    {"status": "ok", "files": [...], "stems": {...}}
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path


def emit(**payload) -> None:
    print(json.dumps(payload, ensure_ascii=False), flush=True)


def _download_only(args: argparse.Namespace) -> int:
    """只把模型准备好（缺了就下），不跑推理。

    audio-separator 的 `load_model()` 在发现本地没有这个文件时会自己去下——
    我们只要把它放在对的位置、并且把进度打到日志里。
    """
    try:
        from audio_separator.separator import Separator
    except Exception as exc:  # noqa: BLE001
        emit(status="error", message=f"audio-separator 不可用：{type(exc).__name__}: {exc}")
        return 2

    started = time.time()
    try:
        kwargs: dict = {}
        if args.model_dir:
            kwargs["model_file_dir"] = args.model_dir
        emit(status="log", message=f"准备模型 {args.model}"
                                   + (f"（目录 {args.model_dir}）" if args.model_dir else ""))
        sep = Separator(**kwargs)
        sep.load_model(model_filename=args.model)
        elapsed = time.time() - started
        emit(status="log", message=f"模型就绪 {args.model}（{elapsed:.1f}s）")
        emit(status="ok", files=[], elapsed=round(elapsed, 1), model=args.model)
        return 0
    except Exception as exc:  # noqa: BLE001
        traceback.print_exc(file=sys.stderr)
        emit(status="error", message=f"下载/加载失败：{type(exc).__name__}: {exc}")
        return 1


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("separate", "dereverb", "download"), required=True)
    parser.add_argument("--input", default="")
    parser.add_argument("--output-dir", default="")
    parser.add_argument("--model", required=True)
    parser.add_argument("--model-dir", default="")
    parser.add_argument("--timeout", type=float, default=1800.0, help="这段推理自己的上限（秒）")
    parser.add_argument("--segment-size", type=int, default=0,
                        help="Roformer 的 segment_size；给 0 用库默认（256）。显存吃紧时调小更快")
    parser.add_argument("--overlap", type=int, default=-1,
                        help="Roformer 的 overlap；给 -1 用库默认（8）。调小更快、接缝略糙")
    args = parser.parse_args(argv)

    if args.mode == "download":
        return _download_only(args)

    source = Path(args.input)
    out_dir = Path(args.output_dir)
    if not source.is_file():
        emit(status="error", message=f"找不到输入：{source}")
        return 2
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        import torch
        from audio_separator.separator import Separator

        if torch.cuda.is_available():
            emit(status="log", message=f"CUDA：{torch.cuda.get_device_name(0)}")
    except Exception as exc:  # noqa: BLE001
        emit(status="error", message=f"audio-separator 不可用：{type(exc).__name__}: {exc}")
        return 2

    started = time.time()
    try:
        kwargs = {"output_dir": str(out_dir)}
        if args.model_dir:
            kwargs["model_file_dir"] = args.model_dir
        # 显存吃紧时用更小的窗口/重叠，速度换质量（默认不动）
        mdxc = {"segment_size": 256, "override_model_segment_size": False,
                "batch_size": 1, "overlap": 8, "pitch_shift": 0}
        if args.segment_size > 0:
            mdxc["segment_size"] = int(args.segment_size)
            mdxc["override_model_segment_size"] = True
        if args.overlap >= 0:
            mdxc["overlap"] = int(args.overlap)
        kwargs["mdxc_params"] = mdxc
        emit(status="log", message=f"mdxc 参数 segment={mdxc['segment_size']} overlap={mdxc['overlap']}")
        sep = Separator(**kwargs)
        emit(status="log", message=f"加载模型 {args.model}")
        sep.load_model(model_filename=args.model)
        emit(status="log", message=f"加载完成 {time.time() - started:.1f}s，开始推理")
        produced = sep.separate(str(source)) or []
        files = [str(Path(one) if Path(one).is_absolute() else (out_dir / Path(one).name)) for one in produced]
        emit(status="log", message=f"推理完成 {time.time() - started:.1f}s")
        emit(status="ok", files=files, elapsed=round(time.time() - started, 1))
        return 0
    except Exception as exc:  # noqa: BLE001
        import traceback

        traceback.print_exc(file=sys.stderr)
        emit(status="error", message=f"{type(exc).__name__}: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
