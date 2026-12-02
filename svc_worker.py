"""Isolated 44.1 kHz Seed-VC singing conversion worker."""

from __future__ import annotations

import argparse
import functools
import inspect
import json
import math
import os
import sys
import textwrap
import threading
import time
from pathlib import Path
from types import SimpleNamespace

if __package__:
    from . import svc
else:
    import svc
    # Give the standard library's queue module precedence over the plugin queue.
    sys.path.append(sys.path.pop(0))

RATE = 44100


def log(message):
    print(f"SVC：{message}", flush=True)


def bootstrap(repo, cache_dir):
    os.environ.update(svc.cache_environment(cache_dir))
    sys.dont_write_bytecode = True
    os.chdir(cache_dir)
    sys.path.insert(0, str(repo))
    # Seed-VC's inference.py sets HF_HUB_CACHE to a relative path on import.
    # Initialize Hub with our absolute path first, then restore the environment.
    from huggingface_hub import constants

    hub_cache = constants.HF_HUB_CACHE
    try:
        import inference
    finally:
        os.environ["HF_HUB_CACHE"] = hub_cache
    return inference


def load_models(inference, repo, cache_dir, fp16):
    from huggingface_hub import hf_hub_download
    from modules import rmvpe
    from modules.bigvgan.bigvgan import BigVGAN
    from transformers import AutoFeatureExtractor, WhisperModel

    def fetch(repo_id, model_filename="pytorch_model.bin", config_filename=None):
        files = (model_filename, config_filename) if config_filename else (model_filename,)
        snapshot = svc.cached_snapshot(repo, cache_dir, repo_id, files)
        paths = [str(snapshot / file) if snapshot else hf_hub_download(repo_id, file)
                 for file in files]
        return tuple(paths) if config_filename else paths[0]

    def local_model(load):
        @functools.wraps(load)
        def from_pretrained(model, *args, **kwargs):
            files = svc.CHECKPOINTS.get(str(model))
            snapshot = svc.cached_snapshot(repo, cache_dir, model, files) if files else None
            return load(str(snapshot) if snapshot else model, *args, **kwargs)

        return from_pretrained

    original = rmvpe.RMVPE

    def rmvpe_for_precision(*args, **kwargs):
        return original(*args, **dict(kwargs, is_half=False))

    inference.load_custom_model_from_hf = fetch
    rmvpe.RMVPE = rmvpe_for_precision
    BigVGAN.from_pretrained = local_model(BigVGAN.from_pretrained)
    WhisperModel.from_pretrained = local_model(WhisperModel.from_pretrained)
    AutoFeatureExtractor.from_pretrained = local_model(AutoFeatureExtractor.from_pretrained)
    try:
        return inference.load_models(SimpleNamespace(fp16=fp16, f0_condition=True,
                                                     checkpoint=None, config=None))
    finally:
        rmvpe.RMVPE = original


def patch_attention():
    """Drop the SDPA mask only when the entire noncausal input is valid context."""
    from modules import diffusion_transformer as dit

    if getattr(dit, "_nanami_attention_patched", False):
        return

    def require_source(fn, needle):
        source = textwrap.dedent(inspect.getsource(fn))
        if source.count(needle) != 1:
            raise ValueError(f"Seed-VC API 已变化：{fn.__qualname__}")
        return source

    dit_source = require_source(
        dit.DiT.forward,
        "x_mask_expanded = x_mask[:, None, :].repeat(1, 1, x_in.size(1), 1) if not self.is_causal else None",
    )
    if dit_source.count("self.is_causal") != 1:
        raise ValueError(f"Seed-VC API 已变化：{dit.DiT.forward.__qualname__}")
    require_source(dit.Transformer.forward, "if mask is None: # in case of non-causal model")
    require_source(dit.Attention.forward, "F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=0.0)")

    full_context = object()
    orig_dit_forward = dit.DiT.forward
    orig_transformer_forward = dit.Transformer.forward
    orig_attention_forward = dit.Attention.forward

    @functools.wraps(orig_dit_forward)
    def dit_forward(self, x, prompt_x, x_lens, *args, **kwargs):
        if not self.training and not self.is_causal and bool((x_lens == x.size(2)).all()):
            self.is_causal = True
            self.transformer._nanami_drop_mask = True
            try:
                return orig_dit_forward(self, x, prompt_x, x_lens, *args, **kwargs)
            finally:
                self.transformer._nanami_drop_mask = False
                self.is_causal = False
        return orig_dit_forward(self, x, prompt_x, x_lens, *args, **kwargs)

    @functools.wraps(orig_transformer_forward)
    def transformer_forward(self, x, c, input_pos=None, mask=None, *args, **kwargs):
        if mask is None and getattr(self, "_nanami_drop_mask", False):
            mask = full_context
        return orig_transformer_forward(self, x, c, input_pos, mask, *args, **kwargs)

    @functools.wraps(orig_attention_forward)
    def attention_forward(self, x, freqs_cis, mask, *args, **kwargs):
        if mask is full_context:
            mask = None
        return orig_attention_forward(self, x, freqs_cis, mask, *args, **kwargs)

    dit.DiT.forward = dit_forward
    dit.Transformer.forward = transformer_forward
    dit.Attention.forward = attention_forward
    dit._nanami_full_context = full_context
    dit._nanami_attention_patched = True


def find_islands(audio):
    active_level = active_rms(audio)
    if not active_level:
        return []
    frame = RATE // 10
    starts = np.arange(0, len(audio), frame)
    counts = np.minimum(frame, len(audio) - starts)
    level = np.sqrt(np.add.reduceat(np.square(audio, dtype=np.float64), starts) / counts)
    absolute_gate = 10 ** (-45 / 20)
    quiet = level < active_level * absolute_gate
    # Keep detectable starts and their pre-roll, including a whispered pickup.
    quiet[:15] &= level[:15] <= absolute_gate
    quiet[:15] &= np.maximum.reduceat(np.abs(audio), starts)[:15] <= 1e-4
    islands = []
    cursor, padding = 0, RATE // 4
    for first, last in runs(quiet):
        begin, stop = int(first) * frame, min(len(audio), int(last) * frame)
        if stop - begin < 1.5 * RATE:
            continue
        end = begin + (padding if begin > cursor else 0)
        if end > cursor:
            islands.append((cursor, end))
        cursor = stop - (padding if stop < len(audio) else 0)
    if cursor < len(audio):
        islands.append((cursor, len(audio)))
    return islands


def frame_rel_db(source, count):
    """Per-10ms frame loudness in dB relative to the song's 85th-percentile active voice."""
    hop = RATE // 100
    padded = fit(source, count * hop)
    rms = np.sqrt(np.mean(padded.reshape(count, hop) ** 2, axis=1, dtype=np.float64) + 1e-12)
    db = (20.0 * np.log10(rms)).astype(np.float32)
    active = db[db > -45.0]
    ref = float(np.percentile(active, 85)) if len(active) else -20.0
    return db - ref


def gate_breathy_f0(f0, conf=None, rel_db=None):
    """Keep weak/unvoiced breath tails at f0=0 instead of forcing robotic pitch."""
    out = f0.copy()
    n = len(out)
    c = fit(conf, n) if conf is not None else None
    r = fit(rel_db, n) if rel_db is not None else None
    if c is not None:
        out[c < 0.08] = 0.0
    if c is not None and r is not None:
        out[(r < -16.0) & (c < 0.22)] = 0.0
        out[(r < -24.0) & (c < 0.38)] = 0.0
    # Drop stray 1-2 frame voiced blips inside quiet breathy regions.
    for start, end in runs(out > 0):
        if end - start <= 2:
            low_energy = r is not None and float(np.max(r[start:end])) < -14.0
            low_conf = c is not None and float(np.max(c[start:end])) < 0.32
            if low_energy or low_conf:
                out[start:end] = 0.0
    return out


def smooth_f0_glitches(f0, conf=None, rel_db=None):
    """Bridge isolated gaps inside strong vowels and remove single-frame pitch spikes."""
    fixed = f0.copy()
    n = len(fixed)
    c = fit(conf, n) if conf is not None else None
    r = fit(rel_db, n) if rel_db is not None else None
    for start, end in runs(fixed == 0):
        if end - start > 2 or start == 0 or end == n:
            continue
        left, right = fixed[start - 1], fixed[end]
        if left <= 0 or right <= 0 or abs(12 * np.log2(right / left)) > 3.0:
            continue
        if c is not None and min(float(c[start - 1]), float(c[end])) < 0.35:
            continue
        if r is not None and min(float(r[start - 1]), float(r[end])) < -16.0:
            continue
        fixed[start:end] = np.exp2(
            np.linspace(np.log2(left), np.log2(right), end - start + 2)[1:-1],
        )

    voiced = fixed > 0
    indices = np.flatnonzero(voiced[:-2] & voiced[1:-1] & voiced[2:]) + 1
    windows = np.stack((fixed[indices - 1], fixed[indices], fixed[indices + 1]), axis=1)
    median = np.median(windows, axis=1)
    spikes = np.abs(12 * np.log2(fixed[indices] / median)) > 1.5
    fixed[indices[spikes]] = median[spikes]
    return fixed


def clean_f0(f0, *, conf=None, rel_db=None, register_anchor=False):
    """Repair abrupt harmony octave drops without corrupting smooth low notes or breath tails."""
    gated = gate_breathy_f0(f0, conf=conf, rel_db=rel_db)
    voiced = gated > 0
    indices = np.flatnonzero(voiced)
    if not len(indices):
        return gated
    n = len(gated)
    c = fit(conf, n) if conf is not None else None
    r = fit(rel_db, n) if rel_db is not None else None
    values = np.where(voiced, gated, np.nan)
    local = np.zeros_like(gated)
    wide = np.lib.stride_tricks.sliding_window_view(np.pad(values, 150, constant_values=np.nan), 301)
    for block in range(0, len(indices), 1024):
        index = indices[block:block + 1024]
        local[index] = np.nanmedian(wide[index], axis=1)
    if register_anchor:
        anchor = float(np.percentile(gated[voiced], 75))
        if anchor >= 260:
            local[voiced] = np.maximum(local[voiced], max(260, 0.85 * anchor))

    lows = voiced & (local >= 260) & (gated < 0.62 * local)
    fixed = gated.copy()
    for start, end in runs(lows):
        # Never octave-double quiet/breathy phrase tails or low-confidence vocal fry.
        if r is not None and float(np.median(r[start:end])) < -14.0:
            continue
        if c is not None and float(np.median(c[start:end])) < 0.35:
            continue
        # Require an abrupt discontinuity (>= 6.5 ST) rather than a smooth melody descent.
        prev_v = next((k for k in range(start - 1, max(-1, start - 5), -1) if voiced[k]), -1)
        next_v = next((k for k in range(end, min(n, end + 5)) if voiced[k]), -1)
        abrupt = False
        if prev_v >= 0 and 12 * np.log2(gated[prev_v] / gated[start]) >= 6.5:
            abrupt = True
        if next_v >= 0 and 12 * np.log2(gated[next_v] / gated[end - 1]) >= 6.5:
            abrupt = True
        if prev_v < 0 and next_v < 0:
            if float(np.median(local[start:end])) >= 300.0 and float(np.median(gated[start:end])) < 0.56 * float(np.median(local[start:end])):
                abrupt = True
        if not abrupt:
            continue
        seg = gated[start:end]
        loc = local[start:end]
        doubled = seg * 2.0
        oct_mask = (doubled >= 0.75 * loc) & (doubled <= 1.35 * loc)
        if np.any(oct_mask):
            fixed[start:end][oct_mask] = doubled[oct_mask]
        elif (end - start) <= 25 and prev_v >= 0 and next_v >= 0:
            if (0.75 * loc[0] <= fixed[prev_v] <= 1.35 * loc[0]
                    and 0.75 * loc[-1] <= fixed[next_v] <= 1.35 * loc[-1]):
                fixed[start:end] = np.exp(np.interp(np.arange(start, end), [prev_v, next_v], np.log(fixed[[prev_v, next_v]])))

    short = np.lib.stride_tricks.sliding_window_view(
        np.pad(np.where(voiced, fixed, np.nan), 1, constant_values=np.nan), 3,
    )
    changed = np.flatnonzero(fixed != gated)
    if len(changed):
        fixed[changed] = np.nanmedian(short[changed], axis=1)
    return smooth_f0_glitches(fixed, conf=c, rel_db=r)


def extract_frames(audio, analyze):
    hop, chunk, context = 160, 2800, 64
    samples = audio.numel()
    count = samples // hop + 1
    for first in range(0, count, chunk):
        last = min(first + chunk, count)
        left = max(0, first - context)
        right = min(samples, (last + context) * hop)
        section = audio[left * hop:right]
        if section.numel() < 1024:
            section = torch.nn.functional.pad(section, (0, 1024 - section.numel()))
        yield analyze(section)[first - left:last - left]


def track_salience(salience, threshold=0.08):
    """Use Viterbi to choose peaks, then decode weighted cents around each peak."""
    bins = salience.shape[1]
    padded = np.pad(salience, ((0, 0), (1, 1)))
    peaks = (salience >= padded[:, :bins]) & (salience >= padded[:, 2:])
    values = np.where(peaks, salience, 0)
    candidates = np.argpartition(values, -8, axis=1)[:, -8:]
    strength = np.take_along_axis(values, candidates, axis=1)
    emissions = np.where(strength >= threshold, np.log(np.maximum(strength, threshold)), -np.inf)
    voiced = strength.max(axis=1) >= threshold
    path = np.zeros(len(salience), dtype=np.intp)
    for start, end in runs(voiced):
        scores = emissions[start]
        parents = np.empty((end - start, candidates.shape[1]), dtype=np.intp)
        for frame in range(start + 1, end):
            distance = np.abs(candidates[frame - 1, :, None] - candidates[frame])
            transitions = scores[:, None] - np.minimum(0.07 * distance, 4.5)
            parents[frame - start] = transitions.argmax(axis=0)
            scores = transitions.max(axis=0) + emissions[frame]
        state = int(scores.argmax())
        for frame in range(end - 1, start - 1, -1):
            path[frame] = candidates[frame, state]
            if frame > start:
                state = parents[frame - start, state]
    pitch = np.zeros(len(salience), dtype=np.float32)
    frames = np.flatnonzero(voiced)
    nearby = path[frames, None] + np.arange(-4, 5)
    weights = salience[frames[:, None], nearby.clip(0, bins - 1)]
    weights *= (nearby >= 0) & (nearby < bins)
    cents = (weights * (20 * nearby + 1997.3794084376191)).sum(axis=1) / weights.sum(axis=1)
    pitch[frames] = 10 * np.exp2(cents / 1200)
    return pitch


def backing_filtered_f0(lead16, backing16, f0_fn):
    rmvpe = getattr(f0_fn, "__self__", f0_fn)
    if not callable(getattr(rmvpe, "mel2hidden", None)) or not callable(getattr(rmvpe, "mel_extractor", None)):
        raise AttributeError("RMVPE 未提供 salience")

    def analyze(audio):
        mel = rmvpe.mel_extractor(audio.float().unsqueeze(0), center=True)
        hidden = rmvpe.mel2hidden(mel)
        salience = hidden.squeeze(0).float().cpu().numpy()
        if salience.ndim != 2 or salience.shape[1] != 360 or not np.isfinite(salience).all():
            raise ValueError("RMVPE salience 格式不可用")
        return salience

    lead = np.concatenate(list(extract_frames(lead16, analyze)))
    backing = np.concatenate(list(extract_frames(backing16, analyze)))
    cleaned = np.maximum(0.0, lead - 0.85 * fit(backing, len(lead)))
    return track_salience(cleaned), cleaned.max(axis=1)


def extract_f0_with_conf(wave16, f0_fn, threshold=0.08):
    """Extract F0 and per-frame RMVPE salience confidence when exposed."""
    rmvpe = getattr(f0_fn, "__self__", f0_fn)
    if callable(getattr(rmvpe, "mel2hidden", None)) and callable(getattr(rmvpe, "mel_extractor", None)):
        def analyze(audio):
            mel = rmvpe.mel_extractor(audio.float().unsqueeze(0), center=True)
            salience = rmvpe.mel2hidden(mel).squeeze(0).float().cpu().numpy()
            if salience.ndim != 2 or salience.shape[1] != 360 or not np.isfinite(salience).all():
                raise ValueError("RMVPE salience 格式不可用")
            return salience

        try:
            sal = np.concatenate(list(extract_frames(wave16, analyze)))
            conf = sal.max(axis=1)
            pitch = np.zeros(len(sal), dtype=np.float32)
            voiced = conf >= threshold
            frames = np.flatnonzero(voiced)
            if len(frames):
                peak_idx = sal[frames].argmax(axis=1)
                nearby = peak_idx[:, None] + np.arange(-4, 5)
                weights = sal[frames[:, None], nearby.clip(0, 359)]
                weights *= (nearby >= 0) & (nearby < 360)
                cents = (weights * (20 * nearby + 1997.3794084376191)).sum(axis=1) / np.maximum(weights.sum(axis=1), 1e-9)
                pitch[frames] = 10 * np.exp2(cents / 1200)
            return pitch, conf
        except (AttributeError, TypeError, ValueError, RuntimeError):
            pass
    pitch = np.concatenate(list(extract_frames(wave16, lambda wave: f0_fn(wave, thred=threshold))))
    return pitch, None


def semantic_encode(wave16, semantic_fn):
    limit, overlap = 30 * 16000, 5 * 16000
    parts = [semantic_fn(wave16[:, :limit])]
    cursor = limit
    while cursor < wave16.shape[-1]:
        section = wave16[:, cursor - overlap:cursor + limit - overlap]
        parts.append(semantic_fn(section)[:, overlap // 320:])
        cursor += limit - overlap
    return torch.cat(parts, dim=1)


def select_vocoder_precision(fp16: bool, cuda_available: bool, bf16_supported: bool,
                             force_fp32: bool = False) -> tuple[bool, str]:
    if fp16 and cuda_available and bf16_supported and not force_fp32:
        return True, "bfloat16"
    return False, "float32"


def prepare_reference_audio(reference, rate=RATE, max_seconds=7.5):
    import numpy as np
    if __package__:
        from .svc_audio import trim_silence
    else:
        from svc_audio import trim_silence

    reference = trim_silence(reference)
    limit = max(1, round(svc.bounded_number(max_seconds, 7.5, 4.0, 12.0) * rate))
    final_start = len(reference) - limit
    if final_start <= 0:
        return reference
    starts = np.arange(0, final_start, max(1, round(0.25 * rate)))
    starts = np.append(starts, final_start)
    energy = np.concatenate(([0.0], np.cumsum(np.square(reference, dtype=np.float64))))
    start = starts[np.argmax(energy[starts + limit] - energy[starts])]
    return reference[start:start + limit]


def is_silent_chunk(chunk_audio, ref_level, *, abs_peak_floor=1e-3, rel_db=-42.0) -> bool:
    import numpy as np

    if len(chunk_audio) == 0:
        return True
    peak_level = float(np.max(np.abs(chunk_audio)))
    rms_level = float(np.sqrt(np.mean(np.square(chunk_audio, dtype=np.float64))))
    return peak_level < abs_peak_floor and rms_level <= ref_level * 10 ** (rel_db / 20)


class Converter:
    def __init__(self, inference, models, reference, fp16):
        self.model, self.semantic, self.f0, self.vocoder, self.style_model, mel, config = models
        self.device = inference.device
        self.hop = config["hop_size"]
        self.fp16 = fp16
        cuda = torch.device(self.device).type == "cuda" and torch.cuda.is_available()
        bf16 = (cuda and torch.cuda.get_device_capability(self.device)[0] >= 8
                and torch.cuda.is_bf16_supported())
        force_fp32 = os.environ.get("NANAMI_COVER_FP32", "").strip().lower() in ("1", "true", "yes", "on")
        self.vocoder_half, dtype = select_vocoder_precision(fp16, cuda, bf16, force_fp32)
        self.vocoder_dtype = getattr(torch, dtype)
        ref = self.as_tensor(reference)
        ref16 = self.resample(ref)
        self.ref_mel = mel(ref)
        features = torchaudio.compliance.kaldi.fbank(ref16, num_mel_bins=80, dither=0, sample_frequency=16000)
        self.style = self.style_model((features - features.mean(dim=0, keepdim=True)).unsqueeze(0))
        self.max_source_frames = (RATE // self.hop) * 30 - self.ref_mel.shape[-1]
        if self.max_source_frames <= 16:
            raise ValueError("参考音色过长，Seed-VC 没有足够的转换窗口")
        self.ref_cond = self.condition(ref16, self.ref_mel.shape[-1], self.track_f0(ref16))

    def as_tensor(self, audio):
        return torch.as_tensor(audio, dtype=torch.float32, device=self.device).unsqueeze(0)

    @staticmethod
    def resample(audio):
        return torchaudio.functional.resample(audio, RATE, 16000)

    def track_f0(self, wave16):
        return np.concatenate(list(extract_frames(wave16[0], lambda wave: self.f0(wave, thred=0.08))))

    def condition(self, wave16, frames, pitch):
        lengths = torch.tensor([frames], dtype=torch.long, device=self.device)
        return self.model.length_regulator(
            semantic_encode(wave16, self.semantic), ylens=lengths, n_quantizers=3, f0=self.as_tensor(pitch),
        )[0]

    def predict(self, condition, steps, cfg):
        combined = torch.cat([self.ref_cond, condition], dim=1)
        lengths = torch.tensor([combined.shape[1]], device=self.device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=self.fp16):
            mel = self.model.cfm.inference(
                combined, lengths, self.ref_mel, self.style, None, steps, inference_cfg_rate=cfg,
            )
        mel = mel[:, :, self.ref_mel.shape[-1]:].float()
        with torch.autocast("cuda", dtype=self.vocoder_dtype, enabled=self.vocoder_half):
            wave = self.vocoder(mel)
        if self.vocoder_half and not bool(torch.isfinite(wave).all()):
            log("BigVGAN 半精度输出无效，切换全精度")
            self.vocoder_half = False
            wave = self.vocoder(mel)
        return wave.reshape(-1).float().cpu().numpy()

    def convert(self, source, pitch, steps, cfg, on_chunk, *, song_active_level=None):
        frames = max(4, math.ceil(len(source) / self.hop))
        ref_level = active_rms(source) if song_active_level is None else song_active_level
        condition = None
        result = np.empty(frames * self.hop, dtype=np.float32)
        overlap = 16 * self.hop
        fade = np.sin(np.linspace(0, np.pi / 2, overlap, dtype=np.float32)) ** 2
        skipped_chunks = 0
        for start in range(0, frames, self.max_source_frames - 16):
            end = min(frames, start + self.max_source_frames)
            left, right = start * self.hop, end * self.hop
            on_chunk()
            if is_silent_chunk(source[left:right], ref_level):
                wave = np.zeros(right - left, dtype=np.float32)
                skipped_chunks += 1
            else:
                if condition is None:
                    wave16 = self.resample(self.as_tensor(fit(source, frames * self.hop)))
                    condition = self.condition(wave16, frames, fit(pitch, wave16.shape[-1] // 160 + 1))
                wave = self.predict(condition[:, start:end], steps, cfg)
                if len(wave) != right - left:
                    raise ValueError("BigVGAN 输出长度与跳步大小不符")
            if start:
                wave[:overlap] = wave[:overlap] * fade + result[left:left + overlap] * (1 - fade)
            result[left:right] = wave
            if end == frames:
                break
        if skipped_chunks:
            log(f"跳过 {skipped_chunks} 个静音分段")
        return result[:len(source)]

    def chunk_count(self, length):
        frames = max(4, math.ceil(length / self.hop))
        return 1 + max(0, math.ceil((frames - self.max_source_frames) / (self.max_source_frames - 16)))


def _load_audio_dependencies():
    global np, torch, torchaudio, active_rms, fit, mono, peak, read_audio, runs, write_audio
    import numpy as np
    import torch
    import torchaudio

    if __package__:
        from .svc_audio import active_rms, fit, mono, peak, read_audio, runs, write_audio
    else:
        from svc_audio import active_rms, fit, mono, peak, read_audio, runs, write_audio


def convert(args, inference):
    started = time.perf_counter()
    torch.set_num_threads(min(torch.get_num_threads(), 8))
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(20261127)
    from modules import flow_matching

    flow_matching.tqdm = lambda iterable: iterable
    try:
        patch_attention()
    except (AttributeError, ImportError, OSError, SyntaxError, TypeError, ValueError) as exc:
        log(f"使用 Seed-VC 原版注意力（{exc}）")
    source = mono(read_audio(args.source))
    reference = prepare_reference_audio(mono(read_audio(args.reference)), max_seconds=args.max_ref_seconds)
    if not len(source) or len(reference) < RATE // 4 or peak(reference) < 10 ** (-45 / 20):
        raise ValueError("源人声为空，或参考干声有效时长不足")
    target_rms = 10 ** (-21.0 / 20.0)
    scale = min(target_rms / max(active_rms(reference), 1e-6), 0.55 / max(peak(reference), 1e-6))
    reference = (reference * scale).astype(np.float32)
    log("参考干声已校准至线性安全区（目标 -21 dBFS）")
    islands = find_islands(source)
    result = np.zeros_like(source)
    if islands:
        log("加载模型…")
        with torch.no_grad():
            converter = Converter(inference, load_models(inference, args.repo, args.cache_dir, args.fp16),
                                  reference, args.fp16)
            log("提取并净化音高…" if args.f0_clean else "提取音高…")
            source16 = converter.resample(converter.as_tensor(source))
            if args.f0_clean and args.backing and args.backing.is_file() and args.backing.stat().st_size > 44:
                try:
                    backing = fit(mono(read_audio(args.backing)), len(source))
                    if peak(backing) < 10 ** (-60 / 20):
                        raise ValueError("伴唱轨为静音")
                    backing16 = converter.resample(converter.as_tensor(backing))
                    raw_pitch, conf = backing_filtered_f0(source16[0], backing16[0], converter.f0)
                    rel_db = frame_rel_db(source, len(raw_pitch))
                    pitch = smooth_f0_glitches(gate_breathy_f0(raw_pitch, conf=conf, rel_db=rel_db),
                                               conf=conf, rel_db=rel_db)
                    log("已启用双轨和声音高抑制（含气音尾段保护）")
                except (AttributeError, TypeError, ValueError, RuntimeError, OSError) as exc:
                    log(f"双轨音高抑制回退至音域修复（{exc}）")
                    raw_pitch, conf = extract_f0_with_conf(source16[0], converter.f0)
                    rel_db = frame_rel_db(source, len(raw_pitch))
                    pitch = clean_f0(raw_pitch, conf=conf, rel_db=rel_db)
            else:
                raw_pitch, conf = extract_f0_with_conf(source16[0], converter.f0)
                rel_db = frame_rel_db(source, len(raw_pitch))
                if args.f0_clean:
                    pitch = clean_f0(raw_pitch, conf=conf, rel_db=rel_db)
                else:
                    pitch = gate_breathy_f0(raw_pitch, conf=conf, rel_db=rel_db)
            pitch *= 2 ** (args.pitch_shift / 12.0)
            total = sum(converter.chunk_count(right - left) for left, right in islands)
            current = 0

            def on_chunk():
                nonlocal current
                current += 1
                log(f"转换分段 {current}/{total}…")

            song_active_level = active_rms(source)
            for left, right in islands:
                first, last = round(left * 100 / RATE), math.floor(right * 100 / RATE) + 1
                wave = converter.convert(source[left:right], pitch[first:last], args.steps, args.cfg_rate, on_chunk,
                                         song_active_level=song_active_level)
                fade = np.sin(np.linspace(0, np.pi / 2, min(len(wave) // 2, round(0.02 * RATE)))) ** 2
                if len(fade) and left:
                    wave[:len(fade)] *= fade
                if len(fade) and right < len(result):
                    wave[-len(fade):] *= fade[::-1]
                result[left:right] = wave
    result *= min(1.0, 0.95 / max(peak(result), 1e-9))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(f".{args.output.stem}.{os.getpid()}.wav")
    try:
        write_audio(temporary, result)
        os.replace(temporary, args.output)
    finally:
        temporary.unlink(missing_ok=True)
    log(f"完成（{time.perf_counter() - started:.1f}s，{len(result)} 样本，"
        f"峰值显存 {torch.cuda.max_memory_reserved() / 1024 ** 2:.0f} MiB）")


def _watch_parent(pid):
    if os.name != "nt":
        while os.getppid() == pid:
            time.sleep(0.5)
        os._exit(1)
    else:
        import ctypes
        from ctypes import wintypes

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
        kernel.WaitForSingleObject.restype = wintypes.DWORD
        kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
        handle = kernel.OpenProcess(0x00100000, False, pid)  # SYNCHRONIZE
        if not handle:
            os._exit(1)
        try:
            kernel.WaitForSingleObject(handle, 0xFFFFFFFF)  # INFINITE
        finally:
            kernel.CloseHandle(handle)
        os._exit(1)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("source", "reference", "output", "repo", "cache-dir", "backing"):
        parser.add_argument(f"--{option}", type=lambda value: Path(value).expanduser().resolve())
    parser.add_argument("--steps", type=int, default=svc.DEFAULT_STEPS)
    parser.add_argument("--cfg-rate", type=float, default=svc.DEFAULT_CFG_RATE)
    parser.add_argument("--pitch-shift", type=int, default=0)
    parser.add_argument("--fp16", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--max-ref-seconds", type=float, default=7.5)
    parser.add_argument("--f0-clean", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--parent-pid", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    args.repo = svc.resolve_svc_repo(args.repo, svc.INSTALL_ROOT)
    args.cache_dir = svc.resolve_svc_cache(args.cache_dir, svc.INSTALL_ROOT)
    if args.parent_pid:
        threading.Thread(target=_watch_parent, args=(args.parent_pid,), daemon=True).start()
    if args.probe:
        result = {"torch": False, "cuda": False, "seed_vc": False}
        try:
            os.environ.update(svc.cache_environment(args.cache_dir))
            import torch as probe_torch

            result.update(torch=probe_torch.__version__, cuda=probe_torch.cuda.is_available())
            if result["cuda"]:
                result["device"] = probe_torch.cuda.get_device_name()
            if args.repo is None:
                raise FileNotFoundError("找不到 Seed-VC 仓库")
            bootstrap(args.repo, args.cache_dir)
            result["seed_vc"] = True
        except Exception as exc:
            result["detail"] = f"{type(exc).__name__}: {exc}"
        result["ready"] = bool(result["torch"] and result["cuda"] and result["seed_vc"])
        print(json.dumps(result, ensure_ascii=False), flush=True)
        return 0 if result["ready"] else 1
    if not all((args.source, args.reference, args.output, args.repo)):
        parser.error("需要 --source、--reference、--output 和 Seed-VC 仓库")
    if not 10 <= args.steps <= 50 or not 0 <= args.cfg_rate <= 1.5 or not -48 <= args.pitch_shift <= 48:
        parser.error("steps 为 10–50，cfg-rate 为 0–1.5，pitch-shift 为 -48–48")
    log("启动 Seed-VC…")
    inference = bootstrap(args.repo, args.cache_dir)
    _load_audio_dependencies()
    if not torch.cuda.is_available():
        raise RuntimeError("Seed-VC 需要 CUDA，请检查显卡驱动和 SVC Python 中的 CUDA 版 PyTorch")
    convert(args, inference)
    return 0


if __name__ == "__main__":
    sys.exit(main())
