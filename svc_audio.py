"""Sample-aligned WAV utilities shared by reference preparation, SVC and mixing."""

import subprocess
from math import gcd

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

RATE = 44100
CEILING = 0.95


def read_audio(path, rate=RATE, *, ffmpeg=None):
    try:
        source_rate, samples = wavfile.read(path)
    except (ValueError, OSError, EOFError):
        if ffmpeg is None:
            raise
        done = subprocess.run(
            [ffmpeg, "-nostdin", "-v", "error", "-i", str(path), "-f", "f32le", "-ac", "1",
             "-ar", str(rate), "pipe:1"],
            capture_output=True, timeout=120,
        )
        if done.returncode:
            raise ValueError(done.stderr.decode(errors="replace").strip())
        source_rate, samples = rate, np.frombuffer(done.stdout, dtype="<f4")
    if samples.dtype.kind == "i":
        samples = samples.astype(np.float32) / float(2 ** (samples.dtype.itemsize * 8 - 1))
    elif samples.dtype == np.uint8:
        samples = (samples.astype(np.float32) - 128) / 128
    else:
        samples = samples.astype(np.float32, copy=False)
    if not np.isfinite(samples).all():
        raise ValueError(f"音频含有无效采样：{path}")
    if rate != source_rate:
        divisor = gcd(rate, source_rate)
        samples = resample_poly(samples, rate // divisor, source_rate // divisor, axis=0)
    return samples


def write_audio(path, samples, *, pcm=True):
    if not np.isfinite(samples).all():
        raise ValueError(f"输出含有无效采样：{path}")
    if pcm:
        samples = np.rint(np.clip(samples, -1, 1) * 32767).astype(np.int16)
    wavfile.write(path, RATE, samples.astype(np.float32, copy=False) if not pcm else samples)


def mono(samples):
    return samples if samples.ndim == 1 else samples.mean(axis=1)


def stereo(samples):
    if samples.ndim == 2 and samples.shape[1] == 2:
        return samples
    return np.repeat(mono(samples)[:, None], 2, axis=1)


def fit(samples, length):
    if len(samples) >= length:
        return samples[:length]
    return np.pad(samples, [(0, length - len(samples))] + [(0, 0)] * (samples.ndim - 1))


def peak(samples):
    return float(np.max(np.abs(samples))) if samples.size else 0.0


def rms(samples):
    return float(np.sqrt(np.mean(np.square(samples), dtype=np.float64))) if samples.size else 0.0


def active_rms(samples):
    signal = mono(samples)
    active = signal[np.abs(signal) > 0.005]
    return rms(active if len(active) > 1000 else signal)


def trim_silence(samples):
    active = np.flatnonzero(np.abs(samples) >= 10 ** (-45 / 20))
    return samples[active[0]:active[-1] + 1] if len(active) else samples[:0]


def runs(mask):
    edges = np.flatnonzero(np.diff(np.pad(mask.astype(np.int8), 1)))
    return zip(edges[::2], edges[1::2])


def soft_limit(samples, knee=0.80):
    magnitude = np.abs(samples)
    excess = np.maximum(magnitude - knee, 0)
    limited = knee + (CEILING - knee) * np.tanh(excess / (CEILING - knee))
    return np.copysign(np.minimum(magnitude, limited), samples)


def match_active_rms(vocals, target):
    level = active_rms(vocals)
    if level <= 1e-9 or target <= 1e-9:
        return soft_limit(vocals), 1.0
    low, high = 0.0, min(128.0, 2 * target / level)
    while high < 128.0 and active_rms(soft_limit(vocals * high)) < target:
        high = min(128.0, 2 * high)
    for _ in range(17):
        gain = (low + high) / 2
        if active_rms(soft_limit(vocals * gain)) < target:
            low = gain
        else:
            high = gain
    return soft_limit(vocals * high), high
