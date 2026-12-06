#!/usr/bin/env python3
"""PyTorch fp32 CPU reference for Kim's Mel-Band RoFormer (scripts/bench.sh).

    python3 torch_ref.py separate|demix KIM_REPO MelBandRoformer.ckpt in.wav out.wav [--threads N]

KIM_REPO is a checkout of https://github.com/KimberleyJensen/Mel-Band-Roformer-Vocal-Model: its model code and its
config are used unchanged.

separate: the passes of melband.cpp's Separate() and audio-separator: 11 s windows (dim_t = 1101), overlap 2, Hamming
          crossfade, last window aligned on the end, peaks scaled to 0.9 before and after.
demix:    Kim's utils.demix_track (8 s chunks, overlap 2, reflected border, linear fades, no normalization), copied
          below without autocast so that it runs in fp32 on the CPU.
Input: 16-bit stereo WAV at 44.1 kHz; output: the same, or 32-bit float with --float. Prints one line: TORCH mode=... load_s=... sep_s=...
"""
import argparse
import contextlib
import struct
import sys
import time
import wave

import numpy as np
import torch
import torch.nn as nn
import yaml

WINDOW = 1100 * 441


def read_wav(path):
    with wave.open(path) as w:
        assert w.getsampwidth() == 2 and w.getnchannels() == 2 and w.getframerate() == 44100, path
        return np.frombuffer(w.readframes(w.getnframes()), "<i2").reshape(-1, 2).T.astype(np.float32) / 32768


def write_wav(path, x, as_float=False):
    if as_float:  # IEEE float WAV, no clipping (format 3, which the wave module cannot write)
        data = np.ascontiguousarray(x.T, dtype="<f4").tobytes()
        fmt = struct.pack("<HHIIHH", 3, 2, 44100, 44100 * 8, 8, 32)
        with open(path, "wb") as f:
            f.write(b"RIFF" + struct.pack("<I", 4 + 8 + len(fmt) + 8 + len(data)) + b"WAVE")
            f.write(b"fmt " + struct.pack("<I", len(fmt)) + fmt + b"data" + struct.pack("<I", len(data)) + data)
        return
    pcm = np.clip(np.rint(x.T * 32768), -32768, 32767).astype("<i2")
    with wave.open(path, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(44100)
        w.writeframes(pcm.tobytes())


def load_model(kim_repo, ckpt):
    sys.path.insert(0, kim_repo)
    # torch.backends.cuda.sdp_kernel (used by Kim's attend.py) is deprecated, gone in recent torch; on the CPU it only
    # selected the kernel of F.scaled_dot_product_attention
    if not hasattr(torch.backends.cuda, "sdp_kernel"):
        torch.backends.cuda.sdp_kernel = lambda **_: contextlib.nullcontext()
    from models.mel_band_roformer.mel_band_roformer import MelBandRoformer

    with open(f"{kim_repo}/configs/config_vocals_mel_band_roformer.yaml") as f:
        config = yaml.load(f, Loader=yaml.FullLoader)
    model = MelBandRoformer(**config["model"])
    model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
    return model.eval()


def normalize(x, max_peak=0.9):
    m = float(np.abs(x).max())
    return x * (max_peak / m) if m > max_peak else x


def chunk_starts(n, size, step):
    starts = []
    for off in range(0, n, step):
        if off + size >= n:
            tail = max(n - size, 0)
            if not starts or starts[-1] != tail:
                starts.append(tail)
            break
        starts.append(off)
    return starts


def separate(model, mix, overlap=2):
    mix = normalize(mix)
    n = mix.shape[1]
    size = n if n <= WINDOW else WINDOW
    t = torch.from_numpy(np.ascontiguousarray(mix))
    win = torch.tensor(np.hamming(size), dtype=torch.float32)
    result = torch.zeros((2, n))
    counter = torch.zeros((2, n))
    with torch.inference_mode():
        for s in chunk_starts(n, size, max(1, size // overlap)):
            part = t[:, s:s + size]
            x = model(part.unsqueeze(0))[0]
            k = min(part.shape[-1], x.shape[-1])
            result[:, s:s + k] += x[:, :k] * win[:k]
            counter[:, s:s + k] += win[:k]
    return normalize((result / counter.clamp(min=1e-10)).numpy())


def demix_track(model, mix, C=352800, N=2):
    step = C // N
    fade_size = C // 10
    border = C - step
    mix = torch.from_numpy(mix)
    length_init = mix.shape[1]
    if mix.shape[1] > 2 * border and border > 0:
        mix = nn.functional.pad(mix, (border, border), mode="reflect")
    window_base = torch.ones(C)
    window_base[:fade_size] *= torch.linspace(0, 1, fade_size)
    window_base[-fade_size:] *= torch.linspace(1, 0, fade_size)
    result = torch.zeros((1,) + tuple(mix.shape))
    counter = torch.zeros((1,) + tuple(mix.shape))
    with torch.inference_mode():
        i = 0
        total_length = mix.shape[1]
        while i < total_length:
            part = mix[:, i:i + C]
            length = part.shape[-1]
            if length < C:
                if length > C // 2 + 1:
                    part = nn.functional.pad(input=part, pad=(0, C - length), mode="reflect")
                else:
                    part = nn.functional.pad(input=part, pad=(0, C - length, 0, 0), mode="constant", value=0)
            x = model(part.unsqueeze(0))[0]
            window = window_base.clone()
            if i == 0:
                window[:fade_size] = 1
            elif i + C >= total_length:
                window[-fade_size:] = 1
            result[..., i:i + length] += x[..., :length] * window[..., :length]
            counter[..., i:i + length] += window[..., :length]
            i += step
    est = (result / counter).numpy()
    np.nan_to_num(est, copy=False, nan=0.0)
    if length_init > 2 * border and border > 0:
        est = est[..., border:-border]
    return est[0]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["separate", "demix"])
    p.add_argument("kim_repo")
    p.add_argument("ckpt")
    p.add_argument("input")
    p.add_argument("output")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--float", action="store_true", help="write a 32-bit float WAV instead of 16-bit")
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    t0 = time.time()
    model = load_model(a.kim_repo, a.ckpt)
    mix = read_wav(a.input)
    t1 = time.time()
    y = separate(model, mix) if a.mode == "separate" else demix_track(model, mix)
    t2 = time.time()
    write_wav(a.output, y, a.float)
    print(f"TORCH mode={a.mode} load_s={t1 - t0:.1f} sep_s={t2 - t1:.1f} torch={torch.__version__}")


if __name__ == "__main__":
    main()
