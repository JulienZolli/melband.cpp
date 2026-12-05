#!/usr/bin/env python3
"""Convert Kim's Mel-Band RoFormer vocals checkpoint to GGUF, with numpy only and low memory.

    python3 scripts/convert_melband.py MelBandRoformer.ckpt model.gguf [--types mixed|q8_0|f16|f32] [--type REGEX=TYPE ...]

Compared with convert_to_gguf.py of BSRoformer.cpp (the general converter, which needs torch, librosa, gguf and a YAML config):
  - numpy is the only dependency;
  - the checkpoint must have the SHA-256 of the file fetch_checkpoint.py downloads, and is never unpickled by
    torch.load: a restricted Unpickler only accepts what a state_dict of float32 tensors contains, nothing executable;
  - tensors are read, converted and written one at a time: about 100 MB peak instead of about 2 GB.
It only knows the hyperparameters of Kim's vocals model (KimberleyJSN/melbandroformer, config
vocals_mel_band_roformer.yaml) and refuses checkpoints whose shapes do not match. With --types q8_0 the output only
differs from `convert_to_gguf.py --dtype q8_0` with that config by one byte, zero_dc (see HPARAMS).

Weight types. Biases and norm weights always stay f32. Other weights get, in order:
  1. the first --type REGEX=TYPE whose regex matches the GGUF tensor name (re.search), e.g. --type 'blk\\.[0-2]\\.=q8_0';
  2. the --types preset: mixed (default) = transformer weights (blk.*) in f16, the rest in q8_0; or one type for all.
A weight whose rows are not a multiple of 32 cannot be q8_0 and stays f32, like in convert_to_gguf.py.
Why mixed: the transformers hold 12% of the weights but carry the accuracy. Against a PyTorch fp32 reference on a
20 s excerpt of a song, all-q8_0 scores 45.6 dB and mixed 53.3 dB, for 22 MB more (274 MB instead of 252 MB).
"""
import argparse
import importlib.util
import pickle
import re
import struct
import sys
import zipfile
from collections import OrderedDict
from pathlib import Path

import numpy as np

ARCH = "mel_band_roformer"
SR, N_FFT, NUM_BANDS = 44100, 2048, 60
# `model` section of vocals_mel_band_roformer.yaml, in the order convert_to_gguf.py writes it. zero_dc is False: the
# YAML does not set it and convert_to_gguf.py assumes True (ZFTurbo's default), but Kim's model code, which the
# checkpoint was trained with, never zeroes the DC bin (neither does audio-separator's copy).
HPARAMS = [("dim", "u32", 384), ("depth", "u32", 6), ("num_bands", "u32", NUM_BANDS), ("stft_n_fft", "u32", N_FFT),
           ("stft_hop_length", "u32", 441), ("stft_win_length", "u32", 2048), ("stft_normalized", "bool", False),
           ("zero_dc", "bool", False), ("num_stems", "u32", 1), ("stereo", "bool", True), ("sample_rate", "u32", SR),
           ("time_transformer_depth", "u32", 1), ("freq_transformer_depth", "u32", 1),
           ("linear_transformer_depth", "u32", 0), ("mask_estimator_depth", "u32", 2), ("dim_head", "u32", 64),
           ("heads", "u32", 8), ("mlp_expansion_factor", "u32", 4), ("skip_connection", "bool", False),
           ("default_chunk_size", "u32", 352800), ("default_num_overlap", "u32", 2)]
HP = {k: v for k, _, v in HPARAMS}

GGML_F32, GGML_F16, GGML_Q8_0, GGML_I32 = 0, 1, 8, 26
TYPES = {"f32": GGML_F32, "f16": GGML_F16, "q8_0": GGML_Q8_0}
FILE_TYPE = {GGML_F32: 0, GGML_F16: 1, GGML_Q8_0: 7}  # llama_ftype ALL_F32, MOSTLY_F16, MOSTLY_Q8_0
QK8_0 = 32
ALIGN = 32
KV_U32, KV_BOOL, KV_STRING, KV_U64 = 4, 7, 8, 10


# --- mel filterbank buffers ---------------------------------------------------------------------------------------
def mel_filters(sr: int, n_fft: int, n_mels: int) -> np.ndarray:
    """librosa.filters.mel(sr=sr, n_fft=n_fft, n_mels=n_mels) (fmin 0, fmax sr/2, htk=False, norm="slaney"), float32.
    Only its support matters (which frequencies go to which band); any difference would change buffer_freq_indices."""
    f_sp, min_log_hz, logstep = 200.0 / 3, 1000.0, np.log(6.4) / 27.0
    min_log_mel = min_log_hz / f_sp

    def hz_to_mel(f):
        f = np.asanyarray(f, dtype=np.float64)
        return np.where(f >= min_log_hz, min_log_mel + np.log(np.maximum(f, 1e-10) / min_log_hz) / logstep, f / f_sp)

    def mel_to_hz(m):
        m = np.asanyarray(m, dtype=np.float64)
        return np.where(m >= min_log_mel, min_log_hz * np.exp(logstep * (m - min_log_mel)), f_sp * m)

    weights = np.zeros((n_mels, 1 + n_fft // 2), dtype=np.float32)
    fftfreqs = np.fft.rfftfreq(n=n_fft, d=1.0 / sr)
    mel_f = mel_to_hz(np.linspace(hz_to_mel(0.0), hz_to_mel(sr / 2.0), n_mels + 2))
    fdiff = np.diff(mel_f)
    ramps = np.subtract.outer(mel_f, fftfreqs)
    for i in range(n_mels):
        weights[i] = np.maximum(0, np.minimum(-ramps[i] / fdiff[i], ramps[i + 2] / fdiff[i + 1]))
    weights *= (2.0 / (mel_f[2: n_mels + 2] - mel_f[:n_mels]))[:, np.newaxis]
    return weights


def buffers() -> list[tuple[str, np.ndarray]]:
    mel = mel_filters(SR, N_FFT, NUM_BANDS)
    mel[0, 0] = max(mel[0, 0], 1e-6)
    mel[-1, -1] = max(mel[-1, -1], 1e-6)
    fpb = mel > 0
    assert fpb.any(axis=0).all(), "every frequency must belong to a band"
    freqs = N_FFT // 2 + 1
    fi = np.broadcast_to(np.arange(freqs), (NUM_BANDS, freqs))[fpb]
    fi = (fi[:, None] * 2 + np.arange(2)).reshape(-1)  # stereo: (f s) -> 2f + s
    return [("buffer_freq_indices", fi.astype(np.int32)), ("buffer_num_bands_per_freq", fpb.sum(axis=0).astype(np.int32)),
            ("buffer_num_freqs_per_band", fpb.sum(axis=1).astype(np.int32))]


# --- checkpoint reading (torch.save zip format) without torch ---------------------------------------------------
class Lazy:
    """A tensor not read yet: float32 values in data/<key> of the archive."""

    def __init__(self, key: str, offset: int, size: tuple, stride: tuple):
        self.key, self.offset, self.shape, self.stride = key, offset, tuple(size), tuple(stride)

    def numel(self) -> int:
        return int(np.prod(self.shape, dtype=np.int64))


class FloatStorage:  # storage type marker; only float32 is accepted
    pass


def _rebuild_tensor_v2(storage, offset, size, stride, requires_grad=False, hooks=None, metadata=None):
    return Lazy(storage, offset, size, stride)


def _rebuild_parameter(data, requires_grad=False, hooks=None):
    return data


class StateDictUnpickler(pickle.Unpickler):
    ALLOWED = {("collections", "OrderedDict"): OrderedDict, ("torch._utils", "_rebuild_tensor_v2"): _rebuild_tensor_v2,
               ("torch._utils", "_rebuild_parameter"): _rebuild_parameter, ("torch", "FloatStorage"): FloatStorage}

    def find_class(self, module, name):
        try:
            return self.ALLOWED[(module, name)]
        except KeyError:
            raise pickle.UnpicklingError(f"checkpoint: {module}.{name} refused (state_dict of float32 tensors expected)") from None

    def persistent_load(self, pid):
        kind, storage_type, key = pid[0], pid[1], pid[2]
        if kind != "storage" or storage_type is not FloatStorage:
            raise pickle.UnpicklingError(f"checkpoint: storage {pid[:2]!r} refused (float32 expected)")
        return str(key)


def read_state_dict(z: zipfile.ZipFile) -> tuple[str, dict]:
    pkl = [n for n in z.namelist() if n.endswith("/data.pkl")]
    if len(pkl) != 1:
        raise ValueError(f"checkpoint: {len(pkl)} data.pkl in the archive, expected one")
    prefix = pkl[0][: -len("data.pkl")]
    if prefix + "byteorder" in z.namelist() and z.read(prefix + "byteorder") != b"little":
        raise ValueError("checkpoint: big-endian data")
    with z.open(pkl[0]) as f:
        obj = StateDictUnpickler(f).load()
    for k in ("state_dict", "model"):
        if isinstance(obj, dict) and k in obj:
            obj = obj[k]
    sd = OrderedDict((k[7:] if k.startswith("module.") else k, v) for k, v in obj.items())
    bad = [k for k, v in sd.items() if not isinstance(v, Lazy)]
    if bad:
        raise ValueError(f"checkpoint: entries that are not tensors: {bad[:5]}")
    return prefix, sd


def load_tensor(z: zipfile.ZipFile, prefix: str, t: Lazy) -> np.ndarray:
    raw = np.frombuffer(z.read(f"{prefix}data/{t.key}"), dtype="<f4")
    last = t.offset + sum((n - 1) * st for n, st in zip(t.shape, t.stride)) if t.numel() else t.offset - 1
    if t.offset < 0 or min(t.stride, default=0) < 0 or last >= len(raw):
        raise ValueError(f"checkpoint: tensor {t.key} reaches outside its storage")
    out = np.lib.stride_tricks.as_strided(raw[t.offset:], shape=t.shape, strides=[s * 4 for s in t.stride])
    return np.ascontiguousarray(out, dtype=np.float32)


def check_shapes(sd: dict) -> None:
    """Refuse checkpoints that are not Kim's vocals configuration (the hyperparameters above are hardcoded)."""
    dim, depth, heads, dim_head = HP["dim"], HP["depth"], HP["heads"], HP["dim_head"]
    expect = {"layers.0.0.layers.0.0.to_qkv.weight": (3 * heads * dim_head, dim),
              "layers.0.0.layers.0.1.net.1.weight": (dim * HP["mlp_expansion_factor"], dim)}
    for k, shape in expect.items():
        if k not in sd or sd[k].shape != shape:
            got = sd[k].shape if k in sd else "missing"
            raise ValueError(f"checkpoint: {k} is {got}, expected {shape}: not Kim's vocals Mel-Band RoFormer. "
                             "Use BSRoformer.cpp's scripts/convert_to_gguf.py with the model's YAML config instead.")
    layers = {int(k.split(".")[1]) for k in sd if k.startswith("layers.")}
    bands = {int(k.split(".")[2]) for k in sd if k.startswith("band_split.to_features.")}
    if len(layers) != depth or len(bands) != NUM_BANDS:
        raise ValueError(f"checkpoint: {len(layers)} layers and {len(bands)} bands, expected {depth} and {NUM_BANDS}")


# --- names and quantization (as in convert_to_gguf.py) ---------------------------------------------------------
def map_key_name(key: str) -> str:
    parts = key.split(".")
    suffix = {"gamma": "weight", "beta": "bias"}.get(parts[-1], parts[-1])
    if key.startswith("layers."):
        layer, kind = parts[1], "time" if parts[2] == "0" else "freq"
        if len(parts) >= 5 and parts[3] == "norm":
            return f"blk.{layer}.{kind}_norm.{suffix}"
        if len(parts) >= 6 and parts[3] == "layers":
            if parts[5] == "0" and len(parts) > 6:
                sub = {"norm": "attn_norm", "to_qkv": "attn_qkv", "to_out": "attn_out", "to_gates": "attn_gate"}.get(parts[6])
                if sub:
                    return f"blk.{layer}.{kind}_{sub}.{suffix}"
            elif parts[5] == "1" and len(parts) >= 8 and parts[6] == "net":
                sub = {"0": "ff_norm", "1": "ff_in", "4": "ff_out"}.get(parts[7])
                if sub:
                    return f"blk.{layer}.{kind}_{sub}.{suffix}"
    if key.startswith("band_split.to_features"):
        if parts[3] == "0":
            return f"band_split.{parts[2]}.norm.{suffix}"
        if parts[3] == "1":
            return f"band_split.{parts[2]}.linear.{suffix}"
    if key.startswith("mask_estimators"):
        return f"mask_est.{parts[1]}.freq.{parts[3]}.mlp.{parts[5]}.{suffix}"
    if key.startswith("final_norm"):
        return f"final_norm.{suffix}"
    return key.replace(".", "_")


def is_weight_matrix(name: str) -> bool:
    """Weights that may be stored below f32 (convert_to_gguf.py should_quantize): not biases, not norm weights."""
    return "bias" not in name and "norm.weight" not in name and "weight" in name


def weight_type(name: str, shape: tuple, preset: str, rules: list[tuple[re.Pattern, int]]) -> int:
    if not is_weight_matrix(name):
        return GGML_F32
    typ = next((t for rx, t in rules if rx.search(name)), None)
    if typ is None:
        typ = (GGML_F16 if name.startswith("blk.") else GGML_Q8_0) if preset == "mixed" else TYPES[preset]
    if typ == GGML_Q8_0 and shape[-1] % QK8_0 != 0:
        return GGML_F32
    return typ


def q8_0(x: np.ndarray) -> np.ndarray:
    """Q8_0 as in gguf-py (gguf.quants): blocks of 32, float16 scale = max|x| / 127, round half away from zero."""
    rows = x.reshape(-1, QK8_0).astype(np.float32)
    d = np.abs(rows).max(axis=1, keepdims=True) / 127
    with np.errstate(divide="ignore"):
        inv = np.where(d == 0, 0, 1 / d)
    v = rows * inv
    a = np.abs(v)
    fl = np.floor(a)
    qs = (np.sign(v) * (fl + np.floor(2 * (a - fl)))).astype(np.int8)
    return np.concatenate([d.astype(np.float16).view(np.uint8), qs.view(np.uint8)], axis=1)


def nbytes(typ: int, n: int) -> int:
    return {GGML_F32: n * 4, GGML_F16: n * 2, GGML_Q8_0: n // QK8_0 * 34, GGML_I32: n * 4}[typ]


def encode(typ: int, a: np.ndarray) -> bytes:
    if typ == GGML_Q8_0:
        return q8_0(a).tobytes()
    if typ == GGML_F16:
        return a.astype(np.float16).tobytes()
    return a.tobytes()


# --- GGUF v3 writer, streaming ------------------------------------------------------------------------------------
def s(b: str) -> bytes:
    e = b.encode()
    return struct.pack("<Q", len(e)) + e


def kv(key: str, kind: str, value) -> bytes:
    if kind == "u32":
        return s(key) + struct.pack("<II", KV_U32, value)
    if kind == "u64":
        return s(key) + struct.pack("<IQ", KV_U64, value)
    if kind == "bool":
        return s(key) + struct.pack("<IB", KV_BOOL, int(value))
    return s(key) + struct.pack("<I", KV_STRING) + s(value)


def pad(n: int) -> int:
    return (ALIGN - n % ALIGN) % ALIGN


def check_checkpoint_hash(ckpt: str) -> None:
    """Only the checkpoint fetch_checkpoint.py downloads (pinned revision, known SHA-256) is converted."""
    spec = importlib.util.spec_from_file_location("fetch_checkpoint", Path(__file__).with_name("fetch_checkpoint.py"))
    fetch = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fetch)
    got = fetch.sha256(ckpt)
    if got != fetch.SHA256:
        raise ValueError(f"{ckpt}: SHA-256 {got}, expected {fetch.SHA256} (Kim's checkpoint, see fetch_checkpoint.py)")


def convert(ckpt: str, out: str, preset: str = "mixed", rules: list[tuple[re.Pattern, int]] = ()) -> dict:
    check_checkpoint_hash(ckpt)
    with zipfile.ZipFile(ckpt) as z:
        return write_gguf(z, out, preset, rules)


def write_gguf(z: zipfile.ZipFile, out: str, preset: str, rules: list[tuple[re.Pattern, int]]) -> dict:
    prefix, sd = read_state_dict(z)
    check_shapes(sd)
    # the mel-band buffers are not persistent in Kim's model: the checkpoint holds only the weights
    weights = [(k, map_key_name(k), t) for k, t in sd.items()]
    params = sum(t.numel() for t in sd.values())

    # tensor infos (name, numpy shape, ggml type, bytes), computed without reading any data
    bufs = buffers()
    infos = [(name, a.shape, GGML_I32, a.nbytes) for name, a in bufs]
    for _, name, t in weights:
        typ = weight_type(name, t.shape, preset, list(rules))
        infos.append((name, t.shape, typ, nbytes(typ, t.numel())))
    used = {typ for _, _, typ, _ in infos[len(bufs):]}
    file_type = FILE_TYPE[GGML_Q8_0 if GGML_Q8_0 in used else GGML_F16 if GGML_F16 in used else GGML_F32]

    meta = [("general.architecture", "str", ARCH), ("general.name", "str", "Mel-Band-Roformer Separator"),
            ("general.description", "str", "Music source separation model"), ("general.file_type", "u32", file_type),
            ("general.quantization_version", "u32", 2), ("general.parameter_count", "u64", params)]
    meta += [(f"{ARCH}.{k}", kind, v) for k, kind, v in HPARAMS]

    counts = {}
    with open(out, "wb") as f:
        f.write(b"GGUF" + struct.pack("<IQQ", 3, len(infos), len(meta)))
        for k, kind, v in meta:
            f.write(kv(k, kind, v))
        off = 0
        for name, shape, typ, size in infos:
            f.write(s(name) + struct.pack("<I", len(shape)) + b"".join(struct.pack("<Q", d) for d in reversed(shape))
                    + struct.pack("<IQ", typ, off))
            off += size + pad(size)
        f.write(b"\0" * pad(f.tell()))
        for i, (name, shape, typ, size) in enumerate(infos):
            if i < len(bufs):
                data = bufs[i][1].tobytes()
            else:
                data = encode(typ, load_tensor(z, prefix, weights[i - len(bufs)][2]))
                tname = next(k for k, v in TYPES.items() if v == typ)
                counts[tname] = counts.get(tname, 0) + 1
            assert len(data) == size, (name, len(data), size)
            f.write(data + b"\0" * pad(size))
    return {"tensors": len(infos), "types": counts, "parameters": params}


def parse_rule(text: str) -> tuple[re.Pattern, int]:
    rx, sep, typ = text.rpartition("=")
    if not sep or typ not in TYPES:
        raise argparse.ArgumentTypeError(f"--type expects REGEX=TYPE with TYPE in {sorted(TYPES)}, got {text!r}")
    return re.compile(rx), TYPES[typ]


def main(argv: list[str]) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("checkpoint", help="MelBandRoformer.ckpt from KimberleyJSN/melbandroformer")
    ap.add_argument("output", help="GGUF file to write")
    ap.add_argument("--types", choices=["mixed", *TYPES], default="mixed",
                    help="weight types: mixed (transformers f16, rest q8_0; default) or one type for every weight")
    ap.add_argument("--type", dest="rules", type=parse_rule, action="append", default=[], metavar="REGEX=TYPE",
                    help="type for weights whose GGUF name matches REGEX (first match wins); repeatable")
    a = ap.parse_args(argv)
    print(convert(a.checkpoint, a.output, a.types, a.rules))


if __name__ == "__main__":
    main(sys.argv[1:])
