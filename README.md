# melband.cpp

Vocal isolation with [Kim's Mel-Band RoFormer](https://huggingface.co/KimberleyJSN/melbandroformer) on a CPU, in a
quarter of PyTorch's memory: C++ on [ggml](https://github.com/ggml-org/ggml), no GPU, no PyTorch, no Python at
inference time. One binary, `melband`: a WAV in, the vocals out.

Built on [BSRoformer.cpp](https://github.com/chenmozhijin/BSRoformer.cpp) and tuned for small machines. On a 20 s excerpt of a song, it separates in **0.60 GB** of memory instead of 1.23 GB with
BSRoformer.cpp and 2.57 GB with PyTorch, with an output closer to the PyTorch fp32 reference (53.3 dB SNR instead of
46.0 dB), and a little faster than both on the CPU measured. With `--types f32` it matches PyTorch to 88 dB for
twice the memory. See [Measurements](#measurements).

What changed compared with BSRoformer.cpp v0.1.0:

| | BSRoformer.cpp v0.1.0 | melband.cpp |
|---|---|---|
| Transformer activations | all 66k rows of a window at once | tiles of 8192 rows, residual stream updated in place |
| Compute buffer, 11 s window | 743 MiB | 191 MiB |
| tanh, GELU | scalar `tanhf` / `erff` | AVX2+FMA (picked at runtime), scalar elsewhere |
| Default weights | q8_0 | transformers f16, the rest q8_0 (`--types mixed`) |
| DC bin of the mask | zeroed (`zero_dc` assumed) | kept, as in Kim's model code |
| Passes over a track | 8 s chunks, reflected borders: 7 passes for 20 s | 11 s windows, Hamming crossfade: 3 passes |
| Converter | torch, librosa, gguf, ~2 GB | numpy only, ~100 MB, no `torch.load` |
| ggml | any | submodule at 3af5f576, unmodified |

Only Kim's vocals checkpoint is supported by the converter and tested. The engine still contains BSRoformer.cpp's
BS-RoFormer, CUDA and Vulkan code paths; they build but are not tested here.

## Quickstart

```bash
git clone --recurse-submodules https://github.com/JulienZolli/melband.cpp && cd melband.cpp
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build -L unit          # no download needed

# Kim's checkpoint from Hugging Face (pinned revision, SHA-256 checked, 913 MB), then GGUF (274 MB)
pip install numpy
python3 scripts/fetch_checkpoint.py MelBandRoformer.ckpt
python3 scripts/convert_melband.py MelBandRoformer.ckpt vocals.gguf

# 44.1 kHz WAV in (mono or stereo), 16-bit stereo WAV of the vocals out
./build/melband vocals.gguf song.wav vocals.wav
```

No GGUF file is published: convert the official checkpoint yourself.

ggml is a submodule pinned at [3af5f576](https://github.com/ggml-org/ggml/commit/3af5f5760e19a96427f5f7a93b79cbdf3d4b265b)
and left unmodified; `-DGGML_DIR=/path/to/ggml` uses another checkout. `cmake` builds for the machine it runs on (`GGML_NATIVE=ON`). For a binary that runs on any x86-64 CPU with AVX2,
use `-DGGML_NATIVE=OFF -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON`. A fully generic build
(`-DGGML_NATIVE=OFF`) still uses the AVX2 activations when the CPU has them.

### CLI options

```
-t, --threads <N>          CPU threads (default: all hardware threads)
    --tile-rows <N>        rows per transformer tile; smaller uses less memory, same output; 0 = off (default 8192)
    --window <N>           samples per pass (default: the model's window, 485100 = 11 s)
    --overlap <N>          passes covering each sample (default 2)
    --single-pass-max <N>  tracks up to N samples run as one pass, no seam (default: the window)
    --no-normalize         keep peaks above 0.9 (default: scaled to 0.9 before and after, like audio-separator)
    --legacy-chunking      BSRoformer.cpp's chunking (8 s chunks, reflected border, linear fades)
    --format s16|f32       output samples (default s16)
    --json                 timing line on stdout
```

### Weight types: `mixed` or `f32`

`convert_melband.py --types` picks the storage of the weight matrices; biases and norms always stay f32. The default,
`mixed`, is the point of this project: the least memory for an output that stays close to PyTorch. `f32` is the
choice for maximum fidelity.

| `--types` | file | peak RSS, 20 s | time, 20 s | SNR vs PyTorch fp32 | pick it for |
|---|---|---|---|---|---|
| `mixed` (default) | 274 MB | **599 MB** | 81.4 s | 53.3 dB | memory: transformers f16, mask estimators q8_0 |
| `f32` | 913 MB | 1184 MB | 91.8 s | **87.8 dB** | fidelity: ~88 dB from PyTorch, twice the memory; can be the fastest on CPUs where f16 matmuls are slow |
| `q8_0` | 252 MB | 567 MB | 82.7 s | 45.6 dB | the smallest file, BSRoformer.cpp's default |

`--type REGEX=TYPE` overrides the storage for matching tensor names (first match wins), e.g. `--type 'blk\.[0-2]\.=q8_0'`.
The transformers hold 12% of the weights but carry the precision; the mask estimators (88% of the weights) tolerate
q8_0.

## Measurements

Everything below is reproduced by `scripts/bench.sh`, which downloads the clip, the checkpoint and the other engines
at pinned commits, builds them and prints every number of this section (about an hour on 4 cores).

**Clip.** [Free Software Song Bulgarian Style](https://commons.wikimedia.org/wiki/File:Free_Software_Song_Bulgarian_Style.ogg)
(Mark Forry, Yvette Osborne, Ron Fox, Steve Finney, Bill Cope, Kip McAtee, Ernie Provencher, Dan Auvil),
CC BY-SA 3.0, Wikimedia Commons: singing over a band, mastered to 0 dBFS. The excerpt is 20 s from 1:00 (3 passes
of 11 s); the whole song (3:08, 34 passes) shows how memory grows with the track. Decoded to 16-bit WAV by ffmpeg.

**Machine.** Google Colab CPU VM (High-RAM shape), AMD EPYC 7B12 (Zen 2), AVX2 + FMA + F16C, no AVX-512, pinned to
4 physical cores (`taskset -c 0-3`, 4 threads). Builds: `-DGGML_NATIVE=OFF -DGGML_AVX2=ON -DGGML_FMA=ON
-DGGML_F16C=ON -DGGML_AVX512=OFF` (llamafile kernels on). Times vary by a few percent from run to run on this VM.

**Reference.** PyTorch 2.14 fp32 on CPU running the model code and config of
[Kim's repository](https://github.com/KimberleyJensen/Mel-Band-Roformer-Vocal-Model) with Kim's checkpoint, with the
same passes as `Separate()`: 11 s windows, overlap 2, Hamming crossfade, peaks scaled to 0.9
(`scripts/bench/torch_ref.py`). Written as 16-bit WAV.

**SNR** = 10 log10(sum ref² / sum (ref − out)²) over the whole clip, both channels (`scripts/compare_wav.py`).
**Peak RSS** from `/usr/bin/time -v`. **Compute buffer** as logged by the engine
(`[Inference] Graph ready: ... compute_buffer=`). **Time** is the separation time, model load excluded.

### Memory, accuracy and speed

20 s excerpt, 3 passes:

| engine | weights | peak RSS | compute buffer | time | SNR vs PyTorch fp32 |
|---|---|---|---|---|---|
| PyTorch fp32 | f32 | 2569 MB | | 97.9 s | (reference) |
| BSRoformer.cpp v0.1.0 ¹ | q8_0 | 1231 MB | 743 MiB | 92.8 s | 46.0 dB |
| melband.cpp | mixed | **599 MB** | **191 MiB** | **81.4 s** | 53.3 dB |
| melband.cpp | f32 | 1184 MB | 191 MiB | 91.8 s | **87.8 dB** |
| melband.cpp | q8_0 | 567 MB | 191 MiB | 82.7 s | 45.6 dB |
| melband.cpp, `--tile-rows 0` | mixed | 1414 MB | 840 MiB | 84.2 s | identical bytes |
| melband.cpp, `--tile-rows 2048` | mixed | 546 MB | 143 MiB | 91.4 s | identical bytes |

Whole song, 3:08, 34 passes: melband.cpp `mixed` 797 MB (`--tile-rows 0`: 1612 MB, identical bytes), 966 s.

¹ upstream library at 9bc935c driven by `scripts/bench/upstream_separate.cpp`, which makes the same passes as
`Separate()` through upstream's `Inference::ProcessChunk`, on the same ggml, so that only the engine differs.

- **Tiling does not change the output.** `--tile-rows 0`, 2048 and 8192 give the same bytes on the excerpt and on the
  whole song, and `ctest` checks it on every build (`test_tiling`). Tiles of 2048 rows save a little more memory
  (546 MB) and run slightly slower (1 to 12% across runs on this VM).
- **Memory grows with the track length**, by about 27 bytes per stereo frame (audio, output, crossfade weights):
  about 0.65 GB for a minute, about 1.1 GB for 8 minutes. The compute buffer depends only on the window.
- What is left of the 599 MB: f16/q8_0 weights 261 MB, compute buffer 191 MiB, ggml's scratch for f16 matmuls,
  STFT, audio.
- **Most of the accuracy gain of `mixed` is the f16 transformers** (45.6 → 53.3 dB for 22 MB more). **Keeping the DC
  bin matters too**: zeroing it, as BSRoformer.cpp assumes, costs 5.5 dB with `mixed` (47.8 dB) and is by far the
  largest error with f32 weights (49.2 dB instead of 87.8 dB).
- **f32 is close to PyTorch, not identical**: 87.8 dB here, where both outputs are rounded to 16 bits. Written as float
  (`--format f32`) with Kim's chunking, it reaches 97.6 dB (next section).

**Speed.** One 11 s pass is 4.5 TFLOP (linear layers 69%, time attention 20%, mask estimators 10%); `mixed` runs it
at about 165 GFLOP/s on these 4 cores, so there is no large speedup left to find: the gain is memory. The weight type that runs fastest depends on the CPU: f16 costs
a conversion per matmul and f32 moves twice the bytes. On this EPYC `mixed` and `q8_0` are the fastest and f32 is 13%
slower; on CPUs with slow f16 conversion f32 can come first. Pick `--types` for your CPU if speed matters more than
memory.

### Compared with stems.cpp

[stems.cpp](https://github.com/betweentwomidnights/stems.cpp) also runs Kim's model on ggml (plus HTDemucs, BS-RoFormer
and others, on CPU, CUDA, Vulkan and Metal). It follows Kim's own inference script: 8 s chunks, reflected borders,
linear fades, no normalization. To compare engines rather than chunking, both run the same passes here and are
measured against PyTorch fp32 running Kim's `demix_track` (`melband.cpp --legacy-chunking --no-normalize`), same
20 s excerpt, same machine, 4 threads, CPU only. Without normalization the vocals peak at 1.15 on this loud mix, so
all of these write float WAVs (16-bit output would clip, and stems.cpp would rescale it):

| engine | weights | wall time | peak RSS | SNR vs PyTorch fp32 (`demix_track`) |
|---|---|---|---|---|
| PyTorch fp32 | f32 | 185.9 s | 2208 MB | (reference) |
| stems.cpp ² | F32 | 303.3 s | 2016 MB | **98.5 dB** |
| stems.cpp ² | F16 | 303.3 s | 1722 MB | 76.8 dB |
| melband.cpp `--legacy-chunking --no-normalize` | f32 | 154.0 s | 1341 MB | 97.6 dB |
| melband.cpp `--legacy-chunking --no-normalize` | mixed | **135.2 s** | **755 MB** | 53.2 dB |

² commit ea608c2 with its ggml fork at 4789417a, built with the same AVX2 flags, its published Kim GGUFs
(`./models.sh mel_band_roformer_kim`, `--encoding f16`), `stems-split --stems vocals --threads 4 --device cpu
--float32`. Wall time includes model loading for every row.

With the same weight precision, melband.cpp is about twice as fast as stems.cpp on this CPU and uses a third less
memory; both match PyTorch to about 98 dB in f32. stems.cpp's F16 file is more accurate than the default `mixed`
(76.8 vs 53.2 dB), at 2.3 times the memory: `mixed` trades accuracy for memory, `f32` does not.

## C++ API

```cpp
#include <bs_roformer/inference.h>

InferenceOptions opts;
opts.n_threads = 4;       // 0 = all hardware threads
opts.tile_rows = 8192;    // 0 = no tiling
Inference engine("vocals.gguf", opts);

std::vector<float> stereo = /* interleaved L/R at 44.1 kHz */;
SeparateOptions sep;      // window, overlap, single_pass_max, normalize
std::vector<std::vector<float>> stems = engine.Separate(stereo, sep);
```

`Inference::Process()` keeps BSRoformer.cpp's chunking.

## Tests

`ctest -L unit` runs without any download: the pass layout (`test_plan`), the AVX2 activations against libm
(`test_activations`), and bit-exactness of tiling on a small random model written by the test (`test_tiling`; with
`BSR_MODEL_PATH=vocals.gguf` it also checks the real model), the `melband` command line (`--help`, bad
options), plus WAV I/O and STFT round trips. CI builds and tests on Linux x86-64 (AVX2 and generic), Linux arm64 and macOS arm64.

## Credits

- [BSRoformer.cpp](https://github.com/chenmozhijin/BSRoformer.cpp) by chenmozhijin: the C++/ggml port this project
  starts from, with its history (MIT).
- [ggml](https://github.com/ggml-org/ggml) (MIT).
- [Kimberley Jensen](https://github.com/KimberleyJensen/Mel-Band-Roformer-Vocal-Model): the vocals model and its
  checkpoint (MIT).
- [ZFTurbo](https://github.com/ZFTurbo/Music-Source-Separation-Training): training and inference code for these
  models.
- [lucidrains](https://github.com/lucidrains/BS-RoFormer): the BS-RoFormer and Mel-Band RoFormer implementations.
- [audio-separator](https://github.com/nomadkaraoke/python-audio-separator): the windowed inference used as reference.
- [dr_libs](https://github.com/mackron/dr_libs): WAV input and output.

## License

MIT, see [LICENSE](LICENSE). The model weights are Kim's, under MIT.
