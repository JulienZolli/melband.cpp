// Benchmark driver for upstream BSRoformer.cpp (scripts/bench.sh): the same passes as melband.cpp's Separate()
// (11 s windows, overlap 2, Hamming crossfade, last window aligned on the end, peaks scaled to 0.9 before and after),
// computed by upstream's engine through Inference::ProcessChunk, so that only the engine differs.
//
//   upstream_separate <model.gguf> <input.wav> <output.wav>
//
// Input and output: 16-bit stereo WAV at 44.1 kHz. Last line on stdout: JSON with load and separation times.
// Upstream at 9bc935c has no thread setting: ggml's CPU backend uses its default of 4 threads.
#define DR_WAV_IMPLEMENTATION
#include "dr_libs/dr_wav.h"
#include "bs_roformer/inference.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <malloc.h>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr int kSampleRate = 44100;
constexpr long kWindow = 1100L * 441;  // dim_t = 1101 STFT frames, as melband.cpp's DefaultWindow()
constexpr long kOverlap = 2;

double MsSince(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
}

void Normalize(std::vector<float>& x, float max_peak = 0.9f) {
    float m = 0;
    for (float v : x) m = std::max(m, std::fabs(v));
    if (m > max_peak)
        for (float& v : x) v *= max_peak / m;
}

// as bsr::ChunkStarts in include/bs_roformer/plan.h
std::vector<long> ChunkStarts(long n, long size, long step) {
    std::vector<long> starts;
    for (long off = 0; off < n; off += step) {
        if (off + size >= n) {
            const long tail = std::max(n - size, 0L);
            if (starts.empty() || starts.back() != tail) starts.push_back(tail);
            break;
        }
        starts.push_back(off);
    }
    return starts;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 4) {
        std::fprintf(stderr, "usage: upstream_separate <model.gguf> <input.wav> <output.wav>\n");
        return 2;
    }
    // freed buffers above 1 MB go back to the system instead of staying in glibc's heap: this can only lower
    // upstream's peak RSS (melband.cpp does not need it)
    mallopt(M_MMAP_THRESHOLD, 1 << 20);
    try {
        const auto t0 = std::chrono::steady_clock::now();
        drwav wav;
        if (!drwav_init_file(&wav, argv[2], nullptr)) throw std::runtime_error("cannot read input WAV");
        if (wav.channels != 2 || wav.sampleRate != kSampleRate) {
            drwav_uninit(&wav);
            throw std::runtime_error("input must be stereo at 44.1 kHz");
        }
        const long n = static_cast<long>(wav.totalPCMFrameCount);
        std::vector<drwav_int16> pcm(static_cast<size_t>(n) * 2);
        const long got = static_cast<long>(drwav_read_pcm_frames_s16(&wav, n, pcm.data()));
        drwav_uninit(&wav);
        if (got != n || n == 0) throw std::runtime_error("short or empty input");

        std::vector<float> mix(pcm.size());
        for (size_t i = 0; i < mix.size(); ++i) mix[i] = pcm[i] / 32768.0f;
        std::vector<drwav_int16>().swap(pcm);
        Normalize(mix);

        Inference engine(argv[1]);
        const double load_ms = MsSince(t0);
        const auto t1 = std::chrono::steady_clock::now();

        const long size = n <= kWindow ? n : kWindow;
        const std::vector<long> starts = ChunkStarts(n, size, std::max(1L, size / kOverlap));
        std::vector<float> win(static_cast<size_t>(size));
        for (long i = 0; i < size; ++i)
            win[i] = size > 1 ? static_cast<float>(0.54 - 0.46 * std::cos(2.0 * M_PI * i / (size - 1))) : 1.0f;

        std::vector<float> acc(static_cast<size_t>(n) * 2, 0.0f), wsum(static_cast<size_t>(n), 0.0f);
        for (long s : starts) {
            const long k = std::min(size, n - s);
            std::vector<float> part(mix.begin() + s * 2, mix.begin() + (s + k) * 2);
            const std::vector<std::vector<float>> stems = engine.ProcessChunk(part);
            if (stems.empty() || static_cast<long>(stems[0].size()) < k * 2) throw std::runtime_error("no output");
            const std::vector<float>& v = stems[0];
            for (long i = 0; i < k; ++i) {
                acc[(s + i) * 2] += v[i * 2] * win[i];
                acc[(s + i) * 2 + 1] += v[i * 2 + 1] * win[i];
                wsum[s + i] += win[i];
            }
        }
        for (long i = 0; i < n; ++i) {
            const float w = std::max(wsum[i], 1e-10f);
            acc[i * 2] /= w;
            acc[i * 2 + 1] /= w;
        }
        std::vector<float>().swap(mix);
        std::vector<float>().swap(wsum);
        Normalize(acc);
        pcm.resize(acc.size());
        for (size_t i = 0; i < acc.size(); ++i)
            pcm[i] = static_cast<drwav_int16>(std::clamp(std::nearbyint(acc[i] * 32768.0f), -32768.0f, 32767.0f));

        drwav_data_format fmt = {};
        fmt.container = drwav_container_riff;
        fmt.format = DR_WAVE_FORMAT_PCM;
        fmt.channels = 2;
        fmt.sampleRate = kSampleRate;
        fmt.bitsPerSample = 16;
        drwav out;
        if (!drwav_init_file_write(&out, argv[3], &fmt, nullptr)) throw std::runtime_error("cannot write output WAV");
        const long written = static_cast<long>(drwav_write_pcm_frames(&out, n, pcm.data()));
        drwav_uninit(&out);
        if (written != n) throw std::runtime_error("short write");

        std::fflush(stdout);
        std::printf("{\"load_ms\": %.0f, \"sep_ms\": %.0f, \"frames\": %ld, \"passes\": %zu}\n", load_ms, MsSince(t1), n,
                    starts.size());
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
