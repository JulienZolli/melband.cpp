#pragma once
// How a track is cut into model passes (Inference::Separate). Header-only so it can be tested without a model.

#include <algorithm>
#include <vector>

namespace bsr {

// Inference window of Kim's vocals model: dim_t = 1101 STFT frames (inference.dim_t in vocals_mel_band_roformer.yaml,
// the value audio-separator and ZFTurbo's inference use). With a centered STFT, dim_t frames span dim_t - 1 hops:
// 1100 * 441 = 485100 samples, 11 s at 44.1 kHz. The GGUF does not store dim_t; its default_chunk_size is the training
// chunk (8 s).
constexpr int kDefaultDimT = 1101;

inline long DefaultWindow(int hop_length) { return static_cast<long>(kDefaultDimT - 1) * hop_length; }

struct Plan {
    long size = 0;            // length of each pass, in stereo frames
    std::vector<long> starts; // first frame of each pass
};

// Pass starts every `step` frames; the last pass is aligned on the end of the track (chunk_starts of audio-separator).
inline std::vector<long> ChunkStarts(long n, long size, long step) {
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

// n: track length in frames; window: pass length; overlap: passes covering each frame (step = window / overlap);
// single_max: tracks up to this length run as one pass over the whole track (no seam).
inline Plan PlanPasses(long n, long window, long overlap, long single_max) {
    const long size = n <= single_max ? n : window;
    const long step = std::max(1L, size / std::max(1L, overlap));
    return {size, ChunkStarts(n, size, step)};
}

}  // namespace bsr
