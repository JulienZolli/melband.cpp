// Row tiling must not change the output: separating with tiles of any size gives the same bytes as without tiling.
//
// Runs on a small random Mel-Band RoFormer written by the test itself (same tensor layout and weight types as
// convert_melband.py --types mixed: transformers f16, mask estimators q8_0), so no download is needed. With
// BSR_MODEL_PATH=<model.gguf> it also checks a real model on a few seconds of synthetic audio.
#include "bs_roformer/inference.h"

#include <ggml.h>
#include <gguf.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

int failures = 0;

// deterministic pseudo-random numbers in [-1, 1)
struct Rng {
    uint64_t s;
    float Next() {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<float>((s >> 40) & 0xFFFFFF) / 8388608.0f - 1.0f;
    }
};

// Small model: what the C++ graph reads (heads = 8 and dim_head = 64 are fixed in model.h).
struct TinyConfig {
    int dim = 32, depth = 2, num_bands = 8, n_fft = 512, hop = 128, heads = 8, dim_head = 64, mlp_mult = 4;
};

void WriteTinyModel(const std::string& path) {
    const TinyConfig c;
    const int n_freq = c.n_fft / 2 + 1;
    const int inner = c.heads * c.dim_head;
    const int hidden = c.dim * c.mlp_mult;

    // contiguous, non-overlapping bands
    std::vector<int32_t> freqs_per_band(c.num_bands, n_freq / c.num_bands);
    freqs_per_band.back() += n_freq % c.num_bands;
    std::vector<int32_t> bands_per_freq(n_freq, 1), freq_indices;
    for (int f = 0; f < n_freq; ++f) {
        freq_indices.push_back(2 * f);
        freq_indices.push_back(2 * f + 1);
    }

    ggml_init_params ip = {64u << 20, nullptr, false};
    ggml_context* ctx = ggml_init(ip);
    gguf_context* g = gguf_init_empty();
    const std::string a = "mel_band_roformer.";
    gguf_set_val_str(g, "general.architecture", "mel_band_roformer");
    gguf_set_val_u32(g, (a + "dim").c_str(), c.dim);
    gguf_set_val_u32(g, (a + "depth").c_str(), c.depth);
    gguf_set_val_u32(g, (a + "num_bands").c_str(), c.num_bands);
    gguf_set_val_u32(g, (a + "stft_n_fft").c_str(), c.n_fft);
    gguf_set_val_u32(g, (a + "stft_hop_length").c_str(), c.hop);
    gguf_set_val_u32(g, (a + "stft_win_length").c_str(), c.n_fft);
    gguf_set_val_bool(g, (a + "stft_normalized").c_str(), false);
    gguf_set_val_bool(g, (a + "zero_dc").c_str(), true);
    gguf_set_val_u32(g, (a + "num_stems").c_str(), 1);
    gguf_set_val_u32(g, (a + "sample_rate").c_str(), 44100);
    gguf_set_val_u32(g, (a + "mask_estimator_depth").c_str(), 2);
    gguf_set_val_u32(g, (a + "mlp_expansion_factor").c_str(), c.mlp_mult);
    gguf_set_val_bool(g, (a + "skip_connection").c_str(), false);

    Rng rng{42};
    auto add_i32 = [&](const char* name, const std::vector<int32_t>& v) {
        ggml_tensor* t = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, static_cast<int64_t>(v.size()));
        std::memcpy(t->data, v.data(), v.size() * sizeof(int32_t));
        ggml_set_name(t, name);
        gguf_add_tensor(g, t);
    };
    // weight of shape (ne0 = inputs, ne1 = outputs), values ~ U(-1, 1) / sqrt(ne0) (+ offset for norm gains)
    auto add = [&](const std::string& name, int64_t ne0, int64_t ne1, ggml_type type, float offset = 0.0f) {
        std::vector<float> v(static_cast<size_t>(ne0 * ne1));
        const float scale = offset != 0.0f ? 0.1f : 1.0f / std::sqrt(static_cast<float>(ne0));
        for (float& x : v) x = offset + scale * rng.Next();
        ggml_tensor* t = ne1 > 1 ? ggml_new_tensor_2d(ctx, type, ne0, ne1) : ggml_new_tensor_1d(ctx, type, ne0);
        if (type == GGML_TYPE_F32) std::memcpy(t->data, v.data(), v.size() * sizeof(float));
        else if (type == GGML_TYPE_F16) ggml_fp32_to_fp16_row(v.data(), static_cast<ggml_fp16_t*>(t->data), ne0 * ne1);
        else ggml_quantize_chunk(type, v.data(), t->data, 0, ne1, ne0, nullptr);
        ggml_set_name(t, name.c_str());
        gguf_add_tensor(g, t);
    };

    add_i32("buffer_freq_indices", freq_indices);
    add_i32("buffer_num_bands_per_freq", bands_per_freq);
    add_i32("buffer_num_freqs_per_band", freqs_per_band);
    for (int b = 0; b < c.num_bands; ++b) {
        const int dim_in = freqs_per_band[b] * 4;
        const std::string p = "band_split." + std::to_string(b);
        add(p + ".norm.weight", dim_in, 1, GGML_TYPE_F32, 1.0f);
        add(p + ".linear.weight", dim_in, c.dim, GGML_TYPE_F32);
        add(p + ".linear.bias", c.dim, 1, GGML_TYPE_F32);
    }
    for (int l = 0; l < c.depth; ++l) {
        for (const char* kind : {"time", "freq"}) {
            const std::string p = "blk." + std::to_string(l) + "." + kind;
            add(p + "_attn_norm.weight", c.dim, 1, GGML_TYPE_F32, 1.0f);
            add(p + "_attn_qkv.weight", c.dim, 3 * inner, GGML_TYPE_F16);
            add(p + "_attn_gate.weight", c.dim, c.heads, GGML_TYPE_F16);
            add(p + "_attn_gate.bias", c.heads, 1, GGML_TYPE_F32);
            add(p + "_attn_out.weight", inner, c.dim, GGML_TYPE_F16);
            add(p + "_ff_norm.weight", c.dim, 1, GGML_TYPE_F32, 1.0f);
            add(p + "_ff_in.weight", c.dim, hidden, GGML_TYPE_F16);
            add(p + "_ff_in.bias", hidden, 1, GGML_TYPE_F32);
            add(p + "_ff_out.weight", hidden, c.dim, GGML_TYPE_F16);
            add(p + "_ff_out.bias", c.dim, 1, GGML_TYPE_F32);
            add(p + "_norm.weight", c.dim, 1, GGML_TYPE_F32, 1.0f);
        }
    }
    for (int b = 0; b < c.num_bands; ++b) {
        const int dim_in = freqs_per_band[b] * 4;
        const std::string p = "mask_est.0.freq." + std::to_string(b) + ".mlp.";
        add(p + "0.weight", c.dim, hidden, GGML_TYPE_Q8_0);
        add(p + "0.bias", hidden, 1, GGML_TYPE_F32);
        add(p + "2.weight", hidden, dim_in * 2, GGML_TYPE_Q8_0);
        add(p + "2.bias", dim_in * 2, 1, GGML_TYPE_F32);
    }
    if (!gguf_write_to_file(g, path.c_str(), false)) {
        std::fprintf(stderr, "cannot write %s\n", path.c_str());
        std::exit(EXIT_FAILURE);
    }
    gguf_free(g);
    ggml_free(ctx);
}

// stereo test signal: two tones per channel, a sweep and some noise
std::vector<float> Signal(long frames) {
    std::vector<float> x(static_cast<size_t>(frames) * 2);
    Rng rng{7};
    for (long i = 0; i < frames; ++i) {
        const double t = i / 44100.0;
        const double sweep = std::sin(2 * 3.14159265358979 * (200 + 1500 * t) * t);
        x[i * 2] = static_cast<float>(0.3 * std::sin(2 * 3.14159265358979 * 220 * t) + 0.2 * sweep + 0.05 * rng.Next());
        x[i * 2 + 1] = static_cast<float>(0.3 * std::sin(2 * 3.14159265358979 * 330 * t) + 0.2 * sweep + 0.05 * rng.Next());
    }
    return x;
}

std::vector<float> Run(const std::string& model, const std::vector<float>& audio, int tile_rows, const SeparateOptions& so) {
    InferenceOptions o;
    o.tile_rows = tile_rows;
    o.force_cpu = true;
    Inference engine(model, o);
    std::vector<std::vector<float>> stems = engine.Separate(audio, so);
    return stems.at(0);
}

void ExpectSame(const char* what, int tile_rows, const std::vector<float>& ref, const std::vector<float>& got) {
    const bool same = ref.size() == got.size() && std::memcmp(ref.data(), got.data(), ref.size() * sizeof(float)) == 0;
    double peak = 0.0;
    for (float v : got) peak = std::fmax(peak, std::fabs(v));
    std::printf("%s, tile_rows=%d: %s (%zu samples, peak %.3f)\n", what, tile_rows, same ? "identical" : "DIFFERENT",
                got.size(), peak);
    if (!same || peak == 0.0) ++failures;
}

}  // namespace

int main() {
    const std::string tiny = "test_tiling_model.gguf";
    WriteTinyModel(tiny);

    // 1 s in one pass (window 140800 samples at hop 128), then 3 s in overlapping passes of 1 s
    const std::vector<float> audio = Signal(44100);
    const std::vector<float> ref = Run(tiny, audio, 0, {});
    for (int rows : {1, 100, 1000, 8192}) ExpectSame("tiny model, 1 pass", rows, ref, Run(tiny, audio, rows, {}));

    SeparateOptions passes;
    passes.window = 44100;
    const std::vector<float> audio3 = Signal(3 * 44100);
    const std::vector<float> ref3 = Run(tiny, audio3, 0, passes);
    ExpectSame("tiny model, 5 passes", 300, ref3, Run(tiny, audio3, 300, passes));
    std::remove(tiny.c_str());

    if (const char* real = std::getenv("BSR_MODEL_PATH")) {
        const std::vector<float> clip = Signal(4 * 44100);
        const std::vector<float> real_ref = Run(real, clip, 0, {});
        for (int rows : {2048, 8192}) ExpectSame("BSR_MODEL_PATH", rows, real_ref, Run(real, clip, rows, {}));
    }

    if (failures) return EXIT_FAILURE;
    std::printf("test_tiling: ok\n");
    return EXIT_SUCCESS;
}
