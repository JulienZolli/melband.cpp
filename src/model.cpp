#include "model.h"
#include "activations.h"
#include <ggml.h>
#include <ggml-alloc.h>
#include <ggml-backend.h>
#include <gguf.h>
#include <ggml-cpu.h>
#include <iostream>
#include <stdexcept>
#include <cstring>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <string>
#include <thread>
#include <vector>

namespace {
bool EnvIsSet(const char* name) {
#if defined(_MSC_VER)
    size_t required = 0;
    return ::getenv_s(&required, nullptr, 0, name) == 0 && required > 0;
#else
    return std::getenv(name) != nullptr;
#endif
}

ggml_tensor* ApplyRopeExtNormalInplace(ggml_context* ctx, ggml_tensor* tensor, ggml_tensor* pos, int dim_head) {
    return ggml_rope_ext_inplace(ctx, tensor, pos, nullptr, dim_head,
                                 GGML_ROPE_TYPE_NORMAL, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
}

ggml_tensor* RestoreDirectRopeFlat(ggml_context* ctx, ggml_tensor* rope_flat,
                                   int dim_head, int heads, int seq, int batch) {
    return ggml_view_4d(ctx, rope_flat, dim_head, heads, seq, batch,
                        rope_flat->nb[1], rope_flat->nb[2],
                        static_cast<size_t>(seq) * rope_flat->nb[2], 0);
}

bool CanSplitQkvWeight(const ggml_tensor* weight, int dim_inner) {
    return weight && weight->ne[1] == 3 * dim_inner;
}

void LogSplitQkvFallbackOnce(const char* scope, const ggml_tensor* weight, int dim_inner) {
    static bool logged = false;
    if (logged) {
        return;
    }
    logged = true;
    std::cerr << "[Model] QKV weight shape for " << scope << " is ["
              << (weight ? weight->ne[0] : 0) << ", "
              << (weight ? weight->ne[1] : 0)
              << "]; expected second dimension " << 3 * dim_inner
              << ". Falling back to fused QKV projection." << std::endl;
}

void SetTensorName(ggml_tensor* tensor, const std::string& name) {
    if (tensor) {
        ggml_set_name(tensor, name.c_str());
    }
}

}

BSRoformer::BSRoformer() {
}

BSRoformer::~BSRoformer() {
    if (buffer_weights_) ggml_backend_buffer_free(buffer_weights_);
    if (backend_) ggml_backend_free(backend_);
    if (ctx_weights_) ggml_free(ctx_weights_);
}

void BSRoformer::Initialize(const std::string& model_path, int n_threads, bool force_cpu) {
    if (force_cpu || EnvIsSet("BSR_FORCE_CPU")) {
        backend_ = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    } else {
        backend_ = ggml_backend_init_best();
    }
    if (!backend_) {
        throw std::runtime_error("Failed to initialize ggml backend");
    }
    std::cout << "Using backend: " << ggml_backend_name(backend_) << std::endl;
    cpu_backend_ = ggml_backend_is_cpu(backend_);
    if (cpu_backend_) {
        // ggml's own default is GGML_DEFAULT_N_THREADS (4), whatever the machine
        if (n_threads <= 0) n_threads = static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
        ggml_backend_cpu_set_n_threads(backend_, n_threads);
    }

    LoadWeights(model_path);
}

void BSRoformer::LoadWeights(const std::string& path) {
    std::cout << "Loading model from " << path << std::endl;

    struct gguf_init_params params = {
        /*.no_alloc = */ true,
        /*.ctx      = */ &ctx_weights_,
    };

    struct gguf_context* ctx_gguf = gguf_init_from_file(path.c_str(), params);
    if (!ctx_gguf) {
        throw std::runtime_error("Failed to load GGUF file: " + path);
    }

    // 1. Read Architecture first to determine key prefix
    int kv_idx = gguf_find_key(ctx_gguf, "general.architecture");
    if (kv_idx >= 0) {
        architecture_ = gguf_get_val_str(ctx_gguf, kv_idx);
    } else {
        throw std::runtime_error("Key 'general.architecture' not found in GGUF file. Please re-convert the model with the latest script.");
    }
    
    std::cout << "Architecture: " << architecture_ << std::endl;
    
    // Normalization for legacy models (if any) or simplified internal handling
    if (architecture_ == "bs") architecture_ = "bs_roformer";
    if (architecture_ == "mel_band") architecture_ = "mel_band_roformer";

    std::string kp = architecture_ + "."; // key prefix, e.g. "bs_roformer." or "mel_band_roformer."

    // Set internal flags based on architecture
    if (architecture_ == "bs_roformer") {
        has_final_norm_ = true;
        transformer_norm_output_ = false;
    } else {
        // mel_band_roformer
        has_final_norm_ = false;
        transformer_norm_output_ = true;
    }

    // 2. Read Hyperparameters using key prefix
    
    kv_idx = gguf_find_key(ctx_gguf, (kp + "stft_n_fft").c_str());
    if (kv_idx >= 0) n_fft_ = (int)gguf_get_val_u32(ctx_gguf, kv_idx);
    
    kv_idx = gguf_find_key(ctx_gguf, (kp + "stft_hop_length").c_str());
    if (kv_idx >= 0) hop_length_ = (int)gguf_get_val_u32(ctx_gguf, kv_idx);
    
    kv_idx = gguf_find_key(ctx_gguf, (kp + "stft_win_length").c_str());
    if (kv_idx >= 0) win_length_ = (int)gguf_get_val_u32(ctx_gguf, kv_idx);

    kv_idx = gguf_find_key(ctx_gguf, (kp + "dim").c_str());
    if (kv_idx >= 0) dim_ = (int)gguf_get_val_u32(ctx_gguf, kv_idx);

    kv_idx = gguf_find_key(ctx_gguf, (kp + "num_bands").c_str());
    if (kv_idx >= 0) num_bands_ = (int)gguf_get_val_u32(ctx_gguf, kv_idx);
    
    kv_idx = gguf_find_key(ctx_gguf, (kp + "depth").c_str());
    if (kv_idx >= 0) depth_ = (int)gguf_get_val_u32(ctx_gguf, kv_idx);

    // New Parameters
    kv_idx = gguf_find_key(ctx_gguf, (kp + "num_stems").c_str());
    if (kv_idx >= 0) num_stems_ = (int)gguf_get_val_u32(ctx_gguf, kv_idx);
    
    kv_idx = gguf_find_key(ctx_gguf, (kp + "skip_connection").c_str());
    if (kv_idx >= 0) skip_connection_ = gguf_get_val_bool(ctx_gguf, kv_idx);

    kv_idx = gguf_find_key(ctx_gguf, (kp + "stft_normalized").c_str());
    if (kv_idx >= 0) stft_normalized_ = gguf_get_val_bool(ctx_gguf, kv_idx);

    kv_idx = gguf_find_key(ctx_gguf, (kp + "zero_dc").c_str());
    if (kv_idx >= 0) zero_dc_ = gguf_get_val_bool(ctx_gguf, kv_idx);

    kv_idx = gguf_find_key(ctx_gguf, (kp + "mask_estimator_depth").c_str());
    if (kv_idx >= 0) mask_estimator_depth_ = (int)gguf_get_val_u32(ctx_gguf, kv_idx);

    kv_idx = gguf_find_key(ctx_gguf, (kp + "mlp_expansion_factor").c_str());
    if (kv_idx >= 0) mlp_expansion_factor_ = (int)gguf_get_val_u32(ctx_gguf, kv_idx);

    kv_idx = gguf_find_key(ctx_gguf, (kp + "sample_rate").c_str());
    if (kv_idx >= 0) sample_rate_ = (int)gguf_get_val_u32(ctx_gguf, kv_idx);
    
    // Inference defaults (optional, fallback to hardcoded values)
    kv_idx = gguf_find_key(ctx_gguf, (kp + "default_chunk_size").c_str());
    if (kv_idx >= 0) default_chunk_size_ = (int)gguf_get_val_u32(ctx_gguf, kv_idx);
    
    kv_idx = gguf_find_key(ctx_gguf, (kp + "default_num_overlap").c_str());
    if (kv_idx >= 0) default_num_overlap_ = (int)gguf_get_val_u32(ctx_gguf, kv_idx);
    
    kv_idx = gguf_find_key(ctx_gguf, (kp + "linear_transformer_depth").c_str());
    if (kv_idx >= 0) {
        int lin_depth = (int)gguf_get_val_u32(ctx_gguf, kv_idx);
        if (lin_depth > 0) {
            std::cerr << "\n[WARNING] Model uses Linear Attention (depth=" << lin_depth 
                      << "). This is NOT supported yet. Results will be incorrect.\n" << std::endl;
        }
    }

    std::cout << "Model Config: n_fft=" << n_fft_ << ", hop_length=" << hop_length_ 
              << ", num_bands=" << num_bands_ << ", dim=" << dim_ << ", depth=" << depth_ 
              << ", num_stems=" << num_stems_ << ", skip_conn=" << skip_connection_ << std::endl;
    std::cout << "Inference Defaults: chunk_size=" << default_chunk_size_ 
              << ", num_overlap=" << default_num_overlap_ << std::endl;

    // 2. Allocate backend buffer for ALL tensors
    buffer_weights_ = ggml_backend_alloc_ctx_tensors_from_buft(
        ctx_weights_, 
        ggml_backend_get_default_buffer_type(backend_)
    );
    if (!buffer_weights_) {
        throw std::runtime_error("Failed to allocate weight buffer");
    }

    // 3. Read data from file and upload to backend
    FILE* file = fopen(path.c_str(), "rb");
    if (!file) throw std::runtime_error("Cannot open file");
    
    size_t data_offset = gguf_get_data_offset(ctx_gguf);
    
    struct ggml_tensor* t = ggml_get_first_tensor(ctx_weights_);
    std::vector<uint8_t> read_buf;
    
    while (t) {
        int tid = gguf_find_tensor(ctx_gguf, t->name);
        if (tid >= 0) {
            size_t offset = data_offset + gguf_get_tensor_offset(ctx_gguf, tid);
            size_t size = ggml_nbytes(t);
            
            if (read_buf.size() < size) read_buf.resize(size);
            
            if (fseek(file, (long)offset, SEEK_SET) != 0 || fread(read_buf.data(), 1, size, file) != size) {
                fclose(file);
                gguf_free(ctx_gguf);
                throw std::runtime_error("Truncated GGUF file: cannot read tensor " + std::string(t->name));
            }
            
            // Upload to backend
            ggml_backend_tensor_set(t, read_buf.data(), 0, size);
            
            // Cache important buffers
            if (std::string(t->name) == "buffer_freq_indices") {
                freq_indices_.resize(ggml_nelements(t));
                if (t->type == GGML_TYPE_I32) {
                    memcpy(freq_indices_.data(), read_buf.data(), size);
                }
                std::cout << "  Loaded freq_indices: " << freq_indices_.size() << " indices" << std::endl;
            }
            if (std::string(t->name) == "buffer_num_bands_per_freq") {
                num_bands_per_freq_.resize(ggml_nelements(t));
                if (t->type == GGML_TYPE_I32) {
                    memcpy(num_bands_per_freq_.data(), read_buf.data(), size);
                }
            }
            if (std::string(t->name) == "buffer_num_freqs_per_band") {
                num_freqs_per_band_.resize(ggml_nelements(t));
                if (t->type == GGML_TYPE_I32) {
                    memcpy(num_freqs_per_band_.data(), read_buf.data(), size);
                }
            }
        }
        
        t = ggml_get_next_tensor(ctx_weights_, t);
    }
    
    fclose(file);
    
    int n_tensors = gguf_get_n_tensors(ctx_gguf);
    std::cout << "Loaded " << n_tensors << " tensors" << std::endl;
    
    // Dynamic MLP detection
    // Try to find mask_est.0.freq.0.mlp.{N}.weight
    mlp_num_layers_ = 0;
    const int MAX_MLP_LAYERS = 20;
    for (int idx = 0; idx <= MAX_MLP_LAYERS; idx += 2) {  // Check indices 0, 2, 4... up to MAX
        std::string probe = "mask_est.0.freq.0.mlp." + std::to_string(idx) + ".weight";
        if (GetWeight(probe) != nullptr) {
            mlp_num_layers_++;
        } else {
            break;
        }
    }
    std::cout << "Detected MLP layers: " << mlp_num_layers_ << std::endl;

    gguf_free(ctx_gguf);
}

ggml_tensor* BSRoformer::GetWeight(const std::string& name) const {
    return ggml_get_tensor(ctx_weights_, name.c_str());
}

std::vector<int> BSRoformer::GetDimInputs() const {
    std::vector<int> dim_inputs(num_bands_);
    for (int i = 0; i < num_bands_; ++i) {
        int num_freqs = num_freqs_per_band_[i];
        dim_inputs[i] = num_freqs * 4;  // stereo=2, complex=2
    }
    return dim_inputs;
}

int BSRoformer::GetTotalDimInput() const {
    if (architecture_ == "bs") {
        // BS: All frequencies * stereo * complex
        int n_freq = n_fft_ / 2 + 1;
        return n_freq * 2 * 2;  // freq * stereo * complex
    }

    int total = 0;
    for (int i = 0; i < num_bands_; ++i) {
        total += num_freqs_per_band_[i] * 4;
    }
    return total;
}

// ========== Graph Building Functions ==========

// Activations: vectorized custom ops on the CPU backend (activations.h), regular ggml ops on other backends.
ggml_tensor* BSRoformer::Tanh(ggml_context* ctx, ggml_tensor* x) const {
    ggml_tensor* y = cpu_backend_ ? bsr::TanhInplace(ctx, x) : nullptr;
    return y ? y : ggml_tanh(ctx, x);
}

ggml_tensor* BSRoformer::GeluErf(ggml_context* ctx, ggml_tensor* x) const {
    ggml_tensor* y = cpu_backend_ ? bsr::GeluErfInplace(ctx, x) : nullptr;
    return y ? y : ggml_gelu_erf(ctx, x);
}

// Row tiling. The time transformer is independent from one band to the next, and the frequency transformer from one
// frame to the next. Each one therefore runs on tiles of about tile_rows_ rows (like the ubatch of llama.cpp), and all
// tiles reuse the same region of the compute buffer instead of holding activations for every row at once. The residual
// stream [D, F, T] is a single tensor that each tile overwrites in place (ggml_cpy into a view: a tile only reads and
// writes its own bands or frames). Nodes run in the order they are expanded into the graph, which is construction order.
// Band split and mask estimator outputs are written the same way, into one output tensor instead of a ggml_concat tree.
// Per-row arithmetic is unchanged, so the output does not depend on the tile size (checked by test_tiling).
namespace {
// Tile size in sequences of `unit_rows` rows each (bands of T frames, frames of F bands): at least 1, at most `count`.
int TileCount(int tile_rows, int unit_rows, int count) {
    if (tile_rows <= 0) return count;
    return std::max(1, std::min(count, tile_rows / std::max(1, unit_rows)));
}
}

ggml_tensor* BSRoformer::BuildBandSplitGraph(
    ggml_context* ctx,
    ggml_tensor* input,
    ggml_cgraph* gf,
    int n_frames,
    int batch
) {
    // Input: [total_dim_input, n_frames, batch]
    // Output: [dim, num_bands, n_frames, batch]
    std::vector<int> dim_inputs = GetDimInputs();

    ggml_tensor* out = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, dim_, num_bands_, n_frames, batch);
    SetTensorName(out, "band_split.out");

    size_t offset_elements = 0;
    for (int i = 0; i < num_bands_; ++i) {
        int dim_in = dim_inputs[i];

        ggml_tensor* band_input = ggml_view_3d(ctx, input,
                                               dim_in, n_frames, batch,
                                               input->nb[1], input->nb[2],
                                               offset_elements * sizeof(float));

        std::string gamma_name = "band_split." + std::to_string(i) + ".norm.weight";
        ggml_tensor* gamma = GetWeight(gamma_name);
        if (!gamma) {
            std::cerr << "Missing weight: " << gamma_name << std::endl;
            return nullptr;
        }

        ggml_tensor* normed = ggml_rms_norm(ctx, band_input, 1e-12f);
        normed = ggml_mul(ctx, normed, gamma);

        std::string w_name = "band_split." + std::to_string(i) + ".linear.weight";
        std::string b_name = "band_split." + std::to_string(i) + ".linear.bias";
        ggml_tensor* weight = GetWeight(w_name);
        ggml_tensor* bias = GetWeight(b_name);
        if (!weight || !bias) {
            std::cerr << "Missing weight: " << w_name << " or " << b_name << std::endl;
            return nullptr;
        }

        ggml_tensor* projected = ggml_mul_mat(ctx, weight, normed);
        projected = ggml_add(ctx, projected, bias);  // [dim, n_frames, batch]

        ggml_tensor* dst = ggml_view_3d(ctx, out, dim_, n_frames, batch, out->nb[2], out->nb[3], i * out->nb[1]);
        ggml_build_forward_expand(gf, ggml_cpy(ctx, projected, dst));

        offset_elements += dim_in;
    }

    return out;
}

ggml_tensor* BSRoformer::BuildTransformersGraph(
    ggml_context* ctx,
    ggml_tensor* input,
    ggml_cgraph* gf,
    ggml_tensor* pos_time_exp,
    ggml_tensor* pos_freq_exp,
    int n_frames,
    int batch
) {
    // Input: [D, F, T, B], overwritten in place layer after layer (see "Row tiling" above). B must be 1.
    const int D = dim_;
    const int F = num_bands_;
    const int T = n_frames;
    const int B = batch;
    const int HEADS = heads_;
    const int DIM_HEAD = dim_head_;
    const int DIM_INNER = HEADS * DIM_HEAD;
    const float scale = 1.0f / sqrtf(static_cast<float>(DIM_HEAD));
    if (B != 1) { std::cerr << "BuildTransformersGraph: batch must be 1, got " << B << "\n"; return nullptr; }

    ggml_tensor* x = input;  // allocated tensor (band split output), never a view

    // One attention + feed-forward block over `nseq` sequences of `seq` rows: xin is [D, seq, nseq] with contiguous rows.
    // `pos`: RoPE positions (i % seq), at least seq * nseq entries. Returns [D, seq, nseq].
    auto block = [&](ggml_tensor* xin, int seq, int nseq, ggml_tensor* pos, const std::string& attn_prefix,
                     const std::string& ff_prefix, const std::string& norm_name, const std::string& tag) -> ggml_tensor* {
        ggml_tensor* attn_norm_w = GetWeight(attn_prefix + "_norm.weight");
        ggml_tensor* qkv_w = GetWeight(attn_prefix + "_qkv.weight");
        ggml_tensor* gate_w = GetWeight(attn_prefix + "_gate.weight");
        ggml_tensor* gate_b = GetWeight(attn_prefix + "_gate.bias");
        ggml_tensor* attn_out_w = GetWeight(attn_prefix + "_out.weight");
        ggml_tensor* ff_norm_w = GetWeight(ff_prefix + "_norm.weight");
        ggml_tensor* ff_in_w = GetWeight(ff_prefix + "_in.weight");
        ggml_tensor* ff_in_b = GetWeight(ff_prefix + "_in.bias");
        ggml_tensor* ff_out_w = GetWeight(ff_prefix + "_out.weight");
        ggml_tensor* ff_out_b = GetWeight(ff_prefix + "_out.bias");
        if (!attn_norm_w || !qkv_w || !gate_w || !gate_b || !attn_out_w || !ff_norm_w || !ff_in_w || !ff_in_b || !ff_out_w || !ff_out_b) {
            std::cerr << "Missing weights for " << attn_prefix << " / " << ff_prefix << "\n";
            return nullptr;
        }

        ggml_tensor* x_norm = ggml_rms_norm(ctx, xin, 1e-12f);
        x_norm = ggml_mul(ctx, x_norm, attn_norm_w);

        ggml_tensor* V = nullptr;
        ggml_tensor* qk_source = nullptr;
        const size_t k_offset = static_cast<size_t>(DIM_INNER) * sizeof(float);
        if (CanSplitQkvWeight(qkv_w, DIM_INNER)) {
            ggml_tensor* qk_w = ggml_view_2d(ctx, qkv_w, qkv_w->ne[0], 2 * DIM_INNER, qkv_w->nb[1], 0);
            ggml_tensor* v_w = ggml_view_2d(ctx, qkv_w, qkv_w->ne[0], DIM_INNER, qkv_w->nb[1],
                                            static_cast<size_t>(2 * DIM_INNER) * qkv_w->nb[1]);
            ggml_tensor* qk_out = ggml_mul_mat(ctx, qk_w, x_norm);
            ggml_tensor* v_out = ggml_mul_mat(ctx, v_w, x_norm);
            qk_source = qk_out;
            SetTensorName(qk_out, tag + ".qk.mm");
            SetTensorName(v_out, tag + ".v.mm");
            V = ggml_view_4d(ctx, v_out, DIM_HEAD, seq, HEADS, nseq,
                             v_out->nb[1], DIM_HEAD * sizeof(float), v_out->nb[2], 0);
        } else {
            LogSplitQkvFallbackOnce(attn_prefix.c_str(), qkv_w, DIM_INNER);
            ggml_tensor* qkv_out = ggml_mul_mat(ctx, qkv_w, x_norm);
            qk_source = qkv_out;
            SetTensorName(qkv_out, tag + ".qkv.mm");
            ggml_tensor* V_view = ggml_view_4d(ctx, qkv_out, DIM_HEAD, seq, HEADS, nseq,
                                               qkv_out->nb[1], DIM_HEAD * sizeof(float), qkv_out->nb[2],
                                               2 * DIM_INNER * sizeof(float));
            V = ggml_cont(ctx, V_view);
        }
        SetTensorName(V, tag + ".v.fa");

        const int rows = seq * nseq;
        ggml_tensor* pos_view = ggml_view_1d(ctx, pos, rows, 0);
        ggml_tensor* Q_flat = ggml_view_4d(ctx, qk_source, DIM_HEAD, HEADS, rows, 1,
                                           DIM_HEAD * sizeof(float), qk_source->nb[1],
                                           static_cast<size_t>(rows) * qk_source->nb[1], 0);
        ggml_tensor* K_flat = ggml_view_4d(ctx, qk_source, DIM_HEAD, HEADS, rows, 1,
                                           DIM_HEAD * sizeof(float), qk_source->nb[1],
                                           static_cast<size_t>(rows) * qk_source->nb[1], k_offset);
        ggml_tensor* Q_rope_flat = ApplyRopeExtNormalInplace(ctx, Q_flat, pos_view, DIM_HEAD);
        ggml_tensor* K_rope_flat = ApplyRopeExtNormalInplace(ctx, K_flat, pos_view, DIM_HEAD);
        ggml_tensor* Q_rope = ggml_permute(ctx, RestoreDirectRopeFlat(ctx, Q_rope_flat, DIM_HEAD, HEADS, seq, nseq), 0, 2, 1, 3);
        ggml_tensor* K_rope = ggml_permute(ctx, RestoreDirectRopeFlat(ctx, K_rope_flat, DIM_HEAD, HEADS, seq, nseq), 0, 2, 1, 3);
        SetTensorName(Q_rope, tag + ".q.fa");
        SetTensorName(K_rope, tag + ".k.fa");

        // [DIM_HEAD, seq, HEADS, nseq] → [DIM_HEAD, HEADS, seq, nseq]
        ggml_tensor* attn_out = ggml_flash_attn_ext(ctx, Q_rope, K_rope, V, nullptr, scale, 0.0f, 0.0f);
        SetTensorName(attn_out, tag + ".fa.out");

        ggml_tensor* gates = ggml_mul_mat(ctx, gate_w, x_norm);
        gates = ggml_add(ctx, gates, gate_b);
        gates = ggml_sigmoid(ctx, gates);
        ggml_tensor* gates_bcast = ggml_view_4d(ctx, gates, 1, HEADS, seq, nseq,
                                                gates->nb[0], gates->nb[1], gates->nb[2], 0);
        ggml_tensor* gated_out = ggml_mul(ctx, attn_out, gates_bcast);
        ggml_tensor* out_flat = ggml_reshape_3d(ctx, gated_out, DIM_INNER, seq, nseq);

        ggml_tensor* attn_block_out = ggml_mul_mat(ctx, attn_out_w, out_flat);
        ggml_tensor* x_resid1 = ggml_add(ctx, xin, attn_block_out);

        ggml_tensor* x_resid1_norm = ggml_rms_norm(ctx, x_resid1, 1e-12f);
        x_resid1_norm = ggml_mul(ctx, x_resid1_norm, ff_norm_w);
        ggml_tensor* ff = ggml_mul_mat(ctx, ff_in_w, x_resid1_norm);
        ff = ggml_add(ctx, ff, ff_in_b);
        ff = GeluErf(ctx, ff);
        ff = ggml_mul_mat(ctx, ff_out_w, ff);
        ff = ggml_add(ctx, ff, ff_out_b);
        ggml_tensor* out = ggml_add(ctx, x_resid1, ff);

        if (transformer_norm_output_) {
            ggml_tensor* norm_w = GetWeight(norm_name);
            if (!norm_w) { std::cerr << "Missing: " << norm_name << "\n"; return nullptr; }
            out = ggml_rms_norm(ctx, out, 1e-12f);
            out = ggml_mul(ctx, out, norm_w);
        }
        return out;
    };

    std::vector<ggml_tensor*> skip_outputs;
    const int bands_per_tile = TileCount(tile_rows_, T, F);
    const int frames_per_tile = TileCount(tile_rows_, F, T);

    for (int layer = 0; layer < depth_; ++layer) {
        const std::string l = std::to_string(layer);
        if (skip_connection_) {
            for (ggml_tensor* s : skip_outputs) {
                ggml_build_forward_expand(gf, ggml_add_inplace(ctx, x, s));
            }
        }

        // ========== TIME TRANSFORMER: one sequence of T frames per band, tiled over bands ==========
        for (int b0 = 0; b0 < F; b0 += bands_per_tile) {
            const int nb = std::min(bands_per_tile, F - b0);
            // bands [b0, b0 + nb) seen as [D, T, nb]
            ggml_tensor* src = ggml_view_3d(ctx, x, D, T, nb, x->nb[2], x->nb[1], b0 * x->nb[1]);
            ggml_tensor* xin = ggml_cont(ctx, src);
            ggml_tensor* out = block(xin, T, nb, pos_time_exp, "blk." + l + ".time_attn", "blk." + l + ".time_ff",
                                     "blk." + l + ".time_norm.weight", "t" + l);
            if (!out) return nullptr;
            ggml_tensor* dst = ggml_view_3d(ctx, x, D, T, nb, x->nb[2], x->nb[1], b0 * x->nb[1]);
            ggml_build_forward_expand(gf, ggml_cpy(ctx, out, dst));
        }

        // ========== FREQ TRANSFORMER: one sequence of F bands per frame, tiled over frames ==========
        for (int t0 = 0; t0 < T; t0 += frames_per_tile) {
            const int nt = std::min(frames_per_tile, T - t0);
            ggml_tensor* xin = ggml_view_3d(ctx, x, D, F, nt, x->nb[1], x->nb[2], t0 * x->nb[2]);
            ggml_tensor* out = block(xin, F, nt, pos_freq_exp, "blk." + l + ".freq_attn", "blk." + l + ".freq_ff",
                                     "blk." + l + ".freq_norm.weight", "f" + l);
            if (!out) return nullptr;
            ggml_tensor* dst = ggml_view_3d(ctx, x, D, F, nt, x->nb[1], x->nb[2], t0 * x->nb[2]);
            ggml_build_forward_expand(gf, ggml_cpy(ctx, out, dst));
        }

        if (skip_connection_) {
            ggml_tensor* s = ggml_cont(ctx, x);
            ggml_build_forward_expand(gf, s);
            skip_outputs.push_back(s);
        }
    }

    // Global Final Norm (BS Roformer only)
    if (has_final_norm_) {
        ggml_tensor* final_norm_w = GetWeight("final_norm.weight");
        if (!final_norm_w) { std::cerr << "Missing: final_norm.weight\n"; return nullptr; }
        ggml_tensor* normed = ggml_mul(ctx, ggml_rms_norm(ctx, x, 1e-12f), final_norm_w);
        x = ggml_cont(ctx, normed);
        ggml_build_forward_expand(gf, x);
    }

    return x;
}

ggml_tensor* BSRoformer::BuildMaskEstimatorGraph(
    ggml_context* ctx,
    ggml_tensor* input,
    ggml_cgraph* gf,
    int n_frames,
    int batch
) {
    // Input shape: [dim, num_bands, n_frames, batch]
    // Output: [total_out_dim, num_stems, n_frames, batch]
    const int DIM = dim_;
    const int NUM_BANDS = num_bands_;
    const int NUM_STEMS = num_stems_;

    std::vector<int> band_out_dims(NUM_BANDS);
    int total_out_dim = 0;
    int last_mlp_idx = (mlp_num_layers_ - 1) * 2;
    for (int b = 0; b < NUM_BANDS; ++b) {
        std::string w_last_name = "mask_est.0.freq." + std::to_string(b) + ".mlp." + std::to_string(last_mlp_idx) + ".weight";
        ggml_tensor* w_last = GetWeight(w_last_name);
        if (!w_last) {
            std::cerr << "Missing weight for dim check: " << w_last_name << std::endl;
            return nullptr;
        }
        band_out_dims[b] = static_cast<int>(w_last->ne[1]) / 2;  // GLU halves the dimension
        total_out_dim += band_out_dims[b];
    }

    ggml_tensor* x = input;  // [D, F, T, B]
    // Full-size output created by a node rather than a leaf: ggml-alloc keeps leaves allocated for the whole graph, while
    // a node only takes compute buffer space from here on. Each band is then copied into it.
    ggml_tensor* mask_output = ggml_repeat_4d(ctx, ggml_view_1d(ctx, x, 1, 0), total_out_dim, NUM_STEMS, n_frames, batch);
    SetTensorName(mask_output, "mask.out");
    ggml_set_output(mask_output);
    ggml_build_forward_expand(gf, mask_output);

    for (int s = 0; s < NUM_STEMS; ++s) {
        size_t out_off = 0;
        for (int b = 0; b < NUM_BANDS; ++b) {
            ggml_tensor* band_in = ggml_view_3d(ctx, x, DIM, n_frames, batch, x->nb[2], x->nb[3], b * x->nb[1]);
            std::string prefix = "mask_est." + std::to_string(s) + ".freq." + std::to_string(b) + ".mlp.";
            ggml_tensor* mlp_current = band_in;
            for (int layer_idx = 0; layer_idx < mlp_num_layers_; ++layer_idx) {
                int seq_idx = layer_idx * 2;
                ggml_tensor* w = GetWeight(prefix + std::to_string(seq_idx) + ".weight");
                ggml_tensor* bias = GetWeight(prefix + std::to_string(seq_idx) + ".bias");
                if (!w || !bias) {
                    std::cerr << "Missing mask weights s=" << s << " b=" << b << " l=" << seq_idx << "\n";
                    return nullptr;
                }
                mlp_current = ggml_mul_mat(ctx, w, mlp_current);
                mlp_current = ggml_add(ctx, mlp_current, bias);
                if (layer_idx < mlp_num_layers_ - 1) {
                    mlp_current = Tanh(ctx, mlp_current);
                }
            }

            int dim_out = band_out_dims[b];
            ggml_tensor* glu_a = ggml_view_3d(ctx, mlp_current, dim_out, n_frames, batch,
                                              mlp_current->nb[1], mlp_current->nb[2], 0);
            ggml_tensor* glu_b = ggml_view_3d(ctx, mlp_current, dim_out, n_frames, batch,
                                              mlp_current->nb[1], mlp_current->nb[2], dim_out * sizeof(float));
            glu_b = ggml_cont(ctx, glu_b);
            ggml_tensor* band_out = ggml_mul(ctx, glu_a, ggml_sigmoid(ctx, glu_b));  // [dim_out, T, B]

            ggml_tensor* dst = ggml_view_3d(ctx, mask_output, dim_out, n_frames, batch,
                                            mask_output->nb[2], mask_output->nb[3],
                                            s * mask_output->nb[1] + out_off * sizeof(float));
            ggml_build_forward_expand(gf, ggml_cpy(ctx, band_out, dst));
            out_off += dim_out;
        }
    }

    ggml_build_forward_expand(gf, mask_output);
    return mask_output;
}
