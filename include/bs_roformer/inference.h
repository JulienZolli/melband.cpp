#pragma once

#include <vector>
#include <string>
#include <memory>
#include <functional>
#include <unordered_map>
#include <cstddef>
#include <cstdint>
// Forward declaration
class BSRoformer;

struct ggml_context;
struct ggml_cgraph;
struct ggml_gallocr;
struct ggml_tensor;

// Runtime options, independent of the model file.
struct InferenceOptions {
    // CPU backend threads; 0 = all hardware threads.
    int n_threads = 0;
    // Use the CPU backend even when a GPU backend is available (same as BSR_FORCE_CPU=1).
    bool force_cpu = false;
    // Rows per transformer tile. Smaller tiles use less memory and give the same output; 0 disables tiling.
    // 8192 keeps the compute buffer of an 11 s window under 200 MiB; below 4096 rows the CPU runs slower.
    int tile_rows = 8192;
};

// How Inference::Separate cuts a track into model passes (see plan.h).
struct SeparateOptions {
    // Samples per pass; 0 = the model's inference window (1100 STFT hops: 485100 samples, 11 s for Kim's model).
    long window = 0;
    // Passes covering each sample; consecutive passes are blended with a Hamming window.
    int overlap = 2;
    // Tracks up to this many samples run as a single pass with no seam; -1 = window. Going past the window feeds the
    // model more frames than it was tuned for and costs accuracy.
    long single_pass_max = -1;
    // Scale peaks above 0.9 down to 0.9 before and after separation, like audio-separator.
    bool normalize = true;
};

class Inference {
public:
    using CancelCallback = std::function<bool()>;

    explicit Inference(const std::string& model_path, const InferenceOptions& options = {});
    ~Inference();

    // Process a full audio track (interleaved stereo float32)
    // Uses overlap-add chunking to handle long files
    // Process a full audio track (interleaved stereo float32)
    // Returns a vector of stems, where each stem is an interleaved stereo float vector
    std::vector<std::vector<float>> Process(const std::vector<float>& input_audio, 
                               int chunk_size = 352800, 
                               int num_overlap = 2,
                               std::function<void(float)> progress_callback = nullptr,
                               CancelCallback cancel_callback = nullptr);

    // Separate a track (interleaved stereo float32 at GetSampleRate()) the way audio-separator and ZFTurbo's inference
    // do: passes of the model's inference window, half-overlapping, blended with a Hamming window, the last one aligned
    // on the end. Unlike Process(), there is no reflected border: a 20 s track takes 3 passes instead of 7.
    // Returns one interleaved stereo vector per stem, same length as the input.
    std::vector<std::vector<float>> Separate(const std::vector<float>& input_audio,
                                             const SeparateOptions& options = {},
                                             std::function<void(float)> progress_callback = nullptr,
                                             CancelCallback cancel_callback = nullptr);

    // Passes Separate() would run for a track of n_frames stereo frames.
    size_t CountPasses(long n_frames, const SeparateOptions& options = {}) const;

    // Low-level chunk processing (public for testing)
    std::vector<std::vector<float>> ProcessChunk(const std::vector<float>& chunk_audio);

    // Get model's recommended inference defaults
    int GetDefaultChunkSize() const;
    int GetDefaultNumOverlap() const;
    int GetSampleRate() const;
    int GetNumStems() const;

    // Static helper for Overlap-Add logic (matches Python exactly)
    // model_func: input [samples], output [stems][samples] (interleaved stereo)
    using ModelCallback = std::function<std::vector<std::vector<float>>(const std::vector<float>&)>;
    static std::vector<std::vector<float>> ProcessOverlapAdd(const std::vector<float>& input_audio, 
                                                int chunk_size, 
                                                int num_overlap,
                                                ModelCallback model_func,
                                                std::function<void(float)> progress_callback = nullptr,
                                                CancelCallback cancel_callback = nullptr);

private:
    // Pipelined Overlap-Add
    std::vector<std::vector<float>> ProcessOverlapAddPipelined(const std::vector<float>& input_audio, 
                                                  int chunk_size, 
                                                  int num_overlap,
                                                  std::function<void(float)> progress_callback,
                                                  CancelCallback cancel_callback);

private:
    std::unique_ptr<BSRoformer> model_;
    struct CpuScratch;

    struct GraphState {
        int n_frames = -1;
        ggml_context* ctx = nullptr;
        ggml_cgraph* gf = nullptr;
        ggml_gallocr* allocr = nullptr;
        ggml_tensor* input_tensor = nullptr;
        ggml_tensor* pos_time = nullptr;
        ggml_tensor* pos_freq = nullptr;
        ggml_tensor* mask_out_tensor = nullptr;
        std::vector<int32_t> pos_time_data;
        std::vector<int32_t> pos_freq_data;
        size_t compute_buffer_size = 0;
        int graph_nodes = 0;
    };

    std::unordered_map<int, std::unique_ptr<GraphState>> graph_cache_;

    // Pipelined State Data
    struct ChunkState {
        int id = -1;
        std::vector<float> input_audio;       // Original chunk audio
        std::vector<float> stft_flattened;    // [Prepared Input for GPU]
        std::vector<std::vector<float>> stft_outputs; // Kept for reconstruction
        int n_frames = 0;
        
        std::vector<float> mask_output;       // Output from GPU
        std::vector<std::vector<float>> final_audio;       // Result after ISTFT [stems][samples]
    };

    // Helper to ensure graph is built for specific n_frames
    GraphState* EnsureGraph(int n_frames);
    void ReleaseGraphState(GraphState& graph);
    void ClearGraphCache();

    void ComputeSTFT(const std::vector<float>& input_audio,
                     std::vector<std::vector<float>>& stft_outputs,
                     int& n_frames,
                     CpuScratch& scratch);
                     
    void PrepareModelInput(const std::vector<std::vector<float>>& stft_outputs,
                           int n_frames,
                           std::vector<float>& model_input_rearranged);

    void PostProcessAndISTFT(const std::vector<float>& mask_output,
                             const std::vector<std::vector<float>>& stft_outputs,
                             int n_frames,
                             std::vector<std::vector<float>>& output_audio,
                             CpuScratch& scratch);

    // Pipeline Steps
    std::shared_ptr<ChunkState> PreProcessChunk(const std::vector<float>& chunk_audio, int id, CpuScratch& scratch);
    void RunInference(std::shared_ptr<ChunkState> state);
    void PostProcessChunk(std::shared_ptr<ChunkState> state, CpuScratch& scratch);
};
