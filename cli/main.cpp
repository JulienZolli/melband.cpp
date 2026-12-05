// Command-line separator: one WAV in, one WAV per stem out.
#include "bs_roformer/audio.h"
#include "bs_roformer/inference.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>

namespace {

void PrintUsage(const char* program) {
    std::cerr <<
        "Usage: " << program << " <model.gguf> <input.wav> <output.wav> [options]\n"
        "\n"
        "Separates the input (44.1 kHz WAV, mono or stereo) into the model's stems. A model with several stems\n"
        "writes <output>_stem_<i>.wav.\n"
        "\n"
        "Performance:\n"
        "  -t, --threads <N>          CPU threads (default: all hardware threads)\n"
        "      --tile-rows <N>        rows per transformer tile; smaller uses less memory, same output.\n"
        "                             0 disables tiling (default: 8192)\n"
        "      --cpu                  use the CPU backend even if a GPU backend is available\n"
        "\n"
        "Passes (default: audio-separator style):\n"
        "      --window <N>           samples per model pass (default: the model's inference window,\n"
        "                             485100 samples = 11 s)\n"
        "      --overlap <N>          passes covering each sample, blended with a Hamming window (default: 2)\n"
        "      --single-pass-max <N>  run tracks up to N samples as one pass with no seam (default: the window)\n"
        "      --no-normalize         do not scale peaks above 0.9 down to 0.9 before and after\n"
        "      --legacy-chunking      upstream BSRoformer.cpp chunking instead (reflected border, fade-in/out\n"
        "                             windows, no normalization); uses --chunk-size and --overlap, both\n"
        "                             defaulting to the model's\n"
        "      --chunk-size <N>       samples per chunk with --legacy-chunking\n"
        "\n"
        "Output:\n"
        "      --format <s16|f32>     sample format of the output WAV (default: s16)\n"
        "      --json                 print a JSON line with timings as the last line on stdout\n"
        "  -h, --help                 show this help\n";
}

long ParseLong(const std::string& flag, const char* value, long min) {
    char* end = nullptr;
    const long v = std::strtol(value, &end, 10);
    if (!*value || *end || v < min)
        throw std::invalid_argument(flag + " expects an integer >= " + std::to_string(min) + ", got '" + value + "'");
    return v;
}

double MsSince(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
}

std::string StemPath(const std::string& output, int stem, int num_stems) {
    if (num_stems <= 1) return output;
    // the suffix goes before the extension of the file name, not before a dot in a directory name
    const size_t slash = output.find_last_of("/\\");
    const size_t dot = output.find_last_of('.');
    const std::string suffix = "_stem_" + std::to_string(stem);
    if (dot == std::string::npos || (slash != std::string::npos && dot < slash)) return output + suffix;
    return output.substr(0, dot) + suffix + output.substr(dot);
}

}  // namespace

int main(int argc, char* argv[]) {
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--help" || arg == "-h") {
            PrintUsage(argv[0]);
            return 0;
        }
    }
    if (argc < 4) {
        PrintUsage(argv[0]);
        return 2;
    }
    const std::string model_path = argv[1], input_path = argv[2], output_path = argv[3];

    InferenceOptions engine_opts;
    SeparateOptions sep_opts;
    bool legacy = false, json = false, overlap_set = false, passes_set = false;
    long chunk_size = -1;
    SampleFormat format = SampleFormat::S16;

    try {
        for (int i = 4; i < argc; ++i) {
            const std::string arg = argv[i];
            const bool has_value = i + 1 < argc;
            auto value = [&]() -> const char* {
                if (!has_value) throw std::invalid_argument(arg + " expects a value");
                return argv[++i];
            };
            if (arg == "-t" || arg == "--threads") engine_opts.n_threads = static_cast<int>(ParseLong(arg, value(), 0));
            else if (arg == "--tile-rows") engine_opts.tile_rows = static_cast<int>(ParseLong(arg, value(), 0));
            else if (arg == "--cpu") engine_opts.force_cpu = true;
            else if (arg == "--window") { sep_opts.window = ParseLong(arg, value(), 1); passes_set = true; }
            else if (arg == "--overlap") { sep_opts.overlap = static_cast<int>(ParseLong(arg, value(), 1)); overlap_set = true; }
            else if (arg == "--single-pass-max") { sep_opts.single_pass_max = ParseLong(arg, value(), 0); passes_set = true; }
            else if (arg == "--no-normalize") sep_opts.normalize = false;
            else if (arg == "--legacy-chunking") legacy = true;
            else if (arg == "--chunk-size") chunk_size = ParseLong(arg, value(), 1);
            else if (arg == "--json") json = true;
            else if (arg == "--format") {
                const std::string f = value();
                if (f == "s16") format = SampleFormat::S16;
                else if (f == "f32") format = SampleFormat::F32;
                else throw std::invalid_argument("--format expects s16 or f32, got '" + f + "'");
            } else {
                throw std::invalid_argument("unknown option: " + arg);
            }
        }
        if (chunk_size > 0 && !legacy) throw std::invalid_argument("--chunk-size only applies with --legacy-chunking");
        if (passes_set && legacy) throw std::invalid_argument("--window and --single-pass-max do not apply with --legacy-chunking");
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n\n";
        PrintUsage(argv[0]);
        return 2;
    }

    try {
        const auto t0 = std::chrono::steady_clock::now();
        AudioBuffer audio = AudioFile::Load(input_path);
        Inference engine(model_path, engine_opts);
        const int sr = engine.GetSampleRate();
        if (static_cast<int>(audio.sampleRate) != sr)
            throw std::runtime_error("input is " + std::to_string(audio.sampleRate) + " Hz, the model expects " +
                                     std::to_string(sr) + " Hz");
        if (audio.channels == 1) {
            std::vector<float> stereo(audio.samples * 2);
            for (size_t i = 0; i < audio.samples; ++i) stereo[i * 2] = stereo[i * 2 + 1] = audio.data[i];
            audio.data = std::move(stereo);
            audio.channels = 2;
            audio.samples *= 2;
        } else if (audio.channels != 2) {
            throw std::runtime_error("input has " + std::to_string(audio.channels) + " channels, mono or stereo expected");
        }
        const long frames = static_cast<long>(audio.samples / 2);
        if (frames == 0) throw std::runtime_error("input is empty");
        const double load_ms = MsSince(t0);

        auto progress = [](float p) { std::fprintf(stderr, "\rseparating: %3d%%", static_cast<int>(p * 100.0f)); };
        const auto t1 = std::chrono::steady_clock::now();
        std::vector<std::vector<float>> stems;
        size_t passes = 0;
        if (legacy) {
            const int cs = chunk_size > 0 ? static_cast<int>(chunk_size) : engine.GetDefaultChunkSize();
            const int ov = overlap_set ? sep_opts.overlap : engine.GetDefaultNumOverlap();
            stems = engine.Process(audio.data, cs, ov, progress);
        } else {
            passes = engine.CountPasses(frames, sep_opts);
            stems = engine.Separate(audio.data, sep_opts, progress);
        }
        std::fprintf(stderr, "\n");
        const double sep_ms = MsSince(t1);
        std::vector<float>().swap(audio.data);

        const int num_stems = static_cast<int>(stems.size());
        for (int i = 0; i < num_stems; ++i) {
            AudioBuffer out;
            out.data = std::move(stems[i]);
            out.channels = 2;
            out.sampleRate = sr;
            out.samples = out.data.size();
            AudioFile::Save(StemPath(output_path, i, num_stems), out, format);
        }

        if (json) {
            const int threads = engine_opts.n_threads > 0 ? engine_opts.n_threads
                                                          : static_cast<int>(std::thread::hardware_concurrency());
            std::cout.flush();
            std::printf("{\"load_ms\": %.0f, \"sep_ms\": %.0f, \"frames\": %ld, \"passes\": %zu, \"stems\": %d, "
                        "\"threads\": %d, \"tile_rows\": %d}\n",
                        load_ms, sep_ms, frames, passes, num_stems, threads, engine_opts.tile_rows);
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return 1;
    }
}
