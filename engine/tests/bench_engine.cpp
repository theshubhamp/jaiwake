#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <vector>

#include "jaiwake.h"

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "Usage: %s <model.jaiw> [seconds=60]\n", argv[0]);
        return 1;
    }
    const char* model_path = argv[1];
    const int seconds = (argc >= 3) ? std::atoi(argv[2]) : 60;

    jaiwake_engine_t* eng = jaiwake_create_from_file(model_path);
    if (!eng) {
        std::fprintf(stderr, "Failed to load model: %s\n", model_path);
        return 1;
    }

    // Generate deterministic synthetic 16 kHz audio (seconds * 16000 samples)
    const size_t total_frames = static_cast<size_t>(seconds) * 100u;
    const size_t total_samples = total_frames * JAIWAKE_HOP_SAMPLES;
    std::vector<int16_t> pcm(total_samples);
    for (size_t i = 0; i < total_samples; ++i) {
        const double t = static_cast<double>(i) / 16000.0;
        const double s = 0.25 * std::sin(2.0 * 3.14159265 * 440.0 * t) +
                         0.15 * std::sin(2.0 * 3.14159265 * 1230.0 * t);
        pcm[i] = static_cast<int16_t>(s * 16000.0);
    }

    // Benchmark 1: Full streaming DSP + Stage 1 (disable Stage 2 for clean always-on throughput)
    jaiwake_set_stage2_enabled(eng, 0);
    jaiwake_reset(eng);
    jaiwake_result_t res{};

    auto t0 = std::chrono::steady_clock::now();
    jaiwake_process_pcm16(eng, pcm.data(), pcm.size(), &res);
    auto t1 = std::chrono::steady_clock::now();
    const double s1_dsp_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double audio_ms = static_cast<double>(seconds) * 1000.0;
    const double x_realtime_full = audio_ms / s1_dsp_ms;

    // Benchmark 2: Pure Stage-1 neural step (no DSP)
    std::vector<int8_t> frames(total_frames * JAIWAKE_N_MELS);
    for (size_t i = 0; i < frames.size(); ++i) {
        frames[i] = static_cast<int8_t>((i * 37u) % 200u - 100);
    }
    int32_t acc[4]{};
    float logits[4]{};
    jaiwake_reset(eng);

    auto t2 = std::chrono::steady_clock::now();
    for (size_t f = 0; f < total_frames; ++f) {
        jaiwake_stage1_step_s8(eng, frames.data() + f * JAIWAKE_N_MELS, acc, logits);
    }
    auto t3 = std::chrono::steady_clock::now();
    const double s1_only_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();
    const double us_per_20ms_tick = (s1_only_ms * 1000.0) / static_cast<double>(total_frames / 2u);
    const double x_realtime_nn = audio_ms / s1_only_ms;

    // Benchmark 3: Stage-2 one-shot bidirectional verifier (1000 runs)
    constexpr int kS2Runs = 1000;
    std::vector<int8_t> win(JAIWAKE_STAGE2_WINDOW_FRAMES * JAIWAKE_N_MELS * 3u, -64);
    auto t4 = std::chrono::steady_clock::now();
    for (int r = 0; r < kS2Runs; ++r) {
        jaiwake_stage2_run_s8(eng, win.data(), acc, logits);
    }
    auto t5 = std::chrono::steady_clock::now();
    const double s2_ms_per_run =
        std::chrono::duration<double, std::milli>(t5 - t4).count() / static_cast<double>(kS2Runs);

    std::printf("============================================================\n");
    std::printf("jaiwake Native Engine Benchmark (%s)\n", jaiwake_simd_backend());
    std::printf("============================================================\n");
    std::printf("Audio simulated       : %d s (%zu x 10ms frames)\n", seconds, total_frames);
    std::printf("DSP + Stage-1 total   : %.2f ms  (%.1fx faster than realtime, %.3f%% of 1 core)\n",
                s1_dsp_ms, x_realtime_full, 100.0 / x_realtime_full);
    std::printf("Stage-1 neural only   : %.2f ms  (%.2f us / 20ms tick, %.1fx realtime)\n",
                s1_only_ms, us_per_20ms_tick, x_realtime_nn);
    std::printf("Stage-2 verifier      : %.3f ms / trigger (one-shot 1.5s bidirectional)\n",
                s2_ms_per_run);
    // Optional Benchmark 4: Whisper Stage-3 phonetic verifier (if present in .jaiw)
    if (jaiwake_whisper_stage3_run_pcm16(eng, pcm.data(), logits) == 0) {
        constexpr int kS3Runs = 25;
        auto t6 = std::chrono::steady_clock::now();
        for (int r = 0; r < kS3Runs; ++r) {
            jaiwake_whisper_stage3_run_pcm16(eng, pcm.data(), logits);
        }
        auto t7 = std::chrono::steady_clock::now();
        const double s3_ms_per_run =
            std::chrono::duration<double, std::milli>(t7 - t6).count() / static_cast<double>(kS3Runs);
        std::printf("Stage-3 phonetic      : %.3f ms / wake (one-shot 2.0s W8A8 SDOT, 0%% idle CPU)\n",
                    s3_ms_per_run);
    }
    std::printf("============================================================\n");

    jaiwake_destroy(eng);
    return 0;
}
