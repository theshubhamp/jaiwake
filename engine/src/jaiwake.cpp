#include "jaiwake.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>

#include "format.hpp"
#include "frontend.hpp"
#include "kernels.hpp"
#include "postproc.hpp"
#include "stage1.hpp"
#include "stage2.hpp"
#include "whisper_stage3.hpp"

struct jaiwake_engine {
    uint8_t* model_buf = nullptr;
    size_t model_size = 0;

    jaiwake::ModelView model{};
    jaiwake::StreamingPCENFrontend frontend{};
    jaiwake::Stage1Runner stage1{};
    jaiwake::Stage2Runner stage2{};
    jaiwake::Stage2Runner stage2_aux{};
    jaiwake::WhisperStage3Runner whisper_stage3{};
    jaiwake::CascadePostProcessor postproc{};

    int16_t pcm_accum[JAIWAKE_HOP_SAMPLES]{};
    size_t pcm_accum_len = 0;
    uint64_t frames_processed = 0;
};

namespace {

void* aligned_alloc_64(size_t bytes) noexcept {
    void* ptr = nullptr;
    const size_t padded = (bytes + 63u) & ~size_t{63u};
    if (posix_memalign(&ptr, 64u, padded) != 0) {
        return nullptr;
    }
    return ptr;
}

}  // namespace

extern "C" {

jaiwake_engine_t* jaiwake_create_from_memory(const uint8_t* data, size_t size) {
    if (data == nullptr || size < sizeof(jaiwake::FileHeader)) {
        return nullptr;
    }

    auto* eng = static_cast<jaiwake_engine_t*>(aligned_alloc_64(sizeof(jaiwake_engine_t)));
    if (eng == nullptr) return nullptr;
    new (eng) jaiwake_engine();

    eng->model_buf = static_cast<uint8_t*>(aligned_alloc_64(size));
    if (eng->model_buf == nullptr) {
        jaiwake_destroy(eng);
        return nullptr;
    }
    std::memcpy(eng->model_buf, data, size);
    eng->model_size = size;

    if (!jaiwake::parse_jaiw_buffer(eng->model_buf, eng->model_size, eng->model)) {
        jaiwake_destroy(eng);
        return nullptr;
    }

    eng->frontend.init(eng->model.header.input_scale, eng->model.header.input_zp);
    if (!eng->stage1.init(&eng->model)) {
        jaiwake_destroy(eng);
        return nullptr;
    }
    if (eng->model.has_stage2 && !eng->stage2.init(&eng->model, false)) {
        jaiwake_destroy(eng);
        return nullptr;
    }
    if (eng->model.has_stage2_aux && !eng->stage2_aux.init(&eng->model, true)) {
        jaiwake_destroy(eng);
        return nullptr;
    }
    if (eng->model.has_whisper_stage3 && !eng->whisper_stage3.init(&eng->model)) {
        jaiwake_destroy(eng);
        return nullptr;
    }
    eng->postproc.init(&eng->model);
    return eng;
}

jaiwake_engine_t* jaiwake_create_from_file(const char* path) {
    if (path == nullptr) return nullptr;
    std::FILE* f = std::fopen(path, "rb");
    if (f == nullptr) return nullptr;

    if (std::fseek(f, 0, SEEK_END) != 0) {
        std::fclose(f);
        return nullptr;
    }
    const long fsize = std::ftell(f);
    if (fsize <= 0) {
        std::fclose(f);
        return nullptr;
    }
    std::rewind(f);

    const auto size = static_cast<size_t>(fsize);
    auto* raw = static_cast<uint8_t*>(aligned_alloc_64(size));
    if (raw == nullptr) {
        std::fclose(f);
        return nullptr;
    }
    const size_t nread = std::fread(raw, 1, size, f);
    std::fclose(f);
    if (nread != size) {
        std::free(raw);
        return nullptr;
    }

    jaiwake_engine_t* eng = jaiwake_create_from_memory(raw, size);
    std::free(raw);
    return eng;
}

void jaiwake_destroy(jaiwake_engine_t* engine) {
    if (engine == nullptr) return;
    std::free(engine->model_buf);
    engine->model_buf = nullptr;
    engine->~jaiwake_engine();
    std::free(engine);
}

void jaiwake_reset(jaiwake_engine_t* engine) {
    if (engine == nullptr) return;
    engine->frontend.reset();
    engine->stage1.reset();
    engine->postproc.reset();
    engine->pcm_accum_len = 0;
    engine->frames_processed = 0;
}

void jaiwake_set_thresholds(
    jaiwake_engine_t* engine,
    const float stage1_thresholds[JAIWAKE_MAX_KEYWORDS],
    const float stage2_thresholds[JAIWAKE_MAX_KEYWORDS]) {
    if (engine == nullptr) return;
    engine->postproc.set_thresholds(stage1_thresholds, stage2_thresholds);
}

void jaiwake_set_stage3_thresholds(
    jaiwake_engine_t* engine,
    const float stage3_thresholds[JAIWAKE_MAX_KEYWORDS]) {
    if (engine == nullptr) return;
    engine->postproc.set_stage3_thresholds(stage3_thresholds);
}

void jaiwake_set_stage2_enabled(jaiwake_engine_t* engine, int enabled) {
    if (engine == nullptr) return;
    engine->postproc.set_stage2_enabled(enabled != 0);
}

int jaiwake_process_pcm16(
    jaiwake_engine_t* engine,
    const int16_t* samples,
    size_t num_samples,
    jaiwake_result_t* out_result) {
    if (engine == nullptr || (samples == nullptr && num_samples > 0)) {
        return -1;
    }

    int32_t detected = JAIWAKE_KW_NONE;
    float detected_conf = 0.0f;
    bool any_s2_ran = false;

    size_t offset = 0;
    while (offset < num_samples) {
        const size_t need = JAIWAKE_HOP_SAMPLES - engine->pcm_accum_len;
        const size_t avail = num_samples - offset;
        const size_t take = (avail < need) ? avail : need;
        std::memcpy(
            engine->pcm_accum + engine->pcm_accum_len, samples + offset, take * sizeof(int16_t));
        engine->pcm_accum_len += take;
        offset += take;

        if (engine->pcm_accum_len == JAIWAKE_HOP_SAMPLES) {
            engine->pcm_accum_len = 0;
            alignas(64) int8_t frame_s8[JAIWAKE_N_MELS];
            engine->frontend.step_hop(engine->pcm_accum, nullptr, frame_s8);
            engine->postproc.push_pcm_hop(engine->pcm_accum);
            engine->postproc.push_mel_frame(
                frame_s8,
                engine->frontend.last_frame_rms(),
                engine->frontend.last_voiced_mag(),
                engine->frontend.last_hf_mag(),
                engine->frontend.last_voiced_crest(),
                engine->frontend.last_log_mel());

            alignas(16) int32_t s1_acc[JAIWAKE_MAX_KEYWORDS]{};
            alignas(16) float s1_logits[JAIWAKE_MAX_KEYWORDS]{};
            const bool emitted = engine->stage1.step(frame_s8, s1_acc, s1_logits);

            float conf = 0.0f;
            bool s2_ran = false;
            jaiwake::Stage2Runner* aux_ptr =
                engine->model.has_stage2_aux ? &engine->stage2_aux : nullptr;
            jaiwake::WhisperStage3Runner* ws3_ptr =
                engine->model.has_whisper_stage3 ? &engine->whisper_stage3 : nullptr;
            const int32_t kw = engine->postproc.update(
                emitted, s1_logits, engine->stage2, aux_ptr, ws3_ptr, conf, s2_ran);
            if (s2_ran) any_s2_ran = true;
            if (kw >= 0 && conf >= detected_conf) {
                detected = kw;
                detected_conf = conf;
            }
            ++engine->frames_processed;
        }
    }

    if (out_result != nullptr) {
        out_result->detected_keyword = detected;
        out_result->detected_confidence = detected_conf;
        std::memcpy(
            out_result->stage1_probs,
            engine->postproc.stage1_probs(),
            sizeof(out_result->stage1_probs));
        std::memcpy(
            out_result->stage2_probs,
            engine->postproc.stage2_probs(),
            sizeof(out_result->stage2_probs));
        out_result->stage2_ran = any_s2_ran ? 1 : 0;
        out_result->frames_processed = engine->frames_processed;
    }

    return (detected >= 0) ? 1 : 0;
}

int jaiwake_frontend_step_pcm16(
    jaiwake_engine_t* engine,
    const int16_t* hop160,
    float* out_pcen40,
    int8_t* out_s8_40) {
    if (engine == nullptr || hop160 == nullptr) return -1;
    engine->frontend.step_hop(hop160, out_pcen40, out_s8_40);
    return 0;
}

int jaiwake_stage1_step_s8(
    jaiwake_engine_t* engine,
    const int8_t* frame40,
    int32_t* out_acc4,
    float* out_logits4) {
    if (engine == nullptr || frame40 == nullptr || out_acc4 == nullptr || out_logits4 == nullptr) {
        return -1;
    }
    return engine->stage1.step(frame40, out_acc4, out_logits4) ? 1 : 0;
}

int jaiwake_stage2_run_s8(
    jaiwake_engine_t* engine,
    const int8_t* window_150x40,
    int32_t* out_acc4,
    float* out_logits4) {
    if (engine == nullptr || window_150x40 == nullptr || out_acc4 == nullptr ||
        out_logits4 == nullptr) {
        return -1;
    }
    return engine->stage2.run(window_150x40, out_acc4, out_logits4) ? 0 : -2;
}

int jaiwake_whisper_stage3_run_pcm16(
    jaiwake_engine_t* engine,
    const int16_t* pcm_32000,
    float* out_logits4) {
    if (engine == nullptr || pcm_32000 == nullptr || out_logits4 == nullptr) {
        return -1;
    }
    return engine->whisper_stage3.run_pcm16(pcm_32000, out_logits4) ? 0 : -2;
}

const char* jaiwake_simd_backend(void) {
    return jaiwake::compiled_simd_backend();
}

const char* jaiwake_keyword_name(int32_t keyword_id) {
    switch (keyword_id) {
        case JAIWAKE_KW_JAI:
            return "jai";
        case JAIWAKE_KW_SNOOPY:
            return "snoopy";
        case JAIWAKE_KW_ALEXA:
            return "alexa";
        case JAIWAKE_KW_SIRI:
            return "siri";
        default:
            return "none";
    }
}

}  // extern "C"
