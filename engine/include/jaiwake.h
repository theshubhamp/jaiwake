#ifndef JAIWAKE_H
#define JAIWAKE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define JAIWAKE_MAX_KEYWORDS 4
#define JAIWAKE_SAMPLE_RATE 16000
#define JAIWAKE_HOP_SAMPLES 160
#define JAIWAKE_N_MELS 40
#define JAIWAKE_STAGE2_WINDOW_FRAMES 150

typedef enum jaiwake_keyword_id {
    JAIWAKE_KW_NONE   = -1,
    JAIWAKE_KW_JAI    = 0,
    JAIWAKE_KW_SNOOPY = 1,
    JAIWAKE_KW_ALEXA  = 2,
    JAIWAKE_KW_SIRI   = 3
} jaiwake_keyword_id_t;

typedef struct jaiwake_result {
    /* Detected keyword ID (JAIWAKE_KW_NONE if no trigger on this call). */
    int32_t detected_keyword;
    /* Confidence of the detected keyword (Stage-2 prob if cascade active, else Stage-1). */
    float detected_confidence;
    /* Latest smoothed Stage-1 probabilities for [Jai, Snoopy, Alexa, Siri]. */
    float stage1_probs[JAIWAKE_MAX_KEYWORDS];
    /* Latest Stage-2 verifier probabilities (updated whenever Stage-2 runs). */
    float stage2_probs[JAIWAKE_MAX_KEYWORDS];
    /* Non-zero if Stage-2 verifier ran during this call. */
    int32_t stage2_ran;
    /* Total 10 ms frames processed since creation/reset. */
    uint64_t frames_processed;
} jaiwake_result_t;

typedef struct jaiwake_engine jaiwake_engine_t;

/* Load a .jaiw model bundle from disk. Returns NULL on error (bad path, format, or CRC). */
jaiwake_engine_t* jaiwake_create_from_file(const char* path);

/* Load a .jaiw model bundle from memory (copies into 64-byte aligned storage). */
jaiwake_engine_t* jaiwake_create_from_memory(const uint8_t* data, size_t size);

/* Free all resources associated with the engine. */
void jaiwake_destroy(jaiwake_engine_t* engine);

/* Reset all streaming audio, PCEN, Stage-1 ring buffers, and cascade state. */
void jaiwake_reset(jaiwake_engine_t* engine);

/* Override per-keyword Stage-1 candidate and Stage-2 confirm thresholds in [0, 1]. */
void jaiwake_set_thresholds(
    jaiwake_engine_t* engine,
    const float stage1_thresholds[JAIWAKE_MAX_KEYWORDS],
    const float stage2_thresholds[JAIWAKE_MAX_KEYWORDS]);

/* Override per-keyword Stage-3 deep verifier thresholds in [0, 1] (no-op if Stage 3 absent). */
void jaiwake_set_stage3_thresholds(
    jaiwake_engine_t* engine,
    const float stage3_thresholds[JAIWAKE_MAX_KEYWORDS]);

/* Enable or disable Stage-2 verification (enabled by default when present in .jaiw). */
void jaiwake_set_stage2_enabled(jaiwake_engine_t* engine, int enabled);

/* Stream arbitrary-length 16 kHz mono int16 PCM samples through DSP + Stage 1 + Stage 2.
 * Returns 1 if a wake word was detected during this call, 0 otherwise, <0 on invalid args.
 */
int jaiwake_process_pcm16(
    jaiwake_engine_t* engine,
    const int16_t* samples,
    size_t num_samples,
    jaiwake_result_t* out_result);

/* --- Low-level hooks for bit-exact verification & benchmarking --- */

/* Feed one 10 ms hop (160 int16 samples) into the streaming PCEN frontend. */
int jaiwake_frontend_step_pcm16(
    jaiwake_engine_t* engine,
    const int16_t* hop160,
    float* out_pcen40,
    int8_t* out_s8_40);

/* Feed one quantized 40-bin int8 frame into Stage 1.
 * Returns 1 if Stage 1 emitted outputs (even frame indices), 0 otherwise, <0 on error.
 */
int jaiwake_stage1_step_s8(
    jaiwake_engine_t* engine,
    const int8_t* frame40,
    int32_t* out_acc4,
    float* out_logits4);

/* Run Stage-2 bidirectional verifier over a contiguous [150, C] int8 window.
 * Returns 0 on success, <0 if Stage 2 is not present or args invalid.
 */
int jaiwake_stage2_run_s8(
    jaiwake_engine_t* engine,
    const int8_t* window_150x40,
    int32_t* out_acc4,
    float* out_logits4);

/* Run Whisper-Tiny Stage-3 phonetic verifier over a 2.00 s (32,000-sample) PCM16 window.
 * Returns 0 on success, <0 if Whisper Stage 3 is not present or args invalid.
 */
int jaiwake_whisper_stage3_run_pcm16(
    jaiwake_engine_t* engine,
    const int16_t* pcm_32000,
    float* out_logits4);

/* Return a human-readable string describing the compiled SIMD backend (e.g. "ARMv8.2-SDOT"). */
const char* jaiwake_simd_backend(void);

/* Return human-readable keyword name for id in [0, 3], or "none". */
const char* jaiwake_keyword_name(int32_t keyword_id);

#ifdef __cplusplus
}
#endif

#endif /* JAIWAKE_H */
