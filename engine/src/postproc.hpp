#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>

#include "format.hpp"
#include "stage2.hpp"

namespace jaiwake {

/* Streaming probability smoother, peak-anchored per-keyword Stage-2 gate, and cooldown controller.
 *
 * Stage-1 first-crossing times vary by ~500 ms across keywords and SNR levels. Tracking Stage-1's
 * peak and locking in once probability falls below 85% of peak removes that timing jitter.
 *
 * Anti-aliased coprime probe schedules: Stage 2 has total downsample stride 8 (80 ms); spacing
 * probes every 3 frames (30 ms, gcd(3, 8) = 1) samples 6 distinct phases mod 8 so borderline
 * triggers cannot fall into stride-8 aliasing troughs:
 *   - smooth_len >= 5 (multi-syllable "Snoopy"/"Alexa", 100 ms lag): peak + {20, 50, 80, 110, 140, 170} ms
 *   - smooth_len <= 4 (short "Jai"/"Siri" with suffix confusables):  peak + {60, 90, 120, 150, 180, 210} ms
 * A minimum 30 ms spacing (kMinProbeGapFrames) prevents probe bunching after long Stage-1 plateaus.
 *
 * Dual-path confirmation prevents single-probe mid-word false spikes while preserving low latency:
 *   - High-confidence fast path: instant fire on any single probe >= max(s2_thresh, 0.78)
 *   - Standard confirmation path: requires 2 spaced probes >= s2_thresh across the 6-probe burst
 */
class CascadePostProcessor {
public:
    static constexpr uint32_t kMaxSmooth = 16u;
    static constexpr uint32_t kMaxWindowFrames = 160u;
    static constexpr uint32_t kNMels = 40u;
    static constexpr uint32_t kNumProbes = 6u;
    static constexpr uint32_t kProbeOffsetsLongSmooth[kNumProbes] = {2u, 5u, 8u, 11u, 14u, 17u};
    static constexpr uint32_t kProbeOffsetsShortSmooth[kNumProbes] = {6u, 9u, 12u, 15u, 18u, 21u};
    static constexpr uint32_t kMinProbeGapFrames = 3u;
    static constexpr uint32_t kMaxPeakTrackFrames = 24u;
    static constexpr float kPeakFallRatio = 0.85f;
    static constexpr float kFastConfirmThresh = 0.78f;
    static constexpr uint8_t kConfirmHitsRequired = 2u;

    // Acoustic speech guard (evaluated only when Stage-2 is ready to confirm a detection).
    // Rejects:
    //  1. Quiet mic hiss & DC/50-120 Hz hum/thumps (band-limited 219-3500 Hz RMS p95 < -44 dBFS)
    //  2. Steady/modulated fan/AC hiss (voiced 219-1500 Hz p95/p15 < +8 dB)
    //  3. Brief percussive clicks/typing/claps/thumps (sustained voiced >= 220 ms [multi-syllable] or
    //     >= 160 ms [short] above +5 dB over p15)
    //  4. Broadband HF hiss & clicks (coincident active-frame voiced/HF p80 < +9 dB)
    //  5. Spectrally flat non-speech noise (active-frame voiced spectral crest p80 < 3.1)
    static constexpr uint32_t kAcousticSmooth = 5u;
    static constexpr float kMinSpeechRms = 0.00631f;          // -44.0 dBFS (219-3500 Hz 50 ms p95)
    static constexpr float kMinVoicedSnrRatio = 2.512f;       // +8.0 dB peak voiced modulation
    static constexpr float kMinSustainedSnrRatio = 1.778f;    // +5.0 dB sustained voiced modulation
    static constexpr float kMinCoincidentTiltRatio = 2.818f;  // +9.0 dB active-frame voiced-to-HF tilt
    static constexpr float kMinVoicedCrest = 3.1f;            // harmonic peak-to-mean in 219-1500 Hz

    static constexpr uint8_t kStateIdle = 0u;
    static constexpr uint8_t kStateTrackingPeak = 1u;
    static constexpr uint8_t kStateProbing = 2u;

    void init(const ModelView* model) noexcept {
        model_ = model;
        num_kw_ = model->header.num_keywords;
        window_frames_ = model->header.stage2_window_frames;
        input_zp_ = static_cast<int8_t>(model->header.input_zp);
        stage2_enabled_ = model->has_stage2;

        for (uint32_t k = 0; k < kMaxKeywords; ++k) {
            s1_thresh_[k] = model->cascade.stage1_thresh[k];
            s2_thresh_[k] = model->cascade.stage2_thresh[k];
            smooth_len_[k] = model->cascade.smooth_frames[k];
            if (smooth_len_[k] < 1u) smooth_len_[k] = 1u;
            if (smooth_len_[k] > kMaxSmooth) smooth_len_[k] = kMaxSmooth;
            cooldown_len_[k] = model->cascade.cooldown_frames[k];
        }
        reset();
    }

    void reset() noexcept {
        frame_tick_ = 0u;
        mel_write_ = 0u;
        std::memset(mel_ring_, static_cast<uint8_t>(input_zp_), sizeof(mel_ring_));
        std::memset(rms_ring_, 0, sizeof(rms_ring_));
        std::memset(voiced_ring_, 0, sizeof(voiced_ring_));
        std::memset(hf_ring_, 0, sizeof(hf_ring_));
        std::memset(crest_ring_, 0, sizeof(crest_ring_));
        std::memset(prob_hist_, 0, sizeof(prob_hist_));
        std::memset(prob_idx_, 0, sizeof(prob_idx_));
        std::memset(smoothed_, 0, sizeof(smoothed_));
        std::memset(last_s2_probs_, 0, sizeof(last_s2_probs_));
        std::memset(cooldown_, 0, sizeof(cooldown_));
        std::memset(probe_state_, 0, sizeof(probe_state_));
        std::memset(probe_idx_, 0, sizeof(probe_idx_));
        std::memset(probe_hits_, 0, sizeof(probe_hits_));
        std::memset(peak_tick_, 0, sizeof(peak_tick_));
        std::memset(track_start_tick_, 0, sizeof(track_start_tick_));
        std::memset(last_probe_tick_, 0, sizeof(last_probe_tick_));
        std::memset(peak_prob_, 0, sizeof(peak_prob_));
        std::memset(probe_best_p_, 0, sizeof(probe_best_p_));
    }

    void set_thresholds(const float s1[4], const float s2[4]) noexcept {
        for (uint32_t k = 0; k < kMaxKeywords; ++k) {
            if (s1 != nullptr) s1_thresh_[k] = s1[k];
            if (s2 != nullptr) s2_thresh_[k] = s2[k];
        }
    }

    void set_stage2_enabled(bool enabled) noexcept {
        stage2_enabled_ = enabled && (model_ != nullptr && model_->has_stage2);
    }

    void push_mel_frame(
        const int8_t* frame40,
        float frame_rms = 1.0f,
        float voiced_mag = 1.0f,
        float hf_mag = 0.0f,
        float voiced_crest = 10.0f) noexcept {
        std::memcpy(mel_ring_[mel_write_], frame40, kNMels);
        rms_ring_[mel_write_] = frame_rms;
        voiced_ring_[mel_write_] = voiced_mag;
        hf_ring_[mel_write_] = hf_mag;
        crest_ring_[mel_write_] = voiced_crest;
        mel_write_ = (mel_write_ + 1u) % window_frames_;
    }

    /* Called on every 10 ms hop after Stage-1 step. Returns detected keyword id or -1. */
    int32_t update(
        bool s1_emitted,
        const float* s1_logits,
        Stage2Runner& stage2,
        float& out_conf,
        bool& out_s2_ran) noexcept {
        out_conf = 0.0f;
        out_s2_ran = false;

        const uint64_t now = frame_tick_++;
        int32_t detected = -1;

        if (s1_emitted) {
            for (uint32_t k = 0; k < num_kw_; ++k) {
                if (cooldown_[k] > 0u) --cooldown_[k];
                const float p = sigmoid(s1_logits[k]);
                const uint32_t sl = smooth_len_[k];
                prob_hist_[k][prob_idx_[k]] = p;
                prob_idx_[k] = (prob_idx_[k] + 1u) % sl;

                float sum = 0.0f;
                for (uint32_t j = 0; j < sl; ++j) sum += prob_hist_[k][j];
                smoothed_[k] = sum / static_cast<float>(sl);

                if (probe_state_[k] == kStateIdle) {
                    if (cooldown_[k] == 0u && smoothed_[k] >= s1_thresh_[k]) {
                        if (!stage2_enabled_) {
                            if (smoothed_[k] > out_conf) {
                                detected = static_cast<int32_t>(k);
                                out_conf = smoothed_[k];
                            }
                        } else {
                            probe_state_[k] = kStateTrackingPeak;
                            peak_prob_[k] = smoothed_[k];
                            peak_tick_[k] = now;
                            track_start_tick_[k] = now;
                            probe_idx_[k] = 0u;
                            probe_hits_[k] = 0u;
                            probe_best_p_[k] = 0.0f;
                            last_probe_tick_[k] = 0u;
                        }
                    }
                } else if (probe_state_[k] == kStateTrackingPeak) {
                    if (smoothed_[k] >= peak_prob_[k]) {
                        peak_prob_[k] = smoothed_[k];
                        peak_tick_[k] = now;
                    }
                    const bool fell = smoothed_[k] <= (peak_prob_[k] * kPeakFallRatio);
                    const bool dropped = smoothed_[k] < s1_thresh_[k];
                    const bool timed_out = (now >= track_start_tick_[k] + kMaxPeakTrackFrames);
                    if (fell || dropped || timed_out) {
                        probe_state_[k] = kStateProbing;
                        probe_idx_[k] = 0u;
                    }
                }
            }
            if (detected >= 0) {
                cooldown_[detected] = cooldown_len_[detected];
                return detected;
            }
        }

        if (!stage2_enabled_) {
            return -1;
        }

        // Check if any keyword has a scheduled Stage-2 probe due on this 10 ms tick
        uint8_t due_mask[kMaxKeywords]{};
        bool any_due = false;
        for (uint32_t k = 0; k < num_kw_; ++k) {
            if (probe_state_[k] == kStateProbing) {
                const uint32_t* offsets =
                    (smooth_len_[k] >= 5u) ? kProbeOffsetsLongSmooth : kProbeOffsetsShortSmooth;
                uint64_t target_tick = peak_tick_[k] + offsets[probe_idx_[k]];
                if (probe_idx_[k] > 0u) {
                    const uint64_t min_next = last_probe_tick_[k] + kMinProbeGapFrames;
                    if (target_tick < min_next) target_tick = min_next;
                }
                if (now >= target_tick) {
                    due_mask[k] = 1u;
                    any_due = true;
                }
            }
        }

        if (any_due) {
            extract_contiguous_window(window_scratch_);
            alignas(16) int32_t s2_acc[kMaxKeywords]{};
            alignas(16) float s2_logits[kMaxKeywords]{};
            if (stage2.run(window_scratch_, s2_acc, s2_logits)) {
                out_s2_ran = true;
                float best_p = 0.0f;
                int32_t best_k = -1;
                for (uint32_t k = 0; k < num_kw_; ++k) {
                    const float p = sigmoid(s2_logits[k]);
                    last_s2_probs_[k] = p;
                    if (due_mask[k] != 0u) {
                        last_probe_tick_[k] = now;
                        if (cooldown_[k] == 0u && p >= s2_thresh_[k]) {
                            ++probe_hits_[k];
                            if (p > probe_best_p_[k]) probe_best_p_[k] = p;
                            const float fast_th =
                                (s2_thresh_[k] > kFastConfirmThresh) ? s2_thresh_[k] : kFastConfirmThresh;
                            const bool confirmed =
                                (p >= fast_th) || (probe_hits_[k] >= kConfirmHitsRequired);
                            if (confirmed && probe_best_p_[k] > best_p) {
                                best_p = probe_best_p_[k];
                                best_k = static_cast<int32_t>(k);
                            }
                        }
                        ++probe_idx_[k];
                        if (probe_idx_[k] >= kNumProbes) {
                            probe_state_[k] = kStateIdle;
                            probe_hits_[k] = 0u;
                            probe_best_p_[k] = 0.0f;
                        }
                    }
                }
                if (best_k >= 0 && window_has_speech_acoustics(static_cast<uint32_t>(best_k))) {
                    detected = best_k;
                    out_conf = best_p;
                    cooldown_[best_k] = cooldown_len_[best_k];
                    probe_state_[best_k] = kStateIdle;
                    probe_hits_[best_k] = 0u;
                    probe_best_p_[best_k] = 0.0f;
                }
            }
        }

        return detected;
    }

    const float* stage1_probs() const noexcept { return smoothed_; }
    const float* stage2_probs() const noexcept { return last_s2_probs_; }

private:
    static float sigmoid(float x) noexcept {
        if (x >= 0.0f) {
            const float z = std::exp(-x);
            return 1.0f / (1.0f + z);
        }
        const float z = std::exp(x);
        return z / (1.0f + z);
    }

    static void sort_small(float* arr, uint32_t n) noexcept {
        for (uint32_t i = 1u; i < n; ++i) {
            const float key = arr[i];
            uint32_t j = i;
            while (j > 0u && arr[j - 1u] > key) {
                arr[j] = arr[j - 1u];
                --j;
            }
            arr[j] = key;
        }
    }

    bool window_has_speech_acoustics(uint32_t kw) const noexcept {
        const uint32_t n_valid =
            (frame_tick_ < window_frames_) ? static_cast<uint32_t>(frame_tick_) : window_frames_;
        if (n_valid <= kAcousticSmooth) return false;
        const uint32_t n_sm = n_valid - kAcousticSmooth + 1u;
        const uint32_t start_off = window_frames_ - n_valid;
        float sm_rms[kMaxWindowFrames];
        float sm_voiced[kMaxWindowFrames];
        float sm_hf[kMaxWindowFrames];
        float sm_crest[kMaxWindowFrames];
        float sorted_rms[kMaxWindowFrames];
        float sorted_voiced[kMaxWindowFrames];

        float r_win = 0.0f;
        float v_win = 0.0f;
        float hf_win = 0.0f;
        float c_win = 0.0f;
        const float inv_sm = 1.0f / static_cast<float>(kAcousticSmooth);

        for (uint32_t i = 0u; i < n_valid; ++i) {
            const uint32_t idx = (mel_write_ + start_off + i) % window_frames_;
            r_win += rms_ring_[idx];
            v_win += voiced_ring_[idx];
            hf_win += hf_ring_[idx];
            c_win += crest_ring_[idx];
            if (i >= kAcousticSmooth) {
                const uint32_t old_idx = (mel_write_ + start_off + i - kAcousticSmooth) % window_frames_;
                r_win -= rms_ring_[old_idx];
                v_win -= voiced_ring_[old_idx];
                hf_win -= hf_ring_[old_idx];
                c_win -= crest_ring_[old_idx];
            }
            if (i + 1u >= kAcousticSmooth) {
                const uint32_t out_i = i + 1u - kAcousticSmooth;
                sm_rms[out_i] = r_win * inv_sm;
                sm_voiced[out_i] = v_win * inv_sm;
                sm_hf[out_i] = hf_win * inv_sm;
                sm_crest[out_i] = c_win * inv_sm;
                sorted_rms[out_i] = sm_rms[out_i];
                sorted_voiced[out_i] = sm_voiced[out_i];
            }
        }

        sort_small(sorted_rms, n_sm);
        sort_small(sorted_voiced, n_sm);

        const uint32_t idx95 = ((n_sm - 1u) * 95u) / 100u;
        const uint32_t idx15 = ((n_sm - 1u) * 15u) / 100u;
        // Multi-syllable keywords (Snoopy/Alexa, smooth_len >= 5) span >= 220 ms; short keywords >= 160 ms
        const uint32_t min_sust_frames = (kw < num_kw_ && smooth_len_[kw] >= 5u) ? 22u : 16u;
        if (n_sm <= min_sust_frames) return false;
        const uint32_t idx_sust = n_sm - 1u - min_sust_frames;

        const float rms_p95 = sorted_rms[idx95];
        const float v_p95 = sorted_voiced[idx95];
        const float v_sust = sorted_voiced[idx_sust];
        const float v_p15 = sorted_voiced[idx15];

        constexpr float kEps = 1.0e-8f;
        if (rms_p95 < kMinSpeechRms) return false;
        if (v_p95 < kMinVoicedSnrRatio * (v_p15 + kEps)) return false;
        if (v_sust < kMinSustainedSnrRatio * (v_p15 + kEps)) return false;

        // Evaluate spectral tilt and harmonic crest strictly on coincident active voiced frames
        float act_tilts[kMaxWindowFrames];
        float act_crests[kMaxWindowFrames];
        uint32_t n_act = 0u;
        const float act_thresh = 0.5f * v_p95;
        for (uint32_t i = 0u; i < n_sm; ++i) {
            if (sm_voiced[i] >= act_thresh) {
                act_tilts[n_act] = sm_voiced[i] / (sm_hf[i] + kEps);
                act_crests[n_act] = sm_crest[i];
                ++n_act;
            }
        }
        if (n_act == 0u) return false;

        sort_small(act_tilts, n_act);
        sort_small(act_crests, n_act);
        const uint32_t idx_a80 = ((n_act - 1u) * 80u) / 100u;
        if (act_tilts[idx_a80] < kMinCoincidentTiltRatio) return false;
        if (act_crests[idx_a80] < kMinVoicedCrest) return false;
        return true;
    }

    void extract_contiguous_window(int8_t* dst) const noexcept {
        const uint32_t first_part = window_frames_ - mel_write_;
        std::memcpy(dst, mel_ring_[mel_write_], first_part * kNMels);
        if (mel_write_ > 0u) {
            std::memcpy(dst + first_part * kNMels, mel_ring_[0], mel_write_ * kNMels);
        }
    }

    const ModelView* model_ = nullptr;
    uint32_t num_kw_ = 4u;
    uint32_t window_frames_ = 150u;
    int8_t input_zp_ = -128;
    bool stage2_enabled_ = false;
    uint64_t frame_tick_ = 0u;

    float s1_thresh_[kMaxKeywords]{};
    float s2_thresh_[kMaxKeywords]{};
    uint32_t smooth_len_[kMaxKeywords]{};
    uint32_t cooldown_len_[kMaxKeywords]{};

    uint32_t mel_write_ = 0u;
    alignas(64) int8_t mel_ring_[kMaxWindowFrames][kNMels]{};
    alignas(64) int8_t window_scratch_[kMaxWindowFrames * kNMels]{};
    float rms_ring_[kMaxWindowFrames]{};
    float voiced_ring_[kMaxWindowFrames]{};
    float hf_ring_[kMaxWindowFrames]{};
    float crest_ring_[kMaxWindowFrames]{};

    float prob_hist_[kMaxKeywords][kMaxSmooth]{};
    uint32_t prob_idx_[kMaxKeywords]{};
    float smoothed_[kMaxKeywords]{};
    float last_s2_probs_[kMaxKeywords]{};
    uint32_t cooldown_[kMaxKeywords]{};

    uint8_t probe_state_[kMaxKeywords]{};
    uint32_t probe_idx_[kMaxKeywords]{};
    uint8_t probe_hits_[kMaxKeywords]{};
    uint64_t peak_tick_[kMaxKeywords]{};
    uint64_t track_start_tick_[kMaxKeywords]{};
    uint64_t last_probe_tick_[kMaxKeywords]{};
    float peak_prob_[kMaxKeywords]{};
    float probe_best_p_[kMaxKeywords]{};
};

}  // namespace jaiwake
