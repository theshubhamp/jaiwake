#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>

#include "format.hpp"
#include "stage2.hpp"
#include "whisper_stage3.hpp"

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
    static constexpr uint32_t kMaxWindowFrames = 224u;
    static constexpr uint32_t kNMels = 40u;
    static constexpr uint32_t kNumProbes = 6u;
    static constexpr uint32_t kProbeOffsetsLongSmooth[kNumProbes] = {2u, 5u, 8u, 11u, 14u, 17u};
    static constexpr uint32_t kProbeOffsetsShortSmooth[kNumProbes] = {6u, 9u, 12u, 15u, 18u, 21u};
    static constexpr uint32_t kMinProbeGapFrames = 3u;
    static constexpr uint32_t kMaxPeakTrackFrames = 24u;
    static constexpr float kPeakFallRatio = 0.85f;
    static constexpr float kPeakRearmRatio = 1.25f;
    static constexpr float kFastConfirmThresh = 0.78f;
    static constexpr uint8_t kConfirmHitsRequired = 2u;

    // Acoustic speech guard (evaluated only when Stage-2 is ready to confirm a detection).
    // Rejects non-speech artifacts without clipping quiet far-field or continuous-conversation speech:
    //  1. Dead mic hiss & DC/50-120 Hz hum/thumps (band-limited 219-3500 Hz RMS p95 < -50 dBFS)
    //  2. Steady/modulated fan/AC hiss (voiced 219-1500 Hz p95 / ambient_floor < +8 dB, relaxed to
    //     +4 dB only when strongly harmonic voiced speech fills a continuous-conversation window)
    //  3. Brief percussive clicks/typing/claps/thumps (sustained voiced >= 220 ms [multi-syllable] or
    //     >= 160 ms [short] above ambient floor)
    //  4. Broadband HF hiss & clicks (coincident active-frame voiced/HF p80 < +9 dB)
    //  5. Spectrally flat non-speech noise (active-frame voiced spectral crest p80 < 3.1)
    static constexpr uint32_t kAcousticSmooth = 5u;
    static constexpr uint32_t kFloorBuckets = 3u;             // 3 x 1.5 s = 4.5 s ambient floor memory
    static constexpr float kMinSpeechRms = 0.00316f;          // -50.0 dBFS (far-field safe, blocks hiss/hum)
    static constexpr float kMinVoicedSnrRatio = 2.512f;       // +8.0 dB peak voiced modulation
    static constexpr float kMinSustainedSnrRatio = 1.778f;    // +5.0 dB sustained voiced modulation
    static constexpr float kMinVoicedSnrContSpeech = 1.585f;  // +4.0 dB when strongly harmonic voiced speech
    static constexpr float kMinSustSnrContSpeech = 1.259f;    // +2.0 dB when strongly harmonic voiced speech
    static constexpr float kMinCoincidentTiltRatio = 2.818f;  // +9.0 dB active-frame voiced-to-HF tilt
    static constexpr float kMinVoicedCrest = 3.1f;            // harmonic peak-to-mean in 219-1500 Hz

    static constexpr uint8_t kStateIdle = 0u;
    static constexpr uint8_t kStateTrackingPeak = 1u;
    static constexpr uint8_t kStateProbing = 2u;

    void init(const ModelView* model) noexcept {
        model_ = model;
        num_kw_ = model->header.num_keywords;
        window_frames_ = model->header.stage2_window_frames;
        ring_frames_ = (window_frames_ > 0u) ? window_frames_ : 150u;
        input_zp_ = static_cast<int8_t>(model->header.input_zp);
        inv_input_scale_ = 1.0f / model->header.input_scale;
        stage2_enabled_ = model->has_stage2;
        whisper_s3_enabled_ = model->has_whisper_stage3;
        pcm_ring_samples_ = whisper_s3_enabled_ ? (model->ws3_hdr.n_frames * 160u) : 0u;
        if (pcm_ring_samples_ > kMaxPcmSamples) pcm_ring_samples_ = kMaxPcmSamples;

        for (uint32_t k = 0; k < kMaxKeywords; ++k) {
            s1_thresh_[k] = model->cascade.stage1_thresh[k];
            s2_thresh_[k] = model->cascade.stage2_thresh[k];
            s3_thresh_[k] = whisper_s3_enabled_ ? model->ws3_hdr.stage3_thresh[k] : 0.0f;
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
        const float log_eps = std::log(1.0e-6f);
        for (uint32_t i = 0u; i < kMaxWindowFrames; ++i) {
            for (uint32_t m = 0u; m < kNMels; ++m) {
                log_mel_ring_[i][m] = log_eps;
            }
        }
        std::memset(rms_ring_, 0, sizeof(rms_ring_));
        std::memset(voiced_ring_, 0, sizeof(voiced_ring_));
        std::memset(hf_ring_, 0, sizeof(hf_ring_));
        std::memset(crest_ring_, 0, sizeof(crest_ring_));
        std::memset(pcm_ring_, 0, sizeof(pcm_ring_));
        pcm_write_ = 0u;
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
        for (uint32_t b = 0u; b < kFloorBuckets; ++b) {
            floor_buckets_[b] = 1.0e9f;
        }
        floor_bucket_idx_ = 0u;
    }

    void set_thresholds(const float s1[4], const float s2[4]) noexcept {
        for (uint32_t k = 0; k < kMaxKeywords; ++k) {
            if (s1 != nullptr) s1_thresh_[k] = s1[k];
            if (s2 != nullptr) s2_thresh_[k] = s2[k];
        }
    }

    void set_stage3_thresholds(const float s3[4]) noexcept {
        for (uint32_t k = 0; k < kMaxKeywords; ++k) {
            if (s3 != nullptr) s3_thresh_[k] = s3[k];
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
        float voiced_crest = 10.0f,
        const float* log_mel40 = nullptr) noexcept {
        std::memcpy(mel_ring_[mel_write_], frame40, kNMels);
        if (log_mel40 != nullptr) {
            std::memcpy(log_mel_ring_[mel_write_], log_mel40, kNMels * sizeof(float));
        }
        rms_ring_[mel_write_] = frame_rms;
        voiced_ring_[mel_write_] = voiced_mag;
        hf_ring_[mel_write_] = hf_mag;
        crest_ring_[mel_write_] = voiced_crest;
        mel_write_ = (mel_write_ + 1u) % ring_frames_;
        // Periodically snapshot 1.5 s voiced 15th-percentile into 4.5 s rolling ambient floor memory
        if (window_frames_ > 0u && ((frame_tick_ + 1u) % window_frames_ == 0u)) {
            update_ambient_floor_bucket();
        }
    }

    void push_pcm_hop(const int16_t* hop160) noexcept {
        if (pcm_ring_samples_ == 0u || hop160 == nullptr) return;
        std::memcpy(pcm_ring_ + pcm_write_, hop160, 160u * sizeof(int16_t));
        pcm_write_ += 160u;
        if (pcm_write_ >= pcm_ring_samples_) pcm_write_ = 0u;
    }

    /* Called on every 10 ms hop after Stage-1 step. Returns detected keyword id or -1. */
    int32_t update(
        bool s1_emitted,
        const float* s1_logits,
        Stage2Runner& stage2,
        Stage2Runner* stage2_aux,
        WhisperStage3Runner* whisper_stage3,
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
                } else if (probe_state_[k] == kStateProbing) {
                    // Peak re-arm: if an early syllable ("Hey" / "Al-") locked prematurely and the
                    // real word-end peak rises significantly higher, re-anchor to the true peak.
                    if (cooldown_[k] == 0u &&
                        smoothed_[k] >= s1_thresh_[k] &&
                        smoothed_[k] > peak_prob_[k] * kPeakRearmRatio) {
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
            const uint32_t s2a_ch = model_->stage2_has_2d_stem
                ? (model_->s2_stem_2d[0].hdr.in_ch * kNMels)
                : model_->s2_stem.hdr.in_ch;
            if (s2a_ch >= kNMels * 3u) {
                extract_contiguous_triple_window(window_scratch_, window_frames_);
            } else if (s2a_ch >= kNMels * 2u) {
                extract_contiguous_dual_window(window_scratch_, window_frames_);
            } else {
                extract_contiguous_window(window_scratch_, window_frames_);
            }
            alignas(16) int32_t s2_acc[kMaxKeywords]{};
            alignas(16) float s2_logits[kMaxKeywords]{};
            if (stage2.run(window_scratch_, s2_acc, s2_logits)) {
                out_s2_ran = true;
                float s2_probs[kMaxKeywords]{};
                float max_due_p = 0.0f;
                for (uint32_t k = 0; k < num_kw_; ++k) {
                    s2_probs[k] = sigmoid(s2_logits[k]);
                    const bool check_k =
                        (model_->stage2_confirm_mode == 3u) ? (cooldown_[k] == 0u) : (due_mask[k] != 0u && cooldown_[k] == 0u);
                    if (check_k && s2_probs[k] > max_due_p) {
                        max_due_p = s2_probs[k];
                    }
                }
                // Optional Early-Exit Gated Stage-2B auxiliary verifier (runs ONLY when Stage-2A >= gate!)
                if (model_->has_stage2_aux && stage2_aux != nullptr &&
                    max_due_p >= model_->s2_aux_hdr.gate_thresh) {
                    const uint32_t s2b_ch = model_->stage2_aux_has_2d_stem
                        ? (model_->s2_aux_stem_2d[0].hdr.in_ch * kNMels)
                        : model_->s2_aux_stem.hdr.in_ch;
                    if (s2b_ch != s2a_ch) {
                        if (s2b_ch >= kNMels * 3u) {
                            extract_contiguous_triple_window(window_scratch_, window_frames_);
                        } else if (s2b_ch >= kNMels * 2u) {
                            extract_contiguous_dual_window(window_scratch_, window_frames_);
                        } else {
                            extract_contiguous_window(window_scratch_, window_frames_);
                        }
                    }
                    alignas(16) int32_t aux_acc[kMaxKeywords]{};
                    alignas(16) float aux_logits[kMaxKeywords]{};
                    if (stage2_aux->run(window_scratch_, aux_acc, aux_logits)) {
                        const float w = model_->s2_aux_hdr.aux_weight;
                        const float wa = 1.0f - w;
                        for (uint32_t k = 0; k < num_kw_; ++k) {
                            const float pa = s2_probs[k];
                            const float pb = sigmoid(aux_logits[k]);
                            if (model_->stage2_aux_geom) {
                                const float ca = (pa > 1.0e-6f) ? pa : 1.0e-6f;
                                const float cb = (pb > 1.0e-6f) ? pb : 1.0e-6f;
                                s2_probs[k] = std::pow(cb, w) * std::pow(ca, wa);
                            } else {
                                s2_probs[k] = w * pb + wa * pa;
                            }
                        }
                    }
                }
                float best_p = 0.0f;
                int32_t best_k = -1;
                for (uint32_t k = 0; k < num_kw_; ++k) {
                    const float p = s2_probs[k];
                    last_s2_probs_[k] = p;
                    if (due_mask[k] != 0u) {
                        last_probe_tick_[k] = now;
                        if (cooldown_[k] == 0u && p >= s2_thresh_[k]) {
                            ++probe_hits_[k];
                            if (p > probe_best_p_[k]) probe_best_p_[k] = p;
                            bool confirmed = false;
                            if (model_->stage2_confirm_mode == 1u) {
                                confirmed = (probe_hits_[k] >= 3u);
                            } else if (model_->stage2_confirm_mode == 2u) {
                                confirmed = (probe_hits_[k] >= 2u);
                            } else if (model_->stage2_confirm_mode == 3u) {
                                const float fast_th =
                                    (s2_thresh_[k] + 0.16f < 0.90f) ? (s2_thresh_[k] + 0.16f) : 0.90f;
                                const float p0_th =
                                    (s2_thresh_[k] + 0.45f < 0.92f) ? (s2_thresh_[k] + 0.45f) : 0.92f;
                                confirmed = (probe_hits_[k] >= 2u) ||
                                            (probe_idx_[k] >= 1u && p >= fast_th) ||
                                            (p >= p0_th);
                            } else {
                                const float fast_th =
                                    (s2_thresh_[k] > kFastConfirmThresh) ? s2_thresh_[k] : kFastConfirmThresh;
                                confirmed = (p >= fast_th) || (probe_hits_[k] >= kConfirmHitsRequired);
                            }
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
                    } else if (model_->stage2_confirm_mode == 3u && cooldown_[k] == 0u) {
                        // Cross-keyword Stage-2 rescue: if Stage-1 triggered on another keyword but Stage-2
                        // strongly confirms keyword k across >=2 probes, rescue the detection at zero extra cost!
                        const float cross_th =
                            (s2_thresh_[k] + 0.14f > 0.50f) ? (s2_thresh_[k] + 0.14f) : 0.50f;
                        if (p >= cross_th) {
                            ++probe_hits_[k];
                            if (p > probe_best_p_[k]) probe_best_p_[k] = p;
                            if (probe_hits_[k] >= 2u && probe_best_p_[k] > best_p) {
                                best_p = probe_best_p_[k];
                                best_k = static_cast<int32_t>(k);
                            }
                        } else if (probe_state_[k] == kStateIdle) {
                            probe_hits_[k] = 0u;
                            probe_best_p_[k] = 0.0f;
                        }
                    }
                }
                if (best_k >= 0 && window_has_speech_acoustics(static_cast<uint32_t>(best_k))) {
                    bool accept = true;
                    float final_conf = best_p;
                    if (whisper_s3_enabled_ && whisper_stage3 != nullptr && pcm_ring_samples_ > 0u) {
                        extract_contiguous_pcm(pcm_scratch_);
                        alignas(16) float ws3_logits[kMaxKeywords]{};
                        if (whisper_stage3->run_pcm16(pcm_scratch_, ws3_logits)) {
                            const float p3 = sigmoid(ws3_logits[best_k]);
                            const float w3 = model_->ws3_hdr.blend_weight;
                            if (w3 >= 0.999f) {
                                final_conf = p3;
                            } else {
                                const float c3 = (p3 > 1.0e-6f) ? p3 : 1.0e-6f;
                                const float c2 = (best_p > 1.0e-6f) ? best_p : 1.0e-6f;
                                final_conf = std::pow(c3, w3) * std::pow(c2, 1.0f - w3);
                            }
                            accept = (final_conf >= s3_thresh_[best_k]);
                        }
                    }
                    if (accept) {
                        detected = best_k;
                        out_conf = final_conf;
                        cooldown_[best_k] = cooldown_len_[best_k];
                        probe_state_[best_k] = kStateIdle;
                        probe_hits_[best_k] = 0u;
                        probe_best_p_[best_k] = 0.0f;
                    }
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

    void update_ambient_floor_bucket() noexcept {
        const uint32_t n_valid = window_frames_;
        if (n_valid <= kAcousticSmooth) return;
        const uint32_t n_sm = n_valid - kAcousticSmooth + 1u;
        const uint32_t base_start = (mel_write_ + ring_frames_ - n_valid) % ring_frames_;
        float sorted_v[kMaxWindowFrames];
        float v_win = 0.0f;
        const float inv_sm = 1.0f / static_cast<float>(kAcousticSmooth);
        for (uint32_t i = 0u; i < n_valid; ++i) {
            const uint32_t idx = (base_start + i) % ring_frames_;
            v_win += voiced_ring_[idx];
            if (i >= kAcousticSmooth) {
                const uint32_t old_idx = (base_start + i - kAcousticSmooth) % ring_frames_;
                v_win -= voiced_ring_[old_idx];
            }
            if (i + 1u >= kAcousticSmooth) {
                sorted_v[i + 1u - kAcousticSmooth] = v_win * inv_sm;
            }
        }
        sort_small(sorted_v, n_sm);
        const uint32_t idx15 = ((n_sm - 1u) * 15u) / 100u;
        floor_buckets_[floor_bucket_idx_] = sorted_v[idx15];
        floor_bucket_idx_ = (floor_bucket_idx_ + 1u) % kFloorBuckets;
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
        const uint32_t base_start = (mel_write_ + ring_frames_ - n_valid) % ring_frames_;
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
            const uint32_t idx = (base_start + i) % ring_frames_;
            r_win += rms_ring_[idx];
            v_win += voiced_ring_[idx];
            hf_win += hf_ring_[idx];
            c_win += crest_ring_[idx];
            if (i >= kAcousticSmooth) {
                const uint32_t old_idx = (base_start + i - kAcousticSmooth) % ring_frames_;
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
        float v_floor = sorted_voiced[idx15];
        for (uint32_t b = 0u; b < kFloorBuckets; ++b) {
            if (floor_buckets_[b] < v_floor) v_floor = floor_buckets_[b];
        }

        constexpr float kEps = 1.0e-8f;
        if (rms_p95 < kMinSpeechRms) return false;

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
        const float tilt80 = act_tilts[idx_a80];
        const float crest80 = act_crests[idx_a80];
        if (tilt80 < kMinCoincidentTiltRatio) return false;
        if (crest80 < kMinVoicedCrest) return false;

        // When unmistakable harmonic speech fills a continuous-conversation window without pauses,
        // use relaxed modulation floor; steady broadband/fan/AC noise never satisfies tilt>=4 & crest>=3.8.
        const bool strong_harmonic_speech = (tilt80 >= 4.0f) && (crest80 >= 3.8f);
        const float min_peak_ratio = strong_harmonic_speech ? kMinVoicedSnrContSpeech : kMinVoicedSnrRatio;
        const float min_sust_ratio = strong_harmonic_speech ? kMinSustSnrContSpeech : kMinSustainedSnrRatio;
        if (v_p95 < min_peak_ratio * (v_floor + kEps)) return false;
        if (v_sust < min_sust_ratio * (v_floor + kEps)) return false;
        return true;
    }

    void extract_contiguous_window(int8_t* dst, uint32_t win_len) const noexcept {
        const uint32_t start = (mel_write_ + ring_frames_ - win_len) % ring_frames_;
        const uint32_t first_part = (start + win_len <= ring_frames_) ? win_len : (ring_frames_ - start);
        std::memcpy(dst, mel_ring_[start], first_part * kNMels);
        if (first_part < win_len) {
            std::memcpy(dst + first_part * kNMels, mel_ring_[0], (win_len - first_part) * kNMels);
        }
    }

    void extract_contiguous_dual_window(int8_t* dst, uint32_t win_len) const noexcept {
        // Per-band Cepstral Mean Subtraction (CMS) + Global Std over win_len x kNMels
        // Cancels stationary colored noise & mic EQ while preserving inter-band formant ratios!
        const uint32_t start = (mel_write_ + ring_frames_ - win_len) % ring_frames_;
        double band_sum[kNMels]{};
        for (uint32_t t = 0u; t < win_len; ++t) {
            const uint32_t src = (start + t) % ring_frames_;
            for (uint32_t m = 0u; m < kNMels; ++m) {
                band_sum[m] += static_cast<double>(log_mel_ring_[src][m]);
            }
        }
        double band_mean[kNMels]{};
        const double inv_t = 1.0 / static_cast<double>(win_len);
        for (uint32_t m = 0u; m < kNMels; ++m) {
            band_mean[m] = band_sum[m] * inv_t;
        }
        double var_sum = 0.0;
        for (uint32_t t = 0u; t < win_len; ++t) {
            const uint32_t src = (start + t) % ring_frames_;
            for (uint32_t m = 0u; m < kNMels; ++m) {
                const double d = static_cast<double>(log_mel_ring_[src][m]) - band_mean[m];
                var_sum += d * d;
            }
        }
        const uint32_t total = win_len * kNMels;
        const float inv_std = 1.0f / (static_cast<float>(std::sqrt(var_sum / static_cast<double>(total))) + 1.0e-5f);
        const float kScale46 = 4.0f / 6.0f;
        const float zp_f = static_cast<float>(input_zp_);

        for (uint32_t t = 0u; t < win_len; ++t) {
            const uint32_t src = (start + t) % ring_frames_;
            int8_t* row = dst + static_cast<size_t>(t) * (kNMels * 2u);
            std::memcpy(row, mel_ring_[src], kNMels);
            for (uint32_t m = 0u; m < kNMels; ++m) {
                const float norm = static_cast<float>(static_cast<double>(log_mel_ring_[src][m]) - band_mean[m]) * inv_std;
                float sc = (norm + 3.0f) * kScale46;
                if (sc < 0.0f) sc = 0.0f;
                if (sc > 4.0f) sc = 4.0f;
                int qi = static_cast<int>(std::nearbyint(sc * inv_input_scale_) + zp_f);
                if (qi < -128) qi = -128;
                if (qi > 127) qi = 127;
                row[kNMels + m] = static_cast<int8_t>(qi);
            }
        }
    }

    void extract_contiguous_triple_window(int8_t* dst, uint32_t win_len) const noexcept {
        // [PCEN(40) | Per-Band CMS Log-Mel(40) | 5-Frame Temporal Delta Log-Mel(40)] -> [win_len, 120]
        const uint32_t start = (mel_write_ + ring_frames_ - win_len) % ring_frames_;
        double band_sum[kNMels]{};
        for (uint32_t t = 0u; t < win_len; ++t) {
            const uint32_t src = (start + t) % ring_frames_;
            for (uint32_t m = 0u; m < kNMels; ++m) {
                band_sum[m] += static_cast<double>(log_mel_ring_[src][m]);
            }
        }
        double band_mean[kNMels]{};
        const double inv_t = 1.0 / static_cast<double>(win_len);
        for (uint32_t m = 0u; m < kNMels; ++m) {
            band_mean[m] = band_sum[m] * inv_t;
        }
        double var_sum = 0.0;
        double dvar_sum = 0.0;
        for (uint32_t t = 0u; t < win_len; ++t) {
            const uint32_t src = (start + t) % ring_frames_;
            const uint32_t tp = (t + 2u < win_len) ? (t + 2u) : (win_len - 1u);
            const uint32_t tm = (t >= 2u) ? (t - 2u) : 0u;
            const uint32_t src_p = (start + tp) % ring_frames_;
            const uint32_t src_m = (start + tm) % ring_frames_;
            for (uint32_t m = 0u; m < kNMels; ++m) {
                const double c = static_cast<double>(log_mel_ring_[src][m]) - band_mean[m];
                var_sum += c * c;
                const double d = 0.5 * (static_cast<double>(log_mel_ring_[src_p][m]) -
                                        static_cast<double>(log_mel_ring_[src_m][m]));
                dvar_sum += d * d;
            }
        }
        const uint32_t total = win_len * kNMels;
        const float inv_std = 1.0f / (static_cast<float>(std::sqrt(var_sum / static_cast<double>(total))) + 1.0e-5f);
        const float inv_dstd = 1.0f / (static_cast<float>(std::sqrt(dvar_sum / static_cast<double>(total))) + 1.0e-5f);
        const float kScale46 = 4.0f / 6.0f;
        const float zp_f = static_cast<float>(input_zp_);

        for (uint32_t t = 0u; t < win_len; ++t) {
            const uint32_t src = (start + t) % ring_frames_;
            const uint32_t tp = (t + 2u < win_len) ? (t + 2u) : (win_len - 1u);
            const uint32_t tm = (t >= 2u) ? (t - 2u) : 0u;
            const uint32_t src_p = (start + tp) % ring_frames_;
            const uint32_t src_m = (start + tm) % ring_frames_;
            int8_t* row = dst + static_cast<size_t>(t) * (kNMels * 3u);
            std::memcpy(row, mel_ring_[src], kNMels);
            for (uint32_t m = 0u; m < kNMels; ++m) {
                const float norm = static_cast<float>(static_cast<double>(log_mel_ring_[src][m]) - band_mean[m]) * inv_std;
                float sc = (norm + 3.0f) * kScale46;
                if (sc < 0.0f) sc = 0.0f;
                if (sc > 4.0f) sc = 4.0f;
                int qi = static_cast<int>(std::nearbyint(sc * inv_input_scale_) + zp_f);
                if (qi < -128) qi = -128;
                if (qi > 127) qi = 127;
                row[kNMels + m] = static_cast<int8_t>(qi);

                const float dnorm = static_cast<float>(
                    0.5 * (static_cast<double>(log_mel_ring_[src_p][m]) -
                           static_cast<double>(log_mel_ring_[src_m][m]))) * inv_dstd;
                float dsc = (dnorm + 3.0f) * kScale46;
                if (dsc < 0.0f) dsc = 0.0f;
                if (dsc > 4.0f) dsc = 4.0f;
                int dqi = static_cast<int>(std::nearbyint(dsc * inv_input_scale_) + zp_f);
                if (dqi < -128) dqi = -128;
                if (dqi > 127) dqi = 127;
                row[kNMels * 2u + m] = static_cast<int8_t>(dqi);
            }
        }
    }

    void extract_contiguous_pcm(int16_t* dst) const noexcept {
        const uint32_t first_part = pcm_ring_samples_ - pcm_write_;
        std::memcpy(dst, pcm_ring_ + pcm_write_, first_part * sizeof(int16_t));
        if (pcm_write_ > 0u) {
            std::memcpy(dst + first_part, pcm_ring_, pcm_write_ * sizeof(int16_t));
        }
    }

    static constexpr uint32_t kMaxPcmSamples = 32000u;

    const ModelView* model_ = nullptr;
    uint32_t num_kw_ = 4u;
    uint32_t window_frames_ = 150u;
    uint32_t ring_frames_ = 150u;
    uint32_t pcm_ring_samples_ = 0u;
    uint32_t pcm_write_ = 0u;
    int8_t input_zp_ = -128;
    float inv_input_scale_ = 255.0f / 4.0f;
    bool stage2_enabled_ = false;
    bool whisper_s3_enabled_ = false;
    uint64_t frame_tick_ = 0u;

    float s1_thresh_[kMaxKeywords]{};
    float s2_thresh_[kMaxKeywords]{};
    float s3_thresh_[kMaxKeywords]{};
    uint32_t smooth_len_[kMaxKeywords]{};
    uint32_t cooldown_len_[kMaxKeywords]{};

    uint32_t mel_write_ = 0u;
    alignas(64) int8_t mel_ring_[kMaxWindowFrames][kNMels]{};
    alignas(64) float log_mel_ring_[kMaxWindowFrames][kNMels]{};
    alignas(64) int8_t window_scratch_[kMaxWindowFrames * kNMels * 3u]{};
    alignas(64) int16_t pcm_ring_[kMaxPcmSamples]{};
    alignas(64) int16_t pcm_scratch_[kMaxPcmSamples]{};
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
    float floor_buckets_[kFloorBuckets]{};
    uint32_t floor_bucket_idx_ = 0u;
};

}  // namespace jaiwake
