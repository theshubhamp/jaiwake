#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>

namespace jaiwake {

/* Zero-allocation streaming 16 kHz -> 512-pt FFT -> 40-bin PCEN front-end.
 * Matches jaiwake/dsp.py:StreamingPCENFrontend.
 */
class StreamingPCENFrontend {
public:
    static constexpr int kSampleRate = 16000;
    static constexpr int kWinLength = 400;
    static constexpr int kHopLength = 160;
    static constexpr int kNFft = 512;
    static constexpr int kNBins = kNFft / 2 + 1;  // 257
    static constexpr int kNMels = 40;
    static constexpr int kMaxMelWeights = 600;    // sparse non-zero mel weights (~260 actual)

    void init(
        float input_scale,
        int32_t input_zp,
        float fmin = 60.0f,
        float fmax = 7600.0f,
        float pcen_s = 0.04f,
        float pcen_alpha = 0.98f,
        float pcen_delta = 2.0f,
        float pcen_eps = 1.0e-6f) noexcept {
        input_scale_ = input_scale;
        inv_input_scale_ = 1.0f / input_scale;
        input_zp_ = input_zp;
        pcen_s_ = pcen_s;
        pcen_one_minus_s_ = 1.0f - pcen_s;
        pcen_alpha_ = pcen_alpha;
        pcen_delta_ = pcen_delta;
        pcen_sqrt_delta_ = std::sqrt(pcen_delta);
        pcen_eps_ = pcen_eps;

        constexpr double kPi = 3.14159265358979323846;

        // Periodic Hann window + Parseval one-sided power-to-RMS^2 factor for bins 1..N/2-1
        double win_sq_sum = 0.0;
        for (int n = 0; n < kWinLength; ++n) {
            const double w = 0.5 * (1.0 - std::cos(2.0 * kPi * static_cast<double>(n) / kWinLength));
            window_[n] = static_cast<float>(w);
            win_sq_sum += w * w;
        }
        speech_rms_scale_ = static_cast<float>(2.0 / (static_cast<double>(kNFft) * win_sq_sum));

        // Precompute FFT bit-reversal & twiddle factors (N = 512 = 2^9)
        for (int i = 0; i < kNFft; ++i) {
            int rev = 0;
            int v = i;
            for (int b = 0; b < 9; ++b) {
                rev = (rev << 1) | (v & 1);
                v >>= 1;
            }
            bit_rev_[i] = static_cast<uint16_t>(rev);
        }
        for (int k = 0; k < kNFft / 2; ++k) {
            const double angle = -2.0 * kPi * static_cast<double>(k) / static_cast<double>(kNFft);
            tw_re_[k] = static_cast<float>(std::cos(angle));
            tw_im_[k] = static_cast<float>(std::sin(angle));
        }

        // Build sparse triangular HTK Mel filterbank with unit-sum bins
        auto hz_to_mel = [](double hz) { return 2595.0 * std::log10(1.0 + hz / 700.0); };
        auto mel_to_hz = [](double m) { return 700.0 * (std::pow(10.0, m / 2595.0) - 1.0); };

        const double mel_min = hz_to_mel(static_cast<double>(fmin));
        const double mel_max = hz_to_mel(static_cast<double>(fmax));
        double hz_pts[kNMels + 2];
        for (int i = 0; i < kNMels + 2; ++i) {
            const double frac = static_cast<double>(i) / static_cast<double>(kNMels + 1);
            hz_pts[i] = mel_to_hz(mel_min + frac * (mel_max - mel_min));
        }

        int w_cursor = 0;
        for (int m = 0; m < kNMels; ++m) {
            const double f_left = hz_pts[m];
            const double f_center = hz_pts[m + 1];
            const double f_right = hz_pts[m + 2];

            double row[kNBins];
            double row_sum = 0.0;
            int first = kNBins;
            int last = -1;
            for (int k = 0; k < kNBins; ++k) {
                const double f =
                    static_cast<double>(k) * (static_cast<double>(kSampleRate) / kNFft);
                double val = 0.0;
                if (f > f_left && f <= f_center) {
                    val = (f - f_left) / (f_center - f_left);
                } else if (f > f_center && f < f_right) {
                    val = (f_right - f) / (f_right - f_center);
                }
                row[k] = val;
                if (val > 0.0) {
                    row_sum += val;
                    if (first == kNBins) first = k;
                    last = k;
                }
            }

            mel_start_bin_[m] = static_cast<uint16_t>(first <= last ? first : 0);
            mel_bin_count_[m] = static_cast<uint16_t>(first <= last ? (last - first + 1) : 0);
            mel_weight_offset_[m] = static_cast<uint16_t>(w_cursor);
            for (int k = first; k <= last && w_cursor < kMaxMelWeights; ++k) {
                mel_weights_[w_cursor++] =
                    static_cast<float>(row_sum > 0.0 ? (row[k] / row_sum) : 0.0);
            }
        }

        reset();
    }

    void reset() noexcept {
        std::memset(pcm_buf_, 0, sizeof(pcm_buf_));
        std::memset(pcen_state_, 0, sizeof(pcen_state_));
        last_frame_rms_ = 0.0f;
        last_voiced_mag_ = 0.0f;
        last_hf_mag_ = 0.0f;
        last_voiced_crest_ = 0.0f;
        const float log_eps = std::log(1.0e-6f);
        for (int m = 0; m < kNMels; ++m) last_log_mel_[m] = log_eps;
    }

    float last_frame_rms() const noexcept { return last_frame_rms_; }
    float last_voiced_mag() const noexcept { return last_voiced_mag_; }
    float last_hf_mag() const noexcept { return last_hf_mag_; }
    float last_voiced_crest() const noexcept { return last_voiced_crest_; }
    const float* last_log_mel() const noexcept { return last_log_mel_; }

    void step_hop(const int16_t* hop160, float* out_pcen40, int8_t* out_s8_40) noexcept {
        // Shift PCM window by 160 samples
        std::memmove(pcm_buf_, pcm_buf_ + kHopLength, (kWinLength - kHopLength) * sizeof(float));
        constexpr float kInvPcm = 1.0f / 32768.0f;
        for (int i = 0; i < kHopLength; ++i) {
            pcm_buf_[kWinLength - kHopLength + i] = static_cast<float>(hop160[i]) * kInvPcm;
        }

        // Window + bit-reversed copy into FFT buffer
        alignas(64) float re[kNFft];
        alignas(64) float im[kNFft];
        for (int i = 0; i < kNFft; ++i) {
            const int src = bit_rev_[i];
            re[i] = (src < kWinLength) ? (pcm_buf_[src] * window_[src]) : 0.0f;
            im[i] = 0.0f;
        }

        // Iterative radix-2 Cooley-Tukey FFT (N = 512)
        for (int len = 2; len <= kNFft; len <<= 1) {
            const int half = len >> 1;
            const int step = kNFft / len;
            for (int i = 0; i < kNFft; i += len) {
                int tw_idx = 0;
                for (int j = 0; j < half; ++j) {
                    const float wr = tw_re_[tw_idx];
                    const float wi = tw_im_[tw_idx];
                    tw_idx += step;

                    const int u = i + j;
                    const int v = u + half;
                    const float tr = re[v] * wr - im[v] * wi;
                    const float ti = re[v] * wi + im[v] * wr;

                    re[v] = re[u] - tr;
                    im[v] = im[u] - ti;
                    re[u] += tr;
                    im[u] += ti;
                }
            }
        }

        // Magnitude spectrum (257 bins @ 31.25 Hz/bin)
        alignas(64) float mag[kNBins];
        for (int k = 0; k < kNBins; ++k) {
            mag[k] = std::sqrt(re[k] * re[k] + im[k] * im[k]);
        }

        // Band-limited speech stats for zero-overhead acoustic guard:
        //  - Speech RMS (219-3500 Hz, bins 7..112): ignores DC, 50/60/100/120 Hz hum, desk thumps, and >3.5 kHz hiss
        //  - Voiced band mean & spectral crest (219-1500 Hz, bins 7..48): harmonic vowel energy vs flat impulses
        //  - HF band mean (3500-7500 Hz, bins 112..240): coincident sibilant/broadband click energy
        float speech_pow = 0.0f;
        for (int k = 7; k <= 112; ++k) speech_pow += mag[k] * mag[k];
        last_frame_rms_ = std::sqrt(speech_pow * speech_rms_scale_ + 1.0e-12f);

        float v_sum = 0.0f;
        float v_max = 0.0f;
        for (int k = 7; k <= 48; ++k) {
            const float m = mag[k];
            v_sum += m;
            if (m > v_max) v_max = m;
        }
        last_voiced_mag_ = v_sum * (1.0f / 42.0f);
        last_voiced_crest_ = v_max / (last_voiced_mag_ + 1.0e-8f);

        float hf_sum = 0.0f;
        for (int k = 112; k <= 240; ++k) hf_sum += mag[k];
        last_hf_mag_ = hf_sum * (1.0f / 129.0f);

        // Sparse Mel filterbank + streaming PCEN + INT8 quantization
        for (int m = 0; m < kNMels; ++m) {
            const int start = mel_start_bin_[m];
            const int count = mel_bin_count_[m];
            const float* w = mel_weights_ + mel_weight_offset_[m];
            float mel_e = 0.0f;
            for (int j = 0; j < count; ++j) {
                mel_e += w[j] * mag[start + j];
            }
            last_log_mel_[m] = std::log(mel_e + 1.0e-6f);

            pcen_state_[m] = pcen_one_minus_s_ * pcen_state_[m] + pcen_s_ * mel_e;
            const float denom = std::pow(pcen_eps_ + pcen_state_[m], pcen_alpha_);
            const float pcen = std::sqrt(mel_e / denom + pcen_delta_) - pcen_sqrt_delta_;
            if (out_pcen40 != nullptr) {
                out_pcen40[m] = pcen;
            }
            if (out_s8_40 != nullptr) {
                const float qf = std::nearbyint(pcen * inv_input_scale_) +
                                 static_cast<float>(input_zp_);
                int qi = static_cast<int>(qf);
                if (qi < -128) qi = -128;
                if (qi > 127) qi = 127;
                out_s8_40[m] = static_cast<int8_t>(qi);
            }
        }
    }

private:
    float input_scale_ = 4.0f / 255.0f;
    float inv_input_scale_ = 255.0f / 4.0f;
    int32_t input_zp_ = -128;

    float pcen_s_ = 0.04f;
    float pcen_one_minus_s_ = 0.96f;
    float pcen_alpha_ = 0.98f;
    float pcen_delta_ = 2.0f;
    float pcen_sqrt_delta_ = 1.41421356f;
    float pcen_eps_ = 1.0e-6f;

    alignas(64) float window_[kWinLength]{};
    uint16_t bit_rev_[kNFft]{};
    alignas(64) float tw_re_[kNFft / 2]{};
    alignas(64) float tw_im_[kNFft / 2]{};

    uint16_t mel_start_bin_[kNMels]{};
    uint16_t mel_bin_count_[kNMels]{};
    uint16_t mel_weight_offset_[kNMels]{};
    alignas(64) float mel_weights_[kMaxMelWeights]{};

    alignas(64) float pcm_buf_[kWinLength]{};
    alignas(64) float pcen_state_[kNMels]{};
    float speech_rms_scale_ = 0.0f;
    float last_frame_rms_ = 0.0f;
    float last_voiced_mag_ = 0.0f;
    float last_hf_mag_ = 0.0f;
    float last_voiced_crest_ = 0.0f;
    alignas(64) float last_log_mel_[kNMels]{};
};

}  // namespace jaiwake
