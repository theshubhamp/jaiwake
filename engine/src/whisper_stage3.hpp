#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>

#include "format.hpp"
#include "kernels.hpp"

namespace jaiwake {

/* Pure C++20 ARMv8.2-SDOT Whisper-Tiny Stage-3 Deep Phonetic Verifier (2.00 s raw PCM16 -> 4 logits).
 * - Zero external dependencies, zero heap allocations during inference.
 * - Uses dynamic per-token INT8 activations x per-channel INT8 weights (W8A8 vdotq_s32 SDOT)
 *   for 100% of Conv1d & Linear projections, keeping LayerNorm/GELU/Attention in exact float32.
 * - Runs strictly when Stage-2 confirms a wake candidate (~5-15x/day -> 0.00% idle CPU).
 */
class WhisperStage3Runner {
public:
    static constexpr uint32_t kSampleRate = 16000u;
    static constexpr uint32_t kNfft = 400u;
    static constexpr uint32_t kHop = 160u;
    static constexpr uint32_t kNBins = 201u;
    static constexpr uint32_t kNMels = 80u;
    static constexpr uint32_t kMaxFrames = 200u;
    static constexpr uint32_t kMaxTokens = 100u;
    static constexpr uint32_t kMaxDim = 384u;
    static constexpr uint32_t kMaxFfn = 1536u;
    static constexpr uint32_t kMaxHeadProj = 128u;
    static constexpr uint32_t kMaxFc1 = 256u;
    static constexpr uint32_t kMaxInPad = 2560u;

    bool init(const ModelView* model) noexcept {
        if (model == nullptr || !model->has_whisper_stage3) return false;
        const auto& h = model->ws3_hdr;
        if (h.n_layers == 0u || h.n_layers > kMaxWhisperLayers) return false;
        if (h.d_model == 0u || h.d_model > kMaxDim) return false;
        if (h.ffn_dim == 0u || h.ffn_dim > kMaxFfn) return false;
        if (h.n_frames == 0u || h.n_frames > kMaxFrames) return false;
        if (h.head_proj_dim == 0u || h.head_proj_dim > kMaxHeadProj) return false;
        if (h.fc1_dim == 0u || h.fc1_dim > kMaxFc1) return false;
        if (h.n_heads == 0u || (h.d_model % h.n_heads) != 0u) return false;

        model_ = model;
        init_dsp_tables();
        return true;
    }

    uint32_t window_samples() const noexcept {
        return (model_ != nullptr) ? (model_->ws3_hdr.n_frames * kHop) : 32000u;
    }

    /* Compute Whisper 80-mel spectrogram from 2.00 s (32,000) PCM16 samples and run Transformer. */
    bool run_pcm16(const int16_t* pcm_32000, float* out_logits4) noexcept {
        if (model_ == nullptr || pcm_32000 == nullptr || out_logits4 == nullptr) return false;
        compute_whisper_logmel(pcm_32000);
        return run_mel80(mel80_, out_logits4);
    }

    /* Run Transformer directly on precomputed [n_frames, 80] Whisper log-mel (for parity tests). */
    bool run_mel80(const float* mel_tx80, float* out_logits4) noexcept {
        if (model_ == nullptr || mel_tx80 == nullptr || out_logits4 == nullptr) return false;
        const auto& h = model_->ws3_hdr;
        const uint32_t T = h.n_frames;       // 200
        const uint32_t T_tok = (T + 1u) / 2u;  // 100
        const uint32_t D = h.d_model;        // 384
        const uint32_t FFN = h.ffn_dim;      // 1536
        const uint32_t H = h.n_heads;        // 6
        const uint32_t HD = D / H;           // 64

        // 1. Conv1 (80 -> 384, k=3, pad=1, s=1) + GELU -> c1_out_[200][384]
        alignas(64) float patch[kMaxInPad]{};
        for (uint32_t t = 0; t < T; ++t) {
            for (int dt = -1; dt <= 1; ++dt) {
                const int ti = static_cast<int>(t) + dt;
                float* dst = patch + static_cast<size_t>(dt + 1) * kNMels;
                if (ti >= 0 && ti < static_cast<int>(T)) {
                    std::memcpy(dst, mel_tx80 + static_cast<size_t>(ti) * kNMels, kNMels * sizeof(float));
                } else {
                    std::memset(dst, 0, kNMels * sizeof(float));
                }
            }
            float* out_row = c1_out_ + static_cast<size_t>(t) * D;
            w8a8_linear_row(model_->ws3_conv1, patch, out_row);
            for (uint32_t d = 0; d < D; ++d) out_row[d] = gelu(out_row[d]);
        }

        // 2. Conv2 (384 -> 384, k=3, pad=1, s=2) + GELU + pos_embed -> x_[100][384]
        for (uint32_t t = 0; t < T_tok; ++t) {
            const int center = static_cast<int>(t * 2u);
            for (int dt = -1; dt <= 1; ++dt) {
                const int ti = center + dt;
                float* dst = patch + static_cast<size_t>(dt + 1) * D;
                if (ti >= 0 && ti < static_cast<int>(T)) {
                    std::memcpy(dst, c1_out_ + static_cast<size_t>(ti) * D, D * sizeof(float));
                } else {
                    std::memset(dst, 0, D * sizeof(float));
                }
            }
            float* out_row = x_ + static_cast<size_t>(t) * D;
            w8a8_linear_row(model_->ws3_conv2, patch, out_row);
            const float* pos_row = model_->ws3_pos_embed + static_cast<size_t>(t) * D;
            for (uint32_t d = 0; d < D; ++d) {
                out_row[d] = gelu(out_row[d]) + pos_row[d];
            }
        }

        // 3. N Transformer Encoder Layers (Pre-LN)
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(HD));
        for (uint32_t l = 0; l < h.n_layers; ++l) {
            const auto& ly = model_->ws3_layers[l];

            // Self-Attention: LN1 -> batched 4x4 SDOT Q, K, V
            for (uint32_t t = 0; t < T_tok; ++t) {
                layer_norm_row(x_ + static_cast<size_t>(t) * D, ly.ln1, ln_buf_ + static_cast<size_t>(t) * D);
            }
            w8a8_linear_batch(ly.q_proj, ln_buf_, T_tok, q_);
            w8a8_linear_batch(ly.k_proj, ln_buf_, T_tok, k_);
            w8a8_linear_batch(ly.v_proj, ln_buf_, T_tok, v_);

            // Multi-head scaled dot-product attention
            alignas(64) float scores[kMaxTokens]{};
            for (uint32_t hd = 0; hd < H; ++hd) {
                const uint32_t off = hd * HD;
                for (uint32_t i = 0; i < T_tok; ++i) {
                    const float* qi = q_ + static_cast<size_t>(i) * D + off;
                    float mx = -1.0e30f;
                    for (uint32_t j = 0; j < T_tok; ++j) {
                        const float* kj = k_ + static_cast<size_t>(j) * D + off;
                        float dot = 0.0f;
                        for (uint32_t d = 0; d < HD; ++d) dot += qi[d] * kj[d];
                        const float sc = dot * attn_scale;
                        scores[j] = sc;
                        if (sc > mx) mx = sc;
                    }
                    float sum_e = 0.0f;
                    for (uint32_t j = 0; j < T_tok; ++j) {
                        scores[j] = std::exp(scores[j] - mx);
                        sum_e += scores[j];
                    }
                    const float inv_s = 1.0f / sum_e;
                    for (uint32_t j = 0; j < T_tok; ++j) scores[j] *= inv_s;

                    float* ci = ctx_ + static_cast<size_t>(i) * D + off;
                    std::memset(ci, 0, HD * sizeof(float));
                    for (uint32_t j = 0; j < T_tok; ++j) {
                        const float w = scores[j];
                        const float* vj = v_ + static_cast<size_t>(j) * D + off;
                        for (uint32_t d = 0; d < HD; ++d) ci[d] += w * vj[d];
                    }
                }
            }

            // out_proj (batched 4x4 SDOT) + residual
            w8a8_linear_batch(ly.out_proj, ctx_, T_tok, ln_buf_);
            for (uint32_t i = 0; i < T_tok * D; ++i) x_[i] += ln_buf_[i];

            // FFN: LN2 -> batched fc1 -> GELU -> batched fc2 + residual
            for (uint32_t t = 0; t < T_tok; ++t) {
                layer_norm_row(x_ + static_cast<size_t>(t) * D, ly.ln2, ln_buf_ + static_cast<size_t>(t) * D);
            }
            w8a8_linear_batch(ly.fc1, ln_buf_, T_tok, ffn_buf_);
            for (uint32_t i = 0; i < T_tok * FFN; ++i) ffn_buf_[i] = gelu(ffn_buf_[i]);
            w8a8_linear_batch(ly.fc2, ffn_buf_, T_tok, ln_buf_);
            for (uint32_t i = 0; i < T_tok * D; ++i) x_[i] += ln_buf_[i];
        }

        // 4. Final encoder LayerNorm + 2x avg_pool (T=100 -> 50) + head_proj -> head_ln -> GELU
        const uint32_t T50 = T_tok / 2u;  // 50
        const uint32_t HP = h.head_proj_dim;  // 128
        for (uint32_t t = 0; t < T_tok; ++t) {
            layer_norm_row(x_ + static_cast<size_t>(t) * D, model_->ws3_enc_ln, ln_buf_ + static_cast<size_t>(t) * D);
        }
        alignas(64) float avg_row[kMaxDim]{};
        alignas(64) float hp_raw[kMaxHeadProj]{};
        for (uint32_t t = 0; t < T50; ++t) {
            const float* r0 = ln_buf_ + static_cast<size_t>(t * 2u) * D;
            const float* r1 = ln_buf_ + static_cast<size_t>(t * 2u + 1u) * D;
            for (uint32_t d = 0; d < D; ++d) avg_row[d] = 0.5f * (r0[d] + r1[d]);
            w8a8_linear_row(model_->ws3_head_proj, avg_row, hp_raw);
            float* zrow = z50_ + static_cast<size_t>(t) * HP;
            layer_norm_row(hp_raw, model_->ws3_head_ln, zrow);
            for (uint32_t c = 0; c < HP; ++c) zrow[c] = gelu(zrow[c]);
        }

        // 5. 10-zone fine phoneme-order pyramid (mean + max) -> [10 * 2 * 128 = 2560]
        const uint32_t cuts[9] = {
            (T50 * 12u) / 50u, (T50 * 20u) / 50u, (T50 * 24u) / 50u,
            (T50 * 28u) / 50u, (T50 * 32u) / 50u, (T50 * 36u) / 50u,
            (T50 * 40u) / 50u, (T50 * 43u) / 50u, (T50 * 46u) / 50u,
        };
        uint32_t z_s[10]{0u, cuts[0], cuts[1], cuts[2], cuts[3], cuts[4], cuts[5], cuts[6], cuts[7], cuts[8]};
        uint32_t z_e[10]{cuts[0], cuts[1], cuts[2], cuts[3], cuts[4], cuts[5], cuts[6], cuts[7], cuts[8], T50};

        alignas(64) float pooled[kMaxInPad]{};
        uint32_t poff = 0u;
        for (uint32_t z = 0; z < 10u; ++z) {
            const uint32_t s = z_s[z];
            const uint32_t e = z_e[z];
            const float inv_len = 1.0f / static_cast<float>(e - s);
            for (uint32_t c = 0; c < HP; ++c) {
                float sum = 0.0f;
                float mx = -1.0e30f;
                for (uint32_t t = s; t < e; ++t) {
                    const float v = z50_[static_cast<size_t>(t) * HP + c];
                    sum += v;
                    if (v > mx) mx = v;
                }
                pooled[poff + c] = sum * inv_len;
                pooled[poff + HP + c] = mx;
            }
            poff += 2u * HP;
        }

        // 6. fc1 -> fc1_ln -> GELU -> fc2 -> out_logits4
        alignas(64) float fc1_raw[kMaxFc1]{};
        alignas(64) float fc1_out[kMaxFc1]{};
        w8a8_linear_row(model_->ws3_fc1, pooled, fc1_raw);
        layer_norm_row(fc1_raw, model_->ws3_fc1_ln, fc1_out);
        for (uint32_t i = 0; i < h.fc1_dim; ++i) fc1_out[i] = gelu(fc1_out[i]);
        w8a8_linear_row(model_->ws3_fc2, fc1_out, out_logits4);
        return true;
    }

private:
    static inline float gelu(float x) noexcept {
        return 0.5f * x * (1.0f + std::erff(x * 0.7071067811865475244f));
    }

    static inline void layer_norm_row(const float* x, const LayerNormView& ln, float* out) noexcept {
        const uint32_t D = ln.dim;
        float mean = 0.0f;
        for (uint32_t i = 0; i < D; ++i) mean += x[i];
        mean /= static_cast<float>(D);
        float var = 0.0f;
        for (uint32_t i = 0; i < D; ++i) {
            const float d = x[i] - mean;
            var += d * d;
        }
        const float inv_std = 1.0f / std::sqrt(var / static_cast<float>(D) + 1.0e-5f);
        for (uint32_t i = 0; i < D; ++i) {
            out[i] = (x[i] - mean) * inv_std * ln.gamma[i] + ln.beta[i];
        }
    }

    void w8a8_linear_batch(const W8LinearView& layer, const float* x_mat, uint32_t n_rows, float* out_mat) noexcept {
        const uint32_t in_ch = layer.hdr.in_ch * layer.hdr.kernel;
        const uint32_t in_pad = layer.hdr.in_ch_padded;
        const uint32_t out_ch = layer.hdr.out_ch;

        // Quantize all n_rows once into contiguous xq_batch_
        for (uint32_t r = 0; r < n_rows; ++r) {
            const float* xr = x_mat + static_cast<size_t>(r) * in_ch;
            float max_abs = 0.0f;
            for (uint32_t i = 0; i < in_ch; ++i) {
                const float a = std::fabs(xr[i]);
                if (a > max_abs) max_abs = a;
            }
            x_scales_[r] = (max_abs > 1.0e-8f) ? (max_abs / 127.0f) : 1.0f;
            const float inv_x = (max_abs > 1.0e-8f) ? (127.0f / max_abs) : 0.0f;
            int8_t* xqr = xq_batch_ + static_cast<size_t>(r) * in_pad;
            for (uint32_t i = 0; i < in_ch; ++i) {
                int q = static_cast<int>(std::nearbyint(xr[i] * inv_x));
                if (q < -127) q = -127;
                if (q > 127) q = 127;
                xqr[i] = static_cast<int8_t>(q);
            }
            if (in_pad > in_ch) std::memset(xqr + in_ch, 0, in_pad - in_ch);
        }

        const int8_t* W = layer.weights;
        const float* ws = layer.w_scale;
        const float* b = layer.bias;

#if defined(__ARM_FEATURE_DOTPROD) && defined(__ARM_NEON)
        // 4-token x 4-output-channel register-tiled ARMv8.2-SDOT GEMM (4x fewer weight loads!)
        uint32_t r = 0u;
        for (; r + 4u <= n_rows; r += 4u) {
            const int8_t* x0 = xq_batch_ + static_cast<size_t>(r + 0u) * in_pad;
            const int8_t* x1 = xq_batch_ + static_cast<size_t>(r + 1u) * in_pad;
            const int8_t* x2 = xq_batch_ + static_cast<size_t>(r + 2u) * in_pad;
            const int8_t* x3 = xq_batch_ + static_cast<size_t>(r + 3u) * in_pad;
            const float sx0 = x_scales_[r + 0u], sx1 = x_scales_[r + 1u], sx2 = x_scales_[r + 2u], sx3 = x_scales_[r + 3u];
            float* o0 = out_mat + static_cast<size_t>(r + 0u) * out_ch;
            float* o1 = out_mat + static_cast<size_t>(r + 1u) * out_ch;
            float* o2 = out_mat + static_cast<size_t>(r + 2u) * out_ch;
            float* o3 = out_mat + static_cast<size_t>(r + 3u) * out_ch;

            uint32_t oc = 0u;
            for (; oc + 4u <= out_ch; oc += 4u) {
                const int8_t* w0 = W + static_cast<size_t>(oc + 0u) * in_pad;
                const int8_t* w1 = W + static_cast<size_t>(oc + 1u) * in_pad;
                const int8_t* w2 = W + static_cast<size_t>(oc + 2u) * in_pad;
                const int8_t* w3 = W + static_cast<size_t>(oc + 3u) * in_pad;
                int32x4_t c00 = vdupq_n_s32(0), c01 = vdupq_n_s32(0), c02 = vdupq_n_s32(0), c03 = vdupq_n_s32(0);
                int32x4_t c10 = vdupq_n_s32(0), c11 = vdupq_n_s32(0), c12 = vdupq_n_s32(0), c13 = vdupq_n_s32(0);
                int32x4_t c20 = vdupq_n_s32(0), c21 = vdupq_n_s32(0), c22 = vdupq_n_s32(0), c23 = vdupq_n_s32(0);
                int32x4_t c30 = vdupq_n_s32(0), c31 = vdupq_n_s32(0), c32 = vdupq_n_s32(0), c33 = vdupq_n_s32(0);
                for (uint32_t i = 0; i < in_pad; i += 16u) {
                    const int8x16_t vw0 = vld1q_s8(w0 + i);
                    const int8x16_t vw1 = vld1q_s8(w1 + i);
                    const int8x16_t vw2 = vld1q_s8(w2 + i);
                    const int8x16_t vw3 = vld1q_s8(w3 + i);
                    const int8x16_t vx0 = vld1q_s8(x0 + i);
                    c00 = vdotq_s32(c00, vw0, vx0); c01 = vdotq_s32(c01, vw1, vx0);
                    c02 = vdotq_s32(c02, vw2, vx0); c03 = vdotq_s32(c03, vw3, vx0);
                    const int8x16_t vx1 = vld1q_s8(x1 + i);
                    c10 = vdotq_s32(c10, vw0, vx1); c11 = vdotq_s32(c11, vw1, vx1);
                    c12 = vdotq_s32(c12, vw2, vx1); c13 = vdotq_s32(c13, vw3, vx1);
                    const int8x16_t vx2 = vld1q_s8(x2 + i);
                    c20 = vdotq_s32(c20, vw0, vx2); c21 = vdotq_s32(c21, vw1, vx2);
                    c22 = vdotq_s32(c22, vw2, vx2); c23 = vdotq_s32(c23, vw3, vx2);
                    const int8x16_t vx3 = vld1q_s8(x3 + i);
                    c30 = vdotq_s32(c30, vw0, vx3); c31 = vdotq_s32(c31, vw1, vx3);
                    c32 = vdotq_s32(c32, vw2, vx3); c33 = vdotq_s32(c33, vw3, vx3);
                }
                const float b0 = b ? b[oc + 0u] : 0.0f, b1 = b ? b[oc + 1u] : 0.0f;
                const float b2 = b ? b[oc + 2u] : 0.0f, b3 = b ? b[oc + 3u] : 0.0f;
                const float ws0 = ws[oc + 0u], ws1 = ws[oc + 1u], ws2 = ws[oc + 2u], ws3 = ws[oc + 3u];
                o0[oc+0u] = static_cast<float>(vaddvq_s32(c00)) * (sx0 * ws0) + b0;
                o0[oc+1u] = static_cast<float>(vaddvq_s32(c01)) * (sx0 * ws1) + b1;
                o0[oc+2u] = static_cast<float>(vaddvq_s32(c02)) * (sx0 * ws2) + b2;
                o0[oc+3u] = static_cast<float>(vaddvq_s32(c03)) * (sx0 * ws3) + b3;
                o1[oc+0u] = static_cast<float>(vaddvq_s32(c10)) * (sx1 * ws0) + b0;
                o1[oc+1u] = static_cast<float>(vaddvq_s32(c11)) * (sx1 * ws1) + b1;
                o1[oc+2u] = static_cast<float>(vaddvq_s32(c12)) * (sx1 * ws2) + b2;
                o1[oc+3u] = static_cast<float>(vaddvq_s32(c13)) * (sx1 * ws3) + b3;
                o2[oc+0u] = static_cast<float>(vaddvq_s32(c20)) * (sx2 * ws0) + b0;
                o2[oc+1u] = static_cast<float>(vaddvq_s32(c21)) * (sx2 * ws1) + b1;
                o2[oc+2u] = static_cast<float>(vaddvq_s32(c22)) * (sx2 * ws2) + b2;
                o2[oc+3u] = static_cast<float>(vaddvq_s32(c23)) * (sx2 * ws3) + b3;
                o3[oc+0u] = static_cast<float>(vaddvq_s32(c30)) * (sx3 * ws0) + b0;
                o3[oc+1u] = static_cast<float>(vaddvq_s32(c31)) * (sx3 * ws1) + b1;
                o3[oc+2u] = static_cast<float>(vaddvq_s32(c32)) * (sx3 * ws2) + b2;
                o3[oc+3u] = static_cast<float>(vaddvq_s32(c33)) * (sx3 * ws3) + b3;
            }
            for (; oc < out_ch; ++oc) {
                for (uint32_t dr = 0; dr < 4u; ++dr) {
                    w8a8_linear_row(layer, x_mat + static_cast<size_t>(r + dr) * in_ch, out_mat + static_cast<size_t>(r + dr) * out_ch);
                }
                break;
            }
        }
        for (; r < n_rows; ++r) {
            w8a8_linear_row(layer, x_mat + static_cast<size_t>(r) * in_ch, out_mat + static_cast<size_t>(r) * out_ch);
        }
#else
        for (uint32_t r = 0; r < n_rows; ++r) {
            w8a8_linear_row(layer, x_mat + static_cast<size_t>(r) * in_ch, out_mat + static_cast<size_t>(r) * out_ch);
        }
#endif
    }

    static inline void w8a8_linear_row(const W8LinearView& layer, const float* x, float* out) noexcept {
        const uint32_t in_ch = layer.hdr.in_ch * layer.hdr.kernel;
        const uint32_t in_pad = layer.hdr.in_ch_padded;
        const uint32_t out_ch = layer.hdr.out_ch;

        float max_abs = 0.0f;
        for (uint32_t i = 0; i < in_ch; ++i) {
            const float a = std::fabs(x[i]);
            if (a > max_abs) max_abs = a;
        }
        alignas(64) int8_t xq[kMaxInPad];
        const float x_scale = (max_abs > 1.0e-8f) ? (max_abs / 127.0f) : 1.0f;
        const float inv_x = (max_abs > 1.0e-8f) ? (127.0f / max_abs) : 0.0f;
        for (uint32_t i = 0; i < in_ch; ++i) {
            int q = static_cast<int>(std::nearbyint(x[i] * inv_x));
            if (q < -127) q = -127;
            if (q > 127) q = 127;
            xq[i] = static_cast<int8_t>(q);
        }
        if (in_pad > in_ch) {
            std::memset(xq + in_ch, 0, in_pad - in_ch);
        }

        const int8_t* W = layer.weights;
        const float* ws = layer.w_scale;
        const float* b = layer.bias;
        uint32_t oc = 0u;

#if defined(__ARM_FEATURE_DOTPROD) && defined(__ARM_NEON)
        // 4-output-row unrolled ARMv8.2-SDOT GEMV: amortizes xq loads 4x!
        for (; oc + 4u <= out_ch; oc += 4u) {
            const int8_t* w0 = W + static_cast<size_t>(oc + 0u) * in_pad;
            const int8_t* w1 = W + static_cast<size_t>(oc + 1u) * in_pad;
            const int8_t* w2 = W + static_cast<size_t>(oc + 2u) * in_pad;
            const int8_t* w3 = W + static_cast<size_t>(oc + 3u) * in_pad;
            int32x4_t a0 = vdupq_n_s32(0);
            int32x4_t a1 = vdupq_n_s32(0);
            int32x4_t a2 = vdupq_n_s32(0);
            int32x4_t a3 = vdupq_n_s32(0);
            for (uint32_t i = 0; i < in_pad; i += 16u) {
                const int8x16_t vx = vld1q_s8(xq + i);
                a0 = vdotq_s32(a0, vld1q_s8(w0 + i), vx);
                a1 = vdotq_s32(a1, vld1q_s8(w1 + i), vx);
                a2 = vdotq_s32(a2, vld1q_s8(w2 + i), vx);
                a3 = vdotq_s32(a3, vld1q_s8(w3 + i), vx);
            }
            const int32_t s0 = vaddvq_s32(a0);
            const int32_t s1 = vaddvq_s32(a1);
            const int32_t s2 = vaddvq_s32(a2);
            const int32_t s3 = vaddvq_s32(a3);
            out[oc + 0u] = static_cast<float>(s0) * (x_scale * ws[oc + 0u]) + (b ? b[oc + 0u] : 0.0f);
            out[oc + 1u] = static_cast<float>(s1) * (x_scale * ws[oc + 1u]) + (b ? b[oc + 1u] : 0.0f);
            out[oc + 2u] = static_cast<float>(s2) * (x_scale * ws[oc + 2u]) + (b ? b[oc + 2u] : 0.0f);
            out[oc + 3u] = static_cast<float>(s3) * (x_scale * ws[oc + 3u]) + (b ? b[oc + 3u] : 0.0f);
        }
#endif
        for (; oc < out_ch; ++oc) {
            const int8_t* wr = W + static_cast<size_t>(oc) * in_pad;
            int32_t acc = 0;
#if defined(__ARM_FEATURE_DOTPROD) && defined(__ARM_NEON)
            int32x4_t va = vdupq_n_s32(0);
            for (uint32_t i = 0; i < in_pad; i += 16u) {
                va = vdotq_s32(va, vld1q_s8(wr + i), vld1q_s8(xq + i));
            }
            acc = vaddvq_s32(va);
#else
            for (uint32_t i = 0; i < in_pad; ++i) {
                acc += static_cast<int32_t>(wr[i]) * static_cast<int32_t>(xq[i]);
            }
#endif
            out[oc] = static_cast<float>(acc) * (x_scale * ws[oc]) + (b ? b[oc] : 0.0f);
        }
    }

    static double hz_to_slaney_mel(double f) noexcept {
        constexpr double f_sp = 200.0 / 3.0;
        constexpr double min_log_hz = 1000.0;
        constexpr double min_log_mel = min_log_hz / f_sp;
        const double logstep = std::log(6.4) / 27.0;
        return (f >= min_log_hz) ? (min_log_mel + std::log(f / min_log_hz) / logstep) : (f / f_sp);
    }

    static double slaney_mel_to_hz(double m) noexcept {
        constexpr double f_sp = 200.0 / 3.0;
        constexpr double min_log_hz = 1000.0;
        constexpr double min_log_mel = min_log_hz / f_sp;
        const double logstep = std::log(6.4) / 27.0;
        return (m >= min_log_mel) ? (min_log_hz * std::exp(logstep * (m - min_log_mel))) : (f_sp * m);
    }

    void init_dsp_tables() noexcept {
        if (tables_init_) return;
        constexpr double kPi = 3.14159265358979323846;
        // Periodic Hann window matching torch.hann_window(400)
        for (uint32_t n = 0; n < kNfft; ++n) {
            hann_[n] = static_cast<float>(0.5 * (1.0 - std::cos(2.0 * kPi * static_cast<double>(n) / static_cast<double>(kNfft))));
        }
        // Precompute 20x20 Cooley-Tukey tables for exact N=400 DFT!
        for (uint32_t a = 0; a < 20u; ++a) {
            for (uint32_t b = 0; b < 20u; ++b) {
                const double ang20 = -2.0 * kPi * static_cast<double>(a * b) / 20.0;
                dft20_c_[a][b] = static_cast<float>(std::cos(ang20));
                dft20_s_[a][b] = static_cast<float>(std::sin(ang20));
                const double ang400 = -2.0 * kPi * static_cast<double>(a * b) / 400.0;
                twid_c_[a][b] = static_cast<float>(std::cos(ang400));
                twid_s_[a][b] = static_cast<float>(std::sin(ang400));
            }
        }
        // Precompute exact Slaney 80x201 mel filterbank matching Whisper
        double mel_pts[kNMels + 2u];
        const double m_lo = hz_to_slaney_mel(0.0);
        const double m_hi = hz_to_slaney_mel(static_cast<double>(kSampleRate) * 0.5);
        for (uint32_t i = 0; i < kNMels + 2u; ++i) {
            mel_pts[i] = slaney_mel_to_hz(m_lo + (m_hi - m_lo) * static_cast<double>(i) / static_cast<double>(kNMels + 1u));
        }
        for (uint32_t m = 0; m < kNMels; ++m) {
            const double enorm = 2.0 / (mel_pts[m + 2u] - mel_pts[m]);
            uint32_t b_start = kNBins;
            uint32_t b_end = 0u;
            for (uint32_t k = 0; k < kNBins; ++k) {
                const double f = static_cast<double>(k) * (static_cast<double>(kSampleRate) * 0.5) / static_cast<double>(kNBins - 1u);
                const double lower = (f - mel_pts[m]) / (mel_pts[m + 1u] - mel_pts[m]);
                const double upper = (mel_pts[m + 2u] - f) / (mel_pts[m + 2u] - mel_pts[m + 1u]);
                const double v = (lower < upper ? lower : upper);
                const float w = (v > 0.0) ? static_cast<float>(v * enorm) : 0.0f;
                mel_fb_[m][k] = w;
                if (w > 0.0f) {
                    if (k < b_start) b_start = k;
                    if (k + 1u > b_end) b_end = k + 1u;
                }
            }
            mel_bin_start_[m] = b_start;
            mel_bin_end_[m] = b_end;
        }
        tables_init_ = true;
    }

    void compute_whisper_logmel(const int16_t* pcm) noexcept {
        const uint32_t n_frames = model_->ws3_hdr.n_frames;  // 200
        const int n_samp = static_cast<int>(n_frames * kHop);  // 32000
        constexpr int half = static_cast<int>(kNfft / 2u);     // 200
        constexpr float inv32768 = 1.0f / 32768.0f;

        float frame[kNfft];
        float g_re[20][20];
        float g_im[20][20];
        float power[kNBins];
        float global_max = -1.0e30f;

        for (uint32_t t = 0; t < n_frames; ++t) {
            const int center = static_cast<int>(t * kHop);
            for (uint32_t n = 0; n < kNfft; ++n) {
                int idx = center - half + static_cast<int>(n);
                // Exact PyTorch reflect padding
                if (idx < 0) idx = -idx;
                if (idx >= n_samp) idx = 2 * n_samp - 2 - idx;
                frame[n] = static_cast<float>(pcm[idx]) * inv32768 * hann_[n];
            }

            // Stage 1 of 20x20 Cooley-Tukey FFT: 20 real DFTs of length 20
            // x[20*n2 + n1] -> G[k1][n1] = sum_{n2=0..19} x[20*n2 + n1] * W20^{k1*n2}
            for (uint32_t n1 = 0; n1 < 20u; ++n1) {
                for (uint32_t k1 = 0; k1 < 20u; ++k1) {
                    float re = 0.0f;
                    float im = 0.0f;
                    const float* tc = dft20_c_[k1];
                    const float* ts = dft20_s_[k1];
                    for (uint32_t n2 = 0; n2 < 20u; ++n2) {
                        const float xv = frame[20u * n2 + n1];
                        re += xv * tc[n2];
                        im += xv * ts[n2];
                    }
                    // Multiply by twiddle W400^{k1 * n1}
                    const float wc = twid_c_[k1][n1];
                    const float ws = twid_s_[k1][n1];
                    g_re[k1][n1] = re * wc - im * ws;
                    g_im[k1][n1] = re * ws + im * wc;
                }
            }

            // Stage 2: X[20*k2 + k1] = sum_{n1=0..19} G[k1][n1] * W20^{k2*n1} for k = 0..200
            for (uint32_t k = 0; k < kNBins; ++k) {
                const uint32_t k2 = k / 20u;
                const uint32_t k1 = k % 20u;
                const float* gr = g_re[k1];
                const float* gi = g_im[k1];
                const float* tc = dft20_c_[k2];
                const float* ts = dft20_s_[k2];
                float re = 0.0f;
                float im = 0.0f;
                for (uint32_t n1 = 0; n1 < 20u; ++n1) {
                    re += gr[n1] * tc[n1] - gi[n1] * ts[n1];
                    im += gr[n1] * ts[n1] + gi[n1] * tc[n1];
                }
                power[k] = re * re + im * im;
            }

            // Sparse 80-mel dot product + log10
            float* dst = mel80_ + static_cast<size_t>(t) * kNMels;
            for (uint32_t m = 0; m < kNMels; ++m) {
                float acc = 0.0f;
                const float* fb = mel_fb_[m];
                const uint32_t bs = mel_bin_start_[m];
                const uint32_t be = mel_bin_end_[m];
                for (uint32_t k = bs; k < be; ++k) {
                    acc += fb[k] * power[k];
                }
                const float lg = std::log10((acc > 1.0e-10f) ? acc : 1.0e-10f);
                dst[m] = lg;
                if (lg > global_max) global_max = lg;
            }
        }

        const float floor_v = global_max - 8.0f;
        const uint32_t total = n_frames * kNMels;
        for (uint32_t i = 0; i < total; ++i) {
            float v = mel80_[i];
            if (v < floor_v) v = floor_v;
            mel80_[i] = (v + 4.0f) * 0.25f;
        }
    }

    const ModelView* model_ = nullptr;
    bool tables_init_ = false;
    float hann_[kNfft]{};
    float dft20_c_[20][20]{};
    float dft20_s_[20][20]{};
    float twid_c_[20][20]{};
    float twid_s_[20][20]{};
    float mel_fb_[kNMels][kNBins]{};
    uint32_t mel_bin_start_[kNMels]{};
    uint32_t mel_bin_end_[kNMels]{};

    alignas(64) float mel80_[kMaxFrames * kNMels]{};
    alignas(64) float c1_out_[kMaxFrames * kMaxDim]{};
    alignas(64) float x_[kMaxTokens * kMaxDim]{};
    alignas(64) float ln_buf_[kMaxTokens * kMaxDim]{};
    alignas(64) float q_[kMaxTokens * kMaxDim]{};
    alignas(64) float k_[kMaxTokens * kMaxDim]{};
    alignas(64) float v_[kMaxTokens * kMaxDim]{};
    alignas(64) float ctx_[kMaxTokens * kMaxDim]{};
    alignas(64) float ffn_buf_[kMaxTokens * kMaxFfn]{};
    alignas(64) int8_t xq_batch_[kMaxTokens * kMaxFfn]{};
    alignas(64) float x_scales_[kMaxTokens]{};
    alignas(64) float z50_[(kMaxTokens / 2u) * kMaxHeadProj]{};
};

}  // namespace jaiwake
