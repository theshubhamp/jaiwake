#pragma once

#include <cstddef>
#include <cstdint>

#include "format.hpp"
#include "quant.hpp"

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace jaiwake {

[[nodiscard]] inline const char* compiled_simd_backend() noexcept {
#if defined(__ARM_FEATURE_DOTPROD)
    return "ARMv8.2-SDOT";
#elif defined(__ARM_NEON) || defined(__aarch64__)
    return "ARMv8-NEON";
#else
    return "Scalar-C++20";
#endif
}

/* --- Reference scalar kernels (used as fallback & unit-test oracle) --- */

inline void gemv_s8_s32_scalar(
    const int8_t* __restrict weights,
    const int8_t* __restrict x,
    const int32_t* __restrict bias_folded,
    int32_t* __restrict out_acc,
    uint32_t out_ch,
    uint32_t in_ch_padded) noexcept {
    for (uint32_t oc = 0; oc < out_ch; ++oc) {
        const int8_t* w_row = weights + static_cast<size_t>(oc) * in_ch_padded;
        int32_t acc = bias_folded[oc];
        for (uint32_t ic = 0; ic < in_ch_padded; ++ic) {
            acc += static_cast<int32_t>(w_row[ic]) * static_cast<int32_t>(x[ic]);
        }
        out_acc[oc] = acc;
    }
}

inline void dw_conv1d_step_s32_scalar(
    const int8_t* const* tap_ptrs,
    const int8_t* __restrict weights,
    const int32_t* __restrict bias_folded,
    int32_t* __restrict out_acc,
    uint32_t channels,
    uint32_t kernel) noexcept {
    for (uint32_t c = 0; c < channels; ++c) {
        int32_t acc = bias_folded[c];
        for (uint32_t k = 0; k < kernel; ++k) {
            acc += static_cast<int32_t>(tap_ptrs[k][c]) *
                   static_cast<int32_t>(weights[static_cast<size_t>(k) * channels + c]);
        }
        out_acc[c] = acc;
    }
}

/* --- ARMv8.2 SDOT (Pi 5 Cortex-A76 & Apple Silicon) optimized GEMV --- */

inline void gemv_s8_s32(
    const int8_t* __restrict weights,
    const int8_t* __restrict x,
    const int32_t* __restrict bias_folded,
    int32_t* __restrict out_acc,
    uint32_t out_ch,
    uint32_t in_ch_padded) noexcept {
#if defined(__ARM_FEATURE_DOTPROD)
    uint32_t oc = 0;

    // 8-way output-channel unroll: amortizes each 16-byte input load across 128 MACs,
    // keeping both Cortex-A76 128-bit ASIMD SDOT pipelines completely saturated.
    for (; oc + 8u <= out_ch; oc += 8u) {
        const int8_t* w0 = weights + static_cast<size_t>(oc + 0u) * in_ch_padded;
        const int8_t* w1 = weights + static_cast<size_t>(oc + 1u) * in_ch_padded;
        const int8_t* w2 = weights + static_cast<size_t>(oc + 2u) * in_ch_padded;
        const int8_t* w3 = weights + static_cast<size_t>(oc + 3u) * in_ch_padded;
        const int8_t* w4 = weights + static_cast<size_t>(oc + 4u) * in_ch_padded;
        const int8_t* w5 = weights + static_cast<size_t>(oc + 5u) * in_ch_padded;
        const int8_t* w6 = weights + static_cast<size_t>(oc + 6u) * in_ch_padded;
        const int8_t* w7 = weights + static_cast<size_t>(oc + 7u) * in_ch_padded;

        int32x4_t a0 = vdupq_n_s32(0);
        int32x4_t a1 = vdupq_n_s32(0);
        int32x4_t a2 = vdupq_n_s32(0);
        int32x4_t a3 = vdupq_n_s32(0);
        int32x4_t a4 = vdupq_n_s32(0);
        int32x4_t a5 = vdupq_n_s32(0);
        int32x4_t a6 = vdupq_n_s32(0);
        int32x4_t a7 = vdupq_n_s32(0);

        for (uint32_t ic = 0; ic < in_ch_padded; ic += 16u) {
            const int8x16_t vx = vld1q_s8(x + ic);
            a0 = vdotq_s32(a0, vx, vld1q_s8(w0 + ic));
            a1 = vdotq_s32(a1, vx, vld1q_s8(w1 + ic));
            a2 = vdotq_s32(a2, vx, vld1q_s8(w2 + ic));
            a3 = vdotq_s32(a3, vx, vld1q_s8(w3 + ic));
            a4 = vdotq_s32(a4, vx, vld1q_s8(w4 + ic));
            a5 = vdotq_s32(a5, vx, vld1q_s8(w5 + ic));
            a6 = vdotq_s32(a6, vx, vld1q_s8(w6 + ic));
            a7 = vdotq_s32(a7, vx, vld1q_s8(w7 + ic));
        }

        // Pairwise horizontal reduction: 4 accumulators -> 1 int32x4_t in 3 ops
        const int32x4_t sum03 = vpaddq_s32(vpaddq_s32(a0, a1), vpaddq_s32(a2, a3));
        const int32x4_t sum47 = vpaddq_s32(vpaddq_s32(a4, a5), vpaddq_s32(a6, a7));
        vst1q_s32(out_acc + oc, vaddq_s32(sum03, vld1q_s32(bias_folded + oc)));
        vst1q_s32(out_acc + oc + 4u, vaddq_s32(sum47, vld1q_s32(bias_folded + oc + 4u)));
    }

    // 4-way output-channel unroll (e.g. 4-keyword head)
    for (; oc + 4u <= out_ch; oc += 4u) {
        const int8_t* w0 = weights + static_cast<size_t>(oc + 0u) * in_ch_padded;
        const int8_t* w1 = weights + static_cast<size_t>(oc + 1u) * in_ch_padded;
        const int8_t* w2 = weights + static_cast<size_t>(oc + 2u) * in_ch_padded;
        const int8_t* w3 = weights + static_cast<size_t>(oc + 3u) * in_ch_padded;

        int32x4_t a0 = vdupq_n_s32(0);
        int32x4_t a1 = vdupq_n_s32(0);
        int32x4_t a2 = vdupq_n_s32(0);
        int32x4_t a3 = vdupq_n_s32(0);

        for (uint32_t ic = 0; ic < in_ch_padded; ic += 16u) {
            const int8x16_t vx = vld1q_s8(x + ic);
            a0 = vdotq_s32(a0, vx, vld1q_s8(w0 + ic));
            a1 = vdotq_s32(a1, vx, vld1q_s8(w1 + ic));
            a2 = vdotq_s32(a2, vx, vld1q_s8(w2 + ic));
            a3 = vdotq_s32(a3, vx, vld1q_s8(w3 + ic));
        }

        const int32x4_t sum03 = vpaddq_s32(vpaddq_s32(a0, a1), vpaddq_s32(a2, a3));
        vst1q_s32(out_acc + oc, vaddq_s32(sum03, vld1q_s32(bias_folded + oc)));
    }

    // Scalar tail (if out_ch not divisible by 4)
    for (; oc < out_ch; ++oc) {
        const int8_t* w0 = weights + static_cast<size_t>(oc) * in_ch_padded;
        int32x4_t a0 = vdupq_n_s32(0);
        for (uint32_t ic = 0; ic < in_ch_padded; ic += 16u) {
            a0 = vdotq_s32(a0, vld1q_s8(x + ic), vld1q_s8(w0 + ic));
        }
        out_acc[oc] = bias_folded[oc] + vaddvq_s32(a0);
    }
#elif defined(__ARM_NEON) || defined(__aarch64__)
    for (uint32_t oc = 0; oc < out_ch; ++oc) {
        const int8_t* w_row = weights + static_cast<size_t>(oc) * in_ch_padded;
        int32x4_t acc_lo = vdupq_n_s32(0);
        int32x4_t acc_hi = vdupq_n_s32(0);
        for (uint32_t ic = 0; ic < in_ch_padded; ic += 16u) {
            const int8x16_t vx = vld1q_s8(x + ic);
            const int8x16_t vw = vld1q_s8(w_row + ic);
            acc_lo = vpadalq_s16(acc_lo, vmull_s8(vget_low_s8(vx), vget_low_s8(vw)));
            acc_hi = vpadalq_s16(acc_hi, vmull_s8(vget_high_s8(vx), vget_high_s8(vw)));
        }
        out_acc[oc] = bias_folded[oc] + vaddvq_s32(vaddq_s32(acc_lo, acc_hi));
    }
#else
    gemv_s8_s32_scalar(weights, x, bias_folded, out_acc, out_ch, in_ch_padded);
#endif
}

/* --- ARM NEON optimized Depthwise Conv1D (16 channels in parallel) --- */

inline void dw_conv1d_step_s8(
    const int8_t* const* tap_ptrs,
    const ConvView& layer,
    int8_t* __restrict out) noexcept {
    const uint32_t C = layer.hdr.in_ch;
    const uint32_t K = layer.hdr.kernel;
    const int8_t* w = layer.weights;
    const int32_t* bias = layer.bias_folded;
    const int32_t* mult = layer.mult;
    const int8_t* shift = layer.shift;
    const int32_t out_zp = layer.hdr.out_zp;
    const int32_t cmin = layer.hdr.clamp_min;
    const int32_t cmax = layer.hdr.clamp_max;

#if defined(__ARM_NEON) || defined(__aarch64__)
    uint32_t c = 0;
    for (; c + 16u <= C; c += 16u) {
        int32x4_t a0 = vld1q_s32(bias + c + 0u);
        int32x4_t a1 = vld1q_s32(bias + c + 4u);
        int32x4_t a2 = vld1q_s32(bias + c + 8u);
        int32x4_t a3 = vld1q_s32(bias + c + 12u);

        for (uint32_t k = 0; k < K; ++k) {
            const int8x16_t vx = vld1q_s8(tap_ptrs[k] + c);
            const int8x16_t vw = vld1q_s8(w + static_cast<size_t>(k) * C + c);
            const int16x8_t lo = vmull_s8(vget_low_s8(vx), vget_low_s8(vw));
            const int16x8_t hi = vmull_s8(vget_high_s8(vx), vget_high_s8(vw));
            a0 = vaddw_s16(a0, vget_low_s16(lo));
            a1 = vaddw_s16(a1, vget_high_s16(lo));
            a2 = vaddw_s16(a2, vget_low_s16(hi));
            a3 = vaddw_s16(a3, vget_high_s16(hi));
        }

        alignas(16) int32_t acc[16];
        vst1q_s32(acc + 0, a0);
        vst1q_s32(acc + 4, a1);
        vst1q_s32(acc + 8, a2);
        vst1q_s32(acc + 12, a3);

        for (uint32_t j = 0; j < 16u; ++j) {
            out[c + j] =
                requantize_s32_to_s8(acc[j], mult[c + j], shift[c + j], out_zp, cmin, cmax);
        }
    }
    for (; c < C; ++c) {
        int32_t acc = bias[c];
        for (uint32_t k = 0; k < K; ++k) {
            acc += static_cast<int32_t>(tap_ptrs[k][c]) *
                   static_cast<int32_t>(w[static_cast<size_t>(k) * C + c]);
        }
        out[c] = requantize_s32_to_s8(acc, mult[c], shift[c], out_zp, cmin, cmax);
    }
#else
    for (uint32_t c = 0; c < C; ++c) {
        int32_t acc = bias[c];
        for (uint32_t k = 0; k < K; ++k) {
            acc += static_cast<int32_t>(tap_ptrs[k][c]) *
                   static_cast<int32_t>(w[static_cast<size_t>(k) * C + c]);
        }
        out[c] = requantize_s32_to_s8(acc, mult[c], shift[c], out_zp, cmin, cmax);
    }
#endif
}

/* --- High-level PW/Dense Conv + Requantize & Head Linear --- */

inline void run_pw_or_dense_s8(
    const ConvView& layer,
    const int8_t* __restrict x_padded,
    int8_t* __restrict out,
    int32_t* __restrict acc_scratch) noexcept {
    const uint32_t OC = layer.hdr.out_ch;
    gemv_s8_s32(layer.weights, x_padded, layer.bias_folded, acc_scratch, OC, layer.hdr.in_ch_padded);

    const int32_t* mult = layer.mult;
    const int8_t* shift = layer.shift;
    const int32_t out_zp = layer.hdr.out_zp;
    const int32_t cmin = layer.hdr.clamp_min;
    const int32_t cmax = layer.hdr.clamp_max;

    for (uint32_t oc = 0; oc < OC; ++oc) {
        out[oc] = requantize_s32_to_s8(acc_scratch[oc], mult[oc], shift[oc], out_zp, cmin, cmax);
    }
}

inline void run_head_linear_s32(
    const ConvView& layer,
    const int8_t* __restrict x_padded,
    int32_t* __restrict out_acc,
    float* __restrict out_logits) noexcept {
    const uint32_t OC = layer.hdr.out_ch;
    gemv_s8_s32(layer.weights, x_padded, layer.bias_folded, out_acc, OC, layer.hdr.in_ch_padded);
    for (uint32_t oc = 0; oc < OC; ++oc) {
        out_logits[oc] = static_cast<float>(out_acc[oc]) * layer.dequant_scale[oc];
    }
}

inline void run_residual_add_s8(
    const int8_t* __restrict skip,
    const int8_t* __restrict branch,
    const AddRecord& ap,
    uint32_t count,
    int8_t* __restrict out) noexcept {
    const int8_t a_sh = static_cast<int8_t>(ap.a_shift);
    const int8_t b_sh = static_cast<int8_t>(ap.b_shift);
    for (uint32_t c = 0; c < count; ++c) {
        out[c] = add_quantized_s8_elem(
            skip[c],
            branch[c],
            ap.a_zp,
            ap.a_mult,
            a_sh,
            ap.b_zp,
            ap.b_mult,
            b_sh,
            ap.out_zp,
            ap.clamp_min,
            ap.clamp_max);
    }
}

}  // namespace jaiwake
