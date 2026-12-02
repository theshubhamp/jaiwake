#pragma once

#include <cstdint>

namespace jaiwake {

/* Deterministic round-to-nearest-away-from-zero: round(x * mult / 2^(31 + shift)).
 * Bit-exact match to jaiwake/models/quant_ref.py:mul_shift_s64.
 */
[[nodiscard]] inline int64_t mul_shift_s64(int64_t x, int32_t mult, int8_t shift) noexcept {
    const int64_t prod = x * static_cast<int64_t>(mult);
    const int64_t total_shift = 31 + static_cast<int64_t>(shift);
    const int64_t nudge = int64_t{1} << (total_shift - 1);
    if (prod >= 0) {
        return (prod + nudge) >> total_shift;
    }
    return -((-prod + nudge) >> total_shift);
}

[[nodiscard]] inline int8_t requantize_s32_to_s8(
    int32_t acc,
    int32_t mult,
    int8_t shift,
    int32_t out_zp,
    int32_t clamp_min,
    int32_t clamp_max) noexcept {
    int64_t val = mul_shift_s64(static_cast<int64_t>(acc), mult, shift) + out_zp;
    if (val < clamp_min) val = clamp_min;
    if (val > clamp_max) val = clamp_max;
    return static_cast<int8_t>(val);
}

[[nodiscard]] inline int8_t add_quantized_s8_elem(
    int8_t a,
    int8_t b,
    int32_t a_zp,
    int32_t a_mult,
    int8_t a_shift,
    int32_t b_zp,
    int32_t b_mult,
    int8_t b_shift,
    int32_t out_zp,
    int32_t clamp_min,
    int32_t clamp_max) noexcept {
    const int64_t a_q8 = mul_shift_s64(static_cast<int64_t>(a) - a_zp, a_mult, a_shift);
    const int64_t b_q8 = mul_shift_s64(static_cast<int64_t>(b) - b_zp, b_mult, b_shift);
    const int64_t sum = a_q8 + b_q8;
    const int64_t rounded = (sum >= 0) ? ((sum + 128) >> 8) : -((-sum + 128) >> 8);
    int64_t val = rounded + out_zp;
    if (val < clamp_min) val = clamp_min;
    if (val > clamp_max) val = clamp_max;
    return static_cast<int8_t>(val);
}

}  // namespace jaiwake
