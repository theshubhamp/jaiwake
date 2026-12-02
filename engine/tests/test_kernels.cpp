#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>

#include "format.hpp"
#include "kernels.hpp"
#include "quant.hpp"

namespace {

int test_gemv_sdot_vs_scalar() {
    std::mt19937 rng(42);
    std::uniform_int_distribution<int> dist(-127, 127);
    std::uniform_int_distribution<int32_t> bdist(-50000, 50000);

    const uint32_t shapes[][2] = {
        {64, 128},   // stem flattened (40*3 -> 128)
        {128, 64},   // pw1
        {96, 128},   // pw2
        {192, 96},   // pw1
        {256, 128},  // pw1
        {128, 256},  // pw2
        {64, 256},   // stage2 fc1
        {4, 128},    // stage1 head
        {4, 64},     // stage2 fc2
        {7, 48},     // odd tail check
    };

    for (const auto& sh : shapes) {
        const uint32_t oc = sh[0];
        const uint32_t ic = sh[1];
        alignas(64) int8_t w[256 * 256];
        alignas(64) int8_t x[256];
        alignas(64) int32_t bias[256];
        alignas(64) int32_t out_simd[256];
        alignas(64) int32_t out_ref[256];

        for (uint32_t i = 0; i < oc * ic; ++i) w[i] = static_cast<int8_t>(dist(rng));
        for (uint32_t i = 0; i < ic; ++i) x[i] = static_cast<int8_t>(dist(rng));
        for (uint32_t i = 0; i < oc; ++i) bias[i] = bdist(rng);

        jaiwake::gemv_s8_s32(w, x, bias, out_simd, oc, ic);
        jaiwake::gemv_s8_s32_scalar(w, x, bias, out_ref, oc, ic);

        for (uint32_t i = 0; i < oc; ++i) {
            if (out_simd[i] != out_ref[i]) {
                std::fprintf(
                    stderr,
                    "FAIL gemv (%u x %u) at oc=%u: simd=%d ref=%d\n",
                    oc,
                    ic,
                    i,
                    out_simd[i],
                    out_ref[i]);
                return 1;
            }
        }
    }
    return 0;
}

int test_dwconv_vs_scalar() {
    std::mt19937 rng(99);
    std::uniform_int_distribution<int> dist(-128, 127);
    std::uniform_int_distribution<int32_t> bdist(-10000, 10000);

    const uint32_t channels_list[] = {64, 96, 128};
    constexpr uint32_t K = 5;

    for (uint32_t C : channels_list) {
        alignas(64) int8_t frames[K][128];
        const int8_t* ptrs[K];
        for (uint32_t k = 0; k < K; ++k) {
            for (uint32_t c = 0; c < C; ++c) frames[k][c] = static_cast<int8_t>(dist(rng));
            ptrs[k] = frames[k];
        }

        alignas(64) int8_t weights[K * 128];
        alignas(64) int32_t bias[128];
        alignas(64) int32_t mult[128];
        alignas(64) int8_t shift[128];
        for (uint32_t i = 0; i < K * C; ++i) weights[i] = static_cast<int8_t>(dist(rng));
        for (uint32_t c = 0; c < C; ++c) {
            bias[c] = bdist(rng);
            mult[c] = 1500000000;
            shift[c] = 7;
        }

        jaiwake::ConvView view{};
        view.hdr.in_ch = C;
        view.hdr.out_ch = C;
        view.hdr.kernel = K;
        view.hdr.out_zp = -128;
        view.hdr.clamp_min = -128;
        view.hdr.clamp_max = 127;
        view.weights = weights;
        view.bias_folded = bias;
        view.mult = mult;
        view.shift = shift;

        alignas(64) int8_t out_simd[128];
        alignas(64) int32_t acc_ref[128];
        jaiwake::dw_conv1d_step_s8(ptrs, view, out_simd);
        jaiwake::dw_conv1d_step_s32_scalar(ptrs, weights, bias, acc_ref, C, K);

        for (uint32_t c = 0; c < C; ++c) {
            const int8_t expected = jaiwake::requantize_s32_to_s8(
                acc_ref[c], mult[c], shift[c], -128, -128, 127);
            if (out_simd[c] != expected) {
                std::fprintf(
                    stderr,
                    "FAIL dwconv (C=%u) at c=%u: simd=%d ref=%d\n",
                    C,
                    c,
                    int(out_simd[c]),
                    int(expected));
                return 1;
            }
        }
    }
    return 0;
}

int test_crc32_known_vector() {
    const char* msg = "123456789";
    const uint32_t crc = jaiwake::crc32_ieee(reinterpret_cast<const uint8_t*>(msg), 9);
    if (crc != 0xCBF43926u) {
        std::fprintf(stderr, "FAIL crc32: got 0x%08x expected 0xCBF43926\n", crc);
        return 1;
    }
    return 0;
}

}  // namespace

int main() {
    std::printf("Testing native kernels (backend=%s)...\n", jaiwake::compiled_simd_backend());
    if (test_gemv_sdot_vs_scalar() != 0) return 1;
    if (test_dwconv_vs_scalar() != 0) return 1;
    if (test_crc32_known_vector() != 0) return 1;
    std::printf("ALL KERNEL TESTS PASSED (0-LSB exact parity)\n");
    return 0;
}
