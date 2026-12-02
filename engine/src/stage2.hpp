#pragma once

#include <cstdint>
#include <cstring>

#include "format.hpp"
#include "kernels.hpp"

namespace jaiwake {

/* Zero-allocation Stage-2 Bidirectional Context Micro-Verifier (1.5 s window). */
class Stage2Runner {
public:
    static constexpr uint32_t kMaxFrames = 160u;
    static constexpr uint32_t kMaxPad = 8u;
    static constexpr uint32_t kMaxCh = 128u;
    static constexpr uint32_t kMaxMidCh = 256u;
    static constexpr uint32_t kMaxPooled = 768u;
    static constexpr uint32_t kMaxPatch = 256u;
    static constexpr uint32_t kMaxKernel = 9u;

    bool init(const ModelView* model) noexcept {
        if (model == nullptr || !model->has_stage2) return false;
        if (model->header.stage2_window_frames > kMaxFrames) return false;
        if (model->s2_stem.hdr.in_ch_padded > kMaxPatch) return false;
        for (uint32_t i = 0; i < model->header.stage2_num_blocks; ++i) {
            const auto& bh = model->s2_blocks[i].hdr;
            if (bh.in_ch > kMaxCh || bh.out_ch > kMaxCh || bh.mid_ch > kMaxMidCh) return false;
            if (bh.kernel > kMaxKernel) return false;
        }
        model_ = model;
        return true;
    }

    /* Run full bidirectional verifier over [window_frames, n_mels] int8 mel window. */
    bool run(const int8_t* window_s8, int32_t* out_acc, float* out_logits) noexcept {
        if (model_ == nullptr || !model_->has_stage2) return false;

        const uint32_t t_in = model_->header.stage2_window_frames;
        const uint32_t n_mels = model_->header.n_mels;

        alignas(64) int8_t patch[kMaxPatch];
        alignas(64) int8_t dw_out[kMaxMidCh];
        alignas(64) int8_t pw1_out[kMaxMidCh];
        alignas(64) int8_t pw2_out[kMaxMidCh];
        alignas(64) int8_t skip_out[kMaxMidCh];
        alignas(64) int32_t acc_tmp[kMaxMidCh];

        // Stem: symmetric pad = k / 2, stride = 2
        const auto& stem = model_->s2_stem;
        const uint32_t stem_k = stem.hdr.kernel;
        const uint32_t stem_pad = stem_k / 2u;
        const uint32_t stem_stride = stem.hdr.stride;
        const uint32_t t_stem_pad = t_in + 2u * stem_pad;
        const uint32_t t_out0 = (t_stem_pad - stem_k) / stem_stride + 1u;

        std::memset(pad_buf_, static_cast<uint8_t>(stem.hdr.in_zp), t_stem_pad * n_mels);
        std::memcpy(pad_buf_ + static_cast<size_t>(stem_pad) * n_mels, window_s8, t_in * n_mels);

        const uint32_t stem_flat = stem_k * n_mels;
        const uint32_t stem_padded = stem.hdr.in_ch_padded;
        for (uint32_t t = 0; t < t_out0; ++t) {
            const uint32_t start = t * stem_stride;
            std::memcpy(patch, pad_buf_ + static_cast<size_t>(start) * n_mels, stem_flat);
            if (stem_padded > stem_flat) {
                std::memset(patch + stem_flat, 0, stem_padded - stem_flat);
            }
            run_pw_or_dense_s8(
                stem, patch, buf_a_ + static_cast<size_t>(t) * stem.hdr.out_ch, acc_tmp);
        }

        int8_t* cur_buf = buf_a_;
        int8_t* nxt_buf = buf_b_;
        uint32_t t_cur = t_out0;
        uint32_t c_cur = stem.hdr.out_ch;

        const uint32_t n_blocks = model_->header.stage2_num_blocks;
        for (uint32_t i = 0; i < n_blocks; ++i) {
            const auto& blk = model_->s2_blocks[i];
            const uint32_t in_ch = blk.hdr.in_ch;
            const uint32_t out_ch = blk.hdr.out_ch;
            const uint32_t K = blk.hdr.kernel;
            const uint32_t S = blk.hdr.stride;
            const uint32_t D = blk.hdr.dilation;
            const uint32_t pad_b = ((K - 1u) * D) / 2u;
            const uint32_t t_padded = t_cur + 2u * pad_b;
            const uint32_t t_next = (t_padded - (K - 1u) * D - 1u) / S + 1u;

            std::memset(pad_buf_, static_cast<uint8_t>(blk.dw.hdr.in_zp), t_padded * in_ch);
            std::memcpy(pad_buf_ + static_cast<size_t>(pad_b) * in_ch, cur_buf, t_cur * in_ch);

            const int8_t* tap_ptrs[kMaxKernel];
            for (uint32_t t = 0; t < t_next; ++t) {
                const uint32_t base = t * S;
                for (uint32_t k = 0; k < K; ++k) {
                    tap_ptrs[k] = pad_buf_ + static_cast<size_t>(base + k * D) * in_ch;
                }
                dw_conv1d_step_s8(tap_ptrs, blk.dw, dw_out);
                run_pw_or_dense_s8(blk.pw1, dw_out, pw1_out, acc_tmp);
                run_pw_or_dense_s8(blk.pw2, pw1_out, pw2_out, acc_tmp);

                const int8_t* src_row = cur_buf + static_cast<size_t>(t * S) * in_ch;
                const int8_t* skip_ptr = src_row;
                if (blk.hdr.has_skip_proj != 0u) {
                    run_pw_or_dense_s8(blk.skip_proj, src_row, skip_out, acc_tmp);
                    skip_ptr = skip_out;
                }
                run_residual_add_s8(
                    skip_ptr, pw2_out, blk.add, out_ch, nxt_buf + static_cast<size_t>(t) * out_ch);
            }

            int8_t* tmp = cur_buf;
            cur_buf = nxt_buf;
            nxt_buf = tmp;
            t_cur = t_next;
            c_cur = out_ch;
        }

        // Temporal pooling: 3-zone pyramid [0:z1, z1:z2, z2:T] (6*C=768) or global (2*C=256)
        alignas(64) int8_t pooled[kMaxPooled];
        uint32_t zone_starts[3]{0u, 0u, 0u};
        uint32_t zone_ends[3]{t_cur, 0u, 0u};
        uint32_t n_zones = 1u;
        if (model_->stage2_temporal_pyramid) {
            const uint32_t z1 = (t_cur * 7u) / 19u;
            const uint32_t z2 = (t_cur * 14u) / 19u;
            zone_starts[0] = 0u;
            zone_ends[0] = z1;
            zone_starts[1] = z1;
            zone_ends[1] = z2;
            zone_starts[2] = z2;
            zone_ends[2] = t_cur;
            n_zones = 3u;
        }

        uint32_t out_off = 0u;
        for (uint32_t z = 0; z < n_zones; ++z) {
            const uint32_t s = zone_starts[z];
            const uint32_t e = zone_ends[z];
            const int32_t seg_len = static_cast<int32_t>(e - s);
            const int32_t half = seg_len / 2;
            for (uint32_t c = 0; c < c_cur; ++c) {
                int32_t sum = 0;
                int8_t mx = -128;
                for (uint32_t t = s; t < e; ++t) {
                    const int8_t v = cur_buf[static_cast<size_t>(t) * c_cur + c];
                    sum += static_cast<int32_t>(v);
                    if (v > mx) mx = v;
                }
                const int32_t avg =
                    (sum >= 0) ? ((sum + half) / seg_len) : -((-sum + half) / seg_len);
                pooled[out_off + c] = static_cast<int8_t>(avg);
                pooled[out_off + c_cur + c] = mx;
            }
            out_off += 2u * c_cur;
        }

        alignas(64) int8_t fc1_out[kMaxCh];
        run_pw_or_dense_s8(model_->s2_fc1, pooled, fc1_out, acc_tmp);
        run_head_linear_s32(model_->s2_fc2, fc1_out, out_acc, out_logits);
        return true;
    }

private:
    const ModelView* model_ = nullptr;
    alignas(64) int8_t pad_buf_[(kMaxFrames + 2u * kMaxPad) * kMaxCh]{};
    alignas(64) int8_t buf_a_[kMaxFrames * kMaxCh]{};
    alignas(64) int8_t buf_b_[kMaxFrames * kMaxCh]{};
};

}  // namespace jaiwake
