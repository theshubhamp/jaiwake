#pragma once

#include <cstdint>
#include <cstring>

#include "format.hpp"
#include "kernels.hpp"

namespace jaiwake {

/* Zero-allocation, L2-cache-friendly Stage-1 Causal Streaming Runner. */
class Stage1Runner {
public:
    static constexpr uint32_t kMaxNMels = 64u;
    static constexpr uint32_t kStemRingMask = 7u;   // 8 slots (>= max stem kernel)
    static constexpr uint32_t kBlockRingSize = 64u; // supports (K-1)*D + 1 <= 64
    static constexpr uint32_t kBlockRingMask = kBlockRingSize - 1u;
    static constexpr uint32_t kMaxCh = 128u;
    static constexpr uint32_t kMaxMidCh = 256u;
    static constexpr uint32_t kMaxStemFlat = 256u;
    static constexpr uint32_t kMaxKernel = 9u;

    bool init(const ModelView* model) noexcept {
        if (model == nullptr) return false;
        if (model->header.n_mels > kMaxNMels) return false;
        if (model->s1_stem.hdr.in_ch_padded > kMaxStemFlat) return false;
        if (model->s1_stem.hdr.kernel > 8u) return false;

        for (uint32_t i = 0; i < model->header.stage1_num_blocks; ++i) {
            const auto& bh = model->s1_blocks[i].hdr;
            if (bh.in_ch > kMaxCh || bh.out_ch > kMaxCh || bh.mid_ch > kMaxMidCh) return false;
            if (bh.kernel > kMaxKernel) return false;
            const uint32_t hist = (bh.kernel - 1u) * bh.dilation + 1u;
            if (hist > kBlockRingSize) return false;
        }
        model_ = model;
        reset();
        return true;
    }

    void reset() noexcept {
        frame_idx_ = 0u;
        stem_write_ = 0u;
        if (model_ == nullptr) return;

        std::memset(stem_ring_, static_cast<uint8_t>(model_->s1_stem.hdr.in_zp), sizeof(stem_ring_));
        for (uint32_t i = 0; i < model_->header.stage1_num_blocks; ++i) {
            block_write_[i] = 0u;
            const auto zp = static_cast<uint8_t>(model_->s1_blocks[i].dw.hdr.in_zp);
            std::memset(block_ring_[i], zp, sizeof(block_ring_[i]));
        }
    }

    /* Step one 10 ms int8 frame [n_mels]. Returns true when Stage-1 emits (every stride frames). */
    bool step(const int8_t* frame_s8, int32_t* out_acc, float* out_logits) noexcept {
        const uint32_t n_mels = model_->header.n_mels;
        stem_write_ = (stem_write_ + 1u) & kStemRingMask;
        std::memcpy(stem_ring_[stem_write_], frame_s8, n_mels);

        const uint64_t idx = frame_idx_++;
        const uint32_t stride = model_->s1_stem.hdr.stride;
        if ((idx % stride) != 0u) {
            return false;
        }

        // Pack K contiguous frames oldest->newest into stem_flat_ with zero-padded tail
        const uint32_t stem_k = model_->s1_stem.hdr.kernel;
        const uint32_t stem_flat_len = stem_k * n_mels;
        const uint32_t stem_padded = model_->s1_stem.hdr.in_ch_padded;
        for (uint32_t k = 0; k < stem_k; ++k) {
            const uint32_t slot = (stem_write_ - (stem_k - 1u - k)) & kStemRingMask;
            std::memcpy(stem_flat_ + static_cast<size_t>(k) * n_mels, stem_ring_[slot], n_mels);
        }
        if (stem_padded > stem_flat_len) {
            std::memset(stem_flat_ + stem_flat_len, 0, stem_padded - stem_flat_len);
        }

        alignas(64) int8_t cur[kMaxMidCh];
        alignas(64) int8_t dw_out[kMaxMidCh];
        alignas(64) int8_t pw1_out[kMaxMidCh];
        alignas(64) int8_t pw2_out[kMaxMidCh];
        alignas(64) int8_t skip_out[kMaxMidCh];
        alignas(64) int32_t acc_tmp[kMaxMidCh];

        run_pw_or_dense_s8(model_->s1_stem, stem_flat_, cur, acc_tmp);

        const uint32_t n_blocks = model_->header.stage1_num_blocks;
        for (uint32_t i = 0; i < n_blocks; ++i) {
            const auto& blk = model_->s1_blocks[i];
            const uint32_t in_ch = blk.hdr.in_ch;
            const uint32_t out_ch = blk.hdr.out_ch;
            const uint32_t K = blk.hdr.kernel;
            const uint32_t D = blk.hdr.dilation;

            uint32_t wp = (block_write_[i] + 1u) & kBlockRingMask;
            block_write_[i] = wp;
            std::memcpy(block_ring_[i][wp], cur, in_ch);

            const int8_t* tap_ptrs[kMaxKernel];
            for (uint32_t k = 0; k < K; ++k) {
                const uint32_t slot = (wp - (K - 1u - k) * D) & kBlockRingMask;
                tap_ptrs[k] = block_ring_[i][slot];
            }

            dw_conv1d_step_s8(tap_ptrs, blk.dw, dw_out);
            run_pw_or_dense_s8(blk.pw1, dw_out, pw1_out, acc_tmp);
            run_pw_or_dense_s8(blk.pw2, pw1_out, pw2_out, acc_tmp);

            const int8_t* skip_ptr = cur;
            if (blk.hdr.has_skip_proj != 0u) {
                run_pw_or_dense_s8(blk.skip_proj, cur, skip_out, acc_tmp);
                skip_ptr = skip_out;
            }
            run_residual_add_s8(skip_ptr, pw2_out, blk.add, out_ch, cur);
        }

        run_head_linear_s32(model_->s1_head, cur, out_acc, out_logits);
        return true;
    }

private:
    const ModelView* model_ = nullptr;
    uint64_t frame_idx_ = 0u;
    uint32_t stem_write_ = 0u;
    uint32_t block_write_[kMaxStage1Blocks]{};

    alignas(64) int8_t stem_ring_[8][kMaxNMels]{};
    alignas(64) int8_t stem_flat_[kMaxStemFlat]{};
    alignas(64) int8_t block_ring_[kMaxStage1Blocks][kBlockRingSize][kMaxCh]{};
};

}  // namespace jaiwake
