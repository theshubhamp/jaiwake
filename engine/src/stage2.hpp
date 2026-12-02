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
    static constexpr uint32_t kMaxPooled = 1280u;
    static constexpr uint32_t kMaxPatch = 640u;
    static constexpr uint32_t kMaxKernel = 9u;
    static constexpr uint32_t kMax2dBuf = 40960u;

    bool init(const ModelView* model, bool use_aux = false) noexcept {
        if (model == nullptr) return false;
        if (use_aux ? !model->has_stage2_aux : !model->has_stage2) return false;
        if (model->header.stage2_window_frames > kMaxFrames) return false;
        const ConvView* stem = use_aux ? &model->s2_aux_stem : &model->s2_stem;
        const BlockView* blocks = use_aux ? model->s2_aux_blocks : model->s2_blocks;
        const uint32_t n_blocks = use_aux ? model->s2_aux_hdr.num_blocks : model->header.stage2_num_blocks;
        if (stem->hdr.in_ch_padded > kMaxPatch) return false;
        for (uint32_t i = 0; i < n_blocks; ++i) {
            const auto& bh = blocks[i].hdr;
            if (bh.in_ch > kMaxCh || bh.out_ch > kMaxCh || bh.mid_ch > kMaxMidCh) return false;
            if (bh.kernel > kMaxKernel) return false;
        }
        model_ = model;
        has_2d_stem_ = use_aux ? model->stage2_aux_has_2d_stem : model->stage2_has_2d_stem;
        stem_2d_ = has_2d_stem_ ? (use_aux ? model->s2_aux_stem_2d : model->s2_stem_2d) : nullptr;
        stem_ = stem;
        blocks_ = blocks;
        num_blocks_ = n_blocks;
        fc1_ = use_aux ? &model->s2_aux_fc1 : &model->s2_fc1;
        fc2_ = use_aux ? &model->s2_aux_fc2 : &model->s2_fc2;
        temporal_pyramid_ = use_aux ? model->stage2_aux_temporal_pyramid : model->stage2_temporal_pyramid;
        pyramid_6zone_ = use_aux ? model->stage2_aux_pyramid_6zone : model->stage2_pyramid_6zone;
        return true;
    }

    /* Run full bidirectional verifier over [window_frames, in_ch] int8 feature window. */
    bool run(const int8_t* window_s8, int32_t* out_acc, float* out_logits) noexcept {
        if (model_ == nullptr || stem_ == nullptr) return false;

        const uint32_t t_in = model_->header.stage2_window_frames;
        const auto& stem = *stem_;

        alignas(64) int8_t patch[kMaxPatch]{};
        alignas(64) int8_t dw_out[kMaxMidCh]{};
        alignas(64) int8_t pw1_out[kMaxMidCh]{};
        alignas(64) int8_t pw2_out[kMaxMidCh]{};
        alignas(64) int8_t skip_out[kMaxMidCh]{};
        alignas(64) int32_t acc_tmp[kMaxMidCh]{};

        uint32_t t_out0 = 0u;
        if (has_2d_stem_ && stem_2d_ != nullptr) {
            const ConvView& c1 = stem_2d_[0];
            const ConvView& dw2 = stem_2d_[1];
            const ConvView& pw2 = stem_2d_[2];
            const ConvView& dw3 = stem_2d_[3];
            const ConvView& pw3 = stem_2d_[4];
            const uint32_t n_mels = model_->header.n_mels;
            const uint32_t c2d = c1.hdr.in_ch;
            const uint32_t row_in = c2d * n_mels;
            const uint32_t f1 = (n_mels + 1u) / 2u;
            const uint32_t t1 = (t_in + 1u) / 2u;
            const uint32_t c1_out = c1.hdr.out_ch;
            const uint32_t c1_flat = 9u * c2d;
            const uint32_t c1_padded = c1.hdr.in_ch_padded;
            if (t1 * f1 * c1_out > kMax2dBuf) return false;

            for (uint32_t t = 0; t < t1; ++t) {
                for (uint32_t f = 0; f < f1; ++f) {
                    uint32_t pi = 0u;
                    for (int df = 0; df < 3; ++df) {
                        const int fi = static_cast<int>(f * 2u) + df - 1;
                        for (int dt = 0; dt < 3; ++dt) {
                            const int ti = static_cast<int>(t * 2u) + dt - 1;
                            if (fi >= 0 && fi < static_cast<int>(n_mels) && ti >= 0 && ti < static_cast<int>(t_in)) {
                                const int8_t* src_t = window_s8 + static_cast<size_t>(ti) * row_in;
                                for (uint32_t c = 0; c < c2d; ++c) {
                                    patch[pi++] = src_t[static_cast<size_t>(c) * n_mels + static_cast<size_t>(fi)];
                                }
                            } else {
                                for (uint32_t c = 0; c < c2d; ++c) {
                                    patch[pi++] = static_cast<int8_t>(c1.hdr.in_zp);
                                }
                            }
                        }
                    }
                    if (c1_padded > c1_flat) {
                        std::memset(patch + c1_flat, 0, c1_padded - c1_flat);
                    }
                    run_pw_or_dense_s8(c1, patch, buf_a_ + static_cast<size_t>(t * f1 + f) * c1_out, acc_tmp);
                }
            }

            // Stage 2D-2: DW(3x3, s=(2,1)) + PW -> buf_b_ [t1, f2, c2_out]
            const uint32_t f2 = (f1 + 1u) / 2u;
            const uint32_t c2_out = pw2.hdr.out_ch;
            alignas(64) int8_t zp_row[64];
            std::memset(zp_row, static_cast<uint8_t>(dw2.hdr.in_zp), dw2.hdr.in_ch);
            const int8_t* taps2d[9];
            for (uint32_t t = 0; t < t1; ++t) {
                for (uint32_t f = 0; f < f2; ++f) {
                    for (int df = 0; df < 3; ++df) {
                        const int fi = static_cast<int>(f * 2u) + df - 1;
                        for (int dt = 0; dt < 3; ++dt) {
                            const int ti = static_cast<int>(t) + dt - 1;
                            taps2d[df * 3 + dt] =
                                (fi >= 0 && fi < static_cast<int>(f1) && ti >= 0 && ti < static_cast<int>(t1))
                                    ? (buf_a_ + static_cast<size_t>(static_cast<uint32_t>(ti) * f1 + static_cast<uint32_t>(fi)) * c1_out)
                                    : zp_row;
                        }
                    }
                    dw_conv1d_step_s8(taps2d, dw2, dw_out);
                    run_pw_or_dense_s8(pw2, dw_out, buf_b_ + static_cast<size_t>(t * f2 + f) * c2_out, acc_tmp);
                }
            }

            // Stage 2D-3: DW(3x3, s=(2,1)) + PW -> pad_buf_ [t1, f3, c3_out]
            const uint32_t f3 = (f2 + 1u) / 2u;
            const uint32_t c3_out = pw3.hdr.out_ch;
            std::memset(zp_row, static_cast<uint8_t>(dw3.hdr.in_zp), dw3.hdr.in_ch);
            for (uint32_t t = 0; t < t1; ++t) {
                for (uint32_t f = 0; f < f3; ++f) {
                    for (int df = 0; df < 3; ++df) {
                        const int fi = static_cast<int>(f * 2u) + df - 1;
                        for (int dt = 0; dt < 3; ++dt) {
                            const int ti = static_cast<int>(t) + dt - 1;
                            taps2d[df * 3 + dt] =
                                (fi >= 0 && fi < static_cast<int>(f2) && ti >= 0 && ti < static_cast<int>(t1))
                                    ? (buf_b_ + static_cast<size_t>(static_cast<uint32_t>(ti) * f2 + static_cast<uint32_t>(fi)) * c2_out)
                                    : zp_row;
                        }
                    }
                    dw_conv1d_step_s8(taps2d, dw3, dw_out);
                    run_pw_or_dense_s8(pw3, dw_out, pad_buf_ + static_cast<size_t>(t * f3 + f) * c3_out, acc_tmp);
                }
            }

            // 1x1 frequency collapse: pad_buf_[t, f3 * c3_out] -> buf_a_[t, stem.out_ch]
            const uint32_t proj_in = f3 * c3_out;
            const uint32_t proj_padded = stem.hdr.in_ch_padded;
            for (uint32_t t = 0; t < t1; ++t) {
                const int8_t* row = pad_buf_ + static_cast<size_t>(t) * proj_in;
                if (proj_padded > proj_in) {
                    std::memcpy(patch, row, proj_in);
                    std::memset(patch + proj_in, 0, proj_padded - proj_in);
                    run_pw_or_dense_s8(stem, patch, buf_a_ + static_cast<size_t>(t) * stem.hdr.out_ch, acc_tmp);
                } else {
                    run_pw_or_dense_s8(stem, row, buf_a_ + static_cast<size_t>(t) * stem.hdr.out_ch, acc_tmp);
                }
            }
            t_out0 = t1;
        } else {
            const uint32_t s2_in_ch = stem.hdr.in_ch;
            if (s2_in_ch > kMaxCh) return false;
            // Stem: symmetric pad = k / 2, stride = 2
            const uint32_t stem_k = stem.hdr.kernel;
            const uint32_t stem_pad = stem_k / 2u;
            const uint32_t stem_stride = stem.hdr.stride;
            const uint32_t t_stem_pad = t_in + 2u * stem_pad;
            t_out0 = (t_stem_pad - stem_k) / stem_stride + 1u;

            std::memset(pad_buf_, static_cast<uint8_t>(stem.hdr.in_zp), t_stem_pad * s2_in_ch);
            std::memcpy(pad_buf_ + static_cast<size_t>(stem_pad) * s2_in_ch, window_s8, t_in * s2_in_ch);

            const uint32_t stem_flat = stem_k * s2_in_ch;
            const uint32_t stem_padded = stem.hdr.in_ch_padded;
            for (uint32_t t = 0; t < t_out0; ++t) {
                const uint32_t start = t * stem_stride;
                std::memcpy(patch, pad_buf_ + static_cast<size_t>(start) * s2_in_ch, stem_flat);
                if (stem_padded > stem_flat) {
                    std::memset(patch + stem_flat, 0, stem_padded - stem_flat);
                }
                run_pw_or_dense_s8(
                    stem, patch, buf_a_ + static_cast<size_t>(t) * stem.hdr.out_ch, acc_tmp);
            }
        }

        int8_t* cur_buf = buf_a_;
        int8_t* nxt_buf = buf_b_;
        uint32_t t_cur = t_out0;
        uint32_t c_cur = stem.hdr.out_ch;

        const uint32_t n_blocks = num_blocks_;
        for (uint32_t i = 0; i < n_blocks; ++i) {
            const auto& blk = blocks_[i];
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

        // Temporal pooling: 6-zone phoneme-order pyramid, 3-zone pyramid, or global (1-zone)
        alignas(64) int8_t pooled[kMaxPooled]{};
        uint32_t zone_starts[6]{0u, 0u, 0u, 0u, 0u, 0u};
        uint32_t zone_ends[6]{t_cur, 0u, 0u, 0u, 0u, 0u};
        uint32_t n_zones = 1u;
        if (pyramid_6zone_) {
            const uint32_t z1 = (t_cur * 10u) / 38u;
            const uint32_t z2 = (t_cur * 18u) / 38u;
            const uint32_t z3 = (t_cur * 24u) / 38u;
            const uint32_t z4 = (t_cur * 29u) / 38u;
            const uint32_t z5 = (t_cur * 34u) / 38u;
            zone_starts[0] = 0u; zone_ends[0] = z1;
            zone_starts[1] = z1; zone_ends[1] = z2;
            zone_starts[2] = z2; zone_ends[2] = z3;
            zone_starts[3] = z3; zone_ends[3] = z4;
            zone_starts[4] = z4; zone_ends[4] = z5;
            zone_starts[5] = z5; zone_ends[5] = t_cur;
            n_zones = 6u;
        } else if (temporal_pyramid_) {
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

        alignas(64) int8_t fc1_out[kMaxMidCh];
        run_pw_or_dense_s8(*fc1_, pooled, fc1_out, acc_tmp);
        run_head_linear_s32(*fc2_, fc1_out, out_acc, out_logits);
        return true;
    }

private:
    const ModelView* model_ = nullptr;
    bool has_2d_stem_ = false;
    const ConvView* stem_2d_ = nullptr;
    const ConvView* stem_ = nullptr;
    const BlockView* blocks_ = nullptr;
    uint32_t num_blocks_ = 0u;
    const ConvView* fc1_ = nullptr;
    const ConvView* fc2_ = nullptr;
    bool temporal_pyramid_ = false;
    bool pyramid_6zone_ = false;
    alignas(64) int8_t pad_buf_[(kMaxFrames + 2u * kMaxPad) * kMaxCh]{};
    alignas(64) int8_t buf_a_[kMax2dBuf]{};
    alignas(64) int8_t buf_b_[kMax2dBuf]{};
};

}  // namespace jaiwake
