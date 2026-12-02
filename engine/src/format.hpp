#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace jaiwake {

inline constexpr uint32_t kFormatMagic = 0x5749414Au;  // "JAIW" little-endian
inline constexpr uint32_t kFormatVersion = 1u;
inline constexpr uint32_t kMaxKeywords = 4u;
inline constexpr uint32_t kMaxStage1Blocks = 8u;
inline constexpr uint32_t kMaxStage2Blocks = 8u;
inline constexpr uint32_t kMaxWhisperLayers = 6u;

inline constexpr uint32_t kKindDenseConv1d = 0u;
inline constexpr uint32_t kKindDwConv1d = 1u;
inline constexpr uint32_t kKindPwConv1d = 2u;
inline constexpr uint32_t kKindHeadLinear = 3u;

[[nodiscard]] inline size_t align64(size_t n) noexcept {
    return (n + 63u) & ~size_t{63u};
}

[[nodiscard]] inline uint32_t crc32_ieee(const uint8_t* data, size_t len) noexcept {
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; ++i) {
        crc ^= static_cast<uint32_t>(data[i]);
        for (int b = 0; b < 8; ++b) {
            const uint32_t mask = -(crc & 1u);
            crc = (crc >> 1) ^ (0xEDB88320u & mask);
        }
    }
    return ~crc;
}

struct FileHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t flags;
    uint32_t num_keywords;
    uint32_t n_mels;
    uint32_t stage1_num_blocks;
    uint32_t stage2_num_blocks;
    uint32_t stage2_window_frames;
    uint32_t stage2_right_ctx_frames;
    float input_scale;
    int32_t input_zp;
    uint32_t payload_offset;
    uint32_t payload_bytes;
    uint32_t payload_crc32;
    uint32_t reserved[2];
};
static_assert(sizeof(FileHeader) == 64);

struct CascadeRecord {
    float stage1_thresh[4];
    float stage2_thresh[4];
    uint32_t smooth_frames[4];
    uint32_t cooldown_frames[4];
};
static_assert(sizeof(CascadeRecord) == 64);

struct BlockHeader {
    uint32_t in_ch;
    uint32_t mid_ch;
    uint32_t out_ch;
    uint32_t kernel;
    uint32_t stride;
    uint32_t dilation;
    uint32_t has_skip_proj;
    uint32_t reserved[9];
};
static_assert(sizeof(BlockHeader) == 64);

struct ConvHeader {
    uint32_t kind;
    uint32_t in_ch;
    uint32_t out_ch;
    uint32_t kernel;
    uint32_t stride;
    uint32_t dilation;
    uint32_t in_ch_padded;
    int32_t in_zp;
    int32_t out_zp;
    int32_t clamp_min;
    int32_t clamp_max;
    uint32_t w_bytes;
    uint32_t reserved[4];
};
static_assert(sizeof(ConvHeader) == 64);

struct AddRecord {
    int32_t a_zp;
    int32_t a_mult;
    int32_t a_shift;
    int32_t b_zp;
    int32_t b_mult;
    int32_t b_shift;
    int32_t out_zp;
    int32_t clamp_min;
    int32_t clamp_max;
    int32_t reserved[7];
};
static_assert(sizeof(AddRecord) == 64);

struct Stage2AuxHeader {
    uint32_t num_blocks;
    uint32_t flags;        // bit0=pyramid, bit1=dual_features, bit2=pyramid_6zone, bit3=geom_fusion
    float aux_weight;      // weight on Stage-2B (0..1)
    float gate_thresh;     // early-exit gate on Stage-2A max due prob
    uint32_t reserved[12];
};
static_assert(sizeof(Stage2AuxHeader) == 64);

struct WhisperStage3Header {
    uint32_t n_layers;       // 3 or 4
    uint32_t d_model;        // 384
    uint32_t n_heads;        // 6
    uint32_t ffn_dim;        // 1536
    uint32_t n_frames;       // 200 (2.00 s -> 100 tokens after stride-2 conv2)
    uint32_t head_proj_dim;  // 128
    uint32_t fc1_dim;        // 192
    uint32_t has_bias_mask;  // bit0=k_proj_has_bias (0 for Whisper)
    float stage3_thresh[4];  // per-keyword Stage-3 accept thresholds
    float blend_weight;      // weight on Stage-3 in geom PoE with Stage-2 (1.0 = pure Stage-3 gate)
    uint32_t reserved[3];
};
static_assert(sizeof(WhisperStage3Header) == 64);

struct W8LinearHeader {
    uint32_t out_ch;
    uint32_t in_ch;
    uint32_t in_ch_padded;   // multiple of 16 for ARMv8.2 SDOT
    uint32_t kernel;         // 1 for Linear, 3 for Conv1d
    uint32_t stride;         // 1 or 2
    uint32_t has_bias;       // 1 or 0
    uint32_t w_bytes;        // out_ch * in_ch_padded
    uint32_t reserved[9];
};
static_assert(sizeof(W8LinearHeader) == 64);

struct W8LinearView {
    W8LinearHeader hdr{};
    const int8_t* weights = nullptr;
    const float* w_scale = nullptr;
    const float* bias = nullptr;
};

struct LayerNormView {
    uint32_t dim = 0u;
    const float* gamma = nullptr;
    const float* beta = nullptr;
};

struct WhisperLayerView {
    LayerNormView ln1{};
    W8LinearView q_proj{};
    W8LinearView k_proj{};
    W8LinearView v_proj{};
    W8LinearView out_proj{};
    LayerNormView ln2{};
    W8LinearView fc1{};
    W8LinearView fc2{};
};

struct ConvView {
    ConvHeader hdr{};
    const int8_t* weights = nullptr;
    const int32_t* bias_folded = nullptr;
    const int32_t* mult = nullptr;
    const int8_t* shift = nullptr;
    const float* dequant_scale = nullptr;
};

struct BlockView {
    BlockHeader hdr{};
    ConvView dw{};
    ConvView pw1{};
    ConvView pw2{};
    ConvView skip_proj{};
    AddRecord add{};
};

struct ModelView {
    FileHeader header{};
    CascadeRecord cascade{};
    bool has_stage2 = false;
    bool stage2_temporal_pyramid = false;
    bool stage2_dual_features = false;
    bool stage2_pyramid_6zone = false;
    bool stage2_has_2d_stem = false;
    bool has_stage2_aux = false;
    bool stage2_aux_temporal_pyramid = false;
    bool stage2_aux_dual_features = false;
    bool stage2_aux_pyramid_6zone = false;
    bool stage2_aux_geom = false;
    bool stage2_aux_has_2d_stem = false;
    uint32_t stage2_confirm_mode = 0u;  // 0=legacy, 1=3-of-6, 2=2-hits-no-fast-p0, 3=2-hits-or-p>=2-fast

    bool has_whisper_stage3 = false;

    ConvView s1_stem{};
    BlockView s1_blocks[kMaxStage1Blocks]{};
    ConvView s1_head{};

    ConvView s2_stem_2d[5]{};
    ConvView s2_stem{};
    BlockView s2_blocks[kMaxStage2Blocks]{};
    ConvView s2_fc1{};
    ConvView s2_fc2{};

    Stage2AuxHeader s2_aux_hdr{};
    ConvView s2_aux_stem_2d[5]{};
    ConvView s2_aux_stem{};
    BlockView s2_aux_blocks[kMaxStage2Blocks]{};
    ConvView s2_aux_fc1{};
    ConvView s2_aux_fc2{};

    WhisperStage3Header ws3_hdr{};
    W8LinearView ws3_conv1{};
    W8LinearView ws3_conv2{};
    const float* ws3_pos_embed = nullptr;
    WhisperLayerView ws3_layers[kMaxWhisperLayers]{};
    LayerNormView ws3_enc_ln{};
    W8LinearView ws3_head_proj{};
    LayerNormView ws3_head_ln{};
    W8LinearView ws3_fc1{};
    LayerNormView ws3_fc1_ln{};
    W8LinearView ws3_fc2{};
};

class BinaryReader {
public:
    BinaryReader(const uint8_t* base, size_t size) noexcept : base_(base), size_(size) {}

    template <typename T>
    [[nodiscard]] bool read_struct(T& out) noexcept {
        if (off_ + sizeof(T) > size_) return false;
        std::memcpy(&out, base_ + off_, sizeof(T));
        off_ += align64(sizeof(T));
        return true;
    }

    template <typename T>
    [[nodiscard]] bool view_array(size_t count, const T*& out_ptr) noexcept {
        const size_t bytes = count * sizeof(T);
        const size_t aligned = align64(bytes);
        if (off_ + aligned > size_) return false;
        out_ptr = reinterpret_cast<const T*>(base_ + off_);
        off_ += aligned;
        return true;
    }

    [[nodiscard]] bool read_conv(ConvView& out) noexcept {
        if (!read_struct(out.hdr)) return false;
        if (!view_array<int8_t>(out.hdr.w_bytes, out.weights)) return false;
        if (!view_array<int32_t>(out.hdr.out_ch, out.bias_folded)) return false;
        if (out.hdr.kind != kKindHeadLinear) {
            if (!view_array<int32_t>(out.hdr.out_ch, out.mult)) return false;
            if (!view_array<int8_t>(out.hdr.out_ch, out.shift)) return false;
            out.dequant_scale = nullptr;
        } else {
            out.mult = nullptr;
            out.shift = nullptr;
            if (!view_array<float>(out.hdr.out_ch, out.dequant_scale)) return false;
        }
        return true;
    }

    [[nodiscard]] bool read_block(BlockView& out) noexcept {
        if (!read_struct(out.hdr)) return false;
        if (!read_conv(out.dw)) return false;
        if (!read_conv(out.pw1)) return false;
        if (!read_conv(out.pw2)) return false;
        if (out.hdr.has_skip_proj != 0u) {
            if (!read_conv(out.skip_proj)) return false;
        }
        if (!read_struct(out.add)) return false;
        return true;
    }

    [[nodiscard]] bool read_w8_linear(W8LinearView& out) noexcept {
        if (!read_struct(out.hdr)) return false;
        if (!view_array<int8_t>(out.hdr.w_bytes, out.weights)) return false;
        if (!view_array<float>(out.hdr.out_ch, out.w_scale)) return false;
        if (out.hdr.has_bias != 0u) {
            if (!view_array<float>(out.hdr.out_ch, out.bias)) return false;
        } else {
            out.bias = nullptr;
        }
        return true;
    }

    [[nodiscard]] bool read_layer_norm(uint32_t dim, LayerNormView& out) noexcept {
        out.dim = dim;
        if (!view_array<float>(dim, out.gamma)) return false;
        if (!view_array<float>(dim, out.beta)) return false;
        return true;
    }

private:
    const uint8_t* base_;
    size_t size_;
    size_t off_ = 0;
};

[[nodiscard]] inline bool parse_jaiw_buffer(
    const uint8_t* aligned_buf, size_t total_size, ModelView& out) noexcept {
    if (aligned_buf == nullptr || total_size < sizeof(FileHeader)) return false;
    std::memcpy(&out.header, aligned_buf, sizeof(FileHeader));

    const auto& h = out.header;
    if (h.magic != kFormatMagic || h.version != kFormatVersion) return false;
    if (h.num_keywords == 0u || h.num_keywords > kMaxKeywords) return false;
    if (h.stage1_num_blocks == 0u || h.stage1_num_blocks > kMaxStage1Blocks) return false;
    if (h.stage2_num_blocks > kMaxStage2Blocks) return false;
    if (h.payload_offset < sizeof(FileHeader)) return false;
    if (static_cast<size_t>(h.payload_offset) + static_cast<size_t>(h.payload_bytes) > total_size) {
        return false;
    }

    const uint8_t* payload = aligned_buf + h.payload_offset;
    const uint32_t crc = crc32_ieee(payload, h.payload_bytes);
    if (crc != h.payload_crc32) return false;

    BinaryReader r(payload, h.payload_bytes);
    if (!r.read_struct(out.cascade)) return false;

    if (!r.read_conv(out.s1_stem)) return false;
    for (uint32_t i = 0; i < h.stage1_num_blocks; ++i) {
        if (!r.read_block(out.s1_blocks[i])) return false;
    }
    if (!r.read_conv(out.s1_head)) return false;

    out.has_stage2 = (h.flags & 1u) != 0u;
    out.stage2_temporal_pyramid = (h.flags & 2u) != 0u;
    out.stage2_dual_features = (h.flags & 4u) != 0u;
    out.stage2_pyramid_6zone = (h.flags & 8u) != 0u;
    out.has_stage2_aux = out.has_stage2 && ((h.flags & 16u) != 0u);
    out.stage2_confirm_mode = (((h.flags & 32u) != 0u) ? 1u : 0u) | (((h.flags & 64u) != 0u) ? 2u : 0u);
    out.stage2_has_2d_stem = out.has_stage2 && ((h.flags & 128u) != 0u);
    out.has_whisper_stage3 = out.has_stage2 && ((h.flags & 512u) != 0u);
    if (out.has_stage2) {
        if (h.stage2_num_blocks == 0u) return false;
        if (out.stage2_has_2d_stem) {
            for (uint32_t j = 0; j < 5u; ++j) {
                if (!r.read_conv(out.s2_stem_2d[j])) return false;
            }
        }
        if (!r.read_conv(out.s2_stem)) return false;
        for (uint32_t i = 0; i < h.stage2_num_blocks; ++i) {
            if (!r.read_block(out.s2_blocks[i])) return false;
        }
        if (!r.read_conv(out.s2_fc1)) return false;
        if (!r.read_conv(out.s2_fc2)) return false;
    }
    if (out.has_stage2_aux) {
        if (!r.read_struct(out.s2_aux_hdr)) return false;
        if (out.s2_aux_hdr.num_blocks == 0u || out.s2_aux_hdr.num_blocks > kMaxStage2Blocks) {
            return false;
        }
        out.stage2_aux_temporal_pyramid = (out.s2_aux_hdr.flags & 1u) != 0u;
        out.stage2_aux_dual_features = (out.s2_aux_hdr.flags & 2u) != 0u;
        out.stage2_aux_pyramid_6zone = (out.s2_aux_hdr.flags & 4u) != 0u;
        out.stage2_aux_geom = (out.s2_aux_hdr.flags & 8u) != 0u;
        out.stage2_aux_has_2d_stem = (out.s2_aux_hdr.flags & 16u) != 0u;
        if (out.stage2_aux_has_2d_stem) {
            for (uint32_t j = 0; j < 5u; ++j) {
                if (!r.read_conv(out.s2_aux_stem_2d[j])) return false;
            }
        }
        if (!r.read_conv(out.s2_aux_stem)) return false;
        for (uint32_t i = 0; i < out.s2_aux_hdr.num_blocks; ++i) {
            if (!r.read_block(out.s2_aux_blocks[i])) return false;
        }
        if (!r.read_conv(out.s2_aux_fc1)) return false;
        if (!r.read_conv(out.s2_aux_fc2)) return false;
    }
    if (out.has_whisper_stage3) {
        if (!r.read_struct(out.ws3_hdr)) return false;
        if (out.ws3_hdr.n_layers == 0u || out.ws3_hdr.n_layers > kMaxWhisperLayers) return false;
        if (out.ws3_hdr.d_model == 0u || out.ws3_hdr.d_model > 512u) return false;
        if (out.ws3_hdr.n_frames == 0u || out.ws3_hdr.n_frames > 224u) return false;
        const uint32_t t_tok = (out.ws3_hdr.n_frames + 1u) / 2u;
        if (!r.read_w8_linear(out.ws3_conv1)) return false;
        if (!r.read_w8_linear(out.ws3_conv2)) return false;
        if (!r.view_array<float>(static_cast<size_t>(t_tok) * out.ws3_hdr.d_model, out.ws3_pos_embed)) return false;
        for (uint32_t l = 0; l < out.ws3_hdr.n_layers; ++l) {
            auto& ly = out.ws3_layers[l];
            if (!r.read_layer_norm(out.ws3_hdr.d_model, ly.ln1)) return false;
            if (!r.read_w8_linear(ly.q_proj)) return false;
            if (!r.read_w8_linear(ly.k_proj)) return false;
            if (!r.read_w8_linear(ly.v_proj)) return false;
            if (!r.read_w8_linear(ly.out_proj)) return false;
            if (!r.read_layer_norm(out.ws3_hdr.d_model, ly.ln2)) return false;
            if (!r.read_w8_linear(ly.fc1)) return false;
            if (!r.read_w8_linear(ly.fc2)) return false;
        }
        if (!r.read_layer_norm(out.ws3_hdr.d_model, out.ws3_enc_ln)) return false;
        if (!r.read_w8_linear(out.ws3_head_proj)) return false;
        if (!r.read_layer_norm(out.ws3_hdr.head_proj_dim, out.ws3_head_ln)) return false;
        if (!r.read_w8_linear(out.ws3_fc1)) return false;
        if (!r.read_layer_norm(out.ws3_hdr.fc1_dim, out.ws3_fc1_ln)) return false;
        if (!r.read_w8_linear(out.ws3_fc2)) return false;
    }

    return true;
}

}  // namespace jaiwake
