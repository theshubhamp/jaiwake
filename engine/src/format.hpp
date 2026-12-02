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

    ConvView s1_stem{};
    BlockView s1_blocks[kMaxStage1Blocks]{};
    ConvView s1_head{};

    ConvView s2_stem{};
    BlockView s2_blocks[kMaxStage2Blocks]{};
    ConvView s2_fc1{};
    ConvView s2_fc2{};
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
    if (out.has_stage2) {
        if (h.stage2_num_blocks == 0u) return false;
        if (!r.read_conv(out.s2_stem)) return false;
        for (uint32_t i = 0; i < h.stage2_num_blocks; ++i) {
            if (!r.read_block(out.s2_blocks[i])) return false;
        }
        if (!r.read_conv(out.s2_fc1)) return false;
        if (!r.read_conv(out.s2_fc2)) return false;
    }

    return true;
}

}  // namespace jaiwake
