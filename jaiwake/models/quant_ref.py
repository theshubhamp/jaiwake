"""Bit-exact pure-INT8/INT32 NumPy reference simulator matching engine/src/quant.hpp."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import List, Optional, Tuple
import numpy as np


def align_up(n: int, alignment: int) -> int:
    return (n + alignment - 1) & ~(alignment - 1)


def compute_quant_multiplier(real_multiplier: float) -> Tuple[int, int]:
    """Decompose real_multiplier > 0 into (int32 mult in [2^30, 2^31-1], int8 shift).

    Exact formula: y = round(x * mult / 2^(31 + shift))
    Supports shift in [-30, 31], covering real_multiplier in [2^-31, 2^30).
    """
    if real_multiplier <= 0.0:
        return 0, 0
    q, exp = math.frexp(real_multiplier)
    mult = int(round(q * (1 << 31)))
    if mult == (1 << 31):
        mult //= 2
        exp += 1
    shift = -exp
    if shift < -30:
        shift = -30
        mult = (1 << 31) - 1
    elif shift > 31:
        shift = 31
        mult = 0
    return int(mult), int(shift)


def mul_shift_s64(x: np.ndarray, mult: np.ndarray | int, shift: np.ndarray | int) -> np.ndarray:
    """Deterministic round-to-nearest-away-from-zero: round(x * mult / 2^(31 + shift))."""
    x64 = np.asarray(x, dtype=np.int64)
    m64 = np.asarray(mult, dtype=np.int64)
    s64 = np.asarray(shift, dtype=np.int64)
    prod = x64 * m64
    total_shift = 31 + s64
    nudge = np.int64(1) << (total_shift - 1)
    pos = (prod + nudge) >> total_shift
    neg = -((-prod + nudge) >> total_shift)
    return np.where(prod >= 0, pos, neg)


def requantize_s32_to_s8(
    acc: np.ndarray,
    mult: np.ndarray,
    shift: np.ndarray,
    out_zp: int,
    clamp_min: int,
    clamp_max: int,
) -> np.ndarray:
    scaled = mul_shift_s64(acc, mult, shift)
    val = scaled + np.int64(out_zp)
    return np.clip(val, clamp_min, clamp_max).astype(np.int8)


def add_quantized_s8(
    a: np.ndarray,
    b: np.ndarray,
    a_zp: int,
    a_mult: int,
    a_shift: int,
    b_zp: int,
    b_mult: int,
    b_shift: int,
    out_zp: int,
    clamp_min: int,
    clamp_max: int,
) -> np.ndarray:
    """High-precision Q8 intermediate quantized residual add matching C++20 engine."""
    a_q8 = mul_shift_s64(a.astype(np.int64) - np.int64(a_zp), a_mult, a_shift)
    b_q8 = mul_shift_s64(b.astype(np.int64) - np.int64(b_zp), b_mult, b_shift)
    s = a_q8 + b_q8
    # Round-to-nearest-away-from-zero division by 256 (>> 8)
    nudge = np.int64(128)
    pos = (s + nudge) >> 8
    neg = -((-s + nudge) >> 8)
    rounded = np.where(s >= 0, pos, neg)
    val = rounded + np.int64(out_zp)
    return np.clip(val, clamp_min, clamp_max).astype(np.int8)


@dataclass
class QConvLayer:
    kind: int  # 0=DENSE_CONV1D, 1=DW_CONV1D, 2=PW_CONV1D, 3=HEAD_LINEAR
    in_ch: int
    out_ch: int
    kernel: int
    stride: int
    dilation: int
    in_ch_padded: int
    in_zp: int
    out_zp: int
    clamp_min: int
    clamp_max: int
    weights: np.ndarray  # int8
    bias_folded: np.ndarray  # int32 [out_ch]
    mult: Optional[np.ndarray] = None  # int32 [out_ch]
    shift: Optional[np.ndarray] = None  # int8 [out_ch]
    dequant_scale: Optional[np.ndarray] = None  # float32 [out_ch]


@dataclass
class QAddParams:
    a_zp: int
    a_mult: int
    a_shift: int
    b_zp: int
    b_mult: int
    b_shift: int
    out_zp: int
    clamp_min: int
    clamp_max: int


@dataclass
class QStage1Block:
    in_ch: int
    mid_ch: int
    out_ch: int
    kernel: int
    dilation: int
    dw: QConvLayer
    pw1: QConvLayer
    pw2: QConvLayer
    skip_proj: Optional[QConvLayer]
    add: QAddParams


@dataclass
class QStage2Block:
    in_ch: int
    mid_ch: int
    out_ch: int
    kernel: int
    stride: int
    dilation: int
    dw: QConvLayer
    pw1: QConvLayer
    pw2: QConvLayer
    skip_proj: Optional[QConvLayer]
    add: QAddParams


@dataclass
class QuantizedBundle:
    num_keywords: int
    n_mels: int
    input_scale: float
    input_zp: int
    stage2_window_frames: int
    stage2_right_ctx_frames: int
    stage1_thresh: Tuple[float, ...]
    stage2_thresh: Tuple[float, ...]
    smooth_frames: Tuple[int, ...]
    cooldown_frames: Tuple[int, ...]
    stage1_stem: QConvLayer
    stage1_blocks: List[QStage1Block]
    stage1_head: QConvLayer
    stage2_stem: Optional[QConvLayer] = None
    stage2_blocks: Optional[List[QStage2Block]] = None
    stage2_fc1: Optional[QConvLayer] = None
    stage2_fc2: Optional[QConvLayer] = None
    stage2_temporal_pyramid: bool = False
    stage2_dual_features: bool = False
    stage2_pyramid_6zone: bool = False
    stage2_stem_2d: Optional[List[QConvLayer]] = None  # [c1, dw2, pw2, dw3, pw3] when 2D stem enabled
    # Optional Early-Exit Gated Stage-2B auxiliary verifier (flags & 16)
    stage2_aux_stem: Optional[QConvLayer] = None
    stage2_aux_blocks: Optional[List[QStage2Block]] = None
    stage2_aux_fc1: Optional[QConvLayer] = None
    stage2_aux_fc2: Optional[QConvLayer] = None
    stage2_aux_temporal_pyramid: bool = False
    stage2_aux_dual_features: bool = False
    stage2_aux_pyramid_6zone: bool = False
    stage2_aux_geom: bool = False
    stage2_aux_stem_2d: Optional[List[QConvLayer]] = None
    stage2_aux_weight: float = 0.50
    stage2_aux_gate: float = 0.12
    # Stage-2 probe confirmation mode: 0=legacy, 1=3-of-6, 2=2-hits-no-fast-p0, 3=2-hits-or-p>=2-fast
    stage2_confirm_mode: int = 0


def _gemv_s8(layer: QConvLayer, x_padded: np.ndarray) -> np.ndarray:
    """Compute int32 GEMV: acc[oc] = bias_folded[oc] + sum_i w[oc, i] * x[i]."""
    # weights shape: [out_ch, in_ch_padded]
    w32 = layer.weights.astype(np.int32)
    x32 = x_padded.astype(np.int32)
    acc = (w32 @ x32) + layer.bias_folded.astype(np.int32)
    return acc.astype(np.int32)


def run_pw_or_dense_s8(layer: QConvLayer, x_vec: np.ndarray) -> np.ndarray:
    """Run PW_CONV1D or flattened DENSE_CONV1D -> int8."""
    if x_vec.shape[0] < layer.in_ch_padded:
        x_pad = np.zeros(layer.in_ch_padded, dtype=np.int8)
        x_pad[: x_vec.shape[0]] = x_vec
    else:
        x_pad = x_vec
    acc = _gemv_s8(layer, x_pad)
    assert layer.mult is not None and layer.shift is not None
    return requantize_s32_to_s8(
        acc, layer.mult, layer.shift, layer.out_zp, layer.clamp_min, layer.clamp_max
    )


def run_head_linear_s32(layer: QConvLayer, x_vec: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Run HEAD_LINEAR -> (int32 acc, float32 logits)."""
    if x_vec.shape[0] < layer.in_ch_padded:
        x_pad = np.zeros(layer.in_ch_padded, dtype=np.int8)
        x_pad[: x_vec.shape[0]] = x_vec
    else:
        x_pad = x_vec
    acc = _gemv_s8(layer, x_pad)
    assert layer.dequant_scale is not None
    logits = acc.astype(np.float32) * layer.dequant_scale.astype(np.float32)
    return acc, logits


class Int8Stage1Reference:
    """Bit-exact streaming INT8 reference for Stage 1."""

    def __init__(self, bundle: QuantizedBundle) -> None:
        self.b = bundle
        self.reset()

    def reset(self) -> None:
        self.frame_idx = 0
        stem = self.b.stage1_stem
        self.stem_buf = np.full((stem.kernel, stem.in_ch), stem.in_zp, dtype=np.int8)
        self.block_bufs: List[np.ndarray] = []
        for blk in self.b.stage1_blocks:
            hist_len = (blk.kernel - 1) * blk.dilation + 1
            self.block_bufs.append(np.full((hist_len, blk.in_ch), blk.dw.in_zp, dtype=np.int8))

    def step(self, frame_s8: np.ndarray) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """Process one 10 ms int8 frame [40]. Emits (acc_s32[4], logits_f32[4]) every 2 frames."""
        assert frame_s8.dtype == np.int8 and frame_s8.shape == (self.b.n_mels,)
        self.stem_buf[:-1] = self.stem_buf[1:]
        self.stem_buf[-1] = frame_s8

        idx = self.frame_idx
        self.frame_idx += 1
        if idx % self.b.stage1_stem.stride != 0:
            return None

        # Flatten [K, C] -> [K*C]
        stem_flat = self.stem_buf.reshape(-1)
        h = run_pw_or_dense_s8(self.b.stage1_stem, stem_flat)

        for i, blk in enumerate(self.b.stage1_blocks):
            buf = self.block_bufs[i]
            buf[:-1] = buf[1:]
            buf[-1] = h

            # Depthwise causal conv over tapped positions
            acc = blk.dw.bias_folded.astype(np.int32).copy()
            hist_len = buf.shape[0]
            for k in range(blk.kernel):
                tap_idx = hist_len - 1 - (blk.kernel - 1 - k) * blk.dilation
                acc += buf[tap_idx].astype(np.int32) * blk.dw.weights[k].astype(np.int32)

            assert blk.dw.mult is not None and blk.dw.shift is not None
            dw_out = requantize_s32_to_s8(
                acc, blk.dw.mult, blk.dw.shift, blk.dw.out_zp, blk.dw.clamp_min, blk.dw.clamp_max
            )
            pw1_out = run_pw_or_dense_s8(blk.pw1, dw_out)
            pw2_out = run_pw_or_dense_s8(blk.pw2, pw1_out)

            skip = run_pw_or_dense_s8(blk.skip_proj, h) if blk.skip_proj is not None else h
            ap = blk.add
            h = add_quantized_s8(
                skip,
                pw2_out,
                ap.a_zp,
                ap.a_mult,
                ap.a_shift,
                ap.b_zp,
                ap.b_mult,
                ap.b_shift,
                ap.out_zp,
                ap.clamp_min,
                ap.clamp_max,
            )

        return run_head_linear_s32(self.b.stage1_head, h)


class Int8Stage2Reference:
    """Bit-exact INT8 reference for Stage 2 bidirectional micro-verifier."""

    def __init__(self, bundle: QuantizedBundle) -> None:
        self.b = bundle

    def run(self, window_s8: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Run verifier over [150, 40] int8 mel window -> (acc_s32[4], logits_f32[4])."""
        assert self.b.stage2_stem is not None
        assert self.b.stage2_blocks is not None
        assert self.b.stage2_fc1 is not None
        assert self.b.stage2_fc2 is not None
        stem = self.b.stage2_stem
        t_in = window_s8.shape[0]
        if self.b.stage2_stem_2d is not None:
            c1, dw2, pw2, dw3, pw3 = self.b.stage2_stem_2d
            n_mels = self.b.n_mels
            c2d = c1.in_ch
            assert window_s8.dtype == np.int8 and window_s8.shape == (
                self.b.stage2_window_frames,
                c2d * n_mels,
            )
            # 1) c1: Conv2d(c2d -> 16, 3x3, s=(2,2), p=(1,1)) -> [T=75, F=20, C=16]
            f1 = (n_mels + 1) // 2
            t1 = (t_in + 1) // 2
            b1 = np.empty((t1, f1, c1.out_ch), dtype=np.int8)
            patch = np.empty(9 * c2d, dtype=np.int8)
            for t in range(t1):
                for f in range(f1):
                    idx = 0
                    for df in range(3):
                        fi = f * 2 + df - 1
                        for dt in range(3):
                            ti = t * 2 + dt - 1
                            if 0 <= fi < n_mels and 0 <= ti < t_in:
                                for c in range(c2d):
                                    patch[idx] = window_s8[ti, c * n_mels + fi]
                                    idx += 1
                            else:
                                for _ in range(c2d):
                                    patch[idx] = np.int8(c1.in_zp)
                                    idx += 1
                    b1[t, f] = run_pw_or_dense_s8(c1, patch)

            # 2) dw2 (s=(2,1)) + pw2 -> [T=75, F=10, C=24]
            f2 = (f1 + 1) // 2
            b2 = np.empty((t1, f2, pw2.out_ch), dtype=np.int8)
            zp2 = np.full(dw2.in_ch, dw2.in_zp, dtype=np.int8)
            assert dw2.mult is not None and dw2.shift is not None
            for t in range(t1):
                for f in range(f2):
                    acc = dw2.bias_folded.astype(np.int32).copy()
                    for df in range(3):
                        fi = f * 2 + df - 1
                        for dt in range(3):
                            ti = t + dt - 1
                            row = b1[ti, fi] if (0 <= fi < f1 and 0 <= ti < t1) else zp2
                            acc += row.astype(np.int32) * dw2.weights[df * 3 + dt].astype(np.int32)
                    dw_o = requantize_s32_to_s8(acc, dw2.mult, dw2.shift, dw2.out_zp, dw2.clamp_min, dw2.clamp_max)
                    b2[t, f] = run_pw_or_dense_s8(pw2, dw_o)

            # 3) dw3 (s=(2,1)) + pw3 -> [T=75, F=5, C=32]
            f3 = (f2 + 1) // 2
            b3 = np.empty((t1, f3, pw3.out_ch), dtype=np.int8)
            zp3 = np.full(dw3.in_ch, dw3.in_zp, dtype=np.int8)
            assert dw3.mult is not None and dw3.shift is not None
            for t in range(t1):
                for f in range(f3):
                    acc = dw3.bias_folded.astype(np.int32).copy()
                    for df in range(3):
                        fi = f * 2 + df - 1
                        for dt in range(3):
                            ti = t + dt - 1
                            row = b2[ti, fi] if (0 <= fi < f2 and 0 <= ti < t1) else zp3
                            acc += row.astype(np.int32) * dw3.weights[df * 3 + dt].astype(np.int32)
                    dw_o = requantize_s32_to_s8(acc, dw3.mult, dw3.shift, dw3.out_zp, dw3.clamp_min, dw3.clamp_max)
                    b3[t, f] = run_pw_or_dense_s8(pw3, dw_o)

            # 4) 1x1 projection [T=75, F*C=160] -> [T=75, stem.out_ch]
            h = np.empty((t1, stem.out_ch), dtype=np.int8)
            for t in range(t1):
                h[t] = run_pw_or_dense_s8(stem, b3[t].reshape(-1))
        else:
            expected_ch = stem.in_ch
            assert window_s8.dtype == np.int8 and window_s8.shape == (
                self.b.stage2_window_frames,
                expected_ch,
            )

            # Stem: symmetric pad = k // 2, stride = 2
            pad = stem.kernel // 2
            t_out = (t_in + 2 * pad - stem.kernel) // stem.stride + 1
            x_pad = np.full((t_in + 2 * pad, stem.in_ch), stem.in_zp, dtype=np.int8)
            x_pad[pad : pad + t_in] = window_s8

            h = np.empty((t_out, stem.out_ch), dtype=np.int8)
            for t in range(t_out):
                start = t * stem.stride
                patch = x_pad[start : start + stem.kernel].reshape(-1)
                h[t] = run_pw_or_dense_s8(stem, patch)

        for blk in self.b.stage2_blocks:
            t_cur = h.shape[0]
            pad_b = ((blk.kernel - 1) * blk.dilation) // 2
            t_next = (t_cur + 2 * pad_b - (blk.kernel - 1) * blk.dilation - 1) // blk.stride + 1
            h_pad = np.full((t_cur + 2 * pad_b, blk.in_ch), blk.dw.in_zp, dtype=np.int8)
            h_pad[pad_b : pad_b + t_cur] = h

            out = np.empty((t_next, blk.out_ch), dtype=np.int8)
            ap = blk.add
            for t in range(t_next):
                base = t * blk.stride
                acc = blk.dw.bias_folded.astype(np.int32).copy()
                for k in range(blk.kernel):
                    acc += (
                        h_pad[base + k * blk.dilation].astype(np.int32)
                        * blk.dw.weights[k].astype(np.int32)
                    )
                assert blk.dw.mult is not None and blk.dw.shift is not None
                dw_o = requantize_s32_to_s8(
                    acc, blk.dw.mult, blk.dw.shift, blk.dw.out_zp, blk.dw.clamp_min, blk.dw.clamp_max
                )
                pw1_o = run_pw_or_dense_s8(blk.pw1, dw_o)
                pw2_o = run_pw_or_dense_s8(blk.pw2, pw1_o)

                src_t = t * blk.stride
                skip = (
                    run_pw_or_dense_s8(blk.skip_proj, h[src_t])
                    if blk.skip_proj is not None
                    else h[src_t]
                )
                out[t] = add_quantized_s8(
                    skip,
                    pw2_o,
                    ap.a_zp,
                    ap.a_mult,
                    ap.a_shift,
                    ap.b_zp,
                    ap.b_mult,
                    ap.b_shift,
                    ap.out_zp,
                    ap.clamp_min,
                    ap.clamp_max,
                )
            h = out

        # Temporal pooling: 6-zone phoneme-order pyramid, 3-zone pyramid, or global (1-zone)
        t_final = h.shape[0]
        if self.b.stage2_pyramid_6zone:
            z1 = (t_final * 10) // 38
            z2 = (t_final * 18) // 38
            z3 = (t_final * 24) // 38
            z4 = (t_final * 29) // 38
            z5 = (t_final * 34) // 38
            zones = ((0, z1), (z1, z2), (z2, z3), (z3, z4), (z4, z5), (z5, t_final))
        elif self.b.stage2_temporal_pyramid:
            z1 = (t_final * 7) // 19
            z2 = (t_final * 14) // 19
            zones = ((0, z1), (z1, z2), (z2, t_final))
        else:
            zones = ((0, t_final),)

        parts = []
        for s, e in zones:
            seg = h[s:e]
            seg_len = e - s
            sums = np.sum(seg.astype(np.int32), axis=0)
            half = seg_len // 2
            avg_p = np.where(
                sums >= 0, (sums + half) // seg_len, -((-sums + half) // seg_len)
            ).astype(np.int8)
            max_p = np.max(seg, axis=0).astype(np.int8)
            parts.append(avg_p)
            parts.append(max_p)
        pooled = np.concatenate(parts, axis=0)

        fc1_out = run_pw_or_dense_s8(self.b.stage2_fc1, pooled)
        return run_head_linear_s32(self.b.stage2_fc2, fc1_out)
