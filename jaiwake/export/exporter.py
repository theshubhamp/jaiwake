"""BN folding, per-channel INT8 quantization, and 64-byte-aligned .jaiw serialization."""

from __future__ import annotations

from pathlib import Path
import struct
from typing import List, Optional, Tuple
import zlib
import numpy as np
import torch
import torch.nn as nn

from jaiwake.config import ModelConfig
from jaiwake.models.qat import FakeQuantAct, fold_conv1d_bn
from jaiwake.models.quant_ref import (
    QAddParams,
    QConvLayer,
    QStage1Block,
    QStage2Block,
    QuantizedBundle,
    align_up,
    compute_quant_multiplier,
)
from jaiwake.models.stage1 import CausalConvBNAct, Stage1StreamingModel
from jaiwake.models.stage2 import Stage2VerifierModel, SymConv2dBNAct, SymConvBNAct


MAGIC = b"JAIW"
FORMAT_VERSION = 1

KIND_DENSE_CONV1D = 0
KIND_DW_CONV1D = 1
KIND_PW_CONV1D = 2
KIND_HEAD_LINEAR = 3


def _quantize_weights_per_channel(w_f32: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Symmetric per-output-channel quantization to int8 [-127, 127]."""
    oc = w_f32.shape[0]
    flat = w_f32.reshape(oc, -1)
    max_abs = np.max(np.abs(flat), axis=1)
    scales = np.maximum(max_abs / 127.0, 1e-8).astype(np.float64)
    q = np.clip(np.rint(flat / scales[:, None]), -127, 127).astype(np.int8)
    return q.reshape(w_f32.shape), scales


def _build_qconv_from_conv_bn(
    module: CausalConvBNAct | SymConvBNAct,
    kind: int,
    in_scale: float,
    in_zp: int,
) -> Tuple[QConvLayer, float, int]:
    w_t, b_t = fold_conv1d_bn(module.conv, module.bn)
    w_np = w_t.cpu().numpy().astype(np.float64)  # [OC, IC/groups, K]
    b_np = b_t.cpu().numpy().astype(np.float64)  # [OC]

    assert module.act is not None
    out_scale, out_zp = module.act.get_qparams()
    clamp_min = out_zp if module.act.relu6 else -128
    clamp_max = 127

    w_q, w_scales = _quantize_weights_per_channel(w_np)
    oc = module.out_ch

    # Pack into optimal NEON layout
    if kind == KIND_DW_CONV1D:
        # PyTorch DW weight: [C, 1, K] -> store [K, C] for contiguous SIMD across channels
        w_packed = np.ascontiguousarray(w_q[:, 0, :].T)  # [K, C]
        in_ch_padded = module.in_ch
        w_sum = np.sum(w_packed.astype(np.int64), axis=0)  # [C]
    elif kind == KIND_PW_CONV1D:
        # PyTorch PW weight: [OC, IC, 1] -> store [OC, align16(IC)]
        in_ch_padded = align_up(module.in_ch, 16)
        w_packed = np.zeros((oc, in_ch_padded), dtype=np.int8)
        w_packed[:, : module.in_ch] = w_q[:, :, 0]
        w_sum = np.sum(w_packed.astype(np.int64), axis=1)
    elif kind == KIND_DENSE_CONV1D:
        # PyTorch Conv1d weight: [OC, IC, K] -> flatten [K, IC] as [OC, align16(K * IC)]
        k_ic = module.kernel_size * module.in_ch
        in_ch_padded = align_up(k_ic, 16)
        # Transpose [OC, IC, K] -> [OC, K, IC] so tap k=0..K-1 matches frame ring order
        w_ki = np.transpose(w_q, (0, 2, 1)).reshape(oc, k_ic)
        w_packed = np.zeros((oc, in_ch_padded), dtype=np.int8)
        w_packed[:, :k_ic] = w_ki
        w_sum = np.sum(w_packed.astype(np.int64), axis=1)
    else:
        raise ValueError(f"Unsupported kind: {kind}")

    # Bias in accumulator domain: b_q = round(b / (in_scale * w_scale))
    acc_scales = in_scale * w_scales
    bias_q = np.rint(b_np / acc_scales).astype(np.int64)
    # Pre-fold -in_zp * sum(w) into bias so runtime inner loop does zero zp subtraction!
    bias_folded = (bias_q - np.int64(in_zp) * w_sum).astype(np.int32)

    mults = np.empty(oc, dtype=np.int32)
    shifts = np.empty(oc, dtype=np.int8)
    for c in range(oc):
        m, s = compute_quant_multiplier(float(acc_scales[c] / out_scale))
        mults[c] = m
        shifts[c] = s

    layer = QConvLayer(
        kind=kind,
        in_ch=module.in_ch,
        out_ch=oc,
        kernel=module.kernel_size,
        stride=module.stride,
        dilation=module.dilation,
        in_ch_padded=in_ch_padded,
        in_zp=in_zp,
        out_zp=out_zp,
        clamp_min=clamp_min,
        clamp_max=clamp_max,
        weights=w_packed,
        bias_folded=bias_folded,
        mult=mults,
        shift=shifts,
        dequant_scale=None,
    )
    return layer, out_scale, out_zp


def _build_qlinear(
    linear_or_conv1x1: nn.Linear | nn.Conv1d,
    kind: int,
    in_scale: float,
    in_zp: int,
    act: Optional[FakeQuantAct] = None,
    bn: Optional[nn.BatchNorm1d] = None,
) -> Tuple[QConvLayer, float, int]:
    if isinstance(linear_or_conv1x1, nn.Conv1d):
        w_np = linear_or_conv1x1.weight.detach().cpu().numpy().astype(np.float64)[:, :, 0]
        b_np = (
            linear_or_conv1x1.bias.detach().cpu().numpy().astype(np.float64)
            if linear_or_conv1x1.bias is not None
            else np.zeros(w_np.shape[0], dtype=np.float64)
        )
    else:
        w_np = linear_or_conv1x1.weight.detach().cpu().numpy().astype(np.float64)
        b_np = (
            linear_or_conv1x1.bias.detach().cpu().numpy().astype(np.float64)
            if linear_or_conv1x1.bias is not None
            else np.zeros(w_np.shape[0], dtype=np.float64)
        )

    if bn is not None:
        gamma = bn.weight.detach().cpu().numpy().astype(np.float64)
        beta = bn.bias.detach().cpu().numpy().astype(np.float64)
        mean = bn.running_mean.detach().cpu().numpy().astype(np.float64)
        var = bn.running_var.detach().cpu().numpy().astype(np.float64)
        inv_std = gamma / np.sqrt(var + float(bn.eps))
        w_np = w_np * inv_std[:, None]
        b_np = (b_np - mean) * inv_std + beta

    oc, ic = w_np.shape
    w_q, w_scales = _quantize_weights_per_channel(w_np)
    in_ch_padded = align_up(ic, 16)
    w_packed = np.zeros((oc, in_ch_padded), dtype=np.int8)
    w_packed[:, :ic] = w_q
    w_sum = np.sum(w_packed.astype(np.int64), axis=1)

    acc_scales = in_scale * w_scales
    bias_q = np.rint(b_np / acc_scales).astype(np.int64)
    bias_folded = (bias_q - np.int64(in_zp) * w_sum).astype(np.int32)

    if kind == KIND_HEAD_LINEAR:
        layer = QConvLayer(
            kind=KIND_HEAD_LINEAR,
            in_ch=ic,
            out_ch=oc,
            kernel=1,
            stride=1,
            dilation=1,
            in_ch_padded=in_ch_padded,
            in_zp=in_zp,
            out_zp=0,
            clamp_min=-128,
            clamp_max=127,
            weights=w_packed,
            bias_folded=bias_folded,
            mult=None,
            shift=None,
            dequant_scale=acc_scales.astype(np.float32),
        )
        return layer, 1.0, 0

    assert act is not None
    out_scale, out_zp = act.get_qparams()
    clamp_min = out_zp if act.relu6 else -128
    mults = np.empty(oc, dtype=np.int32)
    shifts = np.empty(oc, dtype=np.int8)
    for c in range(oc):
        m, s = compute_quant_multiplier(float(acc_scales[c] / out_scale))
        mults[c] = m
        shifts[c] = s

    layer = QConvLayer(
        kind=KIND_PW_CONV1D,
        in_ch=ic,
        out_ch=oc,
        kernel=1,
        stride=1,
        dilation=1,
        in_ch_padded=in_ch_padded,
        in_zp=in_zp,
        out_zp=out_zp,
        clamp_min=clamp_min,
        clamp_max=127,
        weights=w_packed,
        bias_folded=bias_folded,
        mult=mults,
        shift=shifts,
        dequant_scale=None,
    )
    return layer, out_scale, out_zp


def _build_qadd(
    a_scale: float,
    a_zp: int,
    b_scale: float,
    b_zp: int,
    out_act: FakeQuantAct,
) -> Tuple[QAddParams, float, int]:
    out_scale, out_zp = out_act.get_qparams()
    clamp_min = out_zp if out_act.relu6 else -128
    # Scale into Q8 (256x) intermediate precision before summing
    a_mult, a_shift = compute_quant_multiplier(256.0 * (a_scale / out_scale))
    b_mult, b_shift = compute_quant_multiplier(256.0 * (b_scale / out_scale))
    params = QAddParams(
        a_zp=a_zp,
        a_mult=a_mult,
        a_shift=a_shift,
        b_zp=b_zp,
        b_mult=b_mult,
        b_shift=b_shift,
        out_zp=out_zp,
        clamp_min=clamp_min,
        clamp_max=127,
    )
    return params, out_scale, out_zp


def _build_qconv2d_from_conv_bn(
    module: SymConv2dBNAct,
    kind: int,
    in_scale: float,
    in_zp: int,
) -> Tuple[QConvLayer, float, int]:
    w = module.conv.weight.detach().float()
    b = (
        module.conv.bias.detach().float()
        if module.conv.bias is not None
        else torch.zeros(module.out_ch, dtype=torch.float32, device=w.device)
    )
    inv_std = module.bn.weight.detach().float() / torch.sqrt(
        module.bn.running_var.detach().float() + float(module.bn.eps)
    )
    w_np = (w * inv_std.view(-1, 1, 1, 1)).cpu().numpy().astype(np.float64)
    b_np = ((b - module.bn.running_mean.detach().float()) * inv_std + module.bn.bias.detach().float()).cpu().numpy().astype(np.float64)

    assert module.act is not None
    out_scale, out_zp = module.act.get_qparams()
    clamp_min = out_zp if module.act.relu6 else -128
    clamp_max = 127
    w_q, w_scales = _quantize_weights_per_channel(w_np)
    oc = module.out_ch
    kh, kw = module.kernel_size

    if kind == KIND_DW_CONV1D:
        # [C, 1, kh, kw] -> [kh*kw, C] in (df, dt) order
        w_packed = np.ascontiguousarray(w_q[:, 0, :, :].reshape(oc, kh * kw).T)
        in_ch_padded = module.in_ch
        w_sum = np.sum(w_packed.astype(np.int64), axis=0)
        k_stored = kh * kw
    elif kind == KIND_PW_CONV1D:
        in_ch_padded = align_up(module.in_ch, 16)
        w_packed = np.zeros((oc, in_ch_padded), dtype=np.int8)
        w_packed[:, : module.in_ch] = w_q[:, :, 0, 0]
        w_sum = np.sum(w_packed.astype(np.int64), axis=1)
        k_stored = 1
    elif kind == KIND_DENSE_CONV1D:
        # [OC, IC, kh, kw] -> [OC, kh, kw, IC] -> [OC, align16(kh*kw*IC)]
        flat = kh * kw * module.in_ch
        in_ch_padded = align_up(flat, 16)
        w_packed = np.zeros((oc, in_ch_padded), dtype=np.int8)
        w_packed[:, :flat] = np.transpose(w_q, (0, 2, 3, 1)).reshape(oc, flat)
        w_sum = np.sum(w_packed.astype(np.int64), axis=1)
        k_stored = kh * kw
    else:
        raise ValueError(f"Unsupported 2D kind: {kind}")

    acc_scales = in_scale * w_scales
    bias_q = np.rint(b_np / acc_scales).astype(np.int64)
    bias_folded = (bias_q - np.int64(in_zp) * w_sum).astype(np.int32)
    mults = np.empty(oc, dtype=np.int32)
    shifts = np.empty(oc, dtype=np.int8)
    for c in range(oc):
        m, s = compute_quant_multiplier(float(acc_scales[c] / out_scale))
        mults[c] = m
        shifts[c] = s

    layer = QConvLayer(
        kind=kind,
        in_ch=module.in_ch,
        out_ch=oc,
        kernel=k_stored,
        stride=module.stride[0],
        dilation=module.stride[1],
        in_ch_padded=in_ch_padded,
        in_zp=in_zp,
        out_zp=out_zp,
        clamp_min=clamp_min,
        clamp_max=clamp_max,
        weights=w_packed,
        bias_folded=bias_folded,
        mult=mults,
        shift=shifts,
        dequant_scale=None,
    )
    return layer, out_scale, out_zp


def _quantize_stage2_net(
    stage2: Stage2VerifierModel,
) -> Tuple[Optional[List[QConvLayer]], QConvLayer, List[QStage2Block], QConvLayer, QConvLayer]:
    stage2.eval()
    s2_in_scale, s2_in_zp = stage2.input_quant.get_qparams()
    stem_2d: Optional[List[QConvLayer]] = None
    if getattr(stage2, "use_2d_stem", False):
        assert stage2.stem2d_c1 is not None and stage2.stem2d_dw2 is not None and stage2.stem2d_pw2 is not None
        assert stage2.stem2d_dw3 is not None and stage2.stem2d_pw3 is not None
        q_c1, sc, zp = _build_qconv2d_from_conv_bn(stage2.stem2d_c1, KIND_DENSE_CONV1D, s2_in_scale, s2_in_zp)
        q_dw2, sc, zp = _build_qconv2d_from_conv_bn(stage2.stem2d_dw2, KIND_DW_CONV1D, sc, zp)
        q_pw2, sc, zp = _build_qconv2d_from_conv_bn(stage2.stem2d_pw2, KIND_PW_CONV1D, sc, zp)
        q_dw3, sc, zp = _build_qconv2d_from_conv_bn(stage2.stem2d_dw3, KIND_DW_CONV1D, sc, zp)
        q_pw3, sc, zp = _build_qconv2d_from_conv_bn(stage2.stem2d_pw3, KIND_PW_CONV1D, sc, zp)
        stem_2d = [q_c1, q_dw2, q_pw2, q_dw3, q_pw3]
        s2_stem, cur_scale, cur_zp = _build_qconv_from_conv_bn(stage2.stem, KIND_PW_CONV1D, sc, zp)
    else:
        s2_stem, cur_scale, cur_zp = _build_qconv_from_conv_bn(
            stage2.stem, KIND_DENSE_CONV1D, s2_in_scale, s2_in_zp
        )
    s2_blocks: List[QStage2Block] = []
    for blk in stage2.blocks:
        x_scale, x_zp = cur_scale, cur_zp
        dw_q, dw_scale, dw_zp = _build_qconv_from_conv_bn(
            blk.dw, KIND_DW_CONV1D, x_scale, x_zp
        )
        pw1_q, pw1_scale, pw1_zp = _build_qconv_from_conv_bn(
            blk.pw1, KIND_PW_CONV1D, dw_scale, dw_zp
        )
        pw2_q, pw2_scale, pw2_zp = _build_qconv_from_conv_bn(
            blk.pw2, KIND_PW_CONV1D, pw1_scale, pw1_zp
        )
        if blk.skip_proj is not None:
            skip_q, skip_scale, skip_zp = _build_qconv_from_conv_bn(
                blk.skip_proj, KIND_PW_CONV1D, x_scale, x_zp
            )
        else:
            skip_q, skip_scale, skip_zp = None, x_scale, x_zp

        add_q, cur_scale, cur_zp = _build_qadd(
            skip_scale, skip_zp, pw2_scale, pw2_zp, blk.out_act
        )
        s2_blocks.append(
            QStage2Block(
                in_ch=blk.cfg.in_ch,
                mid_ch=blk.cfg.mid_ch,
                out_ch=blk.cfg.out_ch,
                kernel=blk.cfg.kernel,
                stride=blk.cfg.stride,
                dilation=blk.cfg.dilation,
                dw=dw_q,
                pw1=pw1_q,
                pw2=pw2_q,
                skip_proj=skip_q,
                add=add_q,
            )
        )
    s2_fc1, fc1_scale, fc1_zp = _build_qlinear(
        stage2.fc1,
        KIND_PW_CONV1D,
        cur_scale,
        cur_zp,
        act=stage2.fc1_act,
        bn=getattr(stage2, "fc1_bn", None),
    )
    s2_fc2, _, _ = _build_qlinear(stage2.fc2, KIND_HEAD_LINEAR, fc1_scale, fc1_zp)
    return stem_2d, s2_stem, s2_blocks, s2_fc1, s2_fc2


@torch.no_grad()
def quantize_models_to_bundle(
    cfg: ModelConfig,
    stage1: Stage1StreamingModel,
    stage2: Optional[Stage2VerifierModel] = None,
    stage2_aux: Optional[Stage2VerifierModel] = None,
    stage2_aux_weight: float = 0.50,
    stage2_aux_gate: float = 0.12,
    stage2_aux_geom: bool = False,
    stage2_confirm_mode: int = 0,
) -> QuantizedBundle:
    """Fold BNs and quantize Stage-1 (and optional Stage-2) PyTorch models to a QuantizedBundle."""
    stage1.eval()
    in_scale, in_zp = stage1.input_quant.get_qparams()

    s1_stem, cur_scale, cur_zp = _build_qconv_from_conv_bn(
        stage1.stem, KIND_DENSE_CONV1D, in_scale, in_zp
    )

    s1_blocks: List[QStage1Block] = []
    for blk in stage1.blocks:
        x_scale, x_zp = cur_scale, cur_zp
        dw_q, dw_scale, dw_zp = _build_qconv_from_conv_bn(blk.dw, KIND_DW_CONV1D, x_scale, x_zp)
        pw1_q, pw1_scale, pw1_zp = _build_qconv_from_conv_bn(
            blk.pw1, KIND_PW_CONV1D, dw_scale, dw_zp
        )
        pw2_q, pw2_scale, pw2_zp = _build_qconv_from_conv_bn(
            blk.pw2, KIND_PW_CONV1D, pw1_scale, pw1_zp
        )
        if blk.skip_proj is not None:
            skip_q, skip_scale, skip_zp = _build_qconv_from_conv_bn(
                blk.skip_proj, KIND_PW_CONV1D, x_scale, x_zp
            )
        else:
            skip_q, skip_scale, skip_zp = None, x_scale, x_zp

        add_q, cur_scale, cur_zp = _build_qadd(skip_scale, skip_zp, pw2_scale, pw2_zp, blk.out_act)
        s1_blocks.append(
            QStage1Block(
                in_ch=blk.cfg.in_ch,
                mid_ch=blk.cfg.mid_ch,
                out_ch=blk.cfg.out_ch,
                kernel=blk.cfg.kernel,
                dilation=blk.cfg.dilation,
                dw=dw_q,
                pw1=pw1_q,
                pw2=pw2_q,
                skip_proj=skip_q,
                add=add_q,
            )
        )

    s1_head, _, _ = _build_qlinear(stage1.wake_head, KIND_HEAD_LINEAR, cur_scale, cur_zp)

    s2_stem_2d: Optional[List[QConvLayer]] = None
    s2_stem = None
    s2_blocks: Optional[List[QStage2Block]] = None
    s2_fc1 = None
    s2_fc2 = None

    if stage2 is not None:
        s2_stem_2d, s2_stem, s2_blocks, s2_fc1, s2_fc2 = _quantize_stage2_net(stage2)

    s2_aux_stem_2d: Optional[List[QConvLayer]] = None
    s2_aux_stem = None
    s2_aux_blocks: Optional[List[QStage2Block]] = None
    s2_aux_fc1 = None
    s2_aux_fc2 = None
    if stage2 is not None and stage2_aux is not None:
        s2_aux_stem_2d, s2_aux_stem, s2_aux_blocks, s2_aux_fc1, s2_aux_fc2 = _quantize_stage2_net(stage2_aux)

    s2_dual = bool(stage2 is not None and getattr(stage2, "in_channels", cfg.audio.n_mels) >= cfg.audio.n_mels * 2)
    s2_p6 = bool(stage2 is not None and getattr(stage2, "pyramid_zones", 3) == 6)
    s2_aux_dual = bool(
        stage2_aux is not None and getattr(stage2_aux, "in_channels", cfg.audio.n_mels) >= cfg.audio.n_mels * 2
    )
    s2_aux_p6 = bool(stage2_aux is not None and getattr(stage2_aux, "pyramid_zones", 3) == 6)

    return QuantizedBundle(
        num_keywords=cfg.num_keywords,
        n_mels=cfg.audio.n_mels,
        input_scale=in_scale,
        input_zp=in_zp,
        stage2_window_frames=cfg.stage2.window_frames,
        stage2_right_ctx_frames=cfg.stage2.right_context_frames,
        stage1_thresh=cfg.cascade.stage1_thresholds,
        stage2_thresh=cfg.cascade.stage2_thresholds,
        smooth_frames=cfg.cascade.smooth_frames,
        cooldown_frames=cfg.cascade.cooldown_frames,
        stage1_stem=s1_stem,
        stage1_blocks=s1_blocks,
        stage1_head=s1_head,
        stage2_stem=s2_stem,
        stage2_blocks=s2_blocks,
        stage2_fc1=s2_fc1,
        stage2_fc2=s2_fc2,
        stage2_temporal_pyramid=bool(stage2 is not None and stage2.temporal_pyramid),
        stage2_dual_features=s2_dual,
        stage2_pyramid_6zone=s2_p6,
        stage2_stem_2d=s2_stem_2d,
        stage2_aux_stem=s2_aux_stem,
        stage2_aux_blocks=s2_aux_blocks,
        stage2_aux_fc1=s2_aux_fc1,
        stage2_aux_fc2=s2_aux_fc2,
        stage2_aux_temporal_pyramid=bool(stage2_aux is not None and stage2_aux.temporal_pyramid),
        stage2_aux_dual_features=s2_aux_dual,
        stage2_aux_pyramid_6zone=s2_aux_p6,
        stage2_aux_geom=bool(stage2_aux_geom),
        stage2_aux_stem_2d=s2_aux_stem_2d,
        stage2_aux_weight=float(stage2_aux_weight),
        stage2_aux_gate=float(stage2_aux_gate),
        stage2_confirm_mode=int(stage2_confirm_mode),
    )


def _pad64(data: bytes) -> bytes:
    rem = len(data) & 63
    return data if rem == 0 else data + b"\x00" * (64 - rem)


def _serialize_conv(layer: QConvLayer) -> bytes:
    w_bytes = np.ascontiguousarray(layer.weights, dtype=np.int8).tobytes()
    b_bytes = np.ascontiguousarray(layer.bias_folded, dtype="<i4").tobytes()
    hdr = struct.pack(
        "<7I4i5I",
        layer.kind,
        layer.in_ch,
        layer.out_ch,
        layer.kernel,
        layer.stride,
        layer.dilation,
        layer.in_ch_padded,
        layer.in_zp,
        layer.out_zp,
        layer.clamp_min,
        layer.clamp_max,
        len(w_bytes),
        0,
        0,
        0,
        0,
    )
    assert len(hdr) == 64
    parts = [hdr, _pad64(w_bytes), _pad64(b_bytes)]
    if layer.kind != KIND_HEAD_LINEAR:
        assert layer.mult is not None and layer.shift is not None
        m_bytes = np.ascontiguousarray(layer.mult, dtype="<i4").tobytes()
        s_bytes = np.ascontiguousarray(layer.shift, dtype=np.int8).tobytes()
        parts.append(_pad64(m_bytes))
        parts.append(_pad64(s_bytes))
    else:
        assert layer.dequant_scale is not None
        dq_bytes = np.ascontiguousarray(layer.dequant_scale, dtype="<f4").tobytes()
        parts.append(_pad64(dq_bytes))
    return b"".join(parts)


def _serialize_add(ap: QAddParams) -> bytes:
    rec = struct.pack(
        "<9i7i",
        ap.a_zp,
        ap.a_mult,
        ap.a_shift,
        ap.b_zp,
        ap.b_mult,
        ap.b_shift,
        ap.out_zp,
        ap.clamp_min,
        ap.clamp_max,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
    )
    assert len(rec) == 64
    return rec


def _serialize_block_hdr(
    in_ch: int, mid_ch: int, out_ch: int, kernel: int, stride: int, dilation: int, has_skip: bool
) -> bytes:
    rec = struct.pack(
        "<16I",
        in_ch,
        mid_ch,
        out_ch,
        kernel,
        stride,
        dilation,
        1 if has_skip else 0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
    )
    assert len(rec) == 64
    return rec


def export_jaiw_file(bundle: QuantizedBundle, path: Path | str) -> int:
    """Serialize QuantizedBundle to a 64-byte-aligned, CRC32-checked .jaiw file."""
    has_s2 = bundle.stage2_stem is not None
    payload_parts: List[bytes] = []

    # Cascade record (64 bytes)
    s1_th = list(bundle.stage1_thresh) + [0.5] * (4 - len(bundle.stage1_thresh))
    s2_th = list(bundle.stage2_thresh) + [0.5] * (4 - len(bundle.stage2_thresh))
    sm = list(bundle.smooth_frames) + [4] * (4 - len(bundle.smooth_frames))
    cd = list(bundle.cooldown_frames) + [40] * (4 - len(bundle.cooldown_frames))
    cascade_rec = struct.pack("<4f4f4I4I", *s1_th[:4], *s2_th[:4], *sm[:4], *cd[:4])
    assert len(cascade_rec) == 64
    payload_parts.append(cascade_rec)

    # Stage 1
    payload_parts.append(_serialize_conv(bundle.stage1_stem))
    for blk in bundle.stage1_blocks:
        payload_parts.append(
            _serialize_block_hdr(
                blk.in_ch, blk.mid_ch, blk.out_ch, blk.kernel, 1, blk.dilation, blk.skip_proj is not None
            )
        )
        payload_parts.append(_serialize_conv(blk.dw))
        payload_parts.append(_serialize_conv(blk.pw1))
        payload_parts.append(_serialize_conv(blk.pw2))
        if blk.skip_proj is not None:
            payload_parts.append(_serialize_conv(blk.skip_proj))
        payload_parts.append(_serialize_add(blk.add))
    payload_parts.append(_serialize_conv(bundle.stage1_head))

    # Stage 2
    if has_s2:
        assert bundle.stage2_stem is not None
        assert bundle.stage2_blocks is not None
        assert bundle.stage2_fc1 is not None
        assert bundle.stage2_fc2 is not None
        if bundle.stage2_stem_2d is not None:
            for l2d in bundle.stage2_stem_2d:
                payload_parts.append(_serialize_conv(l2d))
        payload_parts.append(_serialize_conv(bundle.stage2_stem))
        for blk in bundle.stage2_blocks:
            payload_parts.append(
                _serialize_block_hdr(
                    blk.in_ch,
                    blk.mid_ch,
                    blk.out_ch,
                    blk.kernel,
                    blk.stride,
                    blk.dilation,
                    blk.skip_proj is not None,
                )
            )
            payload_parts.append(_serialize_conv(blk.dw))
            payload_parts.append(_serialize_conv(blk.pw1))
            payload_parts.append(_serialize_conv(blk.pw2))
            if blk.skip_proj is not None:
                payload_parts.append(_serialize_conv(blk.skip_proj))
            payload_parts.append(_serialize_add(blk.add))
        payload_parts.append(_serialize_conv(bundle.stage2_fc1))
        payload_parts.append(_serialize_conv(bundle.stage2_fc2))

    has_s2_aux = bool(has_s2 and bundle.stage2_aux_stem is not None)
    if has_s2_aux:
        assert bundle.stage2_aux_stem is not None
        assert bundle.stage2_aux_blocks is not None
        assert bundle.stage2_aux_fc1 is not None
        assert bundle.stage2_aux_fc2 is not None
        aux_flags = (
            (1 if bundle.stage2_aux_temporal_pyramid else 0)
            | (2 if bundle.stage2_aux_dual_features else 0)
            | (4 if bundle.stage2_aux_pyramid_6zone else 0)
            | (8 if bundle.stage2_aux_geom else 0)
            | (16 if bundle.stage2_aux_stem_2d is not None else 0)
        )
        aux_hdr = struct.pack(
            "<2I2f12I",
            len(bundle.stage2_aux_blocks),
            aux_flags,
            float(bundle.stage2_aux_weight),
            float(bundle.stage2_aux_gate),
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        )
        assert len(aux_hdr) == 64
        payload_parts.append(aux_hdr)
        if bundle.stage2_aux_stem_2d is not None:
            for l2d in bundle.stage2_aux_stem_2d:
                payload_parts.append(_serialize_conv(l2d))
        payload_parts.append(_serialize_conv(bundle.stage2_aux_stem))
        for blk in bundle.stage2_aux_blocks:
            payload_parts.append(
                _serialize_block_hdr(
                    blk.in_ch,
                    blk.mid_ch,
                    blk.out_ch,
                    blk.kernel,
                    blk.stride,
                    blk.dilation,
                    blk.skip_proj is not None,
                )
            )
            payload_parts.append(_serialize_conv(blk.dw))
            payload_parts.append(_serialize_conv(blk.pw1))
            payload_parts.append(_serialize_conv(blk.pw2))
            if blk.skip_proj is not None:
                payload_parts.append(_serialize_conv(blk.skip_proj))
            payload_parts.append(_serialize_add(blk.add))
        payload_parts.append(_serialize_conv(bundle.stage2_aux_fc1))
        payload_parts.append(_serialize_conv(bundle.stage2_aux_fc2))

    payload = b"".join(payload_parts)
    crc = zlib.crc32(payload) & 0xFFFFFFFF

    file_flags = (
        (1 if has_s2 else 0)
        | (2 if (has_s2 and bundle.stage2_temporal_pyramid) else 0)
        | (4 if (has_s2 and bundle.stage2_dual_features) else 0)
        | (8 if (has_s2 and bundle.stage2_pyramid_6zone) else 0)
        | (16 if has_s2_aux else 0)
        | (32 if (bundle.stage2_confirm_mode & 1) else 0)
        | (64 if (bundle.stage2_confirm_mode & 2) else 0)
        | (128 if (has_s2 and bundle.stage2_stem_2d is not None) else 0)
    )
    file_hdr = struct.pack(
        "<4sIIIIIIIIfiIIIII",
        MAGIC,
        FORMAT_VERSION,
        file_flags,
        bundle.num_keywords,
        bundle.n_mels,
        len(bundle.stage1_blocks),
        len(bundle.stage2_blocks) if bundle.stage2_blocks is not None else 0,
        bundle.stage2_window_frames,
        bundle.stage2_right_ctx_frames,
        float(bundle.input_scale),
        int(bundle.input_zp),
        64,
        len(payload),
        crc,
        0,
        0,
    )
    assert len(file_hdr) == 64

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    blob = file_hdr + payload
    out_path.write_bytes(blob)
    return len(blob)


def load_jaiw_bundle(path: Path | str) -> QuantizedBundle:
    """Read and CRC-verify a .jaiw binary back into a Python QuantizedBundle."""
    blob = Path(path).read_bytes()
    if len(blob) < 64:
        raise ValueError("Invalid .jaiw file: too short")

    (
        magic,
        version,
        flags,
        num_kw,
        n_mels,
        s1_n,
        s2_n,
        s2_win,
        s2_rc,
        in_scale,
        in_zp,
        payload_off,
        payload_len,
        crc_expected,
        _,
        _,
    ) = struct.unpack_from("<4sIIIIIIIIfiIIIII", blob, 0)

    if magic != MAGIC or version != FORMAT_VERSION:
        raise ValueError(f"Unsupported .jaiw header: magic={magic!r} version={version}")
    payload = blob[payload_off : payload_off + payload_len]
    if len(payload) != payload_len:
        raise ValueError("Truncated .jaiw payload")
    crc_actual = zlib.crc32(payload) & 0xFFFFFFFF
    if crc_actual != crc_expected:
        raise ValueError(f"CRC mismatch: expected {crc_expected:#x}, got {crc_actual:#x}")

    off = 0

    def read_conv() -> QConvLayer:
        nonlocal off
        (
            kind,
            in_ch,
            out_ch,
            kernel,
            stride,
            dilation,
            in_ch_pad,
            l_in_zp,
            l_out_zp,
            cmin,
            cmax,
            w_bytes,
            _,
            _,
            _,
            _,
        ) = struct.unpack_from("<7I4i5I", payload, off)
        off += 64

        w_raw = np.frombuffer(payload, dtype=np.int8, count=w_bytes, offset=off).copy()
        off += align_up(w_bytes, 64)
        if kind == KIND_DW_CONV1D:
            weights = w_raw.reshape(kernel, in_ch)
        else:
            weights = w_raw.reshape(out_ch, in_ch_pad)

        bias = np.frombuffer(payload, dtype="<i4", count=out_ch, offset=off).copy()
        off += align_up(out_ch * 4, 64)

        if kind != KIND_HEAD_LINEAR:
            mult = np.frombuffer(payload, dtype="<i4", count=out_ch, offset=off).copy()
            off += align_up(out_ch * 4, 64)
            shift = np.frombuffer(payload, dtype=np.int8, count=out_ch, offset=off).copy()
            off += align_up(out_ch, 64)
            dq = None
        else:
            mult = None
            shift = None
            dq = np.frombuffer(payload, dtype="<f4", count=out_ch, offset=off).copy()
            off += align_up(out_ch * 4, 64)

        return QConvLayer(
            kind=kind,
            in_ch=in_ch,
            out_ch=out_ch,
            kernel=kernel,
            stride=stride,
            dilation=dilation,
            in_ch_padded=in_ch_pad,
            in_zp=l_in_zp,
            out_zp=l_out_zp,
            clamp_min=cmin,
            clamp_max=cmax,
            weights=weights,
            bias_folded=bias,
            mult=mult,
            shift=shift,
            dequant_scale=dq,
        )

    def read_add() -> QAddParams:
        nonlocal off
        vals = struct.unpack_from("<9i", payload, off)
        off += 64
        return QAddParams(*vals)

    # Cascade record
    cas = struct.unpack_from("<4f4f4I4I", payload, off)
    off += 64
    s1_th = tuple(cas[0:4])
    s2_th = tuple(cas[4:8])
    sm = tuple(cas[8:12])
    cd = tuple(cas[12:16])

    s1_stem = read_conv()
    s1_blocks: List[QStage1Block] = []
    for _ in range(s1_n):
        in_ch, mid_ch, out_ch, k, _, dil, has_skip = struct.unpack_from("<7I", payload, off)
        off += 64
        dw = read_conv()
        pw1 = read_conv()
        pw2 = read_conv()
        skip = read_conv() if has_skip else None
        add = read_add()
        s1_blocks.append(QStage1Block(in_ch, mid_ch, out_ch, k, dil, dw, pw1, pw2, skip, add))
    s1_head = read_conv()

    s2_stem_2d = None
    s2_stem = None
    s2_blocks = None
    s2_fc1 = None
    s2_fc2 = None
    if flags & 1:
        if flags & 128:
            s2_stem_2d = [read_conv() for _ in range(5)]
        s2_stem = read_conv()
        s2_blocks = []
        for _ in range(s2_n):
            in_ch, mid_ch, out_ch, k, st, dil, has_skip = struct.unpack_from("<7I", payload, off)
            off += 64
            dw = read_conv()
            pw1 = read_conv()
            pw2 = read_conv()
            skip = read_conv() if has_skip else None
            add = read_add()
            s2_blocks.append(QStage2Block(in_ch, mid_ch, out_ch, k, st, dil, dw, pw1, pw2, skip, add))
        s2_fc1 = read_conv()
        s2_fc2 = read_conv()

    s2_aux_stem_2d = None
    s2_aux_stem = None
    s2_aux_blocks = None
    s2_aux_fc1 = None
    s2_aux_fc2 = None
    s2_aux_tp = False
    s2_aux_dual = False
    s2_aux_p6 = False
    s2_aux_geom = False
    s2_aux_w = 0.50
    s2_aux_g = 0.12
    if (flags & 1) and (flags & 16):
        aux_n, aux_flags, s2_aux_w, s2_aux_g = struct.unpack_from("<2I2f", payload, off)
        off += 64
        s2_aux_tp = bool(aux_flags & 1)
        s2_aux_dual = bool(aux_flags & 2)
        s2_aux_p6 = bool(aux_flags & 4)
        s2_aux_geom = bool(aux_flags & 8)
        if aux_flags & 16:
            s2_aux_stem_2d = [read_conv() for _ in range(5)]
        s2_aux_stem = read_conv()
        s2_aux_blocks = []
        for _ in range(aux_n):
            in_ch, mid_ch, out_ch, k, st, dil, has_skip = struct.unpack_from("<7I", payload, off)
            off += 64
            dw = read_conv()
            pw1 = read_conv()
            pw2 = read_conv()
            skip = read_conv() if has_skip else None
            add = read_add()
            s2_aux_blocks.append(QStage2Block(in_ch, mid_ch, out_ch, k, st, dil, dw, pw1, pw2, skip, add))
        s2_aux_fc1 = read_conv()
        s2_aux_fc2 = read_conv()

    confirm_mode = ((1 if (flags & 32) else 0) | (2 if (flags & 64) else 0))

    return QuantizedBundle(
        num_keywords=num_kw,
        n_mels=n_mels,
        input_scale=in_scale,
        input_zp=in_zp,
        stage2_window_frames=s2_win,
        stage2_right_ctx_frames=s2_rc,
        stage1_thresh=s1_th,
        stage2_thresh=s2_th,
        smooth_frames=sm,
        cooldown_frames=cd,
        stage1_stem=s1_stem,
        stage1_blocks=s1_blocks,
        stage1_head=s1_head,
        stage2_stem=s2_stem,
        stage2_blocks=s2_blocks,
        stage2_fc1=s2_fc1,
        stage2_fc2=s2_fc2,
        stage2_temporal_pyramid=bool(flags & 2),
        stage2_dual_features=bool(flags & 4),
        stage2_pyramid_6zone=bool(flags & 8),
        stage2_stem_2d=s2_stem_2d,
        stage2_aux_stem=s2_aux_stem,
        stage2_aux_blocks=s2_aux_blocks,
        stage2_aux_fc1=s2_aux_fc1,
        stage2_aux_fc2=s2_aux_fc2,
        stage2_aux_temporal_pyramid=s2_aux_tp,
        stage2_aux_dual_features=s2_aux_dual,
        stage2_aux_pyramid_6zone=s2_aux_p6,
        stage2_aux_geom=s2_aux_geom,
        stage2_aux_stem_2d=s2_aux_stem_2d,
        stage2_aux_weight=float(s2_aux_w),
        stage2_aux_gate=float(s2_aux_g),
        stage2_confirm_mode=confirm_mode,
    )
