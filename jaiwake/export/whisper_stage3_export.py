"""Serialize a distilled WhisperTinyStage3 checkpoint into a pure C++20 ARMv8.2-SDOT .jaiw bundle."""

from __future__ import annotations

from pathlib import Path
import struct
from typing import Dict, List, Optional, Tuple
import zlib
import numpy as np
import torch

from jaiwake.export.exporter import FORMAT_VERSION, MAGIC, _pad64
from jaiwake.models.quant_ref import align_up


def _quantize_w8_per_channel(w_f32: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Symmetric per-output-channel INT8 quantization [-127, 127]."""
    oc = w_f32.shape[0]
    flat = w_f32.reshape(oc, -1).astype(np.float64)
    max_abs = np.max(np.abs(flat), axis=1)
    scales = np.maximum(max_abs / 127.0, 1e-8).astype(np.float32)
    q = np.clip(np.rint(flat / scales[:, None].astype(np.float64)), -127, 127).astype(np.int8)
    return q, scales


def _serialize_w8_linear(
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    kernel: int = 1,
    stride: int = 1,
) -> bytes:
    w_np = weight.detach().cpu().float().numpy()
    if kernel > 1:
        # Conv1d [OC, IC, K] -> [OC, K, IC] -> [OC, K*IC] matching C++ patch order [t-1, t, t+1]
        assert w_np.ndim == 3 and w_np.shape[2] == kernel
        oc, ic, _ = w_np.shape
        w_2d = np.transpose(w_np, (0, 2, 1)).reshape(oc, kernel * ic)
    else:
        assert w_np.ndim == 2
        oc, ic = w_np.shape
        w_2d = w_np

    flat_in = ic * kernel
    in_pad = align_up(flat_in, 16)
    w_q, w_scale = _quantize_w8_per_channel(w_2d)
    w_packed = np.zeros((oc, in_pad), dtype=np.int8)
    w_packed[:, :flat_in] = w_q
    w_bytes = np.ascontiguousarray(w_packed, dtype=np.int8).tobytes()
    has_bias = 1 if bias is not None else 0

    hdr = struct.pack(
        "<7I9I",
        oc,
        ic,
        in_pad,
        kernel,
        stride,
        has_bias,
        len(w_bytes),
        0, 0, 0, 0, 0, 0, 0, 0, 0,
    )
    assert len(hdr) == 64
    parts = [hdr, _pad64(w_bytes), _pad64(np.ascontiguousarray(w_scale, dtype="<f4").tobytes())]
    if bias is not None:
        b_np = bias.detach().cpu().float().numpy()
        parts.append(_pad64(np.ascontiguousarray(b_np, dtype="<f4").tobytes()))
    return b"".join(parts)


def _serialize_ln(gamma: torch.Tensor, beta: torch.Tensor) -> bytes:
    g = np.ascontiguousarray(gamma.detach().cpu().float().numpy(), dtype="<f4").tobytes()
    b = np.ascontiguousarray(beta.detach().cpu().float().numpy(), dtype="<f4").tobytes()
    return _pad64(g) + _pad64(b)


def serialize_whisper_stage3_section(
    sd: Dict[str, torch.Tensor],
    stage3_thresh: Tuple[float, float, float, float] = (0.25, 0.25, 0.25, 0.25),
    blend_weight: float = 1.0,
    n_frames: int = 200,
) -> bytes:
    """Serialize WhisperTinyStage3 state_dict to 64-byte-aligned W8A8 SDOT binary payload."""
    n_layers = len({k.split(".")[2] for k in sd if k.startswith("encoder.layers.")})
    d_model = int(sd["encoder.conv1.weight"].shape[0])
    ffn_dim = int(sd["encoder.layers.0.fc1.weight"].shape[0])
    n_heads = d_model // 64
    head_proj_dim = int(sd["head_proj.weight"].shape[0])
    fc1_dim = int(sd["fc1.weight"].shape[0])
    t_tok = (n_frames + 1) // 2

    hdr = struct.pack(
        "<8I4ff3I",
        n_layers,
        d_model,
        n_heads,
        ffn_dim,
        n_frames,
        head_proj_dim,
        fc1_dim,
        0,
        float(stage3_thresh[0]),
        float(stage3_thresh[1]),
        float(stage3_thresh[2]),
        float(stage3_thresh[3]),
        float(blend_weight),
        0, 0, 0,
    )
    assert len(hdr) == 64

    parts: List[bytes] = [hdr]
    parts.append(_serialize_w8_linear(sd["encoder.conv1.weight"], sd["encoder.conv1.bias"], kernel=3, stride=1))
    parts.append(_serialize_w8_linear(sd["encoder.conv2.weight"], sd["encoder.conv2.bias"], kernel=3, stride=2))
    pos = np.ascontiguousarray(sd["encoder.embed_positions.weight"][:t_tok].detach().cpu().float().numpy(), dtype="<f4").tobytes()
    parts.append(_pad64(pos))

    for l in range(n_layers):
        p = f"encoder.layers.{l}"
        parts.append(_serialize_ln(sd[f"{p}.self_attn_layer_norm.weight"], sd[f"{p}.self_attn_layer_norm.bias"]))
        parts.append(_serialize_w8_linear(sd[f"{p}.self_attn.q_proj.weight"], sd.get(f"{p}.self_attn.q_proj.bias")))
        parts.append(_serialize_w8_linear(sd[f"{p}.self_attn.k_proj.weight"], sd.get(f"{p}.self_attn.k_proj.bias")))
        parts.append(_serialize_w8_linear(sd[f"{p}.self_attn.v_proj.weight"], sd.get(f"{p}.self_attn.v_proj.bias")))
        parts.append(_serialize_w8_linear(sd[f"{p}.self_attn.out_proj.weight"], sd.get(f"{p}.self_attn.out_proj.bias")))
        parts.append(_serialize_ln(sd[f"{p}.final_layer_norm.weight"], sd[f"{p}.final_layer_norm.bias"]))
        parts.append(_serialize_w8_linear(sd[f"{p}.fc1.weight"], sd.get(f"{p}.fc1.bias")))
        parts.append(_serialize_w8_linear(sd[f"{p}.fc2.weight"], sd.get(f"{p}.fc2.bias")))

    parts.append(_serialize_ln(sd["encoder.layer_norm.weight"], sd["encoder.layer_norm.bias"]))
    parts.append(_serialize_w8_linear(sd["head_proj.weight"], sd.get("head_proj.bias")))
    parts.append(_serialize_ln(sd["head_ln.weight"], sd["head_ln.bias"]))
    parts.append(_serialize_w8_linear(sd["fc1.weight"], sd.get("fc1.bias")))
    parts.append(_serialize_ln(sd["fc1_ln.weight"], sd["fc1_ln.bias"]))
    parts.append(_serialize_w8_linear(sd["fc2.weight"], sd.get("fc2.bias")))
    return b"".join(parts)


def attach_whisper_stage3_to_jaiw(
    base_jaiw_path: Path | str,
    whisper_s3_sd: Dict[str, torch.Tensor],
    out_jaiw_path: Path | str,
    s1_thresholds: Optional[Tuple[float, float, float, float]] = None,
    s2_thresholds: Optional[Tuple[float, float, float, float]] = None,
    s3_thresholds: Tuple[float, float, float, float] = (0.25, 0.25, 0.25, 0.25),
    blend_weight: float = 1.0,
) -> int:
    """Attach WhisperTinyStage3 (flags |= 512) onto an existing Stage-1+Stage-2 .jaiw bundle & update CRC32."""
    blob = bytearray(Path(base_jaiw_path).read_bytes())
    (
        magic, version, flags, num_kw, n_mels, s1_n, s2_n, s2_win, s2_rc,
        in_scale, in_zp, payload_off, payload_len, _, r0, r1,
    ) = struct.unpack_from("<4sIIIIIIIIfiIIIII", blob, 0)
    assert magic == MAGIC and version == FORMAT_VERSION
    assert (flags & 1) != 0, "Base .jaiw must have Stage 2"
    assert (flags & 256) == 0 and (flags & 512) == 0, "Base .jaiw must not already contain Stage 3"

    payload = bytearray(blob[payload_off : payload_off + payload_len])
    # Optionally update Stage-1 / Stage-2 cascade thresholds in payload[0:64]
    cas = list(struct.unpack_from("<4f4f4I4I", payload, 0))
    if s1_thresholds is not None:
        cas[0:4] = [float(x) for x in s1_thresholds]
    if s2_thresholds is not None:
        cas[4:8] = [float(x) for x in s2_thresholds]
    struct.pack_into("<4f4f4I4I", payload, 0, *cas)

    ws3_bytes = serialize_whisper_stage3_section(
        whisper_s3_sd, stage3_thresh=s3_thresholds, blend_weight=blend_weight, n_frames=200
    )
    new_payload = bytes(payload) + ws3_bytes
    new_crc = zlib.crc32(new_payload) & 0xFFFFFFFF
    new_flags = flags | 512

    new_hdr = struct.pack(
        "<4sIIIIIIIIfiIIIII",
        magic, version, new_flags, num_kw, n_mels, s1_n, s2_n, s2_win, s2_rc,
        in_scale, in_zp, 64, len(new_payload), new_crc, r0, r1,
    )
    out_p = Path(out_jaiw_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_blob = new_hdr + new_payload
    out_p.write_bytes(out_blob)
    return len(out_blob)
