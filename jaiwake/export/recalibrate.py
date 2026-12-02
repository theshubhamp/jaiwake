"""Lossless .jaiw CascadeRecord threshold recalibration (recomputes CRC32, touches zero weights)."""

from __future__ import annotations

import argparse
from pathlib import Path
import struct
from typing import Optional, Sequence
import zlib

from jaiwake.export.exporter import FORMAT_VERSION, MAGIC


def recalibrate_jaiw_thresholds(
    in_path: Path | str,
    out_path: Path | str,
    stage1_thresh: Sequence[float],
    stage2_thresh: Sequence[float],
    smooth_frames: Optional[Sequence[int]] = None,
    cooldown_frames: Optional[Sequence[int]] = None,
) -> None:
    """Update only the 64-byte CascadeRecord thresholds and recompute the payload CRC32."""
    if len(stage1_thresh) != 4 or len(stage2_thresh) != 4:
        raise ValueError("stage1_thresh and stage2_thresh must each have 4 floats")

    blob = bytearray(Path(in_path).read_bytes())
    if len(blob) < 128:
        raise ValueError("Invalid .jaiw file: too short")

    hdr = list(struct.unpack_from("<4sIIIIIIIIfiIIIII", blob, 0))
    magic, version = hdr[0], hdr[1]
    payload_off, payload_len, old_crc = hdr[11], hdr[12], hdr[13]
    if magic != MAGIC or version != FORMAT_VERSION:
        raise ValueError(f"Unsupported .jaiw header: magic={magic!r} version={version}")
    actual_old_crc = zlib.crc32(blob[payload_off : payload_off + payload_len]) & 0xFFFFFFFF
    if actual_old_crc != old_crc:
        raise ValueError("Input .jaiw failed CRC32 verification")

    old_cas = struct.unpack_from("<4f4f4I4I", blob, payload_off)
    sm = tuple(int(x) for x in (smooth_frames if smooth_frames is not None else old_cas[8:12]))
    cd = tuple(int(x) for x in (cooldown_frames if cooldown_frames is not None else old_cas[12:16]))

    new_cas = struct.pack(
        "<4f4f4I4I",
        *(float(x) for x in stage1_thresh),
        *(float(x) for x in stage2_thresh),
        *sm,
        *cd,
    )
    blob[payload_off : payload_off + 64] = new_cas

    new_crc = zlib.crc32(blob[payload_off : payload_off + payload_len]) & 0xFFFFFFFF
    hdr[13] = new_crc
    struct.pack_into("<4sIIIIIIIIfiIIIII", blob, 0, *hdr)

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_bytes(bytes(blob))


def main() -> None:
    parser = argparse.ArgumentParser(description="Recalibrate baked-in thresholds of a .jaiw file")
    parser.add_argument("--in-model", required=True)
    parser.add_argument("--out-model", required=True)
    parser.add_argument("--s1", nargs=4, type=float, required=True, help="4 Stage-1 thresholds")
    parser.add_argument("--s2", nargs=4, type=float, required=True, help="4 Stage-2 thresholds")
    args = parser.parse_args()

    recalibrate_jaiw_thresholds(args.in_model, args.out_model, args.s1, args.s2)
    print(f"Recalibrated {args.in_model} -> {args.out_model} (s1={args.s1}, s2={args.s2})")


if __name__ == "__main__":
    main()
