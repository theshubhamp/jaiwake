"""High-speed native C++20 cascade-aware hard-negative miner for FAR reduction.

Streams hours of real negative speech & confusables through the compiled libjaiwake
engine (>1,000x realtime), harvesting BOTH Stage-2 survivors (upweighted 8x-12x) and
high-confidence Stage-1 spikes (upweighted 4x-7x) into 2.4 s slices.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence
import numpy as np

from jaiwake.bindings import NativeJaiwakeEngine
from jaiwake.data.dataset import load_manifest, read_wav_pcm16
from jaiwake.data.tts_engines import write_wav_pcm16


KW_NAMES = ("jai", "snoopy", "alexa", "siri")


@dataclass
class MiningStats:
    hours_scanned: float
    files_scanned: int
    harvested_total: int
    harvested_stage2_survivors: int
    harvested_per_kw: Dict[str, int]
    manifest_path: Path


def mine_hard_negatives(
    model_path: Path | str,
    negative_wav_paths: Sequence[Path | str],
    out_dir: Path | str,
    round_num: int = 1,
    mine_threshold: float = 0.20,
    stage2_threshold: float = 0.25,
    cascade_mode: bool = True,
    max_harvest: int = 20_000,
    refractory_sec: float = 1.0,
    lib_path: Path | str | None = None,
    source_tag: Optional[str] = None,
) -> MiningStats:
    """Scan negative WAV/FLAC files with native libjaiwake and slice 2.4 s clips around false spikes."""
    out_root = Path(out_dir)
    wav_dir = out_root / f"round_{round_num}_wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)
    tag = source_tag or f"hard_neg_r{round_num}"
    manifest_path = out_root / f"{tag}.jsonl"

    sr = 16000
    step_samples = 320  # 20 ms ticks
    pre_samples = int(1.9 * sr)
    post_samples = int(0.5 * sr)
    slice_len = pre_samples + post_samples  # 2.4 s = 38,400 samples
    refractory_samples = int(refractory_sec * sr)

    total_samples_scanned = 0
    files_scanned = 0
    harvested = 0
    s2_survivors = 0
    per_kw = {k: 0 for k in KW_NAMES}
    rows: List[dict] = []

    with NativeJaiwakeEngine(model_path, lib_path=lib_path) as eng:
        eng.set_stage2_enabled(cascade_mode)
        eng.set_thresholds((mine_threshold,) * 4, (stage2_threshold,) * 4)

        for wav_p in negative_wav_paths:
            if harvested >= max_harvest:
                break
            try:
                pcm = read_wav_pcm16(wav_p)
            except Exception:
                continue

            files_scanned += 1
            total_samples_scanned += len(pcm)
            eng.reset()
            # Append 300 ms silence so Stage-2 right-context (160 ms) finishes even on short clips
            pcm_eval = np.concatenate([pcm, np.zeros(4800, dtype=np.int16)])
            last_harvest_sample = -refractory_samples

            for off in range(0, len(pcm_eval), step_samples):
                if harvested >= max_harvest:
                    break
                chunk = pcm_eval[off : off + step_samples]
                if len(chunk) < 160:
                    break
                res = eng.process_pcm16(chunk)

                s1_kw = int(np.argmax(res.stage1_probs))
                s1_p = float(res.stage1_probs[s1_kw])
                s2_kw = int(np.argmax(res.stage2_probs))
                s2_p = float(res.stage2_probs[s2_kw]) if res.stage2_ran else 0.0

                is_s2_hit = cascade_mode and res.stage2_ran and s2_p >= stage2_threshold
                is_s1_hit = (not cascade_mode and s1_p >= mine_threshold) or (
                    cascade_mode and s1_p >= max(mine_threshold + 0.15, 0.35)
                )

                if (is_s2_hit or is_s1_hit) and (off - last_harvest_sample) >= refractory_samples:
                    last_harvest_sample = off
                    if is_s2_hit:
                        peak_kw, peak_p = s2_kw, s2_p
                        # Stage-2 fired 160 ms AFTER Stage-1 -> shift anchor back by 160 ms
                        anchor = max(0, off - int(0.16 * sr))
                        adaptive_weight = round(8.0 + 4.0 * min(peak_p, 1.0), 2)
                        s2_survivors += 1
                    else:
                        peak_kw, peak_p = s1_kw, s1_p
                        anchor = off
                        adaptive_weight = round(4.0 + 3.0 * min(peak_p, 1.0), 2)

                    s0 = max(0, anchor - pre_samples)
                    s1 = min(len(pcm), s0 + slice_len)
                    clip = pcm[s0:s1]
                    if len(clip) < slice_len:
                        padded = np.zeros(slice_len, dtype=np.int16)
                        # Place short clips near the end so the trigger aligns with ~1.9s mark
                        pad_off = max(0, pre_samples - (anchor - s0))
                        copy_len = min(len(clip), slice_len - pad_off)
                        padded[pad_off : pad_off + copy_len] = clip[:copy_len]
                        clip = padded

                    out_wav = wav_dir / f"hn_r{round_num}_{harvested:06d}_{KW_NAMES[peak_kw]}.wav"
                    write_wav_pcm16(out_wav, clip, sample_rate=sr)

                    rows.append(
                        {
                            "audio_path": str(out_wav),
                            "keyword_id": -1,
                            "end_ms": -1.0,
                            "weight": adaptive_weight,
                            "source": tag,
                            "stage2_survivor": bool(is_s2_hit),
                            "triggered_kw": KW_NAMES[peak_kw],
                            "peak_prob": round(peak_p, 4),
                            "origin_file": str(wav_p),
                            "origin_offset_sec": round(anchor / float(sr), 2),
                        }
                    )
                    per_kw[KW_NAMES[peak_kw]] += 1
                    harvested += 1

    with open(manifest_path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    return MiningStats(
        hours_scanned=total_samples_scanned / float(sr * 3600.0),
        files_scanned=files_scanned,
        harvested_total=harvested,
        harvested_stage2_survivors=s2_survivors,
        harvested_per_kw=per_kw,
        manifest_path=manifest_path,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Cascade-aware native libjaiwake hard-negative miner")
    parser.add_argument("--model", required=True, help="Path to trained .jaiw bundle")
    parser.add_argument("--negative-manifest", default="", help="JSONL manifest of negative WAVs")
    parser.add_argument("--negative-dir", default="", help="Directory of 16 kHz mono negative WAVs")
    parser.add_argument("--out-dir", required=True, help="Output directory for mined WAVs & JSONL")
    parser.add_argument("--round", type=int, default=1)
    parser.add_argument("--threshold", type=float, default=0.20)
    parser.add_argument("--stage2-threshold", type=float, default=0.25)
    parser.add_argument("--no-cascade", action="store_true")
    parser.add_argument("--max-harvest", type=int, default=20000)
    args = parser.parse_args()

    wav_paths: List[Path] = []
    if args.negative_manifest:
        recs = load_manifest(args.negative_manifest)
        wav_paths.extend(Path(r.audio_path) for r in recs if r.keyword_id < 0)
    if args.negative_dir:
        wav_paths.extend(sorted(Path(args.negative_dir).rglob("*.wav")))

    if not wav_paths:
        raise SystemExit("No negative WAV files found; pass --negative-manifest or --negative-dir")

    stats = mine_hard_negatives(
        model_path=args.model,
        negative_wav_paths=wav_paths,
        out_dir=args.out_dir,
        round_num=args.round,
        mine_threshold=args.threshold,
        stage2_threshold=args.stage2_threshold,
        cascade_mode=not args.no_cascade,
        max_harvest=args.max_harvest,
    )
    print(
        f"Mined {stats.hours_scanned:.2f} hrs ({stats.files_scanned} files) -> "
        f"{stats.harvested_total} hard negatives (s2_survivors={stats.harvested_stage2_survivors}) "
        f"{stats.harvested_per_kw} -> {stats.manifest_path}"
    )


if __name__ == "__main__":
    main()
