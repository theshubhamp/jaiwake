"""DET Curve Evaluator (FRR vs. False Accepts/Hour) using the exact native C++20 binary."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Dict, List
import numpy as np

from jaiwake.bindings import NativeJaiwakeEngine
from jaiwake.config import load_keywords_config
from jaiwake.data.dataset import UtteranceRecord, load_manifest, read_wav_pcm16


@dataclass
class DETPoint:
    threshold: float
    tar: float     # True Accept Rate (recall)
    frr: float     # False Reject Rate (1 - TAR)
    fa_per_hr: float


def evaluate_native_det(
    model_path: str,
    positive_records: List[UtteranceRecord],
    negative_wavs: List[str],
    thresholds: List[float] | None = None,
) -> Dict[str, List[DETPoint]]:
    """Run the compiled C++20 SDOT engine over real positives & long negatives to produce DET curves."""
    if thresholds is None:
        thresholds = [0.2, 0.35, 0.5, 0.65, 0.75, 0.85, 0.92]

    kws = load_keywords_config()
    results: Dict[str, List[DETPoint]] = {k.name: [] for k in kws}

    total_neg_hours = 0.0
    neg_pcms = []
    for p in negative_wavs:
        pcm = read_wav_pcm16(p)
        neg_pcms.append(pcm)
        total_neg_hours += len(pcm) / (16000.0 * 3600.0)
    total_neg_hours = max(total_neg_hours, 1e-6)

    with NativeJaiwakeEngine(model_path) as eng:
        for th in thresholds:
            th_tuple = (th, th, th, th)
            eng.set_thresholds((min(th, 0.30),) * 4, th_tuple)

            pos_hits = [0] * 4
            pos_totals = [0] * 4
            for rec in positive_records:
                if rec.keyword_id < 0:
                    continue
                pos_totals[rec.keyword_id] += 1
                pcm = read_wav_pcm16(rec.audio_path)
                # Append 400 ms trailing silence so Stage-2 right-context finishes cleanly
                pcm_pad = np.concatenate([pcm, np.zeros(6400, dtype=np.int16)])
                eng.reset()
                res = eng.process_pcm16(pcm_pad)
                if res.detected_keyword == rec.keyword_id:
                    pos_hits[rec.keyword_id] += 1

            neg_fas = [0] * 4
            for pcm in neg_pcms:
                eng.reset()
                # Stream in 200 ms hops to count distinct triggers across long background audio
                step = 3200
                for off in range(0, len(pcm), step):
                    res = eng.process_pcm16(pcm[off : off + step])
                    if res.detected_keyword >= 0:
                        neg_fas[res.detected_keyword] += 1

            for kw in kws:
                tot = max(pos_totals[kw.id], 1)
                tar = pos_hits[kw.id] / tot
                results[kw.name].append(
                    DETPoint(
                        threshold=th,
                        tar=tar,
                        frr=1.0 - tar,
                        fa_per_hr=neg_fas[kw.id] / total_neg_hours,
                    )
                )

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate .jaiw DET curves via native engine")
    parser.add_argument("--model", required=True, help="Path to .jaiw file")
    parser.add_argument("--positives", required=True, help="JSONL manifest of real positives")
    parser.add_argument("--negatives", nargs="+", required=True, help="16kHz mono negative WAVs")
    args = parser.parse_args()

    pos = load_manifest(args.positives)
    det = evaluate_native_det(args.model, pos, args.negatives)
    for kw_name, pts in det.items():
        print(f"\n=== {kw_name.upper()} ===")
        print(f"{'Thresh':>8} | {'TAR':>7} | {'FRR':>7} | {'FA/hr':>8}")
        for p in pts:
            print(f"{p.threshold:8.2f} | {p.tar*100:6.2f}% | {p.frr*100:6.2f}% | {p.fa_per_hr:8.3f}")


if __name__ == "__main__":
    main()
