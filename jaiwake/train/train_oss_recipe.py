"""Reproducible training & export recipe for jaiwake v1 (non-commercial / research weights).

Trains the shipped 7.43 MB ARMv8.2-SDOT INT8 bundle (`models/jaiwake_v1.jaiw`) from
public/research speech, noise, and local TTS corpora (Kokoro-82M, Indic Parler-TTS,
Parler-TTS-Mini v1.1, Piper VITS, eSpeak-NG, LibriSpeech, AMI meetings, People's Speech,
Google FLEURS Hindi, Gram Vaani, IndicTTS-Hindi, MUCS/Noisy Hinglish, NPTEL Indian-English,
OpenSLR-28, MUSAN, ESC-50 folds 1-4) and native C++20 self-mined hard negatives.
See MODEL_LICENSE.md for upstream dataset license terms (non-commercial / research only).

Architecture & Export:
  - Stage 1: Causal stride-2 streaming TCN (~280K INT8 params, 1.71 s receptive field)
  - Stage 2A: Distilled 2D-stem 120-ch triple-feature screener (281K INT8, head_hidden=160)
  - Stage 2B: 20 ms onset-block 2D-stem 120-ch verifier (510K INT8, head_hidden=192)
  - Gated Geometric PoE (aux_weight=0.65, aux_gate=0.18, confirm_mode=3)
  - Stage 3: Distilled 3-layer Whisper-tiny phonetic verifier (6.44M W8A8 SDOT params, 2.00 s 80-mel,
    10-zone fine phoneme-order pyramid, distilled from fine-tuned Whisper-small over 521h mined speech;
    runs strictly on Stage-2 wake candidates -> 0% idle CPU)
  - Default thresholds: stage1=[0.22, 0.19, 0.19, 0.17], stage2=[0.26, 0.24, 0.22, 0.20],
    stage3=[0.35, 0.43, 0.23, 0.20]
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import os
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
import pyarrow.parquet as pq
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from jaiwake.config import ModelConfig, Stage2BlockConfig, Stage2Config, load_model_config
from jaiwake.data.align import text_to_phoneme_ids
from jaiwake.data.augment import apply_spec_augment, apply_vtlp, perturb_speed_and_pitch
from jaiwake.data.dataset import (
    Stage1ManifestDataset,
    Stage2WindowDataset,
    UtteranceRecord,
    _extract_warm_pcen,
    _slice_short_isolated_speech,
    collate_stage1,
    read_wav_pcm16,
)
from jaiwake.data.parquet_store import preload_parquet_audio_pool, read_wav_bytes_pcm16
from jaiwake.export import attach_whisper_stage3_to_jaiw, export_jaiw_file, quantize_models_to_bundle
from jaiwake.models import Stage1StreamingModel, Stage2VerifierModel
from jaiwake.train.train import seed_everything, select_device, train_stage1, train_stage2

HOTSPOT_CONFUSABLES: Tuple[str, ...] = (
    "series",
    "serious",
    "seriously",
    "syria",
    "sari",
    "cheery",
    "theory",
    "snooping",
    "spooky",
    "loopy",
    "giant",
    "chai",
    "jar",
    "jade",
    "jake",
    "joy",
    "alexander",
    "alexandra",
    "elixir",
    "a lexer",
)

WINNING_STAGE1_THRESHOLDS: Tuple[float, ...] = (0.22, 0.19, 0.19, 0.17)
WINNING_STAGE2_THRESHOLDS: Tuple[float, ...] = (0.26, 0.24, 0.22, 0.20)
WINNING_STAGE3_THRESHOLDS: Tuple[float, ...] = (0.35, 0.43, 0.23, 0.20)


def make_stage2a_2dfast_config(base_cfg: ModelConfig) -> ModelConfig:
    """281K INT8 2D-stem Stage-2A screener (head_hidden=160, 180 ms right context)."""
    return replace(
        base_cfg,
        stage2=Stage2Config(
            window_frames=150,
            right_context_frames=18,
            stem_channels=80,
            stem_kernel=1,
            stem_stride=1,
            blocks=(
                Stage2BlockConfig(80, 160, 80, 5, 2, 1),
                Stage2BlockConfig(80, 160, 80, 5, 1, 1),
                Stage2BlockConfig(80, 160, 80, 5, 1, 2),
                Stage2BlockConfig(80, 160, 80, 5, 1, 4),
            ),
            head_hidden=160,
            temporal_pyramid=True,
        ),
    )


def make_stage2b_2dpro_config(base_cfg: ModelConfig) -> ModelConfig:
    """510K INT8 2D-stem Stage-2B verifier (20 ms Block-0 onset resolution, head_hidden=192)."""
    return replace(
        base_cfg,
        stage2=Stage2Config(
            window_frames=150,
            right_context_frames=18,
            stem_channels=96,
            stem_kernel=1,
            stem_stride=1,
            blocks=(
                Stage2BlockConfig(96, 160, 96, 5, 1, 1),
                Stage2BlockConfig(96, 192, 128, 5, 2, 1),
                Stage2BlockConfig(128, 224, 128, 5, 1, 2),
                Stage2BlockConfig(128, 224, 128, 5, 1, 4),
                Stage2BlockConfig(128, 192, 96, 5, 1, 2),
            ),
            head_hidden=192,
            temporal_pyramid=True,
        ),
    )


class MmapPCM16Store:
    """Zero-copy OS-page-cached PCM16 audio store for multi-worker DataLoader efficiency."""

    def __init__(self, bin_path: Path, off_path: Path) -> None:
        self.bin_path = str(bin_path)
        self.offsets = np.load(off_path)
        self._mm: Optional[np.ndarray] = None

    def read_pcm16(self, row_idx: int) -> np.ndarray:
        if self._mm is None:
            self._mm = np.memmap(self.bin_path, dtype=np.int16, mode="r")
        s, e = int(self.offsets[row_idx]), int(self.offsets[row_idx + 1])
        return np.array(self._mm[s:e], dtype=np.int16, copy=True)

    def __getstate__(self):
        return {"bin_path": self.bin_path, "offsets": self.offsets}

    def __setstate__(self, state):
        self.bin_path = state["bin_path"]
        self.offsets = state["offsets"]
        self._mm = None


def build_oss_mmap_cache(
    dataset_root: Path, cache_dir: Path, tag: str = "oss_clean"
) -> Tuple[List[UtteranceRecord], MmapPCM16Store]:
    """Build a zero-copy PCM16 mmap from all clean training Parquet shards in `dataset_root/data`."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    bin_p = cache_dir / f"{tag}_pcm16.bin"
    off_p = cache_dir / f"{tag}_offsets.npy"
    meta_p = cache_dir / f"{tag}_records.pt"
    if bin_p.exists() and off_p.exists() and meta_p.exists():
        return torch.load(meta_p, weights_only=False), MmapPCM16Store(bin_p, off_p)

    data_dir = dataset_root / "data"
    hi_files = sorted(data_dir.glob("train_neg_speech_hindi-*.parquet")) or sorted(
        data_dir.glob("hindi_train-*.parquet")
    )
    hi_rel_all: List[str] = []
    for f in hi_files:
        hi_rel_all.extend(pq.read_table(f, columns=["rel_path"]).column("rel_path").to_pylist())
    hi_dev_rel = set(hi_rel_all[-300:])

    eval_prefixes = ("validation-", "eval_", "hindi_eval-", "val_unseen_")
    train_files = sorted(
        p for p in data_dir.glob("*.parquet") if not p.name.startswith(eval_prefixes)
    )

    records: List[UtteranceRecord] = []
    offsets: List[int] = [0]
    cur_sample = 0
    row_idx = 0

    with open(bin_p, "wb") as fout:
        for fpath in train_files:
            pf = pq.ParquetFile(fpath)
            avail = set(pf.schema_arrow.names)
            cols = [
                c
                for c in ("audio", "rel_path", "keyword_id", "end_ms", "weight", "phoneme_ids", "text", "source")
                if c in avail
            ]
            for rg in range(pf.num_row_groups):
                tbl = pf.read_row_group(rg, columns=cols)
                n = tbl.num_rows
                bytes_arr = tbl.column("audio").combine_chunks().field("bytes").to_pylist()
                rps = tbl.column("rel_path").to_pylist() if "rel_path" in avail else [""] * n
                kws = tbl.column("keyword_id").to_pylist() if "keyword_id" in avail else [-1] * n
                ends = tbl.column("end_ms").to_pylist() if "end_ms" in avail else [-1.0] * n
                wts = tbl.column("weight").to_pylist() if "weight" in avail else [1.0] * n
                txts = tbl.column("text").to_pylist() if "text" in avail else [""] * n
                phs = tbl.column("phoneme_ids").to_pylist() if "phoneme_ids" in avail else None

                for i in range(n):
                    rp = str(rps[i] or "")
                    if rp in hi_dev_rel:
                        continue
                    pcm = read_wav_bytes_pcm16(bytes_arr[i])
                    fout.write(pcm.tobytes())
                    cur_sample += len(pcm)
                    offsets.append(cur_sample)

                    txt = str(txts[i] or "")
                    kw_id = int(kws[i])
                    if phs is not None and phs[i]:
                        ph_ids = tuple(int(x) for x in phs[i])
                    elif kw_id >= 0 and txt:
                        ph_ids = tuple(text_to_phoneme_ids(txt))
                    elif kw_id < 0 and txt and len(txt) <= 32 and txt.isascii():
                        ph_ids = tuple(text_to_phoneme_ids(txt))
                    else:
                        ph_ids = ()

                    records.append(
                        UtteranceRecord(
                            audio_path=rp,
                            keyword_id=kw_id,
                            end_ms=float(ends[i]),
                            weight=float(wts[i]),
                            phoneme_ids=ph_ids,
                            text=txt,
                            parquet_row=row_idx,
                        )
                    )
                    row_idx += 1

    np.save(off_p, np.array(offsets, dtype=np.int64))
    torch.save(records, meta_p)
    return records, MmapPCM16Store(bin_p, off_p)


class Stage1OSSDataset(Stage1ManifestDataset):
    """Stage-1 streaming dataset with 45% preceding-speech splicing (65% at 0-35 ms gap) & hard noise."""

    def __getitem__(self, idx: int):
        rec = self.records[idx]
        rng = np.random.default_rng(self.seed + self.epoch * 1_000_003 + idx * 10007)
        if self.audio_store is not None and rec.parquet_row >= 0:
            pcm = self.audio_store.read_pcm16(rec.parquet_row).astype(np.float32) / 32768.0
        else:
            pcm = read_wav_pcm16(rec.audio_path).astype(np.float32) / 32768.0
        end_ms = rec.end_ms

        if self.augment and rng.random() < 0.55:
            pcm, rate = perturb_speed_and_pitch(pcm, rng, rate_range=(0.86, 1.26))
            if end_ms >= 0.0:
                end_ms = end_ms / rate

        canvas = np.zeros(self.clip_samples, dtype=np.float32)
        is_long_neg = (
            self.augment
            and rec.keyword_id < 0
            and end_ms < 0.0
            and len(pcm) > int(1.15 * self.cfg.audio.sample_rate)
        )
        if is_long_neg and rng.random() < 0.15:
            pcm = _slice_short_isolated_speech(pcm, self.cfg.audio.sample_rate, rng)

        if len(pcm) >= self.clip_samples:
            start = 0
            off = int(rng.integers(0, len(pcm) - self.clip_samples + 1)) if self.augment else 0
            canvas[:] = pcm[off : off + self.clip_samples]
        else:
            max_offset = self.clip_samples - len(pcm)
            start = int(rng.integers(0, max_offset + 1)) if self.augment else (max_offset // 2)
            canvas[start : start + len(pcm)] = pcm

        prefix_audio: Optional[np.ndarray] = None
        if self.augment and rec.keyword_id >= 0 and self.speech_pool and rng.random() < 0.45:
            prev_sp = self.speech_pool[int(rng.integers(0, len(self.speech_pool)))]
            gain = float(rng.uniform(0.55, 1.20))
            gap = int(rng.integers(0, 560)) if rng.random() < 0.65 else int(rng.integers(560, 3200))
            if start > gap + 1200:
                avail = start - gap
                take = min(len(prev_sp), avail)
                canvas[avail - take : avail] += prev_sp[-take:] * gain
                canvas = np.clip(canvas, -1.0, 1.0)
            pre_len = int(rng.integers(9600, 19200))
            prefix_audio = (
                prev_sp[:pre_len] * gain
                if len(prev_sp) >= pre_len
                else np.pad(prev_sp * gain, (pre_len - len(prev_sp), 0))
            )
        elif self.augment and rng.random() < 0.45:
            prefix_audio = np.zeros(int(rng.integers(9600, 19200)), dtype=np.float32)

        if self.augment and rec.keyword_id >= 0 and end_ms >= 0.0 and self.speech_pool and rng.random() < 0.25:
            end_sample = start + int(end_ms * self.cfg.audio.sample_rate / 1000.0)
            cmd_start = end_sample + int(rng.integers(0, 1600))
            if cmd_start < self.clip_samples - 1600:
                cmd = self.speech_pool[int(rng.integers(0, len(self.speech_pool)))]
                take = min(len(cmd), self.clip_samples - cmd_start)
                canvas[cmd_start : cmd_start + take] += cmd[:take] * float(rng.uniform(0.5, 1.15))
                canvas = np.clip(canvas, -1.0, 1.0)

        feats = _extract_warm_pcen(
            canvas,
            self.cfg,
            rng,
            do_augment=self.augment,
            noise_paths=self.noise_paths,
            rir_paths=self.rir_paths,
            noise_pool=self.noise_pool,
            rir_pool=self.rir_pool,
            prefix_audio=prefix_audio,
            hard_noise_curriculum=True,
        )
        if self.augment:
            if rng.random() < 0.75:
                feats = apply_vtlp(feats, rng, alpha_range=(0.82, 1.18))
            feats = apply_spec_augment(feats, rng, max_time_width=8)

        t_out = (feats.shape[0] + self.cfg.stage1.stem_stride - 1) // self.cfg.stage1.stem_stride
        targets = np.zeros((t_out, self.cfg.num_keywords), dtype=np.float32)
        if rec.keyword_id >= 0 and end_ms >= 0.0:
            end_sample = start + int(end_ms * self.cfg.audio.sample_rate / 1000.0)
            end_step = end_sample // (self.cfg.audio.hop_length * self.cfg.stage1.stem_stride)
            targets[max(0, end_step - 3) : min(t_out, end_step + 5), rec.keyword_id] = 1.0

        ph_ids = torch.tensor(rec.phoneme_ids[: max(1, t_out // 2)], dtype=torch.long)
        return (
            torch.from_numpy(feats),
            torch.from_numpy(targets),
            torch.tensor(rec.weight, dtype=torch.float32),
            ph_ids,
        )


class Stage2OSSDataset(Stage2WindowDataset):
    """Synchronized per-40-channel 120-ch Stage-2 dataset with 32% preceding-speech splicing."""

    def __getitem__(self, idx: int):
        rec = self.records[idx]
        rng = np.random.default_rng(self.seed + self.epoch * 1_000_003 + idx * 10009)
        if self.audio_store is not None and rec.parquet_row >= 0:
            pcm = self.audio_store.read_pcm16(rec.parquet_row).astype(np.float32) / 32768.0
        else:
            pcm = read_wav_pcm16(rec.audio_path).astype(np.float32) / 32768.0
        end_ms = rec.end_ms

        if self.augment and rng.random() < 0.50:
            pcm, rate = perturb_speed_and_pitch(pcm, rng, rate_range=(0.87, 1.24))
            if end_ms >= 0.0:
                end_ms = end_ms / rate

        canvas = np.zeros(self.win_samples, dtype=np.float32)
        prefix_audio: Optional[np.ndarray] = None
        if rec.keyword_id >= 0 and end_ms >= 0.0:
            jitter = int(rng.integers(-2560, 2561)) if self.augment else 0
            target_end = self.win_samples - self.right_ctx_samples + jitter
            end_samp = int(end_ms * self.cfg.audio.sample_rate / 1000.0)
            src_start = end_samp - target_end
            c0, s0 = max(0, -src_start), max(0, src_start)
            take_w = min(self.win_samples - c0, len(pcm) - s0)
            if take_w > 0:
                canvas[c0 : c0 + take_w] = pcm[s0 : s0 + take_w]

            p_ctx = float(rng.random()) if self.augment else 1.0
            if self.augment and self.speech_pool and p_ctx < 0.32:
                prev_sp = self.speech_pool[int(rng.integers(0, len(self.speech_pool)))]
                gain = float(rng.uniform(0.50, 1.15))
                gap = int(rng.integers(0, 640)) if rng.random() < 0.55 else int(rng.integers(640, 4000))
                if c0 > gap + 1200:
                    avail = c0 - gap
                    take = min(len(prev_sp), avail)
                    canvas[avail - take : avail] += prev_sp[-take:] * gain
                    canvas = np.clip(canvas, -1.0, 1.0)
                pre_len = int(rng.integers(9600, 19200))
                prefix_audio = (
                    prev_sp[:pre_len] * gain
                    if len(prev_sp) >= pre_len
                    else np.pad(prev_sp * gain, (pre_len - len(prev_sp), 0))
                )
            elif self.augment and p_ctx < 0.65:
                prefix_audio = np.zeros(int(rng.integers(9600, 19200)), dtype=np.float32)

            if self.augment and self.speech_pool and rng.random() < 0.28:
                cmd_start = target_end + int(rng.integers(800, 2560))
                if 0 <= cmd_start < self.win_samples - 320:
                    cmd = self.speech_pool[int(rng.integers(0, len(self.speech_pool)))]
                    take = min(len(cmd), self.win_samples - cmd_start)
                    canvas[cmd_start : cmd_start + take] += cmd[:take] * float(rng.uniform(0.5, 1.1))
                    canvas = np.clip(canvas, -1.0, 1.0)
        elif rec.keyword_id < 0 and end_ms >= 0.0:
            right_offset = int(rng.integers(640, 3521)) if self.augment else 2080
            target_peak = self.win_samples - right_offset
            peak_samp = int(end_ms * self.cfg.audio.sample_rate / 1000.0)
            src_start = peak_samp - target_peak
            c0, s0 = max(0, -src_start), max(0, src_start)
            take_w = min(self.win_samples - c0, len(pcm) - s0)
            if take_w > 0:
                canvas[c0 : c0 + take_w] = pcm[s0 : s0 + take_w]
            p_ctx = float(rng.random()) if self.augment else 1.0
            if self.augment and self.speech_pool and c0 > 2400 and p_ctx < 0.15:
                prev_sp = self.speech_pool[int(rng.integers(0, len(self.speech_pool)))]
                gain = float(rng.uniform(0.45, 1.10))
                avail = max(0, c0 - int(rng.integers(0, 3200)))
                if avail > 1200:
                    take = min(len(prev_sp), avail)
                    canvas[avail - take : avail] += prev_sp[-take:] * gain
                    canvas = np.clip(canvas, -1.0, 1.0)
                pre_len = int(rng.integers(9600, 19200))
                prefix_audio = (
                    prev_sp[:pre_len] * gain
                    if len(prev_sp) >= pre_len
                    else np.pad(prev_sp * gain, (pre_len - len(prev_sp), 0))
                )
            elif self.augment and p_ctx < 0.40:
                prefix_audio = np.zeros(int(rng.integers(9600, 19200)), dtype=np.float32)
            if self.augment and self.speech_pool and rng.random() < 0.35:
                cmd_start = (len(pcm) - src_start) + int(rng.integers(320, 2400))
                if 0 <= cmd_start < self.win_samples - 320:
                    cmd = self.speech_pool[int(rng.integers(0, len(self.speech_pool)))]
                    take = min(len(cmd), self.win_samples - cmd_start)
                    canvas[cmd_start : cmd_start + take] += cmd[:take] * float(rng.uniform(0.5, 1.1))
                    canvas = np.clip(canvas, -1.0, 1.0)
        else:
            if (
                self.augment
                and len(pcm) > int(1.15 * self.cfg.audio.sample_rate)
                and len(pcm) != int(2.4 * self.cfg.audio.sample_rate)
                and rng.random() < 0.28
            ):
                pcm = _slice_short_isolated_speech(pcm, self.cfg.audio.sample_rate, rng)
            if len(pcm) >= self.win_samples:
                if len(pcm) == int(2.4 * self.cfg.audio.sample_rate):
                    jitter = int(rng.integers(-1200, 1201)) if self.augment else 0
                    off = max(0, min(len(pcm) - self.win_samples, int(0.65 * self.cfg.audio.sample_rate) + jitter))
                else:
                    off = int(rng.integers(0, len(pcm) - self.win_samples + 1)) if self.augment else 0
                canvas[:] = pcm[off : off + self.win_samples]
                if self.augment and off >= 9600:
                    pre_len = min(off, int(rng.integers(9600, 19200)))
                    prefix_audio = pcm[off - pre_len : off].copy()
            else:
                if self.augment and rng.random() < 0.75:
                    tail_pad = int(rng.integers(0, min(3520, self.win_samples - len(pcm) + 1)))
                    off = max(0, self.win_samples - len(pcm) - tail_pad)
                else:
                    off = int(rng.integers(0, self.win_samples - len(pcm) + 1)) if self.augment else 0
                canvas[off : off + len(pcm)] = pcm
                p_ctx = float(rng.random()) if self.augment else 1.0
                if self.augment and self.speech_pool and off > 2400 and p_ctx < 0.30:
                    prev_sp = self.speech_pool[int(rng.integers(0, len(self.speech_pool)))]
                    gain = float(rng.uniform(0.45, 1.10))
                    avail = max(0, off - int(rng.integers(0, 3200)))
                    if avail > 1200:
                        take = min(len(prev_sp), avail)
                        canvas[avail - take : avail] += prev_sp[-take:] * gain
                        canvas = np.clip(canvas, -1.0, 1.0)
                    pre_len = int(rng.integers(9600, 19200))
                    prefix_audio = (
                        prev_sp[:pre_len] * gain
                        if len(prev_sp) >= pre_len
                        else np.pad(prev_sp * gain, (pre_len - len(prev_sp), 0))
                    )
                elif self.augment and p_ctx < 0.65:
                    prefix_audio = np.zeros(int(rng.integers(9600, 19200)), dtype=np.float32)
                if self.augment and self.speech_pool and rng.random() < 0.30:
                    cmd_start = off + len(pcm) + int(rng.integers(320, 2400))
                    if 0 <= cmd_start < self.win_samples - 320:
                        cmd = self.speech_pool[int(rng.integers(0, len(self.speech_pool)))]
                        take = min(len(cmd), self.win_samples - cmd_start)
                        canvas[cmd_start : cmd_start + take] += cmd[:take] * float(rng.uniform(0.5, 1.1))
                        canvas = np.clip(canvas, -1.0, 1.0)

        feats = _extract_warm_pcen(
            canvas,
            self.cfg,
            rng,
            do_augment=self.augment,
            noise_paths=self.noise_paths,
            rir_paths=self.rir_paths,
            noise_pool=self.noise_pool,
            rir_pool=self.rir_pool,
            prefix_audio=prefix_audio,
            dual_features=self.dual_features,
            triple_features=self.triple_features,
            hard_noise_curriculum=self.hard_noise_curriculum,
        )
        if self.augment:
            if self.triple_features:
                nm = self.cfg.audio.n_mels
                f_pcen, f_lm, f_dlm = feats[:, :nm], feats[:, nm : 2 * nm], feats[:, 2 * nm :]
                if rng.random() < 0.35:
                    seed_v = int(rng.integers(0, 2**31 - 1))
                    f_pcen = apply_vtlp(f_pcen, np.random.default_rng(seed_v), alpha_range=(0.92, 1.08))
                    f_lm = apply_vtlp(f_lm, np.random.default_rng(seed_v), alpha_range=(0.92, 1.08))
                    f_dlm = apply_vtlp(f_dlm, np.random.default_rng(seed_v), alpha_range=(0.92, 1.08))
                if rng.random() < 0.45:
                    seed_s = int(rng.integers(0, 2**31 - 1))
                    f_pcen = apply_spec_augment(
                        f_pcen, np.random.default_rng(seed_s), max_freq_masks=1, max_freq_width=3, max_time_masks=1, max_time_width=4
                    )
                    f_lm = apply_spec_augment(
                        f_lm, np.random.default_rng(seed_s), max_freq_masks=1, max_freq_width=3, max_time_masks=1, max_time_width=4
                    )
                    f_dlm = apply_spec_augment(
                        f_dlm, np.random.default_rng(seed_s), max_freq_masks=1, max_freq_width=3, max_time_masks=1, max_time_width=4
                    )
                p_md = float(rng.random())
                if p_md < 0.20:
                    f_lm = np.full_like(f_lm, 2.0)
                    f_dlm = np.full_like(f_dlm, 2.0)
                elif p_md < 0.26:
                    f_dlm = np.full_like(f_dlm, 2.0)
                elif p_md < 0.30:
                    f_pcen = np.zeros_like(f_pcen)
                feats = np.concatenate([f_pcen, f_lm, f_dlm], axis=1)
            else:
                if rng.random() < 0.35:
                    feats = apply_vtlp(feats, rng, alpha_range=(0.92, 1.08))
                if rng.random() < 0.45:
                    feats = apply_spec_augment(
                        feats, rng, max_freq_masks=1, max_freq_width=3, max_time_masks=1, max_time_width=4
                    )

        target = np.zeros(self.cfg.num_keywords, dtype=np.float32)
        if 0 <= rec.keyword_id < self.cfg.num_keywords:
            target[rec.keyword_id] = 1.0
        if self.return_phonemes:
            ph = (
                torch.tensor(rec.phoneme_ids[:18], dtype=torch.long)
                if rec.phoneme_ids
                else torch.zeros(0, dtype=torch.long)
            )
            return torch.from_numpy(feats), torch.from_numpy(target), torch.tensor(rec.weight, dtype=torch.float32), ph
        return torch.from_numpy(feats), torch.from_numpy(target), torch.tensor(rec.weight, dtype=torch.float32)


def build_oss_sampling_weights(
    recs: Sequence[UtteranceRecord], mode: str = "stage2"
) -> Tuple[List[UtteranceRecord], List[float], Dict[str, int]]:
    """Build 7-bucket balanced sampling & loss weights with protected continuous-speech mined bucket."""
    pos_sums = [0.0] * 4
    bkt_sums = {"conf": 0.0, "hard_sp": 0.0, "hard_cf": 0.0, "hi_sp": 0.0, "en_sp": 0.0, "env": 0.0}
    bkt_cnts = {"pos": 0, "conf": 0, "hard_sp": 0, "hard_cf": 0, "hi_sp": 0, "en_sp": 0, "env": 0}
    loss_recs: List[UtteranceRecord] = []
    tags: List[Tuple[str, int, float]] = []

    for r in recs:
        ap = r.audio_path.lower()
        tl = r.text.strip().lower()
        is_v3_cw = "synth_oss_v3_cw" in ap
        is_v3_indic = "synth_oss_v3_indic" in ap
        is_v3_espeak = "synth_oss_v3_espeak" in ap
        is_v3_piper = "synth_oss_v3_piper" in ap
        is_oss_v2 = "synth_oss_v2_" in ap
        is_oss_indic = "synth_oss_indic_parler" in ap or "synth_oss_v2_indic" in ap or is_v3_indic
        is_oss_parler = "synth_oss_parler_en" in ap or is_v3_cw
        is_oss_kokoro = "synth_oss_kokoro" in ap or "synth_oss_v2_kokoro" in ap
        is_parler = "parler" in ap and not is_oss_indic and not is_oss_parler
        raw_w = max(float(r.weight), 0.1)

        if 0 <= r.keyword_id < 4:
            if is_v3_cw:
                sw = 7.5 * raw_w
            elif is_v3_espeak or is_v3_indic:
                sw = 6.5 * raw_w
            elif is_v3_piper or is_oss_v2:
                sw = 5.5 * raw_w
            elif is_oss_indic or is_parler:
                sw = 5.0 * raw_w
            elif is_oss_parler:
                sw = 4.5 * raw_w
            elif is_oss_kokoro:
                sw = 3.5 * raw_w
            else:
                sw = 2.8 * raw_w
            if "!" in r.text or "?" in r.text:
                sw *= 2.4
            if "," in r.text or "cmd" in ap or "fast" in ap or is_oss_v2 or is_v3_cw:
                sw *= 1.4
            lw = 1.40 if (is_v3_cw or is_v3_espeak or is_v3_indic or is_oss_v2 or is_parler) else 1.15
            pos_sums[r.keyword_id] += sw
            bkt_cnts["pos"] += 1
            tags.append(("pos", r.keyword_id, sw))
        elif (
            "room_noise" in ap
            or "esc50" in ap
            or "musan" in ap
            or "slr28" in ap
            or "mined_v20_env" in ap
            or "mined_v18/room_tr" in ap
            or "mined_v17/room_tr" in ap
        ):
            if "esc50" in ap:
                sw, lw = 15.0, 1.90
            elif "slr28" in ap:
                sw, lw = 14.0, 1.90
            else:
                sw, lw = 1.2, 1.35
            bkt_sums["env"] += sw
            bkt_cnts["env"] += 1
            tags.append(("env", -1, sw))
        elif (
            "mined_conv_s3/" in ap
            or "mined_oss_r5/en_" in ap
            or "mined_oss_r5/hi_" in ap
            or "mined_oss/en_" in ap
            or "mined_oss/hi_" in ap
        ):
            sw = min(raw_w, 4.5) * (6.0 if ("mined_oss_r5/en_" in ap or "mined_conv_s3/" in ap) else 3.5)
            lw = 1.85 if ("mined_oss_r5/" in ap or "mined_conv_s3/" in ap) else 1.65
            bkt_sums["hard_sp"] += sw
            bkt_cnts["hard_sp"] += 1
            tags.append(("hard_sp", -1, sw))
        elif "mined_conv_s3_bg/" in ap:
            if any(x in ap for x in ("gramvaani", "indictts", "hing", "hindi")):
                bkt_sums["hi_sp"] += 1.0
                bkt_cnts["hi_sp"] += 1
                lw = 1.40
                tags.append(("hi_sp", -1, 1.0))
            else:
                bkt_sums["en_sp"] += 1.0
                bkt_cnts["en_sp"] += 1
                lw = 1.45
                tags.append(("en_sp", -1, 1.0))
        elif "hard_neg" in ap or "/round_" in ap or "mined_" in ap:
            sw = min(raw_w, 4.0) * (4.0 if "mined_oss_r5/conf" in ap else 2.5)
            lw = 1.65 if "mined_oss_r5/" in ap else 1.45
            bkt_sums["hard_cf"] += sw
            bkt_cnts["hard_cf"] += 1
            tags.append(("hard_cf", -1, sw))
        elif (
            is_v3_indic
            or is_v3_cw
            or is_v3_espeak
            or is_v3_piper
            or is_oss_v2
            or is_oss_indic
            or is_oss_parler
            or is_oss_kokoro
            or "indian_hard" in ap
            or "hindi_conf" in ap
            or "/synth/" in ap
            or ap.startswith("synth/")
            or r.end_ms >= 0.0
        ):
            sw = (6.0 if (is_v3_indic or is_v3_cw or is_oss_v2) else 4.0) * raw_w
            if tl.startswith(("okay ", "hey ", "hi ")):
                sw *= 1.4
            if "hindi_conf" in ap:
                sw *= 1.8
            if any(w in tl for w in HOTSPOT_CONFUSABLES):
                sw *= 2.2
            lw = 1.70 if (is_v3_indic or is_v3_cw or is_oss_v2) else 1.50
            bkt_sums["conf"] += sw
            bkt_cnts["conf"] += 1
            tags.append(("conf", -1, sw))
        elif "hindi" in ap or "fleurs" in ap:
            bkt_sums["hi_sp"] += 1.0
            bkt_cnts["hi_sp"] += 1
            lw = 1.40
            tags.append(("hi_sp", -1, 1.0))
        else:
            bkt_sums["en_sp"] += 1.0
            bkt_cnts["en_sp"] += 1
            lw = 1.45
            tags.append(("en_sp", -1, 1.0))

        loss_recs.append(
            UtteranceRecord(
                audio_path=r.audio_path,
                keyword_id=r.keyword_id,
                end_ms=r.end_ms,
                weight=lw,
                phoneme_ids=r.phoneme_ids,
                text=r.text,
                parquet_row=r.parquet_row,
            )
        )

    if mode == "stage1":
        fracs = {"pos": 0.19, "conf": 0.08, "hard_sp": 0.14, "hard_cf": 0.06, "hi_sp": 0.12, "en_sp": 0.27, "env": 0.14}
        kw_shares = (0.38, 0.19, 0.21, 0.22)
    else:
        fracs = {"pos": 0.30, "conf": 0.27, "hard_sp": 0.09, "hard_cf": 0.08, "hi_sp": 0.07, "en_sp": 0.08, "env": 0.11}
        kw_shares = (0.29, 0.22, 0.20, 0.29)

    probs = [
        fracs["pos"] * kw_shares[kw] * (sw / max(pos_sums[kw], 1e-12))
        if bkt == "pos"
        else fracs[bkt] * (sw / max(bkt_sums[bkt], 1e-12))
        for bkt, kw, sw in tags
    ]
    return loss_recs, probs, bkt_cnts


def _worker_init(_worker_id: int) -> None:
    torch.set_num_threads(1)


def export_winning_bundle(
    out_path: Path,
    base_cfg: ModelConfig,
    stage1_sd: Dict[str, torch.Tensor],
    stage2a_sd: Dict[str, torch.Tensor],
    stage2b_sd: Dict[str, torch.Tensor],
    s1_thresholds: Tuple[float, ...] = WINNING_STAGE1_THRESHOLDS,
    s2_thresholds: Tuple[float, ...] = WINNING_STAGE2_THRESHOLDS,
    whisper_stage3_ckpt: Optional[Path] = None,
    s3_thresholds: Tuple[float, ...] = WINNING_STAGE3_THRESHOLDS,
) -> int:
    """Quantize and export the winning 3-stage .jaiw bundle (Stage 1 + Gated PoE Stage 2 + optional Whisper Stage 3)."""
    cfg_2a = make_stage2a_2dfast_config(base_cfg)
    cfg_2b = make_stage2b_2dpro_config(base_cfg)
    cfg_exp = replace(
        cfg_2a,
        cascade=replace(
            base_cfg.cascade,
            stage1_thresholds=s1_thresholds,
            stage2_thresholds=s2_thresholds,
        ),
    )

    m1 = Stage1StreamingModel(cfg_exp).eval()
    m1.load_state_dict(stage1_sd, strict=False)
    m2a = Stage2VerifierModel(
        cfg_2a, in_channels=120, pyramid_zones=6, use_fc1_bn=True, use_2d_stem=True, stem2d_channels=(16, 24, 32)
    ).eval()
    m2a.load_state_dict(stage2a_sd, strict=False)
    m2b = Stage2VerifierModel(
        cfg_2b, in_channels=120, pyramid_zones=6, use_fc1_bn=True, use_2d_stem=True, stem2d_channels=(24, 32, 48)
    ).eval()
    m2b.load_state_dict(stage2b_sd, strict=False)

    bundle = quantize_models_to_bundle(
        cfg_exp,
        m1,
        m2a,
        stage2_aux=m2b,
        stage2_aux_weight=0.65,
        stage2_aux_gate=0.18,
        stage2_aux_geom=True,
        stage2_confirm_mode=3,
    )
    export_jaiw_file(bundle, out_path)
    if whisper_stage3_ckpt is not None and Path(whisper_stage3_ckpt).exists():
        attach_whisper_stage3_to_jaiw(
            out_path,
            whisper_stage3_ckpt,
            out_path,
            s3_thresholds=list(s3_thresholds),
            s1_thresholds=list(s1_thresholds),
            s2_thresholds=list(s2_thresholds),
        )
    return out_path.stat().st_size


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproducible jaiwake v1 trainer.")
    parser.add_argument("--dataset-dir", type=Path, default=Path("datasets/hf_consolidated"))
    parser.add_argument("--cache-dir", type=Path, default=Path("datasets/mmap_cache"))
    parser.add_argument("--ckpt-dir", type=Path, default=Path("checkpoints/oss_clean"))
    parser.add_argument("--config", type=Path, default=Path("configs/model_v1.yaml"))
    parser.add_argument("--out-jaiw", type=Path, default=Path("models/jaiwake_v1.jaiw"))
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--workers", type=int, default=max(4, min(10, (os.cpu_count() or 8) - 1)))
    args = parser.parse_args()

    base_cfg = load_model_config(args.config)
    cfg_2a = make_stage2a_2dfast_config(base_cfg)
    cfg_2b = make_stage2b_2dpro_config(base_cfg)
    seed_everything(base_cfg.seed)
    device = select_device(args.device)
    use_amp = device.type == "mps"
    rng = np.random.default_rng(base_cfg.seed)
    args.ckpt_dir.mkdir(parents=True, exist_ok=True)

    recs, store = build_oss_mmap_cache(args.dataset_dir, args.cache_dir)
    noise_pool = preload_parquet_audio_pool(args.dataset_dir, split="noises", max_items=600, split_hint="train", seed=base_cfg.seed)
    rir_pool = preload_parquet_audio_pool(
        args.dataset_dir, split="rirs", max_items=1200, max_samples_per_item=8000, split_hint="train", seed=base_cfg.seed
    )
    en_idx = [r.parquet_row for r in recs if r.keyword_id < 0 and "librispeech" in r.audio_path.lower() and "mined_" not in r.audio_path.lower()]
    hi_idx = [r.parquet_row for r in recs if r.keyword_id < 0 and "hindi_fleurs" in r.audio_path.lower() and "mined_" not in r.audio_path.lower()]
    speech_pool = [
        store.read_pcm16(int(i)).astype(np.float32) / 32768.0
        for i in np.concatenate([
            rng.choice(en_idx, size=min(600, len(en_idx)), replace=False),
            rng.choice(hi_idx, size=min(600, len(hi_idx)), replace=False),
        ])
    ]

    # 1. Stage-1 Causal Streaming TCN
    s1_recs, s1_probs, _ = build_oss_sampling_weights(recs, mode="stage1")
    dl_s1 = DataLoader(
        Stage1OSSDataset(s1_recs, base_cfg, augment=True, noise_pool=noise_pool, rir_pool=rir_pool, speech_pool=speech_pool, audio_store=store, seed=base_cfg.seed + 1),
        batch_size=128,
        sampler=WeightedRandomSampler(s1_probs, num_samples=34000, replacement=True),
        num_workers=args.workers,
        prefetch_factor=3,
        persistent_workers=True,
        pin_memory=(device.type == "cuda"),
        worker_init_fn=_worker_init,
        collate_fn=collate_stage1,
    )
    s1 = train_stage1(
        base_cfg, dl_s1, device, fp32_epochs=18, qat_epochs=4, lr=1.5e-3,
        aux_ctc_weight=0.18, pos_weight=1.72, neg_weight=5.45, use_amp=use_amp,
    )
    torch.save({"stage1": s1.state_dict()}, args.ckpt_dir / "s1_oss.pt")

    # 2. Stage-2B 510K 2D-Pro Teacher/Aux Verifier
    s2_recs, s2_probs, _ = build_oss_sampling_weights(recs, mode="stage2")
    dl_2b = DataLoader(
        Stage2OSSDataset(s2_recs, cfg_2b, augment=True, noise_pool=noise_pool, rir_pool=rir_pool, speech_pool=speech_pool, audio_store=store, return_phonemes=True, triple_features=True, hard_noise_curriculum=True, seed=base_cfg.seed + 2),
        batch_size=256,
        sampler=WeightedRandomSampler(s2_probs, num_samples=48000, replacement=True),
        num_workers=args.workers,
        prefetch_factor=3,
        persistent_workers=True,
        pin_memory=(device.type == "cuda"),
        worker_init_fn=_worker_init,
        collate_fn=collate_stage1,
    )
    s2b_fp_p = args.ckpt_dir / "s2_2dpro_oss_fp32.pt"
    s2b = train_stage2(
        cfg_2b, dl_2b, device, fp32_epochs=26, qat_epochs=4, lr=1.6e-3,
        pos_weight=2.85, neg_weight=2.95, weight_decay=2.5e-3, label_smoothing=0.025,
        select_best_val=False, aux_ctc_weight=0.20, use_bg_softmax=True, ce_mix=0.22,
        in_channels=120, pyramid_zones=6, use_fc1_bn=True, use_2d_stem=True, stem2d_channels=(24, 32, 48),
        fp32_ckpt_path=s2b_fp_p, use_amp=use_amp,
    )
    torch.save({"stage2_2dpro": s2b.state_dict()}, args.ckpt_dir / "s2_2dpro_oss.pt")

    # 3. Stage-2A 281K 2D-Fast Screener (Full-Logit KD from Stage-2B @ T=1.5)
    t_2b = Stage2VerifierModel(
        cfg_2b, in_channels=120, pyramid_zones=6, use_fc1_bn=True, use_2d_stem=True, stem2d_channels=(24, 32, 48)
    ).eval()
    t_2b.load_state_dict(torch.load(s2b_fp_p, map_location="cpu", weights_only=True), strict=True)
    dl_2a = DataLoader(
        Stage2OSSDataset(s2_recs, cfg_2a, augment=True, noise_pool=noise_pool, rir_pool=rir_pool, speech_pool=speech_pool, audio_store=store, return_phonemes=True, triple_features=True, hard_noise_curriculum=True, seed=base_cfg.seed + 3),
        batch_size=256,
        sampler=WeightedRandomSampler(s2_probs, num_samples=48000, replacement=True),
        num_workers=args.workers,
        prefetch_factor=3,
        persistent_workers=True,
        pin_memory=(device.type == "cuda"),
        worker_init_fn=_worker_init,
        collate_fn=collate_stage1,
    )
    s2a = train_stage2(
        cfg_2a, dl_2a, device, fp32_epochs=24, qat_epochs=4, lr=1.8e-3,
        pos_weight=2.85, neg_weight=2.95, weight_decay=2.5e-3, label_smoothing=0.025,
        select_best_val=False, aux_ctc_weight=0.20, use_bg_softmax=True, ce_mix=0.22,
        in_channels=120, pyramid_zones=6, use_fc1_bn=True, use_2d_stem=True, stem2d_channels=(16, 24, 32),
        full_kd_teachers=[t_2b], full_kd_weight=0.55, full_kd_temp=1.50, full_kd_pos_only=False,
        fp32_ckpt_path=args.ckpt_dir / "s2_2dfast160_oss_fp32.pt", use_amp=use_amp,
    )
    torch.save({"stage2_2dfast160": s2a.state_dict()}, args.ckpt_dir / "s2_2dfast160_oss.pt")

    nb = export_winning_bundle(args.out_jaiw, base_cfg, s1.state_dict(), s2a.state_dict(), s2b.state_dict())
    print(f"Exported jaiwake v1 bundle -> {args.out_jaiw} ({nb/1024:.1f} KB)")


if __name__ == "__main__":
    main()
