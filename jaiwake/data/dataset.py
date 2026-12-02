"""Reproducible manifest-driven PyTorch Datasets for Stage 1 & Stage 2."""

from __future__ import annotations

from dataclasses import dataclass
import io
import json
from pathlib import Path
from typing import Any, List, Optional, Sequence, Tuple
import wave
import numpy as np
import torch
from torch.utils.data import Dataset

from jaiwake.config import ModelConfig
from jaiwake.data.align import KEYWORD_PHONEMES, PHONEME_TO_ID
from jaiwake.data.augment import (
    apply_spec_augment,
    apply_vtlp,
    augment_waveform,
    perturb_speed_and_pitch,
)
from jaiwake.dsp import extract_pcen_features


@dataclass(frozen=True)
class UtteranceRecord:
    audio_path: str
    keyword_id: int  # -1 for negative/confusable, 0..3 for positive
    end_ms: float    # Word end_ms for positives, or Stage-1 peak_ms for aligned confusables (-1 if unaligned)
    weight: float = 1.0
    phoneme_ids: Tuple[int, ...] = ()
    text: str = ""
    parquet_row: int = -1  # >= 0 when backed by ParquetAudioStore


def load_manifest(path: Path | str) -> List[UtteranceRecord]:
    records: List[UtteranceRecord] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            records.append(
                UtteranceRecord(
                    audio_path=str(row["audio_path"]),
                    keyword_id=int(row["keyword_id"]),
                    end_ms=float(row.get("end_ms", -1.0)),
                    weight=float(row.get("weight", 1.0)),
                    phoneme_ids=tuple(int(x) for x in row.get("phoneme_ids", [])),
                    text=str(row.get("text", "")),
                )
            )
    return records


def build_stage2_sampling_weights(
    records: Sequence[UtteranceRecord],
    num_keywords: int = 4,
    pos_frac: float = 0.28,
    conf_frac: float = 0.34,
    hard_neg_frac: float = 0.23,
    speech_frac: float = 0.15,
) -> List[float]:
    """Stratified 4-bucket sampling weights for Stage-2 training.

    Prevents large general-speech corpora (~150k LibriSpeech clips) from drowning out
    phonetic confusables (~6k clips) and cascade-mined hard negatives.
    """
    pos_w_sums = [0.0] * num_keywords
    conf_w_sum = 0.0
    hard_w_sum = 0.0
    speech_w_sum = 0.0

    _HOTSPOT_CONFS = (
        "chai", "japan", "giant", "jayden", "series", "city", "alexis", "alexander", "snooping", "snooper",
    )
    buckets: List[Tuple[int, float]] = []  # (bucket_id, weight); 0..K-1=pos, -1=conf, -2=hard, -3=speech
    for r in records:
        w = max(float(r.weight), 0.1)
        tl = r.text.strip().lower()
        if 0 <= r.keyword_id < num_keywords:
            if tl.startswith(("hey ", "okay ", "hi ")):
                w *= 2.2
            pos_w_sums[r.keyword_id] += w
            buckets.append((r.keyword_id, w))
        elif "hard_neg" in r.audio_path or "/round_" in r.audio_path:
            hard_w_sum += w
            buckets.append((-2, w))
        elif "/synth/" in r.audio_path or r.audio_path.startswith("synth/") or r.end_ms >= 0.0:
            if tl.startswith("hey "):
                # Neutralize any legacy "Hey <conf>" carrier bias so Zone 0 does not penalize "Hey <kw>"
                w *= 0.15
            elif "chai" in tl:
                w *= 3.0
            elif any(h in tl for h in _HOTSPOT_CONFS):
                w *= 2.0
            conf_w_sum += w
            buckets.append((-1, w))
        else:
            speech_w_sum += w
            buckets.append((-3, w))

    # Redistribute any empty negative bucket cleanly across non-empty negative buckets
    neg_targets = {
        -1: conf_frac if conf_w_sum > 0.0 else 0.0,
        -2: hard_neg_frac if hard_w_sum > 0.0 else 0.0,
        -3: speech_frac if speech_w_sum > 0.0 else 0.0,
    }
    neg_sum = sum(neg_targets.values())
    neg_total_target = 1.0 - pos_frac
    if neg_sum > 0.0:
        scale = neg_total_target / neg_sum
        for k in neg_targets:
            neg_targets[k] *= scale

    active_kws = sum(1 for s in pos_w_sums if s > 0.0)
    per_kw_frac = pos_frac / max(active_kws, 1)

    probs: List[float] = []
    for b, w in buckets:
        if b >= 0:
            probs.append(per_kw_frac * w / max(pos_w_sums[b], 1e-6))
        elif b == -1:
            probs.append(neg_targets[-1] * w / max(conf_w_sum, 1e-6))
        elif b == -2:
            probs.append(neg_targets[-2] * w / max(hard_w_sum, 1e-6))
        else:
            probs.append(neg_targets[-3] * w / max(speech_w_sum, 1e-6))
    return probs


def read_wav_bytes_pcm16(raw_bytes: bytes) -> np.ndarray:
    """Decode WAV/FLAC bytes from memory (mono or multi-channel -> channel 0) as int16 PCM."""
    try:
        with wave.open(io.BytesIO(raw_bytes), "rb") as wf:
            n_ch = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            if sampwidth == 2:
                raw = wf.readframes(wf.getnframes())
                arr = np.frombuffer(raw, dtype="<i2")
                if n_ch > 1:
                    arr = arr[::n_ch]
                return arr.copy()
    except Exception:
        pass
    import soundfile as sf

    audio, _ = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio[:, 0]
    return np.clip(np.rint(audio * 32767.0), -32768, 32767).astype(np.int16)


def read_wav_pcm16(path: str | Path) -> np.ndarray:
    """Read WAV/FLAC audio (mono or multi-channel -> channel 0) as int16 PCM."""
    try:
        with wave.open(str(path), "rb") as wf:
            n_ch = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            if sampwidth == 2:
                raw = wf.readframes(wf.getnframes())
                arr = np.frombuffer(raw, dtype="<i2")
                if n_ch > 1:
                    arr = arr[::n_ch]
                return arr.copy()
    except Exception:
        pass
    import soundfile as sf

    audio, _ = sf.read(str(path), dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio[:, 0]
    return np.clip(np.rint(audio * 32767.0), -32768, 32767).astype(np.int16)


def _sample_random_audio_slice(
    paths: Sequence[str],
    target_len: int,
    rng: np.random.Generator,
    preloaded: Optional[Sequence[np.ndarray]] = None,
) -> Optional[np.ndarray]:
    if preloaded:
        pcm = preloaded[int(rng.integers(0, len(preloaded)))]
    elif paths:
        p = paths[int(rng.integers(0, len(paths)))]
        try:
            pcm = read_wav_pcm16(p).astype(np.float32) / 32768.0
        except Exception:
            return None
    else:
        return None
    if len(pcm) > target_len:
        off = int(rng.integers(0, len(pcm) - target_len + 1))
        return pcm[off : off + target_len]
    return pcm


def preload_audio_pool(
    paths: Sequence[str],
    max_items: int = 2000,
    max_samples_per_item: int = 48000,
    seed: int = 1337,
) -> List[np.ndarray]:
    """Preload a deterministic subset of noise/RIR WAVs into RAM to eliminate FUSE I/O in training."""
    if not paths:
        return []
    rng = np.random.default_rng(seed)
    if len(paths) > max_items:
        idxs = rng.choice(len(paths), size=max_items, replace=False)
        selected = [paths[int(i)] for i in sorted(idxs)]
    else:
        selected = list(paths)
    pool: List[np.ndarray] = []
    for p in selected:
        try:
            arr = read_wav_pcm16(p).astype(np.float32) / 32768.0
            if len(arr) > max_samples_per_item:
                arr = arr[:max_samples_per_item].copy()
            if len(arr) >= 64:
                pool.append(arr)
        except Exception:
            continue
    return pool


def collate_stage1(batch):
    """Collate variable-length phoneme sequences cleanly for Stage-1 multi-task CTC training."""
    feats = torch.stack([b[0] for b in batch], dim=0)
    targets = torch.stack([b[1] for b in batch], dim=0)
    weights = torch.stack([b[2] for b in batch], dim=0)
    ph_seqs = [b[3] for b in batch]
    ph_lengths = torch.tensor([len(s) for s in ph_seqs], dtype=torch.long)
    if int(ph_lengths.sum().item()) > 0:
        ph_flat = torch.cat([s for s in ph_seqs if len(s) > 0], dim=0)
    else:
        ph_flat = torch.zeros(0, dtype=torch.long)
    return feats, targets, weights, ph_flat, ph_lengths


class Stage1ManifestDataset(Dataset):
    """Generates fixed-length 2.4 s (240 frames @ 100 Hz) streams with crisp end-of-word & phoneme targets."""

    def __init__(
        self,
        records: List[UtteranceRecord],
        cfg: ModelConfig,
        clip_frames: int = 240,
        augment: bool = True,
        noise_paths: Optional[Sequence[str]] = None,
        rir_paths: Optional[Sequence[str]] = None,
        noise_pool: Optional[Sequence[np.ndarray]] = None,
        rir_pool: Optional[Sequence[np.ndarray]] = None,
        speech_pool: Optional[Sequence[np.ndarray]] = None,
        audio_store: Optional[Any] = None,
        seed: int = 1337,
    ) -> None:
        self.records = records
        self.cfg = cfg
        self.clip_frames = clip_frames
        self.clip_samples = clip_frames * cfg.audio.hop_length
        self.augment = augment
        self.noise_paths = list(noise_paths) if noise_paths else []
        self.rir_paths = list(rir_paths) if rir_paths else []
        self.noise_pool = list(noise_pool) if noise_pool else None
        self.rir_pool = list(rir_pool) if rir_pool else None
        self.speech_pool = list(speech_pool) if speech_pool else None
        self.audio_store = audio_store
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int):
        rec = self.records[idx]
        rng = np.random.default_rng(self.seed + self.epoch * 1_000_003 + idx * 10007)
        if self.audio_store is not None and rec.parquet_row >= 0:
            pcm = self.audio_store.read_pcm16(rec.parquet_row).astype(np.float32) / 32768.0
        else:
            pcm = read_wav_pcm16(rec.audio_path).astype(np.float32) / 32768.0
        end_ms = rec.end_ms

        # Speed/pitch vocal-tract jitter (50% prob, covering crisp real human cadence without shrinking below SpecAugment masks)
        if self.augment and rng.random() < 0.50:
            pcm, rate = perturb_speed_and_pitch(pcm, rng, rate_range=(0.88, 1.20))
            if end_ms >= 0.0:
                end_ms = end_ms / rate

        canvas = np.zeros(self.clip_samples, dtype=np.float32)
        if len(pcm) >= self.clip_samples:
            start = 0
            canvas[:] = pcm[: self.clip_samples]
        else:
            max_offset = self.clip_samples - len(pcm)
            start = int(rng.integers(0, max_offset + 1)) if self.augment else (max_offset // 2)
            canvas[start : start + len(pcm)] = pcm

        # Continuous-command splicing (35% of positives): append real speech 35-140 ms after word end
        if self.augment and rec.keyword_id >= 0 and end_ms >= 0.0 and self.speech_pool and rng.random() < 0.35:
            end_sample = start + int(end_ms * self.cfg.audio.sample_rate / 1000.0)
            gap = int(rng.integers(560, 2240))  # 35-140 ms
            cmd_start = end_sample + gap
            if cmd_start < self.clip_samples - 1600:
                cmd = self.speech_pool[int(rng.integers(0, len(self.speech_pool)))]
                rem = self.clip_samples - cmd_start
                take = min(len(cmd), rem)
                gain = float(rng.uniform(0.5, 1.1))
                canvas[cmd_start : cmd_start + take] += cmd[:take] * gain
                canvas = np.clip(canvas, -1.0, 1.0)

        # Keep 15% of training examples acoustically clean so near-field accuracy stays sharp
        if self.augment and rng.random() < 0.85:
            noise = _sample_random_audio_slice(
                self.noise_paths, self.clip_samples, rng, preloaded=self.noise_pool
            )
            rir = _sample_random_audio_slice(
                self.rir_paths, 8000, rng, preloaded=self.rir_pool
            )
            canvas = augment_waveform(
                canvas, rng, noise_f32=noise, rir_f32=rir, sample_rate=self.cfg.audio.sample_rate
            )

        pcm16 = np.clip(np.rint(canvas * 32767.0), -32768, 32767).astype(np.int16)
        feats = extract_pcen_features(pcm16, self.cfg.audio, quantize=False)  # [T, 40]
        if self.augment:
            if rng.random() < 0.60:
                feats = apply_vtlp(feats, rng, alpha_range=(0.85, 1.15))
            feats = apply_spec_augment(feats, rng)

        t_out = (feats.shape[0] + self.cfg.stage1.stem_stride - 1) // self.cfg.stage1.stem_stride
        targets = np.zeros((t_out, self.cfg.num_keywords), dtype=np.float32)
        if rec.keyword_id >= 0 and end_ms >= 0.0:
            # Mark a crisp ~160 ms (8 steps @ 20 ms) detection window around word completion
            end_sample = start + int(end_ms * self.cfg.audio.sample_rate / 1000.0)
            end_step = end_sample // (self.cfg.audio.hop_length * self.cfg.stage1.stem_stride)
            lo = max(0, end_step - 3)
            hi = min(t_out, end_step + 5)
            targets[lo:hi, rec.keyword_id] = 1.0

        ph_ids = torch.tensor(rec.phoneme_ids[: max(1, t_out // 2)], dtype=torch.long)
        return (
            torch.from_numpy(feats),
            torch.from_numpy(targets),
            torch.tensor(rec.weight, dtype=torch.float32),
            ph_ids,
        )


class Stage2WindowDataset(Dataset):
    """Extracts 1.50 s (150-frame) bidirectional verification windows aligned with right context."""

    def __init__(
        self,
        records: List[UtteranceRecord],
        cfg: ModelConfig,
        augment: bool = True,
        noise_paths: Optional[Sequence[str]] = None,
        rir_paths: Optional[Sequence[str]] = None,
        noise_pool: Optional[Sequence[np.ndarray]] = None,
        rir_pool: Optional[Sequence[np.ndarray]] = None,
        speech_pool: Optional[Sequence[np.ndarray]] = None,
        audio_store: Optional[Any] = None,
        seed: int = 1337,
    ) -> None:
        self.records = records
        self.cfg = cfg
        self.win_frames = cfg.stage2.window_frames
        self.win_samples = self.win_frames * cfg.audio.hop_length
        self.right_ctx_samples = cfg.stage2.right_context_frames * cfg.audio.hop_length
        self.augment = augment
        self.noise_paths = list(noise_paths) if noise_paths else []
        self.rir_paths = list(rir_paths) if rir_paths else []
        self.noise_pool = list(noise_pool) if noise_pool else None
        self.rir_pool = list(rir_pool) if rir_pool else None
        self.speech_pool = list(speech_pool) if speech_pool else None
        self.audio_store = audio_store
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int):
        rec = self.records[idx]
        rng = np.random.default_rng(self.seed + self.epoch * 1_000_003 + idx * 10009)
        if self.audio_store is not None and rec.parquet_row >= 0:
            pcm = self.audio_store.read_pcm16(rec.parquet_row).astype(np.float32) / 32768.0
        else:
            pcm = read_wav_pcm16(rec.audio_path).astype(np.float32) / 32768.0
        end_ms = rec.end_ms

        if self.augment and rng.random() < 0.50:
            pcm, rate = perturb_speed_and_pitch(pcm, rng, rate_range=(0.88, 1.20))
            if end_ms >= 0.0:
                end_ms = end_ms / rate

        canvas = np.zeros(self.win_samples, dtype=np.float32)
        if rec.keyword_id >= 0 and end_ms >= 0.0:
            # Broad temporal plateau covering lag-aware probes (+20..+220 ms -> ~30..280 ms after word end)
            jitter = int(rng.integers(-1920, 2081)) if self.augment else 0
            target_end = self.win_samples - self.right_ctx_samples + jitter
            end_samp = int(end_ms * self.cfg.audio.sample_rate / 1000.0)
            src_start = end_samp - target_end
            for i in range(self.win_samples):
                s = src_start + i
                if 0 <= s < len(pcm):
                    canvas[i] = pcm[s]

            # Continuous-command splicing (35% prob): follow wake word with speech 30-120 ms later
            if self.augment and self.speech_pool and rng.random() < 0.35:
                gap = int(rng.integers(480, 1920))
                cmd_start = target_end + gap
                if 0 <= cmd_start < self.win_samples - 320:
                    cmd = self.speech_pool[int(rng.integers(0, len(self.speech_pool)))]
                    take = min(len(cmd), self.win_samples - cmd_start)
                    canvas[cmd_start : cmd_start + take] += cmd[:take] * float(rng.uniform(0.5, 1.1))
                    canvas = np.clip(canvas, -1.0, 1.0)
        elif rec.keyword_id < 0 and end_ms >= 0.0:
            # Stage-1-aligned confusable/hard negative: end_ms is Stage-1's peak timestamp inside pcm.
            # Sample window end across peak + [40..220] ms to cover coprime 6-probe schedules ({20..170} / {60..210} ms)
            right_offset = int(rng.integers(640, 3521)) if self.augment else 2080
            target_peak = self.win_samples - right_offset
            peak_samp = int(end_ms * self.cfg.audio.sample_rate / 1000.0)
            src_start = peak_samp - target_peak
            for i in range(self.win_samples):
                s = src_start + i
                if 0 <= s < len(pcm):
                    canvas[i] = pcm[s]

            # 35% prob: splice continuous speech after the confusable word (matches multi-word streams)
            if self.augment and self.speech_pool and rng.random() < 0.35:
                word_tail = len(pcm) - src_start
                gap = int(rng.integers(320, 2400))
                cmd_start = word_tail + gap
                if 0 <= cmd_start < self.win_samples - 320:
                    cmd = self.speech_pool[int(rng.integers(0, len(self.speech_pool)))]
                    take = min(len(cmd), self.win_samples - cmd_start)
                    canvas[cmd_start : cmd_start + take] += cmd[:take] * float(rng.uniform(0.5, 1.1))
                    canvas = np.clip(canvas, -1.0, 1.0)
        else:
            if len(pcm) >= self.win_samples:
                # For mined 2.4s hard negatives (where the spike sits at ~1.9s), center right on it!
                if len(pcm) == int(2.4 * self.cfg.audio.sample_rate):
                    jitter = int(rng.integers(-1200, 1201)) if self.augment else 0
                    off = max(0, min(len(pcm) - self.win_samples, int(0.65 * self.cfg.audio.sample_rate) + jitter))
                else:
                    off = int(rng.integers(0, len(pcm) - self.win_samples + 1)) if self.augment else 0
                canvas[:] = pcm[off : off + self.win_samples]
            else:
                # Align 70% of short confusables right at the tail (Zone 1+2) where Stage 1 triggers!
                if self.augment and rng.random() < 0.70:
                    tail_pad = int(rng.integers(0, min(3200, self.win_samples - len(pcm) + 1)))
                    off = max(0, self.win_samples - len(pcm) - tail_pad)
                else:
                    off = int(rng.integers(0, self.win_samples - len(pcm) + 1)) if self.augment else 0
                canvas[off : off + len(pcm)] = pcm
                if self.augment and self.speech_pool and rng.random() < 0.30:
                    cmd_start = off + len(pcm) + int(rng.integers(320, 2400))
                    if 0 <= cmd_start < self.win_samples - 320:
                        cmd = self.speech_pool[int(rng.integers(0, len(self.speech_pool)))]
                        take = min(len(cmd), self.win_samples - cmd_start)
                        canvas[cmd_start : cmd_start + take] += cmd[:take] * float(rng.uniform(0.5, 1.1))
                        canvas = np.clip(canvas, -1.0, 1.0)

        # Keep 15% of training windows clean for crisp near-field separation on confusables
        if self.augment and rng.random() < 0.85:
            noise = _sample_random_audio_slice(
                self.noise_paths, self.win_samples, rng, preloaded=self.noise_pool
            )
            rir = _sample_random_audio_slice(
                self.rir_paths, 8000, rng, preloaded=self.rir_pool
            )
            canvas = augment_waveform(
                canvas, rng, noise_f32=noise, rir_f32=rir, sample_rate=self.cfg.audio.sample_rate
            )

        pcm16 = np.clip(np.rint(canvas * 32767.0), -32768, 32767).astype(np.int16)
        feats = extract_pcen_features(pcm16, self.cfg.audio, quantize=False)  # [150, 40]
        if self.augment:
            if rng.random() < 0.60:
                feats = apply_vtlp(feats, rng, alpha_range=(0.85, 1.15))
            feats = apply_spec_augment(feats, rng)

        label = np.zeros(self.cfg.num_keywords, dtype=np.float32)
        if rec.keyword_id >= 0:
            label[rec.keyword_id] = 1.0

        return (
            torch.from_numpy(feats),
            torch.from_numpy(label),
            torch.tensor(rec.weight, dtype=torch.float32),
        )


_KW_DEFAULT_PHONEMES = (
    tuple(PHONEME_TO_ID[p] for p in KEYWORD_PHONEMES["jai"]),
    tuple(PHONEME_TO_ID[p] for p in KEYWORD_PHONEMES["snoopy"]),
    tuple(PHONEME_TO_ID[p] for p in KEYWORD_PHONEMES["alexa"]),
    tuple(PHONEME_TO_ID[p] for p in KEYWORD_PHONEMES["siri"]),
)


class SyntheticSmokeDataset(Dataset):
    """Deterministic synthetic dataset for CI/smoke verification of trainers without audio files."""

    def __init__(
        self,
        cfg: ModelConfig,
        stage: int = 1,
        num_samples: int = 64,
        seed: int = 1337,
    ) -> None:
        self.cfg = cfg
        self.stage = stage
        self.num_samples = num_samples
        self.seed = seed

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int):
        rng = np.random.default_rng(self.seed + idx * 31)
        kw = (idx % (self.cfg.num_keywords + 1)) - 1  # -1..3
        t_frames = 120 if self.stage == 1 else self.cfg.stage2.window_frames
        feats = rng.uniform(0.0, 0.5, size=(t_frames, self.cfg.audio.n_mels)).astype(np.float32)

        if kw >= 0:
            f0 = kw * 8 + 4
            feats[t_frames // 2 : t_frames // 2 + 20, f0 : f0 + 6] += 2.0

        if self.stage == 1:
            t_out = (t_frames + self.cfg.stage1.stem_stride - 1) // self.cfg.stage1.stem_stride
            target = np.zeros((t_out, self.cfg.num_keywords), dtype=np.float32)
            if kw >= 0:
                target[t_out // 2 + 4 : t_out // 2 + 12, kw] = 1.0
            ph = torch.tensor(_KW_DEFAULT_PHONEMES[kw] if kw >= 0 else (), dtype=torch.long)
            return (
                torch.from_numpy(feats),
                torch.from_numpy(target),
                torch.tensor(1.0, dtype=torch.float32),
                ph,
            )

        target = np.zeros(self.cfg.num_keywords, dtype=np.float32)
        if kw >= 0:
            target[kw] = 1.0
        return (
            torch.from_numpy(feats),
            torch.from_numpy(target),
            torch.tensor(1.0, dtype=torch.float32),
        )
