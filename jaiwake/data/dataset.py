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
from jaiwake.dsp import (
    StreamingPCENFrontend,
    build_dual_window_features,
    build_triple_window_features,
    extract_pcen_features,
)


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
            if tl.startswith(("hey ", "okay ", "hi ")):
                # Explicitly defend against "Hey <confusable>" carrier false triggers!
                w *= 1.5
            elif "chai" in tl or "bhai" in tl:
                w *= 3.0
            elif any(h in tl for h in _HOTSPOT_CONFS):
                w *= 2.0
            conf_w_sum += w
            buckets.append((-1, w))
        else:
            if "hindi" in r.audio_path or "fleurs" in r.audio_path:
                w *= 3.0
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


def _slice_short_isolated_speech(
    pcm: np.ndarray, sample_rate: int, rng: np.random.Generator
) -> np.ndarray:
    """Cut a random 0.22-0.95 s active speech burst with smooth 20 ms cosine fades.

    Destroys the Silence -> Short Word -> Silence envelope shortcut between short TTS positives
    and wall-to-wall continuous speech negatives.
    """
    dur_s = float(rng.uniform(0.22, 0.95))
    target_len = min(len(pcm), max(int(0.20 * sample_rate), int(dur_s * sample_rate)))
    if len(pcm) <= target_len:
        snip = pcm.copy()
    else:
        # Pick up to 4 candidate offsets and prefer an active (non-silent) slice
        best_off = int(rng.integers(0, len(pcm) - target_len + 1))
        best_e = -1.0
        for _ in range(4):
            off = int(rng.integers(0, len(pcm) - target_len + 1))
            seg = pcm[off : off + target_len]
            e = float(np.mean(seg * seg))
            if e > best_e:
                best_e = e
                best_off = off
                if e > 1e-3:
                    break
        snip = pcm[best_off : best_off + target_len].copy()
    fade = min(int(0.020 * sample_rate), len(snip) // 4)
    if fade > 1:
        ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, fade, dtype=np.float32)))
        snip[:fade] *= ramp
        snip[-fade:] *= ramp[::-1]
    return snip


def _extract_warm_pcen(
    canvas: np.ndarray,
    cfg: ModelConfig,
    rng: np.random.Generator,
    do_augment: bool,
    noise_paths: Sequence[str],
    rir_paths: Sequence[str],
    noise_pool: Optional[Sequence[np.ndarray]],
    rir_pool: Optional[Sequence[np.ndarray]],
    prefix_audio: Optional[np.ndarray] = None,
    augment_prob: float = 0.80,
    dual_features: bool = False,
    triple_features: bool = False,
    hard_noise_curriculum: bool = False,
) -> np.ndarray:
    """Optionally prepend warmup prefix, augment continuously across prefix+canvas, and extract PCEN / Dual / Triple."""
    target_frames = len(canvas) // cfg.audio.hop_length
    prefix_len = len(prefix_audio) if prefix_audio is not None else 0
    full = np.concatenate([prefix_audio, canvas]) if prefix_len > 0 else canvas

    if do_augment and rng.random() < augment_prob:
        noise = _sample_random_audio_slice(noise_paths, len(full), rng, preloaded=noise_pool)
        rir = _sample_random_audio_slice(rir_paths, 8000, rng, preloaded=rir_pool)
        full = augment_waveform(
            full,
            rng,
            noise_f32=noise,
            rir_f32=rir,
            sample_rate=cfg.audio.sample_rate,
            hard_noise_curriculum=hard_noise_curriculum,
        )

    pcm16 = np.clip(np.rint(full * 32767.0), -32768, 32767).astype(np.int16)
    if triple_features or dual_features:
        fe = StreamingPCENFrontend(cfg.audio)
        pcen, logmel = fe.process_pcm16_with_logmel(pcm16)
        if pcen.shape[0] > target_frames:
            pcen = pcen[-target_frames:]
            logmel = logmel[-target_frames:]
        if triple_features:
            return build_triple_window_features(pcen, logmel, cfg.audio, quantize=False)
        return build_dual_window_features(pcen, logmel, cfg.audio, quantize=False)

    feats = extract_pcen_features(pcm16, cfg.audio, quantize=False)
    if feats.shape[0] > target_frames:
        feats = feats[-target_frames:]
    return feats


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
            pcm, rate = perturb_speed_and_pitch(pcm, rng, rate_range=(0.87, 1.22))
            if end_ms >= 0.0:
                end_ms = end_ms / rate

        canvas = np.zeros(self.clip_samples, dtype=np.float32)
        is_long_neg = (
            self.augment
            and rec.keyword_id < 0
            and end_ms < 0.0
            and len(pcm) > int(1.15 * self.cfg.audio.sample_rate)
        )
        # 15% of long continuous speech negatives -> short isolated 0.22-0.95 s words in silence
        # (keeps 85% full continuous English/Hindi speech intact so Stage-1 stays quiet during conversation).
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

        # Preceding-speech splicing (18% of positives): talk/TV right before wake word!
        prefix_audio: Optional[np.ndarray] = None
        if self.augment and rec.keyword_id >= 0 and self.speech_pool and rng.random() < 0.18:
            prev_sp = self.speech_pool[int(rng.integers(0, len(self.speech_pool)))]
            gain = float(rng.uniform(0.45, 1.10))
            gap = int(rng.integers(0, 4000))  # 0-250 ms pause before wake word
            if start > gap + 1600:
                avail = start - gap
                take = min(len(prev_sp), avail)
                canvas[avail - take : avail] += prev_sp[-take:] * gain
                canvas = np.clip(canvas, -1.0, 1.0)
            # Also warm up PCEN state with preceding speech before t=0
            pre_len = int(rng.integers(9600, 19200))  # 0.6-1.2 s
            if len(prev_sp) >= pre_len:
                prefix_audio = prev_sp[:pre_len] * gain
            else:
                prefix_audio = np.pad(prev_sp * gain, (pre_len - len(prev_sp), 0))
        elif self.augment and rng.random() < 0.45:
            # Warm up PCEN state with 0.6-1.2 s ambient noise floor before t=0
            pre_len = int(rng.integers(9600, 19200))
            prefix_audio = np.zeros(pre_len, dtype=np.float32)

        # Continuous-command splicing (18% of positives): append real speech 35-140 ms after word end
        if self.augment and rec.keyword_id >= 0 and end_ms >= 0.0 and self.speech_pool and rng.random() < 0.18:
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

        # Extract PCEN continuously across [prefix + canvas] so streaming pcen_state matches live audio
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
        )
        if self.augment:
            if rng.random() < 0.75:
                feats = apply_vtlp(feats, rng, alpha_range=(0.82, 1.18))
            feats = apply_spec_augment(feats, rng, max_time_width=8)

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
        return_phonemes: bool = False,
        dual_features: bool = False,
        triple_features: bool = False,
        hard_noise_curriculum: bool = False,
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
        self.return_phonemes = return_phonemes
        self.dual_features = dual_features
        self.triple_features = triple_features
        self.hard_noise_curriculum = hard_noise_curriculum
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
            pcm, rate = perturb_speed_and_pitch(pcm, rng, rate_range=(0.87, 1.22))
            if end_ms >= 0.0:
                end_ms = end_ms / rate

        canvas = np.zeros(self.win_samples, dtype=np.float32)
        prefix_audio: Optional[np.ndarray] = None
        if rec.keyword_id >= 0 and end_ms >= 0.0:
            # Wide temporal plateau (+/-160 ms) so all 6 runtime probes sit inside high-confidence plateau
            jitter = int(rng.integers(-2560, 2561)) if self.augment else 0
            target_end = self.win_samples - self.right_ctx_samples + jitter
            end_samp = int(end_ms * self.cfg.audio.sample_rate / 1000.0)
            src_start = end_samp - target_end
            c0 = max(0, -src_start)
            s0 = max(0, src_start)
            take_w = min(self.win_samples - c0, len(pcm) - s0)
            if take_w > 0:
                canvas[c0 : c0 + take_w] = pcm[s0 : s0 + take_w]

            # Preceding-speech splicing (22% of positives): fill Zone 0 + warm PCEN prefix with real speech!
            # Keep 33% warm room-noise prefix and 45% clean/cold-start isolated so ALL 3 regimes have rich coverage!
            p_ctx = float(rng.random()) if self.augment else 1.0
            if self.augment and self.speech_pool and p_ctx < 0.22:
                prev_sp = self.speech_pool[int(rng.integers(0, len(self.speech_pool)))]
                gain = float(rng.uniform(0.45, 1.10))
                gap = int(rng.integers(0, 4480))  # 0-280 ms before wake clip starts
                if c0 > gap + 1200:
                    avail = c0 - gap
                    take = min(len(prev_sp), avail)
                    canvas[avail - take : avail] += prev_sp[-take:] * gain
                    canvas = np.clip(canvas, -1.0, 1.0)
                pre_len = int(rng.integers(9600, 19200))
                if len(prev_sp) >= pre_len:
                    prefix_audio = prev_sp[:pre_len] * gain
                else:
                    prefix_audio = np.pad(prev_sp * gain, (pre_len - len(prev_sp), 0))
            elif self.augment and p_ctx < 0.55:
                # Warm up PCEN state with 0.6-1.2 s ambient noise before t=0
                prefix_audio = np.zeros(int(rng.integers(9600, 19200)), dtype=np.float32)

            # Continuous-command splicing (28% prob with natural 50-160 ms post-wake pause):
            # Preserves brisk commands ('Jai turn on the lights') while still separating 0-gap intra-word suffixes!
            if self.augment and self.speech_pool and rng.random() < 0.28:
                gap = int(rng.integers(800, 2560))
                cmd_start = target_end + gap
                if 0 <= cmd_start < self.win_samples - 320:
                    cmd = self.speech_pool[int(rng.integers(0, len(self.speech_pool)))]
                    take = min(len(cmd), self.win_samples - cmd_start)
                    canvas[cmd_start : cmd_start + take] += cmd[:take] * float(rng.uniform(0.5, 1.1))
                    canvas = np.clip(canvas, -1.0, 1.0)
        elif rec.keyword_id < 0 and end_ms >= 0.0:
            # Stage-1-aligned confusable/hard negative: end_ms is Stage-1's peak timestamp inside pcm.
            right_offset = int(rng.integers(640, 3521)) if self.augment else 2080
            target_peak = self.win_samples - right_offset
            peak_samp = int(end_ms * self.cfg.audio.sample_rate / 1000.0)
            src_start = peak_samp - target_peak
            c0 = max(0, -src_start)
            s0 = max(0, src_start)
            take_w = min(self.win_samples - c0, len(pcm) - s0)
            if take_w > 0:
                canvas[c0 : c0 + take_w] = pcm[s0 : s0 + take_w]

            # Keep 60% of aligned confusables pure isolated (matching real similar-word triggers!),
            # 25% warm room-noise, and 15% preceding speech so similar-word sharpness never degrades!
            p_ctx = float(rng.random()) if self.augment else 1.0
            if self.augment and self.speech_pool and c0 > 2400 and p_ctx < 0.15:
                prev_sp = self.speech_pool[int(rng.integers(0, len(self.speech_pool)))]
                gain = float(rng.uniform(0.45, 1.10))
                gap = int(rng.integers(0, 3200))
                avail = max(0, c0 - gap)
                if avail > 1200:
                    take = min(len(prev_sp), avail)
                    canvas[avail - take : avail] += prev_sp[-take:] * gain
                    canvas = np.clip(canvas, -1.0, 1.0)
                pre_len = int(rng.integers(9600, 19200))
                prefix_audio = prev_sp[:pre_len] * gain if len(prev_sp) >= pre_len else np.pad(prev_sp * gain, (pre_len - len(prev_sp), 0))
            elif self.augment and p_ctx < 0.40:
                prefix_audio = np.zeros(int(rng.integers(9600, 19200)), dtype=np.float32)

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
            # 28% of long continuous speech negatives -> short isolated 0.22-0.95 s words at the window tail;
            # 72% stay FULL continuous speech so continuous Hindi & English conversation are heavily covered!
            if (
                self.augment
                and len(pcm) > int(1.15 * self.cfg.audio.sample_rate)
                and len(pcm) != int(2.4 * self.cfg.audio.sample_rate)
                and rng.random() < 0.28
            ):
                pcm = _slice_short_isolated_speech(pcm, self.cfg.audio.sample_rate, rng)

            if len(pcm) >= self.win_samples:
                # For mined 2.4s hard negatives (where the spike sits at ~1.9s), center right on it!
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
                # Align 75% of short confusables/isolated words right at the tail (Zone 1+2) where Stage 1 triggers!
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
                    gap = int(rng.integers(0, 3200))
                    avail = max(0, off - gap)
                    if avail > 1200:
                        take = min(len(prev_sp), avail)
                        canvas[avail - take : avail] += prev_sp[-take:] * gain
                        canvas = np.clip(canvas, -1.0, 1.0)
                    pre_len = int(rng.integers(9600, 19200))
                    prefix_audio = prev_sp[:pre_len] * gain if len(prev_sp) >= pre_len else np.pad(prev_sp * gain, (pre_len - len(prev_sp), 0))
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
            augment_prob=0.85 if (rec.keyword_id >= 0 and prefix_audio is None) else 0.88,
            dual_features=self.dual_features,
            triple_features=self.triple_features,
            hard_noise_curriculum=(self.hard_noise_curriculum and rec.keyword_id >= 0),
        )
        if self.augment:
            if self.triple_features:
                nm = self.cfg.audio.n_mels
                f_pcen, f_lm, f_dlm = feats[:, :nm], feats[:, nm : 2 * nm], feats[:, 2 * nm :]
                # Phonetically faithful VTLP & SpecAugment: preserves /dʒ/ vs /tʃ/ onset and /s/ vs /f,θ,tʃ/ sibilant!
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
                # Noise-safe Modality Dropout: 20% drop LogMel+Delta (forces rock-solid PCEN noise recall @ 8-10 dB!),
                # 6% drop Delta only, 4% drop PCEN (forces sharp CMS-LogMel/Delta consonant contrast!).
                p_md = float(rng.random())
                if p_md < 0.20:
                    f_lm = np.full_like(f_lm, 2.0)
                    f_dlm = np.full_like(f_dlm, 2.0)
                elif p_md < 0.26:
                    f_dlm = np.full_like(f_dlm, 2.0)
                elif p_md < 0.30:
                    f_pcen = np.zeros_like(f_pcen)
                feats = np.concatenate([f_pcen, f_lm, f_dlm], axis=1)
            elif self.dual_features:
                nm = self.cfg.audio.n_mels
                f_pcen, f_lm = feats[:, :nm], feats[:, nm:]
                if rng.random() < 0.75:
                    # Apply exact same VTLP warp to both PCEN and Log-Mel halves
                    seed_v = int(rng.integers(0, 2**31 - 1))
                    f_pcen = apply_vtlp(f_pcen, np.random.default_rng(seed_v), alpha_range=(0.82, 1.18))
                    f_lm = apply_vtlp(f_lm, np.random.default_rng(seed_v), alpha_range=(0.82, 1.18))
                # Apply synchronized SpecAugment masks across both halves
                seed_s = int(rng.integers(0, 2**31 - 1))
                f_pcen = apply_spec_augment(f_pcen, np.random.default_rng(seed_s), max_time_width=8)
                f_lm = apply_spec_augment(f_lm, np.random.default_rng(seed_s), max_time_width=8)
                # Modality Dropout: 20% drop Log-Mel (forces rock-solid PCEN noise immunity!),
                # 8% drop PCEN (forces rich CMS Log-Mel formant discrimination!).
                p_md = float(rng.random())
                if p_md < 0.20:
                    f_lm = np.full_like(f_lm, 2.0)  # neutral 0-sigma midpoint
                elif p_md < 0.28:
                    f_pcen = np.zeros_like(f_pcen)
                feats = np.concatenate([f_pcen, f_lm], axis=1)
            else:
                if rng.random() < 0.75:
                    feats = apply_vtlp(feats, rng, alpha_range=(0.82, 1.18))
                feats = apply_spec_augment(feats, rng, max_time_width=8)

        label = np.zeros(self.cfg.num_keywords, dtype=np.float32)
        if rec.keyword_id >= 0:
            label[rec.keyword_id] = 1.0

        if self.return_phonemes:
            ph_ids = torch.tensor(rec.phoneme_ids[:18], dtype=torch.long)
            return (
                torch.from_numpy(feats),
                torch.from_numpy(label),
                torch.tensor(rec.weight, dtype=torch.float32),
                ph_ids,
            )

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
