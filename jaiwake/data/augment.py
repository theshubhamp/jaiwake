"""Deterministic acoustic & SpecAugment pipeline for far-field Raspberry Pi mics."""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, fftconvolve, lfilter


def synthesize_shoebox_rir(
    rng: np.random.Generator,
    sample_rate: int = 16000,
    rt60_range: tuple[float, float] = (0.12, 0.65),
) -> np.ndarray:
    """Fast stochastic decaying-noise Room Impulse Response (far-field reverb simulation)."""
    rt60 = float(rng.uniform(*rt60_range))
    length = max(int(sample_rate * rt60), 256)
    t = np.arange(length, dtype=np.float32) / float(sample_rate)
    decay = np.exp(-6.9078 * t / rt60)  # -60 dB at t = rt60
    noise = rng.standard_normal(length).astype(np.float32)
    rir = noise * decay
    # Direct path impulse + early reflections
    rir[0] = float(rng.uniform(0.8, 1.5))
    for _ in range(int(rng.integers(3, 8))):
        idx = int(rng.integers(16, min(400, length)))
        rir[idx] += float(rng.uniform(-0.5, 0.5))
    norm = float(np.sqrt(np.sum(rir**2)) + 1e-8)
    return (rir / norm).astype(np.float32)


def apply_rir(audio: np.ndarray, rir: np.ndarray) -> np.ndarray:
    out = fftconvolve(audio, rir, mode="full")[: len(audio)]
    peak = float(np.max(np.abs(out)) + 1e-8)
    orig_peak = float(np.max(np.abs(audio)) + 1e-8)
    return (out * (orig_peak / peak)).astype(np.float32)


def mix_noise_at_snr(
    signal: np.ndarray, noise: np.ndarray, snr_db: float
) -> np.ndarray:
    """Mix background noise/TV/speech into signal at exact target SNR (dB)."""
    if len(noise) < len(signal):
        reps = int(np.ceil(len(signal) / max(len(noise), 1)))
        noise = np.tile(noise, reps)
    noise = noise[: len(signal)].astype(np.float32)

    # Measure signal power over active speech samples (ITU-style active speech RMS) so short
    # wake words inside a 1.5-2.4 s canvas get accurate SNR calibration instead of silence bias.
    peak = float(np.max(np.abs(signal)))
    active = signal[np.abs(signal) > (0.02 * peak)] if peak > 1e-6 else signal
    ref = active if len(active) >= 160 else signal
    sig_pow = float(np.mean(ref.astype(np.float64) ** 2)) + 1e-10
    noi_pow = float(np.mean(noise.astype(np.float64) ** 2)) + 1e-10
    target_noi_pow = sig_pow / (10.0 ** (snr_db / 10.0))
    scale = float(np.sqrt(target_noi_pow / noi_pow))
    return (signal + scale * noise).astype(np.float32)


_EQ_BANK_CACHE: dict[int, tuple[list[tuple[np.ndarray, np.ndarray]], list[tuple[np.ndarray, np.ndarray]]]] = {}


def _get_eq_filter_bank(sample_rate: int = 16000):
    bank = _EQ_BANK_CACHE.get(sample_rate)
    if bank is not None:
        return bank
    nyq = 0.5 * sample_rate
    hp_bank = [butter(2, float(hz) / nyq, btype="high") for hz in np.linspace(60.0, 220.0, 32)]
    lp_bank = [butter(2, float(hz) / nyq, btype="low") for hz in np.linspace(4800.0, 7400.0, 32)]
    _EQ_BANK_CACHE[sample_rate] = (hp_bank, lp_bank)
    return hp_bank, lp_bank


def apply_mic_eq_and_clipping(
    audio: np.ndarray, rng: np.random.Generator, sample_rate: int = 16000
) -> np.ndarray:
    """Simulate cheap Raspberry Pi USB / I2S MEMS microphone coloration & gain."""
    hp_bank, lp_bank = _get_eq_filter_bank(sample_rate)
    b_hp, a_hp = hp_bank[int(rng.integers(0, len(hp_bank)))]
    b_lp, a_lp = lp_bank[int(rng.integers(0, len(lp_bank)))]
    out = lfilter(b_hp, a_hp, audio).astype(np.float32)
    out = lfilter(b_lp, a_lp, out).astype(np.float32)

    # Random gain (-18 dB to +6 dB) + soft saturation
    gain_db = float(rng.uniform(-18.0, 6.0))
    out = out * float(10.0 ** (gain_db / 20.0))
    if rng.random() < 0.2:
        out = np.tanh(out * 1.5) / 1.5
    return np.clip(out, -1.0, 1.0).astype(np.float32)


def perturb_speed_and_pitch(
    audio_f32: np.ndarray,
    rng: np.random.Generator,
    rate_range: tuple[float, float] = (0.90, 1.12),
) -> tuple[np.ndarray, float]:
    """Deterministic linear-resampling vocal-tract/speed/pitch perturbation.

    Returns (perturbed_audio, rate) where timestamps scale by `1.0 / rate`.
    """
    rate = float(rng.uniform(*rate_range))
    if abs(rate - 1.0) < 0.01 or len(audio_f32) < 320:
        return audio_f32, 1.0
    n_out = max(320, int(round(len(audio_f32) / rate)))
    x_old = np.linspace(0.0, 1.0, len(audio_f32), dtype=np.float64)
    x_new = np.linspace(0.0, 1.0, n_out, dtype=np.float64)
    out = np.interp(x_new, x_old, audio_f32).astype(np.float32)
    return out, rate


def apply_vtlp(
    feats: np.ndarray,
    rng: np.random.Generator,
    alpha_range: tuple[float, float] = (0.85, 1.15),
) -> np.ndarray:
    """Vocal Tract Length Perturbation (piecewise-linear Mel-axis frequency warping).

    Shifts vocal-tract formants independently of speaking rate (alpha > 1 shifts formants up
    to simulate shorter female/child vocal tracts; alpha < 1 shifts formants down for deeper
    male voices) while keeping [0, n_mels-1] strictly monotonic and continuous.
    """
    alpha = float(rng.uniform(*alpha_range))
    if abs(alpha - 1.0) < 0.01:
        return feats
    f_len = feats.shape[1]
    f_max = float(f_len - 1)
    f_hi = 0.85 * f_max
    f_knee = min(f_hi, f_hi * alpha)
    dst = np.arange(f_len, dtype=np.float32)
    src = np.empty_like(dst)
    low = dst <= f_knee
    src[low] = dst[low] / alpha
    src_knee = f_knee / alpha
    denom = max(f_max - f_knee, 1e-6)
    src[~low] = src_knee + (dst[~low] - f_knee) * ((f_max - src_knee) / denom)
    src = np.clip(src, 0.0, f_max)
    idx0 = np.floor(src).astype(np.int32)
    idx1 = np.minimum(idx0 + 1, f_len - 1)
    w = (src - idx0).astype(np.float32)[None, :]
    return (feats[:, idx0] * (1.0 - w) + feats[:, idx1] * w).astype(np.float32)


def apply_spec_augment(
    feats: np.ndarray,
    rng: np.random.Generator,
    max_freq_masks: int = 2,
    max_freq_width: int = 6,
    max_time_masks: int = 2,
    max_time_width: int = 12,
) -> np.ndarray:
    """Apply SpecAugment directly on [T, n_mels] PCEN feature tensors."""
    out = feats.copy()
    t_len, f_len = out.shape
    for _ in range(int(rng.integers(0, max_freq_masks + 1))):
        w = int(rng.integers(1, min(max_freq_width + 1, f_len)))
        f0 = int(rng.integers(0, f_len - w + 1))
        out[:, f0 : f0 + w] = 0.0
    for _ in range(int(rng.integers(0, max_time_masks + 1))):
        w = int(rng.integers(1, min(max_time_width + 1, max(2, t_len // 4))))
        t0 = int(rng.integers(0, max(1, t_len - w + 1)))
        out[t0 : t0 + w, :] = 0.0
    return out


def synthesize_colored_noise(length: int, rng: np.random.Generator) -> np.ndarray:
    """Deterministic stationary broadband white, pink (1/f), or brown (1/f^2) noise."""
    white = rng.standard_normal(length).astype(np.float32)
    choice = int(rng.integers(0, 3))
    if choice == 0:
        return white
    # Spectral shaping via rfft (pink ~ 1/sqrt(f), brown ~ 1/f)
    spec = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(length, d=1.0 / 16000.0)
    freqs[0] = 1.0
    exp = 0.5 if choice == 1 else 1.0
    shaped = np.fft.irfft(spec / (freqs**exp), n=length).astype(np.float32)
    std = float(np.std(shaped)) + 1e-8
    return (shaped / std).astype(np.float32)


def augment_waveform(
    audio_f32: np.ndarray,
    rng: np.random.Generator,
    noise_f32: np.ndarray | None = None,
    rir_f32: np.ndarray | None = None,
    sample_rate: int = 16000,
    hard_noise_curriculum: bool = False,
) -> np.ndarray:
    """Full stochastic acoustic augmentation pipeline (real RIRs/noises + broadband white/pink noise)."""
    out = audio_f32.astype(np.float32, copy=True)

    # 1. Far-field room reverb (55% prob; prefers real RIR when supplied)
    if rng.random() < 0.55:
        if rir_f32 is not None and len(rir_f32) > 16:
            rir = rir_f32.astype(np.float32)
            rir = rir / (float(np.sqrt(np.sum(rir**2))) + 1e-8)
        else:
            rir = synthesize_shoebox_rir(rng, sample_rate=sample_rate)
        out = apply_rir(out, rir)

    # 2. Additive noise (80% prob; or 85% under hard_noise_curriculum with 35% at 3..12 dB!)
    noise_prob = 0.85 if hard_noise_curriculum else 0.80
    if rng.random() < noise_prob:
        use_colored = (noise_f32 is None or len(noise_f32) < 160) or (rng.random() < 0.35)
        if use_colored:
            bg = synthesize_colored_noise(len(out), rng)
            if hard_noise_curriculum and rng.random() < 0.35:
                snr_db = float(rng.uniform(3.0, 12.0))
            else:
                snr_db = float(rng.uniform(4.0, 22.0))
        else:
            bg = noise_f32
            if hard_noise_curriculum and rng.random() < 0.35:
                snr_db = float(rng.uniform(3.0, 12.0))
            else:
                snr_db = float(rng.uniform(0.0, 25.0))
        out = mix_noise_at_snr(out, bg, snr_db)

    # 3. Mic EQ & gain/clipping (65% prob)
    if rng.random() < 0.65:
        out = apply_mic_eq_and_clipping(out, rng, sample_rate=sample_rate)

    return np.clip(out, -1.0, 1.0).astype(np.float32)
