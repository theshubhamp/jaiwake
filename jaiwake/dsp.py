"""Deterministic streaming PCEN / Mel front-end aligned with engine/src/frontend.hpp."""

from __future__ import annotations

import functools
import math
import numpy as np
from scipy.signal import lfilter

from jaiwake.config import AudioConfig


def hz_to_mel(hz: float) -> float:
    return 2595.0 * math.log10(1.0 + hz / 700.0)


def mel_to_hz(mel: float) -> float:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


@functools.lru_cache(maxsize=8)
def build_hann_window(win_length: int) -> np.ndarray:
    n = np.arange(win_length, dtype=np.float64)
    win = 0.5 * (1.0 - np.cos(2.0 * math.pi * n / float(win_length)))
    w = win.astype(np.float32)
    w.setflags(write=False)
    return w


@functools.lru_cache(maxsize=8)
def build_mel_filterbank(cfg: AudioConfig) -> np.ndarray:
    """Build [n_mels, n_fft // 2 + 1] triangular mel filterbank with unit-sum bins."""
    n_bins = cfg.n_fft // 2 + 1
    mel_min = hz_to_mel(cfg.fmin)
    mel_max = hz_to_mel(cfg.fmax)
    mel_points = np.linspace(mel_min, mel_max, cfg.n_mels + 2, dtype=np.float64)
    hz_points = np.array([mel_to_hz(float(m)) for m in mel_points], dtype=np.float64)

    bin_freqs = np.arange(n_bins, dtype=np.float64) * (cfg.sample_rate / float(cfg.n_fft))
    fb = np.zeros((cfg.n_mels, n_bins), dtype=np.float32)

    for m in range(cfg.n_mels):
        f_left = hz_points[m]
        f_center = hz_points[m + 1]
        f_right = hz_points[m + 2]

        for k in range(n_bins):
            f = bin_freqs[k]
            if f_left < f <= f_center:
                fb[m, k] = float((f - f_left) / (f_center - f_left))
            elif f_center < f < f_right:
                fb[m, k] = float((f_right - f) / (f_right - f_center))

        row_sum = float(np.sum(fb[m], dtype=np.float64))
        if row_sum > 0.0:
            fb[m] = (fb[m].astype(np.float64) / row_sum).astype(np.float32)

    fb.setflags(write=False)
    return fb


class StreamingPCENFrontend:
    """Frame-exact reference implementation of the C++20 streaming PCEN front-end."""

    def __init__(self, cfg: AudioConfig) -> None:
        self.cfg = cfg
        self.window = build_hann_window(cfg.win_length)
        self.mel_fb = build_mel_filterbank(cfg)
        self.sqrt_delta = np.float32(math.sqrt(cfg.pcen_delta))
        self.reset()

    def reset(self) -> None:
        self.pcm_buf = np.zeros(self.cfg.win_length, dtype=np.float32)
        self.pcen_state = np.zeros(self.cfg.n_mels, dtype=np.float32)
        self.sample_count = 0

    def _compute_frame_float(self, frame_pcm: np.ndarray) -> np.ndarray:
        buf = np.zeros(self.cfg.n_fft, dtype=np.float32)
        buf[: self.cfg.win_length] = frame_pcm * self.window
        spec = np.fft.rfft(buf)
        mag = np.sqrt(spec.real.astype(np.float32) ** 2 + spec.imag.astype(np.float32) ** 2)
        mel_e = self.mel_fb @ mag

        s = np.float32(self.cfg.pcen_s)
        one_minus_s = np.float32(1.0 - self.cfg.pcen_s)
        alpha = np.float32(self.cfg.pcen_alpha)
        delta = np.float32(self.cfg.pcen_delta)
        eps = np.float32(self.cfg.pcen_eps)

        self.pcen_state = one_minus_s * self.pcen_state + s * mel_e
        denom = np.power(eps + self.pcen_state, alpha).astype(np.float32)
        pcen = np.sqrt(mel_e / denom + delta).astype(np.float32) - self.sqrt_delta
        return pcen

    def quantize_frame(self, pcen_f32: np.ndarray) -> np.ndarray:
        inv_scale = np.float32(1.0 / self.cfg.input_scale)
        q = np.rint(pcen_f32 * inv_scale) + float(self.cfg.input_zp)
        return np.clip(q, -128, 127).astype(np.int8)

    def process_pcm16(self, pcm16: np.ndarray, quantize: bool = True) -> np.ndarray:
        """Stream int16 PCM samples; emits one 40-dim frame per hop (160 samples).

        Vectorizes FFT + Mel filterbank across all hops while running the exact streaming PCEN IIR.
        """
        pcm16 = np.asarray(pcm16, dtype=np.int16)
        hop = self.cfg.hop_length
        win = self.cfg.win_length
        n_hops = len(pcm16) // hop
        if n_hops == 0:
            dtype = np.int8 if quantize else np.float32
            return np.zeros((0, self.cfg.n_mels), dtype=dtype)

        scale_pcm = np.float32(1.0 / 32768.0)
        pcm_f = pcm16[: n_hops * hop].astype(np.float32) * scale_pcm
        prefix_len = win - hop
        full = np.concatenate([self.pcm_buf[hop:], pcm_f])  # length = (win - hop) + n_hops * hop
        self.pcm_buf[:] = full[-win:]

        # Build [n_hops, win] frames via zero-copy stride view & batch 512-pt rfft
        strides = (full.strides[0] * hop, full.strides[0])
        frames = np.lib.stride_tricks.as_strided(full, shape=(n_hops, win), strides=strides)
        windowed = frames * self.window[None, :]
        spec = np.fft.rfft(windowed, n=self.cfg.n_fft, axis=1)
        mag = np.sqrt(spec.real.astype(np.float32) ** 2 + spec.imag.astype(np.float32) ** 2)
        mel_e_all = mag @ self.mel_fb.T  # [n_hops, n_mels]

        s = float(self.cfg.pcen_s)
        one_minus_s = float(1.0 - self.cfg.pcen_s)
        alpha = np.float32(self.cfg.pcen_alpha)
        delta = np.float32(self.cfg.pcen_delta)
        eps = np.float32(self.cfg.pcen_eps)

        # C-speed vectorized IIR matching: state[i] = (1-s)*state[i-1] + s*me[i]
        zi = (one_minus_s * self.pcen_state.astype(np.float64))[None, :]
        state_all, _ = lfilter([s], [1.0, -one_minus_s], mel_e_all.astype(np.float64), axis=0, zi=zi)
        state_f32 = state_all.astype(np.float32)
        self.pcen_state = state_f32[-1].copy()
        denom = np.power(eps + state_f32, alpha).astype(np.float32)
        pcen_out = (np.sqrt(mel_e_all / denom + delta) - self.sqrt_delta).astype(np.float32)

        if quantize:
            inv_scale = np.float32(1.0 / self.cfg.input_scale)
            q = np.rint(pcen_out * inv_scale) + float(self.cfg.input_zp)
            return np.clip(q, -128, 127).astype(np.int8)
        return pcen_out

    def process_pcm16_with_logmel(self, pcm16: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Stream int16 PCM samples; returns (pcen_f32 [T, 40], raw_logmel_f32 [T, 40])."""
        pcm16 = np.asarray(pcm16, dtype=np.int16)
        hop = self.cfg.hop_length
        win = self.cfg.win_length
        n_hops = len(pcm16) // hop
        if n_hops == 0:
            z = np.zeros((0, self.cfg.n_mels), dtype=np.float32)
            return z, z

        scale_pcm = np.float32(1.0 / 32768.0)
        pcm_f = pcm16[: n_hops * hop].astype(np.float32) * scale_pcm
        full = np.concatenate([self.pcm_buf[hop:], pcm_f])
        self.pcm_buf[:] = full[-win:]

        strides = (full.strides[0] * hop, full.strides[0])
        frames = np.lib.stride_tricks.as_strided(full, shape=(n_hops, win), strides=strides)
        windowed = frames * self.window[None, :]
        spec = np.fft.rfft(windowed, n=self.cfg.n_fft, axis=1)
        mag = np.sqrt(spec.real.astype(np.float32) ** 2 + spec.imag.astype(np.float32) ** 2)
        mel_e_all = mag @ self.mel_fb.T
        logmel_out = np.log(mel_e_all + np.float32(1.0e-6)).astype(np.float32)

        s = float(self.cfg.pcen_s)
        one_minus_s = float(1.0 - self.cfg.pcen_s)
        alpha = np.float32(self.cfg.pcen_alpha)
        delta = np.float32(self.cfg.pcen_delta)
        eps = np.float32(self.cfg.pcen_eps)

        zi = (one_minus_s * self.pcen_state.astype(np.float64))[None, :]
        state_all, _ = lfilter([s], [1.0, -one_minus_s], mel_e_all.astype(np.float64), axis=0, zi=zi)
        state_f32 = state_all.astype(np.float32)
        self.pcen_state = state_f32[-1].copy()
        denom = np.power(eps + state_f32, alpha).astype(np.float32)
        pcen_out = (np.sqrt(mel_e_all / denom + delta) - self.sqrt_delta).astype(np.float32)
        return pcen_out, logmel_out


def build_dual_window_features(
    pcen_win: np.ndarray,
    logmel_win: np.ndarray,
    cfg: AudioConfig,
    quantize: bool = False,
) -> np.ndarray:
    """Combine [T, 40] PCEN + [T, 40] Per-Band CMS + Global-Std Log-Mel (mapped to [0, 4]) -> [T, 80].

    Per-band Cepstral Mean Subtraction (CMS) cancels stationary colored noise & mic EQ per mel bin,
    while Global-Std preserves inter-band formant & fricative amplitude contrast.
    """
    lm64 = logmel_win.astype(np.float64)
    band_mean = np.mean(lm64, axis=0, keepdims=True)  # [1, 40]
    centered = lm64 - band_mean
    var = float(np.mean(centered * centered))
    inv_std = 1.0 / (math.sqrt(var) + 1.0e-5)
    lm_norm = centered.astype(np.float32) * np.float32(inv_std)
    lm_scaled = np.clip((lm_norm + np.float32(3.0)) * np.float32(4.0 / 6.0), np.float32(0.0), np.float32(4.0))
    dual = np.concatenate([pcen_win.astype(np.float32), lm_scaled.astype(np.float32)], axis=1)
    if quantize:
        inv_scale = np.float32(1.0 / cfg.input_scale)
        q = np.rint(dual * inv_scale) + float(cfg.input_zp)
        return np.clip(q, -128, 127).astype(np.int8)
    return dual


def build_triple_window_features(
    pcen_win: np.ndarray,
    logmel_win: np.ndarray,
    cfg: AudioConfig,
    quantize: bool = False,
) -> np.ndarray:
    """Combine [T, 40] PCEN + [T, 40] Per-Band CMS Log-Mel + [T, 40] Temporal-Delta Log-Mel -> [T, 120].

    Matches engine/src/postproc.hpp::extract_contiguous_triple_window bit-for-bit:
      - Ch  0..39: Streaming PCEN [0, 4]
      - Ch 40..79: Per-Band CMS + Global-Std Log-Mel mapped [-3s, +3s] -> [0, 4]
      - Ch 80..119: 5-frame temporal delta 0.5*(lm[t+2] - lm[t-2]), Global-Std mapped [-3s, +3s] -> [0, 4]
    """
    lm64 = logmel_win.astype(np.float64)
    band_mean = np.mean(lm64, axis=0, keepdims=True)
    centered = lm64 - band_mean
    inv_std = 1.0 / (math.sqrt(float(np.mean(centered * centered))) + 1.0e-5)
    lm_scaled = np.clip(
        (centered.astype(np.float32) * np.float32(inv_std) + np.float32(3.0)) * np.float32(4.0 / 6.0),
        np.float32(0.0),
        np.float32(4.0),
    )

    # 5-frame temporal delta: 0.5 * (lm[min(t+2, T-1)] - lm[max(t-2, 0)])
    t_len = lm64.shape[0]
    idx_p = np.minimum(np.arange(t_len) + 2, t_len - 1)
    idx_m = np.maximum(np.arange(t_len) - 2, 0)
    delta64 = 0.5 * (lm64[idx_p] - lm64[idx_m])
    inv_dstd = 1.0 / (math.sqrt(float(np.mean(delta64 * delta64))) + 1.0e-5)
    d_scaled = np.clip(
        (delta64.astype(np.float32) * np.float32(inv_dstd) + np.float32(3.0)) * np.float32(4.0 / 6.0),
        np.float32(0.0),
        np.float32(4.0),
    )

    triple = np.concatenate(
        [pcen_win.astype(np.float32), lm_scaled.astype(np.float32), d_scaled.astype(np.float32)],
        axis=1,
    )
    if quantize:
        inv_scale = np.float32(1.0 / cfg.input_scale)
        q = np.rint(triple * inv_scale) + float(cfg.input_zp)
        return np.clip(q, -128, 127).astype(np.int8)
    return triple


def extract_pcen_features(
    pcm16: np.ndarray, cfg: AudioConfig, quantize: bool = False
) -> np.ndarray:
    """Convenience one-shot extractor (matches streaming frame-by-frame)."""
    fe = StreamingPCENFrontend(cfg)
    return fe.process_pcm16(pcm16, quantize=quantize)
