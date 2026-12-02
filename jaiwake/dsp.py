"""Deterministic streaming PCEN / Mel front-end aligned with engine/src/frontend.hpp."""

from __future__ import annotations

import math
import numpy as np

from jaiwake.config import AudioConfig


def hz_to_mel(hz: float) -> float:
    return 2595.0 * math.log10(1.0 + hz / 700.0)


def mel_to_hz(mel: float) -> float:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def build_hann_window(win_length: int) -> np.ndarray:
    n = np.arange(win_length, dtype=np.float64)
    win = 0.5 * (1.0 - np.cos(2.0 * math.pi * n / float(win_length)))
    return win.astype(np.float32)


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
        """Stream int16 PCM samples; emits one 40-dim frame per hop (160 samples)."""
        pcm16 = np.asarray(pcm16, dtype=np.int16)
        hop = self.cfg.hop_length
        win = self.cfg.win_length
        scale_pcm = np.float32(1.0 / 32768.0)

        frames = []
        n_hops = len(pcm16) // hop
        for i in range(n_hops):
            chunk = pcm16[i * hop : (i + 1) * hop].astype(np.float32) * scale_pcm
            self.pcm_buf[:-hop] = self.pcm_buf[hop:]
            self.pcm_buf[-hop:] = chunk
            feat = self._compute_frame_float(self.pcm_buf)
            frames.append(self.quantize_frame(feat) if quantize else feat)

        if not frames:
            dtype = np.int8 if quantize else np.float32
            return np.zeros((0, self.cfg.n_mels), dtype=dtype)
        return np.stack(frames, axis=0)


def extract_pcen_features(
    pcm16: np.ndarray, cfg: AudioConfig, quantize: bool = False
) -> np.ndarray:
    """Convenience one-shot extractor (matches streaming frame-by-frame)."""
    fe = StreamingPCENFrontend(cfg)
    return fe.process_pcm16(pcm16, quantize=quantize)
