"""Multi-engine TTS synthesis registry (Kokoro US/UK/Indian, Piper VITS, Edge-TTS).

Combines three distinct acoustic/vocoder families so wake-word models learn true
phonetics rather than overfitting to a single TTS vocoder signature.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import wave
import numpy as np
from scipy.signal import resample_poly


@dataclass(frozen=True)
class VoiceSpec:
    engine: str        # "kokoro", "piper", "edge"
    voice_id: str      # Engine-specific voice identifier
    accent: str        # "en-IN", "en-US", "en-GB", "en-AU"
    lang_code: str     # Engine lang code (e.g. Kokoro 'a'/'b'/'h')
    speaker_id: int = 0


# Curated multi-engine voice roster with strong Indian English + US/UK/AU coverage
DEFAULT_VOICE_ROSTER: Tuple[VoiceSpec, ...] = (
    # --- Kokoro-82M (US, UK, and native Hindi/Indian voices) ---
    VoiceSpec("kokoro", "hf_alpha", "en-IN", "h"),
    VoiceSpec("kokoro", "hf_beta", "en-IN", "h"),
    VoiceSpec("kokoro", "hm_omega", "en-IN", "h"),
    VoiceSpec("kokoro", "hm_psi", "en-IN", "h"),
    VoiceSpec("kokoro", "af_heart", "en-US", "a"),
    VoiceSpec("kokoro", "af_bella", "en-US", "a"),
    VoiceSpec("kokoro", "af_nova", "en-US", "a"),
    VoiceSpec("kokoro", "af_sky", "en-US", "a"),
    VoiceSpec("kokoro", "am_adam", "en-US", "a"),
    VoiceSpec("kokoro", "am_michael", "en-US", "a"),
    VoiceSpec("kokoro", "am_fenrir", "en-US", "a"),
    VoiceSpec("kokoro", "bf_emma", "en-GB", "b"),
    VoiceSpec("kokoro", "bf_isabella", "en-GB", "b"),
    VoiceSpec("kokoro", "bm_george", "en-GB", "b"),
    VoiceSpec("kokoro", "bm_lewis", "en-GB", "b"),
    # --- Piper VITS (distinct VITS vocoder; LibriTTS multi-speaker + UK + Hindi) ---
    VoiceSpec("piper", "en_US-lessac-medium", "en-US", "en_US"),
    VoiceSpec("piper", "en_US-amy-medium", "en-US", "en_US"),
    VoiceSpec("piper", "en_US-ryan-medium", "en-US", "en_US"),
    VoiceSpec("piper", "en_GB-alba-medium", "en-GB", "en_GB"),
    VoiceSpec("piper", "en_GB-northern_english_male-medium", "en-GB", "en_GB"),
    VoiceSpec("piper", "en_US-libritts_r-medium", "en-US", "en_US", speaker_id=0),
    VoiceSpec("piper", "en_US-libritts_r-medium", "en-US", "en_US", speaker_id=12),
    VoiceSpec("piper", "en_US-libritts_r-medium", "en-US", "en_US", speaker_id=45),
    VoiceSpec("piper", "en_US-libritts_r-medium", "en-US", "en_US", speaker_id=88),
    VoiceSpec("piper", "en_US-libritts_r-medium", "en-US", "en_US", speaker_id=132),
    VoiceSpec("piper", "en_US-libritts_r-medium", "en-US", "en_US", speaker_id=210),
    # --- Edge-TTS Neural (strong native Indian English + global accents) ---
    VoiceSpec("edge", "en-IN-NeerjaNeural", "en-IN", "en-IN"),
    VoiceSpec("edge", "en-IN-PrabhatNeural", "en-IN", "en-IN"),
    VoiceSpec("edge", "en-IN-NeerjaExpressiveNeural", "en-IN", "en-IN"),
    VoiceSpec("edge", "en-US-AriaNeural", "en-US", "en-US"),
    VoiceSpec("edge", "en-US-GuyNeural", "en-US", "en-US"),
    VoiceSpec("edge", "en-US-JennyNeural", "en-US", "en-US"),
    VoiceSpec("edge", "en-GB-SoniaNeural", "en-GB", "en-GB"),
    VoiceSpec("edge", "en-GB-RyanNeural", "en-GB", "en-GB"),
    VoiceSpec("edge", "en-AU-NatashaNeural", "en-AU", "en-AU"),
    VoiceSpec("edge", "en-AU-WilliamNeural", "en-AU", "en-AU"),
    # --- eSpeak-NG Formant (non-neural Klatt/formant voices -> robustness to tinny/robotic voices) ---
    VoiceSpec("espeak", "en-us", "en-US", "en-us"),
    VoiceSpec("espeak", "en-us+f3", "en-US", "en-us"),
    VoiceSpec("espeak", "en-gb", "en-GB", "en-gb"),
    VoiceSpec("espeak", "en-gb+f2", "en-GB", "en-gb"),
    VoiceSpec("espeak", "en-in", "en-IN", "en-in"),
    VoiceSpec("espeak", "en-in+m3", "en-IN", "en-in"),
)

DEFAULT_SPEEDS: Tuple[float, ...] = (0.86, 1.0, 1.16)
EDGE_SPEEDS: Tuple[float, ...] = (1.0,)


def resample_to_16k_pcm16(audio_f32: np.ndarray, src_sr: int) -> np.ndarray:
    """Resample arbitrary sample-rate float audio to 16 kHz mono int16 PCM."""
    wav = np.asarray(audio_f32, dtype=np.float32)
    if wav.ndim > 1:
        wav = wav.mean(axis=-1)
    if src_sr != 16000:
        from math import gcd

        g = gcd(16000, int(src_sr))
        wav = resample_poly(wav, up=16000 // g, down=int(src_sr) // g).astype(np.float32)
    peak = float(np.max(np.abs(wav))) if wav.size else 0.0
    if peak > 0.99:
        wav = wav * (0.95 / peak)
    return np.clip(np.rint(wav * 32767.0), -32768, 32767).astype(np.int16)


def write_wav_pcm16(path: Path | str, pcm16: np.ndarray, sample_rate: int = 16000) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    arr = np.ascontiguousarray(pcm16, dtype="<i2")
    with wave.open(str(p), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(arr.tobytes())


def filter_roster_by_engines(
    engines: Tuple[str, ...] = ("kokoro", "piper", "edge", "espeak"),
    roster: Tuple[VoiceSpec, ...] = DEFAULT_VOICE_ROSTER,
) -> List[VoiceSpec]:
    allowed = set(engines)
    return [v for v in roster if v.engine in allowed]


class MultiEngineSynthesizer:
    """Lazy-initialized multi-engine TTS synthesizer for Modal / local GPU workers."""

    def __init__(self, piper_model_dir: Path | str = "/data/tts_models/piper") -> None:
        self.piper_model_dir = Path(piper_model_dir)
        self._kokoro_pipes: Dict[str, object] = {}
        self._piper_voices: Dict[str, object] = {}

    def _get_kokoro(self, lang_code: str):
        if lang_code not in self._kokoro_pipes:
            from kokoro import KPipeline

            self._kokoro_pipes[lang_code] = KPipeline(lang_code=lang_code)
        return self._kokoro_pipes[lang_code]

    def _ensure_piper_voice(self, voice_id: str):
        if voice_id in self._piper_voices:
            return self._piper_voices[voice_id]

        import urllib.request
        from piper.voice import PiperVoice

        self.piper_model_dir.mkdir(parents=True, exist_ok=True)
        onnx_path = self.piper_model_dir / f"{voice_id}.onnx"
        json_path = self.piper_model_dir / f"{voice_id}.onnx.json"

        if not onnx_path.exists() or not json_path.exists():
            # Standard rhasspy/piper-voices HuggingFace layout:
            # en_US-lessac-medium -> en/en_US/lessac/medium/en_US-lessac-medium.onnx
            locale, name, quality = voice_id.split("-", 2)
            lang = locale.split("_")[0]
            base_url = (
                f"https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/"
                f"{lang}/{locale}/{name}/{quality}/{voice_id}"
            )
            urllib.request.urlretrieve(f"{base_url}.onnx", onnx_path)
            urllib.request.urlretrieve(f"{base_url}.onnx.json", json_path)

        voice = PiperVoice.load(str(onnx_path), config_path=str(json_path))
        self._piper_voices[voice_id] = voice
        return voice

    def synthesize(self, text: str, spec: VoiceSpec, speed: float = 1.0) -> Optional[np.ndarray]:
        """Synthesize text using spec -> 16 kHz mono int16 PCM, or None on failure."""
        if spec.engine == "kokoro":
            pipe = self._get_kokoro(spec.lang_code)
            chunks = [audio for _, _, audio in pipe(text, voice=spec.voice_id, speed=speed)]
            if not chunks:
                return None
            wav24 = np.concatenate(chunks).astype(np.float32)
            return resample_to_16k_pcm16(wav24, src_sr=24000)

        if spec.engine == "piper":
            voice = self._ensure_piper_voice(spec.voice_id)
            sr = int(getattr(voice.config, "sample_rate", 22050))
            num_spk = int(getattr(voice.config, "num_speakers", 1))
            spk_id = spec.speaker_id if num_spk > 1 else None
            length_scale = float(1.0 / max(speed, 0.5))

            # Support both piper-tts >= 1.3 (SynthesisConfig) and 1.2 (synthesize_stream_raw)
            try:
                from piper.config import SynthesisConfig

                syn_cfg = SynthesisConfig(speaker_id=spk_id, length_scale=length_scale)
                pcm_chunks = []
                for chunk in voice.synthesize(text, syn_config=syn_cfg):
                    pcm_chunks.append(np.asarray(chunk.audio_float_array, dtype=np.float32))
                    sr = int(chunk.sample_rate)
                if not pcm_chunks:
                    return None
                return resample_to_16k_pcm16(np.concatenate(pcm_chunks), src_sr=sr)
            except (ImportError, TypeError, AttributeError):
                raw_chunks = list(
                    voice.synthesize_stream_raw(
                        text, speaker_id=spk_id, length_scale=length_scale
                    )
                )
                if not raw_chunks:
                    return None
                pcm_raw = np.frombuffer(b"".join(raw_chunks), dtype="<i2").astype(np.float32) / 32768.0
                return resample_to_16k_pcm16(pcm_raw, src_sr=sr)

        if spec.engine == "edge":
            return self._synthesize_edge(text, spec.voice_id, speed)

        if spec.engine == "espeak":
            return self._synthesize_espeak(text, spec.voice_id, speed)

        raise ValueError(f"Unknown TTS engine: {spec.engine}")

    @staticmethod
    def _synthesize_espeak(text: str, voice_id: str, speed: float) -> Optional[np.ndarray]:
        import io
        import subprocess
        import wave as _wave

        wpm = max(110, min(260, int(round(165 * speed))))
        proc = subprocess.run(
            ["espeak-ng", "-v", voice_id, "-s", str(wpm), "--stdout", text],
            capture_output=True,
            check=False,
        )
        if proc.returncode != 0 or len(proc.stdout) <= 44:
            return None
        with _wave.open(io.BytesIO(proc.stdout), "rb") as wf:
            sr = wf.getframerate()
            raw = wf.readframes(wf.getnframes())
        pcm_f32 = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
        return resample_to_16k_pcm16(pcm_f32, src_sr=sr)

    @staticmethod
    def _synthesize_edge(text: str, voice_id: str, speed: float) -> Optional[np.ndarray]:
        import io
        import subprocess
        import edge_tts

        rate_pct = int(round((speed - 1.0) * 100.0))
        rate_str = f"{rate_pct:+d}%"

        async def _fetch_mp3() -> bytes:
            comm = edge_tts.Communicate(text=text, voice=voice_id, rate=rate_str)
            buf = io.BytesIO()
            async for chunk in comm.stream():
                if chunk["type"] == "audio":
                    buf.write(chunk["data"])
            return buf.getvalue()

        mp3_bytes = asyncio.run(_fetch_mp3())
        if not mp3_bytes:
            return None

        # Decode MP3 bytes -> 16 kHz mono s16le via ffmpeg (installed in Modal image)
        proc = subprocess.run(
            [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                "pipe:0",
                "-f",
                "s16le",
                "-acodec",
                "pcm_s16le",
                "-ac",
                "1",
                "-ar",
                "16000",
                "pipe:1",
            ],
            input=mp3_bytes,
            capture_output=True,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout:
            return None
        return np.frombuffer(proc.stdout, dtype="<i2").copy()
