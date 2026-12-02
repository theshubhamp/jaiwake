"""Typed configuration loader for jaiwake models and keywords."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple
import yaml


REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_CONFIG = REPO_ROOT / "configs" / "model_v1.yaml"
DEFAULT_KEYWORDS_CONFIG = REPO_ROOT / "configs" / "keywords.yaml"


@dataclass(frozen=True)
class AudioConfig:
    sample_rate: int
    win_length: int
    hop_length: int
    n_fft: int
    n_mels: int
    fmin: float
    fmax: float
    pcen_s: float
    pcen_alpha: float
    pcen_delta: float
    pcen_eps: float
    input_min: float
    input_max: float

    @property
    def input_scale(self) -> float:
        return (self.input_max - self.input_min) / 255.0

    @property
    def input_zp(self) -> int:
        return -128


@dataclass(frozen=True)
class Stage1BlockConfig:
    in_ch: int
    mid_ch: int
    out_ch: int
    kernel: int
    dilation: int


@dataclass(frozen=True)
class Stage1Config:
    stem_channels: int
    stem_kernel: int
    stem_stride: int
    blocks: Tuple[Stage1BlockConfig, ...]


@dataclass(frozen=True)
class Stage2BlockConfig:
    in_ch: int
    mid_ch: int
    out_ch: int
    kernel: int
    stride: int
    dilation: int


@dataclass(frozen=True)
class Stage2Config:
    window_frames: int
    right_context_frames: int
    stem_channels: int
    stem_kernel: int
    stem_stride: int
    blocks: Tuple[Stage2BlockConfig, ...]
    head_hidden: int
    temporal_pyramid: bool = True


@dataclass(frozen=True)
class CascadeConfig:
    stage1_thresholds: Tuple[float, ...]
    stage2_thresholds: Tuple[float, ...]
    smooth_frames: Tuple[int, ...]
    cooldown_frames: Tuple[int, ...]


@dataclass(frozen=True)
class ModelConfig:
    seed: int
    audio: AudioConfig
    num_keywords: int
    num_phonemes: int
    stage1: Stage1Config
    stage2: Stage2Config
    cascade: CascadeConfig


@dataclass(frozen=True)
class KeywordSpec:
    id: int
    name: str
    display: str
    ipa: Tuple[str, ...]
    default_stage1_threshold: float
    default_stage2_threshold: float
    smooth_frames: int
    cooldown_frames: int
    confusables: Tuple[str, ...]


def load_model_config(path: Path | str = DEFAULT_MODEL_CONFIG) -> ModelConfig:
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    audio = AudioConfig(**raw["audio"])
    s1_raw = raw["stage1"]
    s1_blocks = tuple(Stage1BlockConfig(*b) for b in s1_raw["blocks"])
    stage1 = Stage1Config(
        stem_channels=s1_raw["stem_channels"],
        stem_kernel=s1_raw["stem_kernel"],
        stem_stride=s1_raw["stem_stride"],
        blocks=s1_blocks,
    )

    s2_raw = raw["stage2"]
    s2_blocks = tuple(Stage2BlockConfig(*b) for b in s2_raw["blocks"])
    stage2 = Stage2Config(
        window_frames=s2_raw["window_frames"],
        right_context_frames=s2_raw["right_context_frames"],
        stem_channels=s2_raw["stem_channels"],
        stem_kernel=s2_raw["stem_kernel"],
        stem_stride=s2_raw["stem_stride"],
        blocks=s2_blocks,
        head_hidden=s2_raw["head_hidden"],
        temporal_pyramid=bool(s2_raw.get("temporal_pyramid", False)),
    )

    cas_raw = raw["cascade"]
    cascade = CascadeConfig(
        stage1_thresholds=tuple(float(x) for x in cas_raw["stage1_thresholds"]),
        stage2_thresholds=tuple(float(x) for x in cas_raw["stage2_thresholds"]),
        smooth_frames=tuple(int(x) for x in cas_raw["smooth_frames"]),
        cooldown_frames=tuple(int(x) for x in cas_raw["cooldown_frames"]),
    )

    return ModelConfig(
        seed=int(raw["seed"]),
        audio=audio,
        num_keywords=int(raw["num_keywords"]),
        num_phonemes=int(raw["num_phonemes"]),
        stage1=stage1,
        stage2=stage2,
        cascade=cascade,
    )


def load_keywords_config(path: Path | str = DEFAULT_KEYWORDS_CONFIG) -> List[KeywordSpec]:
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    specs: List[KeywordSpec] = []
    for kw in raw["keywords"]:
        specs.append(
            KeywordSpec(
                id=int(kw["id"]),
                name=str(kw["name"]),
                display=str(kw["display"]),
                ipa=tuple(kw["ipa"]),
                default_stage1_threshold=float(kw["default_stage1_threshold"]),
                default_stage2_threshold=float(kw["default_stage2_threshold"]),
                smooth_frames=int(kw["smooth_frames"]),
                cooldown_frames=int(kw["cooldown_frames"]),
                confusables=tuple(kw["confusables"]),
            )
        )
    return specs
