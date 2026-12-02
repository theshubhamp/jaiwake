"""Zero-dependency ctypes bindings to libjaiwake (C++20 ARMv8.2 SDOT engine)."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from pathlib import Path
import platform
from typing import Optional, Tuple
import numpy as np


REPO_ROOT = Path(__file__).resolve().parent.parent.parent


class _CJaiwakeResult(ctypes.Structure):
    _fields_ = [
        ("detected_keyword", ctypes.c_int32),
        ("detected_confidence", ctypes.c_float),
        ("stage1_probs", ctypes.c_float * 4),
        ("stage2_probs", ctypes.c_float * 4),
        ("stage2_ran", ctypes.c_int32),
        ("frames_processed", ctypes.c_uint64),
    ]


@dataclass
class DetectionResult:
    detected_keyword: int
    detected_name: str
    detected_confidence: float
    stage1_probs: np.ndarray
    stage2_probs: np.ndarray
    stage2_ran: bool
    frames_processed: int


def default_library_path() -> Path:
    ext = "dylib" if platform.system() == "Darwin" else "so"
    return REPO_ROOT / "build" / f"libjaiwake.{ext}"


def load_native_library(lib_path: Path | str | None = None) -> ctypes.CDLL:
    path = Path(lib_path) if lib_path is not None else default_library_path()
    lib = ctypes.CDLL(str(path))

    lib.jaiwake_create_from_file.argtypes = [ctypes.c_char_p]
    lib.jaiwake_create_from_file.restype = ctypes.c_void_p

    lib.jaiwake_destroy.argtypes = [ctypes.c_void_p]
    lib.jaiwake_destroy.restype = None

    lib.jaiwake_reset.argtypes = [ctypes.c_void_p]
    lib.jaiwake_reset.restype = None

    lib.jaiwake_set_thresholds.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.jaiwake_set_thresholds.restype = None

    lib.jaiwake_set_stage3_thresholds.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.jaiwake_set_stage3_thresholds.restype = None

    lib.jaiwake_set_stage2_enabled.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.jaiwake_set_stage2_enabled.restype = None

    lib.jaiwake_process_pcm16.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int16),
        ctypes.c_size_t,
        ctypes.POINTER(_CJaiwakeResult),
    ]
    lib.jaiwake_process_pcm16.restype = ctypes.c_int

    lib.jaiwake_frontend_step_pcm16.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int16),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int8),
    ]
    lib.jaiwake_frontend_step_pcm16.restype = ctypes.c_int

    lib.jaiwake_stage1_step_s8.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int8),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.jaiwake_stage1_step_s8.restype = ctypes.c_int

    lib.jaiwake_stage2_run_s8.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int8),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.jaiwake_stage2_run_s8.restype = ctypes.c_int

    lib.jaiwake_whisper_stage3_run_pcm16.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int16),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.jaiwake_whisper_stage3_run_pcm16.restype = ctypes.c_int

    lib.jaiwake_simd_backend.argtypes = []
    lib.jaiwake_simd_backend.restype = ctypes.c_char_p

    lib.jaiwake_keyword_name.argtypes = [ctypes.c_int32]
    lib.jaiwake_keyword_name.restype = ctypes.c_char_p

    return lib


class NativeJaiwakeEngine:
    """Context-managed Python interface to the native C++20 jaiwake engine."""

    def __init__(self, model_path: Path | str, lib_path: Path | str | None = None) -> None:
        self._lib = load_native_library(lib_path)
        self._handle = self._lib.jaiwake_create_from_file(str(model_path).encode("utf-8"))
        if not self._handle:
            raise RuntimeError(f"Failed to load .jaiw model: {model_path}")

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.jaiwake_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()

    def __enter__(self) -> "NativeJaiwakeEngine":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    @property
    def simd_backend(self) -> str:
        return self._lib.jaiwake_simd_backend().decode("utf-8")

    def reset(self) -> None:
        self._lib.jaiwake_reset(self._handle)

    def set_stage2_enabled(self, enabled: bool) -> None:
        self._lib.jaiwake_set_stage2_enabled(self._handle, 1 if enabled else 0)

    def set_thresholds(
        self, s1: Optional[Tuple[float, ...]] = None, s2: Optional[Tuple[float, ...]] = None
    ) -> None:
        p1 = (ctypes.c_float * 4)(*s1) if s1 is not None else None
        p2 = (ctypes.c_float * 4)(*s2) if s2 is not None else None
        self._lib.jaiwake_set_thresholds(self._handle, p1, p2)

    def set_stage3_thresholds(self, s3: Tuple[float, ...]) -> None:
        p3 = (ctypes.c_float * 4)(*s3)
        self._lib.jaiwake_set_stage3_thresholds(self._handle, p3)

    def process_pcm16(self, pcm16: np.ndarray) -> DetectionResult:
        arr = np.ascontiguousarray(pcm16, dtype=np.int16)
        res = _CJaiwakeResult()
        rc = self._lib.jaiwake_process_pcm16(
            self._handle,
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
            arr.size,
            ctypes.byref(res),
        )
        if rc < 0:
            raise RuntimeError("jaiwake_process_pcm16 failed")
        kw_name = self._lib.jaiwake_keyword_name(res.detected_keyword).decode("utf-8")
        return DetectionResult(
            detected_keyword=int(res.detected_keyword),
            detected_name=kw_name,
            detected_confidence=float(res.detected_confidence),
            stage1_probs=np.array(res.stage1_probs[:], dtype=np.float32),
            stage2_probs=np.array(res.stage2_probs[:], dtype=np.float32),
            stage2_ran=bool(res.stage2_ran),
            frames_processed=int(res.frames_processed),
        )

    def frontend_step_pcm16(self, hop160: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        arr = np.ascontiguousarray(hop160, dtype=np.int16)
        assert arr.shape == (160,)
        pcen = np.empty(40, dtype=np.float32)
        s8 = np.empty(40, dtype=np.int8)
        rc = self._lib.jaiwake_frontend_step_pcm16(
            self._handle,
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
            pcen.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            s8.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        )
        if rc != 0:
            raise RuntimeError("jaiwake_frontend_step_pcm16 failed")
        return pcen, s8

    def stage1_step_s8(self, frame40: np.ndarray) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        arr = np.ascontiguousarray(frame40, dtype=np.int8)
        assert arr.shape == (40,)
        acc = np.empty(4, dtype=np.int32)
        logits = np.empty(4, dtype=np.float32)
        rc = self._lib.jaiwake_stage1_step_s8(
            self._handle,
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            acc.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            logits.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        if rc < 0:
            raise RuntimeError("jaiwake_stage1_step_s8 failed")
        return (acc, logits) if rc == 1 else None

    def stage2_run_s8(self, window_150xC: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        arr = np.ascontiguousarray(window_150xC, dtype=np.int8)
        assert arr.ndim == 2 and arr.shape[0] == 150 and arr.shape[1] in (40, 80, 120)
        acc = np.empty(4, dtype=np.int32)
        logits = np.empty(4, dtype=np.float32)
        rc = self._lib.jaiwake_stage2_run_s8(
            self._handle,
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            acc.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            logits.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        if rc != 0:
            raise RuntimeError(f"jaiwake_stage2_run_s8 failed with rc={rc}")
        return acc, logits

    def whisper_stage3_run_pcm16(self, pcm_32000: np.ndarray) -> np.ndarray:
        arr = np.ascontiguousarray(pcm_32000, dtype=np.int16)
        assert arr.size == 32000
        logits = np.empty(4, dtype=np.float32)
        rc = self._lib.jaiwake_whisper_stage3_run_pcm16(
            self._handle,
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
            logits.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        if rc != 0:
            raise RuntimeError(f"jaiwake_whisper_stage3_run_pcm16 failed with rc={rc}")
        return logits
