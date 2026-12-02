"""End-to-end 0-LSB bit-exact parity tests: Python INT8 ref vs C++20 ARMv8.2 SDOT engine."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import torch

from jaiwake.bindings import NativeJaiwakeEngine
from jaiwake.config import load_model_config
from jaiwake.dsp import StreamingPCENFrontend
from jaiwake.export import export_jaiw_file, quantize_models_to_bundle
from jaiwake.models import Stage1StreamingModel, Stage2VerifierModel
from jaiwake.models.quant_ref import Int8Stage1Reference, Int8Stage2Reference


def _build_calibrated_bundle(tmp_path: Path):
    torch.manual_seed(2026)
    cfg = load_model_config()
    s1 = Stage1StreamingModel(cfg)
    s2 = Stage2VerifierModel(cfg)

    # Run several forward passes in train mode so BN stats & activation ranges are realistic
    for _ in range(4):
        x1 = torch.rand(4, 80, cfg.audio.n_mels) * 3.5
        x2 = torch.rand(4, cfg.stage2.window_frames, cfg.audio.n_mels) * 3.5
        _ = s1(x1)
        _ = s2(x2)

    s1.eval()
    s2.eval()
    bundle = quantize_models_to_bundle(cfg, s1, s2)
    model_path = tmp_path / "parity.jaiw"
    export_jaiw_file(bundle, model_path)
    return cfg, bundle, model_path


def test_stage1_bit_exact_0_lsb_parity(tmp_path: Path) -> None:
    cfg, bundle, model_path = _build_calibrated_bundle(tmp_path)
    py_ref = Int8Stage1Reference(bundle)

    rng = np.random.default_rng(12345)
    # 200 frames (2.0 seconds -> exercises every dilation tap including d=8!)
    frames_s8 = rng.integers(-128, 128, size=(200, cfg.audio.n_mels), dtype=np.int8)

    with NativeJaiwakeEngine(model_path) as eng:
        emitted_count = 0
        for t in range(frames_s8.shape[0]):
            py_res = py_ref.step(frames_s8[t])
            cpp_res = eng.stage1_step_s8(frames_s8[t])

            if py_res is None:
                assert cpp_res is None
            else:
                assert cpp_res is not None
                py_acc, py_logits = py_res
                cpp_acc, cpp_logits = cpp_res
                # STRICT 0-LSB EXACT INTEGER EQUALITY!
                assert np.array_equal(
                    py_acc, cpp_acc
                ), f"Stage-1 int32 mismatch at t={t}: py={py_acc} cpp={cpp_acc}"
                assert np.allclose(py_logits, cpp_logits, atol=1e-6, rtol=1e-6)
                emitted_count += 1

        assert emitted_count == 100


def test_stage2_bit_exact_0_lsb_parity(tmp_path: Path) -> None:
    cfg, bundle, model_path = _build_calibrated_bundle(tmp_path)
    py_ref = Int8Stage2Reference(bundle)

    rng = np.random.default_rng(67890)
    with NativeJaiwakeEngine(model_path) as eng:
        for trial in range(5):
            win = rng.integers(
                -128, 128, size=(cfg.stage2.window_frames, cfg.audio.n_mels), dtype=np.int8
            )
            py_acc, py_logits = py_ref.run(win)
            cpp_acc, cpp_logits = eng.stage2_run_s8(win)
            assert np.array_equal(
                py_acc, cpp_acc
            ), f"Stage-2 int32 mismatch on trial {trial}: py={py_acc} cpp={cpp_acc}"
            assert np.allclose(py_logits, cpp_logits, atol=1e-6, rtol=1e-6)


def test_streaming_pcen_frontend_parity(tmp_path: Path) -> None:
    cfg, _, model_path = _build_calibrated_bundle(tmp_path)
    py_fe = StreamingPCENFrontend(cfg.audio)

    # Multi-tone + speech-like modulated noise PCM16 (1.0 second = 100 hops)
    rng = np.random.default_rng(42)
    t = np.arange(16000, dtype=np.float64) / 16000.0
    sig = (
        0.3 * np.sin(2.0 * np.pi * 320.0 * t)
        + 0.2 * np.sin(2.0 * np.pi * 1450.0 * t)
        + 0.1 * rng.standard_normal(16000)
    )
    pcm16 = np.clip(np.rint(sig * 24000.0), -32768, 32767).astype(np.int16)

    py_pcen_all = py_fe.process_pcm16(pcm16, quantize=False)

    with NativeJaiwakeEngine(model_path) as eng:
        max_f32_err = 0.0
        max_s8_err = 0
        for i in range(100):
            hop = pcm16[i * 160 : (i + 1) * 160]
            cpp_f32, cpp_s8 = eng.frontend_step_pcm16(hop)
            py_f32 = py_pcen_all[i]
            py_s8 = py_fe.quantize_frame(py_f32)
            max_f32_err = max(max_f32_err, float(np.max(np.abs(py_f32 - cpp_f32))))
            max_s8_err = max(max_s8_err, int(np.max(np.abs(py_s8.astype(int) - cpp_s8.astype(int)))))

        assert max_f32_err < 1e-4, f"PCEN float parity drifted: {max_f32_err}"
        assert max_s8_err <= 1, f"PCEN int8 parity drifted: {max_s8_err}"


def test_arbitrary_pcm_chunking_invariance(tmp_path: Path) -> None:
    _, _, model_path = _build_calibrated_bundle(tmp_path)
    rng = np.random.default_rng(777)
    pcm16 = rng.integers(-12000, 12000, size=16000, dtype=np.int16)

    with NativeJaiwakeEngine(model_path) as eng:
        eng.set_thresholds((0.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 0.0))
        res_full = eng.process_pcm16(pcm16)

        # Now feed the exact same audio in weird irregular chunks (73, 211, 509...)
        eng.reset()
        idx = 0
        chunk_sizes = [73, 211, 509, 17, 400, 1024]
        k = 0
        res_chunked = None
        while idx < len(pcm16):
            cs = chunk_sizes[k % len(chunk_sizes)]
            k += 1
            res_chunked = eng.process_pcm16(pcm16[idx : idx + cs])
            idx += cs

        assert res_chunked is not None
        assert res_full.frames_processed == res_chunked.frames_processed == 100
        assert np.allclose(res_full.stage1_probs, res_chunked.stage1_probs, atol=1e-7)
        assert np.allclose(res_full.stage2_probs, res_chunked.stage2_probs, atol=1e-7)


def test_acoustic_room_hiss_guard_blocks_quiet_and_steady_hiss(tmp_path: Path) -> None:
    _, _, model_path = _build_calibrated_bundle(tmp_path)
    rng = np.random.default_rng(999)
    sr = 16000
    n = sr * 3  # 3 seconds
    t = np.arange(n, dtype=np.float64) / sr
    w = rng.standard_normal(n)
    hp_hiss = w - np.concatenate([[0.0], w[:-1]]) * 0.85

    # DC offset + 50/60/100 Hz AC mains hum over quiet mic hiss
    hum_dc = rng.standard_normal(n) * 0.002 + 0.04 * np.sin(2 * np.pi * 50 * t) + 0.02 * np.sin(2 * np.pi * 100 * t) + 0.03

    # Double keyboard clicks (150 ms apart) over quiet mic hiss
    kb_double = rng.standard_normal(n) * 0.002
    for off in (16000, 18400):
        kb_double[off : off + 240] += rng.standard_normal(240) * 0.15 * np.exp(-np.arange(240) / 45.0)

    # Loud hand clap in quiet room
    clap = rng.standard_normal(n) * 0.001
    clap[20000 : 20800] += rng.standard_normal(800) * 0.30 * np.exp(-np.arange(800) / 100.0)

    # Low desk thump + sharp click
    thump_click = rng.standard_normal(n) * 0.002
    tt = np.arange(1600, dtype=np.float64) / sr
    thump_click[16000 : 17600] += 0.15 * np.sin(2 * np.pi * 120 * tt) * np.exp(-tt / 0.035)
    thump_click[18500 : 18740] += rng.standard_normal(240) * 0.10 * np.exp(-np.arange(240) / 40.0)

    cases = [
        ("quiet_hiss", np.clip(np.rint(rng.standard_normal(n) * 40.0), -32768, 32767).astype(np.int16)),
        ("steady_white", np.clip(np.rint(rng.standard_normal(n) * 1800.0), -32768, 32767).astype(np.int16)),
        ("hf_mic_hiss", np.clip(np.rint(hp_hiss * 1200.0), -32768, 32767).astype(np.int16)),
        ("dc_50hz_hum", np.clip(np.rint(hum_dc * 32767.0), -32768, 32767).astype(np.int16)),
        ("double_kb_click", np.clip(np.rint(kb_double * 32767.0), -32768, 32767).astype(np.int16)),
        ("loud_clap", np.clip(np.rint(clap * 32767.0), -32768, 32767).astype(np.int16)),
        ("desk_thump_click", np.clip(np.rint(thump_click * 32767.0), -32768, 32767).astype(np.int16)),
    ]

    with NativeJaiwakeEngine(model_path) as eng:
        # Even with maximally permissive Stage-1/Stage-2 thresholds, non-speech room noise/clicks must never trigger
        eng.set_thresholds((0.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 0.0))
        for name, pcm in cases:
            eng.reset()
            for off in range(0, len(pcm) - 320 + 1, 320):
                res = eng.process_pcm16(pcm[off : off + 320])
                assert res.detected_keyword == -1, f"{name} false-triggered kw={res.detected_keyword}"
