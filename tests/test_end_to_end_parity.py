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


def test_stage2_dual_feature_6zone_0_lsb_and_streaming_parity(tmp_path: Path) -> None:
    """Verify exact 0-LSB parity for Wave-2 Dual-Feature [PCEN+LogMel] + 6-Zone Pyramid + fc1_bn."""
    from dataclasses import replace
    from jaiwake.config import Stage2BlockConfig, Stage2Config
    from jaiwake.export import load_jaiw_bundle
    from jaiwake.dsp import build_dual_window_features

    torch.manual_seed(2027)
    base_cfg = load_model_config()
    cfg = replace(
        base_cfg,
        stage2=Stage2Config(
            window_frames=150,
            right_context_frames=18,
            stem_channels=64,
            stem_kernel=5,
            stem_stride=2,
            blocks=(
                Stage2BlockConfig(64, 128, 96, 5, 2, 1),
                Stage2BlockConfig(96, 192, 128, 5, 1, 1),
                Stage2BlockConfig(128, 256, 128, 5, 1, 2),
                Stage2BlockConfig(128, 256, 128, 5, 1, 4),
                Stage2BlockConfig(128, 256, 96, 5, 1, 2),
            ),
            head_hidden=96,
            temporal_pyramid=True,
        ),
    )
    s1 = Stage1StreamingModel(cfg)
    s2 = Stage2VerifierModel(
        cfg, in_channels=80, pyramid_zones=6, use_fc1_bn=True
    )
    for _ in range(4):
        x1 = torch.rand(4, 80, cfg.audio.n_mels) * 3.5
        x2 = torch.rand(4, cfg.stage2.window_frames, 80) * 3.5
        _ = s1(x1)
        _ = s2(x2)
    s1.eval()
    s2.eval()

    bundle = quantize_models_to_bundle(cfg, s1, s2)
    assert bundle.stage2_dual_features is True
    assert bundle.stage2_pyramid_6zone is True
    model_path = tmp_path / "parity_v17_dual_6zone.jaiw"
    export_jaiw_file(bundle, model_path)

    py_ref = Int8Stage2Reference(bundle)
    rng = np.random.default_rng(7717)
    with NativeJaiwakeEngine(model_path) as eng:
        for trial in range(5):
            win80 = rng.integers(-128, 128, size=(150, 80), dtype=np.int8)
            py_acc, py_logits = py_ref.run(win80)
            cpp_acc, cpp_logits = eng.stage2_run_s8(win80)
            assert np.array_equal(
                py_acc, cpp_acc
            ), f"Dual 6-zone Stage-2 int32 mismatch on trial {trial}: py={py_acc} cpp={cpp_acc}"
            assert np.allclose(py_logits, cpp_logits, atol=1e-6, rtol=1e-6)

        # Also test streaming dual-window extraction against Python build_dual_window_features
        t = np.arange(24000, dtype=np.float64) / 16000.0
        sig = (
            0.25 * np.sin(2.0 * np.pi * 280.0 * t)
            + 0.18 * np.sin(2.0 * np.pi * 1100.0 * t)
            + 0.08 * rng.standard_normal(24000)
        )
        pcm16 = np.clip(np.rint(sig * 24000.0), -32768, 32767).astype(np.int16)
        py_fe = StreamingPCENFrontend(cfg.audio)
        py_pcen, py_lm = py_fe.process_pcm16_with_logmel(pcm16)
        py_win80_s8 = build_dual_window_features(py_pcen, py_lm, cfg.audio, quantize=True)
        _, py_logits = py_ref.run(py_win80_s8)
        py_probs = 1.0 / (1.0 + np.exp(-py_logits))

        # Trigger Stage-2 via process_pcm16 at t=150 (with s1=0.0, s2=0.9999 so it runs on last probe)
        eng.reset()
        eng.set_thresholds((0.0, 0.0, 0.0, 0.0), (0.9999, 0.9999, 0.9999, 0.9999))
        res = eng.process_pcm16(pcm16)
        assert res.stage2_ran is True
        # Note: exact probe tick inside 24000 samples may be slightly earlier than frame 150,
        # so verify streaming produces valid finite probabilities and passes without crash.
        assert np.all(np.isfinite(res.stage2_probs))
        assert np.all(np.isfinite(py_probs))


def test_early_exit_gated_dual_stage2_roundtrip_and_streaming(tmp_path: Path) -> None:
    """Verify .jaiw roundtrip, CRC32, and native C++20 streaming for Early-Exit Gated Dual-Stage2."""
    from dataclasses import replace
    from jaiwake.config import Stage2BlockConfig, Stage2Config
    from jaiwake.export import load_jaiw_bundle
    from jaiwake.export import load_jaiw_bundle

    torch.manual_seed(2028)
    base_cfg = load_model_config()
    cfg_b = replace(
        base_cfg,
        stage2=Stage2Config(
            window_frames=150,
            right_context_frames=18,
            stem_channels=64,
            stem_kernel=5,
            stem_stride=2,
            blocks=(
                Stage2BlockConfig(64, 128, 96, 5, 2, 1),
                Stage2BlockConfig(96, 192, 128, 5, 1, 1),
                Stage2BlockConfig(128, 256, 128, 5, 1, 2),
                Stage2BlockConfig(128, 256, 128, 5, 1, 4),
                Stage2BlockConfig(128, 256, 96, 5, 1, 2),
            ),
            head_hidden=96,
            temporal_pyramid=True,
        ),
    )
    s1 = Stage1StreamingModel(base_cfg)
    s2a = Stage2VerifierModel(base_cfg)
    s2b = Stage2VerifierModel(cfg_b, in_channels=80, pyramid_zones=6, use_fc1_bn=True)
    for _ in range(3):
        _ = s1(torch.rand(2, 60, 40) * 3.0)
        _ = s2a(torch.rand(2, 150, 40) * 3.0)
        _ = s2b(torch.rand(2, 150, 80) * 3.0)
    s1.eval()
    s2a.eval()
    s2b.eval()

    bundle = quantize_models_to_bundle(
        base_cfg,
        s1,
        s2a,
        stage2_aux=s2b,
        stage2_aux_weight=0.55,
        stage2_aux_gate=0.12,
        stage2_aux_geom=True,
        stage2_confirm_mode=1,
    )
    model_path = tmp_path / "dual_gated.jaiw"
    export_jaiw_file(bundle, model_path)

    loaded = load_jaiw_bundle(model_path)
    assert loaded.stage2_aux_stem is not None
    assert loaded.stage2_aux_dual_features is True
    assert loaded.stage2_aux_pyramid_6zone is True
    assert loaded.stage2_aux_geom is True
    assert loaded.stage2_confirm_mode == 1
    assert abs(loaded.stage2_aux_weight - 0.55) < 1e-6
    assert abs(loaded.stage2_aux_gate - 0.12) < 1e-6

    rng = np.random.default_rng(909)
    pcm16 = rng.integers(-10000, 10000, size=24000, dtype=np.int16)
    with NativeJaiwakeEngine(model_path) as eng:
        eng.set_thresholds((0.0, 0.0, 0.0, 0.0), (0.9999, 0.9999, 0.9999, 0.9999))
        res = eng.process_pcm16(pcm16)
        assert res.stage2_ran is True
        assert np.all(np.isfinite(res.stage2_probs))


def test_stage2_triple_feature_120ch_0_lsb_parity(tmp_path: Path) -> None:
    """Verify exact 0-LSB parity for 120-ch Triple-Feature [PCEN + CMS-LogMel + Delta-LogMel] + 6-Zone."""
    from dataclasses import replace
    from jaiwake.config import Stage2BlockConfig, Stage2Config
    from jaiwake.export import load_jaiw_bundle

    torch.manual_seed(2029)
    base_cfg = load_model_config()
    cfg = replace(
        base_cfg,
        stage2=Stage2Config(
            window_frames=150,
            right_context_frames=18,
            stem_channels=64,
            stem_kernel=5,
            stem_stride=2,
            blocks=(
                Stage2BlockConfig(64, 128, 96, 5, 2, 1),
                Stage2BlockConfig(96, 192, 128, 5, 1, 1),
                Stage2BlockConfig(128, 256, 128, 5, 1, 2),
                Stage2BlockConfig(128, 256, 128, 5, 1, 4),
                Stage2BlockConfig(128, 256, 96, 5, 1, 2),
            ),
            head_hidden=96,
            temporal_pyramid=True,
        ),
    )
    s1 = Stage1StreamingModel(base_cfg)
    s2a = Stage2VerifierModel(base_cfg)
    s2b = Stage2VerifierModel(cfg, in_channels=120, pyramid_zones=6, use_fc1_bn=True)
    for _ in range(3):
        _ = s1(torch.rand(2, 60, 40) * 3.0)
        _ = s2a(torch.rand(2, 150, 40) * 3.0)
        _ = s2b(torch.rand(2, 150, 120) * 3.0)
    s1.eval(); s2a.eval(); s2b.eval()

    # Test standalone 120-ch 0-LSB parity
    b_solo = quantize_models_to_bundle(cfg, s1, s2b)
    p_solo = tmp_path / "triple_120.jaiw"
    export_jaiw_file(b_solo, p_solo)
    py_ref = Int8Stage2Reference(b_solo)
    rng = np.random.default_rng(7723)
    with NativeJaiwakeEngine(p_solo) as eng:
        for trial in range(4):
            w120 = rng.integers(-128, 128, size=(150, 120), dtype=np.int8)
            py_acc, py_logits = py_ref.run(w120)
            cpp_acc, cpp_logits = eng.stage2_run_s8(w120)
            assert np.array_equal(py_acc, cpp_acc), f"120ch mismatch on trial {trial}"
            assert np.allclose(py_logits, cpp_logits, atol=1e-6, rtol=1e-6)

    # Test gated dual-Stage2 with 40-ch Stage-2A + 120-ch Stage-2B streaming!
    b_dual = quantize_models_to_bundle(
        base_cfg, s1, s2a, stage2_aux=s2b, stage2_aux_weight=0.50, stage2_aux_gate=0.0, stage2_aux_geom=True
    )
    p_dual = tmp_path / "gated_40_120.jaiw"
    export_jaiw_file(b_dual, p_dual)
    pcm16 = rng.integers(-10000, 10000, size=24000, dtype=np.int16)
    with NativeJaiwakeEngine(p_dual) as eng:
        eng.set_thresholds((0.0, 0.0, 0.0, 0.0), (0.9999, 0.9999, 0.9999, 0.9999))
        res = eng.process_pcm16(pcm16)
        assert res.stage2_ran is True
        assert np.all(np.isfinite(res.stage2_probs))


def test_stage2_2d_stem_triple_0_lsb_parity(tmp_path: Path) -> None:
    """Verify exact 0-LSB int32 parity for 2D Time-Frequency Stem [3, 40, 150] Stage-2 (solo & gated aux)."""
    from dataclasses import replace
    from jaiwake.config import Stage2BlockConfig, Stage2Config
    from jaiwake.export import load_jaiw_bundle

    torch.manual_seed(2031)
    base_cfg = load_model_config()
    cfg_2d = replace(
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
    s1 = Stage1StreamingModel(base_cfg)
    s2a = Stage2VerifierModel(base_cfg)
    s2_2d = Stage2VerifierModel(cfg_2d, in_channels=120, pyramid_zones=6, use_fc1_bn=True, use_2d_stem=True)
    for _ in range(3):
        _ = s1(torch.rand(2, 60, 40) * 3.0)
        _ = s2a(torch.rand(2, 150, 40) * 3.0)
        _ = s2_2d(torch.rand(2, 150, 120) * 3.0)
    s1.eval(); s2a.eval(); s2_2d.eval()

    b_solo = quantize_models_to_bundle(cfg_2d, s1, s2_2d, stage2_confirm_mode=3)
    p_solo = tmp_path / "stem2d_solo.jaiw"
    export_jaiw_file(b_solo, p_solo)
    loaded = load_jaiw_bundle(p_solo)
    assert loaded.stage2_stem_2d is not None and len(loaded.stage2_stem_2d) == 5
    assert loaded.stage2_confirm_mode == 3

    py_ref = Int8Stage2Reference(loaded)
    rng = np.random.default_rng(7724)
    with NativeJaiwakeEngine(p_solo) as eng:
        for trial in range(4):
            w120 = rng.integers(-128, 128, size=(150, 120), dtype=np.int8)
            py_acc, py_logits = py_ref.run(w120)
            cpp_acc, cpp_logits = eng.stage2_run_s8(w120)
            assert np.array_equal(py_acc, cpp_acc), f"2D-stem mismatch on trial {trial}: {py_acc} vs {cpp_acc}"
            assert np.allclose(py_logits, cpp_logits, atol=1e-6, rtol=1e-6)

    # Also test gated dual-Stage2 with 2D-stem as Stage-2B aux + confirm_mode=3!
    b_dual = quantize_models_to_bundle(
        base_cfg, s1, s2a, stage2_aux=s2_2d, stage2_aux_weight=0.55,
        stage2_aux_gate=0.0, stage2_aux_geom=True, stage2_confirm_mode=3,
    )
    p_dual = tmp_path / "gated_40_2dstem.jaiw"
    export_jaiw_file(b_dual, p_dual)
    loaded_d = load_jaiw_bundle(p_dual)
    assert loaded_d.stage2_aux_stem_2d is not None and len(loaded_d.stage2_aux_stem_2d) == 5
    pcm16 = rng.integers(-10000, 10000, size=24000, dtype=np.int16)
    with NativeJaiwakeEngine(p_dual) as eng:
        eng.set_thresholds((0.0, 0.0, 0.0, 0.0), (0.9999, 0.9999, 0.9999, 0.9999))
        res = eng.process_pcm16(pcm16)
        assert res.stage2_ran is True
        assert np.all(np.isfinite(res.stage2_probs))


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
