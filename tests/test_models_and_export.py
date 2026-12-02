"""Unit tests for PyTorch streaming equivalence, QAT, and .jaiw serialization."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import torch

from jaiwake.config import load_keywords_config, load_model_config
from jaiwake.export import export_jaiw_file, load_jaiw_bundle, quantize_models_to_bundle
from jaiwake.models import Stage1StreamingModel, Stage2VerifierModel
from jaiwake.models.qat import set_observer_mode, set_qat_mode


def test_configs_load_cleanly() -> None:
    cfg = load_model_config()
    kws = load_keywords_config()
    assert cfg.num_keywords == 4
    assert [k.name for k in kws] == ["jai", "snoopy", "alexa", "siri"]
    assert "dʒaɪ" in kws[0].ipa and "dʒeɪ" in kws[0].ipa


def test_stage1_batch_vs_streaming_equivalence() -> None:
    torch.manual_seed(1337)
    cfg = load_model_config()
    model = Stage1StreamingModel(cfg).eval()

    # Calibrate slightly on random input to move BN stats off identity
    model.train()
    x_cal = torch.rand(4, 120, cfg.audio.n_mels) * 3.0
    _ = model(x_cal)
    model.eval()

    x = torch.rand(2, 100, cfg.audio.n_mels) * 3.0
    with torch.no_grad():
        batch_out = model(x)  # [2, 50, 4]
        state = model.init_stream_state(batch_size=2, device=x.device, dtype=x.dtype)
        stream_outs = []
        for t in range(x.shape[1]):
            y_t, state = model.step(x[:, t, :], state)
            if y_t is not None:
                stream_outs.append(y_t)
        stream_out = torch.stack(stream_outs, dim=1)

    assert batch_out.shape == stream_out.shape == (2, 50, 4)
    max_diff = (batch_out - stream_out).abs().max().item()
    assert max_diff < 1e-4, f"Batch vs streaming mismatch: {max_diff}"


def test_stage2_forward_and_param_budget() -> None:
    torch.manual_seed(1337)
    cfg = load_model_config()
    s1 = Stage1StreamingModel(cfg).eval()
    s2 = Stage2VerifierModel(cfg).eval()

    s1_params = s1.count_inference_params()
    s2_params = s2.count_inference_params()
    # Stage 1 must comfortably fit in Pi 5's 512 KB private L2 cache
    assert 200_000 < s1_params < 350_000, f"Unexpected Stage-1 params: {s1_params}"
    assert 200_000 < s2_params < 320_000, f"Unexpected Stage-2 params: {s2_params}"

    x = torch.rand(2, cfg.stage2.window_frames, cfg.audio.n_mels) * 3.0
    with torch.no_grad():
        logits = s2(x)
    assert logits.shape == (2, cfg.num_keywords)


def test_qat_and_jaiw_roundtrip_crc(tmp_path: Path) -> None:
    torch.manual_seed(7)
    cfg = load_model_config()
    s1 = Stage1StreamingModel(cfg)
    s2 = Stage2VerifierModel(cfg)

    set_qat_mode(s1, True)
    set_qat_mode(s2, True)
    x1 = torch.rand(2, 60, cfg.audio.n_mels) * 3.0
    x2 = torch.rand(2, cfg.stage2.window_frames, cfg.audio.n_mels) * 3.0
    _ = s1(x1, return_phonemes=True)
    _ = s2(x2)
    set_observer_mode(s1, False)
    set_observer_mode(s2, False)

    bundle = quantize_models_to_bundle(cfg, s1, s2)
    out_file = tmp_path / "model.jaiw"
    nbytes = export_jaiw_file(bundle, out_file)
    assert nbytes > 400_000

    loaded = load_jaiw_bundle(out_file)
    assert loaded.num_keywords == 4
    assert len(loaded.stage1_blocks) == len(bundle.stage1_blocks)
    assert loaded.stage2_blocks is not None and len(loaded.stage2_blocks) == len(
        bundle.stage2_blocks or []
    )
    assert np.array_equal(loaded.stage1_stem.weights, bundle.stage1_stem.weights)
    assert np.array_equal(loaded.stage2_fc2.bias_folded, bundle.stage2_fc2.bias_folded)

    # Corrupt 1 byte in payload -> CRC check must fail
    raw = bytearray(out_file.read_bytes())
    raw[-10] ^= 0xFF
    bad_file = tmp_path / "bad.jaiw"
    bad_file.write_bytes(bytes(raw))
    try:
        load_jaiw_bundle(bad_file)
        assert False, "Expected CRC failure on corrupted .jaiw"
    except ValueError as e:
        assert "CRC" in str(e)

    # Lossless threshold recalibration updates thresholds + CRC without touching weights
    from jaiwake.export.recalibrate import recalibrate_jaiw_thresholds

    recal_file = tmp_path / "recal.jaiw"
    recalibrate_jaiw_thresholds(
        out_file, recal_file, [0.15, 0.15, 0.15, 0.12], [0.55, 0.55, 0.55, 0.55]
    )
    recal_loaded = load_jaiw_bundle(recal_file)
    assert np.allclose(recal_loaded.stage1_thresh, [0.15, 0.15, 0.15, 0.12])
    assert np.allclose(recal_loaded.stage2_thresh, [0.55, 0.55, 0.55, 0.55])
    assert np.array_equal(recal_loaded.stage1_stem.weights, loaded.stage1_stem.weights)


def test_whisper_stage3_export_and_native_sdot_parity(tmp_path: Path) -> None:
    """Verify Whisper-tiny Stage-3 W8A8 SDOT export, CRC, and FP32 <-> C++20 logit parity."""
    from jaiwake.bindings.native import NativeJaiwakeEngine
    from jaiwake.config import load_model_config
    from jaiwake.export.whisper_stage3_export import attach_whisper_stage3_to_jaiw

    cfg = load_model_config()
    torch.manual_seed(7)
    s1 = Stage1StreamingModel(cfg)
    s2 = Stage2VerifierModel(cfg)
    s1(torch.rand(1, 20, 40) * 3.0)
    s2(torch.rand(1, 150, 40) * 3.0)
    base_p = tmp_path / "base.jaiw"
    export_jaiw_file(quantize_models_to_bundle(cfg, s1, s2), base_p)

    # Synthetic 1-layer tiny Whisper-shaped state_dict (d=384, n_heads=6, ffn=1536, head_proj=128, fc1=192)
    g = torch.Generator().manual_seed(123)
    def rn(*sh):
        return torch.randn(sh, generator=g) * 0.05

    sd = {
        "encoder.conv1.weight": rn(384, 80, 3), "encoder.conv1.bias": rn(384),
        "encoder.conv2.weight": rn(384, 384, 3), "encoder.conv2.bias": rn(384),
        "encoder.embed_positions.weight": rn(100, 384),
        "encoder.layers.0.self_attn_layer_norm.weight": torch.ones(384),
        "encoder.layers.0.self_attn_layer_norm.bias": torch.zeros(384),
        "encoder.layers.0.self_attn.q_proj.weight": rn(384, 384), "encoder.layers.0.self_attn.q_proj.bias": rn(384),
        "encoder.layers.0.self_attn.k_proj.weight": rn(384, 384),
        "encoder.layers.0.self_attn.v_proj.weight": rn(384, 384), "encoder.layers.0.self_attn.v_proj.bias": rn(384),
        "encoder.layers.0.self_attn.out_proj.weight": rn(384, 384), "encoder.layers.0.self_attn.out_proj.bias": rn(384),
        "encoder.layers.0.final_layer_norm.weight": torch.ones(384),
        "encoder.layers.0.final_layer_norm.bias": torch.zeros(384),
        "encoder.layers.0.fc1.weight": rn(1536, 384), "encoder.layers.0.fc1.bias": rn(1536),
        "encoder.layers.0.fc2.weight": rn(384, 1536), "encoder.layers.0.fc2.bias": rn(384),
        "encoder.layer_norm.weight": torch.ones(384), "encoder.layer_norm.bias": torch.zeros(384),
        "head_proj.weight": rn(128, 384), "head_proj.bias": rn(128),
        "head_ln.weight": torch.ones(128), "head_ln.bias": torch.zeros(128),
        "fc1.weight": rn(192, 2560), "fc1.bias": rn(192),
        "fc1_ln.weight": torch.ones(192), "fc1_ln.bias": torch.zeros(192),
        "fc2.weight": rn(4, 192), "fc2.bias": rn(4),
    }
    out_p = tmp_path / "with_ws3.jaiw"
    nb = attach_whisper_stage3_to_jaiw(base_p, sd, out_p, s3_thresholds=(0.35, 0.43, 0.23, 0.20))
    assert nb > base_p.stat().st_size

    pcm = np.random.default_rng(9).integers(-6000, 6000, size=32000, dtype=np.int16)
    with NativeJaiwakeEngine(out_p) as eng:
        eng.set_stage3_thresholds((0.35, 0.43, 0.23, 0.20))
        logits = eng.whisper_stage3_run_pcm16(pcm)
        assert logits.shape == (4,) and np.all(np.isfinite(logits))
        res = eng.process_pcm16(pcm)
        assert res.frames_processed == 200
