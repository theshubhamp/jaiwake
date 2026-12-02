"""Tests for data confusables, augmentation determinism, and FP32->QAT->C++20 smoke training."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader

from jaiwake.bindings import NativeJaiwakeEngine
from jaiwake.config import load_model_config
from jaiwake.data.augment import apply_vtlp, augment_waveform
from jaiwake.data.confusables import build_synthesis_plan
from jaiwake.data.dataset import SyntheticSmokeDataset, collate_stage1
from jaiwake.export import export_jaiw_file, quantize_models_to_bundle
from jaiwake.train.train import seed_everything, train_stage1, train_stage2


def test_synthesis_plan_covers_all_keywords_and_confusables() -> None:
    plan = build_synthesis_plan()
    kw_ids = {item.keyword_id for item in plan}
    assert kw_ids == {-1, 0, 1, 2, 3}
    jai_texts = [item.text for item in plan if item.keyword_id == 0]
    assert any("Jai" in t for t in jai_texts)
    assert any("Jay" in t for t in jai_texts)
    conf_cats = {item.category for item in plan if item.keyword_id == -1}
    assert {"confusable_jai", "confusable_snoopy", "confusable_alexa", "confusable_siri"} <= conf_cats


def test_augmentation_is_deterministic() -> None:
    sig = np.sin(np.linspace(0, 40.0, 16000, dtype=np.float32)) * 0.3
    a = augment_waveform(sig, np.random.default_rng(1337))
    b = augment_waveform(sig, np.random.default_rng(1337))
    assert np.array_equal(a, b)
    assert a.shape == sig.shape and a.dtype == np.float32


def test_vtlp_is_deterministic_and_shifts_formants() -> None:
    feats = np.zeros((40, 40), dtype=np.float32)
    feats[:, 12] = 1.0
    a = apply_vtlp(feats, np.random.default_rng(7), alpha_range=(1.12, 1.12))
    b = apply_vtlp(feats, np.random.default_rng(7), alpha_range=(1.12, 1.12))
    assert np.array_equal(a, b)
    assert a.shape == feats.shape and np.isfinite(a).all()
    assert int(np.argmax(a[0])) > 12


def test_smoke_train_qat_export_and_native_run(tmp_path: Path) -> None:
    cfg = load_model_config()
    seed_everything(cfg.seed)
    device = torch.device("cpu")

    ds1 = SyntheticSmokeDataset(cfg, stage=1, num_samples=16, seed=cfg.seed)
    ds2 = SyntheticSmokeDataset(cfg, stage=2, num_samples=16, seed=cfg.seed + 1)
    dl1 = DataLoader(ds1, batch_size=8, shuffle=True, collate_fn=collate_stage1)
    dl2 = DataLoader(ds2, batch_size=8, shuffle=True)

    s1 = train_stage1(cfg, dl1, device, fp32_epochs=1, qat_epochs=1, lr=2e-3, aux_ctc_weight=0.15)
    s2 = train_stage2(cfg, dl2, device, fp32_epochs=1, qat_epochs=1, lr=2e-3)

    bundle = quantize_models_to_bundle(cfg, s1, s2)
    jaiw_path = tmp_path / "smoke.jaiw"
    export_jaiw_file(bundle, jaiw_path)

    pcm = np.zeros(16000, dtype=np.int16)
    with NativeJaiwakeEngine(jaiw_path) as eng:
        res = eng.process_pcm16(pcm)
        assert res.frames_processed == 100
        assert res.stage1_probs.shape == (4,)


def test_parquet_store_roundtrip_with_stage1_and_stage2(tmp_path: Path) -> None:
    import io
    import wave
    import pytest

    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")

    from jaiwake.data.dataset import (
        Stage1ManifestDataset,
        Stage2WindowDataset,
        build_stage2_sampling_weights,
    )
    from jaiwake.data.parquet_store import load_parquet_utterances, preload_parquet_audio_pool

    def make_wav_bytes(freq: float, n_samples: int = 16000) -> bytes:
        t = np.arange(n_samples, dtype=np.float32) / 16000.0
        pcm = np.clip(np.rint(np.sin(2.0 * np.pi * freq * t) * 8000.0), -32768, 32767).astype("<i2")
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes(pcm.tobytes())
        return buf.getvalue()

    (tmp_path / "data").mkdir()
    (tmp_path / "augmentation").mkdir()

    rows = [
        {
            "audio": {"bytes": make_wav_bytes(300.0), "path": "pos_jai.wav"},
            "rel_path": "synth/shard_000/pos_jai.wav",
            "keyword_id": 0,
            "end_ms": 620.0,
            "weight": 1.0,
            "phoneme_ids": [19, 6, 40],
            "text": "Hey Jai",
        },
        {
            "audio": {"bytes": make_wav_bytes(440.0), "path": "conf_chai.wav"},
            "rel_path": "synth/shard_conf_extra/conf_chai.wav",
            "keyword_id": -1,
            "end_ms": -1.0,
            "weight": 1.0,
            "phoneme_ids": [],
            "text": "chai",
        },
        {
            "audio": {"bytes": make_wav_bytes(520.0), "path": "hn_door.wav"},
            "rel_path": "hard_negatives/esc50_v9/hn_door.wav",
            "keyword_id": -1,
            "end_ms": -1.0,
            "weight": 1.5,
            "phoneme_ids": [],
            "text": "",
        },
        {
            "audio": {"bytes": make_wav_bytes(600.0), "path": "speech.wav"},
            "rel_path": "corpora/librispeech_wav16/speech.wav",
            "keyword_id": -1,
            "end_ms": -1.0,
            "weight": 1.0,
            "phoneme_ids": [],
            "text": "good morning",
        },
    ]
    schema = pa.schema(
        [
            pa.field("audio", pa.struct([("bytes", pa.binary()), ("path", pa.string())])),
            pa.field("rel_path", pa.string()),
            pa.field("keyword_id", pa.int32()),
            pa.field("end_ms", pa.float32()),
            pa.field("weight", pa.float32()),
            pa.field("phoneme_ids", pa.list_(pa.int32())),
            pa.field("text", pa.string()),
        ]
    )
    pq.write_table(
        pa.Table.from_pylist(rows[:2], schema=schema),
        tmp_path / "data/train-00000-of-00002.parquet",
        compression="zstd",
        row_group_size=1,
    )
    pq.write_table(
        pa.Table.from_pylist(rows[2:], schema=schema),
        tmp_path / "data/train-00001-of-00002.parquet",
        compression="zstd",
        row_group_size=1,
    )

    aug_rows = [
        {"audio": {"bytes": make_wav_bytes(120.0, 8000), "path": "n0.wav"}, "rel_path": "n0.wav", "split_hint": "train"},
        {"audio": {"bytes": make_wav_bytes(180.0, 8000), "path": "n1.wav"}, "rel_path": "n1.wav", "split_hint": "eval_holdout"},
    ]
    aug_schema = pa.schema(
        [
            pa.field("audio", pa.struct([("bytes", pa.binary()), ("path", pa.string())])),
            pa.field("rel_path", pa.string()),
            pa.field("split_hint", pa.string()),
        ]
    )
    pq.write_table(
        pa.Table.from_pylist(aug_rows, schema=aug_schema),
        tmp_path / "augmentation/noises-00000-of-00001.parquet",
        compression="zstd",
        row_group_size=1,
    )

    records, store = load_parquet_utterances(tmp_path, split="train", max_cached_row_groups=2)
    assert len(records) == 4
    assert len(store) == 4
    assert records[0].phoneme_ids == (19, 6, 40)

    # Verify stratified weights assign all 4 buckets properly on relative synth/ paths
    probs = build_stage2_sampling_weights(records)
    assert len(probs) == 4
    assert abs(sum(probs) - 1.0) < 1e-5
    assert all(p > 0.0 for p in probs)

    # Verify eval_holdout noise is excluded when split_hint="train"
    noise_pool = preload_parquet_audio_pool(tmp_path, split="noises", split_hint="train")
    assert len(noise_pool) == 1 and len(noise_pool[0]) == 8000

    cfg = load_model_config()
    ds1 = Stage1ManifestDataset(records, cfg, augment=True, noise_pool=noise_pool, audio_store=store)
    feats1, tgt1, w1, ph1 = ds1[0]
    assert feats1.shape == (240, 40)
    assert tgt1[:, 0].max().item() == 1.0
    assert ph1.tolist() == [19, 6, 40]

    ds2 = Stage2WindowDataset(records, cfg, augment=True, noise_pool=noise_pool, audio_store=store)
    feats2, lbl2, w2 = ds2[2]
    assert feats2.shape == (150, 40)
    assert lbl2.sum().item() == 0.0
    assert w2.item() == 1.5
