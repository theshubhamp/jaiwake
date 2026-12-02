"""Unit & integration tests for Phase 2: multi-TTS roster, Viterbi aligner, corpora, and native miner."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import torch

from jaiwake.config import load_model_config
from jaiwake.data.align import (
    PHONEME_TO_ID,
    PHONEME_VOCAB,
    canonicalize_transcript_for_asr,
    locate_target_word_span,
    text_to_phoneme_ids,
    viterbi_ctc_align,
)
from jaiwake.data.augment import perturb_speed_and_pitch
from jaiwake.data.corpora import (
    build_speaker_disjoint_splits,
    transcript_contains_forbidden_keyword,
)
from jaiwake.data.dataset import (
    Stage1ManifestDataset,
    UtteranceRecord,
    preload_audio_pool,
    read_wav_pcm16,
)
from jaiwake.data.tts_engines import (
    DEFAULT_VOICE_ROSTER,
    filter_roster_by_engines,
    resample_to_16k_pcm16,
    write_wav_pcm16,
)
from jaiwake.export import export_jaiw_file, quantize_models_to_bundle
from jaiwake.models import Stage1StreamingModel, Stage2VerifierModel
from jaiwake.train.mine_hard_negatives import mine_hard_negatives


def test_voice_roster_has_four_engines_and_indian_accents() -> None:
    engines = {v.engine for v in DEFAULT_VOICE_ROSTER}
    assert engines == {"kokoro", "piper", "edge", "espeak"}
    indian_voices = [v for v in DEFAULT_VOICE_ROSTER if v.accent == "en-IN"]
    assert len(indian_voices) >= 8
    assert len(filter_roster_by_engines(("kokoro", "piper"))) < len(DEFAULT_VOICE_ROSTER)

    # Verify resampling 24 kHz -> 16 kHz preserves duration
    wav24 = np.sin(np.linspace(0, 100.0, 24000, dtype=np.float32)) * 0.5
    pcm16 = resample_to_16k_pcm16(wav24, src_sr=24000)
    assert pcm16.dtype == np.int16 and pcm16.shape == (16000,)


def test_phoneme_vocab_and_viterbi_forced_alignment() -> None:
    cfg = load_model_config()
    assert len(PHONEME_VOCAB) == cfg.num_phonemes == 44

    ph_ids = text_to_phoneme_ids("Hey Jai, turn on the lights")
    assert PHONEME_TO_ID["<kw_jai>"] in ph_ids
    assert PHONEME_TO_ID["JH"] in ph_ids and PHONEME_TO_ID["AY"] in ph_ids

    # Synthetic sharp CTC emissions for "HEY|JAI|STOP" (12 chars, 60 frames @ 20 ms)
    alphabet = ["<blk>", "|", "A", "E", "H", "I", "J", "O", "P", "S", "T", "Y"]
    c2i = {c: i for i, c in enumerate(alphabet)}
    clean = "HEY|JAI|STOP"
    tok_ids = [c2i[c] for c in clean]

    t_len = 60
    log_probs = np.full((t_len, len(alphabet)), -8.0, dtype=np.float64)
    log_probs[:, 0] = -0.05  # default blank

    # Plant each character at 4-frame blocks starting at frame 4:
    # H(4..7), E(8..11), Y(12..15), |(16..19), J(20..23), A(24..27), I(28..31), |(32..35)...
    for idx, tid in enumerate(tok_ids):
        f0 = 4 + idx * 4
        log_probs[f0 : f0 + 3, 0] = -8.0
        log_probs[f0 : f0 + 3, tid] = -0.05

    # Normalize rows to valid log-probabilities
    log_probs -= np.log(np.sum(np.exp(log_probs), axis=1, keepdims=True))

    spans, _ = viterbi_ctc_align(log_probs, tok_ids, blank_id=0)
    kw_span = locate_target_word_span("Hey Jai stop", "Jai", spans, clean, frame_duration_ms=20.0)
    assert kw_span is not None
    assert 380.0 <= kw_span.start_ms <= 420.0  # frame 20 * 20ms = 400 ms
    assert 600.0 <= kw_span.end_ms <= 660.0    # frame 31 * 20ms = 620 ms
    assert kw_span.confidence > 0.8


def test_keyword_scrubber_and_speaker_disjoint_splits(tmp_path: Path) -> None:
    assert transcript_contains_forbidden_keyword("Please tell Jai to come")
    assert transcript_contains_forbidden_keyword("JAY went to the market")
    assert transcript_contains_forbidden_keyword("Where is Snoopy?")
    assert transcript_contains_forbidden_keyword("Ask Alexa now")
    assert transcript_contains_forbidden_keyword("Hey Siri")

    # Confusables & normal words must NOT be falsely scrubbed!
    assert not transcript_contains_forbidden_keyword("The giant justified his journey")
    assert not transcript_contains_forbidden_keyword("It is a serious galaxy today")
    assert not transcript_contains_forbidden_keyword("Alexander bought cereal")

    # Speaker-disjoint split test + mined hard negatives stay strictly in train
    m1 = tmp_path / "m1.jsonl"
    with open(m1, "w", encoding="utf-8") as f:
        for spk in range(30):
            for u in range(3):
                f.write(
                    json.dumps(
                        {
                            "audio_path": f"/tmp/s{spk}_u{u}.wav",
                            "keyword_id": -1,
                            "end_ms": -1.0,
                            "speaker_id": f"spk_{spk}",
                            "source": "librispeech",
                        }
                    )
                    + "\n"
                )
        # Hard negative must always go to train
        f.write(
            json.dumps(
                {
                    "audio_path": "/tmp/hn_0.wav",
                    "keyword_id": -1,
                    "end_ms": -1.0,
                    "speaker_id": "spk_0",
                    "source": "hard_neg_r1",
                    "weight": 8.5,
                }
            )
            + "\n"
        )

    out_tr = tmp_path / "train.jsonl"
    out_va = tmp_path / "val.jsonl"
    n_tr, n_va = build_speaker_disjoint_splits([m1], out_tr, out_va, val_fraction=0.25, seed=1337)
    assert n_tr > 0 and n_va > 0

    tr_rows = [json.loads(l) for l in out_tr.read_text().splitlines()]
    va_rows = [json.loads(l) for l in out_va.read_text().splitlines()]
    tr_spks = {r["speaker_id"] for r in tr_rows if r["source"] != "hard_neg_r1"}
    va_spks = {r["speaker_id"] for r in va_rows}
    assert tr_spks.isdisjoint(va_spks)
    assert all(r["source"] != "hard_neg_r1" for r in va_rows)
    assert any(r["source"] == "hard_neg_r1" for r in tr_rows)


def test_real_wav_noise_rir_augmentation_and_native_hard_neg_miner(tmp_path: Path) -> None:
    torch.manual_seed(1337)
    cfg = load_model_config()
    s1 = Stage1StreamingModel(cfg)
    s2 = Stage2VerifierModel(cfg)
    bundle = quantize_models_to_bundle(cfg, s1, s2)
    model_path = tmp_path / "miner_test.jaiw"
    export_jaiw_file(bundle, model_path)

    # Create synthetic negative WAVs + external noise & RIR WAVs
    rng = np.random.default_rng(7)
    neg_wav = tmp_path / "neg_long.wav"
    noise_wav = tmp_path / "musan_noise.wav"
    rir_wav = tmp_path / "slr28_rir.wav"
    write_wav_pcm16(neg_wav, rng.integers(-12000, 12000, size=16000 * 4, dtype=np.int16))
    write_wav_pcm16(noise_wav, rng.integers(-4000, 4000, size=16000 * 3, dtype=np.int16))
    rir = np.zeros(1024, dtype=np.int16)
    rir[0] = 20000
    rir[120] = 6000
    write_wav_pcm16(rir_wav, rir)

    # Verify Stage1ManifestDataset consumes real external noise & RIR WAVs cleanly
    rec = UtteranceRecord(
        audio_path=str(neg_wav),
        keyword_id=0,
        end_ms=900.0,
        weight=1.0,
        phoneme_ids=(PHONEME_TO_ID["JH"], PHONEME_TO_ID["AY"], PHONEME_TO_ID["<kw_jai>"]),
    )
    ds = Stage1ManifestDataset(
        [rec], cfg, augment=True, noise_paths=[str(noise_wav)], rir_paths=[str(rir_wav)], seed=42
    )
    feats, targets, weight, ph = ds[0]
    assert feats.shape == (240, 40)
    assert targets.shape == (120, 4)
    assert len(ph) == 3

    # Run native C++20 cascade-aware hard-negative miner with low threshold so it harvests spikes
    stats = mine_hard_negatives(
        model_path=model_path,
        negative_wav_paths=[neg_wav],
        out_dir=tmp_path / "mined",
        round_num=1,
        mine_threshold=0.05,
        stage2_threshold=0.05,
        cascade_mode=True,
        max_harvest=10,
    )
    assert stats.files_scanned == 1
    assert stats.harvested_total >= 1
    assert stats.manifest_path.exists()

    mined_rows = [json.loads(l) for l in stats.manifest_path.read_text().splitlines()]
    assert len(mined_rows) == stats.harvested_total
    first = mined_rows[0]
    assert first["keyword_id"] == -1
    assert 4.0 <= first["weight"] <= 12.0
    sliced_pcm = read_wav_pcm16(first["audio_path"])
    assert len(sliced_pcm) == int(2.4 * 16000)


def test_canonical_asr_spelling_pitch_jitter_and_ram_pool(tmp_path: Path) -> None:
    text_a, kw_a = canonicalize_transcript_for_asr("Hey Uh-lexa, play music", "Uh-lexa")
    assert text_a == "Hey ALEXA, play music" and kw_a == "ALEXA"
    text_s, kw_s = canonicalize_transcript_for_asr("Okay Seeree!", "Seeree")
    assert text_s == "Okay SIRI!" and kw_s == "SIRI"

    wav = np.sin(np.linspace(0, 50.0, 16000, dtype=np.float32)) * 0.4
    out, rate = perturb_speed_and_pitch(wav, np.random.default_rng(123))
    assert 0.90 <= rate <= 1.12
    assert abs(len(out) - round(len(wav) / rate)) <= 2

    w1 = tmp_path / "r1.wav"
    write_wav_pcm16(w1, np.ones(4000, dtype=np.int16) * 5000)
    pool = preload_audio_pool([str(w1)], max_items=10, max_samples_per_item=2000, seed=1)
    assert len(pool) == 1 and len(pool[0]) == 2000
