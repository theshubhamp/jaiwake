"""End-to-end reproducible Modal cloud GPU/CPU training pipeline for jaiwake.

Single-command reproduction of the shipped Raspberry Pi 5 bundle (`models/jaiwake_v1.jaiw`):
    modal run jaiwake/modal_app/pipeline.py --stage all

Individual resumable stages (all backed by persistent modal.Volume("jaiwake-data")):
  1. corpora : Download & scrub LibriSpeech (clean + other-500) + OpenSLR-28 RIRs/noises
  2. synth   : Parallel multi-engine TTS (Kokoro, Piper VITS, eSpeak-NG, Edge-TTS + optional Indic Parler-TTS)
  3. align   : Wav2Vec2 CTC forced alignment + speaker/voice-disjoint train/val split builder
  4. train   : Unified 3-phase winning recipe (Base Stage-1 -> Native C++20 Hard-Negative Mining
               + Stage-1 QAT -> VTLP Stage-1-Aligned 5-Bucket 3-Zone Pyramid Stage-2 QAT -> .jaiw)
  5. eval    : Native C++20 DET sweep on held-out clean speech, noisy other-500, and confusables
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess

try:
    import modal
except ImportError:
    modal = None


def _mine_negatives_worker_proc(args: tuple):
    """Top-level ProcessPoolExecutor worker for parallel native C++20 hard-negative mining."""
    import sys

    sys.path.insert(0, "/app")
    from jaiwake.train.mine_hard_negatives import mine_hard_negatives

    model_path, wavs, out_dir, round_num, m_th, s2_th, max_h, lib_so, tag = args
    return mine_hard_negatives(
        model_path=model_path,
        negative_wav_paths=wavs,
        out_dir=Path(out_dir),
        round_num=round_num,
        mine_threshold=m_th,
        stage2_threshold=s2_th,
        cascade_mode=True,
        max_harvest=max_h,
        lib_path=lib_so,
        source_tag=tag,
    )


def _scan_confusables_worker_proc(args: tuple) -> list[tuple[int, float, float]]:
    """Scan synthetic confusables with frozen Stage 1 to pinpoint exact peak trigger timestamps."""
    import sys
    import numpy as np

    sys.path.insert(0, "/app")
    from jaiwake.bindings.native import NativeJaiwakeEngine
    from jaiwake.data.dataset import read_wav_pcm16

    model_path, lib_so, indexed_paths = args
    pre_pad = 24000  # 1.5 s silence warm-up for PCEN & causal Stage-1 context
    post_pad = 8000  # 0.5 s trailing silence
    step = 320       # 20 ms hop
    results: list[tuple[int, float, float]] = []

    with NativeJaiwakeEngine(model_path, lib_path=lib_so) as eng:
        eng.set_stage2_enabled(False)
        for idx, wav_path in indexed_paths:
            try:
                pcm = read_wav_pcm16(wav_path)
            except Exception:
                continue
            if len(pcm) < 320:
                continue
            eng.reset()
            stream = np.concatenate(
                [np.zeros(pre_pad, dtype=np.int16), pcm, np.zeros(post_pad, dtype=np.int16)]
            )
            max_p = 0.0
            peak_off = pre_pad
            for off in range(0, len(stream) - step + 1, step):
                res = eng.process_pcm16(stream[off : off + step])
                p = float(np.max(res.stage1_probs))
                if p > max_p:
                    max_p = p
                    peak_off = off + step
            peak_ms = (peak_off - pre_pad) * 1000.0 / 16000.0
            results.append((idx, max_p, peak_ms))
    return results


if modal is not None:
    app = modal.App("jaiwake-pipeline")
    volume = modal.Volume.from_name("jaiwake-data", create_if_missing=True)

    base_image = (
        modal.Image.debian_slim(python_version="3.12")
        .apt_install("ffmpeg", "libsndfile1", "espeak-ng", "g++", "make")
        .pip_install(
            "torch>=2.3",
            "torchaudio>=2.3",
            "numpy>=1.26",
            "scipy>=1.13",
            "pyyaml>=6.0",
            "soundfile>=0.12",
            "tqdm>=4.66",
            "kokoro>=0.9",
            "piper-tts>=1.2",
            "edge-tts>=6.1",
            "datasets>=2.19",
        )
        .add_local_dir("configs", remote_path="/app/configs")
        .add_local_dir("engine", remote_path="/app/engine")
        .add_local_dir("jaiwake", remote_path="/app/jaiwake")
    )

    def _local_hf_token() -> str:
        tok = os.environ.get("HF_TOKEN", "").strip()
        if not tok and modal.is_local():
            p = Path.home() / ".cache" / "huggingface" / "token"
            if p.exists():
                tok = p.read_text(encoding="utf-8").strip()
        return tok

    _hf_secrets = [modal.Secret.from_dict({"HF_TOKEN": _local_hf_token()})]

    parler_image = (
        modal.Image.debian_slim(python_version="3.12")
        .apt_install("git", "g++", "libsndfile1")
        .pip_install(
            "torch==2.5.1",
            "torchaudio==2.5.1",
            "transformers==4.46.1",
            "accelerate>=0.34",
            "numpy>=1.26,<2.0",
            "scipy>=1.13",
            "soundfile>=0.12",
            "sentencepiece==0.2.0",
            "protobuf>=4.25,<5.0",
            "git+https://github.com/huggingface/parler-tts.git",
        )
        .add_local_dir("configs", remote_path="/app/configs")
        .add_local_dir("engine", remote_path="/app/engine")
        .add_local_dir("jaiwake", remote_path="/app/jaiwake")
    )

    INDIC_PARLER_TRAIN_SPEAKERS = (
        ("Thoma", "male", "Thoma speaks English with an Indian accent at a moderate pace and clear pitch. Very high quality close-up recording."),
        ("Dinesh", "male", "Dinesh speaks English with an Indian accent at a crisp, brisk conversational pace. Clear recording with no noise."),
        ("Aakash", "male", "Aakash speaks English with an Indian accent in a clear, slightly higher-pitched male voice. Clean audio."),
        ("Tarun", "male", "Tarun speaks English with an Indian accent in a warm, natural male voice at a steady speed. Clear close-up audio."),
        ("Ravi", "male", "Ravi speaks English with a South Indian accent in a calm, articulate male voice. Very clear audio."),
        ("Vikas", "male", "Vikas speaks English with an Indian accent in a deep, resonant male voice at a moderate pace. Clean audio."),
        ("Mary", "female", "Mary speaks English with an Indian accent at a moderate speed and clear natural pitch. Very high quality close-up recording."),
        ("Meera", "female", "Meera speaks English with a South Indian accent in an expressive, clear female voice. Clean audio."),
        ("Sneha", "female", "Sneha speaks English with an Indian accent in a crisp, fast-paced female voice. Very clear audio."),
        ("Gauri", "female", "Gauri speaks English with an Indian accent in a soft, higher-pitched female voice at a natural pace. Clean audio."),
        ("Nisha", "female", "Nisha speaks English with an Indian accent in a bright, clear conversational female voice. Clean recording."),
        ("Riya", "female", "Riya speaks English with an Indian accent in an animated, slightly fast female voice. High quality close-up audio."),
        ("Tisha", "female", "Tisha speaks English with an Indian accent in a calm, clear female voice with slight room ambience."),
        # Regional Pan-Indian speakers (Hindi, Tamil, Telugu, Kannada, Malayalam, Bengali, Marathi, Gujarati)
        ("Rohit", "male", "Rohit speaks English with a North Indian Hindi accent at a natural conversational pace. Clean close-up audio."),
        ("Divya", "female", "Divya speaks English with a North Indian Hindi accent in a clear, expressive female voice at a steady speed. Clean audio."),
        ("Amit", "male", "Amit speaks English with an Indian accent in a crisp, brisk male voice. Very high quality close-up recording."),
        ("Sita", "female", "Sita speaks English with a Hindi accent in a warm, clear female voice at a moderate pace. Clean audio."),
        ("Karthik", "male", "Karthik speaks English with a Tamil South Indian accent in a clear, articulate male voice at a steady speed. Clean audio."),
        ("Senthil", "male", "Senthil speaks English with a Tamil South Indian accent in a deep, natural male voice with slight room ambience."),
        ("Jaya", "female", "Jaya speaks English with a Tamil South Indian accent in a bright, clear female voice at a moderate pace. Clean audio."),
        ("Kavitha", "female", "Kavitha speaks English with a Tamil South Indian accent in a soft, higher-pitched female voice. Clean close-up audio."),
        ("Prakash", "male", "Prakash speaks English with a Telugu South Indian accent in a calm, resonant male voice. Very clear recording."),
        ("Kiran", "male", "Kiran speaks English with a Telugu South Indian accent in an energetic, slightly fast male voice. Clean audio."),
        ("Lalitha", "female", "Lalitha speaks English with a Telugu South Indian accent in a clear, melodic female voice at a natural speed. Clean audio."),
        ("Padma", "female", "Padma speaks English with a Telugu South Indian accent in a warm, steady female voice with slight room reverberation."),
        ("Suresh", "male", "Suresh speaks English with a Kannada South Indian accent in a clear, crisp male voice at a moderate pace. Clean audio."),
        ("Chetan", "male", "Chetan speaks English with a Kannada South Indian accent in a casual conversational male voice. Clean recording."),
        ("Anu", "female", "Anu speaks English with a Kannada South Indian accent in a bright, expressive female voice. High quality close-up audio."),
        ("Vidya", "female", "Vidya speaks English with a Kannada South Indian accent in a calm, articulate female voice at a brisk pace. Clean audio."),
        ("Harish", "male", "Harish speaks English with a Malayalam South Indian accent in a clear, natural male voice at a steady speed. Clean audio."),
        ("Anjali", "female", "Anjali speaks English with a Malayalam South Indian accent in a soft, clear female voice at a moderate pace. Clean audio."),
        ("Arjun", "male", "Arjun speaks English with a Bengali East Indian accent in a warm, clear male voice at a natural speed. Clean audio."),
        ("Aditi", "female", "Aditi speaks English with a Bengali East Indian accent in an expressive, clear female voice. Very high quality audio."),
        ("Sanjay", "male", "Sanjay speaks English with a Marathi West Indian accent in a firm, articulate male voice at a moderate pace. Clean audio."),
        ("Sunita", "female", "Sunita speaks English with a Marathi West Indian accent in a clear, natural female voice at a crisp pace. Clean audio."),
        ("Yash", "male", "Yash speaks English with a Gujarati West Indian accent in an upbeat, clear male voice at a brisk speed. Clean audio."),
        ("Neha", "female", "Neha speaks English with a Gujarati West Indian accent in a bright, slightly higher-pitched female voice. Clean audio."),
    )

    INDIC_PARLER_PROMPTS = (
        ("Jai.", 0, "Jai", "positive_standalone"),
        ("Jay.", 0, "Jay", "positive_standalone"),
        ("Hey Jai.", 0, "Jai", "positive_prefix"),
        ("Okay Jai.", 0, "Jai", "positive_prefix"),
        ("Jai, turn on the lights.", 0, "Jai", "positive_command"),
        ("Jay, what time is it?", 0, "Jay", "positive_command"),
        ("Snoopy.", 1, "Snoopy", "positive_standalone"),
        ("Hey Snoopy.", 1, "Snoopy", "positive_prefix"),
        ("Okay Snoopy.", 1, "Snoopy", "positive_prefix"),
        ("Snoopy, set a timer for five minutes.", 1, "Snoopy", "positive_command"),
        ("Alexa.", 2, "Alexa", "positive_standalone"),
        ("Hey Alexa.", 2, "Alexa", "positive_prefix"),
        ("Okay Alexa.", 2, "Alexa", "positive_prefix"),
        ("Alexa, play some music.", 2, "Alexa", "positive_command"),
        ("Siri.", 3, "Siri", "positive_standalone"),
        ("Hey Siri.", 3, "Siri", "positive_prefix"),
        ("Okay Siri.", 3, "Siri", "positive_prefix"),
        ("Siri, what is the weather tomorrow?", 3, "Siri", "positive_command"),
        ("Chai.", -1, "", "confusable_jai"),
        ("Hot chai.", -1, "", "confusable_jai"),
        ("Chai please.", -1, "", "confusable_jai"),
        ("Masala chai.", -1, "", "confusable_jai"),
        ("Ginger chai.", -1, "", "confusable_jai"),
        ("Jaipur.", -1, "", "confusable_jai"),
        ("Vijay.", -1, "", "confusable_jai"),
        ("Ajay.", -1, "", "confusable_jai"),
        ("Sanjay.", -1, "", "confusable_jai"),
        ("Giant.", -1, "", "confusable_jai"),
        ("Japan.", -1, "", "confusable_jai"),
        ("Jayden.", -1, "", "confusable_jai"),
        ("Jason.", -1, "", "confusable_jai"),
        ("Justify.", -1, "", "confusable_jai"),
        ("Snooping around.", -1, "", "confusable_snoopy"),
        ("Snooper.", -1, "", "confusable_snoopy"),
        ("A sleepy dog.", -1, "", "confusable_snoopy"),
        ("Alex.", -1, "", "confusable_alexa"),
        ("Alexis.", -1, "", "confusable_alexa"),
        ("Alexander.", -1, "", "confusable_alexa"),
        ("City.", -1, "", "confusable_siri"),
        ("Series.", -1, "", "confusable_siri"),
        ("Serious.", -1, "", "confusable_siri"),
    )

    def _compile_native_lib_in_container() -> str:
        """Compile libjaiwake.so inside the Modal Linux container for native mining & DET eval."""
        out_so = "/tmp/libjaiwake.so"
        if Path(out_so).exists():
            return out_so
        subprocess.run(
            [
                "g++",
                "-std=c++20",
                "-O3",
                "-fno-exceptions",
                "-fno-rtti",
                "-shared",
                "-fPIC",
                "-I/app/engine/include",
                "-I/app/engine/src",
                "/app/engine/src/jaiwake.cpp",
                "-o",
                out_so,
                "-lm",
            ],
            check=True,
        )
        return out_so

    # ------------------------------------------------------------------
    # Stage 1: Real Speech Negatives + OpenSLR-28 RIRs & Noises
    # ------------------------------------------------------------------
    @app.function(
        image=base_image,
        cpu=8,
        memory=16384,
        timeout=7200,
        volumes={"/data": volume},
    )
    def prepare_single_corpus_remote(
        corpus_name: str,
        include_other_500: bool = True,
        cv_hours: float = 0.0,
        max_ls_clips: int = 0,
    ) -> dict:
        import sys

        sys.path.insert(0, "/app")
        from jaiwake.data.corpora import (
            merge_noise_manifests,
            prepare_hf_common_voice_negatives,
            prepare_librispeech,
            prepare_musan,
            prepare_rirs,
        )

        corp_root = Path("/data/corpora")
        if corpus_name == "librispeech":
            subsets = ("librispeech_dev_clean", "librispeech_train_clean_100")
            if include_other_500:
                subsets = subsets + ("librispeech_train_other_500",)
            m = prepare_librispeech(
                corp_root,
                subsets=subsets,
                max_clips_per_subset=max_ls_clips if max_ls_clips > 0 else None,
            )
            volume.commit()
            return {"librispeech_negatives": str(m)}
        if corpus_name == "rirs":
            rir_m, slr_n = prepare_rirs(corp_root)
            volume.commit()
            return {"rir_paths": str(rir_m), "slr28_noise_paths": str(slr_n)}
        if corpus_name == "musan":
            mus_n, mus_s = prepare_musan(corp_root)
            volume.commit()
            return {"musan_noise_paths": str(mus_n), "musan_speech_negatives": str(mus_s)}
        if corpus_name == "merge_noise":
            volume.reload()
            nm = merge_noise_manifests(corp_root)
            volume.commit()
            return {"noise_paths": str(nm)}
        if corpus_name == "common_voice" and cv_hours > 0.0:
            cv_m = prepare_hf_common_voice_negatives(
                corp_root, max_hours=cv_hours, hf_token=os.environ.get("HF_TOKEN")
            )
            volume.commit()
            return {"common_voice_negatives": str(cv_m)}
        return {}

    # ------------------------------------------------------------------
    # Stage 2: Multi-Engine TTS Synthesis (Kokoro + Piper + eSpeak-NG + Edge)
    # ------------------------------------------------------------------
    @app.function(
        image=base_image,
        gpu="L4",
        timeout=5400,
        volumes={"/data": volume},
    )
    def synthesize_shard_remote(
        shard_idx: int,
        num_shards: int,
        engines_csv: str = "kokoro,piper,espeak,edge",
        seed: int = 1337,
    ) -> str:
        import sys

        sys.path.insert(0, "/app")
        from jaiwake.data.align import text_to_phoneme_ids
        from jaiwake.data.confusables import build_synthesis_plan
        from jaiwake.data.tts_engines import (
            DEFAULT_SPEEDS,
            EDGE_SPEEDS,
            MultiEngineSynthesizer,
            filter_roster_by_engines,
            write_wav_pcm16,
        )

        engines = tuple(e.strip() for e in engines_csv.split(",") if e.strip())
        roster = filter_roster_by_engines(engines)
        plan = build_synthesis_plan()
        synth = MultiEngineSynthesizer(piper_model_dir="/tmp/piper_models")

        out_dir = Path(f"/data/synth/shard_{shard_idx:03d}")
        out_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = out_dir / "raw_manifest.jsonl"

        rows = []
        idx = 0
        done_in_shard = 0
        for item in plan:
            for spec in roster:
                if spec.engine == "edge":
                    speeds = EDGE_SPEEDS
                elif spec.engine == "espeak":
                    speeds = (0.90, 1.05)
                else:
                    speeds = DEFAULT_SPEEDS
                for spd in speeds:
                    if idx % num_shards != shard_idx:
                        idx += 1
                        continue
                    wav_path = out_dir / f"utt_{idx:07d}.wav"
                    if not wav_path.exists():
                        try:
                            pcm16 = synth.synthesize(item.text, spec, speed=spd)
                        except Exception as exc:
                            print(
                                f"[warn s{shard_idx}] synth failed idx={idx} {spec.engine}/{spec.voice_id}: {exc}",
                                flush=True,
                            )
                            idx += 1
                            continue
                        if pcm16 is None or len(pcm16) < 1600:
                            idx += 1
                            continue
                        write_wav_pcm16(wav_path, pcm16, sample_rate=16000)

                    done_in_shard += 1
                    if done_in_shard % 250 == 0:
                        print(
                            f"[synth shard {shard_idx}] generated {done_in_shard} clips "
                            f"(last: {spec.engine}/{spec.voice_id})",
                            flush=True,
                        )

                    dur_ms = (wav_path.stat().st_size - 44) / 2.0 * (1000.0 / 16000.0)
                    est_end = dur_ms * 0.85 if item.category == "positive_standalone" else dur_ms * 0.45
                    is_conf = item.category.startswith("confusable_")
                    rows.append(
                        {
                            "audio_path": str(wav_path),
                            "keyword_id": item.keyword_id,
                            "end_ms": round(est_end, 1),
                            "text": item.text,
                            "target_keyword_text": item.target_keyword_text,
                            "category": item.category,
                            "engine": spec.engine,
                            "voice_id": f"{spec.engine}_{spec.voice_id}_s{spec.speaker_id}",
                            "accent": spec.accent,
                            "speed": spd,
                            "weight": 3.0 if is_conf else (1.2 if spec.engine == "espeak" else 1.0),
                            "phoneme_ids": text_to_phoneme_ids(item.text),
                        }
                    )
                    idx += 1

        with open(manifest_path, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        volume.commit()
        return str(manifest_path)

    @app.function(
        image=parler_image,
        gpu="A10G",
        timeout=3600,
        secrets=_hf_secrets,
        volumes={"/data": volume},
    )
    def synth_indic_parler_shard_remote(
        shard_idx: int,
        speakers: list[tuple[str, str, str]],
        seed_base: int = 3000,
    ) -> str:
        """Synthesize & Wav2Vec2-align Indic Parler-TTS Indian-accented training voices (optional, requires HF_TOKEN)."""
        from math import gcd
        import sys
        import numpy as np
        from scipy.signal import resample_poly
        import torch
        from parler_tts import ParlerTTSForConditionalGeneration
        from transformers import AutoTokenizer

        sys.path.insert(0, "/app")
        from jaiwake.data.align import Wav2Vec2ForcedAligner, text_to_phoneme_ids
        from jaiwake.data.dataset import read_wav_pcm16
        from jaiwake.data.tts_engines import write_wav_pcm16

        root = Path(f"/data/synth/shard_indic_parler_train/s{shard_idx}")
        root.mkdir(parents=True, exist_ok=True)
        manifest_path = root / "aligned_manifest.jsonl"
        if manifest_path.exists() and manifest_path.stat().st_size > 1000:
            return str(manifest_path)

        hf_tok = os.environ.get("HF_TOKEN", "").strip()
        if not hf_tok:
            return ""

        device = "cuda:0"
        model_id = "ai4bharat/indic-parler-tts"
        model = ParlerTTSForConditionalGeneration.from_pretrained(
            model_id, torch_dtype=torch.bfloat16, token=hf_tok
        ).to(device)
        model.eval()
        tokenizer = AutoTokenizer.from_pretrained(model_id, token=hf_tok)
        desc_tokenizer = AutoTokenizer.from_pretrained(model.config.text_encoder._name_or_path, token=hf_tok)
        src_sr = int(model.config.sampling_rate)
        g = gcd(16000, src_sr)
        aligner = Wav2Vec2ForcedAligner(device="cuda")

        rows: list[dict] = []
        idx = 0
        for spk_name, gender, desc in speakers:
            desc_ids = desc_tokenizer(desc, return_tensors="pt").input_ids.to(device)
            desc_mask = torch.ones_like(desc_ids)
            for p_idx, (text, kw_id, target_kw, cat) in enumerate(INDIC_PARLER_PROMPTS):
                for take in range(2):
                    wp = root / f"{spk_name.lower()}_{idx:05d}.wav"
                    idx += 1
                    if not wp.exists():
                        p_ids = tokenizer(text, return_tensors="pt").input_ids.to(device)
                        p_mask = torch.ones_like(p_ids)
                        wav = np.zeros(0, dtype=np.float32)
                        for attempt in range(3):
                            torch.manual_seed(seed_base + p_idx * 31 + take * 997 + attempt * 7919)
                            with torch.inference_mode():
                                gen = model.generate(
                                    input_ids=desc_ids,
                                    attention_mask=desc_mask,
                                    prompt_input_ids=p_ids,
                                    prompt_attention_mask=p_mask,
                                    do_sample=True,
                                    temperature=0.85,
                                    min_new_tokens=20,
                                )
                            arr = np.asarray(gen.float().cpu().numpy())
                            if arr.ndim >= 2:
                                arr = arr[0]
                            wav = arr.reshape(-1)
                            if wav.size >= int(0.12 * src_sr):
                                break
                        if wav.size < int(0.12 * src_sr):
                            continue
                        wav16 = resample_poly(wav, up=16000 // g, down=src_sr // g).astype(np.float32)
                        wav16 = wav16 * (0.25 / (float(np.max(np.abs(wav16))) + 1e-8))
                        active = np.where(np.abs(wav16) > 0.005)[0]
                        if len(active) > 160:
                            wav16 = wav16[max(0, active[0] - 800) : min(len(wav16), active[-1] + 800)]
                        pcm16 = np.clip(np.rint(wav16 * 32767.0), -32768, 32767).astype(np.int16)
                        if len(pcm16) < 1600:
                            continue
                        write_wav_pcm16(wp, pcm16, sample_rate=16000)
                    else:
                        pcm16 = read_wav_pcm16(wp)

                    row = {
                        "audio_path": str(wp),
                        "keyword_id": kw_id,
                        "end_ms": -1.0,
                        "text": text,
                        "target_keyword_text": target_kw,
                        "category": cat,
                        "engine": "indic_parler",
                        "voice_id": f"indic_parler_{spk_name.lower()}",
                        "speaker": spk_name,
                        "gender": gender,
                        "accent": "en-IN",
                        "weight": 5.0 if kw_id < 0 else 8.0,
                        "phoneme_ids": text_to_phoneme_ids(text),
                    }
                    if kw_id >= 0:
                        span = aligner.align_keyword(pcm16, transcript=text, target_keyword=target_kw)
                        if span is None or span.confidence < 0.20 or not (80.0 <= (span.end_ms - span.start_ms) <= 1500.0):
                            continue
                        row["start_ms"] = span.start_ms
                        row["end_ms"] = span.end_ms
                        row["align_conf"] = span.confidence
                    rows.append(row)

        with open(manifest_path, "w", encoding="utf-8") as fout:
            for r in rows:
                fout.write(json.dumps(r) + "\n")
        volume.commit()
        return str(manifest_path)

    # ------------------------------------------------------------------
    # Stage 3: Wav2Vec2 CTC Forced Alignment + Speaker-Disjoint Split Builder
    # ------------------------------------------------------------------
    @app.function(
        image=base_image,
        gpu="L4",
        timeout=5400,
        volumes={"/data": volume},
    )
    def align_shard_remote(raw_manifest_path: str, min_conf: float = 0.25) -> str:
        import sys

        sys.path.insert(0, "/app")
        from jaiwake.data.align import Wav2Vec2ForcedAligner
        from jaiwake.data.dataset import read_wav_pcm16

        aligner = Wav2Vec2ForcedAligner(device="cuda")
        src = Path(raw_manifest_path)
        dst = src.parent / "aligned_manifest.jsonl"

        kept = 0
        dropped = 0
        with open(src, "r", encoding="utf-8") as fin, open(dst, "w", encoding="utf-8") as fout:
            for line in fin:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                if int(row["keyword_id"]) >= 0 and row.get("target_keyword_text"):
                    pcm16 = read_wav_pcm16(row["audio_path"])
                    span = aligner.align_keyword(
                        pcm16,
                        transcript=row["text"],
                        target_keyword=row["target_keyword_text"],
                    )
                    if span is not None and 80.0 <= (span.end_ms - span.start_ms) <= 1500.0 and span.confidence >= min_conf:
                        row["start_ms"] = span.start_ms
                        row["end_ms"] = span.end_ms
                        row["align_conf"] = span.confidence
                    elif row.get("engine") != "espeak":
                        # Formant eSpeak voices retain heuristic fallback end_ms; drop bad neural alignments
                        dropped += 1
                        continue
                fout.write(json.dumps(row) + "\n")
                kept += 1

        print(f"Aligned {src.name}: kept={kept}, dropped={dropped}", flush=True)
        volume.commit()
        return str(dst)

    @app.function(
        image=base_image,
        cpu=4,
        timeout=1800,
        volumes={"/data": volume},
    )
    def build_splits_remote(seed: int = 1337) -> dict:
        import sys

        sys.path.insert(0, "/app")
        from jaiwake.data.corpora import build_speaker_disjoint_splits

        synth_manifests = sorted(Path("/data/synth").glob("shard_*/aligned_manifest.jsonl"))
        corp_manifests = [
            Path("/data/corpora/manifests/librispeech_negatives.jsonl"),
            Path("/data/corpora/manifests/librispeech_other500_negatives.jsonl"),
            Path("/data/corpora/manifests/musan_speech_negatives.jsonl"),
            Path("/data/corpora/manifests/common_voice_negatives.jsonl"),
        ]
        all_inputs = [*synth_manifests, *corp_manifests]
        out_train = Path("/data/manifests/train.jsonl")
        out_val = Path("/data/manifests/val.jsonl")
        n_train, n_val = build_speaker_disjoint_splits(
            all_inputs, out_train=out_train, out_val=out_val, val_fraction=0.10, seed=seed
        )
        volume.commit()
        return {
            "train_manifest": str(out_train),
            "val_manifest": str(out_val),
            "n_train": n_train,
            "n_val": n_val,
        }

    # ------------------------------------------------------------------
    # Stage 4: Single-Run Winning Training Recipe (Stage-1 -> Mine -> Stage-1 Refine -> Aligned Stage-2 QAT)
    # ------------------------------------------------------------------
    @app.function(
        image=base_image,
        gpu="A10G",
        cpu=8,
        memory=32768,
        timeout=21600,
        volumes={"/data": volume},
    )
    def train_model_remote(
        batch_size: int = 128,
        samples_per_epoch: int = 28000,
    ) -> bytes:
        """Execute the complete winning recipe in one reproducible run and export models/jaiwake_v1.jaiw."""
        import concurrent.futures as cf
        import sys
        import torch
        from torch.utils.data import DataLoader, WeightedRandomSampler

        sys.path.insert(0, "/app")
        from jaiwake.config import load_model_config
        from jaiwake.data.corpora import load_path_list
        from jaiwake.data.dataset import (
            Stage1ManifestDataset,
            Stage2WindowDataset,
            UtteranceRecord,
            build_stage2_sampling_weights,
            collate_stage1,
            load_manifest,
            preload_audio_pool,
        )
        from jaiwake.export import export_jaiw_file, quantize_models_to_bundle
        from jaiwake.train.train import seed_everything, train_stage1, train_stage2

        cfg = load_model_config("/app/configs/model_v1.yaml")
        seed_everything(cfg.seed)
        device = torch.device("cuda")
        lib_so = _compile_native_lib_in_container()

        train_recs = load_manifest("/data/manifests/train.jsonl")
        val_recs = load_manifest("/data/manifests/val.jsonl") if Path("/data/manifests/val.jsonl").exists() else []
        noise_paths = (
            load_path_list("/data/corpora/manifests/noise_paths.jsonl")
            or (
                load_path_list("/data/corpora/manifests/slr28_noise_paths.jsonl")
                + load_path_list("/data/corpora/manifests/musan_noise_paths.jsonl")
            )
        )
        rir_paths = load_path_list("/data/corpora/manifests/rir_paths.jsonl")
        ls_wavs = [
            r.audio_path for r in train_recs if r.keyword_id < 0 and "librispeech" in r.audio_path
        ]

        # Preload RIR, noise, and real speech pools into RAM once (~250 MB) for fast GPU epochs
        noise_pool = preload_audio_pool(noise_paths, max_items=1000, max_samples_per_item=48000, seed=cfg.seed)
        rir_pool = preload_audio_pool(rir_paths, max_items=2500, max_samples_per_item=8000, seed=cfg.seed + 7)
        speech_pool = preload_audio_pool(ls_wavs, max_items=1000, max_samples_per_item=32000, seed=cfg.seed + 13)
        print(
            f"[Train] base_recs={len(train_recs)} val={len(val_recs)} "
            f"pools=(noises={len(noise_pool)}, rirs={len(rir_pool)}, speech={len(speech_pool)})",
            flush=True,
        )

        val_dl1 = (
            DataLoader(
                Stage1ManifestDataset(val_recs[:4000], cfg, augment=False, seed=cfg.seed + 99),
                batch_size=batch_size,
                shuffle=False,
                num_workers=4,
                collate_fn=collate_stage1,
            )
            if val_recs
            else None
        )
        val_dl2 = (
            DataLoader(
                Stage2WindowDataset(val_recs[:4000], cfg, augment=False, seed=cfg.seed + 100),
                batch_size=batch_size,
                shuffle=False,
                num_workers=4,
            )
            if val_recs
            else None
        )

        def _stage1_sampling_weights(recs: list[UtteranceRecord]) -> list[float]:
            kw_counts = [0] * cfg.num_keywords
            neg_w_sum = 0.0
            for r in recs:
                if 0 <= r.keyword_id < cfg.num_keywords:
                    kw_counts[r.keyword_id] += 1
                else:
                    neg_w_sum += max(r.weight, 0.1)
            probs = []
            for r in recs:
                if 0 <= r.keyword_id < cfg.num_keywords:
                    probs.append((0.25 / cfg.num_keywords) / max(kw_counts[r.keyword_id], 1))
                else:
                    probs.append(0.75 * max(r.weight, 0.1) / max(neg_w_sum, 1e-6))
            return probs

        # --- Phase A: Base Stage-1 (Wake Focal + Aux Phoneme CTC -> QAT) & initial Stage-2 ---
        print("\n=== Phase A: Base Stage-1 + Initial Stage-2 Training ===", flush=True)
        dl1_base = DataLoader(
            Stage1ManifestDataset(
                train_recs, cfg, augment=True, noise_pool=noise_pool, rir_pool=rir_pool, speech_pool=speech_pool, seed=cfg.seed
            ),
            batch_size=batch_size,
            sampler=WeightedRandomSampler(_stage1_sampling_weights(train_recs), num_samples=24000, replacement=True),
            num_workers=8,
            pin_memory=True,
            persistent_workers=True,
            collate_fn=collate_stage1,
        )
        s1 = train_stage1(
            cfg, dl1_base, device, fp32_epochs=22, qat_epochs=6, lr=2e-3, aux_ctc_weight=0.15, val_loader=val_dl1
        )
        dl2_base = DataLoader(
            Stage2WindowDataset(
                train_recs, cfg, augment=True, noise_pool=noise_pool, rir_pool=rir_pool, speech_pool=speech_pool, seed=cfg.seed + 1
            ),
            batch_size=batch_size,
            sampler=WeightedRandomSampler(build_stage2_sampling_weights(train_recs), num_samples=20000, replacement=True),
            num_workers=8,
            pin_memory=True,
            persistent_workers=True,
        )
        s2_init = train_stage2(cfg, dl2_base, device, fp32_epochs=12, qat_epochs=4, lr=1.2e-3, val_loader=val_dl2)
        base_jaiw = Path("/tmp/jaiwake_phase_a.jaiw")
        export_jaiw_file(quantize_models_to_bundle(cfg, s1, s2_init), base_jaiw)

        # --- Phase B: Parallel Native C++20 Hard-Negative Mining + Stage-1 Refinement ---
        print("\n=== Phase B: Native C++20 Hard-Negative Mining & Stage-1 Refinement ===", flush=True)
        n_workers = 8
        mine_sample = ls_wavs[:: max(1, len(ls_wavs) // 16000)][:16000]
        mine_chunks = [mine_sample[k::n_workers] for k in range(n_workers)]
        mine_out = Path("/data/hard_negatives/mined_v1")
        hard_recs: list[UtteranceRecord] = []
        with cf.ProcessPoolExecutor(max_workers=n_workers) as ex:
            mine_args = [
                (str(base_jaiw), c, str(mine_out / f"w{k}"), 1, 0.15, 0.25, 1500, lib_so, f"hard_neg_v1_w{k}")
                for k, c in enumerate(mine_chunks)
                if c
            ]
            for st in ex.map(_mine_negatives_worker_proc, mine_args):
                if st.manifest_path.exists():
                    hard_recs.extend(load_manifest(st.manifest_path))
        print(f"[Phase B] Harvested {len(hard_recs)} hard negatives from {len(mine_sample)} speech clips", flush=True)

        refined_recs = [*train_recs, *hard_recs]
        dl1_ref = DataLoader(
            Stage1ManifestDataset(
                refined_recs, cfg, augment=True, noise_pool=noise_pool, rir_pool=rir_pool, speech_pool=speech_pool, seed=cfg.seed + 2
            ),
            batch_size=batch_size,
            sampler=WeightedRandomSampler(_stage1_sampling_weights(refined_recs), num_samples=24000, replacement=True),
            num_workers=8,
            pin_memory=True,
            persistent_workers=True,
            collate_fn=collate_stage1,
        )
        s1 = train_stage1(
            cfg,
            dl1_ref,
            device,
            fp32_epochs=12,
            qat_epochs=5,
            lr=1e-3,
            aux_ctc_weight=0.15,
            val_loader=val_dl1,
            init_state_dict=s1.state_dict(),
        )
        s1.cpu().eval()
        scan_jaiw = Path("/tmp/jaiwake_phase_b.jaiw")
        export_jaiw_file(quantize_models_to_bundle(cfg, s1, s2_init), scan_jaiw)

        # --- Phase C: Stage-1-Aligned Confusables + 5-Bucket Calibrated 3-Zone Pyramid Stage-2 QAT ---
        # Include optional Pan-Indian Indic Parler-TTS voices directly in Stage-2 (keeps Stage-1 clean at 0.00 FA/hr)
        parler_recs: list[UtteranceRecord] = []
        for pat in ("shard_indic_parler_train", "shard_indic_parler_v7"):
            for mp in sorted(Path(f"/data/synth/{pat}").glob("s*/aligned_manifest.jsonl")):
                parler_recs.extend(load_manifest(mp))

        # Mine audible non-speech room-noise Stage-1 peaks (RMS >= -42 dBFS, train SLR28 split only) as a 4.5% anchor
        import numpy as np
        import soundfile as sf
        from jaiwake.bindings.native import NativeJaiwakeEngine
        from jaiwake.data.dataset import read_wav_pcm16
        from jaiwake.data.tts_engines import write_wav_pcm16

        slr28_all = load_path_list("/data/corpora/manifests/slr28_noise_paths.jsonl")
        slr28_train = [p for i, p in enumerate(slr28_all) if i % 10 < 7]
        rn_dir = Path("/data/hard_negatives/room_noise_v1")
        rn_manifest = rn_dir / "mined_room_noise.jsonl"
        rn_recs: list[UtteranceRecord] = []
        if not rn_manifest.exists() and slr28_train:
            rn_dir.mkdir(parents=True, exist_ok=True)
            rows_rn = []
            rn_idx = 0
            with NativeJaiwakeEngine(str(scan_jaiw), lib_path=lib_so) as eng_rn:
                eng_rn.set_stage2_enabled(False)
                for p in slr28_train:
                    try:
                        x, _ = sf.read(p, dtype="float32", always_2d=False)
                        if x.ndim > 1:
                            x = x[:, 0]
                    except Exception:
                        continue
                    if len(x) < 3200:
                        continue
                    x = x[: 16000 * 45]
                    for gain in (1.0, 0.15):
                        pcm = np.clip(np.rint(x * gain * 32767.0), -32768, 32767).astype(np.int16)
                        padded = np.concatenate([np.zeros(8000, np.int16), pcm, np.zeros(8000, np.int16)])
                        eng_rn.reset()
                        cd = 0
                        for off in range(0, len(padded) - 320 + 1, 320):
                            r_rn = eng_rn.process_pcm16(padded[off : off + 320])
                            if cd > 0:
                                cd -= 1
                                continue
                            if float(np.max(r_rn.stage1_probs)) >= 0.07:
                                end_s = off + 320 + 8000
                                start_s = end_s - 38400
                                seg = np.zeros(38400, dtype=np.int16)
                                s_lo, s_hi = max(0, start_s), min(len(padded), end_s)
                                seg[s_lo - start_s : s_hi - start_s] = padded[s_lo:s_hi]
                                seg_f = seg.astype(np.float32) / 32768.0
                                rms_db = 20.0 * float(np.log10(np.sqrt(np.mean(seg_f * seg_f) + 1e-12) + 1e-12))
                                if rms_db >= -42.0:
                                    wp = rn_dir / f"rn_{rn_idx:05d}.wav"
                                    write_wav_pcm16(wp, seg, sample_rate=16000)
                                    rows_rn.append(
                                        {
                                            "audio_path": str(wp),
                                            "keyword_id": -1,
                                            "end_ms": round((off + 320 - start_s) * 1000.0 / 16000.0, 1),
                                            "weight": 1.25,
                                            "text": "",
                                        }
                                    )
                                    rn_idx += 1
                                cd = 40
                                if rn_idx >= 2500:
                                    break
                        if rn_idx >= 2500:
                            break
                    if rn_idx >= 2500:
                        break
            with open(rn_manifest, "w", encoding="utf-8") as fout:
                for row_rn in rows_rn:
                    fout.write(json.dumps(row_rn) + "\n")
        if rn_manifest.exists():
            for rec in load_manifest(rn_manifest):
                try:
                    pcm = read_wav_pcm16(rec.audio_path).astype(np.float32) / 32768.0
                    if 20.0 * float(np.log10(np.sqrt(np.mean(pcm * pcm) + 1e-12) + 1e-12)) >= -42.0:
                        rn_recs.append(UtteranceRecord(rec.audio_path, -1, rec.end_ms, 1.25, (), ""))
                except Exception:
                    continue

        s2_recs = [*refined_recs, *parler_recs]
        print(
            f"\n=== Phase C: Stage-1-Aligned 5-Bucket Stage-2 QAT "
            f"(incl. {len(parler_recs)} Indic Parler + {len(rn_recs)} audible room-noise peaks) ===",
            flush=True,
        )
        conf_items = [
            (i, r.audio_path)
            for i, r in enumerate(s2_recs)
            if r.keyword_id < 0 and "/synth/" in r.audio_path
        ]
        conf_chunks = [conf_items[k::n_workers] for k in range(n_workers)]
        triggered = 0
        with cf.ProcessPoolExecutor(max_workers=n_workers) as ex:
            for batch_res in ex.map(
                _scan_confusables_worker_proc,
                [(str(scan_jaiw), lib_so, c) for c in conf_chunks if c],
            ):
                for idx, max_p, peak_ms in batch_res:
                    if max_p >= 0.08 and peak_ms >= 0.0:
                        orig = s2_recs[idx]
                        s2_recs[idx] = UtteranceRecord(
                            audio_path=orig.audio_path,
                            keyword_id=-1,
                            end_ms=round(peak_ms, 1),
                            weight=round(min(3.5, max(1.5, 1.5 + 2.0 * min(max_p, 1.0))), 2),
                            phoneme_ids=orig.phoneme_ids,
                            text=orig.text,
                        )
                        triggered += 1
        print(
            f"[Phase C] Aligned {triggered}/{len(conf_items)} confusables to exact Stage-1 peak timestamps",
            flush=True,
        )

        # Clean non-double-weighted 5-bucket sampling:
        # 30.0% pos, 34.0% confusables, 16.5% speech hard negs, 4.5% audible room noise, 15.0% general speech
        s2_loss_recs: list[UtteranceRecord] = []
        bkt_raw: list[tuple[str, float]] = []
        for r in s2_recs:
            is_p = "shard_indic_parler" in r.audio_path
            if r.keyword_id >= 0:
                s_w, l_w, bkt = (2.5 if is_p else 1.0), (1.20 if is_p else 1.0), "pos"
            elif "hard_neg" in r.audio_path or "/round_" in r.audio_path:
                s_w, l_w, bkt = min(float(r.weight), 3.0), 1.45, "speech_hneg"
            elif "/synth/" in r.audio_path:
                s_w, l_w, bkt = (2.2 if is_p else min(float(r.weight), 3.0)), 1.45, "conf"
            else:
                s_w, l_w, bkt = 1.0, 1.0, "speech"
            s2_loss_recs.append(UtteranceRecord(r.audio_path, r.keyword_id, r.end_ms, l_w, r.phoneme_ids, r.text))
            bkt_raw.append((bkt, s_w))
        for r in rn_recs:
            s2_loss_recs.append(r)
            bkt_raw.append(("room_noise", 1.0))

        target_fracs = (
            {"pos": 0.30, "conf": 0.34, "speech_hneg": 0.165, "room_noise": 0.045, "speech": 0.15}
            if rn_recs
            else {"pos": 0.30, "conf": 0.35, "speech_hneg": 0.20, "room_noise": 0.0, "speech": 0.15}
        )
        bkt_sums = {k: 0.0 for k in target_fracs}
        for bkt, w in bkt_raw:
            bkt_sums[bkt] += w
        s2_probs = [target_fracs[bkt] * (w / max(bkt_sums[bkt], 1e-12)) for bkt, w in bkt_raw]

        dl2_final = DataLoader(
            Stage2WindowDataset(
                s2_loss_recs, cfg, augment=True, noise_pool=noise_pool, rir_pool=rir_pool, speech_pool=speech_pool, seed=cfg.seed + 3
            ),
            batch_size=batch_size,
            sampler=WeightedRandomSampler(s2_probs, num_samples=max(samples_per_epoch, 30000), replacement=True),
            num_workers=8,
            pin_memory=True,
            persistent_workers=True,
        )
        s2 = train_stage2(
            cfg,
            dl2_final,
            device,
            fp32_epochs=18,
            qat_epochs=6,
            lr=8e-4,
            val_loader=val_dl2,
            init_state_dict=s2_init.state_dict(),
            pos_weight=2.2,
            neg_weight=2.8,
            select_best_val=False,
        )

        ckpt_out = Path("/data/checkpoints/jaiwake_v1.pt")
        ckpt_out.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"stage1": s1.state_dict(), "stage2": s2.state_dict()}, ckpt_out)

        jaiw_out = Path("/data/artifacts/jaiwake_v1.jaiw")
        jaiw_out.parent.mkdir(parents=True, exist_ok=True)
        bundle = quantize_models_to_bundle(cfg, s1, s2)
        nbytes = export_jaiw_file(bundle, jaiw_out)
        print(f"Exported {jaiw_out} ({nbytes / 1024.0:.1f} KB)", flush=True)
        volume.commit()
        return jaiw_out.read_bytes()

    # ------------------------------------------------------------------
    # Stage 5: Native C++20 DET Evaluation (Clean, Noisy other-500, Confusables)
    # ------------------------------------------------------------------
    @app.function(
        image=base_image,
        cpu=4,
        timeout=1800,
        volumes={"/data": volume},
    )
    def eval_model_remote(model_name: str = "jaiwake_v1.jaiw") -> dict:
        """Run native C++20 DET sweep over held-out clean, noisy, and adversarial val sets."""
        import sys

        sys.path.insert(0, "/app")
        from jaiwake.bindings.native import NativeJaiwakeEngine
        from jaiwake.data.dataset import load_manifest
        from jaiwake.train.eval_det import evaluate_native_det

        lib_so = _compile_native_lib_in_container()
        jaiw_path = f"/data/artifacts/{model_name}"
        val_recs = load_manifest("/data/manifests/val.jsonl")

        val_pos = [r for r in val_recs if r.keyword_id >= 0][:1200]
        val_clean = [
            r.audio_path for r in val_recs if r.keyword_id < 0 and "librispeech_wav16" in r.audio_path
        ][:600]
        val_noisy = [
            r.audio_path for r in val_recs if r.keyword_id < 0 and "librispeech_other500" in r.audio_path
        ][:600]
        val_conf = [
            r.audio_path for r in val_recs if r.keyword_id < 0 and "/synth/" in r.audio_path
        ][:600]

        orig_init = NativeJaiwakeEngine.__init__
        NativeJaiwakeEngine.__init__ = lambda self, mp, lib_path=None: orig_init(self, mp, lib_path=lib_so)
        thresholds = [0.35, 0.42, 0.44, 0.50]
        try:
            det_clean = evaluate_native_det(jaiw_path, val_pos, val_clean, thresholds=thresholds)
            print(f"\n=== Clean Speech DET ({len(val_pos)} pos, {len(val_clean)} clean neg) ===", flush=True)
            for kw, pts in det_clean.items():
                print(
                    f"  {kw:6s} -> "
                    + " | ".join(f"th={p.threshold:.2f}: TAR={p.tar*100:.1f}% FA/h={p.fa_per_hr:.2f}" for p in pts),
                    flush=True,
                )
            if val_noisy:
                det_noisy = evaluate_native_det(jaiw_path, val_pos[:200], val_noisy, thresholds=thresholds)
                print(f"\n=== Noisy other-500 DET ({len(val_noisy)} noisy neg) ===", flush=True)
                for kw, pts in det_noisy.items():
                    print(
                        f"  {kw:6s} -> " + " | ".join(f"th={p.threshold:.2f}: FA/h={p.fa_per_hr:.2f}" for p in pts),
                        flush=True,
                    )
            if val_conf:
                det_conf = evaluate_native_det(jaiw_path, val_pos[:200], val_conf, thresholds=thresholds)
                print(f"\n=== Adversarial Confusable Stress Test ({len(val_conf)} confusables) ===", flush=True)
                for kw, pts in det_conf.items():
                    print(
                        f"  {kw:6s} -> " + " | ".join(f"th={p.threshold:.2f}: FA/h={p.fa_per_hr:.1f}" for p in pts),
                        flush=True,
                    )
        finally:
            NativeJaiwakeEngine.__init__ = orig_init
        return {"model": jaiw_path}

    # ------------------------------------------------------------------
    # Local Entrypoint CLI
    # ------------------------------------------------------------------
    @app.local_entrypoint()
    def cli(
        stage: str = "all",
        num_shards: int = 6,
        engines: str = "kokoro,piper,espeak,edge",
        include_other_500: bool = True,
        include_musan: bool = False,
        include_indic_parler: bool = True,
        cv_hours: float = 0.0,
    ) -> None:
        def _run_corpora() -> None:
            jobs = [
                ("librispeech", include_other_500, cv_hours, 0),
                ("rirs", False, 0.0, 0),
            ]
            if include_musan:
                jobs.append(("musan", False, 0.0, 0))
            if cv_hours > 0.0:
                jobs.append(("common_voice", False, cv_hours, 0))
            parts = list(prepare_single_corpus_remote.starmap(jobs))
            merged = prepare_single_corpus_remote.remote("merge_noise")
            print("Corpora ready:", json.dumps({"parts": parts, "merged": merged}, indent=2))

        def _run_synth() -> None:
            manifests = list(
                synthesize_shard_remote.starmap(
                    [(i, num_shards, engines, 1337 + i) for i in range(num_shards)]
                )
            )
            print("Synthesized raw shards:", manifests)
            if include_indic_parler and _local_hf_token():
                p_shards = [list(INDIC_PARLER_TRAIN_SPEAKERS[i::8]) for i in range(8)]
                p_manifests = list(
                    synth_indic_parler_shard_remote.starmap(
                        [(i, s, 3000 + i * 100) for i, s in enumerate(p_shards) if s]
                    )
                )
                print("Synthesized Indic Parler-TTS Indian shards:", p_manifests)
            elif include_indic_parler:
                print("Skipping optional Indic Parler-TTS (set HF_TOKEN or ~/.cache/huggingface/token to enable).")

        def _run_align() -> None:
            raw_shards = [f"/data/synth/shard_{i:03d}/raw_manifest.jsonl" for i in range(num_shards)]
            aligned = list(align_shard_remote.map(raw_shards))
            print("Aligned shards:", aligned)
            splits = build_splits_remote.remote()
            print("Built speaker-disjoint splits:", json.dumps(splits, indent=2))

        def _run_train() -> None:
            blob = train_model_remote.remote()
            out = Path("models/jaiwake_v1.jaiw")
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(blob)
            print(f"Downloaded trained Pi 5 bundle -> {out} ({len(blob) / 1024.0:.1f} KB)")

        def _run_eval() -> None:
            eval_model_remote.remote()

        if stage == "all":
            _run_corpora()
            _run_synth()
            _run_align()
            _run_train()
            _run_eval()
        elif stage == "corpora":
            _run_corpora()
        elif stage == "synth":
            _run_synth()
        elif stage == "align":
            _run_align()
        elif stage == "train":
            _run_train()
        elif stage == "eval":
            _run_eval()
        else:
            raise ValueError(
                f"Unknown stage '{stage}'. Valid stages: all, corpora, synth, align, train, eval"
            )
