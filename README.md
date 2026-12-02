# jaiwake

Purpose-built multi-hotword detector for **`Jai`** (`/dʒaɪ/` & `/dʒeɪ/`), **`Snoopy`**, **`Alexa`**, and **`Siri`**, engineered from scratch for **Raspberry Pi 5** (ARM Cortex-A76, ARMv8.2-A `SDOT`) with a zero-dependency C++20 inference kernel behind a pure C11 ABI.

No ONNX, no TFLite, no runtime allocations in the inference loop, and **0-LSB bit-exact parity** between the Python integer reference and the native ARMv8.2 `SDOT` engine.

---

## Architecture

```text
16 kHz Mono PCM16 (10 ms hop = 160 samples)
   │
   ▼
Streaming DSP Front-End (engine/src/frontend.hpp)
   • 512-pt Radix-2 FFT + 40-bin sparse Mel + Streaming PCEN (r=0.5 sqrtf) + Log-Mel -> INT8
   │
   ├──► Stage 1: Always-On Causal Streaming TCN (engine/src/stage1.hpp)
   │      • Stride-2 causal stem (100 Hz -> 50 Hz) + 6 dilated DS-ResBlocks (d=1,2,4,8,4,2)
   │      • 1.71 s receptive field, O(1) ring-buffered compute per 20 ms tick
   │      • ~280K BN-folded INT8 params (fits inside a single Pi 5 Cortex-A76 512 KB L2 cache)
   │      • Training-only auxiliary Phoneme CTC head (discarded at .jaiw export)
   │
   ├──► Stage 2: Triggered Dual-Expert 2D-Stem Micro-Verifier (engine/src/stage2.hpp)
   │      • Wakes only on Stage-1 peaks (anti-aliased coprime 3-frame 6-probe lag-aware schedule,
   │        suffix-safe confirm_mode=3 + cross-keyword Stage-2 rescue)
   │      • 3-channel 1.50 s time-frequency spectrogram [3, F=40, T=150]:
   │        [PCEN | Per-Band CMS Log-Mel | 5-Frame Δ-LogMel]
   │      • 3-layer 2D Conv stem (preserving 20 ms onset/fricative resolution) -> bidirectional
   │        residual 1D TCN -> 6-Zone Phoneme-Order Temporal Pyramid -> FC1(BN) -> FC2(4)
   │      • Gated Product-of-Experts (PoE):
   │          - Stage-2A (281K INT8, distilled 2D-stem): screens every probe (0.200 ms Mac)
   │          - Stage-2B (510K INT8, 20 ms onset-block 2D-stem): runs only when Stage-2A >= 0.18
   │            and fuses via weighted geometric mean (weight = 0.65)
   │      • Zero-overhead acoustic speech guard (219–3500 Hz RMS, sustained voiced 219–1500 Hz
   │        modulation, coincident voiced/HF tilt, voiced spectral crest)
   │
   └──► Stage 3: Gated Whisper-Tiny Phonetic Verifier (engine/src/whisper_stage3.hpp)
          • Runs strictly when Stage 2 confirms a wake candidate (~5–15x/day -> 0.00% idle CPU)
          • Exact 2.00 s 80-bin Whisper Log-Mel frontend + 3-layer distilled Whisper-tiny encoder
            (d=384, 6 heads, 10-zone fine phoneme-order pyramid, 6.44M W8A8 SDOT params)
          • 4x4 register-tiled ARMv8.2-SDOT W8A8 GEMM (9.90 ms Mac / ~42 ms Pi 5 only on wakes)
          • Distilled from fine-tuned multilingual Whisper-small over 521+ hours of mined
            conversational English, Hindi, Hinglish, and Indian-English speech
```

### Measured Accuracy (`models/jaiwake_v1.jaiw`)

Default baked cascade thresholds: `stage1 = [0.22, 0.19, 0.19, 0.17]`, `stage2 = [0.26, 0.24, 0.22, 0.20]`, `stage3 = [0.35, 0.43, 0.23, 0.20]` for `[Jai, Snoopy, Alexa, Siri]`. All numbers below are measured directly on the exported native C++20 binary (`models/jaiwake_v1.jaiw`, `7.43 MB`, pure C++20 ARMv8.2-SDOT).

| Held-Out Benchmark | Recall | False Activation / Rejection | Notes |
| :--- | :--- | :--- | :--- |
| **Combined Clean Positives** (`2,615` clips) | **`99.65%`** (`2,606/2,615`) | — | Full val `99.68%` + Indian Parler `99.0%` |
| **Full Validation Positives** (`2,511` clips) | **`99.68%`** (`Jai 99.5%`, `Snoopy 100.0%`, `Alexa 99.6%`, `Siri 99.8%`) | Full val confusables (`4,528` clips): **`2.03%` FA** (`92/4,528`); subset (`1,200`): **`1.67%`** | All 4 hotwords near-saturated (`+1.1%` over Stage-2 only) |
| **Held-Out Indic Parler-TTS** (`8` speakers, 4M/4F) | **`99.0%`** clean (`103/104`), **`85.6%`** @ 10 dB noise (`89/104`) | Confusables (`128` clips): **`0.00%` FA** (`100.0%` rej) | `0` false wakes on Indic confusables, **`660 ms`** median wake |
| **Noisy & Far-Field Suite** (`304` clips each) | `12 dB`: **`93.4%`**, `8 dB`: **`89.5%`**, quiet far-field: **`93.4%`** | — | Zero regression vs Stage-2 baseline (`+0.3%` to `+1.3%`) |
| **Post-Speech Wake Recall** (`304` clips each) | After En: **`96.4%`**, 0 ms gap: **`87.5%`**, after Hi: **`98.7%`** | — | `+1.3%` to `+3.6%` gain in continuous conversation |
| **Strictly Unseen 5-Voice Eval** (`1,085` clips, 150 ms pad) | **`93.1%`** clean, **`75.0%`** @ 10 dB | Confusables (`715`): **`0.70%` FA** (`5/715`), ordinary speech: **`0/80`** | `+7.6%` unseen recall & `28×` fewer confusable FAs vs v1 |
| **Continuous & Short Hindi Speech** (FLEURS eval, `1.34 hrs`) | — | **`0.00 FA/hr`** continuous, **`0.00%`** short clips (`0/800`) | Zero Hindi false wakes |
| **Continuous & Short English Speech** (LibriSpeech, `2.96 hrs`) | — | **`0.00 FA/hr`** continuous, **`0.00%`** short clips (`0/1,500`); full val (`5,180` clips): **`0.039%`** (`2/5,180`) | `37.5×` fewer LibriSpeech FAs (`0` Alexa, `0` Siri) |
| **OpenSLR-28 / ESC-50 / Acoustic Torture** | — | **`0`** OpenSLR-28 FAs, **`0`** ESC-50 Fold 5 FAs (`0/400`), **`0/7`** torture FAs | Zero environmental or acoustic false wakes |

### Measured Native Speed (`ARMv8.2-SDOT`, single core)

| Component | Measured (Apple Silicon ARMv8.2-SDOT) | Expected Pi 5 (Cortex-A76 @ 2.4 GHz) |
| :--- | :--- | :--- |
| **DSP + Stage 1 (always-on)** | **1,864× realtime** (`0.054%` of 1 core) | **~380–500× realtime** (`<0.26%` of 1 core) |
| **Stage 1 neural only** | **5.57 µs / 20 ms tick** (`3,591×` realtime) | **~16–20 µs / 20 ms tick** (`~1,000×` realtime) |
| **Stage 2A screener (one-shot)** | **0.200 ms / trigger** | **~0.65 ms / trigger** |
| **Stage 3 phonetic verifier (wake-only)** | **9.90 ms / wake** (`0.00%` idle CPU) | **~42 ms / wake** (`0.00%` idle CPU) |
| **Combined `.jaiw` binary size** | **7.43 MB** (64-byte aligned, CRC32) | **7.43 MB** |

---

## Repository Layout

```text
jaiwake/
├── configs/
│   ├── keywords.yaml           # Canonical keywords, IPA variants, thresholds, confusables
│   └── model_v1.yaml           # Reproducible DSP, Stage-1, Stage-2, and cascade hyperparams
├── engine/
│   ├── include/jaiwake.h       # Pure C11 public ABI (extern "C")
│   ├── src/                    # C++20 (-fno-exceptions -fno-rtti) ARMv8.2 SDOT engine
│   │   ├── format.hpp          # 64-byte-aligned .jaiw parser (1D/2D stem + gated aux) + CRC32
│   │   ├── quant.hpp           # Bit-exact fixed-point INT32 -> INT8 requantization
│   │   ├── kernels.hpp         # 8-way unrolled vdotq_s32 GEMV + 16-ch NEON DWConv1D
│   │   ├── frontend.hpp        # Zero-malloc streaming 512-pt FFT + 40-bin PCEN + Log-Mel
│   │   ├── stage1.hpp          # Ring-buffered causal Stage-1 streaming runner
│   │   ├── stage2.hpp          # Bidirectional 1.5 s Stage-2 verifier (2D stem + 6-zone pyramid)
│   │   ├── whisper_stage3.hpp  # Gated 2.0 s 3-layer Whisper-tiny Stage-3 phonetic verifier (W8A8 SDOT)
│   │   ├── postproc.hpp        # Smoother, 6-probe cascade, gated PoE + Stage-3 gate, speech guard
│   │   └── jaiwake.cpp         # Public C ABI implementation
│   ├── tests/                  # C++ kernel unit tests & native benchmark
│   └── CMakeLists.txt          # CMake build with -DJAIWAKE_PI5=ON support
├── jaiwake/
│   ├── config.py               # Typed config loader
│   ├── dsp.py                  # Vectorized & streaming PCEN + CMS Log-Mel + Δ-LogMel front-end
│   ├── models/                 # PyTorch Stage 1, 2D-stem Stage 2, QAT, and 0-LSB INT8 NumPy ref
│   ├── export/                 # BN folding, INT8 quant, .jaiw + Whisper Stage-3 serializer, recalibrate
│   ├── bindings/native.py      # ctypes wrapper around libjaiwake
│   ├── data/                   # Multi-TTS, phonetically faithful aug, ARPAbet align, Parquet store
│   ├── train/                  # FP32->QAT trainer, winning OSS recipe (train_oss_recipe.py), DET eval
│   └── modal_app/pipeline.py   # End-to-end Modal GPU/CPU pipeline
├── models/
│   └── jaiwake_v1.jaiw         # Trained INT8 Pi 5 bundle (7.43 MB, Stage 1 + 2A/2B + Stage 3, CRC32)
├── tests/                      # Pytest suite (streaming parity, 0-LSB C++ parity, smoke train)
├── LICENSE                     # MIT License (source code only)
├── MODEL_LICENSE.md            # CC-BY-NC-4.0 (pretrained weights — non-commercial / research only)
├── Makefile                    # One-command build, test, benchmark, and Pi 5 build
└── pyproject.toml              # Reproducible Python 3.12 environment (uv.lock)
```

---

## Reproducible Setup & Verification

### 1. Local Mac (Apple Silicon) Dev, Parity Tests & Benchmark
```bash
uv sync --python 3.12 --extra dev
make engine
make test    # Runs C++ SDOT vs scalar tests + pytest (0-LSB Python <-> C++20 parity)
make bench   # Benchmarks 60 s of streaming audio on the native engine
```

### 2. Build Directly on Raspberry Pi 5
```bash
make pi5             # Compiles with -mcpu=cortex-a76 -march=armv8.2-a+dotprod+fp16
./build/test_kernels # Verifies ARMv8.2-SDOT backend on Pi 5
```
Or with CMake on Pi 5:
```bash
cmake -S engine -B build-pi5 -DJAIWAKE_PI5=ON
cmake --build build-pi5 -j4
```

### 3. Quickstart (C11 & Python)

Stream 16 kHz mono `int16` PCM in 10–20 ms chunks through the compiled native library:

```c
#include "jaiwake.h"

jaiwake_engine_t* eng = jaiwake_create_from_file("models/jaiwake_v1.jaiw");
jaiwake_result_t res;
while (read_pcm16_320(buf)) { // 20 ms chunks @ 16 kHz
    if (jaiwake_process_pcm16(eng, buf, 320, &res) == 1) {
        printf("Wake: %s (%.2f)\n", jaiwake_keyword_name(res.detected_keyword), res.detected_confidence);
    }
}
jaiwake_destroy(eng);
```

Python wrapper (uses `build/libjaiwake.{dylib,so}`):
```python
from jaiwake.bindings.native import NativeJaiwakeEngine

with NativeJaiwakeEngine("models/jaiwake_v1.jaiw") as eng:
    res = eng.process_pcm16(pcm16_chunk)  # int16 1-D numpy array @ 16 kHz
    if res.detected_keyword >= 0:
        print(res.detected_keyword, res.detected_confidence)
```

Losslessly retune baked thresholds without retraining (recomputes `.jaiw` CRC32 only):
```bash
PYTHONPATH=. .venv/bin/python -m jaiwake.export.recalibrate \
  --in-model models/jaiwake_v1.jaiw --out-model models/jaiwake_custom.jaiw \
  --s1 0.22 0.19 0.19 0.17 --s2 0.26 0.24 0.22 0.20
```

### 4. Training (Colab L4/T4, Local Apple Silicon MPS, or Modal Cloud GPU)

The training recipe (`jaiwake/train/train_oss_recipe.py`) trains on GPU (Colab L4/T4 or Apple Silicon MPS) using:
- **Training Data:** Public and research speech/noise/TTS corpora — LibriSpeech, AMI room meetings, People's Speech, Google FLEURS Hindi, Gram Vaani, IndicTTS-Hindi, MUCS/Noisy Hinglish, NPTEL Indian-English, OpenSLR-28 RIRs/noises, MUSAN, ESC-50 (folds 1–4 only), Kokoro-82M, Indic Parler-TTS (24 train-only speakers), Parler-TTS-Mini v1.1, Piper VITS, and eSpeak-NG, with Wav2Vec2 CTC forced-aligned positives and native C++20 self-mined hard negatives. (The consolidated training dataset is kept private due to mixed upstream redistribution terms.)
- **Stage 1:** Causal streaming TCN with 45% preceding-speech splicing (0–35 ms gap coverage), heavy continuous English/Hindi speech (`39%` + protected mined continuous speech), OpenSLR-28/ESC-50 negatives, and auxiliary Phoneme CTC.
- **Stage 2:** 3-channel 2D-stem `[PCEN | CMS Log-Mel | Δ-LogMel]` verifier with synchronized per-40-channel phonetically faithful augmentation, `Stage2BgSoftmaxFocalLoss` + Confusable Phoneme CTC, and full-logit ensemble distillation (`T = 1.5`) into the `281K` Stage-2A screener + `510K` Stage-2B verifier.
- **Stage 3:** 3-layer pretrained multilingual `Whisper-tiny` encoder (`d=384`, 10-zone fine phoneme-order pyramid, `6.44M` W8A8 SDOT params) triple-distilled from a fine-tuned `Whisper-small` phonetic teacher over `521+ hours` of mined conversational English, Hindi, Hinglish, and Indian-English speech.

Local quick smoke train & `.jaiw` export:
```bash
PYTHONPATH=. .venv/bin/python -m jaiwake.train.train \
  --smoke-synthetic \
  --s1-fp32-epochs 2 --s1-qat-epochs 1 \
  --s2-fp32-epochs 2 --s2-qat-epochs 1 \
  --out-jaiw artifacts/smoke_v1.jaiw
```

Evaluate DET curves (FRR vs. FA/hr) directly through the compiled native engine:
```bash
PYTHONPATH=. .venv/bin/python -m jaiwake.train.eval_det \
  --model models/jaiwake_v1.jaiw \
  --positives datasets/real_val_positives.jsonl \
  --negatives datasets/real_val_neg_10h.wav
```

---

## License & Data Attribution

- **Source Code (`engine/`, `jaiwake/`, `configs/`, `tests/`):** Licensed under the [MIT License](LICENSE). The native C++20 inference engine links only `libc` and `libm`, and all core Python runtime/training dependencies (`numpy`, `scipy`, `torch`, `torchaudio`, `pyyaml`, `soundfile`, `pyarrow`, `tqdm`, `modal`) are MIT/BSD/Apache-2.0.
- **Pretrained Model Weights (`models/jaiwake_v1.jaiw`):** Licensed strictly for **personal, academic, and non-commercial research use** under **CC-BY-NC-4.0** (see [MODEL_LICENSE.md](MODEL_LICENSE.md)) — **not cleared for commercial use**, because training/evaluation incorporated non-commercial, academic, share-alike, and mixed-provenance upstream datasets/voices.
- **Upstream Weights & Data Lineage:**
  - **OpenAI Whisper** (`openai/whisper-tiny`, `openai/whisper-small` pretrained encoder/teacher): MIT License.
  - **LibriSpeech** (`dev-clean`, `train-clean-100`, `train-other-500`): CC-BY-4.0 (Panayotov et al., OpenSLR SLR12).
  - **AMI Meeting Corpus** (`edinburghcstr/ami`): CC-BY-4.0.
  - **Google FLEURS Hindi** (`hi_in`): CC-BY-4.0.
  - **NPTEL Indian-English** (`NPTEL2020-Indian-English-Speech-Dataset`): CC-BY-4.0.
  - **MUSAN** (OpenSLR SLR17): CC-BY-4.0.
  - **OpenSLR-28 (`rirs_noises`)**: Apache-2.0 (Ko et al., OpenSLR SLR28).
  - **Noisy Hinglish ASR** (`addyo07/noisy-hinglish-asr`): Apache-2.0.
  - **Kokoro-82M**, **Indic Parler-TTS** (`ai4bharat/indic-parler-tts`), **Parler-TTS-Mini v1.1**: Apache-2.0.
  - **People's Speech** (`MLCommons/peoples_speech`): CC-BY-4.0 / CC-BY-SA-4.0.
  - **MUCS Hinglish** (`OpenSLR SLR104` / `MUCS-Hinglish`): CC-BY-SA-4.0 / CC-BY-4.0.
  - **ESC-50** (folds 1–4 train, fold 5 held-out eval): **CC-BY-NC-3.0** (non-commercial; Karol J. Piczak).
  - **Gram Vaani Hindi**: Academic / non-commercial research terms (commercial use requires prior written permission from Gram Vaani).
  - **IndicTTS-Hindi** (`SPRINGLab/IndicTTS-Hindi`): IIT Madras Speech Technology Consortium Indic TTS terms.
  - **Piper VITS** & **eSpeak-NG**: Individual Piper voice checkpoints carry their own upstream `MODEL_CARD` licenses/provenance (some voices carry non-commercial restrictions). The optional offline `piper-tts` v1.3+ / `espeak-ng` synthesis tool is GPL-3.0 and is never linked or shipped with `jaiwake`.
- **Trademarks:** `Alexa`, `Siri`, and `Snoopy` are trademarks of their respective owners. This is an independent non-commercial project.
