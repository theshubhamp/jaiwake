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
   • 512-pt Radix-2 FFT + 40-bin sparse Mel + Streaming PCEN (r=0.5 sqrtf) -> INT8
   │
   ├──► Stage 1: Always-On Causal Streaming TCN (engine/src/stage1.hpp)
   │      • Stride-2 causal stem (100 Hz -> 50 Hz) + 6 dilated DS-ResBlocks (d=1,2,4,8,4,2)
   │      • 1.71 s receptive field, O(1) ring-buffered compute per 20 ms tick
   │      • ~280K BN-folded INT8 params (fits inside a single Pi 5 Cortex-A76 512 KB L2 cache)
   │      • Training-only auxiliary Phoneme CTC head (discarded at .jaiw export)
   │
   └──► Stage 2: Triggered Bidirectional Micro-Verifier (engine/src/stage2.hpp)
          • Wakes only on Stage-1 peaks (anti-aliased coprime 3-frame 6-probe lag-aware schedule, dual-path confirm)
          • 1.50 s full-context bidirectional CNN + 3-Zone Temporal Pyramid Pool (left / body / suffix boundary)
          • Zero-overhead acoustic speech guard (219–3500 Hz RMS >= -44 dBFS, sustained voiced 219–1500 Hz modulation >= 8 dB peak / >= 5 dB over 160–220 ms, coincident active-frame voiced/HF tilt >= 9 dB, voiced spectral crest >= 3.1)
          • ~280K BN-folded INT8 params (~0.25 ms / probe on Pi 5)
```

### Measured Accuracy (`models/jaiwake_v1.jaiw`)

Default baked cascade thresholds: `stage1 = [0.24, 0.22, 0.22, 0.20]`, `stage2 = [0.40, 0.42, 0.46, 0.36]` for `[Jai, Snoopy, Alexa, Siri]`.

| Held-Out Benchmark | Recall | Confusable / Speech / Non-Speech Rejection | Latency / Notes |
| :--- | :--- | :--- | :--- |
| **Clean LibriSpeech DET** (`600` clips) | `Jai 96.8%` (`0.40`), `Snoopy 99.1%` (`0.42`), `Alexa 96.9%` (`0.46`), `Siri 89.3%` (`0.36`) | **`0.00 FA/hr`** (`Snoopy`, `Alexa`); `0.59 FA/hr` (`1` clip each: `Jai`, `Siri`) | Noisy `other-500`: `0.50–2.51 FA/hr` (`Snoopy 0.50`) |
| **160-Clip Pi 5 Benchmark** (`8` voices) | **`100/120`** (`Jai 38`, `Snoopy 23/24`, `Alexa 22/24`, `Siri 17`, 10 dB noise **`33/40`**) | **`6/32`** confusables (`Snoopy 0/8`, `Siri 0/8`), **`0/32`** speech | **`61 ms`** median latency |
| **8 Held-Out Indic Parler-TTS Speakers** (4M/4F) | **`96.2%`** (`100/104`, M `94.2%` / F **`98.1%`**, Prefix **`32/32`**, 10 dB noise **`83.3%`**) | **`80.4%`** (`90/112`) confusables, `15/16` speech | `Snoopy 24/24`, `Siri 24/24`, `Hey Siri 8/8` |
| **16 Unseen Regional Indian Neural Voices** (8M/8F) | **`85.6%`** (`178/208`, M **`88.5%`** / F `82.7%`, Prefix `85.9%`, 10 dB noise **`84.7%`**) | **`78.1%`** (`175/224`) confusables, **`32/32`** speech | `Hey Siri`: **`14/16`** |
| **6 Unseen Regional macOS Indian Voices** | **`83.3%`** (`65/78`, Female **`80.0%`**, `Snoopy 18/18`) | **`81.0%`** (`68/84`) confusables, `11/12` speech | `kn/te/bn/ta/hi/en-IN`, `Hey Siri 4/6` |
| **10.4 hrs OpenSLR-28 Real Room Noises** (`1×`, `0.1×`, `0.01×`) | — | **`0.77 FA/hr`** (`8` total FAs: `[6, 0, 0, 2]`; **`0.00 FA/hr`** for `Snoopy`, `Alexa`, & quiet room hiss) | Held-out 252 clips: **`2`** FAs (`Snoopy 0`, `Alexa 0`, `Siri 0`) |
| **ESC-50 Fold 5 Household & Door Stress Test** (`400` clips × `1×, 0.25×`) | — | **`3`** FAs (`[2, 0, 0, 1]`; **`0`** FAs on `Snoopy`, `Alexa`, door knocks/creaks, claps, typing, footsteps, coughing, water) | Stage-1 environmental wakes cut **`-70%`** (`412 -> 125`) |

### Measured Native Speed (`ARMv8.2-SDOT`, single core)

| Component | Measured (Apple Silicon ARMv8.2-SDOT) | Expected Pi 5 (Cortex-A76 @ 2.4 GHz) |
| :--- | :--- | :--- |
| **DSP + Stage 1 (always-on)** | **1,550× realtime** (`0.064%` of 1 core) | **~450–600× realtime** (`<0.25%` of 1 core) |
| **Stage 1 neural only** | **5.8 µs / 20 ms tick** (`3,447×` realtime) | **~15–20 µs / 20 ms tick** (`~1,000×` realtime) |
| **Stage 2 verifier (one-shot)** | **0.089 ms / trigger** | **~0.25 ms / trigger** |
| **Combined `.jaiw` binary size** | **588.6 KB** (64-byte aligned, CRC32) | **588.6 KB** |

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
│   │   ├── format.hpp          # 64-byte-aligned .jaiw parser + IEEE CRC32 verification
│   │   ├── quant.hpp           # Bit-exact fixed-point INT32 -> INT8 requantization
│   │   ├── kernels.hpp         # 8-way unrolled vdotq_s32 GEMV + 16-ch NEON DWConv1D
│   │   ├── frontend.hpp        # Zero-malloc streaming 512-pt FFT + 40-bin PCEN
│   │   ├── stage1.hpp          # Ring-buffered causal Stage-1 streaming runner
│   │   ├── stage2.hpp          # Bidirectional 1.5 s Stage-2 verifier
│   │   ├── postproc.hpp        # Smoother, coprime 6-probe cascade gate, room-hiss guard, cooldowns
│   │   └── jaiwake.cpp         # Public C ABI implementation
│   ├── tests/                  # C++ kernel unit tests & native benchmark
│   └── CMakeLists.txt          # CMake build with -DJAIWAKE_PI5=ON support
├── jaiwake/
│   ├── config.py               # Typed config loader
│   ├── dsp.py                  # Reference streaming PCEN front-end
│   ├── models/                 # PyTorch Stage 1, Stage 2, QAT, and 0-LSB INT8 NumPy ref
│   ├── export/                 # BN folding, INT8 quant, .jaiw serializer, CRC-safe recalibrate
│   ├── bindings/native.py      # ctypes wrapper around libjaiwake
│   ├── data/                   # Multi-TTS, VTLP/SpecAugment/RIRs, Wav2Vec2 align, datasets
│   ├── train/                  # Multi-task FP32->QAT trainer, native hard-neg miner, DET eval
│   └── modal_app/pipeline.py   # End-to-end Modal GPU/CPU pipeline (corpora, synth, Indic Parler, train, eval)
├── models/
│   └── jaiwake_v1.jaiw         # Trained INT8 Pi 5 bundle (588.6 KB, 3-zone pyramid, CRC32)
├── tests/                      # Pytest suite (streaming parity, 0-LSB C++ parity, smoke train)
├── LICENSE                     # MIT License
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
make bench   # Exports v1 .jaiw and benchmarks 60 s of streaming audio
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
  --s1 0.24 0.22 0.22 0.20 --s2 0.40 0.42 0.46 0.36
```

### 4. Training (Mac MPS Smoke Test -> Modal Cloud GPU)
Local quick smoke train & `.jaiw` export:
```bash
PYTHONPATH=. .venv/bin/python -m jaiwake.train.train \
  --smoke-synthetic \
  --s1-fp32-epochs 2 --s1-qat-epochs 1 \
  --s2-fp32-epochs 2 --s2-qat-epochs 1 \
  --out-jaiw artifacts/smoke_v1.jaiw
```

Full cloud training pipeline on Modal (downloads LibriSpeech + OpenSLR-28 RIRs/noises, synthesizes multi-engine TTS + optional Pan-Indian Indic Parler-TTS regional speakers + neutral confusables, runs Wav2Vec2 forced alignment, trains Stage-1 + native C++20 speech & audible room-noise hard-negative mining + VTLP Stage-1-aligned 5-bucket Stage-2 QAT, and exports `models/jaiwake_v1.jaiw`):
```bash
uv sync --python 3.12 --extra dev --extra train
.venv/bin/modal setup

# Single-command end-to-end reproduction (resumable on Modal Volume "jaiwake-data"):
# Automatically includes ai4bharat/indic-parler-tts Indian speakers if HF_TOKEN or ~/.cache/huggingface/token is set
# (pass --no-include-indic-parler to skip).
.venv/bin/modal run jaiwake/modal_app/pipeline.py --stage all

# Or run individual stages:
.venv/bin/modal run jaiwake/modal_app/pipeline.py --stage corpora
.venv/bin/modal run jaiwake/modal_app/pipeline.py --stage synth --num-shards 6 --engines kokoro,piper,espeak,edge
.venv/bin/modal run jaiwake/modal_app/pipeline.py --stage align --num-shards 6
.venv/bin/modal run jaiwake/modal_app/pipeline.py --stage train
.venv/bin/modal run jaiwake/modal_app/pipeline.py --stage eval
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

- **Source Code (`engine/`, `jaiwake/`, `configs/`, `tests/`):** Licensed under the [MIT License](LICENSE). The native C++20 inference engine links only `libc` and `libm`, and all core Python runtime/training dependencies (`numpy`, `scipy`, `torch`, `torchaudio`, `pyyaml`, `soundfile`, `tqdm`, `modal`) are MIT/BSD/Apache-2.0 compatible.
- **Pre-trained Weights (`models/jaiwake_v1.jaiw`) & Training Data Lineage:**
  - **LibriSpeech** (`dev-clean`, `train-clean-100`, `train-other-500`): CC-BY-4.0 (Panayotov et al., OpenSLR SLR12).
  - **OpenSLR-28 (`rirs_noises`)**: Apache-2.0 (Ko et al., OpenSLR SLR28).
  - **Kokoro-82M** synthetic voices: Apache-2.0.
  - **Indic Parler-TTS** (`ai4bharat/indic-parler-tts`, optional Indian-accented training speakers enabled when `HF_TOKEN` is present): Apache-2.0.
  - **Piper VITS** synthetic voices: permissive voice checkpoints (MIT/CC-BY-4.0); note that the optional offline `piper-tts` v1.3+ (`espeak-ng`) synthesis tool itself is GPL-3.0 (not linked or shipped with `jaiwake`).
  - **Edge-TTS** (~6% of synthetic training clips): unofficial wrapper around Microsoft Edge's online TTS endpoint (non-commercial ToS). For strictly commercial redistribution of weights, run with `--engines kokoro,piper,espeak` (with or without Apache-2.0 Indic Parler-TTS) to keep the weight lineage Apache-2.0 / CC-BY-4.0 / MIT.

