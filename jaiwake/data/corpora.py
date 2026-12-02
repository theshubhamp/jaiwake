"""Reproducible corpus loaders for real speech negatives, MUSAN noise, and OpenSLR-28 RIRs.

Uses local /tmp SSD staging for archive downloads/extraction + OpenSLR mirror fallback
(openslr.elda.org / us.openslr.org / www.openslr.org) and live MB/s progress logging.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import shutil
import tarfile
import time
import urllib.request
import zipfile
from typing import Dict, Iterable, List, Optional, Tuple
import numpy as np

from jaiwake.data.align import text_to_phoneme_ids
from jaiwake.data.tts_engines import resample_to_16k_pcm16, write_wav_pcm16


# Never label real speech containing any target wake word as a negative!
_FORBIDDEN_KW_RE = re.compile(
    r"\b(jai|jye|jay|jaye|snoopy|snoopee|alexa|siri)\b", flags=re.IGNORECASE
)

OPENSLR_MIRRORS: Tuple[str, ...] = (
    "https://us.openslr.org/resources",
    "https://openslr.magicdatatech.com/resources",
    "https://www.openslr.org/resources",
    "https://openslr.elda.org/resources",
)

OPENSLR_REL_PATHS: Dict[str, str] = {
    "librispeech_dev_clean": "12/dev-clean.tar.gz",
    "librispeech_train_clean_100": "12/train-clean-100.tar.gz",
    "librispeech_train_other_500": "12/train-other-500.tar.gz",
    "musan": "17/musan.tar.gz",
    "rirs_noises": "28/rirs_noises.zip",
}


def transcript_contains_forbidden_keyword(text: str) -> bool:
    """Return True if transcript mentions any target wake word (must exclude from negatives)."""
    return bool(_FORBIDDEN_KW_RE.search(text or ""))


def _download_with_mirrors(rel_path: str, dst: Path) -> Path:
    """Download an OpenSLR archive to local SSD with mirror fallback & live MB/s logging."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 0:
        return dst

    last_err: Optional[Exception] = None
    for m_idx, base in enumerate(OPENSLR_MIRRORS):
        url = f"{base}/{rel_path}"
        tmp = dst.with_suffix(dst.suffix + ".part")
        has_fallback = m_idx < len(OPENSLR_MIRRORS) - 1
        print(f"[download] Trying {url} ...", flush=True)
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "jaiwake/0.1"})
            with urllib.request.urlopen(req, timeout=25) as resp, open(tmp, "wb") as fout:
                total = int(resp.headers.get("Content-Length", "0") or 0)
                downloaded = 0
                t0 = time.monotonic()
                checked_speed = False
                next_log = 200 * 1024 * 1024  # log every 200 MB
                while True:
                    chunk = resp.read(2 * 1024 * 1024)
                    if not chunk:
                        break
                    fout.write(chunk)
                    downloaded += len(chunk)
                    if has_fallback and not checked_speed and downloaded >= 24 * 1024 * 1024:
                        checked_speed = True
                        dt_probe = max(time.monotonic() - t0, 1e-3)
                        mb_s = (downloaded / (1024 * 1024)) / dt_probe
                        if mb_s < 4.0:
                            raise RuntimeError(
                                f"Mirror too slow ({mb_s:.1f} MB/s < 4.0 MB/s), trying next mirror"
                            )
                    if downloaded >= next_log:
                        dt = max(time.monotonic() - t0, 1e-3)
                        mb = downloaded / (1024 * 1024)
                        tot_mb = total / (1024 * 1024) if total else 0.0
                        speed = mb / dt
                        print(
                            f"[download] {dst.name}: {mb:.0f}/{tot_mb:.0f} MB ({speed:.1f} MB/s)",
                            flush=True,
                        )
                        next_log += 200 * 1024 * 1024
            dt = max(time.monotonic() - t0, 1e-3)
            print(
                f"[download] Completed {dst.name}: {downloaded / (1024*1024):.1f} MB "
                f"in {dt:.1f}s ({downloaded / (1024*1024) / dt:.1f} MB/s)",
                flush=True,
            )
            tmp.replace(dst)
            return dst
        except Exception as exc:
            last_err = exc
            print(f"[download] Mirror failed ({url}): {exc}", flush=True)
            if tmp.exists():
                tmp.unlink(missing_ok=True)
    raise RuntimeError(f"All OpenSLR mirrors failed for {rel_path}: {last_err}")


def _extract_archive(archive: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[extract] Extracting {archive.name} -> {out_dir} ...", flush=True)
    if archive.suffix == ".zip":
        with zipfile.ZipFile(archive, "r") as zf:
            zf.extractall(out_dir)
    else:
        with tarfile.open(archive, "r:*") as tf:
            tf.extractall(out_dir)


def prepare_librispeech(
    root_dir: Path | str,
    subsets: Tuple[str, ...] = ("librispeech_dev_clean", "librispeech_train_clean_100"),
    max_clips_per_subset: Optional[int] = None,
    num_workers: int = 8,
    staging_dir: Path | str = "/tmp/jaiwake_staging",
) -> Path:
    """Download LibriSpeech to local SSD, scrub wake words, convert to 16 kHz WAVs in parallel."""
    import soundfile as sf

    root = Path(root_dir)
    stage = Path(staging_dir)
    wav_root = root / "librispeech_wav16"
    manifest_path = root / "manifests" / "librispeech_negatives.jsonl"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    tasks: List[Tuple[Path, Path, str, str, str]] = []
    for key in subsets:
        rel = OPENSLR_REL_PATHS[key]
        subset_dir_name = key.replace("librispeech_", "").replace("_", "-")
        # Reuse existing extracted dir on volume or stage locally on fast SSD
        vol_subset_dir = root / "raw" / "LibriSpeech" / subset_dir_name
        stage_subset_dir = stage / "LibriSpeech" / subset_dir_name
        if vol_subset_dir.exists():
            subset_dir = vol_subset_dir
        else:
            if not stage_subset_dir.exists():
                archive = _download_with_mirrors(rel, stage / "archives" / Path(rel).name)
                _extract_archive(archive, stage)
                archive.unlink(missing_ok=True)
            subset_dir = stage_subset_dir

        count = 0
        for trans_file in sorted(subset_dir.rglob("*.trans.txt")):
            with open(trans_file, "r", encoding="utf-8") as f:
                for line in f:
                    if max_clips_per_subset is not None and count >= max_clips_per_subset:
                        break
                    parts = line.strip().split(maxsplit=1)
                    if len(parts) != 2:
                        continue
                    utt_id, transcript = parts
                    if transcript_contains_forbidden_keyword(transcript):
                        continue

                    flac_path = trans_file.parent / f"{utt_id}.flac"
                    if not flac_path.exists():
                        continue

                    speaker_id = utt_id.split("-")[0]
                    wav_path = wav_root / subset_dir_name / speaker_id / f"{utt_id}.wav"
                    tasks.append((flac_path, wav_path, speaker_id, key, transcript))
                    count += 1
        print(f"[librispeech] Indexed {count} scrubbed utterances from {subset_dir_name}", flush=True)

    def _convert_one(item: Tuple[Path, Path, str, str, str]) -> dict:
        flac_path, wav_path, speaker_id, key, transcript = item
        if not wav_path.exists():
            audio, sr = sf.read(str(flac_path), dtype="float32")
            pcm16 = resample_to_16k_pcm16(audio, sr)
            write_wav_pcm16(wav_path, pcm16)
        return {
            "audio_path": str(wav_path),
            "keyword_id": -1,
            "end_ms": -1.0,
            "weight": 1.0,
            "speaker_id": f"ls_{speaker_id}",
            "source": key,
            "text": transcript,
            "phoneme_ids": text_to_phoneme_ids(transcript)[:48],
        }

    with ThreadPoolExecutor(max_workers=num_workers) as pool:
        rows = list(pool.map(_convert_one, tasks))

    with open(manifest_path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"[librispeech] Wrote {len(rows)} entries -> {manifest_path}", flush=True)
    return manifest_path


def prepare_rirs(
    root_dir: Path | str,
    staging_dir: Path | str = "/tmp/jaiwake_staging",
) -> Tuple[Path, Path]:
    """Download OpenSLR-28 RIRs & point-source noises via local SSD -> (rir_manifest, slr28_noise_manifest)."""
    root = Path(root_dir)
    stage = Path(staging_dir)
    manifests = root / "manifests"
    manifests.mkdir(parents=True, exist_ok=True)
    dst_rirs = root / "rirs_noises"

    if not dst_rirs.exists():
        rel = OPENSLR_REL_PATHS["rirs_noises"]
        archive = _download_with_mirrors(rel, stage / "archives" / "rirs_noises.zip")
        _extract_archive(archive, stage)
        archive.unlink(missing_ok=True)
        shutil.copytree(stage / "RIRS_NOISES", dst_rirs, dirs_exist_ok=True)

    rir_paths: List[str] = []
    for sub in (dst_rirs / "real_rirs_isotropic_noises", dst_rirs / "simulated_rirs"):
        if sub.exists():
            for p in sorted(sub.rglob("*.wav")):
                if "noise" not in p.name.lower():
                    rir_paths.append(str(p))

    noise_paths: List[str] = []
    ps_dir = dst_rirs / "pointsource_noises"
    if ps_dir.exists():
        noise_paths.extend(str(p) for p in sorted(ps_dir.rglob("*.wav")))

    rir_manifest = manifests / "rir_paths.jsonl"
    slr_noise_manifest = manifests / "slr28_noise_paths.jsonl"
    with open(rir_manifest, "w", encoding="utf-8") as f:
        for p in rir_paths:
            f.write(json.dumps({"audio_path": p}) + "\n")
    with open(slr_noise_manifest, "w", encoding="utf-8") as f:
        for p in noise_paths:
            f.write(json.dumps({"audio_path": p}) + "\n")

    print(f"[rirs] Indexed {len(rir_paths)} RIRs and {len(noise_paths)} point-source noises", flush=True)
    return rir_manifest, slr_noise_manifest


def prepare_musan(
    root_dir: Path | str,
    staging_dir: Path | str = "/tmp/jaiwake_staging",
) -> Tuple[Path, Path]:
    """Download MUSAN noise/music/speech via local SSD -> (musan_noise_manifest, musan_speech_manifest)."""
    root = Path(root_dir)
    stage = Path(staging_dir)
    manifests = root / "manifests"
    manifests.mkdir(parents=True, exist_ok=True)
    dst_musan = root / "musan"

    if not dst_musan.exists():
        rel = OPENSLR_REL_PATHS["musan"]
        archive = _download_with_mirrors(rel, stage / "archives" / "musan.tar.gz")
        _extract_archive(archive, stage)
        archive.unlink(missing_ok=True)
        shutil.copytree(stage / "musan", dst_musan, dirs_exist_ok=True)

    noise_paths: List[str] = []
    for sub in (dst_musan / "noise", dst_musan / "music"):
        if sub.exists():
            noise_paths.extend(str(p) for p in sorted(sub.rglob("*.wav")))

    musan_speech_rows: List[dict] = []
    speech_dir = dst_musan / "speech"
    if speech_dir.exists():
        for p in sorted(speech_dir.rglob("*.wav")):
            musan_speech_rows.append(
                {
                    "audio_path": str(p),
                    "keyword_id": -1,
                    "end_ms": -1.0,
                    "weight": 1.0,
                    "speaker_id": f"musan_{p.stem}",
                    "source": "musan_speech",
                }
            )

    noise_manifest = manifests / "musan_noise_paths.jsonl"
    speech_manifest = manifests / "musan_speech_negatives.jsonl"
    with open(noise_manifest, "w", encoding="utf-8") as f:
        for p in noise_paths:
            f.write(json.dumps({"audio_path": p}) + "\n")
    with open(speech_manifest, "w", encoding="utf-8") as f:
        for r in musan_speech_rows:
            f.write(json.dumps(r) + "\n")

    print(
        f"[musan] Indexed {len(noise_paths)} noise/music files and {len(musan_speech_rows)} speech files",
        flush=True,
    )
    return noise_manifest, speech_manifest


def merge_noise_manifests(root_dir: Path | str) -> Path:
    """Merge MUSAN + OpenSLR-28 noise path manifests into a unified noise_paths.jsonl."""
    manifests = Path(root_dir) / "manifests"
    out = manifests / "noise_paths.jsonl"
    seen = set()
    rows: List[str] = []
    for name in ("musan_noise_paths.jsonl", "slr28_noise_paths.jsonl"):
        p = manifests / name
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            ap = json.loads(line)["audio_path"]
            if ap not in seen:
                seen.add(ap)
                rows.append(json.dumps({"audio_path": ap}))
    out.write_text("\n".join(rows) + ("\n" if rows else ""), encoding="utf-8")
    return out


def prepare_musan_and_rirs(root_dir: Path | str) -> Tuple[Path, Path, Path]:
    """Convenience combined wrapper returning (noise_manifest, rir_manifest, musan_speech_manifest)."""
    rir_m, _ = prepare_rirs(root_dir)
    _, speech_m = prepare_musan(root_dir)
    noise_m = merge_noise_manifests(root_dir)
    return noise_m, rir_m, speech_m


def prepare_hf_common_voice_negatives(
    root_dir: Path | str,
    dataset_name: str = "mozilla-foundation/common_voice_17_0",
    config_name: str = "en",
    split: str = "train",
    max_hours: float = 25.0,
    hf_token: Optional[str] = None,
) -> Path:
    """Stream real multi-accent conversational negatives (e.g., Common Voice) with keyword scrubbing."""
    from datasets import load_dataset

    root = Path(root_dir)
    wav_dir = root / "common_voice_wav16"
    manifest_path = root / "manifests" / "common_voice_negatives.jsonl"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    ds = load_dataset(dataset_name, config_name, split=split, streaming=True, token=hf_token)
    target_secs = max_hours * 3600.0
    total_secs = 0.0
    rows: List[dict] = []

    for idx, ex in enumerate(ds):
        if total_secs >= target_secs:
            break
        text = str(ex.get("sentence") or ex.get("text") or "")
        if transcript_contains_forbidden_keyword(text):
            continue
        audio_info = ex["audio"]
        pcm16 = resample_to_16k_pcm16(audio_info["array"], int(audio_info["sampling_rate"]))
        dur_s = len(pcm16) / 16000.0
        if dur_s < 0.8 or dur_s > 15.0:
            continue

        client_id = str(ex.get("client_id", f"cv_{idx}"))[:16]
        wav_path = wav_dir / f"cv_{idx:07d}.wav"
        write_wav_pcm16(wav_path, pcm16)
        rows.append(
            {
                "audio_path": str(wav_path),
                "keyword_id": -1,
                "end_ms": -1.0,
                "weight": 1.2,
                "speaker_id": f"cv_{client_id}",
                "source": dataset_name,
                "accent": str(ex.get("accent", "")),
                "text": text,
                "phoneme_ids": text_to_phoneme_ids(text)[:48],
            }
        )
        total_secs += dur_s

    with open(manifest_path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return manifest_path


def load_path_list(manifest_path: Path | str | None) -> List[str]:
    """Read a JSONL manifest of {'audio_path': ...} into a list of paths."""
    if not manifest_path:
        return []
    p = Path(manifest_path)
    if not p.exists():
        return []
    paths: List[str] = []
    with open(p, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                paths.append(str(json.loads(line)["audio_path"]))
    return paths


def _deterministic_val_bucket(group_key: str, val_fraction: float, seed: int) -> bool:
    digest = hashlib.sha256(f"{seed}:{group_key}".encode("utf-8")).digest()
    val = int.from_bytes(digest[:8], "little") / float(1 << 64)
    return val < val_fraction


def build_speaker_disjoint_splits(
    input_manifests: Iterable[Path | str],
    out_train: Path | str,
    out_val: Path | str,
    val_fraction: float = 0.10,
    seed: int = 1337,
) -> Tuple[int, int]:
    """Merge multiple manifests into speaker/voice-disjoint train.jsonl and val.jsonl."""
    train_rows: List[dict] = []
    val_rows: List[dict] = []

    for mp in input_manifests:
        p = Path(mp)
        if not p.exists():
            continue
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                group = str(
                    row.get("speaker_id")
                    or row.get("voice_id")
                    or Path(row["audio_path"]).parent.name
                )
                is_mined = str(row.get("source", "")).startswith("hard_neg")
                if (not is_mined) and _deterministic_val_bucket(group, val_fraction, seed):
                    val_rows.append(row)
                else:
                    train_rows.append(row)

    out_train_p = Path(out_train)
    out_val_p = Path(out_val)
    out_train_p.parent.mkdir(parents=True, exist_ok=True)
    out_val_p.parent.mkdir(parents=True, exist_ok=True)

    with open(out_train_p, "w", encoding="utf-8") as f:
        for r in train_rows:
            f.write(json.dumps(r) + "\n")
    with open(out_val_p, "w", encoding="utf-8") as f:
        for r in val_rows:
            f.write(json.dumps(r) + "\n")

    return len(train_rows), len(val_rows)
