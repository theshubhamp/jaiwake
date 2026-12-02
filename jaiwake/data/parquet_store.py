"""Fast, multi-worker-safe local Parquet dataset reader for jaiwake training & evaluation.

Reads Hugging Face native Parquet shards (`datasets/hf_parquet/` or any local clone of
`theshubhamp/jaiwake`) without unpacking 160k+ loose WAV files to disk.
"""

from __future__ import annotations

from bisect import bisect_right
from collections import OrderedDict
import os
from pathlib import Path
from typing import List, Optional, Sequence, Tuple
import numpy as np

from jaiwake.data.align import text_to_phoneme_ids
from jaiwake.data.dataset import UtteranceRecord, read_wav_bytes_pcm16


def _require_pyarrow():
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise ImportError(
            "pyarrow is required to read Parquet datasets. Install with: uv pip install pyarrow"
        ) from exc
    return pq


def _resolve_split_files(parquet_root: Path | str, subdir: str, split: str) -> List[Path]:
    root = Path(parquet_root)
    if root.is_file() and root.suffix == ".parquet":
        return [root]
    candidates = [
        sorted((root / subdir).glob(f"{split}-*.parquet")),
        sorted(root.glob(f"{split}-*.parquet")),
    ]
    for files in candidates:
        if files:
            return files
    raise FileNotFoundError(
        f"No Parquet shards found for split={split!r} under {root} (checked {subdir}/{split}-*.parquet and {split}-*.parquet)"
    )


class ParquetAudioStore:
    """Random-access audio reader across sharded HF Parquet files with per-worker row-group LRU cache.

    Fork/spawn safe for PyTorch DataLoader (`num_workers > 0`): each worker lazily opens
    its own PyArrow file handles and maintains a bounded row-group byte cache.
    """

    def __init__(
        self,
        parquet_files: Sequence[Path | str],
        max_cached_row_groups: int = 16,
    ) -> None:
        pq = _require_pyarrow()
        self.files: List[str] = [str(Path(p)) for p in parquet_files]
        self.max_cached_row_groups = max(1, int(max_cached_row_groups))

        # Index every (file_idx, row_group_idx) by cumulative global row offset (footer metadata only!)
        self._rg_starts: List[int] = []
        self._rg_meta: List[Tuple[int, int]] = []  # (file_idx, rg_idx)
        total = 0
        for f_idx, fpath in enumerate(self.files):
            pf = pq.ParquetFile(fpath)
            for rg_idx in range(pf.num_row_groups):
                self._rg_starts.append(total)
                self._rg_meta.append((f_idx, rg_idx))
                total += pf.metadata.row_group(rg_idx).num_rows
        self._total_rows = total

        # Per-process lazy state (reset cleanly if forked into DataLoader workers)
        self._pid: int = -1
        self._pf_handles: dict[int, object] = {}
        self._rg_cache: OrderedDict[Tuple[int, int], List[bytes]] = OrderedDict()

    def __len__(self) -> int:
        return self._total_rows

    def __getstate__(self):
        # Never pickle open file handles or cached audio bytes across worker spawns
        return {
            "files": self.files,
            "max_cached_row_groups": self.max_cached_row_groups,
            "_rg_starts": self._rg_starts,
            "_rg_meta": self._rg_meta,
            "_total_rows": self._total_rows,
        }

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._pid = -1
        self._pf_handles = {}
        self._rg_cache = OrderedDict()

    def _ensure_process_state(self) -> None:
        pid = os.getpid()
        if self._pid != pid:
            self._pid = pid
            self._pf_handles = {}
            self._rg_cache = OrderedDict()

    def _get_row_group_bytes(self, file_idx: int, rg_idx: int) -> List[bytes]:
        self._ensure_process_state()
        key = (file_idx, rg_idx)
        cached = self._rg_cache.get(key)
        if cached is not None:
            self._rg_cache.move_to_end(key)
            return cached

        pq = _require_pyarrow()
        pf = self._pf_handles.get(file_idx)
        if pf is None:
            pf = pq.ParquetFile(self.files[file_idx])
            self._pf_handles[file_idx] = pf

        tbl = pf.read_row_group(rg_idx, columns=["audio"])
        audio_col = tbl.column("audio").combine_chunks()
        bytes_arr = audio_col.field("bytes")
        blobs: List[bytes] = bytes_arr.to_pylist()

        self._rg_cache[key] = blobs
        if len(self._rg_cache) > self.max_cached_row_groups:
            self._rg_cache.popitem(last=False)
        return blobs

    def read_bytes(self, row_idx: int) -> bytes:
        if row_idx < 0 or row_idx >= self._total_rows:
            raise IndexError(f"Parquet row_idx {row_idx} out of range [0, {self._total_rows})")
        pos = bisect_right(self._rg_starts, row_idx) - 1
        f_idx, rg_idx = self._rg_meta[pos]
        local_idx = row_idx - self._rg_starts[pos]
        return self._get_row_group_bytes(f_idx, rg_idx)[local_idx]

    def read_pcm16(self, row_idx: int) -> np.ndarray:
        return read_wav_bytes_pcm16(self.read_bytes(row_idx))


def load_parquet_files_utterances(
    parquet_files: Sequence[Path | str],
    max_cached_row_groups: int = 16,
    include_neg_phonemes: bool = False,
) -> Tuple[List[UtteranceRecord], ParquetAudioStore]:
    """Load utterance metadata records + lazy ParquetAudioStore from an explicit list of Parquet shards."""
    pq = _require_pyarrow()
    files = [Path(p) for p in parquet_files]
    if not files:
        raise FileNotFoundError("No Parquet files provided to load_parquet_files_utterances")
    store = ParquetAudioStore(files, max_cached_row_groups=max_cached_row_groups)

    records: List[UtteranceRecord] = []
    global_row = 0
    for fpath in files:
        pf = pq.ParquetFile(fpath)
        avail = set(pf.schema_arrow.names)
        cols = [
            c
            for c in ("rel_path", "keyword_id", "end_ms", "weight", "phoneme_ids", "text")
            if c in avail
        ]
        tbl = pf.read(columns=cols)
        n = tbl.num_rows
        rel_paths = tbl.column("rel_path").to_pylist() if "rel_path" in avail else [""] * n
        kw_ids = tbl.column("keyword_id").to_pylist() if "keyword_id" in avail else [-1] * n
        end_ms_col = tbl.column("end_ms").to_pylist() if "end_ms" in avail else [-1.0] * n
        weights = tbl.column("weight").to_pylist() if "weight" in avail else [1.0] * n
        texts = tbl.column("text").to_pylist() if "text" in avail else [""] * n
        ph_col = tbl.column("phoneme_ids").to_pylist() if "phoneme_ids" in avail else None

        for i in range(n):
            txt = str(texts[i] or "")
            kw_id = int(kw_ids[i])
            if ph_col is not None and ph_col[i]:
                ph_ids = tuple(int(x) for x in ph_col[i])
            elif kw_id >= 0 and txt:
                ph_ids = tuple(text_to_phoneme_ids(txt))
            elif include_neg_phonemes and kw_id < 0 and txt and len(txt) <= 32 and txt.isascii():
                ph_ids = tuple(text_to_phoneme_ids(txt))
            else:
                ph_ids = ()
            records.append(
                UtteranceRecord(
                    audio_path=str(rel_paths[i] or ""),
                    keyword_id=kw_id,
                    end_ms=float(end_ms_col[i]),
                    weight=float(weights[i]),
                    phoneme_ids=ph_ids,
                    text=txt,
                    parquet_row=global_row,
                )
            )
            global_row += 1

    assert global_row == len(store)
    return records, store


def load_parquet_utterances(
    parquet_root: Path | str,
    split: str = "train",
    max_cached_row_groups: int = 16,
    include_neg_phonemes: bool = False,
) -> Tuple[List[UtteranceRecord], ParquetAudioStore]:
    """Load utterance metadata records + lazy ParquetAudioStore for a split (`train`, `validation`, etc.).

    Reads only lightweight metadata columns upfront (never loads audio bytes into RAM).
    """
    files = _resolve_split_files(parquet_root, subdir="data", split=split)
    return load_parquet_files_utterances(
        files,
        max_cached_row_groups=max_cached_row_groups,
        include_neg_phonemes=include_neg_phonemes,
    )


def preload_parquet_audio_pool(
    parquet_root: Path | str,
    split: str = "noises",
    max_items: int = 2000,
    max_samples_per_item: int = 48000,
    split_hint: Optional[str] = "train",
    seed: int = 1337,
) -> List[np.ndarray]:
    """Preload a deterministic subset of RIRs or room noises straight from Parquet into RAM."""
    pq = _require_pyarrow()
    files = _resolve_split_files(parquet_root, subdir="augmentation", split=split)
    store = ParquetAudioStore(files, max_cached_row_groups=4)

    eligible_rows: List[int] = []
    global_row = 0
    for fpath in files:
        pf = pq.ParquetFile(fpath)
        avail = set(pf.schema_arrow.names)
        if split_hint is not None and "split_hint" in avail:
            hints = pf.read(columns=["split_hint"]).column("split_hint").to_pylist()
            for h in hints:
                if str(h) == split_hint:
                    eligible_rows.append(global_row)
                global_row += 1
        else:
            n = pf.metadata.num_rows
            eligible_rows.extend(range(global_row, global_row + n))
            global_row += n

    if not eligible_rows:
        return []

    rng = np.random.default_rng(seed)
    if len(eligible_rows) > max_items:
        idxs = rng.choice(len(eligible_rows), size=max_items, replace=False)
        selected = [eligible_rows[int(i)] for i in sorted(idxs)]
    else:
        selected = eligible_rows

    pool: List[np.ndarray] = []
    for row_idx in selected:
        try:
            arr = store.read_pcm16(row_idx).astype(np.float32) / 32768.0
            if len(arr) > max_samples_per_item:
                arr = arr[:max_samples_per_item].copy()
            if len(arr) >= 64:
                pool.append(arr)
        except Exception:
            continue
    return pool
