"""Canonical 44-token phoneme vocabulary and Wav2Vec2 CTC forced aligner.

Locates exact start_ms / end_ms of target keywords inside both standalone clips
and carrier phrases ("Hey Jai, turn on the lights") and provides phoneme target
IDs for Stage-1 auxiliary CTC multi-task supervision.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np


# Exact 44-token vocabulary matching configs/model_v1.yaml (num_phonemes: 44)
# ID 0 = CTC blank; 1..39 = standard ARPAbet phonemes; 40..43 = keyword boundary tokens
PHONEME_VOCAB: Tuple[str, ...] = (
    "<blk>",
    "AA", "AE", "AH", "AO", "AW", "AY",
    "B", "CH", "D", "DH",
    "EH", "ER", "EY",
    "F", "G", "HH",
    "IH", "IY",
    "JH", "K", "L", "M", "N", "NG",
    "OW", "OY",
    "P", "R", "S", "SH", "T", "TH",
    "UH", "UW",
    "V", "W", "Y", "Z", "ZH",
    "<kw_jai>", "<kw_snoopy>", "<kw_alexa>", "<kw_siri>",
)
assert len(PHONEME_VOCAB) == 44

PHONEME_TO_ID: Dict[str, int] = {p: i for i, p in enumerate(PHONEME_VOCAB)}

# Exact phoneme sequences for our target wake words & common carrier words
KEYWORD_PHONEMES: Dict[str, Tuple[str, ...]] = {
    "jai": ("JH", "AY", "<kw_jai>"),
    "jye": ("JH", "AY", "<kw_jai>"),
    "jay": ("JH", "EY", "<kw_jai>"),
    "jaye": ("JH", "EY", "<kw_jai>"),
    "snoopy": ("S", "N", "UW", "P", "IY", "<kw_snoopy>"),
    "snoopee": ("S", "N", "UW", "P", "IY", "<kw_snoopy>"),
    "alexa": ("AH", "L", "EH", "K", "S", "AH", "<kw_alexa>"),
    "uh-lexa": ("AH", "L", "EH", "K", "S", "AH", "<kw_alexa>"),
    "siri": ("S", "IH", "R", "IY", "<kw_siri>"),
    "seeree": ("S", "IH", "R", "IY", "<kw_siri>"),
}

COMMON_WORD_PHONEMES: Dict[str, Tuple[str, ...]] = {
    "hey": ("HH", "EY"),
    "okay": ("OW", "K", "EY"),
    "hi": ("HH", "AY"),
    "turn": ("T", "ER", "N"),
    "on": ("AA", "N"),
    "the": ("DH", "AH"),
    "lights": ("L", "AY", "T", "S"),
    "what": ("W", "AH", "T"),
    "time": ("T", "AY", "M"),
    "is": ("IH", "Z"),
    "it": ("IH", "T"),
    "play": ("P", "L", "EY"),
    "some": ("S", "AH", "M"),
    "music": ("M", "Y", "UW", "Z", "IH", "K"),
    "set": ("S", "EH", "T"),
    "a": ("AH",),
    "timer": ("T", "AY", "M", "ER"),
    "for": ("F", "AO", "R"),
    "five": ("F", "AY", "V"),
    "minutes": ("M", "IH", "N", "AH", "T", "S"),
    "stop": ("S", "T", "AA", "P"),
    "can": ("K", "AE", "N"),
    "you": ("Y", "UW"),
    "help": ("HH", "EH", "L", "P"),
    "me": ("M", "IY"),
    "lets": ("L", "EH", "T", "S"),
    "go": ("G", "OW"),
    # Exact ARPAbet pronunciations for high-value confusable minimal pairs & suffixes
    "chai": ("CH", "AY"),
    "bhai": ("B", "AY"),
    "bye": ("B", "AY"),
    "buy": ("B", "AY"),
    "guy": ("G", "AY"),
    "sky": ("S", "K", "AY"),
    "pie": ("P", "AY"),
    "dry": ("D", "R", "AY"),
    "fly": ("F", "L", "AY"),
    "cry": ("K", "R", "AY"),
    "try": ("T", "R", "AY"),
    "high": ("HH", "AY"),
    "why": ("W", "AY"),
    "my": ("M", "AY"),
    "joy": ("JH", "OY"),
    "toy": ("T", "OY"),
    "boy": ("B", "OY"),
    "giant": ("JH", "AY", "AH", "N", "T"),
    "giants": ("JH", "AY", "AH", "N", "T", "S"),
    "jayden": ("JH", "EY", "D", "AH", "N"),
    "japan": ("JH", "AH", "P", "AE", "N"),
    "japanese": ("JH", "AE", "P", "AH", "N", "IY", "Z"),
    "jacket": ("JH", "AE", "K", "IH", "T"),
    "jail": ("JH", "EY", "L"),
    "jane": ("JH", "EY", "N"),
    "james": ("JH", "EY", "M", "Z"),
    "jade": ("JH", "EY", "D"),
    "jain": ("JH", "EY", "N"),
    "jaya": ("JH", "AY", "AH"),
    "jam": ("JH", "AE", "M"),
    "jar": ("JH", "AA", "R"),
    "jaw": ("JH", "AO"),
    "jazz": ("JH", "AE", "Z"),
    "jelly": ("JH", "EH", "L", "IY"),
    "jerry": ("JH", "EH", "R", "IY"),
    "jet": ("JH", "EH", "T"),
    "jewel": ("JH", "UW", "AH", "L"),
    "join": ("JH", "OY", "N"),
    "joint": ("JH", "OY", "N", "T"),
    "joke": ("JH", "OW", "K"),
    "jolly": ("JH", "AA", "L", "IY"),
    "judge": ("JH", "AH", "JH"),
    "juice": ("JH", "UW", "S"),
    "july": ("JH", "UH", "L", "AY"),
    "jump": ("JH", "AH", "M", "P"),
    "june": ("JH", "UW", "N"),
    "just": ("JH", "AH", "S", "T"),
    "snooping": ("S", "N", "UW", "P", "IH", "NG"),
    "snooper": ("S", "N", "UW", "P", "ER"),
    "snoop": ("S", "N", "UW", "P"),
    "around": ("ER", "AW", "N", "D"),
    "sleepy": ("S", "L", "IY", "P", "IY"),
    "soupy": ("S", "UW", "P", "IY"),
    "scoopy": ("S", "K", "UW", "P", "IY"),
    "scooby": ("S", "K", "UW", "B", "IY"),
    "spooky": ("S", "P", "UW", "K", "IY"),
    "snappy": ("S", "N", "AE", "P", "IY"),
    "scooping": ("S", "K", "UW", "P", "IH", "NG"),
    "snoring": ("S", "N", "AO", "R", "IH", "NG"),
    "sniffing": ("S", "N", "IH", "F", "IH", "NG"),
    "sneaky": ("S", "N", "IY", "K", "IY"),
    "smoothie": ("S", "M", "UW", "DH", "IY"),
    "loopy": ("L", "UW", "P", "IY"),
    "droopy": ("D", "R", "UW", "P", "IY"),
    "stooping": ("S", "T", "UW", "P", "IH", "NG"),
    "stupid": ("S", "T", "UW", "P", "IH", "D"),
    "groupie": ("G", "R", "UW", "P", "IY"),
    "dog": ("D", "AO", "G"),
    "puppy": ("P", "AH", "P", "IY"),
    "alex": ("AE", "L", "IH", "K", "S"),
    "alexis": ("AH", "L", "EH", "K", "S", "IH", "S"),
    "alexander": ("AE", "L", "IH", "G", "Z", "AE", "N", "D", "ER"),
    "alexandra": ("AE", "L", "IH", "G", "Z", "AE", "N", "D", "R", "AH"),
    "lecture": ("L", "EH", "K", "CH", "ER"),
    "electric": ("IH", "L", "EH", "K", "T", "R", "IH", "K"),
    "election": ("IH", "L", "EH", "K", "SH", "AH", "N"),
    "elect": ("IH", "L", "EH", "K", "T"),
    "elixir": ("IH", "L", "IH", "K", "S", "ER"),
    "elastic": ("IH", "L", "AE", "S", "T", "IH", "K"),
    "flexible": ("F", "L", "EH", "K", "S", "AH", "B", "AH", "L"),
    "reflex": ("R", "IY", "F", "L", "EH", "K", "S"),
    "complex": ("K", "AA", "M", "P", "L", "EH", "K", "S"),
    "collect": ("K", "AH", "L", "EH", "K", "T"),
    "select": ("S", "AH", "L", "EH", "K", "T"),
    "reflect": ("R", "AH", "F", "L", "EH", "K", "T"),
    "relax": ("R", "IH", "L", "AE", "K", "S"),
    "relaxing": ("R", "IH", "L", "AE", "K", "S", "IH", "NG"),
    "alicia": ("AH", "L", "IY", "SH", "AH"),
    "alyssa": ("AH", "L", "IH", "S", "AH"),
    "alice": ("AE", "L", "IH", "S"),
    "alec": ("AE", "L", "IH", "K"),
    "series": ("S", "IH", "R", "IY", "Z"),
    "serious": ("S", "IH", "R", "IY", "AH", "S"),
    "seriously": ("S", "IH", "R", "IY", "AH", "S", "L", "IY"),
    "cereal": ("S", "IH", "R", "IY", "AH", "L"),
    "syria": ("S", "IH", "R", "IY", "AH"),
    "syrian": ("S", "IH", "R", "IY", "AH", "N"),
    "city": ("S", "IH", "T", "IY"),
    "silly": ("S", "IH", "L", "IY"),
    "zero": ("Z", "IH", "R", "OW"),
    "sari": ("S", "AA", "R", "IY"),
    "sorry": ("S", "AA", "R", "IY"),
    "theory": ("TH", "IH", "R", "IY"),
    "fury": ("F", "Y", "UH", "R", "IY"),
    "cheery": ("CH", "IH", "R", "IY"),
    "weary": ("W", "IH", "R", "IY"),
    "eerie": ("IH", "R", "IY"),
    "query": ("K", "W", "IH", "R", "IY"),
    "clearly": ("K", "L", "IH", "R", "L", "IY"),
    "nearly": ("N", "IH", "R", "L", "IY"),
    "really": ("R", "IY", "L", "IY"),
    "merely": ("M", "IH", "R", "L", "IY"),
    "steering": ("S", "T", "IH", "R", "IH", "NG"),
    "sherry": ("SH", "EH", "R", "IY"),
    "cherry": ("CH", "EH", "R", "IY"),
    "terry": ("T", "EH", "R", "IY"),
    "perry": ("P", "EH", "R", "IY"),
    "mary": ("M", "EH", "R", "IY"),
    "barry": ("B", "EH", "R", "IY"),
    "carry": ("K", "AE", "R", "IY"),
    "fairy": ("F", "EH", "R", "IY"),
    "dairy": ("D", "EH", "R", "IY"),
    "berry": ("B", "EH", "R", "IY"),
    "merry": ("M", "EH", "R", "IY"),
    "jerry": ("JH", "EH", "R", "IY"),
    "gary": ("G", "EH", "R", "IY"),
    "larry": ("L", "EH", "R", "IY"),
    "harry": ("HH", "EH", "R", "IY"),
    "carrie": ("K", "EH", "R", "IY"),
    "scary": ("S", "K", "EH", "R", "IY"),
    "curry": ("K", "ER", "IY"),
    "hurry": ("HH", "ER", "IY"),
    "worry": ("W", "ER", "IY"),
    "cry": ("K", "R", "AY"),
    "dry": ("D", "R", "AY"),
    "fry": ("F", "R", "AY"),
    "try": ("T", "R", "AY"),
    "fly": ("F", "L", "AY"),
    "jar": ("JH", "AA", "R"),
    "jaw": ("JH", "AO"),
    "joy": ("JH", "OY"),
    "open": ("OW", "P", "AH", "N"),
    "door": ("D", "AO", "R"),
    "call": ("K", "AO", "L"),
    "mom": ("M", "AA", "M"),
    "check": ("CH", "EH", "K"),
    "weather": ("W", "EH", "DH", "ER"),
    "fan": ("F", "AE", "N"),
    "off": ("AO", "F"),
    "volume": ("V", "AA", "L", "Y", "UW", "M"),
    "up": ("AH", "P"),
    "switch": ("S", "W", "IH", "CH"),
    "alarm": ("AH", "L", "AA", "R", "M"),
}

# Lightweight deterministic letter-to-phoneme fallback for unseen English words
_CHAR_FALLBACK: Dict[str, str] = {
    "a": "AH", "b": "B", "c": "K", "d": "D", "e": "EH", "f": "F",
    "g": "G", "h": "HH", "i": "IH", "j": "JH", "k": "K", "l": "L",
    "m": "M", "n": "N", "o": "OW", "p": "P", "q": "K", "r": "R",
    "s": "S", "t": "T", "u": "AH", "v": "V", "w": "W", "x": "K",
    "y": "Y", "z": "Z",
}


def text_to_phoneme_ids(text: str) -> List[int]:
    """Convert an English utterance into canonical 44-token phoneme IDs for CTC supervision."""
    tokens = re.findall(r"[a-zA-Z]+(?:-[a-zA-Z]+)?", text.lower())
    ids: List[int] = []
    for tok in tokens:
        if tok in KEYWORD_PHONEMES:
            ids.extend(PHONEME_TO_ID[p] for p in KEYWORD_PHONEMES[tok])
        elif tok in COMMON_WORD_PHONEMES:
            ids.extend(PHONEME_TO_ID[p] for p in COMMON_WORD_PHONEMES[tok])
        else:
            prev = None
            for ch in tok:
                p = _CHAR_FALLBACK.get(ch)
                if p and p != prev:
                    ids.append(PHONEME_TO_ID[p])
                    prev = p
    return ids


@dataclass(frozen=True)
class AlignmentSpan:
    token: str
    start_ms: float
    end_ms: float
    confidence: float


def viterbi_ctc_align(
    log_probs: np.ndarray,
    token_ids: Sequence[int],
    blank_id: int = 0,
) -> Tuple[List[Tuple[int, int, float]], float]:
    """Pure-NumPy Viterbi CTC forced aligner.

    Args:
        log_probs: [T, V] log-probabilities from a CTC acoustic model (e.g. Wav2Vec2).
        token_ids: length-L target token sequence (no blanks).
        blank_id: CTC blank index.

    Returns:
        spans: list of (start_frame, end_frame_exclusive, mean_prob) for each of the L tokens.
        mean_log_prob: overall alignment confidence score.
    """
    t_len, _ = log_probs.shape
    n_tok = len(token_ids)
    if n_tok == 0 or t_len == 0:
        return [], -1e9

    # Expanded CTC state sequence: [blank, tok0, blank, tok1, ..., blank] (length 2*L + 1)
    s_len = 2 * n_tok + 1
    states = [blank_id] * s_len
    for i, tid in enumerate(token_ids):
        states[2 * i + 1] = int(tid)

    neg_inf = -1e18
    dp = np.full((t_len, s_len), neg_inf, dtype=np.float64)
    back = np.zeros((t_len, s_len), dtype=np.int32)

    dp[0, 0] = float(log_probs[0, states[0]])
    if s_len > 1:
        dp[0, 1] = float(log_probs[0, states[1]])

    for t in range(1, t_len):
        lp_t = log_probs[t]
        for s in range(s_len):
            best_val = dp[t - 1, s]
            best_prev = s
            if s > 0 and dp[t - 1, s - 1] > best_val:
                best_val = dp[t - 1, s - 1]
                best_prev = s - 1
            if (
                s > 1
                and states[s] != blank_id
                and states[s] != states[s - 2]
                and dp[t - 1, s - 2] > best_val
            ):
                best_val = dp[t - 1, s - 2]
                best_prev = s - 2
            dp[t, s] = best_val + float(lp_t[states[s]])
            back[t, s] = best_prev

    # Pick best ending state (final blank or final token)
    end_s = s_len - 1
    if s_len >= 2 and dp[t_len - 1, s_len - 2] > dp[t_len - 1, s_len - 1]:
        end_s = s_len - 2
    best_score = float(dp[t_len - 1, end_s]) / float(t_len)

    # Backtrack state path
    path = [0] * t_len
    cur = end_s
    for t in range(t_len - 1, -1, -1):
        path[t] = cur
        cur = int(back[t, cur])

    # Extract [start_frame, end_frame) per non-blank token index i = 0..n_tok-1
    spans: List[Tuple[int, int, float]] = []
    for i in range(n_tok):
        target_state = 2 * i + 1
        frames = [t for t, st in enumerate(path) if st == target_state]
        if not frames:
            spans.append((0, 0, 0.0))
        else:
            f0, f1 = frames[0], frames[-1] + 1
            probs = [float(np.exp(log_probs[t, states[target_state]])) for t in frames]
            spans.append((f0, f1, float(np.mean(probs))))

    return spans, best_score


def locate_target_word_span(
    transcript: str,
    target_word: str,
    char_spans: List[Tuple[int, int, float]],
    clean_chars: str,
    frame_duration_ms: float,
) -> Optional[AlignmentSpan]:
    """Map character-level CTC spans back to the exact target keyword word span."""
    norm_full = clean_chars
    norm_target = re.sub(r"[^A-Z]", "", target_word.upper())
    if not norm_target:
        return None

    idx = norm_full.find(norm_target)
    if idx < 0:
        return None
    end_idx = idx + len(norm_target)
    sub = char_spans[idx:end_idx]
    valid = [sp for sp in sub if sp[1] > sp[0]]
    if not valid:
        return None

    start_f = min(sp[0] for sp in valid)
    end_f = max(sp[1] for sp in valid)
    conf = float(np.mean([sp[2] for sp in valid]))
    return AlignmentSpan(
        token=target_word,
        start_ms=round(start_f * frame_duration_ms, 1),
        end_ms=round(end_f * frame_duration_ms, 1),
        confidence=round(conf, 4),
    )


# Canonical orthographic forms Wav2Vec2 960h ASR emits for phonetic TTS spellings
CANONICAL_ASR_SPELLING: Dict[str, Tuple[str, ...]] = {
    "uh-lexa": ("ALEXA", "UHLEXA"),
    "alexa": ("ALEXA",),
    "seeree": ("SIRI", "SEEREE", "SERI"),
    "siri": ("SIRI", "SERI"),
    "snoopee": ("SNOOPY", "SNOOPEE"),
    "snoopy": ("SNOOPY",),
    "jai": ("JAI", "JAY", "JYE"),
    "jye": ("JYE", "JAI", "JI"),
    "jay": ("JAY", "JAI"),
    "jaye": ("JAY", "JAYE"),
}


def canonicalize_transcript_for_asr(transcript: str, target_keyword: str) -> Tuple[str, str]:
    """Replace phonetic TTS spellings ('Uh-lexa', 'Seeree') with canonical ASR spellings."""
    key = target_keyword.strip().lower()
    canon_kw = CANONICAL_ASR_SPELLING.get(key, (target_keyword.upper(),))[0]
    if key in CANONICAL_ASR_SPELLING and key != canon_kw.lower():
        pat = re.compile(re.escape(target_keyword), flags=re.IGNORECASE)
        return pat.sub(canon_kw, transcript), canon_kw
    return transcript, canon_kw


class Wav2Vec2ForcedAligner:
    """GPU/CPU Wav2Vec2 CTC forced aligner using torchaudio's pretrained 960h ASR model."""

    def __init__(self, device: str = "cuda") -> None:
        import torch
        import torchaudio

        self.device = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")
        bundle = torchaudio.pipelines.WAV2VEC2_ASR_BASE_960H
        self.sample_rate = bundle.sample_rate
        self.labels = bundle.get_labels()
        self.label_to_id = {ch: i for i, ch in enumerate(self.labels)}
        self.model = bundle.get_model().to(self.device).eval()

    def _align_single_spelling(
        self, log_probs: np.ndarray, transcript: str, target_keyword: str, frame_ms: float
    ) -> Optional[AlignmentSpan]:
        words = re.findall(r"[A-Za-z]+", transcript.upper())
        if not words:
            return None
        clean_str = "|".join(words)
        token_ids = [self.label_to_id[ch] for ch in clean_str if ch in self.label_to_id]
        if not token_ids:
            return None
        char_spans, _ = viterbi_ctc_align(log_probs, token_ids, blank_id=0)
        return locate_target_word_span(
            transcript=transcript,
            target_word=target_keyword,
            char_spans=char_spans,
            clean_chars=clean_str,
            frame_duration_ms=frame_ms,
        )

    def align_keyword(
        self,
        pcm16: np.ndarray,
        transcript: str,
        target_keyword: str,
    ) -> Optional[AlignmentSpan]:
        """Return best-confidence (start_ms, end_ms, confidence) across canonical ASR spellings."""
        import torch

        wav = torch.from_numpy(pcm16.astype(np.float32) / 32768.0).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            emissions, _ = self.model(wav)
            log_probs = torch.log_softmax(emissions[0], dim=-1).cpu().numpy()

        duration_ms = len(pcm16) * 1000.0 / float(self.sample_rate)
        frame_ms = duration_ms / float(max(log_probs.shape[0], 1))

        key = target_keyword.strip().lower()
        candidates = CANONICAL_ASR_SPELLING.get(key, (target_keyword.upper(),))
        pat = re.compile(re.escape(target_keyword), flags=re.IGNORECASE)

        best_span: Optional[AlignmentSpan] = None
        for cand_kw in candidates:
            cand_text = pat.sub(cand_kw, transcript)
            span = self._align_single_spelling(log_probs, cand_text, cand_kw, frame_ms)
            if span is not None and (best_span is None or span.confidence > best_span.confidence):
                best_span = span
        return best_span
