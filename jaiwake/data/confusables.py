"""Structured positive phrases and phonetic confusables for Jai, Snoopy, Alexa, Siri."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

from jaiwake.config import KeywordSpec, load_keywords_config


# Carrier templates for standalone and in-phrase triggering
POSITIVE_CARRIER_TEMPLATES: List[str] = [
    "{kw}",
    "{kw}!",
    "{kw}?",
    "Hey {kw}",
    "Okay {kw}",
    "Hi {kw}",
    "{kw}, turn on the lights",
    "{kw}, what time is it",
    "{kw}, play some music",
    "{kw}, set a timer for five minutes",
    "{kw}, stop",
    "Can you help me, {kw}",
]

# Pronunciation spelling variants to force TTS diversity across engines
TTS_SPELLING_VARIANTS: Dict[str, List[str]] = {
    "jai": ["Jai", "Jye", "Jay", "Jaye"],  # Covers both /dʒaɪ/ and /dʒeɪ/
    "snoopy": ["Snoopy", "Snoopee", "Snupee"],
    "alexa": ["Alexa", "Uh-lexa", "Ah-lexa"],
    "siri": ["Siri", "Seeree"],
}


@dataclass(frozen=True)
class SynthesisItem:
    text: str
    keyword_id: int  # -1 for negative / confusable
    target_keyword_text: str  # Exact token to locate via forced alignment (empty for neg)
    category: str  # "positive_standalone", "positive_phrase", "confusable"


def build_synthesis_plan(specs: List[KeywordSpec] | None = None) -> List[SynthesisItem]:
    """Generate deterministic prompt inventory for multi-engine TTS synthesis."""
    if specs is None:
        specs = load_keywords_config()

    items: List[SynthesisItem] = []
    for kw in specs:
        variants = TTS_SPELLING_VARIANTS.get(kw.name, [kw.display])
        for v in variants:
            for tmpl in POSITIVE_CARRIER_TEMPLATES:
                text = tmpl.format(kw=v)
                cat = "positive_standalone" if tmpl.strip("!? ") == "{kw}" else "positive_phrase"
                items.append(
                    SynthesisItem(
                        text=text,
                        keyword_id=kw.id,
                        target_keyword_text=v,
                        category=cat,
                    )
                )
        for conf in kw.confusables:
            items.append(
                SynthesisItem(
                    text=conf,
                    keyword_id=-1,
                    target_keyword_text="",
                    category=f"confusable_{kw.name}",
                )
            )
            items.append(
                SynthesisItem(
                    text=f"About {conf} today",
                    keyword_id=-1,
                    target_keyword_text="",
                    category=f"confusable_{kw.name}",
                )
            )
    return items
