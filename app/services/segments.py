"""Canonical BMW/Audi segment derivation matching notebooks/lib/data.py."""
import re
from typing import Optional

SEGMENT_MAP: dict[str, str] = {
    "1 Serisi": "C",
    "2 Serisi": "C",
    "3 Serisi": "D",
    "4 Serisi": "D",
    "5 Serisi": "E",
    "6 Serisi": "E",
    "7 Serisi": "F",
    "Z Serisi": "S",
    "A1": "B",
    "A3": "C",
    "A4": "D",
    "A5": "D",
    "A6": "E",
    "A7": "E",
    "A8": "F",
    "TT": "S",
    "TTS": "S",
    "R8": "S",
}

PERF_BASE: dict[str, str] = {"M Serisi": "{} Serisi", "S": "A{}", "RS": "A{}"}
MODEL_SEG: dict[str, dict[str, str]] = {"i Serisi": {"i8": "S"}, "M Serisi": {"Z4 M": "S"}}
PERF_RE = re.compile(r"^(?:M|S|RS)\s?(\d)", re.IGNORECASE)


def resolve_segment(series: Optional[str], model: Optional[str] = None) -> Optional[str]:
    """Derive segment (B, C, D, E, F, S) from (series, model), matching training."""
    s = str(series or "").strip()
    m = str(model or "").strip()
    m_low = m.lower()
    for prefix, seg in MODEL_SEG.get(s, {}).items():
        if m_low.startswith(prefix.lower()):
            return seg
    if s in SEGMENT_MAP:
        return SEGMENT_MAP[s]
    if s in PERF_BASE:
        digit = PERF_RE.match(m)
        base = PERF_BASE[s].format(digit.group(1)) if digit else None
        if base in SEGMENT_MAP:
            return SEGMENT_MAP[base]
    return None
