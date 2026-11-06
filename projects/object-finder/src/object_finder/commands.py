"""Turn typed or spoken text into search queries (no heavy imports)."""
from __future__ import annotations

import re
from typing import Optional

MAX_QUERIES = 16

_LEAD = re.compile(r"^(please\s+)?(can you\s+|could you\s+)?(find|locate|look for|search for|"
                   r"where is|where's|show me|spot)(\s+|$)", re.I)
_ART = re.compile(r"^(the|a|an|my|some|any)(\s+|$)", re.I)

# Voice needs an explicit trigger: speech models invent words ("you", "thank you") from noise,
# and those must never start a camera search.
_VOICE = re.compile(r"^(?:(?:hey|ok|okay|please|can you|could you|go and|go)[,\s]+)*"
                    r"(?:find|locate|look for|search for|where is|where's|show me|spot)\b\s*(.*)$", re.I)


def parse_find(text: str) -> list[str]:
    """'find the mug and a chair' -> ['mug', 'chair'] (max 16, each <= 40 chars)."""
    t = re.sub(r"[^a-z0-9 ,&+'-]", " ", text.lower()).strip()
    t = _LEAD.sub("", t)
    out: list[str] = []
    for part in re.split(r",|&|\+|\band\b", t):
        part = _ART.sub("", re.sub(r"\s+", " ", part).strip()).strip()
        if part and len(part) <= 40 and part not in out:
            out.append(part)
    return out[:MAX_QUERIES]


def parse_voice(text: str) -> Optional[list[str]]:
    """Queries from a spoken command, or None if it isn't a 'find ...' command."""
    t = re.sub(r"[^a-z0-9 ,&+'-]", " ", text.lower())
    t = re.sub(r"\s+", " ", t).strip()
    m = _VOICE.match(t)
    if not m:
        return None
    q = parse_find("find " + m.group(1))
    return q or None
