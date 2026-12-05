"""Source-grounded claim verification for summaries.

Each summary sentence is treated as a claim. A claim is:
  supported   - all its numbers/dates/proper nouns occur in the source AND
                content-word overlap with a best-matching source sentence >= 0.6
  uncertain   - overlap 0.35-0.6, or all facts present but low overlap
  unsupported - a number/date/named entity absent from the source, or overlap < 0.35
This is a heuristic screen, NOT a replacement for human annotation. The reported
hallucination rate must come from manual review of flagged + sampled summaries.
"""
from __future__ import annotations

import re

from .textutils import content_tokens, sentences

_NUM = re.compile(r"\b\d[\d,.\-/]*\d\b|\b\d\b")
_ENT = re.compile(r"\b(?:[A-Z][a-zA-Z]+|[A-Z]{2,}[a-z]*)\b")


def _facts(s: str) -> tuple[set[str], set[str]]:
    nums = {n.replace(",", "") for n in _NUM.findall(s)}
    ents = set()
    toks = s.split()
    for i, m in enumerate(_ENT.finditer(s)):
        if m.start() == 0 and not m.group(0).isupper():
            continue  # sentence-initial capital is not evidence of a name
        ents.add(m.group(0).lower())
    return nums, ents


def verify_summary(summary: str, source: str) -> dict:
    src_norm = source.replace(",", "").lower()
    src_sents = sentences(source) or [source]
    src_tok_sets = [set(content_tokens(s)) for s in src_sents]
    claims = []
    for sent in sentences(summary):
        toks = set(content_tokens(sent))
        best, best_i = 0.0, 0
        for i, st in enumerate(src_tok_sets):
            if not toks:
                break
            ov = len(toks & st) / len(toks)
            if ov > best:
                best, best_i = ov, i
        nums, ents = _facts(sent)
        miss_n = [n for n in nums if n not in src_norm]
        miss_e = [e for e in ents if e not in src_norm]
        if miss_n or miss_e or best < 0.35:
            status = "unsupported"
        elif best < 0.6:
            status = "uncertain"
        else:
            status = "supported"
        claims.append({"claim": sent, "status": status, "overlap": round(best, 2),
                       "evidence": src_sents[best_i] if best > 0 else None,
                       "missing_numbers": miss_n, "missing_entities": miss_e})
    flagged = any(c["status"] == "unsupported" for c in claims)
    return {"claims": claims, "has_unsupported": flagged,
            "counts": {s: sum(c["status"] == s for c in claims) for s in ("supported", "uncertain", "unsupported")},
            "note": "Automated screen only. Confirm with manual annotation before reporting hallucination rate."}


def hallucination_rate(flags: list[bool]) -> float | None:
    """(summaries with >=1 unsupported claim / total evaluated) * 100."""
    return round(100 * sum(flags) / len(flags), 2) if flags else None
