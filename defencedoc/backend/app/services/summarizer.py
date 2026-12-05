"""Summarization: extractive (always available) or SLM abstractive, both capped and verified."""
from __future__ import annotations

import math
from collections import Counter

from ..core.config import settings
from .textutils import content_tokens, sentences, truncate_words, word_count
from .verifier import verify_summary

PROMPT = ("You are a careful assistant for public Indian defence policy documents. Summarize the passage in at "
          "most {n} words. Use only facts stated in the passage. Preserve names, dates and numbers exactly. "
          "Do not add outside knowledge or assumptions.\n\nPassage:\n{text}\n\nSummary:")


def extractive_summary(text: str, limit: int = settings.MAX_SUMMARY_WORDS) -> str:
    sents = sentences(text)
    if not sents:
        return ""
    tf = Counter(t for s in sents for t in content_tokens(s))
    scored = []
    for i, s in enumerate(sents):
        toks = content_tokens(s)
        if not toks:
            continue
        sc = sum(tf[t] for t in toks) / math.sqrt(len(toks))
        sc += 2.0 * sum(ch.isdigit() for ch in s) / max(len(s), 1) * 10  # prefer fact-dense sentences
        if i == 0:
            sc *= 1.3
        scored.append((sc, i, s))
    chosen, used = [], 0
    for sc, i, s in sorted(scored, reverse=True):
        w = word_count(s)
        if used + w <= limit:
            chosen.append((i, s))
            used += w
    chosen.sort()
    return " ".join(s for _, s in chosen) or truncate_words(sents[0], limit)


def summarize(text: str, llm=None, limit: int = settings.MAX_SUMMARY_WORDS) -> dict:
    wc = word_count(text)
    warnings = []
    if wc < 500 or wc > 1500:
        warnings.append(f"Passage has {wc} words; the task specification expects 500-1,500.")
    if llm is not None and llm.loaded:
        raw = llm.generate(PROMPT.format(n=limit, text=text), max_new_tokens=220)
        method = f"slm:{llm.name}"
    else:
        raw, method = extractive_summary(text, limit), "extractive-fallback (no SLM loaded)"
    summary = truncate_words(raw, limit)  # hard enforcement of the word cap
    return {"summary": summary, "word_count": word_count(summary), "source_word_count": wc,
            "method": method, "warnings": warnings, "verification": verify_summary(summary, text)}
