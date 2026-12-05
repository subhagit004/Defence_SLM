"""Context-aware acronym expansion (rule/knowledge-base engine).

This is also Baseline 3 (non-neural) in the evaluation framework. The SLM
re-ranker (see llm.py) can be layered on top for ambiguous cases.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .textutils import content_tokens

_CANDIDATE = re.compile(r"\b[A-Za-z][A-Za-z0-9]{1,9}\b")
_PAREN = re.compile(r"\(([A-Za-z0-9]{2,10})\)")
DOMAIN_PRIOR = 0.75
MARGIN = 1.0  # min score gap to call an ambiguous case "resolved"


def looks_like_acronym(tok: str) -> bool:
    caps = sum(1 for c in tok if c.isupper() or c.isdigit())
    return caps >= 2 and any(c.isupper() for c in tok) and not (tok[0].isupper() and tok[1:].islower())


@dataclass
class Expansion:
    acronym: str
    expansion: str | None
    meaning: str | None
    reason: str
    ambiguity: str  # unambiguous | ambiguous-resolved | ambiguous-unresolved | unknown
    source: str | None = None
    method: str = "knowledge-base"
    score: float = 0.0
    alternatives: list[dict] = field(default_factory=list)

    def dict(self) -> dict:
        return self.__dict__.copy()


def inline_definitions(text: str) -> dict[str, str]:
    """Find 'Full Form (ACR)' patterns where initials match the acronym."""
    found: dict[str, str] = {}
    for m in _PAREN.finditer(text):
        acr = m.group(1)
        before = text[: m.start()].split()
        for n in range(len(acr), len(acr) + 4):
            if n > len(before):
                break
            cand = before[-n:]
            initials = "".join(w[0] for w in cand if w.lower() not in {"of", "and", "for", "the", "on"})
            if initials.lower() == acr.lower() or "".join(w[0] for w in cand).lower() == acr.lower():
                found[acr.lower()] = " ".join(cand).strip(",;:")
                break
    return found


class AcronymEngine:
    def __init__(self, entries: list[dict]):
        self.by_key: dict[str, list[dict]] = {}
        for e in entries:
            self.by_key.setdefault(e["acronym"].lower(), []).append(e)

    def detect(self, text: str) -> list[str]:
        seen, out = set(), []
        for tok in _CANDIDATE.findall(text):
            if tok.lower() in seen:
                continue
            if looks_like_acronym(tok):
                seen.add(tok.lower())
                out.append(tok)
        return out

    def expand(self, text: str, only: str | None = None) -> list[Expansion]:
        ctx = set(content_tokens(text))
        defs = inline_definitions(text)
        targets = [only] if only else self.detect(text)
        return [self._resolve(a, ctx, defs) for a in targets]

    def _resolve(self, acr: str, ctx: set[str], defs: dict[str, str]) -> Expansion:
        key = acr.lower()
        senses = self.by_key.get(key, [])
        if key in defs:
            match = next((s for s in senses if s["expansion"].lower() == defs[key].lower()), None)
            return Expansion(acr, defs[key], match["meaning"] if match else None,
                             "Defined inline in the passage itself.",
                             "ambiguous-resolved" if len(senses) > 1 else "unambiguous",
                             match["source"] if match else "Passage", "inline-definition", 10.0)
        if not senses:
            return Expansion(acr, None, None, "Not present in the knowledge base and not defined in the passage.",
                             "unknown", None, "none")
        scored = []
        for s in senses:
            hits = sorted(ctx & {k.lower() for k in s["keywords"]})
            score = len(hits) + (DOMAIN_PRIOR if s.get("domain") else 0.0)
            scored.append((score, s, hits))
        scored.sort(key=lambda x: -x[0])
        best_score, best, hits = scored[0]
        if len(senses) == 1:
            amb = "unambiguous"
            reason = "Only one expansion is recorded" + (f"; context terms: {', '.join(hits)}." if hits else ".")
        else:
            gap = best_score - scored[1][0]
            amb = "ambiguous-resolved" if gap >= MARGIN else "ambiguous-unresolved"
            reason = (f"Multiple meanings exist; context terms ({', '.join(hits) or 'none'}) favour this sense "
                      f"(score {best_score:.2f} vs {scored[1][0]:.2f}).")
            if amb == "ambiguous-unresolved":
                reason += " Context is not decisive; verify against the source document."
        alts = [{"expansion": s["expansion"], "score": round(sc, 2)} for sc, s, _ in scored[1:]]
        return Expansion(acr, best["expansion"], best["meaning"], reason, amb, best["source"],
                         "knowledge-base", round(best_score, 2), alts)
