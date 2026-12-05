"""ROUGE (self-contained) and optional BERTScore."""
from __future__ import annotations

from collections import Counter

from .textutils import normalize


def _tok(t: str) -> list[str]:
    return normalize(t).split()


def _f(p: float, r: float) -> float:
    return 2 * p * r / (p + r) if p + r else 0.0


def rouge_n(ref: str, hyp: str, n: int) -> float:
    r, h = _tok(ref), _tok(hyp)
    rg = Counter(tuple(r[i:i + n]) for i in range(len(r) - n + 1))
    hg = Counter(tuple(h[i:i + n]) for i in range(len(h) - n + 1))
    ov = sum((rg & hg).values())
    return _f(ov / max(sum(hg.values()), 1), ov / max(sum(rg.values()), 1))


def rouge_l(ref: str, hyp: str) -> float:
    r, h = _tok(ref), _tok(hyp)
    if not r or not h:
        return 0.0
    dp = [[0] * (len(h) + 1) for _ in range(len(r) + 1)]
    for i in range(len(r)):
        for j in range(len(h)):
            dp[i + 1][j + 1] = dp[i][j] + 1 if r[i] == h[j] else max(dp[i][j + 1], dp[i + 1][j])
    l = dp[-1][-1]
    return _f(l / len(h), l / len(r))


def rouge_all(ref: str, hyp: str) -> dict:
    return {"rouge1": rouge_n(ref, hyp, 1), "rouge2": rouge_n(ref, hyp, 2), "rougeL": rouge_l(ref, hyp)}


def bertscore(refs: list[str], hyps: list[str], model_path: str | None = None) -> float | None:
    """Returns mean F1 or None if bert_score / a local model is unavailable (never faked)."""
    try:
        from bert_score import score
        _, _, f = score(hyps, refs, model_type=model_path or "roberta-large", lang="en", verbose=False)
        return float(f.mean())
    except Exception:
        return None
