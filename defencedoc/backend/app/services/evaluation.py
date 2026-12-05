"""Three-baseline evaluation. Nothing is fabricated: unavailable systems are 'Not evaluated'."""
from __future__ import annotations

import time
from datetime import datetime

from .acronyms import AcronymEngine
from .metrics import bertscore, rouge_all
from .summarizer import PROMPT, extractive_summary
from .textutils import normalize, truncate_words
from .verifier import hallucination_rate, verify_summary

NOT_EVAL = "Not evaluated"


def _acc(preds: list[tuple[dict, str | None]]) -> dict:
    def acc(items):
        return round(100 * sum(1 for ex, p in items if p and normalize(p) == normalize(ex["expansion"])) / len(items), 2) if items else None
    amb = [(e, p) for e, p in preds if str(e.get("ambiguous", "")).lower() in ("true", "1", "yes")]
    correct = sum(1 for ex, p in preds if p and normalize(p) == normalize(ex["expansion"]))
    return {"total": len(preds), "correct": correct, "incorrect": len(preds) - correct,
            "exact_match_accuracy": acc(preds), "ambiguous_total": len(amb), "ambiguous_accuracy": acc(amb)}


def eval_acronyms_rules(rows: list[dict], kb: list[dict]) -> dict:
    eng = AcronymEngine(kb)
    preds, errors = [], []
    for ex in rows:
        r = eng.expand(ex["context"], only=ex["acronym"])
        p = r[0].expansion if r else None
        preds.append((ex, p))
        if not (p and normalize(p) == normalize(ex["expansion"])):
            errors.append({"context": ex["context"], "acronym": ex["acronym"], "expected": ex["expansion"],
                           "predicted": p, "ambiguous": ex.get("ambiguous")})
    return {**_acc(preds), "errors": errors[:50]}


def eval_acronyms_llm(rows: list[dict], llm) -> dict:
    preds, errors, t0, toks = [], [], time.perf_counter(), 0
    for ex in rows:
        out = llm.generate(f"In Indian defence procurement text, give ONLY the full expansion of the acronym "
                           f"'{ex['acronym']}' as used here.\nText: {ex['context']}\nExpansion:", 40)
        p = out.strip().splitlines()[0].strip(" .\"'") if out.strip() else None
        preds.append((ex, p))
        if not (p and normalize(p) == normalize(ex["expansion"])):
            errors.append({"context": ex["context"], "acronym": ex["acronym"], "expected": ex["expansion"], "predicted": p})
    return {**_acc(preds), "errors": errors[:50], "seconds": round(time.perf_counter() - t0, 2)}


def eval_summaries(rows: list[dict], summarise_fn) -> dict:
    per, flags, r1, r2, rl, hyps, refs, lat = [], [], [], [], [], [], [], []
    for ex in rows:
        t0 = time.perf_counter()
        hyp = truncate_words(summarise_fn(ex["passage"]), 120)
        lat.append(time.perf_counter() - t0)
        v = verify_summary(hyp, ex["passage"])
        sc = rouge_all(ex["reference_summary"], hyp)
        r1.append(sc["rouge1"]); r2.append(sc["rouge2"]); rl.append(sc["rougeL"])
        flags.append(v["has_unsupported"]); hyps.append(hyp); refs.append(ex["reference_summary"])
        per.append({"passage_start": ex["passage"][:80], "summary": hyp, "unsupported": [c for c in v["claims"] if c["status"] == "unsupported"]})
    mean = lambda x: round(sum(x) / len(x), 4) if x else None
    return {"n": len(rows), "rouge1": mean(r1), "rouge2": mean(r2), "rougeL": mean(rl),
            "bertscore_f1": bertscore(refs, hyps) or NOT_EVAL,
            "hallucination_rate_automated_screen": hallucination_rate(flags),
            "hallucination_note": "Automated screen. Report the manually annotated rate in the final report.",
            "avg_latency_s": mean(lat), "failures": [p for p in per if p["unsupported"]][:20]}


def run_evaluation(acr_rows, sum_rows, kb, llm=None) -> dict:
    res = {"timestamp": datetime.utcnow().isoformat(), "acronym": {}, "summarization": {}, "efficiency": {}}
    res["acronym"]["baseline3_rules_kb"] = eval_acronyms_rules(acr_rows, kb) if acr_rows else NOT_EVAL
    res["summarization"]["baseline3_extractive"] = eval_summaries(sum_rows, extractive_summary) if sum_rows else NOT_EVAL
    if llm is not None and llm.loaded:
        res["acronym"][f"slm:{llm.name}"] = eval_acronyms_llm(acr_rows, llm) if acr_rows else NOT_EVAL
        res["summarization"][f"slm:{llm.name}"] = (eval_summaries(
            sum_rows, lambda t: llm.generate(PROMPT.format(n=120, text=t), 220)) if sum_rows else NOT_EVAL)
        res["efficiency"] = llm.status()
    else:
        res["acronym"]["slm"] = NOT_EVAL
        res["summarization"]["slm"] = NOT_EVAL
    res["acronym"]["baseline2_7b_14b"] = NOT_EVAL  # run via scripts/evaluate.py --big-model on suitable hardware
    return res
