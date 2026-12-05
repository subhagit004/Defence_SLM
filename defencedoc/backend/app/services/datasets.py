"""Dataset loading, validation, splitting and contamination checks."""
from __future__ import annotations

import csv
import io
import json
import random

from .textutils import normalize, sha256


def parse_dataset(name: str, data: bytes) -> list[dict]:
    text = data.decode("utf-8", errors="replace")
    ext = name.lower().rsplit(".", 1)[-1]
    if ext == "jsonl":
        return [json.loads(l) for l in text.splitlines() if l.strip()]
    if ext == "json":
        obj = json.loads(text)
        return obj if isinstance(obj, list) else obj.get("examples", [obj])
    if ext == "csv":
        return list(csv.DictReader(io.StringIO(text)))
    return [{"text": p.strip()} for p in text.split("\n\n") if p.strip()]


def _key(ex: dict) -> str:
    return " ".join(str(v) for k, v in sorted(ex.items()) if k not in ("id", "source", "doc_id", "license"))


def validate(rows: list[dict], required: list[str] | None = None) -> dict:
    issues, seen, norm_seen = [], {}, {}
    for i, r in enumerate(rows):
        if not isinstance(r, dict) or not r or not any(str(v).strip() for v in r.values()):
            issues.append({"index": i, "issue": "empty or malformed"})
            continue
        for f in required or []:
            if not str(r.get(f, "")).strip():
                issues.append({"index": i, "issue": f"missing field '{f}'"})
        h, n = sha256(_key(r)), sha256(normalize(_key(r)))
        if h in seen:
            issues.append({"index": i, "issue": f"exact duplicate of {seen[h]}"})
        elif n in norm_seen:
            issues.append({"index": i, "issue": f"normalized duplicate of {norm_seen[n]}"})
        seen.setdefault(h, i)
        norm_seen.setdefault(n, i)
        if not r.get("source"):
            issues.append({"index": i, "issue": "no provenance (source)"})
    return {"total": len(rows), "issues": issues, "issue_count": len(issues)}


def jaccard(a: str, b: str, n: int = 3) -> float:
    def sh(t):
        w = normalize(t).split()
        return {tuple(w[i:i + n]) for i in range(max(len(w) - n + 1, 1))}
    A, B = sh(a), sh(b)
    return len(A & B) / len(A | B) if A | B else 0.0


def contamination_report(train: list[dict], test: list[dict], near: float = 0.6) -> dict:
    """Reports overlaps; never silently removes anything."""
    tr_exact = {sha256(_key(r)): i for i, r in enumerate(train)}
    tr_norm = {sha256(normalize(_key(r))): i for i, r in enumerate(train)}
    tr_docs = {r.get("doc_id") for r in train if r.get("doc_id")}
    findings = []
    for j, t in enumerate(test):
        k = _key(t)
        if sha256(k) in tr_exact:
            findings.append({"test_index": j, "type": "exact", "train_index": tr_exact[sha256(k)]})
        elif sha256(normalize(k)) in tr_norm:
            findings.append({"test_index": j, "type": "normalized", "train_index": tr_norm[sha256(normalize(k))]})
        elif t.get("doc_id") and t["doc_id"] in tr_docs:
            findings.append({"test_index": j, "type": "same-document", "doc_id": t["doc_id"]})
        else:
            for i, r in enumerate(train):
                s = jaccard(k, _key(r))
                if s >= near:
                    findings.append({"test_index": j, "type": "near-duplicate", "train_index": i, "similarity": round(s, 2)})
                    break
    return {"train_size": len(train), "test_size": len(test), "contaminated": len(findings),
            "findings": findings, "action": "None taken automatically; review findings and re-split."}


def split_by_document(rows: list[dict], val=0.1, test=0.1, seed=42) -> dict:
    """Split so no doc_id appears in more than one split (rows without doc_id are treated individually)."""
    groups: dict = {}
    for i, r in enumerate(rows):
        groups.setdefault(r.get("doc_id") or f"_row{i}", []).append(r)
    keys = list(groups)
    random.Random(seed).shuffle(keys)
    nt, nv = max(1, int(len(keys) * test)), max(1, int(len(keys) * val))
    pick = lambda ks: [r for k in ks for r in groups[k]]
    return {"test": pick(keys[:nt]), "validation": pick(keys[nt:nt + nv]), "train": pick(keys[nt + nv:])}
