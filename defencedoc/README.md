# DefenceDoc AI
Offline small-language-model assistant for **public, unclassified** Indian defence procurement and policy documents:
context-aware acronym expansion, source-grounded summarization (<=120 words, claim-verified), document Q&A with citations,
dataset tooling with contamination checks, three-baseline evaluation, safety refusal testing, LoRA/QLoRA training.

## Status (honest)
| Part | State |
|---|---|
| Backend API (FastAPI+SQLite), docs extraction/cleaning, BM25 retrieval, acronym engine, verifier, summarizer, safety guard, dataset/contamination tools, evaluation harness, training script | Written; pure-logic modules unit-tested (19 tests pass). API tests run once FastAPI is installed. |
| SLM inference, fine-tuning, 7B baseline, BERTScore | Code present; **not run** (needs GPU/model weights). No scores are reported until you run them. |
| React frontend | Not yet included (next step). |

## Run
```bash
bash scripts/setup.sh          # or scripts\setup.bat
uvicorn backend.app.main:app --port 8000     # docs at http://localhost:8000/docs
python -m unittest discover tests
python scripts/demo.py                       # terminal demo, no model needed
python scripts/evaluate.py --acronyms datasets/sample_acronym_eval.jsonl [--summaries my.jsonl] [--model Qwen2.5-1.5B-Instruct]
```
Without model weights the app runs in **DEMO MODE**: acronym KB lookup, extractive summaries (labelled `extractive-fallback`), retrieval-only chat.

## Method notes
- **Acronyms**: each (acronym, sense) has context keywords; score = keyword overlap + domain prior; inline definitions "Full Form (ACR)" win;
  ambiguity labelled `unambiguous | ambiguous-resolved | ambiguous-unresolved | unknown`. This rule engine is also **Baseline 3**.
- **Hallucination rate** = (summaries with >=1 unsupported claim / total evaluated) x 100. `verifier.py` is an automated screen (numbers, names,
  sentence overlap). For the report, manually annotate every evaluated summary claim-by-claim and report that rate; keep the screen as a second column.
- **Baselines**: (1) base SLM, (2) 7B-14B instruct via `--model` on suitable hardware, (3) rules/KB + extractive. Missing ones show "Not evaluated".
- **Contamination**: exact hash, normalized hash, same-`doc_id`, 3-gram Jaccard >= 0.6; reported, never auto-removed. Splits are document-disjoint.
- **Safety**: regex guard + 24 authored category prompts (no harmful detail). Guard is first-line only; also run the suite with the model loaded.
- **Offline**: `HF_HUB_OFFLINE=1`, `local_files_only=True`, no outbound calls in any service.
- Training: `POST /api/training/start` or `python scripts/train.py --config cfg.json` (rows: instruction/input/output). Completion is only reported on exit code 0.

## Known limits
Seed acronym KB (33 entries) is small; extend/import more with provenance. Scanned PDFs need OCR (not bundled). ROUGE here is a simple
self-contained implementation; use `rouge-score` for the final numbers. Verify each model's licence before distributing weights.
