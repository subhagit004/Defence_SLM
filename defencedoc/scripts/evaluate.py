"""CLI evaluation:  python scripts/evaluate.py --acronyms datasets/sample_acronym_eval.jsonl [--summaries file.jsonl]
 [--model Qwen2.5-1.5B-Instruct] [--out results.json]. Writes JSON + CSV; unavailable systems stay 'Not evaluated'."""
import argparse, csv, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from app.services.evaluation import run_evaluation
from app.services.llm import llm


def load(p): return [json.loads(l) for l in Path(p).read_text("utf-8").splitlines() if l.strip()] if p else []


ap = argparse.ArgumentParser()
ap.add_argument("--acronyms"); ap.add_argument("--summaries"); ap.add_argument("--model"); ap.add_argument("--out", default="eval_results.json")
a = ap.parse_args()
kb = json.loads((Path(__file__).resolve().parents[1] / "backend/app/data/acronyms_seed.json").read_text("utf-8"))
if a.model:
    llm.load(a.model)
res = run_evaluation(load(a.acronyms), load(a.summaries), kb, llm if a.model else None)
Path(a.out).write_text(json.dumps(res, indent=2))
with open(Path(a.out).with_suffix(".csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["task", "system", "metric", "value"])
    for task in ("acronym", "summarization"):
        for sysname, v in res[task].items():
            if isinstance(v, dict):
                for k, x in v.items():
                    if isinstance(x, (int, float, str)): w.writerow([task, sysname, k, x])
            else: w.writerow([task, sysname, "status", v])
print(json.dumps({k: v for k, v in res["acronym"].items()}, indent=2)[:1500])
