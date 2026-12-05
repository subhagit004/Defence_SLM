"""Terminal demo with no model required: acronym expansion + safety guard + summary."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from app.services.acronyms import AcronymEngine
from app.services.safety import check
eng = AcronymEngine(json.loads((Path(__file__).resolve().parents[1] / "backend/app/data/acronyms_seed.json").read_text("utf-8")))
print("DEMO MODE (knowledge-base only, no SLM). Ctrl+C to exit.")
while True:
    t = input("\ntext> ")
    g = check(t)
    if not g["allowed"]: print(g["response"]); continue
    for e in eng.expand(t): print(f"  {e.acronym}: {e.expansion} [{e.ambiguity}] - {e.reason}")
