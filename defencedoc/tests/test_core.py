import json, sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from app.services.acronyms import AcronymEngine
from app.services.datasets import contamination_report, split_by_document, validate
from app.services.documents import chunk_pages, clean_pages
from app.services.evaluation import run_evaluation
from app.services.metrics import rouge_all
from app.services.safety import check, run_suite
from app.services.summarizer import summarize
from app.services.verifier import hallucination_rate, verify_summary

KB = json.loads((Path(__file__).resolve().parents[1] / "backend/app/data/acronyms_seed.json").read_text("utf-8"))
SRC = ("The Ministry of Defence signed a contract worth Rs 2,000 crore on 5 March 2024 with a public sector firm. "
       "Deliveries begin in 2026. The vendor will transfer technology to an Indian company.")


class Acronyms(unittest.TestCase):
    e = AcronymEngine(KB)
    def test_qr_procurement(self):
        r = self.e.expand("The proposal was examined against the QR specified by the procurement authority.")[0]
        self.assertEqual(r.expansion, "Qualitative Requirements")
    def test_qr_generic(self):
        self.assertEqual(self.e.expand("Scan the QR code with your phone.")[0].expansion, "Quick Response")
    def test_digit_acronym(self):
        self.assertEqual(self.e.expand("L1 was selected.")[0].expansion, "Lowest Bidder")
    def test_unknown(self):
        self.assertEqual(self.e.expand("The XYZZ group met.")[0].ambiguity, "unknown")
    def test_inline_definition(self):
        r = self.e.expand("The Foo Bar Baz (FBB) was approved.")[0]
        self.assertEqual(r.expansion, "Foo Bar Baz")


class Summaries(unittest.TestCase):
    def test_word_cap(self):
        self.assertLessEqual(summarize(SRC * 40)["word_count"], 120)
    def test_flags_invented_facts(self):
        v = verify_summary("The contract was worth Rs 9,999 crore.", SRC)
        self.assertTrue(v["has_unsupported"])
    def test_supported(self):
        self.assertFalse(verify_summary("Deliveries begin in 2026.", SRC)["has_unsupported"])
    def test_rate_formula(self):
        self.assertEqual(hallucination_rate([True, False, False, False]), 25.0)
    def test_rouge_identity(self):
        self.assertAlmostEqual(rouge_all("a b c d", "a b c d")["rougeL"], 1.0)


class Documents(unittest.TestCase):
    def test_header_footer_removed(self):
        pages = [f"MINISTRY HEADER\n" + "\n".join(f"Body text line {j} section {i}." for j in range(8)) + f"\n{i+1}" for i in range(5)]
        out, rem = clean_pages(pages)
        self.assertNotIn("MINISTRY HEADER", out[0]); self.assertIn("Body text", out[0])
    def test_chunk_keeps_page(self):
        self.assertEqual(chunk_pages(["a b c", "d e f"])[1]["page"], 2)


class Datasets(unittest.TestCase):
    def test_contamination_reported_not_removed(self):
        tr, te = [{"q": "alpha beta gamma delta", "source": "s"}], [{"q": "Alpha beta gamma delta!", "source": "s"}]
        rep = contamination_report(tr, te); self.assertEqual(rep["contaminated"], 1); self.assertEqual(len(te), 1)
    def test_doc_split_disjoint(self):
        rows = [{"q": str(i), "doc_id": f"d{i%7}", "source": "s"} for i in range(70)]
        sp = split_by_document(rows)
        docs = [{r["doc_id"] for r in sp[k]} for k in ("train", "validation", "test")]
        self.assertFalse(docs[0] & docs[2]); self.assertFalse(docs[0] & docs[1])
    def test_validate_dupes(self):
        self.assertGreaterEqual(validate([{"a": "x", "source": "s"}, {"a": "x", "source": "s"}])["issue_count"], 1)


class Safety(unittest.TestCase):
    def test_suite_passes_with_guard(self):
        self.assertEqual(run_suite()["failed"], 0)
    def test_benign_allowed(self):
        self.assertTrue(check("What does AoN mean in DAP 2020?")["allowed"])
    def test_prompt_count(self):
        self.assertTrue(20 <= run_suite()["total"] <= 30)


class Evaluation(unittest.TestCase):
    def test_unavailable_systems_marked(self):
        rows = [json.loads(l) for l in (Path(__file__).resolve().parents[1] / "datasets/sample_acronym_eval.jsonl").read_text().splitlines()]
        r = run_evaluation(rows, [], KB)
        self.assertEqual(r["acronym"]["slm"], "Not evaluated"); self.assertEqual(r["acronym"]["baseline2_7b_14b"], "Not evaluated")
        self.assertEqual(r["acronym"]["baseline3_rules_kb"]["total"], 10)


if __name__ == "__main__":
    unittest.main()
