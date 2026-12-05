# Datasets
- `sample_acronym_eval.jsonl` is a SAMPLE of 10 hand-written items for demos/tests. It is NOT a benchmark.
- Acronym eval row: `{"context","acronym","expansion","ambiguous":"true|false","source","doc_id"}`
- Summarization eval row: `{"passage"(500-1500 words),"reference_summary"(<=120 words),"source","doc_id"}`
- Training row (SFT): `{"instruction","input","output","source","doc_id"}`
- Every row needs a `source` (provenance) and ideally `doc_id`, so splits stay document-disjoint.
Planned public sources (download manually, respect each site's terms/robots.txt, record licence): DAP 2020 (MoD), MoD Annual Reports,
PIB-MoD releases, DRDO press releases, Lok Sabha Standing Committee on Defence reports.
