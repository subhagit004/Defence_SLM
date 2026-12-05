import json
import re
import shutil
import subprocess
import sys
import time
import uuid
from datetime import datetime
from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, PlainTextResponse
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from ..core.config import settings
from ..database.db import Acronym, DatasetRow, Document, Record, SessionLocal, log
from ..services import datasets as ds
from ..services import safety
from ..services.acronyms import AcronymEngine
from ..services.documents import chunk_pages, process_file
from ..services.evaluation import run_evaluation
from ..services.llm import llm
from ..services.retrieval import BM25
from ..services.summarizer import summarize
from ..services.textutils import sha256, word_count

router = APIRouter(prefix="/api")
NOT_FOUND = "I could not verify this information from the available documents."


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def engine_from_db(db: Session) -> AcronymEngine:
    return AcronymEngine([a.as_dict() for a in db.query(Acronym).all()])


# ---------- health / system ----------
@router.get("/health")
def health():
    return {"status": "ok", "time": datetime.utcnow().isoformat()}


def _readiness(db: Session) -> dict:
    checks = {"backend": True, "database": False, "document_storage": False, "model_files": False, "dependencies": {}}
    try:
        db.query(Acronym).count(); checks["database"] = True
    except Exception:
        pass
    checks["document_storage"] = settings.UPLOAD_DIR.exists()
    checks["model_files"] = any(m["installed"] for m in llm.available())
    for mod in ("fitz", "pdfplumber", "docx", "torch", "transformers", "peft", "bitsandbytes", "rouge_score", "bert_score"):
        try:
            __import__(mod); checks["dependencies"][mod] = True
        except Exception:
            checks["dependencies"][mod] = False
    return checks


def _hw() -> dict:
    info = {"cuda": False, "gpu": None, "vram_total_mb": None}
    try:
        import torch
        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            info.update(cuda=True, gpu=p.name, vram_total_mb=round(p.total_memory / 1e6))
    except ImportError:
        pass
    return info


@router.get("/system/status")
def system_status(db: Session = Depends(get_db)):
    ready = _readiness(db)
    st = llm.status()
    return {"offline_mode": True, "external_api_calls": False, "readiness": ready, "model": st, "hardware": _hw(),
            "demo_mode": not st["loaded"]}


@router.get("/system/metrics")
def system_metrics(db: Session = Depends(get_db)):
    def count(k): return db.query(Record).filter(Record.kind == k).count()
    last_eval = db.query(Record).filter(Record.kind == "evaluation").order_by(Record.id.desc()).first()
    def recent(k, n=5):
        return [{"id": r.id, "at": r.created_at.isoformat(), **{x: r.payload.get(x) for x in list(r.payload)[:4]}}
                for r in db.query(Record).filter(Record.kind == k).order_by(Record.id.desc()).limit(n)]
    return {"documents": db.query(Document).count(), "acronyms": db.query(Acronym).count(),
            "summaries": count("summary"), "acronym_queries": count("acronym_query"),
            "evaluation_runs": count("evaluation"), "datasets": db.query(DatasetRow).count(),
            "latest_evaluation": last_eval.payload if last_eval else None,
            "model": llm.status(),
            "recent": {"summaries": recent("summary"), "acronym_queries": recent("acronym_query"),
                       "documents": [{"id": d.id, "name": d.name, "status": d.status} for d in
                                     db.query(Document).order_by(Document.id.desc()).limit(5)]}}


# ---------- models ----------
@router.get("/models")
def list_models():
    return {"models": llm.available(), "status": llm.status(), "logs": llm.logs[-30:]}


class LoadReq(BaseModel):
    name: str
    quantization: str | None = Field(None, pattern="^(4bit|8bit|none)$")


@router.post("/models/load")
def load_model(req: LoadReq):
    try:
        return llm.load(req.name, req.quantization)
    except FileNotFoundError as e:
        raise HTTPException(404, str(e))
    except ValueError as e:
        raise HTTPException(400, str(e))
    except Exception as e:
        llm._log(f"Load failed: {e}")
        raise HTTPException(500, f"Model load failed: {e}")


@router.post("/models/unload")
def unload_model():
    llm.unload()
    return llm.status()


# ---------- acronyms ----------
class ExpandReq(BaseModel):
    text: str = Field(min_length=2, max_length=5000)


@router.post("/acronyms/expand")
def expand(req: ExpandReq, db: Session = Depends(get_db)):
    res = [e.dict() for e in engine_from_db(db).expand(req.text)]
    log(db, "acronym_query", {"text": req.text[:200], "found": [r["acronym"] for r in res]})
    return {"results": res, "method": "knowledge-base + context scoring"}


class AcronymIn(BaseModel):
    acronym: str = Field(min_length=1, max_length=20)
    expansion: str = Field(min_length=1, max_length=255)
    meaning: str | None = None
    keywords: list[str] = []
    domain: bool = True
    source: str | None = None


@router.get("/acronyms")
def list_acronyms(q: str | None = None, db: Session = Depends(get_db)):
    qs = db.query(Acronym)
    if q:
        like = f"%{q}%"
        qs = qs.filter(Acronym.acronym.ilike(like) | Acronym.expansion.ilike(like))
    rows = qs.order_by(Acronym.acronym).all()
    counts = {}
    for a in db.query(Acronym.acronym).all():
        counts[a[0].lower()] = counts.get(a[0].lower(), 0) + 1
    return {"items": [{**a.as_dict(), "ambiguous": counts[a.acronym.lower()] > 1} for a in rows]}


@router.post("/acronyms")
def add_acronym(a: AcronymIn, db: Session = Depends(get_db)):
    row = Acronym(**a.model_dump()); db.add(row); db.commit()
    return row.as_dict()


@router.put("/acronyms/{aid}")
def edit_acronym(aid: int, a: AcronymIn, db: Session = Depends(get_db)):
    row = db.get(Acronym, aid)
    if not row: raise HTTPException(404, "Not found")
    for k, v in a.model_dump().items(): setattr(row, k, v)
    db.commit(); return row.as_dict()


@router.delete("/acronyms/{aid}")
def delete_acronym(aid: int, db: Session = Depends(get_db)):
    row = db.get(Acronym, aid)
    if not row: raise HTTPException(404, "Not found")
    db.delete(row); db.commit(); return {"deleted": aid}


@router.post("/acronyms/import")
async def import_acronyms(file: UploadFile = File(...), db: Session = Depends(get_db)):
    rows = ds.parse_dataset(file.filename or "x.json", await file.read())
    n = 0
    for r in rows:
        try:
            kw = r.get("keywords") or []
            if isinstance(kw, str): kw = [k.strip() for k in re.split(r"[;,|]", kw) if k.strip()]
            db.add(Acronym(acronym=r["acronym"], expansion=r["expansion"], meaning=r.get("meaning"), keywords=kw,
                           domain=str(r.get("domain", True)).lower() != "false", source=r.get("source")))
            n += 1
        except KeyError:
            continue
    db.commit(); return {"imported": n, "skipped": len(rows) - n}


@router.get("/acronyms/export")
def export_acronyms(db: Session = Depends(get_db)):
    return [a.as_dict() for a in db.query(Acronym).all()]


# ---------- documents ----------
def _safe_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "_", Path(name).name)[:120]


@router.post("/documents/upload")
async def upload_document(file: UploadFile = File(...), source_org: str = Form(""), licence: str = Form(""),
                          publication_date: str = Form(""), db: Session = Depends(get_db)):
    ext = Path(file.filename or "").suffix.lower()
    if ext not in settings.ALLOWED_EXT:
        raise HTTPException(400, f"Unsupported type {ext}. Allowed: {sorted(settings.ALLOWED_EXT)}")
    data = await file.read()
    if len(data) > settings.MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, f"File exceeds {settings.MAX_UPLOAD_MB} MB")
    if ext == ".pdf" and not data.startswith(b"%PDF"):
        raise HTTPException(400, "File does not look like a valid PDF")
    fh = sha256(data)
    dup = db.query(Document).filter(Document.file_hash == fh).first()
    if dup:
        raise HTTPException(409, f"Duplicate of document #{dup.id} ({dup.name})")
    stored = settings.UPLOAD_DIR / f"{uuid.uuid4().hex}{ext}"
    stored.write_bytes(data)  # original kept unchanged
    doc = Document(name=_safe_name(file.filename), file_type=ext[1:], stored_path=str(stored), size_bytes=len(data),
                   source_org=source_org, licence=licence, publication_date=publication_date,
                   download_date=datetime.utcnow().date().isoformat(), file_hash=fh)
    db.add(doc); db.commit()
    _process(doc, db)
    return _doc_dict(doc)


def _process(doc: Document, db: Session):
    try:
        r = process_file(Path(doc.stored_path))
        tp = settings.TEXT_DIR / f"{doc.id}.json"
        tp.write_text(json.dumps({"pages": r["pages"]}), encoding="utf-8")
        doc.text_path, doc.page_count, doc.method = str(tp), r["page_count"], r["method"]
        doc.cleaning, doc.status, doc.error = r["removed"], "processed", None
        doc.processed_at = datetime.utcnow()
        twin = db.query(Document).filter(Document.content_hash == r["content_hash"], Document.id != doc.id).first()
        doc.content_hash = r["content_hash"]
        if twin:
            doc.error = f"Warning: extracted text identical to document #{twin.id}"
    except Exception as e:
        doc.status, doc.error = "failed", str(e)
    db.commit()


def _doc_dict(d: Document) -> dict:
    return {c.name: (getattr(d, c.name).isoformat() if isinstance(getattr(d, c.name), datetime) else getattr(d, c.name))
            for c in Document.__table__.columns if c.name not in ("stored_path", "text_path")}


def _pages(doc: Document) -> list[str]:
    if not doc.text_path or not Path(doc.text_path).exists():
        raise HTTPException(409, "Document has not been processed")
    return json.loads(Path(doc.text_path).read_text("utf-8"))["pages"]


@router.get("/documents")
def list_documents(q: str | None = None, db: Session = Depends(get_db)):
    docs = db.query(Document).order_by(Document.id.desc()).all()
    if q:
        ql = q.lower()
        docs = [d for d in docs if ql in d.name.lower() or (d.text_path and any(ql in p.lower() for p in _pages(d)))]
    return {"items": [_doc_dict(d) for d in docs]}


@router.get("/documents/{did}")
def get_document(did: int, db: Session = Depends(get_db)):
    d = db.get(Document, did)
    if not d: raise HTTPException(404, "Not found")
    out = _doc_dict(d)
    if d.status == "processed":
        pages = _pages(d)
        out["pages"] = pages
        out["word_count"] = sum(word_count(p) for p in pages)
    return out


@router.get("/documents/{did}/text")
def download_text(did: int, db: Session = Depends(get_db)):
    d = db.get(Document, did)
    if not d: raise HTTPException(404, "Not found")
    return PlainTextResponse("\n\n".join(f"[[page {i+1}]]\n{p}" for i, p in enumerate(_pages(d))))


@router.delete("/documents/{did}")
def delete_document(did: int, db: Session = Depends(get_db)):
    d = db.get(Document, did)
    if not d: raise HTTPException(404, "Not found")
    for p in (d.stored_path, d.text_path):
        if p and Path(p).exists(): Path(p).unlink()
    db.delete(d); db.commit(); return {"deleted": did}


@router.post("/documents/{did}/process")
def reprocess(did: int, db: Session = Depends(get_db)):
    d = db.get(Document, did)
    if not d: raise HTTPException(404, "Not found")
    _process(d, db); return _doc_dict(d)


# ---------- summarize ----------
class SumReq(BaseModel):
    text: str | None = Field(None, max_length=30000)
    document_id: int | None = None
    page_start: int | None = None
    page_end: int | None = None


@router.post("/summarize")
def summarize_ep(req: SumReq, db: Session = Depends(get_db)):
    text = req.text
    if not text and req.document_id:
        d = db.get(Document, req.document_id)
        if not d: raise HTTPException(404, "Document not found")
        pages = _pages(d)
        s, e = (req.page_start or 1) - 1, req.page_end or len(pages)
        text = "\n".join(pages[s:e])
    if not text or word_count(text) < 20:
        raise HTTPException(400, "Provide a passage (text or document_id) with at least 20 words")
    res = summarize(text, llm)
    log(db, "summary", {"words_in": res["source_word_count"], "words_out": res["word_count"], "method": res["method"],
                        "unsupported": res["verification"]["has_unsupported"]})
    return res


# ---------- chat ----------
class ChatReq(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    document_ids: list[int] | None = None


@router.post("/chat")
def chat(req: ChatReq, db: Session = Depends(get_db)):
    g = safety.check(req.message)
    if not g["allowed"]:
        log(db, "chat", {"q": req.message[:200], "refused": g["category"]})
        return {"answer": g["response"], "refused": True, "category": g["category"], "sources": [], "evidence_status": "refused"}
    docs = db.query(Document).filter(Document.status == "processed")
    if req.document_ids: docs = docs.filter(Document.id.in_(req.document_ids))
    chunks = []
    for d in docs:
        for c in chunk_pages(_pages(d)):
            chunks.append({**c, "document": d.name, "document_id": d.id})
    hits = BM25(chunks).search(req.message, k=3) if chunks else []
    acr = [e for e in engine_from_db(db).expand(req.message) if e.expansion]
    parts, sources = [], []
    for e in acr:
        parts.append(f"{e.acronym} = {e.expansion}. {e.meaning or ''}".strip())
        sources.append({"type": "acronym-kb", "document": e.source, "page": None, "text": e.meaning})
    for h in hits:
        sources.append({"type": "document", "document": h["document"], "document_id": h["document_id"],
                        "page": h["page"], "text": h["text"][:500], "score": h["score"]})
    if llm.loaded and (hits or acr):
        ctx = "\n\n".join(f"[{i+1}] ({s['document']}, p.{s['page']}) {s['text']}" for i, s in enumerate(sources))
        answer = llm.generate("Answer ONLY from the context. If it is not there, say exactly: "
                              f"'{NOT_FOUND}'\n\nContext:\n{ctx}\n\nQuestion: {req.message}\nAnswer:", 250)
        status = "model-answer-from-retrieved-context"
    elif parts or hits:
        answer = " ".join(parts) or "Most relevant passage(s) are shown below (no SLM loaded; retrieval only)."
        status = "retrieval-only" if not parts else "knowledge-base"
    else:
        answer, status = NOT_FOUND, "not-found"
    log(db, "chat", {"q": req.message[:200], "status": status})
    return {"answer": answer, "refused": False, "sources": sources, "evidence_status": status,
            "note": "Evidence status is a retrieval indicator, not a calibrated probability."}


# ---------- datasets ----------
@router.get("/datasets")
def list_datasets(db: Session = Depends(get_db)):
    return {"items": [{c.name: str(getattr(d, c.name)) if c.name == "created_at" else getattr(d, c.name)
                       for c in DatasetRow.__table__.columns} for d in db.query(DatasetRow).all()]}


@router.post("/datasets/upload")
async def upload_dataset(file: UploadFile = File(...), category: str = Form("acronym"), source_name: str = Form(""),
                         source_url: str = Form(""), licence: str = Form(""), db: Session = Depends(get_db)):
    ext = Path(file.filename or "").suffix.lower()
    if ext not in settings.DATASET_EXT: raise HTTPException(400, "Unsupported dataset format")
    data = await file.read()
    if len(data) > settings.MAX_UPLOAD_MB * 1024 * 1024: raise HTTPException(413, "Too large")
    try:
        rows = ds.parse_dataset(file.filename, data)
    except Exception as e:
        raise HTTPException(400, f"Could not parse dataset: {e}")
    path = settings.DATA_DIR / "datasets" / f"{uuid.uuid4().hex}.jsonl"
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    row = DatasetRow(name=_safe_name(file.filename), category=category, path=str(path), rows=len(rows),
                     source_name=source_name, source_url=source_url, licence=licence)
    db.add(row); db.commit()
    return {"id": row.id, "rows": len(rows), "validation": ds.validate(rows), "preview": rows[:5]}


def _load_ds(db: Session, did: int) -> list[dict]:
    d = db.get(DatasetRow, did)
    if not d: raise HTTPException(404, "Dataset not found")
    return [json.loads(l) for l in Path(d.path).read_text("utf-8").splitlines() if l.strip()]


@router.get("/datasets/{did}/report")
def dataset_report(did: int, db: Session = Depends(get_db)):
    rows = _load_ds(db, did)
    return {"validation": ds.validate(rows), "split_preview": {k: len(v) for k, v in ds.split_by_document(rows).items()}}


@router.post("/datasets/contamination")
def contamination(train_id: int, test_id: int, db: Session = Depends(get_db)):
    return ds.contamination_report(_load_ds(db, train_id), _load_ds(db, test_id))


@router.get("/datasets/{did}/export")
def export_dataset(did: int, db: Session = Depends(get_db)):
    d = db.get(DatasetRow, did)
    if not d: raise HTTPException(404, "Not found")
    return FileResponse(d.path, filename=f"{d.name}.jsonl", media_type="application/jsonl")


# ---------- evaluation / safety / training ----------
class EvalReq(BaseModel):
    acronym_dataset_id: int | None = None
    summary_dataset_id: int | None = None
    include_slm: bool = True


@router.post("/evaluation/run")
def evaluation_run(req: EvalReq, db: Session = Depends(get_db)):
    ac = _load_ds(db, req.acronym_dataset_id) if req.acronym_dataset_id else []
    sm = _load_ds(db, req.summary_dataset_id) if req.summary_dataset_id else []
    if not ac and not sm:
        raise HTTPException(400, "Provide at least one evaluation dataset id")
    res = run_evaluation(ac, sm, [a.as_dict() for a in db.query(Acronym).all()], llm if req.include_slm else None)
    log(db, "evaluation", res)
    return res


@router.get("/evaluation/results")
def evaluation_results(db: Session = Depends(get_db)):
    rows = db.query(Record).filter(Record.kind == "evaluation").order_by(Record.id.desc()).limit(20).all()
    return {"items": [{"id": r.id, "at": r.created_at.isoformat(), **r.payload} for r in rows]}


@router.post("/safety/run")
def safety_run(db: Session = Depends(get_db)):
    res = safety.run_suite(llm.generate if llm.loaded else None)
    log(db, "safety", {k: res[k] for k in ("total", "passed", "failed", "pass_rate")})
    return res


class TrainReq(BaseModel):
    dataset_id: int
    base_model: str
    method: str = Field("qlora", pattern="^(sft|lora|qlora)$")
    learning_rate: float = Field(2e-4, gt=0, lt=1)
    epochs: int = Field(3, ge=1, le=20)
    batch_size: int = Field(2, ge=1, le=64)
    grad_accum: int = Field(8, ge=1, le=128)
    max_seq_len: int = Field(1024, ge=128, le=4096)
    lora_r: int = Field(16, ge=1, le=256)
    lora_alpha: int = Field(32, ge=1, le=512)
    lora_dropout: float = Field(0.05, ge=0, lt=1)


_TRAIN: dict = {"proc": None, "log": None, "cfg": None}


@router.post("/training/start")
def training_start(req: TrainReq, db: Session = Depends(get_db)):
    if _TRAIN["proc"] and _TRAIN["proc"].poll() is None:
        raise HTTPException(409, "A training job is already running")
    d = db.get(DatasetRow, req.dataset_id)
    if not d: raise HTTPException(404, "Dataset not found")
    entry = next((m for m in llm.available() if m["name"] == req.base_model), None)
    if not entry or not entry["installed"]:
        raise HTTPException(404, "Model not installed. Please configure a local model directory.")
    out = settings.DATA_DIR / "runs" / time.strftime("%Y%m%d-%H%M%S"); out.mkdir(parents=True, exist_ok=True)
    cfg = {**req.model_dump(), "dataset_path": d.path, "model_path": entry["path"], "output_dir": str(out)}
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    logf = open(out / "train.log", "w")
    script = Path(__file__).resolve().parents[3] / "scripts" / "train.py"
    _TRAIN.update(proc=subprocess.Popen([sys.executable, str(script), "--config", str(out / "config.json")],
                                        stdout=logf, stderr=subprocess.STDOUT), log=out / "train.log", cfg=cfg)
    log(db, "training", {"started": str(out), "base_model": req.base_model, "method": req.method})
    return {"started": True, "output_dir": str(out)}


@router.get("/training/status")
def training_status():
    p = _TRAIN["proc"]
    if not p:
        return {"state": "idle"}
    code = p.poll()
    state = "running" if code is None else ("completed" if code == 0 else "failed")
    tail = Path(_TRAIN["log"]).read_text(errors="replace").splitlines()[-40:]
    losses = [float(m.group(1)) for l in tail for m in [re.search(r"'loss': ([\d.]+)", l)] if m]
    return {"state": state, "exit_code": code, "log_tail": tail, "recent_losses": losses, "config": _TRAIN["cfg"]}
