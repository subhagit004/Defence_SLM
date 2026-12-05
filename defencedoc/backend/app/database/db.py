import json
from datetime import datetime
from pathlib import Path

from sqlalchemy import JSON, Boolean, Column, DateTime, Float, Integer, String, Text, create_engine
from sqlalchemy.orm import declarative_base, sessionmaker

from ..core.config import settings

settings.ensure_dirs()
engine = create_engine(settings.DB_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)
Base = declarative_base()


class Document(Base):
    __tablename__ = "documents"
    id = Column(Integer, primary_key=True)
    name = Column(String(255), nullable=False)
    file_type = Column(String(10))
    stored_path = Column(String(500))
    text_path = Column(String(500))
    source_org = Column(String(255))
    publication_date = Column(String(40))
    download_date = Column(String(40))
    licence = Column(String(255))
    size_bytes = Column(Integer)
    page_count = Column(Integer)
    content_hash = Column(String(64), index=True)
    file_hash = Column(String(64), index=True)
    method = Column(String(40))
    status = Column(String(20), default="uploaded")  # uploaded|processed|failed
    error = Column(Text)
    cleaning = Column(JSON)
    created_at = Column(DateTime, default=datetime.utcnow)
    processed_at = Column(DateTime)


class Acronym(Base):
    __tablename__ = "acronyms"
    id = Column(Integer, primary_key=True)
    acronym = Column(String(20), index=True, nullable=False)
    expansion = Column(String(255), nullable=False)
    meaning = Column(Text)
    keywords = Column(JSON, default=list)
    domain = Column(Boolean, default=True)
    source = Column(String(255))

    def as_dict(self):
        return {"id": self.id, "acronym": self.acronym, "expansion": self.expansion, "meaning": self.meaning,
                "keywords": self.keywords or [], "domain": self.domain, "source": self.source}


class Record(Base):
    """Generic activity/result log: summaries, acronym queries, chats, eval/safety/training runs."""
    __tablename__ = "records"
    id = Column(Integer, primary_key=True)
    kind = Column(String(30), index=True)
    payload = Column(JSON)
    created_at = Column(DateTime, default=datetime.utcnow)


class DatasetRow(Base):
    __tablename__ = "datasets"
    id = Column(Integer, primary_key=True)
    name = Column(String(255))
    category = Column(String(40))
    path = Column(String(500))
    rows = Column(Integer)
    source_name = Column(String(255))
    source_url = Column(String(500))
    licence = Column(String(255))
    created_at = Column(DateTime, default=datetime.utcnow)


def init_db():
    Base.metadata.create_all(engine)
    with SessionLocal() as s:
        if s.query(Acronym).count() == 0:
            seed = json.loads((Path(__file__).resolve().parents[1] / "data" / "acronyms_seed.json").read_text("utf-8"))
            s.add_all(Acronym(**e) for e in seed)
            s.commit()


def log(db, kind: str, payload: dict):
    db.add(Record(kind=kind, payload=payload))
    db.commit()
