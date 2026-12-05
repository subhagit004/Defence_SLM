"""Central configuration. All values can be overridden via environment / .env."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


class Settings:
    DATA_DIR = Path(_env("DD_DATA_DIR", str(ROOT / "backend" / "storage")))
    UPLOAD_DIR = DATA_DIR / "uploads"
    TEXT_DIR = DATA_DIR / "processed"
    DB_URL = _env("DD_DB_URL", f"sqlite:///{DATA_DIR / 'defencedoc.db'}")
    MODEL_DIR = Path(_env("DD_MODEL_DIR", str(ROOT / "models")))
    MODEL_NAME = _env("DD_MODEL_NAME", "Qwen2.5-1.5B-Instruct")
    QUANTIZATION = _env("DD_QUANTIZATION", "4bit")  # 4bit | 8bit | none
    MAX_UPLOAD_MB = int(_env("DD_MAX_UPLOAD_MB", "50"))
    ALLOWED_EXT = {".pdf", ".txt", ".docx"}
    DATASET_EXT = {".json", ".jsonl", ".csv", ".txt"}
    CORS_ORIGINS = _env("DD_CORS", "http://localhost:5173,http://127.0.0.1:5173").split(",")
    MAX_SUMMARY_WORDS = 120
    DEMO_MODE_WITHOUT_MODEL = True

    def ensure_dirs(self) -> None:
        for d in (self.DATA_DIR, self.UPLOAD_DIR, self.TEXT_DIR, self.DATA_DIR / "datasets", self.DATA_DIR / "eval"):
            d.mkdir(parents=True, exist_ok=True)


settings = Settings()
