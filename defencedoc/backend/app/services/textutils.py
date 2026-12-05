import hashlib
import re
import unicodedata

_WORD = re.compile(r"\b[\w'-]+\b", re.UNICODE)
_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")
STOP = set("a an the of and or to in on for with by at from as is are was were be been this that these those it its into than which who whom has have had not no".split())


def words(text: str) -> list[str]:
    return _WORD.findall(text)


def word_count(text: str) -> int:
    return len(words(text))


def normalize(text: str) -> str:
    t = unicodedata.normalize("NFKC", text).lower()
    t = re.sub(r"\s+", " ", t)
    return re.sub(r"[^\w\s]", "", t).strip()


def sha256(data: bytes | str) -> str:
    if isinstance(data, str):
        data = data.encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def sentences(text: str) -> list[str]:
    parts = _SENT.split(re.sub(r"\s+", " ", text).strip())
    return [p.strip() for p in parts if p.strip()]


def content_tokens(text: str) -> list[str]:
    return [w for w in normalize(text).split() if w not in STOP]


def truncate_words(text: str, limit: int) -> str:
    """Truncate to <= limit words, preferring a sentence boundary."""
    toks = text.split()
    if len(toks) <= limit:
        return text.strip()
    cut = " ".join(toks[:limit])
    last = max(cut.rfind(". "), cut.rfind(".\n"))
    if cut.endswith("."):
        return cut
    if last > len(cut) * 0.5:
        return cut[: last + 1]
    return cut.rstrip(",;:") + "."
