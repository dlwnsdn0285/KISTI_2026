"""Shared helpers: logging, JSON/JSONL I/O, OCR files, LLM replies."""

from __future__ import annotations

import json
import os
import re
import sys
import tempfile
import unicodedata
from pathlib import Path
from typing import Any, Iterable, Optional


class PipelineError(RuntimeError):
    """A pipeline stage cannot continue safely."""


def log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def normalize_space(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def fold(text: str) -> str:
    """Lower-case ASCII form used to compare author surnames (e.g. 'Müller' -> 'muller')."""
    value = unicodedata.normalize("NFKD", text or "")
    value = "".join(ch for ch in value if not unicodedata.combining(ch))
    return re.sub(r"[^a-z\-]", "", value.lower())


# ---------------------------------------------------------------------------
# Files
# ---------------------------------------------------------------------------
def _atomic_write(path: Path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def write_json(path: Path, value: Any) -> None:
    _atomic_write(path, json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    _atomic_write(path, "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def load_ocr_document(path: Path) -> list[dict]:
    """Read an OCR file: {"document": [{"page": 1, "content": "<markdown>"}, ...]}."""
    try:
        value = read_json(path)
    except (OSError, json.JSONDecodeError) as exc:
        raise PipelineError(f"cannot read OCR JSON {path}: {exc}") from exc
    pages = value.get("document") if isinstance(value, dict) else None
    if not isinstance(pages, list):
        raise PipelineError(f"OCR JSON has no 'document' list: {path}")
    return [
        {"page": page.get("page", index), "content": str(page.get("content") or "")}
        for index, page in enumerate(pages, start=1)
        if isinstance(page, dict)
    ]


def find_reference_file(directory: Optional[Path], number: int, suffix: str) -> Optional[Path]:
    """Find '<n><suffix>' or '<n>_<anything><suffix>' (largest file first)."""
    if directory is None or not Path(directory).is_dir():
        return None
    found = {p for pattern in (f"{number}{suffix}", f"{number}_*{suffix}")
             for p in Path(directory).glob(pattern) if p.is_file()}
    if not found:
        return None
    return sorted(found, key=lambda p: (p.stat().st_size, p.name), reverse=True)[0]


# ---------------------------------------------------------------------------
# LLM helpers
# ---------------------------------------------------------------------------
def parse_json_object(text: str) -> dict:
    """Parse the JSON object in an LLM reply (tolerates code fences and surrounding text)."""
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", (text or "").strip(), flags=re.IGNORECASE)
    try:
        value = json.loads(cleaned)
    except json.JSONDecodeError:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start < 0 or end <= start:
            raise ValueError("no JSON object in the LLM reply") from None
        value = json.loads(cleaned[start:end + 1])
    if not isinstance(value, dict):
        raise ValueError("the LLM reply is not a JSON object")
    return value


def openai_client(purpose: str):
    """OpenAI client from OPENAI_API_KEY (OPENAI_BASE_URL is honoured by the SDK)."""
    if not os.getenv("OPENAI_API_KEY"):
        raise PipelineError(f"OPENAI_API_KEY is required for {purpose}")
    from openai import OpenAI

    return OpenAI()
