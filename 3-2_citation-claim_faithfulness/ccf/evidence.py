"""Evidence candidates: split the cited paper into paragraphs and retrieve the top-5 (report Fig. 17).

Paragraphs are the lines of the reference OCR markdown that have at least 400 characters
(PaddleOCR-VL writes one text block per line). The claim sentence and every paragraph are
embedded with BAAI/bge-large-en-v1.5 (the query gets the bge retrieval instruction) and ranked
by cosine similarity.
"""

from __future__ import annotations

import re
from collections import OrderedDict
from pathlib import Path
from typing import Optional

from .common import load_ocr_document

DEFAULT_RETRIEVER = "BAAI/bge-large-en-v1.5"
QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "
MIN_PARAGRAPH_CHARS = 400
TOP_K = 5


def load_paragraphs(ocr_json: Path, min_chars: int = MIN_PARAGRAPH_CHARS) -> list[str]:
    paragraphs = []
    for page in load_ocr_document(ocr_json):
        for line in page["content"].split("\n"):
            line = line.strip()
            if len(line) >= min_chars:
                paragraphs.append(re.sub(r"\s+", " ", line))
    return paragraphs


class Retriever:
    def __init__(
        self,
        model_name: str = DEFAULT_RETRIEVER,
        device: Optional[str] = None,
        query_instruction: str = QUERY_INSTRUCTION,
        min_chars: int = MIN_PARAGRAPH_CHARS,
        cache_size: int = 64,
    ) -> None:
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name, device=device)
        self.query_instruction = query_instruction
        self.min_chars = min_chars
        self.cache_size = cache_size
        self._cache: OrderedDict = OrderedDict()

    def document(self, ocr_json: Path):
        """(paragraphs, embeddings) of one cited paper, cached."""
        key = str(ocr_json)
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        paragraphs = load_paragraphs(ocr_json, self.min_chars)
        embeddings = (self.model.encode(paragraphs, convert_to_tensor=True, show_progress_bar=False)
                      if paragraphs else None)
        self._cache[key] = (paragraphs, embeddings)
        if len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)
        return paragraphs, embeddings

    def search(self, sentences: list[str], ocr_json: Path, k: int = TOP_K) -> list[list[dict]]:
        """Top-k paragraphs of `ocr_json` for each sentence: [{'rank', 'text', 'retrieval_score'}]."""
        from sentence_transformers import util

        paragraphs, embeddings = self.document(ocr_json)
        if not paragraphs:
            return [[] for _ in sentences]
        queries = self.model.encode([self.query_instruction + s for s in sentences],
                                    convert_to_tensor=True, show_progress_bar=False)
        scores = util.cos_sim(queries, embeddings).cpu().numpy()
        results = []
        for row in scores:
            order = row.argsort()[::-1][:k]
            results.append([{"rank": rank, "text": paragraphs[i], "retrieval_score": round(float(row[i]), 4)}
                            for rank, i in enumerate(order, start=1)])
        return results
