"""PDF -> page-level markdown with PaddleOCR-VL (local GPU or the PaddleOCR layout-parsing API).

Every OCR result (citing paper and cited references) is stored in the same format:
    {"document": [{"page": 1, "content": "<markdown>"}, ...]}
"""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Optional

from .common import PipelineError, load_ocr_document, write_json


class PdfOcr:
    def __init__(
        self,
        backend: str = "local",
        device: str = "gpu:0",
        api_url: Optional[str] = None,
        api_token: Optional[str] = None,
        timeout: int = 600,
    ) -> None:
        if backend not in {"local", "api"}:
            raise PipelineError(f"unknown OCR backend: {backend}")
        self.backend = backend
        self.device = device
        self.api_url = api_url
        self.api_token = api_token
        self.timeout = timeout
        self._model = None

    def __call__(self, pdf: Path, out_json: Path, force: bool = False) -> list[dict]:
        """OCR `pdf` into `out_json` (an existing file is reused) and return its pages."""
        if out_json.is_file() and not force:
            return load_ocr_document(out_json)
        if not pdf.is_file():
            raise PipelineError(f"PDF not found: {pdf}")
        pages = self._api(pdf) if self.backend == "api" else self._local(pdf)
        if not any(page["content"].strip() for page in pages):
            raise PipelineError(f"OCR returned no text: {pdf}")
        write_json(out_json, {"document": pages})
        return pages

    # -- local PaddleOCR-VL -------------------------------------------------
    def _local(self, pdf: Path) -> list[dict]:
        try:
            from paddleocr import PaddleOCRVL
        except ImportError as exc:
            raise PipelineError(
                "local OCR needs paddlepaddle-gpu and paddleocr[doc-parser]; "
                "or use --ocr-backend api"
            ) from exc
        if self._model is None:
            self._model = PaddleOCRVL(device=self.device)
        pages = []
        for index, result in enumerate(self._model.predict(str(pdf)), start=1):
            to_markdown = getattr(result, "_to_markdown", None)
            info = to_markdown(pretty=False) if callable(to_markdown) else result.markdown
            pages.append({"page": index, "content": str(info.get("markdown_texts") or "")})
        return pages

    # -- PaddleOCR API ------------------------------------------------------
    def _api(self, pdf: Path) -> list[dict]:
        if not self.api_url or not self.api_token:
            raise PipelineError("API OCR needs PADDLE_OCR_API_URL and PADDLE_OCR_TOKEN")
        import requests

        payload = {
            "file": base64.b64encode(pdf.read_bytes()).decode("ascii"),
            "fileType": 0,  # PDF
            "useDocOrientationClassify": False,
            "useDocUnwarping": False,
            "useChartRecognition": False,
        }
        response = requests.post(
            self.api_url,
            json=payload,
            headers={"Authorization": f"token {self.api_token}"},
            timeout=self.timeout,
        )
        if response.status_code != 200:
            raise PipelineError(f"PaddleOCR API HTTP {response.status_code}: {response.text[:300]}")
        results = (response.json().get("result") or {}).get("layoutParsingResults") or []
        return [
            {"page": index, "content": str((item.get("markdown") or {}).get("text") or "")}
            for index, item in enumerate(results, start=1)
        ]
