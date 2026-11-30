#!/usr/bin/env python3
"""Citation-claim faithfulness for one paper PDF.

  1) OCR (PaddleOCR-VL)  2) claim-reference pairs  3) cited full texts (download + OCR)
  4) top-5 evidence paragraphs  5) LLM judge AND NLI judge  6) evidence grounding rate

Example:
    python run_pipeline.py paper.pdf --output-dir runs/paper
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

from ccf.common import PipelineError, find_reference_file, log, write_json, write_jsonl
from ccf.evidence import DEFAULT_RETRIEVER, MIN_PARAGRAPH_CHARS, TOP_K, Retriever
from ccf.extract import build_pairs, extract
from ccf.judge import DEFAULT_LLM, DEFAULT_NLI, LLMJudge, NLIJudge, Verifier
from ccf.metrics import grounding_summary
from ccf.ocr import PdfOcr


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("pdf", type=Path, help="paper PDF to check")
    parser.add_argument("--output-dir", type=Path, help="default: runs/<pdf name>")
    ocr = parser.add_argument_group("OCR")
    ocr.add_argument("--ocr-backend", choices=["local", "api"], default="local",
                     help="local PaddleOCR-VL on GPU (default) or the PaddleOCR API")
    ocr.add_argument("--ocr-device", default="gpu:0", help="device for local OCR")
    ocr.add_argument("--force-ocr", action="store_true", help="redo OCR even if a result exists")
    pairs = parser.add_argument_group("claim-reference pairs")
    pairs.add_argument("--no-llm-markers", action="store_true",
                       help="do not use the LLM to recover irregular citation markers")
    pairs.add_argument("--marker-model", default=DEFAULT_LLM)
    refs = parser.add_argument_group("reference full text")
    refs.add_argument("--reference-pdf-dir", type=Path, help="local cited PDFs named <n>.pdf or <n>_*.pdf")
    refs.add_argument("--skip-download", action="store_true", help="use only local cited PDFs")
    refs.add_argument("--no-web-search", action="store_true", help="disable the OpenAI web-search fallback")
    refs.add_argument("--web-search-model", default=DEFAULT_LLM)
    judge = parser.add_argument_group("support judgment")
    judge.add_argument("--skip-judgment", action="store_true", help="stop after collecting full texts")
    judge.add_argument("--max-pairs", type=int, help="only judge the first N pairs (quick test)")
    judge.add_argument("--llm-model", default=DEFAULT_LLM)
    judge.add_argument("--retriever-model", default=DEFAULT_RETRIEVER)
    judge.add_argument("--nli-model", default=DEFAULT_NLI)
    judge.add_argument("--top-k", type=int, default=TOP_K)
    judge.add_argument("--min-paragraph-chars", type=int, default=MIN_PARAGRAPH_CHARS)
    judge.add_argument("--device", help="torch device for the retriever and NLI model (e.g. cuda:0)")
    judge.add_argument("--workers", type=int, default=8, help="parallel LLM requests")
    return parser.parse_args()


def collect_fulltexts(references, numbers, out: Path, args, ocr: PdfOcr) -> tuple[dict, list[dict]]:
    """Reference number -> OCR JSON of its full text, plus a log row per reference."""
    from ccf.download import ReferencePdfResolver

    resolver = None
    if not args.skip_download:
        resolver = ReferencePdfResolver(
            s2_api_key=os.getenv("SEMANTIC_SCHOLAR_API_KEY"),
            openalex_api_key=os.getenv("OPENALEX_API_KEY"),
            contact_email=os.getenv("SCHOLARLY_API_EMAIL"),
            web_search_model=None if args.no_web_search else args.web_search_model,
        )
    by_number = {ref["reference_number"]: ref for ref in references}
    ocr_dir, pdf_dir = out / "reference_ocr", out / "reference_pdf"
    found, logs = {}, []
    for index, number in enumerate(numbers, start=1):
        entry = {"reference_number": number, "status": "missing", "pdf_path": None, "source": None}
        ocr_json = find_reference_file(ocr_dir, number, ".json")
        pdf = find_reference_file(args.reference_pdf_dir, number, ".pdf") or find_reference_file(pdf_dir, number, ".pdf")
        if ocr_json is None and pdf is None and resolver is not None:
            log(f"  [{index}/{len(numbers)}] searching full text of reference {number}")
            result = resolver.resolve(by_number[number], pdf_dir / f"{number}.pdf")
            entry.update(status=result["status"], source=result["source"], url=result["url"])
            pdf = Path(result["pdf_path"]) if result["pdf_path"] else None
        if ocr_json is None and pdf is not None:
            try:
                ocr(pdf, ocr_dir / f"{number}.json")
                ocr_json = ocr_dir / f"{number}.json"
            except Exception as exc:  # noqa: BLE001 - this reference is counted as missing
                entry["status"] = f"ocr_failed: {exc}"[:200]
        if ocr_json is not None:
            found[number] = ocr_json
            if entry["status"] == "missing":
                entry["status"] = "local"
        entry["pdf_path"] = str(pdf) if pdf else None
        logs.append(entry)
    return found, logs


def main() -> int:
    args = parse_args()
    out = (args.output_dir or Path("runs") / args.pdf.stem).resolve()
    ocr = PdfOcr(backend=args.ocr_backend, device=args.ocr_device,
                 api_url=os.getenv("PADDLE_OCR_API_URL"), api_token=os.getenv("PADDLE_OCR_TOKEN"))

    log("[1/5] OCR")
    pages = ocr(args.pdf.resolve(), out / "ocr" / "document.json", force=args.force_ocr)

    log("[2/5] claim-reference pairs")
    references, sentences, citations = extract(pages)
    if not args.no_llm_markers and os.getenv("OPENAI_API_KEY"):
        from ccf.llm_markers import recover_markers

        citations += recover_markers(sentences, citations, references, model=args.marker_model, workers=args.workers)
    elif not args.no_llm_markers:
        log("  OPENAI_API_KEY is not set: irregular citation markers are not recovered")
    pairs = build_pairs(citations, references)
    write_jsonl(out / "citation" / "references.jsonl", references)
    write_jsonl(out / "citation" / "citations.jsonl", citations)
    write_jsonl(out / "citation" / "pairs.jsonl", pairs)
    if args.max_pairs:
        pairs = pairs[: args.max_pairs]
    summary = {
        "input_pdf": args.pdf.name,
        "pages": len(pages),
        "references": len(references),
        "sentences": len(sentences),
        "citation_markers": dict(Counter(c["status"] for c in citations)),
        "pairs": len(pairs),
    }
    log(f"  {len(references)} references, {summary['citation_markers']} citation markers, {len(pairs)} pairs")

    log("[3/5] reference full texts")
    numbers = sorted({pair["reference_number"] for pair in pairs})
    fulltexts, fulltext_log = collect_fulltexts(references, numbers, out, args, ocr)
    write_jsonl(out / "reference_pdf" / "download_log.jsonl", fulltext_log)
    summary["cited_references"] = len(numbers)
    summary["fulltext_available"] = len(fulltexts)
    summary["fulltext_status"] = dict(Counter(e["status"] for e in fulltext_log))
    if args.skip_judgment:
        write_json(out / "summary.json", summary)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0

    log("[4/5] evidence retrieval and [5/5] LLM + NLI judgment")
    verifier = Verifier(
        Retriever(args.retriever_model, device=args.device, min_chars=args.min_paragraph_chars),
        LLMJudge(args.llm_model),
        NLIJudge(args.nli_model, device=args.device),
        top_k=args.top_k,
        workers=args.workers,
    )
    rows = verifier.verify(pairs, lambda pair: fulltexts.get(pair["reference_number"]))
    write_jsonl(out / "grounding" / "grounding.jsonl", rows)
    write_jsonl(out / "grounding" / "supported.jsonl", [r for r in rows if r["label"] == "supported"])
    write_jsonl(out / "grounding" / "unsupported.jsonl", [r for r in rows if r["label"] == "unsupported"])
    summary["grounding"] = grounding_summary(rows)
    write_json(out / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except PipelineError as exc:
        log(f"ERROR: {exc}")
        sys.exit(1)
