#!/usr/bin/env python3
"""Support judgment for prepared claim-reference pairs (no OCR or citation extraction).

Input rows need 'sentence' and 'reference_number' (or 'refNo'); other fields are kept.
The cited paper of reference n is read from <reference-ocr-dir>/<n>.json or <n>_*.json.

Example (one survey of the experiment data):
    python run_grounding.py --pairs survey/citations.jsonl \
        --reference-ocr-dir survey/reference_ocr --output-dir runs/survey
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from ccf.common import PipelineError, find_reference_file, log, read_jsonl, write_json, write_jsonl
from ccf.evidence import DEFAULT_RETRIEVER, MIN_PARAGRAPH_CHARS, TOP_K, Retriever
from ccf.judge import DEFAULT_LLM, DEFAULT_NLI, LLMJudge, NLIJudge, Verifier
from ccf.metrics import grounding_summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pairs", type=Path, required=True, help="JSONL of claim-reference pairs")
    parser.add_argument("--reference-ocr-dir", type=Path, required=True, help="OCR JSON of the cited papers")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-pairs", type=int, help="only judge the first N pairs (quick test)")
    parser.add_argument("--llm-model", default=DEFAULT_LLM)
    parser.add_argument("--retriever-model", default=DEFAULT_RETRIEVER)
    parser.add_argument("--nli-model", default=DEFAULT_NLI)
    parser.add_argument("--top-k", type=int, default=TOP_K)
    parser.add_argument("--min-paragraph-chars", type=int, default=MIN_PARAGRAPH_CHARS)
    parser.add_argument("--device", help="torch device for the retriever and NLI model (e.g. cuda:0)")
    parser.add_argument("--workers", type=int, default=8, help="parallel LLM requests")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    pairs = []
    for row in read_jsonl(args.pairs):
        number = row.get("reference_number", row.get("refNo"))
        if not str(row.get("sentence") or "").strip() or number is None:
            raise PipelineError(f"every pair needs 'sentence' and 'reference_number' (or 'refNo'): {row}")
        pairs.append(dict(row, reference_number=int(number)))
    if args.max_pairs:
        pairs = pairs[: args.max_pairs]
    log(f"{len(pairs)} pairs from {args.pairs}")

    verifier = Verifier(
        Retriever(args.retriever_model, device=args.device, min_chars=args.min_paragraph_chars),
        LLMJudge(args.llm_model),
        NLIJudge(args.nli_model, device=args.device),
        top_k=args.top_k,
        workers=args.workers,
    )
    rows = verifier.verify(pairs, lambda pair: find_reference_file(args.reference_ocr_dir, pair["reference_number"], ".json"))
    out = args.output_dir
    write_jsonl(out / "grounding.jsonl", rows)
    write_jsonl(out / "supported.jsonl", [r for r in rows if r["label"] == "supported"])
    write_jsonl(out / "unsupported.jsonl", [r for r in rows if r["label"] == "unsupported"])
    summary = grounding_summary(rows)
    write_json(out / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except PipelineError as exc:
        log(f"ERROR: {exc}")
        sys.exit(1)
