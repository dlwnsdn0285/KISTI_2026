#!/usr/bin/env python3
"""Compare automatic judgments with human labels (report Tables 13 and 14).

Input: grounding rows (output of run_pipeline.py / run_grounding.py) with
  human_label  : adjudicated (consensus) label, 'supported' or 'unsupported'
  human_labels : optional list of the individual annotators' labels

Example:
    python evaluate.py --input labeled.jsonl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ccf.common import read_jsonl, write_json
from ccf.metrics import binary_scores, fleiss_kappa, pairwise_agreement


def to_binary(label) -> str:
    return "supported" if str(label).strip().lower() == "supported" else "unsupported"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, help="optional JSON file for the scores")
    args = parser.parse_args()

    rows = [r for r in read_jsonl(args.input) if r.get("human_label") and r.get("label")]
    gold = [to_binary(r["human_label"]) for r in rows]
    systems = {
        "LLM only": [to_binary((r.get("llm_label") or {}).get("label")) for r in rows],
        "NLI only": [to_binary(r.get("nli_label")) for r in rows],
        "LLM + NLI": [to_binary(r["label"]) for r in rows],
    }
    result = {"items": len(rows), "human_supported": gold.count("supported"),
              "human_unsupported": gold.count("unsupported"),
              "systems": {name: binary_scores(gold, pred) for name, pred in systems.items()}}
    ratings = [[to_binary(x) for x in r["human_labels"]] for r in rows if r.get("human_labels")]
    if ratings:
        result["annotators"] = {"pairwise_agreement": pairwise_agreement(ratings), "fleiss_kappa": fleiss_kappa(ratings)}

    def fmt(value) -> str:
        return "-" if value is None else f"{value:.3f}"

    print(f"{result['items']} items (human: {result['human_supported']} supported, "
          f"{result['human_unsupported']} unsupported)")
    print(f"{'system':<10} {'support_prec':>12} {'false_support':>13} {'accuracy':>9} {'macro_f1':>9} {'kappa':>7}")
    for name, s in result["systems"].items():
        print(f"{name:<10} {fmt(s['support_precision']):>12} {fmt(s['false_support_rate']):>13} "
              f"{fmt(s['accuracy']):>9} {fmt(s['macro_f1']):>9} {fmt(s['cohen_kappa']):>7}")
    if ratings:
        print(f"annotators: pairwise agreement {fmt(result['annotators']['pairwise_agreement'])}, "
              f"Fleiss' kappa {fmt(result['annotators']['fleiss_kappa'])}")
    if args.output:
        write_json(args.output, result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
