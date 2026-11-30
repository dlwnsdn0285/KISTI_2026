"""Support judgment for claim-reference pairs (report Fig. 15 and Table 12).

* LLM judge (gpt-5.4-mini): reads the claim and the top-5 paragraphs at once and answers
  supported / contradiction / unrelated with a short reasoning.
* NLI judge (DeBERTa-v3-large-mnli-fever-anli-ling-wanli): premise = paragraph,
  hypothesis = claim; NLI supports the claim if any of the top-5 paragraphs is predicted
  'entailment' (highest-probability class, no extra threshold).
* Final label: supported only if the LLM says supported AND NLI supports; otherwise unsupported.
"""

from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Optional

from .common import log, openai_client, parse_json_object
from .evidence import TOP_K, Retriever

DEFAULT_LLM = "gpt-5.4-mini"
DEFAULT_NLI = "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli"
LLM_LABELS = ("supported", "contradiction", "unrelated")

LLM_SYSTEM_PROMPT = (
    "You are a rigorous scientific citation verifier.\n"
    "Judge if the provided paragraphs support the citing sentence.\n"
    "Labels:\n"
    "- 'supported': Evidence exists (default choice if any connection exists).\n"
    "- 'contradiction': Evidence conflicts with the sentence.\n"
    "- 'unrelated': Absolutely no evidence (zero contextual overlap).\n\n"
    "Return strictly in JSON format with 'label' and 'reasoning' keys."
)


def llm_user_prompt(sentence: str, paragraphs: list[dict]) -> str:
    joined = "\n\n".join(f"[{p['rank']}] {p['text']}" for p in paragraphs)
    return f"Sentence: {sentence}\n\nRetrieved Paragraphs:\n{joined}"


def combine(llm_label: str, nli_labels: list[str]) -> str:
    """Report Table 12: supported only when both judges support the claim."""
    nli_supported = any(label == "entailment" for label in nli_labels)
    return "supported" if llm_label == "supported" and nli_supported else "unsupported"


class LLMJudge:
    def __init__(self, model: str = DEFAULT_LLM, retries: int = 3, client=None) -> None:
        self.model = model
        self.retries = retries
        self.client = client or openai_client("the LLM judge")

    def __call__(self, sentence: str, paragraphs: list[dict]) -> dict:
        error = ""
        for _ in range(self.retries):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[{"role": "system", "content": LLM_SYSTEM_PROMPT},
                              {"role": "user", "content": llm_user_prompt(sentence, paragraphs)}],
                    response_format={"type": "json_object"},
                    temperature=0,
                )
                reply = parse_json_object(response.choices[0].message.content)
                label = str(reply.get("label", "")).strip().lower()
                if label in LLM_LABELS:
                    return {"label": label, "reasoning": str(reply.get("reasoning", "")).strip()}
                error = f"invalid label {label!r}"
            except Exception as exc:  # noqa: BLE001 - retried, then reported as 'error'
                error = f"{type(exc).__name__}: {exc}"
        return {"label": "error", "reasoning": error[:500]}


class NLIJudge:
    def __init__(self, model_name: str = DEFAULT_NLI, device: Optional[str] = None, batch_size: int = 16) -> None:
        from transformers import pipeline

        self.pipe = pipeline("text-classification", model=model_name, device=device)
        self.batch_size = batch_size

    def __call__(self, pairs: list[tuple]) -> list[dict]:
        """(premise paragraph, hypothesis claim) -> {'label', 'scores': {entailment, neutral, contradiction}}."""
        if not pairs:
            return []
        outputs = self.pipe([{"text": premise, "text_pair": hypothesis} for premise, hypothesis in pairs],
                            top_k=None, truncation=True, batch_size=self.batch_size)
        results = []
        for output in outputs:
            scores = {"entailment": 0.0, "neutral": 0.0, "contradiction": 0.0}
            for item in output if isinstance(output, list) else [output]:
                name = str(item["label"]).lower()
                key = "entailment" if "entail" in name else "contradiction" if "contrad" in name else "neutral"
                scores[key] = float(item["score"])
            results.append({"label": max(scores, key=scores.get),
                            "scores": {k: round(v, 4) for k, v in scores.items()}})
        return results


class Verifier:
    """Retrieval -> LLM judge + NLI judge -> combined label, for a list of claim-reference pairs."""

    def __init__(self, retriever: Retriever, llm: LLMJudge, nli: NLIJudge, top_k: int = TOP_K, workers: int = 8) -> None:
        self.retriever = retriever
        self.llm = llm
        self.nli = nli
        self.top_k = top_k
        self.workers = workers

    def verify(self, pairs: list[dict], ocr_of: Callable[[dict], Optional[Path]]) -> list[dict]:
        """`ocr_of(pair)` returns the cited paper's OCR JSON, or None if the full text is missing.

        Output rows add: status (evaluated / no_fulltext / no_paragraphs / error), reference_ocr,
        top5_paragraphs (with NLI scores), llm_label, nli_label and the final label.
        """
        rows = [dict(pair, status=None, reference_ocr=None, top5_paragraphs=[], llm_label=None,
                     nli_label=None, label=None) for pair in pairs]
        groups: dict[Path, list[int]] = defaultdict(list)
        for index, row in enumerate(rows):
            path = ocr_of(row)
            if path is None:
                row["status"] = "no_fulltext"
            else:
                row["reference_ocr"] = str(path)
                groups[Path(path)].append(index)

        log(f"  retrieval: {sum(map(len, groups.values()))} pairs over {len(groups)} cited papers")
        for path, indices in groups.items():
            try:
                found = self.retriever.search([rows[i]["sentence"] for i in indices], path, self.top_k)
            except Exception as exc:  # noqa: BLE001 - unreadable OCR file
                for i in indices:
                    rows[i].update(status="error", llm_label={"label": "error", "reasoning": str(exc)[:500]})
                continue
            for i, top in zip(indices, found):
                rows[i]["top5_paragraphs"] = top
                rows[i]["status"] = "evaluated" if top else "no_paragraphs"

        todo = [row for row in rows if row["status"] == "evaluated"]
        log(f"  NLI judge: {sum(len(r['top5_paragraphs']) for r in todo)} paragraph-claim pairs")
        flat = [(p["text"], row["sentence"]) for row in todo for p in row["top5_paragraphs"]]
        nli_out = iter(self.nli(flat))
        for row in todo:
            for paragraph in row["top5_paragraphs"]:
                result = next(nli_out)
                paragraph["nli_label"] = result["label"]
                paragraph["nli_scores"] = result["scores"]
            nli_labels = [p["nli_label"] for p in row["top5_paragraphs"]]
            row["nli_label"] = "supported" if "entailment" in nli_labels else "unsupported"

        log(f"  LLM judge: {len(todo)} pairs")
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            verdicts = list(pool.map(lambda r: self.llm(r["sentence"], r["top5_paragraphs"]), todo))
        for row, verdict in zip(todo, verdicts):
            row["llm_label"] = verdict
            if verdict["label"] == "error":
                row["status"] = "error"
            else:
                row["label"] = combine(verdict["label"], [p["nli_label"] for p in row["top5_paragraphs"]])
        return rows
