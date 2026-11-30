"""LLM recovery of irregular citation markers that the rules in extract.py could not link.

Only sentences with an unlinked/ambiguous marker or a citation-like cue are sent to the LLM,
and a returned marker is accepted only if
  * its text appears verbatim in the sentence (no invented citations),
  * numeric marker: the numbers written in the marker equal the returned reference numbers,
  * author-year marker: each returned entry's first-author surname and year appear in the marker.
"""

from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor
from typing import Optional

from .common import fold, log, openai_client, parse_json_object
from .extract import NAME_TOKEN_RE, SUP_TO_ASCII, YEAR_RE, _overlaps, expand_numbers

DEFAULT_MARKER_MODEL = "gpt-5.4-mini"
NUMERIC_CUE = r"\[\s*\d|\$\s*\^|<sup>|[⁰¹²³⁴⁵⁶⁷⁸⁹]|\b(?:[Rr]efs?\.|[Rr]eferences?)\s*\d"
NUMERIC_CUE_RE = re.compile(NUMERIC_CUE)
CUE_RE = re.compile(
    rf"et\s+al\b|{NUMERIC_CUE}"
    r"|[(\[][^()\[\]]{0,80}\b(?:1[89]\d{2}|20[0-4]\d)[a-z]?\b[^()\[\]]{0,40}[)\]]"
)
SYSTEM_PROMPT = (
    "You find in-text citation markers in one sentence of a scientific paper and link them to "
    "the paper's reference list. Report only markers that are written in the sentence; never "
    "invent citations. Equation, figure, table and section numbers are not citations."
)
USER_TEMPLATE = """Sentence:
{sentence}

Reference list entries (number: text):
{entries}

Return JSON only: {{"citations": [{{"marker_text": "...", "reference_numbers": [1]}}]}}
- marker_text: the citation marker copied exactly as it appears in the sentence.
- reference_numbers: numbers written in a numeric marker (expand ranges such as 3-5), or the
  entry numbers above that an author-year marker refers to.
- Return {{"citations": []}} if the sentence contains no citation marker."""


def _marker_numbers(marker_text: str) -> list[int]:
    text = marker_text.translate(SUP_TO_ASCII)
    bodies = re.findall(r"\d{1,4}(?:\s*[,;\-–—−]\s*\d{1,4})*", text)
    numbers: list[int] = []
    for body in bodies:
        numbers.extend(expand_numbers(body))
    return list(dict.fromkeys(numbers))


def validate_marker(item: dict, sentence: str, by_number: dict, numbered: bool) -> Optional[dict]:
    """Return {'marker_text', 'marker_type', 'numbers'} if the LLM marker passes all checks."""
    marker = str(item.get("marker_text") or "")
    if len(marker.strip()) < 2 or marker not in sentence:
        return None
    try:
        numbers = sorted({int(n) for n in item.get("reference_numbers") or []})
    except (TypeError, ValueError):
        return None
    if not numbers or any(n not in by_number for n in numbers):
        return None
    years = [y.lower() for y in YEAR_RE.findall(marker)]
    words = {fold(t) for t in NAME_TOKEN_RE.findall(marker)}
    if years and words - {"", "ref", "refs", "et", "al", "and", "e.g", "eg", "see", "also", "cf"}:
        for number in numbers:  # author-year marker
            ref = by_number[number]
            if not ref["surnames"] or ref["surnames"][0] not in words:
                return None
            if not ref["year"] or ref["year"][:4] not in {y[:4] for y in years}:
                return None
        return {"marker_text": marker, "marker_type": "author_year", "numbers": numbers}
    if not numbered or set(_marker_numbers(marker)) != set(numbers):
        return None
    return {"marker_text": marker, "marker_type": "numeric", "numbers": numbers}


def _entries_for(sentence: str, references: list[dict], limit: int = 25) -> list[dict]:
    """Reference entries an author-year marker in this sentence could point to."""
    words = {fold(t) for t in NAME_TOKEN_RE.findall(sentence)}
    years = {y[:4] for y in YEAR_RE.findall(sentence)}
    picked = [ref for ref in references
              if (ref["surnames"] and ref["surnames"][0] in words)
              and (not years or not ref["year"] or ref["year"][:4] in years)]
    return picked[:limit]


def recover_markers(
    sentences: list[dict],
    citations: list[dict],
    references: list[dict],
    model: str = DEFAULT_MARKER_MODEL,
    workers: int = 8,
    max_sentences: int = 300,
    client=None,
) -> list[dict]:
    """Return new 'linked' citation records (source='llm') for irregular markers.

    Rule records that a recovered marker overlaps are re-labelled status='recovered'.
    """
    by_number = {ref["reference_number"]: ref for ref in references}
    numbered = any(ref["numbered"] for ref in references)
    by_sentence: dict[int, list[dict]] = {}
    for citation in citations:
        by_sentence.setdefault(citation["sentence_id"], []).append(citation)

    targets = []
    for sentence in sentences:
        found = by_sentence.get(sentence["sentence_id"], [])
        unresolved = [c for c in found if c["status"] != "linked"]
        if unresolved or (not found and CUE_RE.search(sentence["sentence"])):
            entries = _entries_for(sentence["sentence"], references)
            numeric_cue = bool(NUMERIC_CUE_RE.search(sentence["sentence"]))
            if entries or (numbered and numeric_cue):
                targets.append((sentence, entries))
    if not targets:
        return []
    if len(targets) > max_sentences:
        log(f"  LLM marker recovery: {len(targets)} candidate sentences, only the first {max_sentences} are sent")
        targets = targets[:max_sentences]
    client = client or openai_client("LLM marker recovery")

    def ask(target) -> list[dict]:
        sentence, entries = target
        listing = "\n".join(f"{ref['reference_number']}: {ref['text'][:300]}" for ref in entries) or "(numbered list)"
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[{"role": "system", "content": SYSTEM_PROMPT},
                          {"role": "user", "content": USER_TEMPLATE.format(sentence=sentence["sentence"], entries=listing)}],
                response_format={"type": "json_object"},
            )
            items = parse_json_object(response.choices[0].message.content).get("citations") or []
        except Exception as exc:  # noqa: BLE001 - a failed call only skips this sentence
            log(f"  LLM marker recovery failed for sentence {sentence['sentence_id']}: {exc}")
            return []
        return [item for item in items if isinstance(item, dict)]

    with ThreadPoolExecutor(max_workers=workers) as pool:
        replies = list(pool.map(ask, targets))

    new: list[dict] = []
    next_id = max((c["citation_id"] for c in citations), default=0) + 1
    for (sentence, _), items in zip(targets, replies):
        text = sentence["sentence"]
        taken = [tuple(c["span"]) for c in by_sentence.get(sentence["sentence_id"], []) if c["status"] == "linked"]
        for item in items:
            checked = validate_marker(item, text, by_number, numbered)
            if not checked:
                continue
            start = text.find(checked["marker_text"])
            span = (start, start + len(checked["marker_text"]))
            if _overlaps(*span, taken):
                continue
            taken.append(span)
            for old in by_sentence.get(sentence["sentence_id"], []):
                if old["status"] in {"unlinked", "ambiguous"} and _overlaps(*span, [tuple(old["span"])]):
                    old["status"] = "recovered"
            for number in checked["numbers"]:
                new.append({
                    "citation_id": next_id, "sentence_id": sentence["sentence_id"], "page": sentence["page"],
                    "sentence": text, "marker_text": checked["marker_text"], "marker_type": checked["marker_type"],
                    "source": "llm", "status": "linked", "reference_number": number,
                    "candidates": [number], "span": list(span),
                })
                next_id += 1
    return new
