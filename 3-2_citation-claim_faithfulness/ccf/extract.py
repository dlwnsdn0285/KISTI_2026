"""Claim-reference pairs from an OCR'd paper (report Fig. 16).

1. Split the OCR markdown at the References heading into body text and reference list.
2. Parse reference entries: numbered ([1], 1.) or author-year style.
3. Find citation markers in body sentences and link them to entries:
   - numeric: [3], [3, 5], [3-7] and superscripts ($ ^{3,5} $, <sup>3</sup>) -> reference number
   - author-year: (Smith et al., 2020; Lee 2019), Smith and Lee (2019) -> first-author surname + year
4. Build one (claim sentence, reference) pair for every reference cited in a sentence.

Markers the rules cannot link (unmatched, ambiguous, irregular) can be recovered afterwards
with an LLM (llm_markers.py); that step only accepts markers written verbatim in the sentence.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Optional

from .common import PipelineError, fold, normalize_space

# ---------------------------------------------------------------------------
# Patterns
# ---------------------------------------------------------------------------
REF_HEADER_RE = re.compile(
    r"^\s*(?:#{1,6}\s*)?[*_]*\s*(?:(?:\d+(?:\.\d+)*|[IVXLC]+)\.?\s+)?"
    r"(?:references?(?:\s+and\s+notes)?|reference\s+list|bibliography|works\s+cited|literature\s+cited)"
    r"\s*:?\s*[*_]*\s*$",
    re.IGNORECASE,
)
HEADING_RE = re.compile(r"^\s*#{1,6}\s+\S")
BODY_START_RE = re.compile(r"^\s*#{1,6}\s*(?:\d+\.?\s*)?(?:abstract|summary|introduction|background)\b", re.IGNORECASE)
APPENDIX_RE = re.compile(
    r"^\s*#{1,6}\s*(?:[A-Z]\.?\s+)?(?:appendix|appendices|supplementa|supporting\s+information|"
    r"figure\s+legends|figure\s+captions|tables?\b|figures?\b)",
    re.IGNORECASE,
)
NON_PROSE_PREFIXES = ("<", "$$", "|", "![")
# [12] Smith ... | (12) Smith ... | 12. Smith ... | 12) Smith ... | 12 Smith ...
NUMBERED_REF_RE = re.compile(
    r"^\s*(?:\[\s*(?P<a>\d{1,4})\s*\]|\(\s*(?P<b>\d{1,4})\s*\)|(?P<c>\d{1,4})[.)]|(?P<d>\d{1,4})(?=\s+[^\W\d_]))"
    r"\s*(?P<text>\S.*)$"
)

YEAR = r"(?:1[89]\d{2}|20[0-4]\d)[a-z]?"
YEAR_RE = re.compile(rf"(?<![\w/.\-]){YEAR}(?![\w])")
URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
DOI_RE = re.compile(r"\b10\.\d{4,9}/\S+", re.IGNORECASE)
ARXIV_ID_RE = re.compile(r"\b(?:arxiv\s*:?\s*)?\d{4}\.\d{4,5}(?:v\d+)?\b", re.IGNORECASE)

RANGE_DASHES = "\\-–—−‒"  # escaped for use inside [...]
NUM_LIST = rf"\d{{1,4}}(?:\s*[,;{RANGE_DASHES}]\s*\d{{1,4}})*"
NUMERIC_RE = re.compile(rf"\[\s*(?P<body>{NUM_LIST})\s*\]")
PAREN_NUMERIC_RE = re.compile(rf"\(\s*(?P<body>{NUM_LIST})\s*\)")
NOT_CITATION_BEFORE_RE = re.compile(
    r"(?:\b(?:eqs?|equations?|figs?|figures?|tables?|sections?|steps?|schemes?|chapters?|appendix|"
    r"models?|compounds?|reactions?|cases?|groups?|types?|stages?|phases?|items?|criteria|criterion|"
    r"questions?|hypothes[ie]s|lemmas?|theorems?|propert(?:y|ies)|rules?|conditions?|samples?|n|p|no)\.?"
    r"|[=<>±×%])\s*$",
    re.IGNORECASE,
)
ENUMERATION_BEFORE_RE = re.compile(r"(?:^|[:;,(]|\b(?:and|or|then|both|either|while|whereas)\b)\s*$", re.IGNORECASE)
SUP_DIGITS = "⁰¹²³⁴⁵⁶⁷⁸⁹"
SUP_TO_ASCII = str.maketrans(SUP_DIGITS + "⁻", "0123456789-")
SUPERSCRIPT_RE = re.compile(
    rf"\$\s*\^\s*\{{\s*\[?\s*(?P<latex>{NUM_LIST})\s*\]?\s*\}}\s*\$"
    rf"|<sup>\s*(?P<html>{NUM_LIST})\s*</sup>"
    rf"|(?P<uni>[{SUP_DIGITS}]+(?:[,⁻–][{SUP_DIGITS}]+)*)"
)
# Tokens before a superscript that indicate a unit or variable, not a citation (m², x², 10³).
UNIT_WORDS = {
    "m", "cm", "mm", "km", "nm", "um", "s", "ms", "min", "h", "g", "kg", "mg", "ug", "ng", "l", "ml",
    "dl", "ul", "nl", "mol", "mmol", "pa", "kpa", "mpa", "gpa", "j", "kj", "w", "kw", "v", "mv", "hz",
    "khz", "ft", "in", "r", "da", "kda",
}  # compared after fold(), so "µm"/"μl" become "m"/"l"

UPPER = "A-ZÀ-ÖØ-Þ"
LETTERS = "A-Za-zÀ-ÖØ-öø-ÿ'’\\-"
PARTICLE = r"(?:(?:[Vv]an|[Vv]on|[Dd]er|[Dd]en|[Dd]e|[Dd]el|[Dd]ella|[Dd]i|[Dd]a|[Dd]u|[Ll]e|[Ll]a|dos|das|ten|ter)\s+)"
NAME = rf"{PARTICLE}*[{UPPER}][{LETTERS}]+"
# Smith | Smith and Lee | Smith, Lee, & Kim | Smith et al.
AUTHORS = rf"{NAME}(?:(?:\s*,\s*{NAME})*\s*,?\s*(?:and|&)\s+{NAME}|\s+et\s+al\.?)?"
YEARS = rf"{YEAR}(?:\s*,\s*(?:{YEAR}|[a-z](?![\w.])))*"  # 2019a, b  (not "2019, p. 3")
PAREN_RE = re.compile(r"\(([^()]{4,400})\)")
UNIT_RE = re.compile(rf"(?P<authors>{AUTHORS})\s*,?\s*(?P<years>{YEARS})(?![\w])")
NARRATIVE_RE = re.compile(rf"(?P<authors>{AUTHORS})\s*\(\s*(?P<years>{YEARS})\s*\)")
LOOSE_ET_AL_RE = re.compile(rf"(?<![\w(])(?P<authors>{NAME}\s+et\s+al\.?),?\s*(?P<years>{YEARS})(?![\w])")
NAME_TOKEN_RE = re.compile(rf"[{LETTERS}]+")
# Capitalised words that precede a year but are not author names.
NOT_NAMES = {
    "january", "february", "march", "april", "may", "june", "july", "august", "september",
    "october", "november", "december", "spring", "summer", "fall", "autumn", "winter",
    "fig", "figure", "figures", "table", "tables", "section", "chapter", "appendix", "eq",
    "equation", "since", "until", "from", "after", "before", "during", "in", "by", "the", "this",
    "see", "version", "release", "covid", "sars", "ieee", "acm", "nips", "neurips", "icml", "iclr",
    "acl", "emnlp", "naacl", "coling", "cvpr", "iccv", "eccv", "aaai", "ijcai", "kdd", "sigir",
    "www", "isbn", "vol", "no", "pp", "ad", "bc", "ce", "bce", "ref", "refs",
}

# Words whose trailing period does not end a sentence.
ABBREVIATIONS = {
    "al", "e.g", "i.e", "eg", "ie", "fig", "figs", "eq", "eqs", "eqn", "ref", "refs", "no", "nos",
    "vol", "vols", "pp", "p", "cf", "vs", "approx", "ca", "resp", "sec", "secs", "ch", "chap",
    "tab", "dr", "prof", "mr", "mrs", "ms", "st", "jr", "sr", "inc", "ltd", "co", "corp", "dept",
    "univ", "suppl", "viz", "ed", "eds", "est", "op", "proc", "conf",
}
SENTENCE_END_RE = re.compile(
    r"[.!?][\"”’')\]]*"
    r"(?:\s?(?:\$\s*\^\s*\{[^{}]{1,40}\}\s*\$|<sup>[^<]{1,40}</sup>|[⁰¹²³⁴⁵⁶⁷⁸⁹][⁰¹²³⁴⁵⁶⁷⁸⁹,⁻–]*))?"
    r"\s+(?=[\"“'(\[]?[A-Z0-9])"
)


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def expand_numbers(body: str) -> list[int]:
    """'1, 3-5' -> [1, 3, 4, 5] (ranges longer than 100 are ignored)."""
    numbers: list[int] = []
    for token in re.split(r"\s*[,;]\s*", body.translate(SUP_TO_ASCII).strip()):
        bounds = re.fullmatch(rf"(\d+)\s*[{RANGE_DASHES}]\s*(\d+)", token)
        if bounds:
            start, end = int(bounds.group(1)), int(bounds.group(2))
            if start <= end and end - start <= 100:
                numbers.extend(range(start, end + 1))
        elif token.isdigit():
            numbers.append(int(token))
    return list(dict.fromkeys(numbers))


def split_years(text: str) -> list[str]:
    """'2019a, b' -> ['2019a', '2019b']; '2019, 2020' -> ['2019', '2020']."""
    years: list[str] = []
    for part in re.split(r"\s*,\s*", text.strip()):
        if re.fullmatch(YEAR, part):
            years.append(part.lower())
        elif re.fullmatch(r"[a-z]", part) and years:
            years.append(years[-1][:4] + part)
    return years


def reference_years(text: str) -> list[str]:
    clean = ARXIV_ID_RE.sub(" ", DOI_RE.sub(" ", URL_RE.sub(" ", text)))
    return [m.group(0).lower() for m in YEAR_RE.finditer(clean)]


def _surname(name: str) -> str:
    tokens = NAME_TOKEN_RE.findall(name)
    return fold(tokens[-1]) if tokens else ""


def reference_surnames(text: str) -> list[str]:
    """Folded author surnames at the start of a reference entry (first author first).

    APA/Harvard 'Smith, J. K., & Lee, M.' | Vancouver 'Smith JK, Lee M.' |
    initials first 'J. K. Smith and M. Lee' | full names 'John Smith and Mary Lee.'
    """
    clean = ARXIV_ID_RE.sub(" ", DOI_RE.sub(" ", URL_RE.sub(" ", text)))
    clean = re.sub(r"^\s*(?:\$\s*\^\s*\{[^{}]*\}\s*\$|[*†‡•·\-–—\"“]+)\s*", "", clean)  # "*Smith, J." (meta-analysis mark)
    year = YEAR_RE.search(clean)
    head = (clean[: year.start()] if year else clean[:200])[:300]
    apa = re.findall(rf"({NAME})\s*[,.]\s*(?:[{UPPER}]\.\s*-?\s*)+", head)  # also OCR'd "Edwards.F.A."
    if apa and head.lstrip().startswith(apa[0]):
        names = apa
    else:
        names = []
        for chunk in re.split(r",|;|&|\band\b", head):
            chunk = chunk.strip(" .:([{\"“'")
            if not chunk:
                continue
            match = (re.match(rf"({NAME})\s+[{UPPER}]{{1,3}}(?:\.?$|\.\s)", chunk)  # Smith JK / Smith J. Title
                     or re.match(rf"(?:[{UPPER}]\.\s*-?\s*)+({NAME})", chunk)  # J. K. Smith
                     or re.match(rf"(?:[{UPPER}](?:[{LETTERS}]+|\.)?\s+)+({NAME})(?![{LETTERS}.])", chunk)  # Tom B Brown
                     or re.fullmatch(rf"({NAME})", chunk))  # Smith
            if not match:
                break  # title or venue reached
            names.append(match.group(1))
            if len(names) >= 6 or chunk[match.end():].strip():
                break  # the title starts within this chunk
    return list(dict.fromkeys(s for s in map(_surname, names) if s))


def author_surnames(authors: str) -> list[str]:
    """'Smith and Lee' -> ['smith', 'lee']; 'Bakker, Demerouti, & Sanz-Vergel' -> [...]."""
    first = re.split(r"\s+et\s+al", authors)[0]
    parts = re.split(r"\s*(?:,\s*(?:and\s+|&\s*)?|\band\b|&)\s*", first)
    return [s for s in map(_surname, parts) if s]


def split_sentences(text: str) -> list[str]:
    sentences, start = [], 0
    for match in SENTENCE_END_RE.finditer(text):
        if text[match.start()] == ".":
            token = re.search(r"(\S+)\.$", text[start: match.start() + 1])
            word = token.group(1).lstrip("([\"“'") if token else ""
            if (
                word.lower() in ABBREVIATIONS
                or re.fullmatch(rf"[{UPPER}]", word)  # initial: "J. Smith"
                or re.fullmatch(r"(?:[A-Za-z]\.)+[A-Za-z]", word)  # "U.S", "e.g"
            ):
                continue
        sentence = text[start: match.end()].strip()
        if sentence:
            sentences.append(sentence)
        start = match.end()
    tail = text[start:].strip()
    if tail:
        sentences.append(tail)
    return sentences


# ---------------------------------------------------------------------------
# Document layout
# ---------------------------------------------------------------------------
def _lines(pages: list[dict]) -> list[tuple]:
    return [(page.get("page", i), line) for i, page in enumerate(pages, start=1)
            for line in str(page.get("content", "")).split("\n")]


def split_body_and_references(pages: list[dict]) -> tuple[list[tuple], list[tuple]]:
    rows = _lines(pages)
    for index, (_, line) in enumerate(rows):
        if REF_HEADER_RE.match(line):
            return rows[:index], rows[index + 1:]
    raise PipelineError("no References/Bibliography heading in the OCR text")


def body_blocks(rows: list[tuple]) -> list[dict]:
    """Prose paragraphs of the body; headings, tables, figures and equations are dropped."""
    blocks: list[dict] = []
    current: list[str] = []
    page = None

    def flush() -> None:
        nonlocal current
        text = normalize_space(" ".join(current))
        if text:
            blocks.append({"page": page, "text": text})
        current = []

    for row_page, line in rows:
        stripped = line.strip()
        if not stripped or HEADING_RE.match(stripped) or stripped.startswith(NON_PROSE_PREFIXES):
            flush()
            continue
        if not current:
            page = row_page
        current.append(stripped)
    flush()

    # Re-join a paragraph that continues on the next page.
    merged: list[dict] = []
    for block in blocks:
        previous = merged[-1] if merged else None
        if (previous and block["page"] != previous["page"]
                and not previous["text"].endswith((".", "!", "?", ":", "\"", "”"))
                and block["text"][:1].islower()):
            previous["text"] = f"{previous['text']} {block['text']}"
        else:
            merged.append(dict(block))
    return merged


def body_sentences(rows: list[tuple]) -> list[dict]:
    sentences = []
    for block in body_blocks(rows):
        for text in split_sentences(block["text"]):
            sentences.append({"sentence_id": len(sentences) + 1, "page": block["page"], "sentence": text})
    return sentences


# ---------------------------------------------------------------------------
# Reference list
# ---------------------------------------------------------------------------
def _numbered(line: str) -> Optional[tuple[int, str]]:
    """(number, entry text) if the line starts a numbered reference entry."""
    match = NUMBERED_REF_RE.match(line)
    if not match:
        return None
    number = int(match.group("a") or match.group("b") or match.group("c") or match.group("d"))
    if 1800 <= number <= 2049:  # "2019. Title" or "(2019) Title" starts with a year
        return None
    return number, match.group("text").strip()


def _looks_like_entry(line: str) -> bool:
    """Numbered entry, or 'Surname, X.' / 'Surname XY,' followed somewhere by a year."""
    if _numbered(line):
        return True
    return bool(reference_years(line)) and bool(
        re.match(rf"[{UPPER}][{LETTERS}]+(?:,|\s+[{UPPER}]{{1,3}}\b|\s+[{UPPER}]\.)", line))


def parse_references(rows: list[tuple]) -> list[dict]:
    blocks: list[dict] = []
    current: list[tuple] = []
    # After another heading (acknowledgements, a running page header, ...) skip lines until the
    # next line that looks like a reference entry; stop at an appendix/supplement heading.
    skipping = False

    def flush() -> None:
        nonlocal current
        text = normalize_space(" ".join(line for _, line in current))
        if text:
            blocks.append({"page": current[0][0], "text": text})
        current = []

    for page, line in rows:
        stripped = line.strip()
        if not stripped:
            flush()
            continue
        if REF_HEADER_RE.match(stripped) or re.match(r"^\s*#{1,6}.*\breferences?\b", stripped, re.IGNORECASE):
            flush()
            skipping = False
            continue
        if HEADING_RE.match(stripped) and not _numbered(stripped.lstrip("# ")):
            flush()
            if APPENDIX_RE.match(stripped) and blocks:
                break
            skipping = True
            continue
        if stripped.startswith(NON_PROSE_PREFIXES) or re.fullmatch(r"\d{1,4}", stripped):
            flush()  # tables, figures, page numbers
            continue
        if skipping:
            if not _looks_like_entry(stripped):
                continue
            skipping = False
        if current and page != current[-1][0] and current[-1][1].rstrip().endswith((".", ")", "]")):
            flush()
        if current and _numbered(stripped):
            flush()
        current.append((page, stripped))
    flush()

    # An unnumbered entry split by a column break: "Sebastian Borgeaud, ..., Jean-Baptiste" | "Lespiau, ... 2022."
    merged: list[dict] = []
    for block in blocks:
        previous = merged[-1] if merged else None
        if (previous and not _numbered(previous["text"]) and not _numbered(block["text"])
                and not reference_years(previous["text"]) and not previous["text"].endswith(".")):
            previous["text"] = f"{previous['text']} {block['text']}"
        else:
            merged.append(block)
    blocks = merged

    references: list[dict] = []
    used: set[int] = set()
    next_number = 1
    for block in blocks:
        numbered = _numbered(block["text"])
        explicit = numbered[0] if numbered else None
        text = numbered[1] if numbered else block["text"]
        years = reference_years(text)
        if explicit is None and not years:
            continue  # unnumbered text without a year is not a reference entry
        if explicit is not None and explicit not in used:
            number = explicit
        else:
            while next_number in used:
                next_number += 1
            number = next_number
        used.add(number)
        next_number = max(next_number, number + 1)
        references.append({
            "reference_number": number,
            "numbered": explicit is not None and number == explicit,
            "page": block["page"],
            "text": text,
            "year": years[0] if years else None,
            "years": list(dict.fromkeys(years)),
            "surnames": reference_surnames(text),
        })
    references.sort(key=lambda ref: ref["reference_number"])
    return references


# ---------------------------------------------------------------------------
# Citation markers
# ---------------------------------------------------------------------------
def _overlaps(start: int, end: int, spans: list[tuple]) -> bool:
    return any(start < s_end and end > s_start for s_start, s_end in spans)


def numeric_markers(sentence: str, parenthetical: bool = False) -> list[dict]:
    """[3], [3-5], superscript $ ^{3} $ and (optionally) parenthetical (3, 5) markers."""
    markers = []
    for match in NUMERIC_RE.finditer(sentence):
        markers.append({"marker_text": match.group(0), "marker_type": "numeric",
                        "numbers": expand_numbers(match.group("body")), "span": match.span()})
    words = re.findall(r"[A-Za-z][A-Za-z'\-]*", sentence)
    if len(words) >= 4 and sum(w[0].islower() for w in words) < 0.25 * len(words):
        words = None  # author list with affiliation superscripts: "Jane Doe $ ^{1,2} $, John Roe $ ^{3} $"
    for match in SUPERSCRIPT_RE.finditer(sentence if words is not None else ""):
        before = sentence[: match.start()].rstrip()
        previous = re.search(r"([^\s$]+)$", before)
        word = previous.group(1) if previous else ""
        if (not word or word[-1].isdigit() or word[-1] in "⁻⁺^" or fold(word) in UNIT_WORDS
                or re.fullmatch(r"[A-Za-z]", word)):
            continue  # exponent of a number, unit (min⁻¹, m²) or variable
        if sentence[match.end(): match.end() + 1].isupper():
            continue  # isotope or notation: $ ^{13} $C
        body = match.group("latex") or match.group("html") or match.group("uni")
        markers.append({"marker_text": match.group(0), "marker_type": "superscript",
                        "numbers": expand_numbers(body), "span": match.span()})
    if parenthetical:
        found = []
        for match in PAREN_NUMERIC_RE.finditer(sentence):
            before = sentence[: match.start()]
            if NOT_CITATION_BEFORE_RE.search(before):
                continue  # Eq. (3), Table (2), n = (5)
            list_position = bool(ENUMERATION_BEFORE_RE.search(before)) and sentence[match.end():].lstrip()[:1].isalpha()
            found.append({"marker_text": match.group(0), "marker_type": "parenthetical",
                          "numbers": expand_numbers(match.group("body")), "span": match.span(),
                          "list_position": list_position})
        singles = [m["numbers"][0] for m in found if len(m["numbers"]) == 1]
        enumeration = len(singles) >= 2 and singles == list(range(1, len(singles) + 1))
        for marker in found:
            # "...: (1) collect data, (2) ..." is an enumeration, not citations
            if marker.pop("list_position") or (enumeration and len(marker["numbers"]) == 1):
                continue
            markers.append(marker)
    return markers


def author_year_markers(sentence: str) -> list[dict]:
    markers: list[dict] = []
    taken: list[tuple] = []

    def add(authors: str, years: list[str], text: str, span: tuple) -> None:
        surnames = author_surnames(authors)
        if not surnames or surnames[0] in NOT_NAMES:
            return
        for year in years:
            markers.append({"marker_text": text, "marker_type": "author_year", "authors": authors,
                            "surnames": surnames, "et_al": bool(re.search(r"\bet\s+al", authors)),
                            "year": year, "span": span})

    # Smith et al. (2019), Smith and Lee (2019a, b)
    for match in NARRATIVE_RE.finditer(sentence):
        add(match.group("authors"), split_years(match.group("years")), match.group(0), match.span())
        taken.append(match.span())
    # (Smith et al., 2019; Lee & Kim 2020, 2021; e.g., Park, 2018)
    for group in PAREN_RE.finditer(sentence):
        if _overlaps(*group.span(), taken):
            continue
        last_authors = None
        offset = group.start(1)
        for part in re.finditer(r"[^;]+", group.group(1)):
            unit = part.group(0)
            found = UNIT_RE.search(unit)
            if found:
                last_authors = found.group("authors")
                span = (offset + part.start() + found.start(), offset + part.start() + found.end())
                add(last_authors, split_years(found.group("years")), found.group(0), span)
            elif last_authors and re.fullmatch(rf"\s*{YEARS}\s*", unit):
                span = (offset + part.start(), offset + part.end())
                add(last_authors, split_years(unit), unit.strip(), span)
        taken.append(group.span())
    # OCR-damaged groups: "Smith et al., 2019" without parentheses
    for match in LOOSE_ET_AL_RE.finditer(sentence):
        if not _overlaps(*match.span(), taken):
            add(match.group("authors"), split_years(match.group("years")), match.group(0), match.span())
    return markers


def link_author_year(marker: dict, references: list[dict]) -> list[int]:
    first = marker["surnames"][0]
    candidates = [ref for ref in references if ref["surnames"] and ref["surnames"][0] == first]
    if len(marker["surnames"]) > 1 and not marker["et_al"]:
        candidates = [ref for ref in candidates if marker["surnames"][1] in ref["surnames"]]
    year = marker["year"]
    tiers = (
        lambda ref: ref["year"] == year,
        lambda ref: bool(ref["year"]) and ref["year"][:4] == year[:4]
        and (len(ref["year"]) == 4 or len(year) == 4),
        lambda ref: year in ref["years"] or year[:4] in {y[:4] for y in ref["years"]},
    )
    for tier in tiers:
        matched = [ref for ref in candidates if tier(ref)]
        if len(matched) > 1:  # e.g. 'Evans and Surprenant' vs 'Evans, Derkach and Surprenant' (same year)
            n_cited = len(marker["surnames"])
            if marker["et_al"]:
                preferred = [ref for ref in matched if len(ref["surnames"]) >= 3]
            else:
                preferred = [ref for ref in matched if len(ref["surnames"]) == n_cited
                             and ref["surnames"][:n_cited] == marker["surnames"]]
            matched = preferred or matched
        if matched:
            return [ref["reference_number"] for ref in matched]
    return []


def extract_citations(sentences: list[dict], references: list[dict]) -> list[dict]:
    """Rule-based markers for every sentence, linked to reference numbers."""
    numbers = {ref["reference_number"] for ref in references}
    numbered = any(ref["numbered"] for ref in references)
    citations: list[dict] = []

    def record(sentence: dict, marker: dict, status: str, number=None, candidates=()):
        citations.append({
            "citation_id": len(citations) + 1,
            "sentence_id": sentence["sentence_id"],
            "page": sentence["page"],
            "sentence": sentence["sentence"],
            "marker_text": marker["marker_text"],
            "marker_type": marker["marker_type"],
            "source": "rule",
            "status": status,
            "reference_number": number,
            "candidates": list(candidates),
            "span": list(marker["span"]),
        })

    # A paper uses one numeric style. Count markers whose numbers are all reference numbers and
    # keep "(12)" or superscripts only if that style dominates; [12] is always a citation.
    # (In a [12]-style paper a superscript is a footnote, in a (12)-style paper a residue number.)
    styles = Counter()
    if numbered:
        for sentence in sentences:
            for marker in numeric_markers(sentence["sentence"], parenthetical=True):
                if set(marker["numbers"]) <= numbers:
                    styles[marker["marker_type"]] += 1
    use_parenthetical = styles["parenthetical"] > max(styles["numeric"], styles["superscript"])
    use_superscript = styles["superscript"] > 0 and styles["superscript"] >= max(styles["numeric"], styles["parenthetical"])
    largest = max(numbers, default=0)

    for sentence in sentences:
        text = sentence["sentence"]
        spans: list[tuple] = []
        if numbered:
            for marker in numeric_markers(text, parenthetical=use_parenthetical):
                kind = marker["marker_type"]
                if kind == "superscript" and (not use_superscript or max(marker["numbers"]) > 1.5 * largest + 5):
                    continue  # residue numbers, footnotes, ... rather than citations
                if kind == "parenthetical" and not set(marker["numbers"]) <= numbers:
                    continue  # (25) that is not a reference number is a quantity, not a citation
                spans.append(marker["span"])
                for number in marker["numbers"]:
                    record(sentence, marker, "linked" if number in numbers else "unlinked",
                           number if number in numbers else None, [number])
        for marker in author_year_markers(text):
            if _overlaps(*marker["span"], spans):
                continue
            matched = link_author_year(marker, references)
            if len(matched) == 1:
                record(sentence, marker, "linked", matched[0], matched)
            else:
                record(sentence, marker, "ambiguous" if matched else "unlinked", None, matched)
    return citations


def build_pairs(citations: list[dict], references: list[dict]) -> list[dict]:
    """One (claim sentence, reference) pair per reference cited in a sentence."""
    by_number = {ref["reference_number"]: ref for ref in references}
    pairs: dict[tuple, dict] = {}
    for citation in citations:
        number = citation["reference_number"]
        if citation["status"] != "linked" or number not in by_number:
            continue
        key = (citation["sentence_id"], number)
        if key not in pairs:
            pairs[key] = {
                "pair_id": f"s{citation['sentence_id']}-r{number}",
                "sentence_id": citation["sentence_id"],
                "page": citation["page"],
                "sentence": citation["sentence"],
                "reference_number": number,
                "reference_text": by_number[number]["text"],
                "marker_text": citation["marker_text"],
                "markers": [citation["marker_text"]],
            }
        elif citation["marker_text"] not in pairs[key]["markers"]:
            pairs[key]["markers"].append(citation["marker_text"])
    return list(pairs.values())


def extract(pages: list[dict]) -> tuple[list[dict], list[dict], list[dict]]:
    """OCR pages -> (references, body sentences, rule-based citations)."""
    body_rows, reference_rows = split_body_and_references(pages)
    references = parse_references(reference_rows)
    if not references:
        raise PipelineError("a References heading was found but no entries could be parsed")
    # Start the body at an Abstract/Introduction heading on the first two pages, so that
    # affiliation superscripts in the author block are not read as citations.
    first_pages = list(dict.fromkeys(page for page, _ in body_rows))[:2]
    start = next((i for i, (page, line) in enumerate(body_rows)
                  if page in first_pages and BODY_START_RE.match(line)), 0)
    sentences = body_sentences(body_rows[start:])
    return references, sentences, extract_citations(sentences, references)
