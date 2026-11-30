"""Find and download a publicly accessible full-text PDF for each linked reference.

Search order (stops at the first real PDF):
  1. DOI / arXiv identifiers written in the reference entry
  2. Semantic Scholar, OpenAlex and Crossref title search (title-match score >= 0.70)
  3. Unpaywall open-access locations for every DOI found on the way
  4. PDF links on public landing pages
  5. OpenAI web search as the final fallback (optional)
A download is kept only if the response starts with the PDF signature. Sci-Hub is not used.
"""

from __future__ import annotations

import os
import re
import tempfile
import time
from pathlib import Path
from typing import Any, Optional
from urllib.parse import quote, urljoin

from .common import log, normalize_space, parse_json_object
from .extract import ARXIV_ID_RE, DOI_RE, YEAR_RE

S2_SEARCH = "https://api.semanticscholar.org/graph/v1/paper/search"
S2_PAPER = "https://api.semanticscholar.org/graph/v1/paper"
S2_FIELDS = "title,year,openAccessPdf,externalIds"
OPENALEX_WORKS = "https://api.openalex.org/works"
CROSSREF_WORKS = "https://api.crossref.org/works"
UNPAYWALL = "https://api.unpaywall.org/v2"
DEFAULT_WEB_SEARCH_MODEL = "gpt-5.4-mini"

WEB_SEARCH_PROMPT = """Search the web for the scholarly work described by this reference:

{reference}

Find only legitimate, publicly accessible full-text locations (author manuscript, institutional
repository, preprint server, PubMed Central, open-access publisher copy). Do not use Sci-Hub or
other access-control bypass sites. Check the title, authors and year before answering.

Return JSON only:
{{"matched_title": "title or null", "publication_year": "year or null", "doi": "DOI or null",
  "arxiv_id": "arXiv id or null", "pdf_urls": ["direct PDF URL"], "landing_page_urls": ["URL"]}}"""


# ---------------------------------------------------------------------------
# Bibliographic matching
# ---------------------------------------------------------------------------
def _norm(text: str) -> str:
    text = re.sub(r"https?://\S+", " ", text or "", flags=re.IGNORECASE)
    return normalize_space(re.sub(r"[^A-Za-z0-9]+", " ", text).lower())


def extract_doi(text: str) -> Optional[str]:
    match = DOI_RE.search(text or "")
    return match.group(0).rstrip(".,;:)]}") if match else None


def extract_arxiv_id(text: str) -> Optional[str]:
    match = re.search(r"(?:arxiv\s*:\s*|arxiv\.org/(?:abs|pdf)/)(\d{4}\.\d{4,5}(?:v\d+)?)", text or "", re.IGNORECASE)
    return match.group(1) if match else None


def title_query(reference_text: str) -> str:
    """Title-like search query from an unstructured reference entry."""
    text = normalize_space(reference_text)
    quoted = re.search(r"[\"“](.{12,300}?)[\"”]", text)
    if quoted:
        return quoted.group(1).strip(" ,.")
    year = YEAR_RE.search(text)
    if year:  # "Authors (2019). Title. Venue" / "Authors. 2019. Title. Venue"
        after = text[year.end():].lstrip(" .,:;()[]")
        clause = re.split(r"\.\s+(?=[A-Z])", after, maxsplit=1)[0].strip()
        if len(clause) >= 12 and len(clause.split()) >= 3:
            return clause[:300]
    clauses, start = [], 0  # "Authors. Title. Venue, year." (skip periods after initials)
    for boundary in re.finditer(r"\.\s+", text):
        previous = re.search(r"([A-Za-zÀ-ÿ]+)$", text[: boundary.start()])
        if previous and len(previous.group(1)) == 1:
            continue
        clause = text[start: boundary.start()].strip(" .")
        if clause:
            clauses.append(clause)
        start = boundary.end()
    if len(clauses) >= 2 and len(clauses[1]) >= 12 and len(clauses[1].split()) >= 3:
        return clauses[1][:300]
    return normalize_space(ARXIV_ID_RE.sub(" ", DOI_RE.sub(" ", re.sub(r"https?://\S+", " ", text))))[:300]


def match_score(reference: dict, title: str, year: Any = None) -> float:
    """How well a catalogue title matches the unstructured reference entry (0-1)."""
    ref_norm, title_norm = _norm(reference.get("text", "")), _norm(title)
    title_tokens = title_norm.split()
    if not ref_norm or len(title_tokens) < 3:
        return 0.0
    if title_norm in ref_norm:
        score = 1.0
    else:
        ref_tokens = set(ref_norm.split())
        overlap = len(set(title_tokens) & ref_tokens)
        score = 0.85 * overlap / len(set(title_tokens)) + 0.15 * overlap / len(set(title_tokens) | ref_tokens)
    ref_year, cand_year = str(reference.get("year") or "")[:4], str(year or "")[:4]
    if ref_year.isdigit() and cand_year.isdigit():
        gap = abs(int(ref_year) - int(cand_year))
        if gap > 2:
            return 0.0  # same title, different work (e.g. a 2012 book chapter for a 1997 article)
        if gap == 2:
            score -= 0.15  # preprint vs. journal version
    return max(0.0, min(1.0, score))


# ---------------------------------------------------------------------------
# Resolver
# ---------------------------------------------------------------------------
class ReferencePdfResolver:
    def __init__(
        self,
        s2_api_key: Optional[str] = None,
        openalex_api_key: Optional[str] = None,
        contact_email: Optional[str] = None,
        timeout: int = 45,
        retries: int = 3,
        max_pdf_mb: int = 100,
        min_match_score: float = 0.70,
        web_search_model: Optional[str] = DEFAULT_WEB_SEARCH_MODEL,
    ) -> None:
        import requests

        self.session = requests.Session()
        self.s2_api_key = s2_api_key
        self.openalex_api_key = openalex_api_key
        self.contact_email = contact_email
        self.timeout = timeout
        self.retries = retries
        self.max_bytes = max_pdf_mb * 1024 * 1024
        self.min_match_score = min_match_score
        self.web_search_model = web_search_model if os.getenv("OPENAI_API_KEY") else None
        self.user_agent = f"ccf-reference-resolver/1.0 (mailto:{contact_email})" if contact_email else "ccf-reference-resolver/1.0"
        self._openai = None

    # -- HTTP ---------------------------------------------------------------
    def _get_json(self, source: str, url: str, params: Optional[dict] = None) -> Optional[dict]:
        params = dict(params or {})
        headers = {"User-Agent": self.user_agent, "Accept": "application/json"}
        if source == "s2" and self.s2_api_key:
            headers["x-api-key"] = self.s2_api_key
        if source == "openalex":
            if self.openalex_api_key:
                params["api_key"] = self.openalex_api_key
            elif self.contact_email:
                params["mailto"] = self.contact_email
        if source == "crossref" and self.contact_email:
            params["mailto"] = self.contact_email
        for attempt in range(self.retries):
            try:
                response = self.session.get(url, params=params, headers=headers, timeout=self.timeout)
                if response.status_code == 200:
                    value = response.json()
                    return value if isinstance(value, dict) else None
                if response.status_code != 429 and response.status_code < 500:
                    return None
                wait = response.headers.get("Retry-After", "")
                pause = float(wait) if wait.replace(".", "", 1).isdigit() else 2 ** attempt
            except Exception:  # noqa: BLE001 - network errors are retried
                pause = 2 ** attempt
            if attempt + 1 < self.retries:
                time.sleep(min(pause, 30.0))
        return None

    def _download(self, url: str, target: Path) -> tuple[bool, str, list[str]]:
        """Save `url` if it is a PDF. Returns (ok, detail, PDF links found on an HTML page)."""
        headers = {"User-Agent": self.user_agent, "Accept": "application/pdf,text/html;q=0.8,*/*;q=0.5"}
        detail = "error"
        for attempt in range(self.retries):
            tmp = None
            try:
                with self.session.get(url, headers=headers, timeout=self.timeout, stream=True, allow_redirects=True) as response:
                    if response.status_code != 200:
                        detail = f"http_{response.status_code}"
                        if response.status_code != 429 and response.status_code < 500:
                            return False, detail, []
                    else:
                        chunks = response.iter_content(chunk_size=65536)
                        first = next(chunks, b"")
                        if not first.lstrip().startswith(b"%PDF-"):
                            content_type = response.headers.get("Content-Type", "").lower()
                            if "html" not in content_type and not first.lstrip().startswith(b"<"):
                                return False, "not_pdf", []
                            html = bytearray(first)
                            for chunk in chunks:
                                html.extend(chunk)
                                if len(html) > 2 * 1024 * 1024:
                                    break
                            text = bytes(html).decode(response.encoding or "utf-8", errors="replace")
                            return False, "html_page", self._pdf_links(text, response.url)
                        target.parent.mkdir(parents=True, exist_ok=True)
                        fd, tmp = tempfile.mkstemp(prefix=f".{target.name}.", dir=target.parent)
                        size = len(first)
                        with os.fdopen(fd, "wb") as handle:
                            handle.write(first)
                            for chunk in chunks:
                                size += len(chunk)
                                if size > self.max_bytes:
                                    return False, "too_large", []
                                handle.write(chunk)
                        if size < 1024:
                            return False, "too_small", []
                        os.replace(tmp, target)
                        tmp = None
                        return True, f"downloaded_{size}_bytes", []
            except Exception as exc:  # noqa: BLE001
                detail = f"error:{type(exc).__name__}"
            finally:
                if tmp:
                    Path(tmp).unlink(missing_ok=True)
            if attempt + 1 < self.retries:
                time.sleep(min(2 ** attempt, 30))
        return False, detail, []

    @staticmethod
    def _pdf_links(html: str, base_url: str) -> list[str]:
        links = []
        for raw in re.findall(r"(?:href|src|content)\s*=\s*[\"']([^\"']+)[\"']", html, flags=re.IGNORECASE):
            low = raw.lower()
            if ".pdf" in low or "/pdf" in low or "download" in low:
                url = urljoin(base_url, raw)
                if url.startswith(("http://", "https://")) and url not in links:
                    links.append(url)
        return links[:10]

    # -- metadata sources -----------------------------------------------------
    def _s2(self, paper: dict, source: str) -> tuple[list[dict], set, set]:
        urls, dois, arxiv = [], set(), set()
        pdf = (paper.get("openAccessPdf") or {}).get("url")
        if pdf:
            urls.append({"url": pdf, "source": source})
        ids = paper.get("externalIds") or {}
        if ids.get("DOI"):
            dois.add(ids["DOI"])
        if ids.get("ArXiv"):
            arxiv.add(ids["ArXiv"])
            urls.append({"url": f"https://arxiv.org/pdf/{ids['ArXiv']}", "source": "arxiv"})
        return urls, dois, arxiv

    def _openalex(self, work: dict, source: str) -> tuple[list[dict], set]:
        urls = []
        for location in [work.get("best_oa_location"), work.get("primary_location"), *(work.get("oa_locations") or [])]:
            if isinstance(location, dict) and location.get("pdf_url"):
                urls.append({"url": location["pdf_url"], "source": source})
        doi = str(work.get("doi") or "").replace("https://doi.org/", "")
        return urls, {doi} if doi else set()

    def _crossref(self, item: dict, source: str) -> tuple[list[dict], set]:
        urls = [{"url": link["URL"], "source": source} for link in item.get("link") or []
                if isinstance(link, dict) and link.get("URL")
                and ("pdf" in str(link.get("content-type", "")).lower() or ".pdf" in link["URL"].lower())]
        return urls, {item["DOI"]} if item.get("DOI") else set()

    def _by_doi(self, doi: str) -> tuple[list[dict], set]:
        urls, dois = [], {doi}
        paper = self._get_json("s2", f"{S2_PAPER}/DOI:{quote(doi, safe='/')}", {"fields": S2_FIELDS})
        if paper:
            found, more, _ = self._s2(paper, "semantic_scholar")
            urls += found
            dois |= more
        work = self._get_json("openalex", f"{OPENALEX_WORKS}/{quote('https://doi.org/' + doi, safe=':/')}")
        if work:
            found, more = self._openalex(work, "openalex")
            urls += found
            dois |= more
        item = (self._get_json("crossref", f"{CROSSREF_WORKS}/{quote(doi, safe='/')}") or {}).get("message")
        if isinstance(item, dict):
            found, more = self._crossref(item, "crossref")
            urls += found
            dois |= more
        if self.contact_email:
            oa = self._get_json("unpaywall", f"{UNPAYWALL}/{quote(doi, safe='/')}", {"email": self.contact_email})
            for location in [(oa or {}).get("best_oa_location"), *((oa or {}).get("oa_locations") or [])]:
                if isinstance(location, dict) and location.get("url_for_pdf"):
                    urls.append({"url": location["url_for_pdf"], "source": "unpaywall"})
        return urls, dois

    def _by_title(self, reference: dict, query: str) -> tuple[list[dict], set, set]:
        urls, dois, arxiv = [], set(), set()
        hits = (self._get_json("s2", S2_SEARCH, {"query": re.sub(r"[-?*]", " ", query), "limit": 10,
                                                   "fields": S2_FIELDS}) or {}).get("data") or []
        for paper in self._accepted(reference, hits, "title", "year"):
            found, more, ids = self._s2(paper, "semantic_scholar_search")
            urls += found
            dois |= more
            arxiv |= ids
        hits = (self._get_json("openalex", OPENALEX_WORKS, {"search": re.sub(r"[?*]", " ", query),
                                                             "per_page": 10}) or {}).get("results") or []
        for work in self._accepted(reference, hits, "display_name", "publication_year"):
            found, more = self._openalex(work, "openalex_search")
            urls += found
            dois |= more
        items = ((self._get_json("crossref", CROSSREF_WORKS, {"query.bibliographic": query, "rows": 10})
                  or {}).get("message") or {}).get("items") or []
        for item in items:
            item["_title"] = (item.get("title") or [""])[0]
            item["_year"] = ((item.get("published") or {}).get("date-parts") or [[None]])[0][0]
        for item in self._accepted(reference, items, "_title", "_year"):
            found, more = self._crossref(item, "crossref_search")
            urls += found
            dois |= more
        return urls, dois, arxiv

    def _accepted(self, reference: dict, hits: list, title_key: str, year_key: str) -> list[dict]:
        scored = [(match_score(reference, str(h.get(title_key) or ""), h.get(year_key)), h)
                  for h in hits if isinstance(h, dict)]
        return [h for s, h in sorted(scored, key=lambda x: -x[0]) if s >= self.min_match_score][:3]

    def _web_search(self, reference: dict) -> tuple[list[dict], set, set]:
        if not self.web_search_model:
            return [], set(), set()
        try:
            if self._openai is None:
                from openai import OpenAI

                self._openai = OpenAI()
            response = self._openai.responses.create(
                model=self.web_search_model,
                tools=[{"type": "web_search"}],
                tool_choice="required",
                input=WEB_SEARCH_PROMPT.format(reference=reference["text"]),
            )
            found = parse_json_object(response.output_text or "")
        except Exception as exc:  # noqa: BLE001
            log(f"    web search failed: {type(exc).__name__}: {exc}")
            return [], set(), set()
        if match_score(reference, str(found.get("matched_title") or ""), found.get("publication_year")) < self.min_match_score:
            return [], set(), set()
        urls = [{"url": u, "source": "web_search"} for key in ("pdf_urls", "landing_page_urls")
                for u in (found.get(key) or []) if isinstance(u, str)]
        doi = extract_doi(str(found.get("doi") or ""))
        arxiv = extract_arxiv_id(f"arXiv:{found.get('arxiv_id')}") if found.get("arxiv_id") else None
        return urls, {doi} if doi else set(), {arxiv} if arxiv else set()

    # -- main -----------------------------------------------------------------
    def resolve(self, reference: dict, target: Path) -> dict:
        record = {"reference_number": reference["reference_number"], "status": "not_found",
                  "pdf_path": None, "source": None, "url": None, "attempts": 0}
        if target.is_file() and target.stat().st_size >= 1024:
            record.update(status="existing", pdf_path=str(target))
            return record
        tried: set[str] = set()
        queried_dois: set[str] = set()

        def attempt(candidates: list[dict]) -> bool:
            queue = list(candidates)
            while queue:
                candidate = queue.pop(0)
                url = candidate["url"]
                if not url.startswith(("http://", "https://")) or url in tried:
                    continue
                tried.add(url)
                record["attempts"] += 1
                ok, _, links = self._download(url, target)
                if ok:
                    record.update(status="downloaded", pdf_path=str(target), source=candidate["source"], url=url)
                    return True
                queue += [{"url": link, "source": candidate["source"] + "_landing_page"} for link in links]
            return False

        def try_dois(dois: set) -> bool:
            for doi in sorted(dois):
                if doi.lower() in queried_dois:
                    continue
                queried_dois.add(doi.lower())
                urls, _ = self._by_doi(doi)
                if attempt(urls):
                    return True
            return False

        text = reference["text"]
        arxiv_id, doi = extract_arxiv_id(text), extract_doi(text)
        if arxiv_id and attempt([{"url": f"https://arxiv.org/pdf/{arxiv_id}", "source": "arxiv"}]):
            return record
        if doi and try_dois({doi}):
            return record
        urls, dois, arxiv = self._by_title(reference, title_query(text))
        urls += [{"url": f"https://arxiv.org/pdf/{a}", "source": "arxiv"} for a in sorted(arxiv)]
        if attempt(urls) or try_dois(dois):
            return record
        urls, dois, arxiv = self._web_search(reference)
        urls = [{"url": f"https://arxiv.org/pdf/{a}", "source": "arxiv"} for a in sorted(arxiv)] + urls
        if try_dois(dois) or attempt(urls):
            record["source"] = f"web_search/{record['source']}"
            return record
        record["status"] = "download_failed" if record["attempts"] else "not_found"
        return record
