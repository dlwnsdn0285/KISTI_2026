from ccf.extract import (
    build_pairs,
    expand_numbers,
    extract,
    extract_citations,
    reference_surnames,
    split_sentences,
)

NUMERIC_PAPER = [
    {"page": 1, "content": (
        "# A Study\n\n## 1 Introduction\n\n"
        "Transformers are widely used [1, 2]. Retrieval helps question answering [3-4]. "
        "Fig. 2 shows the setup, as in e.g. prior work [9].\n\n"
        "Large models also memorise facts.$ ^{2} $ The area is 5 m$ ^{2} $ in size.\n\n"
        "## References\n\n"
        "[1] A. Vaswani et al. Attention is all you need. NeurIPS, 2017.\n\n"
        "[2] T. Brown et al. Language models are few-shot learners. NeurIPS, 2020.\n\n"
        "[3] P. Lewis et al. Retrieval-augmented generation. NeurIPS, 2020.\n\n"
        "[4] K. Guu et al. REALM. ICML, 2020.\n"
    )},
]

AUTHOR_YEAR_PAPER = [
    {"page": 1, "content": (
        "## Introduction\n\n"
        "Citation errors are common (Gao et al., 2023; Wadden and Lin, 2020). "
        "Smith (2019a) proposed a checker. "
        "Rashkin et al. (2023) measure attribution.\n\n"
        "## References\n\n"
        "Gao, T., Yen, H., Yu, J., & Chen, D. (2023). Enabling large language models to generate text with citations. EMNLP.\n\n"
        "Rashkin, H., Nikolaev, V., et al. (2023). Measuring attribution in natural language generation models. Computational Linguistics.\n\n"
        "Smith, J. (2019a). A citation checker. Journal A.\n\n"
        "Smith, J. (2019b). Another checker. Journal B.\n\n"
        "David Wadden and Shanchuan Lin. 2020. Fact or fiction: verifying scientific claims. In EMNLP.\n"
    )},
]


PAREN_PAPER = [
    {"page": 1, "content": (
        "# Title\n\nJ. Doe $ ^{1} $, K. Roe $ ^{2} $\n\n## Abstract\n\n"
        "Callosal topography was studied in monkeys (1, 2). Lesions affect recovery (3).\n\n"
        "We (1) collect brains and (2) stain sections. Eq. (2) gives the index. "
        "The $ ^{13} $C signal was weak.\n\n"
        "## References\n\n## Acknowledgments\n\nWe thank the funders.\n\n"
        "1 Pandya DN, Karol EA. Interhemispheric projections. Brain Res 1971;32:31-43\n\n"
        "(2) Sunderland, S. Commissural fibers. J Neurol 1940;3:9-18\n\n"
        "3. Van Buren JM, Borke RC. Variations of the human thalamus. Springer, 1972\n"
    )},
]


def test_parenthetical_citations_and_reference_number_styles():
    references, sentences, citations = extract(PAREN_PAPER)
    assert [r["reference_number"] for r in references] == [1, 2, 3]
    assert all(r["numbered"] for r in references)
    linked = sorted((c["sentence_id"], c["reference_number"]) for c in citations if c["status"] == "linked")
    # affiliation superscripts, the enumeration "(1) ... (2)", "Eq. (2)" and "$ ^{13} $C" are not citations
    assert linked == [(1, 1), (1, 2), (2, 3)]


def test_expand_numbers():
    assert expand_numbers("1, 3-5") == [1, 3, 4, 5]
    assert expand_numbers("2–4; 7") == [2, 3, 4, 7]


def test_split_sentences_keeps_abbreviations():
    text = "As shown in Fig. 2 and by Smith et al. (2019), it works. J. Smith agreed. Next one."
    assert split_sentences(text) == [
        "As shown in Fig. 2 and by Smith et al. (2019), it works.",
        "J. Smith agreed.",
        "Next one.",
    ]


def test_reference_surnames_styles():
    assert reference_surnames("Gao, T., Yen, H., & Chen, D. (2023). Title.")[:2] == ["gao", "yen"]
    assert reference_surnames("David Wadden and Shanchuan Lin. 2020. Fact or fiction.")[:2] == ["wadden", "lin"]
    assert reference_surnames("Smith JK, Lee M (2019) Title")[:2] == ["smith", "lee"]
    assert reference_surnames("Critchley M. The parietal lobes. London: Edward Arnold, 1953.") == ["critchley"]
    assert reference_surnames("Barrow CJ, Latto R. The role of parietal cortex and fornix. Brain 1996") == ["barrow", "latto"]
    assert reference_surnames("van der Waaij D, Nord CE. Persistence of resistance. 2000;16:191.") == ["waaij", "nord"]
    assert reference_surnames("G. Blankenstein and U. D. Larsen, Biosens. Bioelectron., 1998") == ["blankenstein", "larsen"]
    assert reference_surnames("Tom B Brown, Benjamin Mann, and Nick Ryder. 2020. Language models.") == ["brown", "mann", "ryder"]


def test_apa_multi_author_citation():
    references = [{"reference_number": 1, "numbered": False, "text": "Bakker, A. B., Demerouti, E., & Sanz-Vergel, A. I. (2014). Burnout.",
                   "year": "2014", "years": ["2014"], "surnames": ["bakker", "demerouti", "sanz-vergel"]},
                  {"reference_number": 2, "numbered": False, "text": "Demerouti, E., Bakker, A. B. (2014). Other.",
                   "year": "2014", "years": ["2014"], "surnames": ["demerouti", "bakker"]}]
    sentences = [{"sentence_id": 1, "page": 1, "sentence": "Burnout is common (Bakker, Demerouti, & Sanz-Vergel, 2014; Hornak, 1995, p. 3)."}]
    citations = extract_citations(sentences, references)
    assert citations[0]["marker_text"] == "Bakker, Demerouti, & Sanz-Vergel, 2014" and citations[0]["reference_number"] == 1
    assert citations[1]["marker_text"] == "Hornak, 1995" and citations[1]["status"] == "unlinked"


def test_numeric_paper():
    references, sentences, citations = extract(NUMERIC_PAPER)
    assert [r["reference_number"] for r in references] == [1, 2, 3, 4]
    linked = {(c["sentence_id"], c["reference_number"]) for c in citations if c["status"] == "linked"}
    # [n] is the citation style here, so "facts.$ ^{2} $" is a footnote and "m$ ^{2} $" a unit
    assert linked == {(1, 1), (1, 2), (2, 3), (2, 4)}
    unlinked = [c for c in citations if c["status"] == "unlinked"]
    assert [c["marker_text"] for c in unlinked] == ["[9]"]
    pairs = build_pairs(citations, references)
    assert len(pairs) == 4 and pairs[0]["sentence"] == "Transformers are widely used [1, 2]."


SUPERSCRIPT_PAPER = [
    {"page": 1, "content": (
        "## Introduction\n\n"
        "Diving behaviour has been studied widely.$ ^{1,2} $ Divers avoid narcosis $ ^{3} $. "
        "Its area was 5 m$ ^{2} $ and the rate 2 min⁻¹.\n\n"
        "## References\n\n"
        "1 Kooyman, G.L. (1989) Diverse Divers. Springer\n\n"
        "2 Butler, P.J. and Jones, D.R. (1982) The comparative physiology of diving. Adv. Comp. Physiol. 8, 179\n\n"
        "3 Kramer, D.L. (1988) Behavioural ecology of air breathing. Can. J. Zool. 66, 89\n"
    )},
]


def test_superscript_paper():
    references, sentences, citations = extract(SUPERSCRIPT_PAPER)
    assert all(r["numbered"] for r in references)
    linked = sorted((c["sentence_id"], c["reference_number"]) for c in citations if c["status"] == "linked")
    assert linked == [(1, 1), (1, 2), (2, 3)]


def test_author_year_paper():
    references, sentences, citations = extract(AUTHOR_YEAR_PAPER)
    by_marker = {c["marker_text"]: c for c in citations}
    gao = next(r["reference_number"] for r in references if r["text"].startswith("Gao"))
    wadden = next(r["reference_number"] for r in references if r["text"].startswith("David Wadden"))
    smith_a = next(r["reference_number"] for r in references if "2019a" in r["text"])
    assert by_marker["Gao et al., 2023"]["reference_number"] == gao
    assert by_marker["Wadden and Lin, 2020"]["reference_number"] == wadden
    assert by_marker["Smith (2019a)"]["reference_number"] == smith_a
    assert by_marker["Rashkin et al. (2023)"]["status"] == "linked"


def test_ambiguous_author_year_is_not_linked():
    references, sentences, _ = extract(AUTHOR_YEAR_PAPER)
    sentences = [{"sentence_id": 1, "page": 1, "sentence": "As in Smith (2019), checkers exist."}]
    citations = extract_citations(sentences, references)
    assert citations[0]["status"] == "ambiguous" and len(citations[0]["candidates"]) == 2
