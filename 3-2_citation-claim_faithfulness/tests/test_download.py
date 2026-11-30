from ccf.download import extract_arxiv_id, extract_doi, match_score, title_query

LSTM = {"text": "Sepp Hochreiter and Jürgen Schmidhuber. Long short-term memory. Neural computation, 9(8):1735-1780, 1997.",
        "year": "1997"}


def test_match_score_rejects_same_title_from_another_year():
    assert match_score(LSTM, "Long Short-Term Memory", 1997) == 1.0
    assert match_score(LSTM, "Long Short-Term Memory", 1998) == 1.0
    assert match_score(LSTM, "Long Short-Term Memory", 2012) == 0.0  # Graves' book chapter, not this article


def test_identifiers_and_title_query():
    assert extract_doi("J. Doe. Title. doi:10.1000/xyz.123.") == "10.1000/xyz.123"
    assert extract_arxiv_id("arXiv preprint arXiv:1706.03762v7") == "1706.03762v7"
    assert title_query("Smith, J. (2019). A citation checker for surveys. Journal A.") == "A citation checker for surveys"
