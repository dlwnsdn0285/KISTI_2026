import json
from types import SimpleNamespace

from ccf.evidence import load_paragraphs
from ccf.judge import LLMJudge, combine
from ccf.llm_markers import validate_marker


def test_combine_requires_both_judges():
    assert combine("supported", ["neutral", "entailment"]) == "supported"
    assert combine("supported", ["neutral", "contradiction"]) == "unsupported"
    assert combine("unrelated", ["entailment"]) == "unsupported"
    assert combine("contradiction", ["entailment"]) == "unsupported"


def test_paragraphs_are_long_ocr_lines(tmp_path):
    long_line = "word " * 100
    path = tmp_path / "3_paper.json"
    path.write_text(json.dumps({"document": [{"page": 1, "content": f"# Title\n\nshort line\n\n{long_line}"}]}))
    assert load_paragraphs(path) == [long_line.strip()]


class FakeClient:
    def __init__(self, replies):
        self.replies = list(replies)
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kwargs):
        content = self.replies.pop(0)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])


def test_llm_judge_retries_invalid_label():
    judge = LLMJudge(client=FakeClient(['{"label": "maybe"}', '{"label": "Supported", "reasoning": "ok"}']))
    assert judge("claim", [{"rank": 1, "text": "evidence"}]) == {"label": "supported", "reasoning": "ok"}


def test_marker_validation_accepts_only_written_markers():
    refs = {12: {"surnames": ["smith"], "year": "2019"}, 13: {"surnames": ["lee"], "year": "2020"}}
    sentence = "Prior work$ ^{12} $ and Smith et al. 2019 reported this."
    assert validate_marker({"marker_text": "$ ^{12} $", "reference_numbers": [12]}, sentence, refs, True)
    assert validate_marker({"marker_text": "Smith et al. 2019", "reference_numbers": [12]}, sentence, refs, True)
    assert not validate_marker({"marker_text": "[13]", "reference_numbers": [13]}, sentence, refs, True)
    assert not validate_marker({"marker_text": "$ ^{12} $", "reference_numbers": [13]}, sentence, refs, True)
    assert not validate_marker({"marker_text": "Smith et al. 2019", "reference_numbers": [13]}, sentence, refs, True)
