"""Citation-Claim Faithfulness: check whether a cited reference supports the citing sentence.

Pipeline (KISTI report, chapter 3 section 2):
    PDF -> OCR (PaddleOCR-VL) -> claim-reference pairs -> reference full text
        -> top-5 evidence paragraphs -> LLM judge AND NLI judge -> supported / unsupported
"""

__version__ = "1.0.0"
