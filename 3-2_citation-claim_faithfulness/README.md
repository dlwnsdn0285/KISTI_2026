# 3장 2절: 서베이의 신뢰성 검증을 위한 인용-주장 근거 일치성 평가 (Citation-Claim Faithfulness)

[← 전체 연구 개요로 돌아가기](../README.md)

## 연구 개요

서베이의 신뢰성을 확인하려면 참고문헌이 실재하는지뿐 아니라, 그 문헌이 인용 문장의 주장을 실제로 뒷받침하는지 확인해야 합니다.
본 모듈은 인용 문장과 참고문헌 원문을 **인용 단위로 대조**하여, 원문에서 찾은 근거 문단을 언어모델(LLM)과 자연어 추론 모델(NLI)이 각각 판정하고
**두 판정이 모두 지지일 때만 지지**로 분류합니다.
비지지는 해당 인용 문헌에서 주장의 근거가 확인되지 않았다는 뜻이며(주장의 참·거짓 판정이 아님), 3장 3절 Feedback-then-Refine의 교정 대상이 됩니다.

## 방법 개요

<p align="center">
  <img src="./assets/pipeline.png" alt="인용-주장 근거 일치성 평가의 전체 절차" width="900"><br>
  <sub>인용-주장 근거 일치성 평가의 전체 절차 (보고서 그림 15)</sub>
</p>

1. **주장–참고문헌 쌍 구성:** 논문 PDF를 PaddleOCR-VL로 구조화하고, 본문의 인용 문장·인용 표시와 참고문헌 항목을 추출합니다.
   숫자형 표기(`[3]`, 위첨자, `(3)`)는 참고문헌 번호로, 저자-연도형 표기는 정규화한 첫 저자의 성과 출판연도로 연결합니다.
   규칙으로 연결하지 못한 불규칙 표기는 보조 LLM으로 보완하되, 문장에 그대로 적힌 표시만 받아들입니다.
   한 문장이 여러 문헌을 인용하면 문헌마다 별도의 쌍을 만듭니다.
2. **원문 확보:** 연결된 참고문헌의 공개 원문 PDF를 DOI·arXiv 식별자, Semantic Scholar, OpenAlex, Crossref, Unpaywall, 출판사 페이지 순으로 찾아 내려받고
   (최종 보조: OpenAI 웹 검색), PaddleOCR-VL로 텍스트화합니다.
3. **근거 후보 검색:** 원문을 문단(400자 이상)으로 나누고, `BAAI/bge-large-en-v1.5`로 주장과 의미 유사도가 높은 상위 5개 문단을 고릅니다.
4. **판정 결합:** LLM은 상위 5개 문단을 함께 읽고 지지·모순·무관을 판정하고, NLI는 각 문단을 전제, 주장을 가설로 넣어 함의 여부를 판정합니다
   (한 문단이라도 함의이면 지지). **LLM 지지 AND NLI 지지**인 경우에만 최종 지지입니다 (보고서 표 12).
5. **근거 일치율:** 지지로 판정된 쌍 수 ÷ 평가 가능한 쌍 수 × 100

<p align="center">
  <img src="./assets/claim_reference_pairs.png" alt="인용 표시를 이용한 주장-참고문헌 쌍 구성" width="900"><br>
  <sub>인용 표시를 이용한 주장-참고문헌 쌍 구성 (보고서 그림 16)</sub>
</p>

<p align="center">
  <img src="./assets/evidence_retrieval.png" alt="참고문헌 원문의 문단 분할과 근거 후보 검색" width="900"><br>
  <sub>참고문헌 원문의 문단 분할과 근거 후보 검색 (보고서 그림 17)</sub>
</p>

자료 수집의 한계가 평가 결과에 섞이지 않도록, 연결과 원문 확보가 끝난 쌍만 평가합니다 (보고서 표 11).

| 상태 | 근거 일치성 평가 | 출력 |
|---|---|---|
| 참고문헌 연결 불가 | 제외 | `citations.jsonl`의 `status`: `unlinked` / `ambiguous` |
| 연결 완료·원문 미확보 | 제외 | `grounding.jsonl`의 `status`: `no_fulltext` |
| 연결 완료·원문 확보 | 근거 문단 검색 후 판정 | `grounding.jsonl`의 `status`: `evaluated` |

## 사용 모델

| 역할 | 모델 |
|---|---|
| 문서 구조화 (OCR) | PaddleOCR-VL (로컬 GPU, 기본값) 또는 PaddleOCR API |
| 근거 문단 검색 | `BAAI/bge-large-en-v1.5` (질의에 bge 검색 지시문 추가, 코사인 유사도 상위 5개) |
| LLM 판정 | `gpt-5.4-mini` (temperature 0, JSON 출력) |
| NLI 판정 | `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli` |
| 불규칙 인용 표기 보완, 원문 웹 검색 | `gpt-5.4-mini` (선택) |

## 실행 방법

```bash
pip install -r requirements.txt
cp .env.example .env            # 키 입력 후 아래로 불러오기
set -a; source .env; set +a

# 1) 논문 PDF 한 편: OCR → 쌍 구성 → 원문 확보 → LLM + NLI 판정 (결과: runs/paper/)
python run_pipeline.py paper.pdf --output-dir runs/paper
#    빠른 확인: --max-pairs 10   판정 전까지만: --skip-judgment   API OCR: --ocr-backend api

# 2) 이미 구성된 쌍(sentence, refNo)과 참고문헌 OCR로 판정만 실행 (예: 서베이 데이터)
python run_grounding.py --pairs survey/citations.jsonl \
    --reference-ocr-dir survey/reference_ocr --output-dir runs/survey

# 3) 사람 라벨과 비교 (human_label 필드 추가 후; 표 13·14의 지표)
python evaluate.py --input labeled.jsonl

python -m pytest tests          # 단위 테스트 (CPU)
```

| 환경 변수 | 용도 |
|---|---|
| `OPENAI_API_KEY` | LLM 판정 (필수), 불규칙 인용 표기 보완과 원문 웹 검색 (선택) |
| `PADDLE_OCR_API_URL`, `PADDLE_OCR_TOKEN` | `--ocr-backend api` 사용 시 |
| `SEMANTIC_SCHOLAR_API_KEY`, `OPENALEX_API_KEY` | 원문 검색 (선택) |
| `SCHOLARLY_API_EMAIL` | Crossref·OpenAlex polite pool, Unpaywall (선택) |

로컬 OCR은 PaddlePaddle GPU 3.3.0과 PaddleOCR 3.4.0(`paddleocr[doc-parser]`)을 PaddleOCR 안내에 따라 따로 설치합니다.
OCR 결과는 저장 후 재사용되므로, OCR(`--skip-judgment`)과 판정을 서로 다른 Python 환경에서 나눠 실행해도 됩니다.

## 출력

```
runs/paper/
├── ocr/document.json                # 페이지별 OCR 마크다운
├── citation/
│   ├── references.jsonl             # 참고문헌 항목 (번호, 원문, 연도, 저자 성)
│   ├── citations.jsonl              # 인용 표시별 연결 결과
│   └── pairs.jsonl                  # 주장–참고문헌 쌍
├── reference_pdf/ reference_ocr/    # 확보한 원문 PDF와 OCR (download_log.jsonl)
├── grounding/
│   ├── grounding.jsonl              # 쌍별 status, top5_paragraphs(NLI 점수 포함), llm_label, nli_label, label
│   ├── supported.jsonl
│   └── unsupported.jsonl            # 비지지 쌍 (3장 3절 교정 대상)
└── summary.json                     # 단계별 통계와 근거 일치율
```

## 실험 및 결과

보고서 기준 결과입니다. 총 450편의 논문에서 인용 1,000건을 샘플링해, 박사과정생 3인이 의견 조정을 거쳐 만든
합의 판정(지지 782건, 비지지 218건)과 비교했습니다.

| 판정 방식 | 지지 정밀도 | 허위 지지율 ↓ | 정확도 | F1 점수 (Macro) |
|---|---|---|---|---|
| 언어모델 단독 | 0.967 | 0.133 | 0.918 | 0.884 |
| 자연어 추론 단독 | 0.914 | 0.289 | 0.827 | 0.764 |
| **제안 방식 (LLM + NLI)** | **0.978** | **0.078** | **0.971** | **0.957** |

| 비교 대상 | 평가 지표 | 결과 |
|---|---|---|
| 사람 평가자 간 | 평가자 쌍별 평균 일치도 / Fleiss' κ | 0.964 / 0.828 |
| 자동 판정과 사람 합의 | 정확도 / Macro-F1 / Cohen's κ | 0.971 / 0.957 / 0.914 |

- 허위 지지율(실제 비지지를 지지로 잘못 판정한 비율)은 결합 판정이 NLI 단독보다 21.1%p, LLM 단독보다 5.5%p 낮습니다.
- 실재성이 확인된 참고문헌의 원문 확보율은 80.2%(생성 조건별 75.6~82.8%)입니다.
- 이 코드로 실험 데이터의 서베이 4편(1,290쌍)을 다시 처리하면 상위 5개 근거 문단은 실험 결과와 100%, 문단별 NLI 판정은 99.7% 일치합니다.

논문 원문과 서베이 데이터는 저작권 문제로 포함하지 않습니다.

## 파일

```
3-2_citation-claim_faithfulness/
├── assets/               # README 그림
├── ccf/
│   ├── ocr.py            # PaddleOCR-VL (로컬 GPU / API)
│   ├── extract.py        # 참고문헌·인용 표시 추출, 번호·저자-연도 연결, 주장–참고문헌 쌍
│   ├── llm_markers.py    # 불규칙 인용 표기의 LLM 보완 (원문 표기 검증)
│   ├── download.py       # 참고문헌 공개 원문 PDF 검색·다운로드
│   ├── evidence.py       # 문단 분할, 상위 5개 근거 문단 검색
│   ├── judge.py          # LLM 판정, NLI 판정, AND 결합
│   ├── metrics.py        # 근거 일치율, 정확도·Macro-F1·κ
│   └── common.py
├── run_pipeline.py       # PDF → OCR → 쌍 구성 → 원문 확보 → 판정
├── run_grounding.py      # 구성된 쌍 → 판정
├── evaluate.py           # 사람 라벨 대비 지표
├── tests/                # 단위 테스트
├── requirements.txt
└── .env.example
```
