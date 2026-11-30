# 2장 1절: 과학기술 문헌 인용 네트워크를 활용한 효율적 검색, 수집 기술 개발

[← 전체 연구 개요로 돌아가기](../README.md)

## 연구 개요

서베이를 쓰려면 관련 문헌을 대규모로 모아야 합니다. 본 연구는 서베이 제목 하나를 받아, 그 서베이가 인용할 논문을 찾는 검색 에이전트를 개발합니다.

기존 문헌 검색 에이전트(PaSa, SPAR, SurveyGen)는 후보 논문의 참고문헌을 따라가는 **참조 방향** 확장에 집중합니다. 이 방식은 주요 선행 연구를 찾는 데는 유리하지만, 그 논문을 인용한 **후속 연구**는 찾지 못합니다. 본 연구는 참조 · 피인용 **양방향** 인용 관계를 쓰고, contextual bandit으로 어떤 논문을 어느 방향으로 펼칠지를 적응적으로 고릅니다.

## 방법 개요

<p align="center">
  <img src="./assets/framework.png" alt="검색 → 양방향 적응형 확장 → 판정 및 출력" width="900"><br>
  <sub>전체 파이프라인: 검색 → 양방향 적응형 확장 → 판정 및 출력</sub>
</p>

1. **초기 검색:** LLM이 서베이 제목에서 검색어 4개를 만들고, Semantic Scholar 검색 API로 시드 논문을 찾습니다. 시드와 그 참고문헌이 기준 풀이 됩니다.
2. **적응형 확장 (contextual bandit):** 후보 논문마다 상태(발행 연도, 피인용 수, 방향별 예상 후보 수, 제목 관련도)를 보고, 펼칠 논문과 방향(참조 · 피인용)을 고릅니다. 보상은 새로 찾은 정답 수 ÷ 새로 모은 후보 수입니다. 포아송 회귀로 보상을 예측하고 Thompson sampling으로 탐색과 활용을 조절합니다. CSUR 서베이 50편의 탐색 기록으로 미리 학습한 계수(`priors/expansion_prior.json`)에서 시작합니다.
3. **판정 및 출력:** 확장된 후보 중 임베딩 유사도 상위 10%를 LLM이 인용 적합성 0~9점으로 판정합니다. 8점 이상이면서 후보 안 인용 연결 수 상위 25%인 논문을 최종 목록으로 냅니다.

## 사용 모델

모든 모델은 오픈소스이며 로컬에서 실행합니다.

| 역할 | 모델 |
|---|---|
| 검색어 생성 · 판정 | `Qwen/Qwen3-8B` (vLLM) |
| 제목 관련도 | `sentence-transformers/all-MiniLM-L6-v2` |
| 시드 검색 | Semantic Scholar 검색 API |
| 인용 그래프 | KISTI datalake 또는 Semantic Scholar 벌크 데이터 |

## 실험 및 결과

평가 데이터는 ACM Computing Surveys(CSUR)에 2025년 이후 게재된 서베이의 참고문헌을 정답으로 둔 데이터셋(서베이 658편, 정답 쌍 108,100개)입니다. 서베이 발행일 이후 논문은 후보에서 뺍니다. 학습에 쓴 50편과 겹치지 않는 100편으로 평가했습니다.

### 기존 시스템과 비교

CSUR 100편, Semantic Scholar 저장소, 최종 출력 기준 평균. 기존 시스템은 원 구현을 유지하고 검색 소스 · 저장소 · 정답 · 기준 날짜만 맞췄습니다.

| 시스템 | recall | precision | F1 | 출력 (편/쿼리, 중앙) |
|---|---|---|---|---|
| PaSa | 0.027 | **0.315** | 0.050 | 5 |
| SPAR | 0.128 | 0.089 | 0.105 | 196 |
| SurveyGen | 0.077 | 0.107 | 0.090 | 148 |
| 본 시스템 | **0.157** | 0.161 | **0.159** | 152 |

F1은 평균 recall과 평균 precision으로 계산했습니다.

- SPAR 대비 recall **+2.9%p**, precision **+7.2%p**.
- 정답 비율은 기준 풀 44.9%에서 확장 뒤 59.4%로 올랐습니다. 성능 향상은 검색어가 아니라 인용 네트워크 확장에서 나옵니다.
- PaSa는 출력이 빈 쿼리가 30편이라 recall이 낮고, precision은 출력이 있는 쿼리만의 평균입니다.

### 확장 방식 비교

CSUR 100편, Semantic Scholar 저장소, 같은 확장 예산.

| 확장 방식 | 후보 recall | 최종 recall | 최종 precision |
|---|---|---|---|
| 확장 없음 | 0.449 | — | — |
| 참조만 | 0.553 | 0.138 | **0.167** |
| 피인용만 | 0.555 | 0.156 | 0.158 |
| 번갈아 (고정) | 0.573 | 0.154 | 0.160 |
| 연도 규칙 | 0.529 | 0.141 | 0.165 |
| contextual bandit (본 시스템) | **0.595** | **0.158** | 0.160 |

- 양방향이 한 방향보다 후보 recall이 높고, contextual bandit이 고정 양방향보다 2.2%p 높습니다(100편 중 69편에서 앞섬).

## 파일

```
2-1_paper_search_agent/
├── requirements.txt        # 파이썬 패키지
├── config.example.yaml     # 설정 예시
├── prepare_data.py         # 데이터 준비
├── serve_llm.sh            # LLM 서버 실행
├── run.py                  # 검색 실행
├── score.py                # 채점
├── psa/
│   ├── pipeline.py         # 전체 흐름
│   ├── search.py           # 검색어 생성, S2 검색
│   ├── expand.py           # 관련도, 확장 점수 식
│   ├── judge.py            # LLM 판정, 최종 목록 규칙
│   ├── store.py            # 데이터 조회 (datalake · s2)
│   ├── train.py            # 점수 식 학습
│   ├── util.py             # 설정, 시간 측정 등 공통 도구
│   └── prompts/            # 프롬프트
├── assets/                 # README 그림
├── priors/                 # 점수 식 계수
└── tests/                  # 테스트
```

## 실행 방법

```bash
# 1) 설치
pip install -r requirements.txt
pip install vllm==0.8.5.post1          # LLM 서버용
cp config.example.yaml config.yaml

# 2) 데이터 준비 (둘 중 하나, 끝나면 출력되는 경로를 config.yaml에 기입)
python prepare_data.py --backend datalake --datalake-root /path/to/science_datalake
python prepare_data.py --backend s2 --data-dir /path/to/data     # 175GB, S2_API_KEY 필요

# 3) 검색
export S2_API_KEY=...
bash serve_llm.sh      # 별도 터미널
python run.py --config config.yaml --backend datalake \
    --title "Graph Neural Networks for Recommender Systems" --cutoff 2024-06-01
python run.py --config config.yaml --backend datalake --queries queries.jsonl --out results/run

# 4) 채점
python score.py --config config.yaml --run results/run --gold gold.jsonl --report results/report.json
```

| 옵션 | 설명 |
|---|---|
| `--backend` | 인용 그래프 데이터 (`datalake` 또는 `s2`) |
| `--cutoff` | 기준 날짜 이후 출판된 논문 제외 |
| `--blocklist` | 후보에서 제외할 논문 목록 |
| `--train --gold gold.jsonl` | 검색 대신 점수 식 재학습 |

## 입력 데이터

- `queries.jsonl`: `{"qid": "q1", "title": "서베이 제목", "cutoff": "2025-02-03"}`
- `gold.jsonl`: `{"qid": "q1", "corpusid": 246975848, "doi": "10.3390/informatics9010006"}`. 정답 대조 기준은 `s2`는 `corpusid`, `datalake`는 `doi`(또는 `arxiv`)입니다.
- `datalake`: KISTI 제공 science datalake 패키지를 변환 없이 사용합니다. 리포지토리에는 포함하지 않습니다.
