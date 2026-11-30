# 3장 3절: 인용 오류 교정을 위한 근거 기반 피드백 정제 (Feedback-then-Refine)

[← 전체 연구 개요로 돌아가기](../README.md)

## 연구 개요

언어모델이 생성한 서베이 초안에는 인용한 참고문헌이 실제로는 뒷받침하지 않는 주장이 섞여 있습니다.
3장 2절의 인용 근거 검증으로 이런 **비지지** (주장 문장, 인용 참고문헌) 쌍을 찾아낼 수 있지만,
오류를 찾는 것만으로는 초안이 고쳐지지 않습니다. 또한 오류의 원인은 쌍마다 다릅니다.
주장이 근거보다 과장된 경우에는 문장을 근거에 맞게 고쳐야 하고,
애초에 주장과 무관한 참고문헌을 인용한 경우에는 문장을 아무리 고쳐도 해결되지 않으므로 참고문헌을 바꿔야 합니다.

본 연구는 비지지 쌍을 입력받아 **오류 원인을 진단하는 구조화된 피드백**을 생성하고, 피드백에 따라
**수정 · 재인용 · 인용 삭제** 중 하나의 교정 조치를 선택한 뒤, 3장 2절과 같은 기준으로 **재검증**하는
Feedback-then-Refine 반복 교정 방법을 제안합니다. 지지로 판정될 때까지 최대 5회 반복합니다.

## 방법 개요

<p align="center">
  <img src="./assets/framework.png" alt="Feedback-then-Refine 반복 교정 프레임워크" width="900"><br>
  <sub>Feedback-then-Refine 반복 교정 프레임워크 (보고서 그림 18)</sub>
</p>

1. **입력:** 비지지로 판정된 주장 문장과 인용 참고문헌, 그리고 참고문헌 원문에서 주장과 가장 가까운 근거 문단 Top-5(`bge-large-en-v1.5` 검색)를 사용합니다.
2. **① 피드백 생성:** 주장과 근거 문단을 비교해 오류 유형(무관, 과장, 상충, 세부 불일치, 범위 불일치)과 수정 방향을 JSON 형식으로 생성합니다. 판정 사유를 한 줄로 주는 대신 무엇이 왜 틀렸는지를 구조화해 전달합니다.
3. **② 교정 조치 결정:** 피드백을 바탕으로 세 가지 조치 중 하나를 고릅니다.
   - **수정:** 참고문헌이 주장과 관련은 있을 때, 근거에 맞게 주장 문장을 고칩니다.
   - **재인용:** 참고문헌이 주장과 관련이 없을 때, 같은 서베이의 참고문헌 목록에서 근거 문단 유사도가 높은 후보 3개를 제시하고 그중 하나로 교체합니다. 주장 표현은 최소한만 조정합니다.
   - **인용 삭제:** 2회 시도 후(3회차부터)에도 맞는 참고문헌이 없을 때 인용 표기를 제거하고 재검증 없이 종료합니다.
4. **③ 재검증:** 수정 또는 재인용된 쌍의 근거 문단을 다시 검색한 뒤, 판정 언어모델과 NLI 모델이 **모두 지지**로 판정한 경우에만 해결로 봅니다. 비지지이면 다음 회차로 돌아갑니다.

### 교정 조치별 예시

<p align="center">
  <img src="./assets/examples.png" alt="수정 · 재인용 · 인용 삭제 예시" width="900"><br>
  <sub>실제 실험 결과에서 뽑은 교정 조치별 예시</sub>
</p>

## 사용 모델

모든 모델은 오픈소스이며 vLLM으로 로컬 서빙합니다.

| 역할 | 모델 |
|---|---|
| 판정 (재검증) | `RedHatAI/Llama-3.3-70B-Instruct-FP8-dynamic` + NLI `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli` (둘 다 지지일 때만 지지) |
| 피드백 생성 · 정제 | `Qwen/Qwen3-30B-A3B-Instruct-2507-FP8` |
| 근거 문단 검색 | `BAAI/bge-large-en-v1.5` (참고문헌 원문 문단 Top-5) |

판정 절차는 사람 라벨 1,000건에서 정확도 0.989이고, 비지지를 지지로 잘못 판정한 경우는 0건입니다.

## 실험 및 결과

3장 2절에서 비지지로 판정된 쌍 중 1,000쌍을 뽑아, 피드백과 교정 조치를 단계적으로 추가한 4개 조건을 5회 반복까지 비교했습니다.

| 조건 (`--conditions`) | 피드백 | 교정 조치 | 지지 비율 (5회) |
|---|---|---|---|
| `no_fb` | 없음 | 수정 | 32.6% |
| `reason_fb` | 판정 사유 | 수정 | 50.0% |
| `struct_fb` | 구조화된 피드백 | 수정 | 61.9% |
| `struct_fb_recite` (제안) | 구조화된 피드백 + 재인용 후보 3개 | 수정 / 재인용 / 인용 삭제 | **72.8%** |

<p align="center">
  <img src="./assets/results.png" alt="반복 회차에 따른 지지 비율과 해결 방식" width="900"><br>
  <sub>(a) 조건별 지지 비율, (b) 제안 방법의 해결 방식별 누적 비율</sub>
</p>

- 구조화된 피드백만으로도 판정 사유 피드백보다 지지 비율이 11.9%p 높고, 재인용을 더하면 10.9%p가 더 오릅니다.
- 제안 방법의 해결 방식은 수정 44.6%, 재인용 28.2%, 인용 삭제 1.1%(미해결 26.1%)입니다. 인용을 지워서 해결한 경우는 1.1%뿐이므로, 지지 비율 상승은 삭제가 아니라 실제 교정에서 나온 것입니다.
- 회차별 증가분은 35.3, 19.2, 9.9, 5.5, 2.9%p이며, 해결된 쌍의 88%가 처음 3회 안에 교정됩니다.

## 파일

```
3-3_feedback_then_refine/
├── assets/                 # README 그림 (프레임워크, 예시, 결과)
├── scripts/
│   ├── common.py           # 경로·서버 설정, 근거 문단 검색, NLI, vLLM 클라이언트, 판정 프롬프트
│   ├── prepare_sample.py   # 3장 2절 비지지 쌍에서 실험 표본 1,000쌍 추출 → data/sample.jsonl
│   ├── run_ftr.py          # Feedback-then-Refine 반복 교정 (4개 비교 조건)
│   ├── analyze.py          # 회차별 지지 비율, 의미 보존 점수 → results/run_main/_summary.json
│   ├── launch_servers.sh   # vLLM 서버 실행 (판정 :8101, 정제 :8102)
│   └── run.sh              # run_ftr.py → analyze.py
└── requirements.txt
```

## 실행 방법

```bash
pip install -r requirements.txt

# 1) 모델 서버 실행 (GPU 0,1: 판정 모델, GPU 2: 정제 모델 + 검색기·NLI)
bash scripts/launch_servers.sh all

# 2) 실험 표본 생성 (FTR_POOL/unsupported.jsonl → data/sample.jsonl)
cd scripts
python prepare_sample.py

# 3) 반복 교정 + 지표 계산 (결과: results/run_main/)
bash run.sh
# 빠른 확인: python run_ftr.py --limit 20 --loops 2 --out ../results/run_test
```

경로는 환경 변수로 바꿀 수 있습니다: `FTR_SRC`(서베이별 참고문헌 OCR 폴더), `FTR_POOL`(3장 2절 결과
`unsupported.jsonl` 위치), `JUDGE_URL` / `REFINER_URL`(vLLM 주소, 쉼표로 여러 개 지정 가능).

## 입력 데이터

논문 원문과 서베이 데이터는 저작권 문제로 포함하지 않습니다.

- `unsupported.jsonl`: 3장 2절에서 언어모델과 NLI가 모두 비지지로 판정한 쌍(10,424건).
  사용 필드는 `sentence`, `marker_text`, `title`, `paper_title`, `model`, `condition`, `llm_label.label`,
  `provenance[0].reference_number`, `provenance[0].llm_file`입니다.
- 서베이 폴더: `references.jsonl`(`refNo`, `title`)과 `reference_ocr/<refNo>_*.json`(OCR 원문, 400자 이상 줄을 문단으로 사용).
