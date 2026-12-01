# Korean Smartphone Receipt OCR (`ko-receipt-ppocrv5-rec`)

[![Hugging Face Model](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Beeam9%2Fko--receipt--ppocrv5--rec-yellow)](https://huggingface.co/Beeam9/ko-receipt-ppocrv5-rec)
[![Base Model](https://img.shields.io/badge/Base-korean__PP--OCRv5__mobile__rec-blue)](https://github.com/PaddlePaddle/PaddleOCR)
[![License](https://img.shields.io/badge/License-Apache%202.0-green.svg)](./LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB)](https://www.python.org/)

스마트폰으로 촬영한 한국어 열전사 영수증을 읽도록 `korean_PP-OCRv5_mobile_rec`를 미세조정한 경량 인식기(13.34 MB)입니다. 모임 정산 서비스에 넣기 위해 만든 개인 프로젝트이며, 원본 영수증은 공개하지 않고 가중치와 코드만 공개합니다.

> **2026-12-01 재검증 반영.** 공개 후 학습 원본과 평가 정답을 다시 대조하고, 잠금 Docker 환경에서 배포 가중치를 재추론했습니다. 그 결과에 맞춰 이전 README의 일부 수치와 표현(“미노출 매장”, 57장 비교 등)을 고쳤습니다. 자세한 내용은 [인용 범위](#4-수치를-인용할-때)와 [변경 내역](#7-이전-readme에서-바뀐-점)을 보세요.

## 1. 버전과 파일

| 버전 | 저장소 경로 | Hugging Face | 가중치 SHA-256 |
|---|---|---|---|
| **v2.0 (현재 배포본)** | `releases/v2/model/` | `main` | `1a939fe293c448ab0b5adfd586456578f2338ec4e66af7c67f3a5abdf29874ce` |
| v1.0 (이전 배포본) | `model/` | 태그 `v1.0` | `bda92492779f64aaa44816319a09d8a743d421faf0f41510f0fbe12ed94392d7` |

`predict.py`는 `releases/v2/model/`을 먼저 사용하고, 없으면 `model/`(v1.0), 그것도 없으면 Hugging Face `main`을 내려받습니다.

v2 파일 직접 받기: [가중치 (13.34 MB)](https://raw.githubusercontent.com/bumguhan99-netizen/ko-receipt-ppocrv5-rec/d5887f0f3eed89e623e488710413999b848aedb3/releases/v2/model/inference.pdiparams), [추론 그래프](https://raw.githubusercontent.com/bumguhan99-netizen/ko-receipt-ppocrv5-rec/d5887f0f3eed89e623e488710413999b848aedb3/releases/v2/model/inference.json), [설정과 문자 사전](https://raw.githubusercontent.com/bumguhan99-netizen/ko-receipt-ppocrv5-rec/d5887f0f3eed89e623e488710413999b848aedb3/releases/v2/model/inference.yml)

## 2. 학습 방법 (v2.0)

- **데이터**: 직접 촬영한 영수증 326장에서 사람이 검수한 6,175줄. 기존 199장(4,818줄)에 새 영수증 127장(1,357줄)을 더했습니다. 새 127장의 후보 1,359줄 중 1,345줄 유지, 12줄 수정, 2줄 제외했습니다.
- **구조**: PP-OCRv5 인식기 기본 구성대로 CTC와 NRTR 손실을 함께 학습하고, 추론은 CTC로 디코딩합니다.
- **망각 억제**: 범용 한국어 가중치와 튜닝 가중치를 α=0.90으로 보간한 체크포인트에서 시작해 10에폭 학습한 뒤, 다시 α=0.50으로 가중치 보간(WiSE-FT)했습니다.
- **BatchNorm 동결**: 작은 배치에서 이동통계가 오염되지 않도록 302개 BN 통계 텐서를 고정했습니다(학습 전후 변화량 BN_L2 = 0.0, 재학습본에서도 확인).
- **증강 제거**: PaddleOCR 설정에서 `RecAug: null`이 기본 왜곡(색 반전, TIA 변형, 약 40%)을 그대로 켜고 있어 키 자체를 지웠습니다.

## 3. 평가 결과

검출기는 공식 `PP-OCRv6_medium_det`(긴 변 1,600)로 고정하고, 이전 자체 모델 `replay_bn_frozen/epoch_12`와 v2.0을 같은 사진으로 비교했습니다. 영수증 전체 사진을 넣고 정답이 있는 영역만 공백 제외 문자 오류율(CER)로 채점했습니다.

### 3.1 스마트폰 검증 영수증 51장 (Dev-Val-51)

| 정답 기준 | 정답 문자 | 이전 모델 | **v2.0** |
|---|---:|---:|---:|
| 원래 고정 정답 | 12,369 | 455개 (3.68%) | **440개 (3.56%)** |
| 블라인드 검수 정답 (검수자는 모델 예측을 보지 않음) | 12,357 | 400개 (3.24%) | **384개 (3.11%)** |
| 검수에서 고치지 않은 1,398줄만 | 11,929 | 394개 (3.30%) | **380개 (3.19%)** |

- 정답을 고치기 전과 후 모두 v2.0이 15개, 16개 적게 틀렸으므로, 개선이 정답 수정 때문만은 아닙니다.
- 영수증 단위 쌍대 부트스트랩(20,000회) 95% 구간은 블라인드 정답 기준 ΔCER −0.13%p [−0.32, +0.06]입니다. **0을 포함하므로 개선이 일반화된다고 단정할 수 없습니다.**
- 같은 레시피를 seed만 바꿔 다섯 번 더 학습했습니다(seed 43~47). 원래 정답 기준 편집 수는 평균 445.4 ± 10.4개(범위 430~457)로, 이전 모델 455개보다 평균적으로 적지만 차이가 seed 간 편차와 비슷합니다. v2.0(440개)은 6개 중 2위이며 최고값은 아닙니다.
- 이 51장은 개발 중 모델 선택에 쓰였으므로 v2.0 수치는 다소 낙관적일 수 있습니다.

### 3.2 새 영수증 28장 (Dev-Holdout-28, 참고)

개발과 모델 선택에 쓰지 않은 새 사진 28장입니다. 학습과 검증 자료 2,017개 경로와 대조해 같은 사진과 근접 이미지가 0건이었습니다.

| 항목 | 이전 모델 | v2.0 |
|---|---:|---:|
| 결제금액 완전일치 | 26/28 | 27/28 |

정답 금액은 모델 출력을 보기 전에 고정했지만 아직 사람 검수를 거치지 않았습니다. 모델 간 차이는 1건이고 95% 구간이 0을 포함하므로 우열을 주장하지 않습니다.

### 3.3 줄 단위 결과 (Dev-Val-51에서 자른 고정 크롭)

| 평가 | v2.0 |
|---|---:|
| 학습 검증 규격 1,339줄 (높이 48, 폭 320, CTC 디코딩) | 줄 완전일치 1,154/1,339 (86.18%), CER 2.36% |
| 고정 크롭 1,442줄, 최신 검수 정답 | 줄 완전일치 1,253/1,442 (86.89%) |

v1.0은 고정 크롭 1,438줄의 이전 블라인드 정답에서 1,265줄(87.97%)을 맞혔습니다. 줄 단위 수치는 검출기 누락이 빠진 값이라 영수증 전체 E2E 수치와 직접 비교할 수 없습니다.

### 3.4 OOD-Guard-25 (보조 지표)

| 항목 | 이전 모델 | v2.0 |
|---|---:|---:|
| 전체 편집 수 (정답 문자 14,121) | 559개 (3.96%) | 511개 (3.62%) |
| 긴 줄(폭/높이 > 6.67) 편집 수 | 300개 | 283개 |

이전 README와 모델 카드는 이 25장을 “미노출 매장”으로 소개했지만, 재검증 결과 **독립 테스트로 볼 수 없습니다.**

- 25장 모두 KORIE의 test 페이지와 연결되며, 그중 17장에서 잘라낸 필드 114개가 v2.0의 조상 모델(KORIE Round-2) 학습 목록에 있었습니다. 사진 단위와 필드 크롭 단위로 따로 분할한 것이 원인입니다.
- 정답 영역이 당시 검출기 좌표와 같아, 검출기가 놓친 줄은 측정하지 못합니다.
- 개발 중 모델 선택에 사용했습니다.

따라서 “같은 검출 조건에서 인식기만 바꾼 비교”로만 해석하세요.

## 4. 수치를 인용할 때

| 구분 | 수치 | 조건 |
|---|---|---|
| 인용 가능 | Dev-Val-51 E2E (원래 정답, 블라인드 정답, 미수정 1,398줄) | 모델 선택에 쓴 검증셋임을 함께 표기 |
| 인용 가능 | 줄 단위 1,339줄, 1,442줄 | 줄 크롭 기준임을 표기 |
| 제한 | Dev-Holdout-28 금액 | 28건 표본, 사람 검수 전, 우열 주장 금지 |
| 제한 | OOD-Guard-25 | 보조 지표, “미노출” 또는 “독립 테스트”로 쓰지 않음 |
| 제외 | 아래 5절의 57장 비교 | 학습 사진과 겹침 |

## 5. 참고: 공식 모델과의 57장 비교 (학습 자료와 겹침)

이전 README 첫 화면에 있던 비교입니다. 재검증 결과 **57장 중 36장이 v2 학습에 쓴 기존 199장과 원본 해시와 픽셀이 일치**했고, 그 사진에 속한 평가 줄이 1,304줄 중 706줄입니다. v2의 성능 근거로 쓰지 마세요. 공식 모델끼리의 비교로만 참고하세요.

| 모델 | 가중치 | 문자 오류율 | 공백 제외 문자 오류율 | 줄 완전일치율 |
|---|---:|---:|---:|---:|
| 공식 범용 PP-OCRv5 모바일 | 16.46 MB | 53.66% | 49.57% | 27.76% |
| 공식 한국어 PP-OCRv5 모바일 | 13.34 MB | 7.42% | 3.73% | 62.50% |
| KORIE 2차 튜닝 | 13.34 MB | 8.37% | 5.39% | 60.51% |
| 스마트폰 영수증 v2 (학습 겹침) | 13.34 MB | 3.35% | 2.03% | 78.30% |

[평가 조건](./releases/v2/README.md), [원시 집계 CSV](./releases/v2/benchmark.csv)

## 6. 빠른 시작

```bash
pip install -r requirements.txt
# GPU 환경에서는 CUDA 버전에 맞는 paddlepaddle-gpu를 설치하세요.

# 기본 실행 (PP-OCRv5_mobile_det + v2 인식기)
python predict.py receipt.jpg

# CPU 실행과 JSON 저장
python predict.py receipt.jpg --device cpu --json-out result.json

# 긴 영수증의 작은 숫자 검출 강화 (로컬 PP-OCRv6_medium_det_infer 사용)
python predict.py receipt.jpg --det-model-dir ./PP-OCRv6_medium_det_infer

# v1.0으로 실행
python predict.py receipt.jpg --rec-model-dir ./model
```

Python에서 직접 호출:

```python
from huggingface_hub import snapshot_download
from paddleocr import PaddleOCR

rec_dir = snapshot_download(repo_id="Beeam9/ko-receipt-ppocrv5-rec")  # main = v2.0

ocr = PaddleOCR(
    text_detection_model_name="PP-OCRv5_mobile_det",
    text_recognition_model_name="korean_PP-OCRv5_mobile_rec",
    text_recognition_model_dir=rec_dir,
    use_doc_orientation_classify=False,
    use_doc_unwarping=False,
    use_textline_orientation=False,
    text_det_limit_side_len=1600,
    text_det_unclip_ratio=1.479,
    device="gpu:0",  # 또는 "cpu"
)

for res in ocr.predict("receipt.jpg"):
    for text, score in zip(res["rec_texts"], res["rec_scores"]):
        print(f"[{score:.4f}] {text}")
```

## 7. 이전 README에서 바뀐 점

- 첫 화면의 57장 비교를 v2 성능 근거에서 제외했습니다(5절).
- “미노출 매장 25장”, “미노출 폴리곤 홀드아웃” 표현을 지웠습니다. 이 25장은 개발 중 조기 종료와 모델 선택에 썼고, 조상 모델 학습과 일부 겹칩니다.
- 이전 3절 표(Archive val/test, holdout)는 v1.0(`b1a_ep10`) 결과였습니다. 현재 배포본 v2.0의 재검증 수치로 바꿨습니다.
- `predict.py`가 v1.0(`model/`)이 아니라 v2.0(`releases/v2/model/`)을 기본으로 쓰도록 고쳤습니다.
- `benchmark_summary.json`을 v2.0 재검증 수치로 바꾸고, v1.0 수치는 `v1_0_legacy`에 남겼습니다.

## 8. 한계

- 평가 표본이 작습니다(E2E 51장, 25장, 28장). 영수증 단위 신뢰구간이 0을 포함하는 비교가 있습니다.
- 학습은 고정 폭 320×48로 하고 추론은 비례 폭으로 해서, 폭이 넓은 줄(마스킹 카드번호, 긴 안내문)에서 오류가 높습니다.
- 심하게 구겨진 종이, 강한 반사, 큰 기울기에서는 검출 박스가 잘릴 수 있습니다.
- 재검증 중 격리 대상이던 영수증 ID 2개(47줄)가 학습 목록에 남아 있던 것을 찾았습니다. 경로 검사식이 ID 뒤 밑줄을 놓친 경우였으며, 이 두 ID는 Dev-Val-51과 OOD-Guard-25에 포함되지 않습니다.

## 9. 저장소 구성

```text
.
├── releases/v2/
│   ├── model/                # v2.0 추론 그래프, 가중치, 설정 (HF main과 동일)
│   ├── README.md             # 57장 비교 조건
│   └── benchmark.csv         # 57장 비교 원시 집계
├── model/                    # v1.0 추론 가중치 (HF 태그 v1.0과 동일)
│   └── provenance.json       # v1.0 체크포인트와 BN 보존 기록
├── benchmark_summary.json    # v2.0 재검증 요약과 v1.0 이전 수치
├── predict.py                # E2E 추론 스크립트
├── requirements.txt
└── LICENSE                   # Apache-2.0 (기반 모델: PaddleOCR PP-OCRv5)
```
