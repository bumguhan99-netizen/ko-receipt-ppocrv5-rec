# Korean Smartphone Receipt OCR (`ko-receipt-ppocrv5-rec`)

[![Hugging Face Model](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Beeam9%2Fko--receipt--ppocrv5--rec-yellow)](https://huggingface.co/Beeam9/ko-receipt-ppocrv5-rec)
[![Base Model](https://img.shields.io/badge/Base-PP--OCRv5__mobile__rec-blue)](https://github.com/PaddlePaddle/PaddleOCR)
[![License](https://img.shields.io/badge/License-Apache%202.0-green.svg)](./LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB)](https://www.python.org/)

## v2 모델 다운로드

아래 세 파일을 같은 폴더에 저장하면 PaddleOCR의 `text_recognition_model_dir`로 사용할 수 있습니다. 저장소에서 바로 실행할 때는 `releases/v2/model`을 지정하세요.

[가중치 다운로드 · 13.34 MB](https://raw.githubusercontent.com/bumguhan99-netizen/ko-receipt-ppocrv5-rec/d5887f0f3eed89e623e488710413999b848aedb3/releases/v2/model/inference.pdiparams) · [추론 그래프 다운로드](https://raw.githubusercontent.com/bumguhan99-netizen/ko-receipt-ppocrv5-rec/d5887f0f3eed89e623e488710413999b848aedb3/releases/v2/model/inference.json) · [설정·문자 사전 다운로드](https://raw.githubusercontent.com/bumguhan99-netizen/ko-receipt-ppocrv5-rec/d5887f0f3eed89e623e488710413999b848aedb3/releases/v2/model/inference.yml)

## 스마트폰 영수증 인식기 4종 비교

영수증 57장에서 잘라낸 동일한 1,304줄을 각 모델에 입력했습니다. 같은 크기의 공식 한국어 모델과 비교해 v2가 줄 전체를 정확히 읽은 건수는 **815줄에서 1,021줄로** 늘었습니다.

| 모델 | 가중치 | 문자 오류율 ↓ | 공백 제외 문자 오류율 ↓ | 줄 완전일치율 ↑ | 숫자·쉼표 줄 완전일치 ↑ |
|---|---:|---:|---:|---:|---:|
| 공식 범용 PP-OCRv5 모바일 | 16.46 MB | 53.66% | 49.57% | 27.76% | 288/328 |
| 공식 한국어 PP-OCRv5 모바일 | 13.34 MB | 7.42% | 3.73% | 62.50% | 315/328 |
| KORIE 2차 튜닝 | 13.34 MB | 8.37% | 5.39% | 60.51% | 315/328 |
| **스마트폰 영수증 v2** | **13.34 MB** | **3.35%** | **2.03%** | **78.30%** | **320/328** |

검출기와 정산 보정을 끄고 인식기만 평가했습니다. v2 학습 자료와 이 테스트셋의 중복 여부는 확인하지 못했습니다. [평가 조건](./releases/v2/README.md) · [원시 집계 CSV](./releases/v2/benchmark.csv)

> **실제 스마트폰으로 촬영한 한국어 열전사 영수증(저대비·미세 숫자·구김·다단 영수증)** 환경에서 발생하는 도메인 과적합과 미노출 매장 어휘 망각(Catastrophic Forgetting)을 해결한 경량 한국어 OCR 인식기 프로젝트입니다.
>
> **Hugging Face 가중치 배포**: [`Beeam9/ko-receipt-ppocrv5-rec`](https://huggingface.co/Beeam9/ko-receipt-ppocrv5-rec) (`13.34 MB` 경량 추론 모델)

---

## 1. 프로젝트 핵심 요약 (Key Highlights)

- **문제 정의**: 소규모 도메인 영수증 데이터로 `PP-OCRv5` 인식기를 20~30 에폭 단순 파인튜닝하면 학습 매장에서는 정확도가 오르지만, **처음 보는 타 매장(Holdout)의 상품명과 긴 문자열에서 어휘 망각 및 오인식이 급증**하고 BatchNorm 이동통계 드리프트로 추론 일관성이 무너지는 문제가 발생했습니다.
- **핵심 해결 전략**:
  1. **가중치 공간 선형 보간 (`WiSE-FT`, `alpha=0.90`) 출발점 설계**: 범용 한국어 사전학습 표현력을 보존한 보간 체크포인트에서 파인튜닝을 시작해 어휘 망각을 억제했습니다.
  2. **BatchNorm 이동통계 무결성 보존 (`0 / 151` 레이어 드리프트 0)**: 소규모 배치 파인튜닝 및 추론 모델 Export 과정에서 러닝 통계가 오염되지 않도록 통제했습니다.
  3. **블라인드 검증 기반 조기 종료 (`10 Epochs / 1,520 Steps`)**: 모델 예측을 가린 블라인드 감사(Blind Audit) GT와 미노출 폴리곤 홀드아웃(25장, 1,601줄) 교차 검증으로 전 구간 일반화 최적점을 확보했습니다.
  4. **유연한 검출기 결합 (소형 1자리 수량 Recall `+16.2%p`)**: 기본 `PP-OCRv5_mobile_det`와 즉시 결합되며, 긴 영수증에서 `PP-OCRv6_medium_det` + SAHI 타일링 결합 시 1자리 숫자 검출 재현율을 **`68.9% → 85.1%`**로 끌어올렸습니다.

---

## 2. 파이프라인 아키텍처 (Pipeline Architecture)

```mermaid
flowchart LR
    IMG["스마트폰 영수증 이미지"] --> DET["Text Detector<br/>기본: PP-OCRv5_mobile_det<br/>확장: PP-OCRv6_medium_det + SAHI"]
    DET --> CROP["라인 폴리곤 정류 크롭<br/>(H=48px 종횡비 보존)"]
    CROP --> REC["ko-receipt-ppocrv5-rec<br/>(SVTR_LCNet · 13.34MB)<br/>WiSE-FT + BN-Preserved"]
    REC --> OUT["행 단위 텍스트 및 신뢰도 출력<br/>(JSON / CLI)"]
```

---

## 3. 정량 벤치마크 성능 (Benchmark Results)

공식 `PP-OCRv6_medium_det` 결합 기준, 스마트폰 촬영 한국어 영수증 평가셋 전 구간에서 기준선(`replay_bn_frozen/ep12`) 대비 일관된 오류율(CER) 감소를 달성했습니다.

| 평가 데이터셋 | 평가 지표 | 기준선 (`replay_ep12`) | **`ko-receipt-ppocrv5-rec` (`b1a_ep10`)** | 개선폭 ($\Delta$) |
| :--- | :--- | :---: | :---: | :---: |
| **Archive `val`** (51장, 1,438줄 · 블라인드 감사 GT) | 단일 줄 CER (공백 포함) | `1.97%` | **`1.68%`** | **`-0.29%p`** |
| **Archive `val`** (51장, 1,438줄 · 블라인드 감사 GT) | 단일 줄 CER (공백 제거) | `1.16%` | **`1.03%`** | **`-0.13%p`** |
| **Archive `test`** (51장 · 블라인드 감사 GT) | E2E `span_ns` CER (공백 제거) | `3.91%` | **`3.71%`** (`495 / 13,341`) | **`-0.20%p`** |
| **Unseen Polygon `holdout`** (미노출 25장, 1,601줄) | 1:1 CER (공백 포함) | `4.62%` (722편집) | **`4.12%`** (643편집) | **`-0.50%p`** |
| **Unseen Polygon `holdout`** (미노출 25장, 1,601줄) | 1:1 CER (공백 제거) | `3.20%` (452편집) | **`3.15%`** (445편집) | **`-0.05%p`** |

---

## 4. 빠른 시작 (Quickstart)

### 4.1 설치 (Installation)

```bash
pip install -r requirements.txt
```
*(GPU 환경에서는 CUDA 버전에 맞는 `paddlepaddle-gpu`를 설치하세요.)*

### 4.2 CLI 추론 실행

본 저장소의 `./model` 폴더에 추론 가중치가 내장되어 있으면 로컬 가중치를 우선 사용하며, 없을 경우 Hugging Face Hub(`Beeam9/ko-receipt-ppocrv5-rec`)에서 자동으로 다운로드합니다.

```bash
# 1) 기본 실행 (PP-OCRv5_mobile_det 자동 로드 + 본 인식기)
python predict.py receipt.jpg

# 2) CPU 환경 실행 및 JSON 파일 저장
python predict.py receipt.jpg --device cpu --json-out result.json

# 3) 긴 영수증 소형 숫자 검출 강화 (로컬 PP-OCRv6_medium_det_infer 결합)
python predict.py receipt.jpg --det-model-dir ./PP-OCRv6_medium_det_infer
```

### 4.3 Python 코드에서 직접 호출

```python
from huggingface_hub import snapshot_download
from paddleocr import PaddleOCR

rec_dir = snapshot_download(repo_id="Beeam9/ko-receipt-ppocrv5-rec")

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

---

## 5. 한계점 분석 및 엔지니어링 인사이트 (Known Limitations)

- **초장문 행 (`H=48px` 기준 폭 `W > 480px`) 종횡비 격차**: 학습 시 고정 폭(`320×48`) 리사이즈와 추론 시 동적 비례 폭 간의 차이로 인해, 마스킹 카드번호(`****`)나 긴 안내문 구간에서는 일반 줄(`W ≤ 320px`, 공백 제거 CER `2.82%`) 대비 오류율(`3.90%`)이 높게 측정되었습니다.
- **극단적 물리 훼손**: 심하게 구겨진 열전사지, 강한 빛 반사, 급격한 촬영 기울기 환경에서는 검출 박스가 잘리거나 인식 신뢰도가 낮아질 수 있습니다.

---

## 6. 저장소 구성 및 무결성 정보 (Repository Structure)

```text
.
├── model/
│   ├── inference.json        # Paddle 추론 그래프 구조
│   ├── inference.pdiparams   # 인식기 가중치 (13.34 MB, SHA-256 검증됨)
│   ├── inference.yml         # 전처리 및 한국어 사전 설정
│   └── provenance.json       # BN 보존 및 체크섬 메타데이터
├── predict.py                # 로컬 / Hugging Face 호환 E2E 추론 스크립트
├── requirements.txt          # 실행 의존성 목록
└── LICENSE                   # Apache-2.0 License
```

- **`inference.pdiparams` SHA-256**: `bda92492779f64aaa44816319a09d8a743d421faf0f41510f0fbe12ed94392d7`
- **License**: Apache License 2.0 (Base model: PaddleOCR `PP-OCRv5`)
