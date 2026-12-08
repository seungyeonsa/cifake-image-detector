# CIFAKE AI 생성 이미지 분류기

실제 이미지와 AI 생성 이미지를 구분하는 이진 분류 연구용 MVP입니다. 기존 8082 UI/API와 같은 체크포인트를 포함합니다.

**결과 한 줄 요약 (held-out CIFAKE test 19,962장)**: 처음부터 학습한 CNN은 AUROC 0.9936, 정확도 95.95%, 실제 사진 FPR 2.63%였고, blur/texture 기준선은 AUROC 0.8780이었습니다. 단, CIFAKE는 32×32 CIFAR-10 사진과 Stable Diffusion 1.4 생성 이미지라 고해상도 실제 사진 성능을 나타내지 않습니다.

## 1. 설치

원 학습 환경: Linux, Python 3.8.5, PyTorch 2.2.2 + CUDA 12.1, torchvision 0.17.2, NVIDIA TITAN Xp 12GB. CPU에서도 추론할 수 있지만 학습에는 NVIDIA GPU와 CUDA를 권장합니다. 다른 GPU를 쓸 때 CUDA/PyTorch 호환 버전을 맞추세요.

```bash
python -m venv .venv
source .venv/bin/activate              # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

체크포인트는 저장소에 포함되어 있으므로, 아래 설치 후에는 데이터 다운로드나 재학습 없이 바로 실행할 수 있습니다.

## 2. 실행

```bash
python -m foodproof.cifake_server
```

- UI: `http://127.0.0.1:8082`
- API health: `GET /health`
- 사진 분석: `POST /api/analyze`, multipart 업로드 필드 이름 `file` (JPG/PNG/WebP)
- CLI: `python scripts/predict_cifake.py path/to/image.jpg`

서버는 체크포인트를 로드하지 못하면 분석 불가 상태를 반환합니다. 업로드는 로컬 프로세스 메모리에서 처리하며 디스크에 저장하거나 학습 데이터로 추가하지 않습니다. 실제 API smoke 응답은 [`outputs/cifake_detector_titanxp/api_smoke_result.json`](outputs/cifake_detector_titanxp/api_smoke_result.json)에 있습니다.

## 3. 모델과 판단 방식

- 구조: 사전학습 가중치 없이 처음부터 학습한 4-stage RGB CNN. 입력은 RGB 32×32로 resize하고 `(x−0.5)/0.5` 정규화합니다.
- 체크포인트: [`outputs/cifake_detector_titanxp/cifake_cnn_from_scratch.pt`](outputs/cifake_detector_titanxp/cifake_cnn_from_scratch.pt), SHA-256 `382e4f6360c3e1dfdc9ae8e6a7fc2833d2ab5b96c32d6464b710ef57b71e989e`.
- 출력 점수는 보정되지 않은 softmax 점수이며 실제 조작 확률이 아닙니다. 판단 임계값은 validation 실제 사진 점수의 분위수로 정했습니다.
- 점수 `≤ 0.0075473` (validation 실제 사진 p75): **AI 생성 신호 뚜렷하지 않음**
- `0.0075473 < 점수 < 0.2331565`: **불확실**
- 점수 `≥ 0.2331565` (validation 실제 사진 p95): **AI 생성 의심**
- 입력이 160px 미만이거나 가로세로 비율이 3:1을 넘으면 점수와 무관하게 **불확실**입니다.

“AI 생성 신호 뚜렷하지 않음”은 실제 촬영이나 사진의 진위를 보증하지 않습니다. 이 모델은 전체 이미지 분류이며 국소 조작 영역을 표시하지 않습니다.

## 4. 데이터셋과 학습

- 데이터셋: [CIFAKE public mirror](https://huggingface.co/datasets/dragonintelligence/CIFAKE-image-dataset), 고정 revision `6eebd6090fe3c0d9d44f899a25f0a34e3c2dad31`.
- [원 논문](https://arxiv.org/abs/2303.14126)에 따르면 생성 클래스는 Stable Diffusion 1.4 기반입니다. 원본 이미지는 32×32입니다.
- upstream label `0=FAKE`, `1=REAL`을 준비 스크립트에서 `1=AI 생성`, `0=실제 사진`으로 바꿨습니다.
- 원 저자 저장소는 CIFAKE 데이터에 CIFAR-10과 동일한 MIT 라이선스 조건을 안내합니다([저자 저장소](https://github.com/jordan-bird/CIFAKE-Real-and-AI-Generated-Synthetic-Images)). 상업 이용 전에 원본 이미지와 배포 미러의 조건을 확인하세요.
- 원본 데이터는 공식 train 100,000장과 test 20,000장입니다. SHA-256 완전 중복을 제거하고 train/test 중복은 train에서 제외했습니다.

| split | 실제 사진 | AI 생성 | 합계 |
|---|---:|---:|---:|
| train | 45,000 | 43,832 | 88,832 |
| validation | 5,000 | 4,870 | 9,870 |
| test | 10,000 | 9,962 | 19,962 |

중복 정리에서 train/test 겹침 378행, train 내부 중복 920행, test 내부 중복 38행을 제거했습니다. 모든 변형은 split을 넘지 않았으며 manifest의 고유 해시 교차 중복은 0건입니다. 원본 parquet과 가공 이미지 폴더는 저장소에서 제외했습니다.

## 5. test 성능

Test set은 실제 모델 선택과 threshold 설정에 사용하지 않았습니다. 표의 FPR은 실제 사진을 AI 생성으로 잘못 의심한 비율입니다.

| 분류기 | AUROC | AUPRC | 정확도 | AI precision | AI recall | 실제 사진 FPR |
|---|---:|---:|---:|---:|---:|---:|
| Scratch CNN, threshold 0.5 | 0.99362 | 0.99368 | 0.95952 | 0.97283 | 0.94529 | 0.02630 |
| Blur/texture logistic baseline | 0.87798 | 0.87698 | 0.80087 | 0.82247 | 0.76641 | 0.16480 |

CNN의 confusion matrix `[TN, FP, FN, TP]`는 `[9737, 263, 545, 9417]`입니다. CNN AUROC의 stratified bootstrap 400회 95% 구간은 `[0.99288, 0.99433]`입니다. Validation p75/p95 임계값을 적용하면 test의 11.66%는 불확실, 88.34%는 확정 구간이었습니다. 전체 실제 사진 10,000장 중 511장(5.11%)이 AI 생성 의심이었습니다. 전체 지표와 샘플별 점수는 [`evaluation.json`](outputs/cifake_detector_titanxp/evaluation.json) 및 [`test_predictions.csv`](outputs/cifake_detector_titanxp/test_predictions.csv), 실제 학습 로그는 [`training_log.json`](outputs/cifake_detector_titanxp/training_log.json)에 있습니다.

## 6. 학습과 평가 재현

체크포인트를 사용하기만 한다면 이 단계는 건너뛰세요. 원본 데이터부터 다시 내려받으려면:

```bash
python scripts/download_cifake.py
python scripts/prepare_cifake.py
CUDA_VISIBLE_DEVICES=0 python scripts/train_cifake.py --epochs 8 --batch 256 --out outputs/cifake_detector_titanxp
```

`CUDA_VISIBLE_DEVICES=0`은 예시입니다. 사용 가능한 GPU 번호에 맞게 바꾸세요. 원 학습에서는 물리 GPU 1인 TITAN Xp를 사용했습니다. 데이터 다운로드는 약 50MB이며, `prepare_cifake.py`가 중복 감사와 train/validation/test 이미지 및 manifest 생성을 수행합니다. 마지막 학습 명령이 validation AUROC에 따라 체크포인트를 선택하고 고정 test set 평가까지 실행합니다. 설정은 seed `20261207`, batch 256, 8 epoch, AdamW (`lr=0.001`, `weight_decay=0.0001`), class-weighted cross entropy, random horizontal flip입니다.

## 7. 한계와 범위

- 실제 사진 클래스는 CIFAR-10, 생성 이미지는 Stable Diffusion 1.4 한 계열뿐입니다. 높은 test 점수가 이 두 데이터 출처 차이를 학습한 결과일 수 있습니다.
- 고해상도 웹 이미지, 음식·배달 환불 사진, Gemini/GPT 생성·편집, 미학습 생성기, JPEG·앱 재압축은 **미평가**입니다.
- blur/texture baseline은 CNN보다 낮았지만 CNN 결과가 smudge·blur 아티팩트만을 근거로 한다고 해석할 수 없습니다.
- pixel localization, authenticity proof, 사기 의도 판단, 자동 환불 거절 기능은 없습니다.

## 8. 파일 구성

- `foodproof/cifake_model.py`: 모델 정의
- `foodproof/cifake_server.py`: UI 및 HTTP API
- `scripts/download_cifake.py`: 고정 revision 데이터 다운로드
- `scripts/prepare_cifake.py`: SHA-256 중복 정리 및 manifest/split 구성
- `scripts/train_cifake.py`: CNN·blur/texture baseline 학습 및 test 평가
- `scripts/predict_cifake.py`: 단일 이미지 추론
- `outputs/cifake_detector_titanxp/`: 최종 체크포인트, train log, test 지표·예측
- `requirements.txt`: 설치 패키지 버전
