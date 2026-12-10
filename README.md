# FoodProof · OmniAID 이미지 판별 데모

**현재 모델:** OmniAID v2에 CIFAKE와 AI Detector Arena v0.1로 router/head를 추가 학습한 이진 분류기입니다. 8082가 이 모델과 기존 검토 UI를 사용합니다.

**요약:** 사용자가 제공한 76 real + 76 Gemini 표본에서 threshold `0.4323500097` 기준 정확도 80.26%, real→AI 오탐 3/76(3.95%)이었습니다. 정확도의 95% Wilson 구간은 73.2–85.8%입니다. 이는 소규모 고정 표본 결과이며 서비스 성능 보증이 아닙니다. 실제 환불 판단이나 고객 의도 판정에 사용하면 안 됩니다.

## 1. 설치

학습 검증 환경은 Linux, Python 3.8.5, PyTorch 2.2.2 + CUDA 12.1, torchvision 0.17.2, Titan Xp 12GB였습니다. OmniAID 실행에는 CUDA GPU가 필요합니다.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-omniaid.txt
python scripts/download_omniaid_checkpoint.py --out outputs/pretrained/omniaid_v2
```

다운로더는 공식 OmniAID v2 저장소의 고정 revision을 받고 SHA-256을 검사합니다. fine-tune 어댑터는 `outputs/omniaid_release/omniaid_v2_arena_adapter.pt`에 포함됩니다. 공식 base 모델 약 3.1GB는 별도 다운로드가 필요합니다. 코드/데이터/가중치의 조건은 [모델·데이터 기록](docs/omniaid_arena_adaptation.md)을 확인하세요.

## 2. 8082 실행

```bash
CUDA_VISIBLE_DEVICES=0 OMNIAID_BASE_CHECKPOINT="$PWD/outputs/pretrained/omniaid_v2/ckpt/checkpoint_omniaid_v2.pth" \
OMNIAID_CHECKPOINT="$PWD/outputs/omniaid_release/omniaid_v2_arena_adapter.pt" \
OMNIAID_THRESHOLD=0.4323500096797943 PORT=8082 \
python -m foodproof.omniaid_server
```

- UI: `http://127.0.0.1:8082`
- 상태 확인: `GET /health`
- 분석 API: `POST /api/analyze` (multipart field `file`, JPG/PNG/WebP)
- CLI: `python scripts/run_omniaid.py --mode smoke --checkpoint outputs/omniaid_release/omniaid_v2_arena_adapter.pt`

모델 또는 base 체크포인트를 불러오지 못하면 서버는 명시적으로 실패하며 임의 점수로 대체하지 않습니다. 업로드 이미지는 메모리에서 분석하고 디스크에 저장하거나 자동 학습에 추가하지 않습니다.

## 3. 모델, 학습, 데이터

- 구조: OmniAID v2 ViT-L/14@336. 공식 모델의 비전/MoE 가중치는 고정하고 router와 2-class head만 미세조정했습니다.
- 학습 순서: CIFAKE train에서 균형 표본 8,192장 1 epoch, 이어서 AI Detector Arena v0.1 train에서 1 epoch. 최종 어댑터는 공식 base 대비 변경된 6개 텐서(약 1.01 MiB)만 보관합니다.
- 공식 base: [Yunncheng/OmniAID](https://huggingface.co/Yunncheng/OmniAID), revision `279cae7398ac6636f46fc4668f755f11210b36bf`; SHA-256 `919338928cab88cef1e6e4b85777749c74bdff6a1796fcd7e43a91422327f906`.
- CIFAKE: [공개 데이터 미러](https://huggingface.co/datasets/dragonintelligence/CIFAKE-image-dataset), 원 출처/이용조건은 [저자 저장소](https://github.com/jordan-bird/CIFAKE-Real-and-AI-Generated-Synthetic-Images) 참조.
- Arena: [공식 데이터 저장소](https://github.com/AI-Detect-Arena/benchmark-dataset), 분할·생성기별 표본·조건은 [실험 기록](docs/omniaid_arena_adaptation.md) 참조. 사용자 제공 ZIP은 학습 및 threshold 선택에 사용하지 않았습니다.
- 코드 환경은 `requirements-omniaid.txt`; 학습/평가 설정, 체크포인트 위치·해시, 결과 CSV/JSON은 `docs/`와 `outputs/`에 기록했습니다. 원본 이미지와 전체 3.1GB fine-tune 파일은 저장소에 넣지 않습니다.

## 4. 결과와 판정

사용자가 제공한 unseen 평가 데이터에서 균형 76:76 표본의 confusion matrix `[TN, FP, FN, TP]`는 `[73, 3, 27, 49]`였습니다. 따라서 정상 사진 3장이 AI 의심으로 분류됐고, Gemini 표본 27장은 AI 의심 기준 아래에 있었습니다. 전체 Gemini 표본 포함 결과와 Arena 독립 test 결과도 함께 공개합니다. 결과를 숨기거나 더 유리한 threshold로 사후 변경하지 않았습니다.

`0.4323500097` 이상은 **AI 생성 의심**, 이하는 **AI 생성 신호 뚜렷하지 않음**으로 표시합니다. 이 화면의 점수는 보정된 현실 세계 확률이 아닙니다. 이 모델은 이미지 수준 분류만 하며 의심 영역 위치화는 하지 않습니다. 자세한 결과와 한계는 [적응 실험 기록](docs/omniaid_arena_adaptation.md), [모델 카드](docs/omniaid_arena_model_card.md)에 있습니다.

> AI 분석은 검토를 돕는 참고 정보이며, 사진의 진위나 고객의 사기 여부를 확정하지 않습니다.

## 5. 재현 명령

```bash
# OmniAID 공개 base 가중치 다운로드 및 SHA 검증
python scripts/download_omniaid_checkpoint.py --out outputs/pretrained/omniaid_v2

# CIFAKE 데이터 다운로드 및 manifest/split 생성
python scripts/download_cifake.py
python scripts/prepare_cifake.py

# Arena 데이터 준비 및 manifest/split 감사
python scripts/prepare_ai_detector_arena.py

# 기준 모델 / 미세조정 학습 (CUDA 필요; 데이터 manifest 설정은 실험 문서 참조)
CUDA_VISIBLE_DEVICES=0 python scripts/run_omniaid.py --mode baseline
CUDA_VISIBLE_DEVICES=0 python scripts/run_omniaid.py --mode train --epochs 1

# 점수 보정/threshold 및 held-out 평가 스크립트
python scripts/calibrate_omniaid_threshold.py --help
python scripts/evaluate_balanced_target.py --help
```

정확한 기존 명령, 데이터 분할, 임계값 결정 규칙 및 측정 결과는 [재현 기록](docs/omniaid_arena_adaptation.md)에 보존했습니다. 실제 Gemini/GPT 계열 일반화는 제공된 소표본 이외에는 충분히 검증되지 않았습니다.
