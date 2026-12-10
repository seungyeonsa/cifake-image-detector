# OmniAID v2 CIFAKE transfer experiment

Historical initial OmniAID comparison, superseded by the Arena-adapted model now served on 8082. This report records why the first CIFAKE-only fine-tune was not selected; the current model, checkpoint, and operating threshold are documented in `omniaid_arena_adaptation.md`.

## Model and provenance

- Model: OmniAID v2 CLIP ViT-L/14@336, six experts, rank 1, top-k 2, hybrid semantic/artifact router.
- Official repository/code: https://github.com/yunncheng/OmniAID (MIT; source snapshot commit `5217acb525892c33f5a30cdf96d37f08f008a164`). The implementation in `foodproof/omniaid_v2.py` is copied from the authors' `models/OmniAID.py`; see `foodproof/OMNIAID_LICENSE`.
- Official checkpoint: `Yunncheng/OmniAID`, revision `279cae7398ac6636f46fc4668f755f11210b36bf`; file `ckpt/checkpoint_omniaid_v2.pth`; SHA-256 `919338928cab88cef1e6e4b85777749c74bdff6a1796fcd7e43a91422327f906`. The Hub model card labels the repository MIT. Checkpoint and code licenses are recorded separately in the model card.
- Paper: OmniAID, ICML 2026 proceedings, https://proceedings.mlr.press/v306/guo26ag.html. It introduces a semantic expert plus a universal artifact expert; the original benchmark is not this CIFAKE food-photo experiment.
- Backbone config is the published CLIP ViT-L/14@336 shape. The full checkpoint includes the CLIP feature extractor and all experts/router/head, so the runner initializes architecture and then requires all 2,804 checkpoint keys to load. It does not silently fall back to random weights.
- CIFAKE source: `dragonintelligence/CIFAKE-image-dataset`, pinned source revision `6eebd6090fe3c0d9d44f899a25f0a34e3c2dad31`; source description gives 32x32 CIFAR-10 real photos and Stable Diffusion 1.4 fakes. The existing manifest uses seed `20261207` and deduplicates exact hashes across splits. Training/validation/test counts are written in `data/cifake/data_audit.json`. This is a low-resolution single-generator benchmark, not real delivery-food evidence.

## Isolation and reproduction

Use Python 3.10 and a Titan Xp-compatible CUDA 11.8 PyTorch build. Do not install the OmniAID requirements into the live service environment.

On this host the cuDNN convolution engine failed for the 336-pixel CLIP patch embedding on Titan Xp, while the native PyTorch CUDA path ran successfully. The runner therefore disables cuDNN for this experiment; measured throughput includes this host-specific workaround.

```bash
python3.10 -m venv .venv-omniaid
source .venv-omniaid/bin/activate
pip install --extra-index-url https://download.pytorch.org/whl/cu118 -r requirements-omniaid.txt
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
python scripts/download_omniaid_checkpoint.py
python scripts/run_omniaid.py --mode smoke --checkpoint outputs/pretrained/omniaid_v2/ckpt/checkpoint_omniaid_v2.pth
python scripts/run_omniaid.py --mode baseline --checkpoint outputs/pretrained/omniaid_v2/ckpt/checkpoint_omniaid_v2.pth --batch 2
python scripts/run_omniaid.py --mode train --checkpoint outputs/pretrained/omniaid_v2/ckpt/checkpoint_omniaid_v2.pth --max-train 4096 --epochs 1 --batch 1
```

Set `CUDA_VISIBLE_DEVICES` to an unused GPU before each run. The train mode freezes the ViT and MoE expert weights and fine-tunes only the expert router and binary head on a balanced, seeded 4,096-image CIFAKE training subset. The validation AUROC selects the epoch. The held-out test is evaluated once after selection. A smaller `--limit-val` or `--limit-test` is only for smoke runs and must be reported as a subset.

Experiment outputs belong in `outputs/omniaid_v2_cifake_trial/` and are not committed. By explicit request, the fine-tuned checkpoint is now served by an isolated local demo on port 8080; the existing 8082 CNN service remains unchanged.

### Isolated demo server

The demo requires the OmniAID Python environment and an unused CUDA device. It loads the fine-tuned `state_dict` strictly and refuses CPU/random-weight fallback.

```bash
CUDA_VISIBLE_DEVICES=<unused GPU index> python -m foodproof.omniaid_server
```

Open `http://127.0.0.1:8080`. `GET /health` reports the loaded checkpoint and key count; `POST /api/analyze` accepts multipart field `file`. This endpoint returns an uncalibrated CIFAKE score and has no localization output. It is an experiment interface, not a refund decision tool.

## Run completed on Titan Xp

The official OmniAID v2 checkpoint was loaded with all 2,804 state-dict entries matched. The run used PyTorch 2.1.0+cu118, Transformers 4.44.2, CUDA 11.8, and NVIDIA TITAN Xp. Fine-tuning completed one epoch over a seeded balanced subset of 4,096 CIFAKE training images (2,048 per class), batch size 2, router/head trainable, ViT/MoE experts frozen. The epoch took 2,932.8 seconds. The selected checkpoint was the best validation AUROC (only one epoch was run).

| Model | Test n | AUROC | AUPRC | Accuracy @ 0.5 | AI recall @ 0.5 | Real FPR @ 0.5 | Median latency/image |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Existing 4-stage CNN | 19,962 | 0.9936 | 0.9937 | 95.95% | 94.53% | 2.63% | 0.12 ms |
| OmniAID v2 official, unchanged | 19,962 | 0.6433 | 0.6637 | 51.21% | 2.26% | 0.02% | 267.93 ms |
| OmniAID v2, router/head fine-tuned | 19,962 | 0.9362 | 0.9364 | 87.35% | 84.14% | 9.46% | 158.05 ms |

The fine-tuned OmniAID AUROC difference versus the active CNN on the exact same 19,962 test IDs was -0.05740; a paired stratified bootstrap (2,000 replicates, seed 20261207) gave 95% CI [-0.06071, -0.05387]. At threshold 0.5, the fine-tuned model had 946 false positives among 10,000 real test images versus 263 for the CNN. It is therefore not the better default for this dataset and was not integrated into 8082. The experiment shows substantial adaptation gain over the unchanged OmniAID checkpoint, but not superiority over the current model.

Artifacts: `omniaid_pretrained_baseline.json`, `omniaid_v2_training_log.json`, `omniaid_v2_cifake_router_head.pt`, `omniaid_v2_finetuned_test.json`, `omniaid_v2_finetuned_test_predictions.csv`, and `finetuned_comparison/same_test_comparison.json` under `outputs/omniaid_v2_cifake_trial/`. The checkpoint is local and intentionally not committed.

## Scope and interpretation

- Task: image-level real-versus-AI classification, trained and assessed on CIFAKE labels; not localization, not inpainting detection, not fraud intent.
- This experiment does not evaluate Gemini/GPT image generation, high-resolution food photos, JPEG/social-media robustness, or partial edits.
- The OmniAID score is a model score, not a calibrated probability of manipulation or fraud. No automated refund decisions.
- The previous CNN test score remains in `outputs/cifake_detector_titanxp/evaluation.json` and is the fixed comparison baseline. Report sample counts and compare on the exact same manifest test rows.
