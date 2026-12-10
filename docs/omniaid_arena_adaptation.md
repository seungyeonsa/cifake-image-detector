# OmniAID v2 food/Gemini test adaptation

## Result in one line

The selected OmniAID v2 router/head checkpoint was trained only on CIFAKE and AI Detector Arena v0.1. On the fixed, balanced user test subset (76 real photos + 76 Gemini-labeled images), the validation-selected threshold `0.4323500097` produced 80.26% accuracy, with 3 real photos incorrectly flagged as AI (3.95%). The prior OmniAID checkpoint at 0.5 produced 66.45% accuracy and 14 such false positives. The balanced sample has only 152 images; its accuracy Wilson 95% interval is 73.2–85.8%, so 80% is not established as a stable population result.

## User ZIPs stayed test-only

`Gemini_Generated_Image_irw4j8irw4j8irw4.zip` and `real_data.zip` were not used to train or select the checkpoint or threshold. The full archives contain 164 Gemini-labeled images and 76 real-labeled photos. The 76:76 sample contains all 76 real photos and a seed-`20261210` random sample of 76 Gemini images, selected independently of model scores. Labels come from the supplied archive names and were not independently verified.

## Training data and split

The additional dataset is [AI Detector Arena v0.1](https://github.com/AI-Detect-Arena/benchmark-dataset), downloaded from its [published dataset archive](https://aidetectarena-benchmark.nyc3.cdn.digitaloceanspaces.com/datasets-archive/benchmark-v0.1.zip). Its release describes 2,038 balanced AI-generated and real images across food and five other categories, from 17 generator families. The downloaded archive had 2,038 image files; its metadata listed 2,050 rows, 12 of which referred to absent files. Seven exact SHA-256 duplicate rows were kept in the same split. The manifest and audit are in `outputs/ai_detector_arena_v01/`.

For generator separation, all 60 Gemini 3 Pro and 60 GPT Image 1.5 samples were reserved for the Arena test split. The remaining examples were split by SHA-256 group, stratified by label/category/generator. The actual manifest counts are:

| Split | Real | AI generated | Total |
|---|---:|---:|---:|
| Train | 711 | 628 | 1,339 |
| Validation | 150 | 96 | 246 |
| Test | 159 | 294 | 453 |

The food-only rows were 118 real + 105 AI in train, 26 real + 16 AI in validation, and 26 real + 49 AI in test. The adaptation therefore included food images, but the food-only train/validation sample is small.

The Arena data bundle distinguishes MIT code, CC BY 4.0 metadata/documentation, real photos under Unsplash terms, and images generated through official provider APIs. The provider terms for generated images still apply; do not assume this bundle grants commercial redistribution rights for every image. CIFAKE is used under the terms documented in its [public dataset card](https://huggingface.co/datasets/dragonintelligence/CIFAKE-image-dataset). Review the upstream image and model terms before commercial use.

## Model and training performed

- Model: OmniAID v2, CLIP ViT-L/14 at 336 px, official pretrained checkpoint `checkpoint_omniaid_v2.pth`.
- Trainable parameters: router and binary head only; the ViT/MoE feature weights stayed frozen.
- First adaptation: 8,192 balanced CIFAKE train images, one epoch, Titan Xp, batch 2. CIFAKE validation accuracy was 91.05%, AUROC 0.9657 and FPR 11.92% at 0.5. The new experiment folder is `outputs/omniaid_v2_cifake_8192_20261210/`.
- The first-stage checkpoint's held-out CIFAKE test (19,962 images) was evaluated after training: accuracy 91.14%, AUROC 0.9661, AUPRC 0.9658, and FPR 11.63% at 0.5 (`[[8837, 1163], [606, 9356]]`). This CIFAKE test was not used to choose the Arena adaptation or the final threshold.
- Second adaptation: all 1,339 Arena train images, one epoch, Titan Xp, batch 2. Optimizer and loss are the existing runner defaults: AdamW at `2e-5`, weight decay `0.01`, class-weighted cross entropy plus the configured MoE balance term. The selected epoch was 1 by validation AUROC.
- Candidate selection: two Arena-adapted candidates were compared on Arena validation only. Under a validation real-FPR cap of 5%, both had 91.87% accuracy; the candidate initialized from the 8,192-image CIFAKE checkpoint had lower validation FPR (3.33% vs 4.00%) and was selected. No user ZIP result was used for this choice.

The full selected checkpoint is `outputs/omniaid_v2_arena_after_cifake8192_20261210/omniaid_v2_cifake_router_head.pt`, SHA-256 `da965cea4c6ea3f22323fb6cafd096902bac4668a8a6f479775e655ce39849ce`. It is about 3.1 GB and remains local. Because only six router/head tensors differ from the pinned official base, the Git repository carries the compact `outputs/omniaid_release/omniaid_v2_arena_adapter.pt` (1,066,162 bytes; SHA-256 `f67e5ef5f96b3e8ded49f4c552607a29fa23c194c0bc4e14670f97fa7d1fce6f`). The loader checks the exact official base SHA before applying those tensors. Training history, validation predictions, and test predictions remain in the experiment output folders.

## Threshold and evaluation

The serving score is an uncalibrated OmniAID sigmoid score, not a real-world probability. Thresholds came from the separate 246-image Arena validation split:

- Maximum validation accuracy: threshold `0.4323500097`; validation accuracy 92.68%, real FPR 7.33%.
- More conservative alternative: threshold `0.6773552895`; validation accuracy 91.87%, real FPR 4.00%.

The service uses the first threshold to prioritize the requested accuracy while checking whether false positives also fall on the user test. At that threshold, the Arena test (453 images, including the Gemini/GPT-held-out examples) measured 86.09% accuracy and 15.72% real FPR. At the conservative threshold it measured 82.78% accuracy and 6.29% real FPR. This difference shows that the false-positive rate changes with the image distribution; the validation cap is not a guarantee for new photos.

On the user's fixed 76:76 balanced sample at threshold `0.4323500097`:

| Metric | Result |
|---|---:|
| Accuracy | 80.26% (122/152; Wilson 95% interval 73.2–85.8%) |
| Confusion matrix, true rows real/fake, predicted columns real/fake | `[[73, 3], [27, 49]]` |
| False positive: real photo → AI suspected | 3/76 (3.95%; Wilson 95% interval 1.35–10.97%) |
| False negative: Gemini image → not flagged | 27/76 |
| Fake recall | 64.47% (Wilson 95% interval 53.3–74.3%) |

At the conservative threshold `0.6773552895`, the same balanced sample had 70.39% accuracy, 1 false positive, and 44 false negatives. The full, unbalanced 240-image set at the serving threshold had 75.00% accuracy (76 real, 164 fake), 3 false positives and 57 false negatives. Its balanced accuracy was 80.65%. The 76:76 result is the primary comparison because it does not let the larger fake class dominate accuracy.

The former OmniAID checkpoint's balanced result at its fixed threshold 0.5 was 66.45%, with 14 false positives and 37 false negatives. These are small-set estimates. They do not show that the detector can establish image authenticity, customer intent, or fraud.

## API/UI status

The adapted checkpoint is configured for service on **http://127.0.0.1:8082** and also remains available on **http://127.0.0.1:8080**, both at threshold `0.4323500097`. `GET /health` reports the loaded checkpoint and threshold. Uploaded photos are analyzed in memory and are not added to the training set.

The model performs whole-image classification only. It does not localize a manipulated region or distinguish generated images from partial AI edits.

## Reproduction

Download and extract the public Arena release, then create the manifest:

```bash
mkdir -p data/ai_detector_arena_v01
curl -L 'https://aidetectarena-benchmark.nyc3.cdn.digitaloceanspaces.com/datasets-archive/benchmark-v0.1.zip' -o /tmp/ai_detector_arena_benchmark_v0.1.zip
unzip -q /tmp/ai_detector_arena_benchmark_v0.1.zip -d data/ai_detector_arena_v01
python scripts/prepare_ai_detector_arena.py --root data/ai_detector_arena_v01/benchmark-v0.1 --out outputs/ai_detector_arena_v01/manifest.csv
```

The following commands assume the OmniAID venv, official weights, and prepared CIFAKE files are present. Select a free Titan Xp in `CUDA_VISIBLE_DEVICES`.

```bash
CUDA_VISIBLE_DEVICES=3 /tmp/omniaid-venv/bin/python scripts/run_omniaid.py \
  --mode train --manifest data/cifake/manifest.csv \
  --checkpoint /tmp/omniaid-v2/ckpt/checkpoint_omniaid_v2.pth \
  --batch 2 --epochs 1 --max-train 8192 \
  --out outputs/omniaid_v2_cifake_8192_20261210

CUDA_VISIBLE_DEVICES=5 /tmp/omniaid-venv/bin/python scripts/run_omniaid.py \
  --mode train --manifest outputs/ai_detector_arena_v01/manifest.csv \
  --checkpoint outputs/omniaid_v2_cifake_8192_20261210/omniaid_v2_cifake_router_head.pt \
  --batch 2 --epochs 1 --max-train 0 \
  --out outputs/omniaid_v2_arena_after_cifake8192_20261210

python scripts/calibrate_omniaid_threshold.py \
  --validation outputs/omniaid_v2_arena_after_cifake8192_20261210/omniaid_v2_validation_predictions.csv \
  --test outputs/omniaid_v2_arena_after_cifake8192_20261210/omniaid_v2_finetuned_test_predictions.csv \
  --max-real-fpr 0.05 \
  --out outputs/omniaid_v2_arena_after_cifake8192_20261210/calibration_test_metrics.json

CUDA_VISIBLE_DEVICES=3 OMNIAID_BASE_CHECKPOINT="$PWD/outputs/pretrained/omniaid_v2/ckpt/checkpoint_omniaid_v2.pth" \
  OMNIAID_CHECKPOINT="$PWD/outputs/omniaid_release/omniaid_v2_arena_adapter.pt" \
  OMNIAID_THRESHOLD=0.4323500096797943 PORT=8082 \
  /tmp/omniaid-venv/bin/python -m foodproof.omniaid_server
```

The user ZIP evaluation is performed separately with `scripts/eval_omniaid_unseen_zip.py`; never pass those ZIPs to the training command. Balanced metrics and per-image outputs are in `outputs/omniaid_v2_arena_after_cifake8192_20261210/user_target_eval_20261210/`.
