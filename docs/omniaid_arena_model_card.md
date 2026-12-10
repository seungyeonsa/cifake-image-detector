# Model card: OmniAID v2 Arena-adapted binary detector

## Model identity

- Name: OmniAID v2, CIFAKE + AI Detector Arena v0.1 router/head adaptation.
- Architecture: CLIP ViT-L/14 at 336 px with OmniAID MoE router and binary head.
- Checkpoint distributed with this repository: `outputs/omniaid_release/omniaid_v2_arena_adapter.pt` (SHA-256 `f67e5ef5f96b3e8ded49f4c552607a29fa23c194c0bc4e14670f97fa7d1fce6f`). It contains the six changed router/head tensors; apply it to the pinned official base checkpoint (SHA-256 `919338928cab88cef1e6e4b85777749c74bdff6a1796fcd7e43a91422327f906`).
- Full local fine-tuned checkpoint used for the experiment: `outputs/omniaid_v2_arena_after_cifake8192_20261210/omniaid_v2_cifake_router_head.pt`, SHA-256 `da965cea4c6ea3f22323fb6cafd096902bac4668a8a6f479775e655ce39849ce`.
- Serving ports: local `8080` and `8082`; threshold `0.4323500096797943`.
- Output score: raw, uncalibrated sigmoid score. It is not a real-world probability.

## Intended use

Use the output as a review aid for full-image AI-generation suspicion. It does not establish authenticity, manipulation intent, or fraud, and it must not make refund decisions automatically. It does not localize edited pixels or identify what an object is.

## Training and calibration

The official OmniAID v2 checkpoint was adapted by training only the router and binary head; the ViT/MoE feature extractor stayed frozen. The first stage used 8,192 balanced CIFAKE training images for one epoch. The second stage used 1,339 AI Detector Arena v0.1 training rows for one epoch. The Arena split reserved Gemini 3 Pro and GPT Image 1.5 generated examples for its test split. Hyperparameters and logs are in `outputs/omniaid_v2_cifake_8192_20261210/` and `outputs/omniaid_v2_arena_after_cifake8192_20261210/`.

The first-stage checkpoint's separate CIFAKE test (19,962 images) measured 91.14% accuracy, AUROC 0.9661, and 11.63% real FPR at 0.5. It did not select the final Arena model or threshold.

The serving threshold maximizes accuracy on the separate 246-image Arena validation split (150 real, 96 generated). Validation accuracy was 92.68%, validation real FPR 7.33%. A stricter threshold of 0.67736 met a 5% validation FPR cap but reduced accuracy on the user balanced test; the chosen service threshold is 0.43235. The raw score has not been temperature-scaled or otherwise calibrated.

## Evaluation

The user-provided ZIPs were used only after training for final evaluation. The balanced sample contains 76 supplied real labels and a fixed random sample of 76 supplied Gemini labels. At the serving threshold, accuracy was 80.26% (122/152; Wilson 95% interval 73.2–85.8%), with 3/76 real photos flagged (3.95%; Wilson 95% interval 1.35–10.97%) and 27/76 generated images not flagged. The old OmniAID checkpoint at 0.5 had 66.45% accuracy, 14 false positives, and 37 false negatives on the same balanced sample.

On the separate Arena internal test, the same threshold yielded 86.09% accuracy and 15.72% real FPR. This cross-split change shows that FPR can shift substantially with data. Full details, thresholds, and all per-image outputs are in `docs/omniaid_arena_adaptation.md` and `outputs/omniaid_v2_arena_after_cifake8192_20261210/`.

## Known limitations

- The user evaluation is small and its class labels are based on the supplied ZIP names rather than independent provenance checks.
- The user balanced accuracy is a point estimate whose confidence interval includes values below 80%.
- The selected threshold reduced false positives on this user set, but the Arena internal test FPR was 15.72% at the same threshold.
- Food data in Arena v0.1 was limited to 118 real and 105 generated train images, 26 real and 16 generated validation images, and 26 real and 49 generated test images.
- Entire-image classification only. AI partial editing, region localization, heavy recompression robustness, and production refund decisions were not evaluated.

## Data and use terms

CIFAKE terms are recorded in `README.md`. AI Detector Arena v0.1 has separate terms for source code, documentation, Unsplash real photos, and images generated through provider APIs. The dataset documentation is CC BY 4.0, but generated-image provider terms may also apply. Verify image and checkpoint rights before redistribution or commercial use; do not assume the ZIP grants unrestricted rights to every image.
