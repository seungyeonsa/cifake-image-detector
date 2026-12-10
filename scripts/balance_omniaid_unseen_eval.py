#!/usr/bin/env python3
"""Make a reproducible 76:76 balanced subset from saved unseen OmniAID predictions."""
from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             precision_score, recall_score)


def wilson(k: int, n: int, z: float = 1.959963984540054):
    if not n:
        return [None, None]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    m = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return [max(0, c - m), min(1, c + m)]


def metrics(y: np.ndarray, s: np.ndarray, threshold: float):
    pred = (s >= threshold).astype(np.int64)
    tn, fp, fn, tp = (int(v) for v in confusion_matrix(y, pred, labels=[0, 1]).ravel())
    n_real, n_fake = tn + fp, fn + tp
    return {
        "threshold": float(threshold), "n": len(y), "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "confusion_matrix_true_real_fake__pred_real_fake": [[tn, fp], [fn, tp]],
        "precision_fake": float(precision_score(y, pred, zero_division=0)),
        "fake_recall": float(recall_score(y, pred, zero_division=0)),
        "real_fpr": fp / n_real if n_real else None,
        "real_fpr_95ci_wilson": wilson(fp, n_real),
        "fake_recall_95ci_wilson": wilson(tp, n_fake),
        "predicted_real": tn + fn, "predicted_fake": fp + tp,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", type=Path, default=Path(
        "outputs/omniaid_v2_cifake_trial/unseen_gemini_vs_real_data_20261210/predictions.csv"))
    ap.add_argument("--out", type=Path, default=Path(
        "outputs/omniaid_v2_cifake_trial/balanced_unseen_76x76_seed20261210"))
    ap.add_argument("--seed", type=int, default=20261210)
    a = ap.parse_args()

    rows = list(csv.DictReader(a.predictions.open(encoding="utf-8-sig")))
    real = [r for r in rows if r["label_name"] == "real"]
    fake = [r for r in rows if r["label_name"] == "fake"]
    n = min(len(real), len(fake))
    if not n:
        raise SystemExit(f"Both classes are required. real={len(real)}, fake={len(fake)}")
    selected_fake = random.Random(a.seed).sample(fake, n)
    selected = sorted(real + selected_fake, key=lambda r: r["sample_id"])
    y = np.array([int(r["label"]) for r in selected], dtype=np.int64)
    s = np.array([float(r["score_ai"]) for r in selected], dtype=np.float64)

    # Enumerate score intervals. Threshold selection here is post-hoc because these labels
    # are the same unseen collection already examined in the previous report.
    vals = np.unique(s)
    candidates = np.r_[0.0, (vals[:-1] + vals[1:]) / 2, 1.0]
    acc = np.array([np.mean((s >= t) == y) for t in candidates])
    best_idxs = np.flatnonzero(np.isclose(acc, acc.max()))
    best_reports = [metrics(y, s, float(candidates[i])) for i in best_idxs]
    chosen_best = min(best_reports, key=lambda m: (m["real_fpr"], -m["threshold"]))

    result = {
        "seed": a.seed,
        "sampling": f"all {n} real images + {n} uniformly sampled fake images from the 164 Gemini-labeled images",
        "label_counts": {"real": int((y == 0).sum()), "fake": int((y == 1).sum())},
        "full_source_counts": {"real": len(real), "fake": len(fake)},
        "fixed_threshold_0_5": metrics(y, s, 0.5),
        "posthoc_accuracy_max_thresholds": best_reports,
        "chosen_accuracy_tie_with_lowest_real_fpr": chosen_best,
        "warning": "The threshold-maximized results are fitted and measured on this same subset; they are exploratory, not independent test performance.",
    }
    a.out.mkdir(parents=True, exist_ok=True)
    fields = list(selected[0].keys())
    with (a.out / "balanced_predictions.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(selected)
    (a.out / "metrics.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    fixed = result["fixed_threshold_0_5"]
    best = result["chosen_accuracy_tie_with_lowest_real_fpr"]
    cm0, cm1 = fixed["confusion_matrix_true_real_fake__pred_real_fake"], best["confusion_matrix_true_real_fake__pred_real_fake"]
    md = ["# OmniAID balanced unseen subset (76 real : 76 Gemini fake)", "",
          f"- Sampling: all {n} real photos plus a seed-{a.seed} uniform random sample of {n} from {len(fake)} Gemini images.",
          "- Scores were reused from the full unseen-set inference; the model was not retrained.",
          "", "## Fixed CIFAKE threshold 0.5", "",
          f"- Accuracy {fixed['accuracy']:.4f}; balanced accuracy {fixed['balanced_accuracy']:.4f}; confusion `[[{cm0[0][0]}, {cm0[0][1]}], [{cm0[1][0]}, {cm0[1][1]}]]`.",
          f"- Fake recall {fixed['fake_recall']:.4f}; real FPR {fixed['real_fpr']:.4f}.",
          "", "## Highest accuracy on this same subset (post-hoc)", "",
          f"- Threshold {best['threshold']:.6f}; accuracy {best['accuracy']:.4f}; confusion `[[{cm1[0][0]}, {cm1[0][1]}], [{cm1[1][0]}, {cm1[1][1]}]]`.",
          f"- Fake recall {best['fake_recall']:.4f}; real FPR {best['real_fpr']:.4f}.",
          "- This threshold is fitted on this subset; the resulting accuracy is not an independent test estimate.",
          "", "Per-image rows are in `balanced_predictions.csv`."]
    (a.out / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
