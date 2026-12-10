#!/usr/bin/env python3
"""Compare frozen target predictions at predeclared thresholds on the 76:76 set."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix


def wilson(k: int, n: int, z: float = 1.959963984540054):
    if not n:
        return [None, None]
    p = k / n
    den = 1 + z * z / n
    center = (p + z * z / (2 * n)) / den
    margin = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / den
    return [max(0.0, center - margin), min(1.0, center + margin)]


def load(path: Path):
    rows = list(csv.DictReader(path.open(encoding="utf-8-sig", newline="")))
    return {r["sample_id"]: r for r in rows}


def metrics(labels, scores, threshold):
    y = np.asarray(labels, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    pred = (s >= threshold).astype(np.int64)
    tn, fp, fn, tp = (int(x) for x in confusion_matrix(y, pred, labels=[0, 1]).ravel())
    return {
        "threshold": float(threshold), "n": len(y), "accuracy": float(accuracy_score(y, pred)),
        "accuracy_95ci_wilson": wilson(tn + tp, len(y)),
        "confusion_true_real_fake__pred_real_fake": [[tn, fp], [fn, tp]],
        "false_positive_real_as_fake": fp, "false_negative_fake_as_real": fn,
        "real_fpr": fp / (tn + fp) if tn + fp else None,
        "real_fpr_95ci_wilson": wilson(fp, tn + fp),
        "fake_recall": tp / (fn + tp) if fn + tp else None,
        "fake_recall_95ci_wilson": wilson(tp, fn + tp),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=Path, default=Path("outputs/omniaid_v2_cifake_trial/balanced_unseen_76x76_seed20261210/balanced_predictions.csv"))
    ap.add_argument("--baseline", type=Path, default=Path("outputs/omniaid_v2_cifake_trial/unseen_gemini_vs_real_data_20261210/predictions.csv"))
    ap.add_argument("--candidate", type=Path, required=True)
    ap.add_argument("--threshold", type=float, required=True, help="Threshold calibrated using the separate validation split")
    ap.add_argument("--accuracy-threshold", type=float, default=None,
                    help="Unconstrained validation-accuracy threshold; never derived from target labels")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    sample_rows = list(csv.DictReader(args.sample.open(encoding="utf-8-sig", newline="")))
    baseline, candidate = load(args.baseline), load(args.candidate)
    ids = [r["sample_id"] for r in sample_rows]
    absent = [sid for sid in ids if sid not in baseline or sid not in candidate]
    if absent:
        raise SystemExit(f"Prediction file is missing {len(absent)} selected samples; first: {absent[0]}")
    labels = [int(r["label"]) for r in sample_rows]
    base_scores = [float(baseline[sid]["score_ai"]) for sid in ids]
    cand_scores = [float(candidate[sid]["score_ai"]) for sid in ids]
    full_ids = sorted(set(baseline) & set(candidate))
    full_labels = [int(baseline[sid]["label"]) for sid in full_ids]
    full_base_scores = [float(baseline[sid]["score_ai"]) for sid in full_ids]
    full_candidate_scores = [float(candidate[sid]["score_ai"]) for sid in full_ids]
    result = {
        "sample_n": len(ids), "sample_label_counts": {"real": sum(y == 0 for y in labels), "fake": sum(y == 1 for y in labels)},
        "sample_selection": "fixed seed-20261210 random 76 Gemini images plus all 76 real photos, selected before this candidate evaluation",
        "baseline": metrics(labels, base_scores, 0.5),
        "candidate_at_0_5": metrics(labels, cand_scores, 0.5),
        "candidate_at_validation_calibrated_threshold": metrics(labels, cand_scores, args.threshold),
        "full_240_source_set": {
            "n": len(full_ids), "label_counts": {"real": sum(y == 0 for y in full_labels), "fake": sum(y == 1 for y in full_labels)},
            "baseline_at_0_5": metrics(full_labels, full_base_scores, 0.5),
            "candidate_at_0_5": metrics(full_labels, full_candidate_scores, 0.5),
            "candidate_at_validation_calibrated_threshold": metrics(full_labels, full_candidate_scores, args.threshold),
        },
        "threshold_source": "separate AI Detector Arena validation split only",
        "warning": "This target set is evaluation-only. Do not tune model weights or thresholds against these results.",
    }
    if args.accuracy_threshold is not None:
        result["candidate_at_validation_accuracy_max_threshold"] = metrics(labels, cand_scores, args.accuracy_threshold)
        result["full_240_source_set"]["candidate_at_validation_accuracy_max_threshold"] = metrics(
            full_labels, full_candidate_scores, args.accuracy_threshold)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    out_csv = args.out.with_name(args.out.stem + "_predictions.csv")
    with out_csv.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["sample_id", "label", "baseline_score_ai", "candidate_score_ai", "candidate_predicted_label_calibrated"])
        for sid, y, bs, cs in zip(ids, labels, base_scores, cand_scores):
            w.writerow([sid, y, bs, cs, "fake" if cs >= args.threshold else "real"])
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
