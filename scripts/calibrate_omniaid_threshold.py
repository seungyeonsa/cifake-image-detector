#!/usr/bin/env python3
"""Choose a conservative threshold using validation predictions only."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score


def evaluate(y: np.ndarray, score: np.ndarray, threshold: float) -> dict:
    pred = (score >= threshold).astype(np.int64)
    tn, fp, fn, tp = (int(v) for v in confusion_matrix(y, pred, labels=[0, 1]).ravel())
    return {
        "threshold": float(threshold), "n": int(len(y)), "accuracy": float(accuracy_score(y, pred)),
        "confusion_true_real_fake__pred_real_fake": [[tn, fp], [fn, tp]],
        "real_fpr": fp / (tn + fp) if tn + fp else None,
        "fake_recall": tp / (fn + tp) if fn + tp else None,
    }


def read_predictions(path: Path):
    rows = list(csv.DictReader(path.open(encoding="utf-8-sig", newline="")))
    if not rows:
        raise SystemExit(f"No predictions: {path}")
    y = np.asarray([int(r["label"]) for r in rows], dtype=np.int64)
    score = np.asarray([float(r["score_ai"]) for r in rows], dtype=np.float64)
    return rows, y, score


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--validation", type=Path, required=True)
    ap.add_argument("--test", type=Path, required=True)
    ap.add_argument("--max-real-fpr", type=float, default=0.05)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if not 0 <= args.max_real_fpr < 1:
        raise SystemExit("--max-real-fpr must be in [0, 1)")
    _, yv, sv = read_predictions(args.validation)
    test_rows, yt, st = read_predictions(args.test)
    if len(np.unique(yv)) != 2:
        raise SystemExit("Validation predictions must contain both real and AI labels")
    candidates = np.r_[0.0, np.unique(sv), 1.0]
    val_reports = [evaluate(yv, sv, float(t)) for t in candidates]
    feasible = [r for r in val_reports if r["real_fpr"] <= args.max_real_fpr]
    if not feasible:
        raise SystemExit("No validation threshold satisfies the requested real FPR cap")
    # Maximize validation accuracy under the false-positive constraint; ties prefer
    # fewer false positives, then greater fake recall, then a higher threshold.
    chosen = max(feasible, key=lambda r: (r["accuracy"], -r["real_fpr"], r["fake_recall"], r["threshold"]))
    unconstrained = max(val_reports, key=lambda r: (r["accuracy"], -r["real_fpr"], r["threshold"]))
    test_metric = evaluate(yt, st, chosen["threshold"])
    for row, score in zip(test_rows, st):
        row["predicted_label_calibrated"] = "fake" if score >= chosen["threshold"] else "real"
        row["calibrated_threshold"] = chosen["threshold"]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    result = {
        "threshold_source": str(args.validation), "evaluation_source": str(args.test),
        "validation_sample_count": len(yv), "validation_label_counts": {"real": int((yv == 0).sum()), "fake": int((yv == 1).sum())},
        "selection_rule": f"maximum validation accuracy subject to validation real FPR <= {args.max_real_fpr:.4f}",
        "max_real_fpr": args.max_real_fpr, "chosen_validation": chosen,
        "unconstrained_validation_accuracy_max": unconstrained,
        "evaluation": test_metric,
        "evaluation_at_unconstrained_validation_accuracy_max": evaluate(yt, st, unconstrained["threshold"]),
        "warning": "Evaluation rows are not used to choose the threshold. A dataset-shifted evaluation FPR can exceed the validation cap.",
    }
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    csv_path = args.out.with_name(args.out.stem + "_predictions.csv")
    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(test_rows[0]))
        writer.writeheader(); writer.writerows(test_rows)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
