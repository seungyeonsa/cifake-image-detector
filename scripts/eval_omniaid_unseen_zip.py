#!/usr/bin/env python3
"""Evaluate the fine-tuned OmniAID checkpoint on user-provided unseen ZIP sets.

Expected labels are assigned from the source archive: Gemini-generated ZIP = fake (1),
real_data.zip nested iCloud photo archives = real (0). ZIP contents are read in place;
the archives are not extracted or modified.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import statistics
import time
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFile
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             confusion_matrix, precision_score, recall_score, roc_auc_score)
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(ROOT))
from scripts.run_omniaid import MEAN, STD, config, load_model  # noqa: E402

ImageFile.LOAD_TRUNCATED_IMAGES = False
IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
THRESHOLD = 0.5


def collect(gemini_zip: Path, real_zip: Path):
    """Return image records with open ZipFile handles kept alive for inference."""
    records, handles, nonimages = [], [], Counter()
    gz = zipfile.ZipFile(gemini_zip)
    handles.append(gz)
    for info in gz.infolist():
        if info.is_dir():
            continue
        if Path(info.filename).suffix.lower() not in IMG_EXTS:
            nonimages["gemini"] += 1
            continue
        records.append({"sample_id": f"gemini/{info.filename}", "source": "Gemini_Generated_Image zip",
                        "member": info.filename, "archive": gz, "label": 1, "label_name": "fake"})

    outer = zipfile.ZipFile(real_zip)
    handles.append(outer)
    nested_count = 0
    for info in outer.infolist():
        if info.is_dir():
            continue
        if Path(info.filename).suffix.lower() != ".zip":
            nonimages["real_outer"] += 1
            continue
        nested_count += 1
        nested_bytes = io.BytesIO(outer.read(info))
        inner = zipfile.ZipFile(nested_bytes)
        handles.append(inner)
        for sub in inner.infolist():
            if sub.is_dir():
                continue
            if Path(sub.filename).suffix.lower() not in IMG_EXTS:
                nonimages["real_inner"] += 1
                continue
            records.append({"sample_id": f"real/{info.filename}/{sub.filename}", "source": info.filename,
                            "member": sub.filename, "archive": inner, "label": 0, "label_name": "real"})
    return records, handles, nonimages, nested_count


def wilson(k: int, n: int, z: float = 1.959963984540054):
    if not n:
        return [None, None]
    p = k / n
    d = 1 + z * z / n
    center = (p + z * z / (2 * n)) / d
    margin = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return [max(0.0, center - margin), min(1.0, center + margin)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gemini-zip", type=Path, default=ROOT / "foodproof/Gemini_Generated_Image_irw4j8irw4j8irw4.zip")
    ap.add_argument("--real-zip", type=Path, default=ROOT / "foodproof/real_data.zip")
    ap.add_argument("--checkpoint", type=Path,
                    default=ROOT / "outputs/omniaid_v2_cifake_trial/omniaid_v2_cifake_router_head.pt")
    ap.add_argument("--checkpoint-description", type=str,
                    default="CIFAKE; fine-tuned router + binary head, epoch 1")
    ap.add_argument("--out", type=Path,
                    default=ROOT / "outputs/omniaid_v2_cifake_trial/unseen_gemini_vs_real_data_20261210")
    ap.add_argument("--batch", type=int, default=2)
    a = ap.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required; no CPU fallback for this evaluation.")
    torch.backends.cudnn.enabled = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cuda:0")
    tf = transforms.Compose([
        transforms.Resize((336, 336), interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.ToTensor(), transforms.Normalize(MEAN, STD),
    ])

    records, handles, nonimages, nested_count = collect(a.gemini_zip, a.real_zip)
    counts = Counter(r["label_name"] for r in records)
    if not records or not counts["real"] or not counts["fake"]:
        raise SystemExit(f"Both labels must have images; counts={dict(counts)}")

    model, load_info = load_model(a.checkpoint, device)
    model.eval()
    rows, scores, latencies, hashes = [], [], [], Counter()
    started = time.perf_counter()
    for start in range(0, len(records), a.batch):
        batch = records[start:start + a.batch]
        tensors, batch_rows = [], []
        for r in batch:
            payload = r["archive"].read(r["member"])
            sha = hashlib.sha256(payload).hexdigest()
            hashes[sha] += 1
            try:
                with Image.open(io.BytesIO(payload)) as im:
                    w, h = im.size
                    x = tf(im.convert("RGB"))  # mirrors the CIFAKE training/eval transform
            except Exception as e:
                raise RuntimeError(f"Unreadable labelled sample {r['sample_id']}: {e}") from e
            tensors.append(x)
            batch_rows.append({"sample_id": r["sample_id"], "source": r["source"],
                               "filename": Path(r["member"]).name, "label": r["label"],
                               "label_name": r["label_name"], "width": w, "height": h, "sha256": sha})
        x = torch.stack(tensors).to(device)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.inference_mode():
            p = model(x)["prob"].reshape(-1).float().cpu().numpy()
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        latencies.extend([elapsed * 1000 / len(batch)] * len(batch))
        for row, score in zip(batch_rows, p.tolist()):
            row["score_ai"] = float(score)
            row["predicted_label"] = "fake" if score >= THRESHOLD else "real"
            row["threshold"] = THRESHOLD
            rows.append(row)
            scores.append(float(score))
        if (start + len(batch)) % 20 == 0 or start + len(batch) == len(records):
            print(f"inferred {start + len(batch)}/{len(records)}", flush=True)

    y = np.array([r["label"] for r in rows], dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    pred = (s >= THRESHOLD).astype(np.int64)
    cm = confusion_matrix(y, pred, labels=[0, 1])
    tn, fp, fn, tp = (int(x) for x in cm.ravel())
    elapsed = time.perf_counter() - started
    by_truth = {}
    for label, value in (("real", 0), ("fake", 1)):
        idx = y == value
        correct = int((pred[idx] == value).sum())
        by_truth[label] = {
            "n": int(idx.sum()), "predicted_real": int((pred[idx] == 0).sum()),
            "predicted_fake": int((pred[idx] == 1).sum()), "correct": correct,
            "recall_for_class": correct / int(idx.sum()),
            "score_mean": float(s[idx].mean()), "score_median": float(np.median(s[idx])),
        }
    metrics = {
        "checkpoint": str(a.checkpoint), "checkpoint_epoch": load_info.get("checkpoint_epoch"),
        "checkpoint_keys_loaded": load_info.get("loaded_keys"), "device": torch.cuda.get_device_name(0),
        "checkpoint_dataset": a.checkpoint_description,
        "test_set_source_labels": "fake=Gemini_Generated_Image zip; real=images inside real_data.zip iCloud ZIPs (as supplied)",
        "n_total": len(rows), "label_counts": {"real": int((y == 0).sum()), "fake": int((y == 1).sum())},
        "nested_real_archives": nested_count, "ignored_non_image_files": dict(nonimages),
        "duplicate_sha256_groups": sum(1 for n in hashes.values() if n > 1),
        "threshold": THRESHOLD, "threshold_source": "fixed CIFAKE demo threshold; not tuned on this unseen set",
        "confusion_matrix_rows_real_fake_cols_pred_real_fake": [[tn, fp], [fn, tp]],
        "accuracy": float(accuracy_score(y, pred)), "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "auroc": float(roc_auc_score(y, s)), "auprc_fake_positive": float(average_precision_score(y, s)),
        "precision_fake": float(precision_score(y, pred, zero_division=0)),
        "fake_recall": float(recall_score(y, pred, zero_division=0)), "real_fpr": fp / max(1, tn + fp),
        "real_fpr_95ci_wilson": wilson(fp, tn + fp), "fake_recall_95ci_wilson": wilson(tp, fn + tp),
        "per_ground_truth_label": by_truth,
        "score_type": "un calibrated raw OmniAID sigmoid score; not a real-world probability",
        "latency_ms_per_image_median": float(statistics.median(latencies)),
        "latency_ms_per_image_p95": float(np.quantile(latencies, 0.95)),
        "inference_seconds_total": elapsed,
        "limitations": ["The archive labels are based on supplied file groups and were not independently verified.",
                        "This is a small supplied evaluation and not an estimate of customer-case fraud probability.",
                        "The model is whole-image classification only; partial-edit localization and broad JPEG robustness were not evaluated."],
    }
    a.out.mkdir(parents=True, exist_ok=True)
    csv_path = a.out / "predictions.csv"
    fields = ["sample_id", "source", "filename", "label_name", "label", "predicted_label", "score_ai",
              "threshold", "width", "height", "sha256"]
    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    (a.out / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    md = ["# OmniAID fine-tuned unseen-set evaluation", "",
          f"- Samples: {len(rows)} (real {int((y == 0).sum())}, fake {int((y == 1).sum())})",
          f"- Threshold: fixed {THRESHOLD:.2f} CIFAKE demo threshold; not selected on this set",
          f"- Confusion matrix (true rows real/fake, predicted columns real/fake): `[[{tn}, {fp}], [{fn}, {tp}]]`",
          f"- Accuracy {metrics['accuracy']:.4f}; balanced accuracy {metrics['balanced_accuracy']:.4f}; AUROC {metrics['auroc']:.4f}; AUPRC(fake) {metrics['auprc_fake_positive']:.4f}",
          f"- Fake recall {metrics['fake_recall']:.4f}; real FPR {metrics['real_fpr']:.4f}",
          f"- Inference latency median {metrics['latency_ms_per_image_median']:.1f} ms/image; p95 {metrics['latency_ms_per_image_p95']:.1f} ms/image", "",
          "## Label counts and predictions", "",
          "| Ground-truth label | n | Predicted real | Predicted fake | Correct | Mean score |", "|---|---:|---:|---:|---:|---:|"]
    for label in ("real", "fake"):
        b = by_truth[label]
        md.append(f"| {label} | {b['n']} | {b['predicted_real']} | {b['predicted_fake']} | {b['correct']} | {b['score_mean']:.4f} |")
    md += ["", "## Notes", "", *[f"- {x}" for x in metrics["limitations"]], "",
           "Per-image scores and source hashes are in `predictions.csv`."]
    (a.out / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2, ensure_ascii=False), flush=True)
    for h in handles:
        h.close()


if __name__ == "__main__":
    main()
