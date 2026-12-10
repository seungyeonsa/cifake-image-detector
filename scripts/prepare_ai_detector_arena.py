#!/usr/bin/env python3
"""Create a source-aware OmniAID manifest from AI Detector Arena v0.1.

Gemini and GPT Image fake samples are kept entirely in the held-out test split;
the user's separate ZIP files are never read here.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
from collections import Counter, defaultdict
from pathlib import Path

HELD_OUT_GENERATORS = {"Gemini 3 Pro", "GPT Image 1.5"}
SEED = 20261210
REPO_ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("data/ai_detector_arena_v01"))
    ap.add_argument("--out", type=Path, default=Path("outputs/ai_detector_arena_v01/manifest.csv"))
    args = ap.parse_args()
    root = args.root.resolve()
    metadata = root / "metadata/images_metadata.csv"
    if not metadata.exists():
        raise SystemExit(f"Missing {metadata}; download and extract AI Detector Arena v0.1 first")

    rows = list(csv.DictReader(metadata.open(encoding="utf-8-sig", newline="")))
    records = []
    missing_files = []
    for row in rows:
        image_path = (root / row["filename"]).resolve()
        if not image_path.is_file():
            missing_files.append(row["filename"])
            continue
        content = image_path.read_bytes()
        label = int(row["is_ai"].lower() == "true")
        generator = row["generator"] or "not_applicable"
        # The v0.1 CSV shortens this value to "Gpt", but the image ID and
        # dataset schema identify the generator as GPT Image 1.5.
        if label and "gpt_image_1.5" in row["id"].lower():
            generator = "GPT Image 1.5"
        records.append({
            "sample_id": row["id"], "source_id": row["id"], "original_image_id": row["id"],
            "label": label, "kind": "full_ai_generated" if label else "real_photo",
            "dataset": "AI Detector Arena v0.1",
            "usage_rights": "Dataset metadata CC BY 4.0; real images Unsplash License; AI outputs via official provider APIs; see bundled LICENSE",
            "source_class": row["category"], "generator": generator,
            "generator_version": generator if label else "not_applicable",
            "generation_date": "not reported", "image_path": os.path.relpath(image_path, REPO_ROOT), "mask_path": "",
            "mask_kind": "not applicable", "mask_confidence": "not applicable",
            "jpeg_quality": "source file; no extra recompression",
            "postprocess": "RGB decode and OmniAID 336x336 resize/normalization at load",
            "split": "", "original_group_id": row["id"], "sha256": hashlib.sha256(content).hexdigest(),
            "category": row["category"],
        })

    # Hash groups stay together; generator-held-out groups are reserved for test.
    hash_groups: dict[str, list[dict]] = defaultdict(list)
    for record in records:
        hash_groups[record["sha256"]].append(record)
    duplicate_count = sum(len(group) - 1 for group in hash_groups.values())
    rng = random.Random(SEED)
    for group in hash_groups.values():
        labels = {item["label"] for item in group}
        if len(labels) != 1:
            raise SystemExit("Identical image hash has conflicting labels")
        label = group[0]["label"]
        generators = {item["generator"] for item in group}
        if label == 1 and generators & HELD_OUT_GENERATORS:
            for item in group:
                item["split"] = "test"
    strata: dict[tuple, list[list[dict]]] = defaultdict(list)
    for group in hash_groups.values():
        if "split" in group[0] and group[0]["split"] == "test":
            continue
        key = tuple(group[0][k] for k in ("label", "category", "generator"))
        strata[key].append(group)
    for groups in strata.values():
        rng.shuffle(groups)
        n = len(groups)
        n_train = max(1, int(n * 0.70))
        n_val = max(1, int(n * 0.15)) if n >= 4 else 0
        for i, group in enumerate(groups):
            split = "train" if i < n_train else ("validation" if i < n_train + n_val else "test")
            for item in group:
                item["split"] = split
    # Held-out Gemini/GPT samples also have the test split assigned above.
    for group in hash_groups.values():
        if group[0]["label"] == 1 and {x["generator"] for x in group} & HELD_OUT_GENERATORS:
            for item in group:
                item["split"] = "test"

    args.out.parent.mkdir(parents=True, exist_ok=True)
    columns = [k for k in records[0] if not k.startswith("_")]
    with args.out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(records)
    counts = Counter((r["split"], r["label"]) for r in records)
    category_counts = Counter((r["split"], r["category"], r["label"]) for r in records)
    heldout_counts = Counter(r["generator"] for r in records if r["label"] == 1 and r["generator"] in HELD_OUT_GENERATORS)
    audit = {
        "dataset": "AI Detector Arena v0.1", "seed": SEED,
        "sample_count": len(records), "metadata_rows": len(rows), "missing_files": missing_files,
        "unique_sha256": len(hash_groups),
        "duplicate_rows": duplicate_count, "split_label_counts": {f"{s}_label_{l}": n for (s, l), n in sorted(counts.items())},
        "split_category_label_counts": {f"{s}_{c}_label_{l}": n for (s, c, l), n in sorted(category_counts.items())},
        "generators_held_out_entirely_from_training": sorted(HELD_OUT_GENERATORS),
        "held_out_generator_test_counts": dict(heldout_counts),
        "split_method": "SHA-256 groups; stratified 70/15/15 by label/category/generator, except Gemini 3 Pro and GPT Image 1.5 generated rows reserved for test",
        "user_test_archives_accessed": False,
        "license_note": "See dataset bundle LICENSE; review upstream API and Unsplash terms before product use.",
    }
    audit_path = args.out.with_name("data_audit.json")
    audit_path.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"manifest": str(args.out), **audit}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
