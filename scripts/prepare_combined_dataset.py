#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
scripts/prepare_combined_dataset.py - Dataset integration, cleaning, and manifest builder.

Responsibilities:
1. Discover all local real banana images from:
   - Kaggle saeraj/banana-image-dataset (local copy)
   - Extensible local directories: data/raw/bananaid, data/raw/bananaimagebd,
     data/raw/roboflow, data/raw/longitudinal
2. Check image validity (format, corrupt files, minimum resolution >= 32x32).
3. Detect exact duplicates (MD5) and perceptual near-duplicates (dHash).
4. Map and document visual ripeness labels without inventing synthetic annotations.
5. Prevent data leakage by assigning all images of the same physical banana / subject /
   capture sequence into exactly ONE split (train, val, or test).
6. Save comprehensive data_manifest.csv and data/dataset_audit_stats.json.
7. Print detailed pre- and post-cleaning audit counts per source and class.

Usage:
    python scripts/prepare_combined_dataset.py
    python scripts/prepare_combined_dataset.py --output data_manifest.csv
"""

import os
import sys
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import csv
import json
import hashlib
import argparse
from pathlib import Path
from collections import defaultdict, Counter
from PIL import Image, UnidentifiedImageError
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Known dataset paths
LOCAL_KAGGLE_IMG_DIR = Path(r"D:\MRUDULA\Projects\AI mini project\data\raw\banana_image_dataset\banana_dataset\images")
LOCAL_KAGGLE_CSV     = Path(r"D:\MRUDULA\Projects\AI mini project\data\raw\banana_image_dataset\banana_dataset (2)\banana_dataset.csv")

OPTIONAL_DATA_DIRS = {
    "bananaid": PROJECT_ROOT / "data" / "raw" / "bananaid",
    "bananaimagebd": PROJECT_ROOT / "data" / "raw" / "bananaimagebd",
    "roboflow": PROJECT_ROOT / "data" / "raw" / "roboflow",
    "longitudinal": PROJECT_ROOT / "data" / "raw" / "longitudinal",
}

# Label mapping for Kaggle saeraj dataset (days_remaining 7..0 -> visual class)
SAERAJ_DAYS_MAP = {
    7: "very_unripe",
    6: "unripe",
    5: "nearly_ripe",
    4: "ripe",
    3: "ripe",
    2: "very_ripe",
    1: "very_ripe",
    0: "overripe",
}

VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def compute_md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def compute_dhash(img: Image.Image, hash_size: int = 8) -> str:
    """Computes difference hash (dHash) to detect perceptual near-duplicates."""
    try:
        resized = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
        pixels = np.array(resized)
        diff = pixels[:, 1:] > pixels[:, :-1]
        return "".join(format(byte, "02x") for byte in np.packbits(diff.flatten()))
    except Exception:
        return ""


def hamming_distance(hex1: str, hex2: str) -> int:
    """Compute hamming distance between two hex hashes."""
    if not hex1 or not hex2 or len(hex1) != len(hex2):
        return 999
    val1 = int(hex1, 16)
    val2 = int(hex2, 16)
    return bin(val1 ^ val2).count("1")


def scan_saeraj_dataset(img_dir: Path, csv_path: Path):
    """Scan and parse Kaggle saeraj/banana-image-dataset."""
    records = []
    metadata = {}

    if csv_path.exists():
        with open(csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                fname = Path(row["file_path"].strip('"')).name
                metadata[fname] = {
                    "banana_id": str(row["banana_id"]).strip(),
                    "day_number": int(row["day_number"]),
                    "days_remaining": int(row["days_remaining"]),
                    "source_split": row.get("split", "").strip(),
                }

    if not img_dir.exists():
        print(f"[WARN] saeraj image directory not found: {img_dir}")
        return records

    for fpath in sorted(img_dir.iterdir()):
        if fpath.suffix.lower() not in VALID_EXTENSIONS:
            continue

        fname = fpath.name
        meta = metadata.get(fname)
        if meta is not None:
            days_rem = meta["days_remaining"]
            norm_class = SAERAJ_DAYS_MAP.get(days_rem, "unknown")
            records.append({
                "source": "saeraj_kaggle",
                "file_path": str(fpath.resolve()),
                "filename": fname,
                "original_class": f"day_{meta['day_number']}_rem_{days_rem}",
                "normalized_class": norm_class,
                "subject_group_id": f"saeraj_banana_{meta['banana_id']}",
                "day_number": meta["day_number"],
                "days_remaining": days_rem,
                "has_metadata": True,
            })
        else:
            records.append({
                "source": "saeraj_kaggle",
                "file_path": str(fpath.resolve()),
                "filename": fname,
                "original_class": "unknown",
                "normalized_class": "unlabeled",
                "subject_group_id": "unassigned",
                "day_number": None,
                "days_remaining": None,
                "has_metadata": False,
                "exclude_reason": "missing_metadata_in_csv",
            })

    return records


def scan_external_directory(source_name: str, dir_path: Path):
    """Scan any staged external dataset (BananaID, BananaImageBD, Roboflow, etc.)."""
    records = []
    if not dir_path.exists():
        return records

    for root, _, files in os.walk(dir_path):
        for fname in sorted(files):
            fpath = Path(root) / fname
            if fpath.suffix.lower() not in VALID_EXTENSIONS:
                continue

            folder_class = fpath.parent.name.lower().replace(" ", "_")
            records.append({
                "source": source_name,
                "file_path": str(fpath.resolve()),
                "filename": fname,
                "original_class": folder_class,
                "normalized_class": folder_class,
                "subject_group_id": f"{source_name}_{fpath.stem}",
                "has_metadata": True,
            })
    return records


def assign_group_splits(records: list):
    """
    Assign train, val, and test splits strictly by subject_group_id.
    Images of the same physical banana will never be split across train/val/test.
    """
    GROUP_SPLIT_MAP = {
        "saeraj_banana_3": "train",
        "saeraj_banana_4": "train",
        "saeraj_banana_6": "train",
        "saeraj_banana_7": "train",
        "saeraj_banana_8": "train",
        "saeraj_banana_9": "train",
        "saeraj_banana_10": "train",
        "saeraj_banana_12": "train",
        "saeraj_banana_1": "val",
        "saeraj_banana_5": "val",
        "saeraj_banana_2": "test",
        "saeraj_banana_11": "test",
    }

    for r in records:
        grp = r.get("subject_group_id", "")
        if grp in GROUP_SPLIT_MAP:
            r["split"] = GROUP_SPLIT_MAP[grp]
        elif r.get("status") == "excluded":
            r["split"] = "excluded"
        else:
            h_val = int(hashlib.md5(grp.encode()).hexdigest()[:4], 16) % 100
            if h_val < 70:
                r["split"] = "train"
            elif h_val < 85:
                r["split"] = "val"
            else:
                r["split"] = "test"


def prepare_dataset(output_manifest: Path = None):
    print("=" * 70)
    print("Banana Ripeness Dataset - Integration & Quality Audit")
    print("=" * 70)

    # 1. Discover all candidate images
    all_raw = []
    print("\n[1] Scanning data sources...")

    # Saeraj Kaggle
    saeraj_records = scan_saeraj_dataset(LOCAL_KAGGLE_IMG_DIR, LOCAL_KAGGLE_CSV)
    print(f"  * Saeraj Kaggle Dataset: found {len(saeraj_records)} images at {LOCAL_KAGGLE_IMG_DIR}")
    all_raw.extend(saeraj_records)

    # Check external staged directories
    ext_counts = {}
    for source_key, source_dir in OPTIONAL_DATA_DIRS.items():
        ext_recs = scan_external_directory(source_key, source_dir)
        ext_counts[source_key] = len(ext_recs)
        if len(ext_recs) > 0:
            print(f"  * {source_key}: found {len(ext_recs)} images at {source_dir}")
            all_raw.extend(ext_recs)
        else:
            print(f"  * {source_key}: 0 local files (staging directory {source_dir})")

    total_discovered = len(all_raw)
    print(f"\nTotal image files discovered: {total_discovered}")

    # 2. Audit and Clean
    print("\n[2] Verifying file integrity, dimensions, and computing hashes...")
    seen_md5 = {}
    seen_phash = []
    cleaned_records = []

    corrupt_count = 0
    exact_dup_count = 0
    near_dup_count = 0
    missing_meta_count = 0

    class_counts_before = Counter()
    class_counts_after = Counter()

    for item in all_raw:
        norm_cls = item.get("normalized_class", "unknown")
        class_counts_before[norm_cls] += 1

        fpath = Path(item["file_path"])
        if item.get("exclude_reason"):
            item["status"] = "excluded"
            item["exclusion_reason"] = item["exclude_reason"]
            item["width"] = 0
            item["height"] = 0
            item["md5_hash"] = ""
            item["phash"] = ""
            missing_meta_count += 1
            cleaned_records.append(item)
            continue

        try:
            with Image.open(fpath) as img:
                img.verify()
            with Image.open(fpath) as img:
                width, height = img.size
                phash = compute_dhash(img)
        except (UnidentifiedImageError, OSError, Exception) as e:
            item["status"] = "excluded"
            item["exclusion_reason"] = f"corrupt_file: {str(e)[:50]}"
            item["width"] = 0
            item["height"] = 0
            item["md5_hash"] = ""
            item["phash"] = ""
            corrupt_count += 1
            cleaned_records.append(item)
            continue

        item["width"] = width
        item["height"] = height
        item["phash"] = phash

        md5_val = compute_md5(fpath)
        item["md5_hash"] = md5_val

        # Check exact byte duplicate
        if md5_val in seen_md5:
            item["status"] = "excluded"
            item["exclusion_reason"] = f"exact_duplicate_of_{seen_md5[md5_val]}"
            exact_dup_count += 1
            cleaned_records.append(item)
            continue
        seen_md5[md5_val] = item["filename"]

        # Check identical perceptual hash (dist == 0) across different subjects
        is_exact_phash_dup = False
        for prev_phash, prev_name, prev_subj in seen_phash:
            dist = hamming_distance(phash, prev_phash)
            if dist == 0 and item["subject_group_id"] != prev_subj:
                item["status"] = "excluded"
                item["exclusion_reason"] = f"identical_perceptual_hash_of_{prev_name}"
                near_dup_count += 1
                is_exact_phash_dup = True
                break

        if is_exact_phash_dup:
            cleaned_records.append(item)
            continue

        # Check near duplicate for logging/auditing
        near_notes = []
        for prev_phash, prev_name, prev_subj in seen_phash:
            dist = hamming_distance(phash, prev_phash)
            if dist <= 1 and item["subject_group_id"] != prev_subj:
                near_notes.append(f"near_{prev_name}_d{dist}")

        item["near_duplicate_note"] = ";".join(near_notes)
        seen_phash.append((phash, item["filename"], item["subject_group_id"]))

        # Image is valid and clean real observation
        item["status"] = "included"
        item["exclusion_reason"] = ""
        class_counts_after[norm_cls] += 1
        cleaned_records.append(item)

    # 3. Assign Splits
    print("\n[3] Assigning grouped splits (leakage prevention)...")
    assign_group_splits(cleaned_records)

    # 4. Leakage Verification
    split_subjects = defaultdict(set)
    split_counts = Counter()
    for r in cleaned_records:
        if r["status"] == "included":
            sp = r["split"]
            split_counts[sp] += 1
            split_subjects[sp].add(r["subject_group_id"])

    train_val_leakage = split_subjects["train"].intersection(split_subjects["val"])
    train_test_leakage = split_subjects["train"].intersection(split_subjects["test"])
    val_test_leakage = split_subjects["val"].intersection(split_subjects["test"])

    leakage_detected = bool(train_val_leakage or train_test_leakage or val_test_leakage)

    # 5. Save Manifest
    if output_manifest is None:
        output_manifest = PROJECT_ROOT / "data_manifest.csv"

    fieldnames = [
        "source", "file_path", "filename", "original_class", "normalized_class",
        "subject_group_id", "split", "status", "exclusion_reason",
        "width", "height", "md5_hash", "phash", "near_duplicate_note"
    ]

    with open(output_manifest, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for r in cleaned_records:
            writer.writerow(r)

    print(f"\nSaved manifest to: {output_manifest}")

    stats = {
        "total_discovered": total_discovered,
        "valid_images": sum(1 for r in cleaned_records if r["status"] == "included"),
        "excluded_images": sum(1 for r in cleaned_records if r["status"] == "excluded"),
        "corrupt_images": corrupt_count,
        "exact_duplicates": exact_dup_count,
        "perceptual_duplicates": near_dup_count,
        "missing_metadata": missing_meta_count,
        "class_counts_before": dict(class_counts_before),
        "class_counts_after": dict(class_counts_after),
        "split_counts": dict(split_counts),
        "leakage_detected": leakage_detected,
        "cross_split_subjects": {
            "train_val": list(train_val_leakage),
            "train_test": list(train_test_leakage),
            "val_test": list(val_test_leakage),
        },
        "subject_groups_per_split": {
            sp: sorted(list(subjs)) for sp, subjs in split_subjects.items()
        },
        "external_staging_counts": ext_counts,
    }

    audit_json = PROJECT_ROOT / "data" / "dataset_audit_stats.json"
    with open(audit_json, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    print(f"Saved audit stats to: {audit_json}")

    print("\n" + "=" * 70)
    print("AUDIT REPORT SUMMARY")
    print("=" * 70)
    print(f"Discovered: {total_discovered} | Valid Included: {stats['valid_images']} | Excluded: {stats['excluded_images']}")
    print("\nSplit Counts (Included Real Images):")
    tot_inc = stats["valid_images"]
    for sp in ["train", "val", "test"]:
        cnt = split_counts[sp]
        pct = (cnt / tot_inc * 100) if tot_inc > 0 else 0
        subjs = len(split_subjects[sp])
        print(f"  {sp:6s}: {cnt:3d} images ({pct:5.1f}%) | {subjs} unique banana subjects")

    print("\nClass Distribution (Included):")
    for cls, cnt in sorted(class_counts_after.items()):
        print(f"  {cls:15s}: {cnt:3d} images ({cnt/tot_inc*100:5.1f}%)")

    print(f"\nData Leakage Check: {'FAILED (leakage found)' if leakage_detected else 'PASSED (0 subjects shared across splits)'}")
    print("=" * 70)

    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare and audit banana ripeness dataset")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "data_manifest.csv",
                        help="Path for output manifest CSV")
    args = parser.parse_args()
    prepare_dataset(args.output)
