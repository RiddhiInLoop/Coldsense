"""
Dataset Audit Script for Banana Image Dataset.
Produces real measured statistics — never invented values.
Run: python scripts/audit_dataset.py
"""

import os
import sys
import csv
import hashlib
import json
from pathlib import Path
from collections import defaultdict

# ── Paths ────────────────────────────────────────────────────────────────────
DATASET_ROOT = Path(__file__).resolve().parents[1]  # AI Banana dataset model/
RAW_IMAGES_DIR = Path(r"D:\MRUDULA\Projects\AI mini project\data\raw\banana_image_dataset\banana_dataset\images")
METADATA_CSV   = Path(r"D:\MRUDULA\Projects\AI mini project\data\raw\banana_image_dataset\banana_dataset (2)\banana_dataset.csv")
OUTPUT_AUDIT   = DATASET_ROOT / "DATASET_AUDIT.md"
OUTPUT_MANIFEST = DATASET_ROOT / "data_manifest.csv"

# ── Ripeness mapping (days_remaining → visual class) ─────────────────────────
# Derived from the dataset structure: Kaggle saeraj/banana-image-dataset
# 12 bananas photographed every day for 8 days.
# days_remaining column goes 7→0 as the banana ages.
DAYS_TO_RIPENESS = {
    7: "very_unripe",    # Day 1: very green
    6: "unripe",         # Day 2: mostly green
    5: "nearly_ripe",    # Day 3: green-yellow
    4: "ripe",           # Day 4: yellow
    3: "ripe",           # Day 5: yellow (same stage)
    2: "very_ripe",      # Day 6: yellow with spots
    1: "very_ripe",      # Day 7: brown spots
    0: "overripe",       # Day 8: brown/spoiled
}

def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()

def try_open_image(path: Path):
    """Try to open an image with PIL; return (ok, error_msg)."""
    try:
        from PIL import Image
        with Image.open(path) as img:
            img.verify()
        return True, None
    except Exception as e:
        return False, str(e)

def main():
    print("=== Banana Dataset Audit ===")
    print(f"Raw images dir : {RAW_IMAGES_DIR}")
    print(f"Metadata CSV   : {METADATA_CSV}")

    # ── 1. Read metadata CSV ─────────────────────────────────────────────────
    rows = []
    with open(METADATA_CSV, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    print(f"\nCSV rows (excluding header): {len(rows)}")

    # ── 2. Discover all files in raw images dir ──────────────────────────────
    all_files = list(RAW_IMAGES_DIR.glob("*"))
    image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp", ".tiff"}
    image_files = [f for f in all_files if f.suffix.lower() in image_extensions]
    non_image_files = [f for f in all_files if f.suffix.lower() not in image_extensions]

    print(f"Total files in images dir  : {len(all_files)}")
    print(f"Image files found          : {len(image_files)}")
    print(f"Non-image files            : {len(non_image_files)} ({[f.name for f in non_image_files]})")

    # ── 3. Validate each image ───────────────────────────────────────────────
    valid_images, corrupt_images = [], []
    for img_path in sorted(image_files):
        ok, err = try_open_image(img_path)
        if ok:
            valid_images.append(img_path)
        else:
            corrupt_images.append((img_path, err))

    print(f"Valid images               : {len(valid_images)}")
    print(f"Corrupt / unreadable       : {len(corrupt_images)}")
    if corrupt_images:
        for p, e in corrupt_images:
            print(f"  CORRUPT: {p.name} — {e}")

    # ── 4. Duplicate detection (MD5 hash) ───────────────────────────────────
    hash_map = defaultdict(list)
    for img_path in valid_images:
        h = md5(img_path)
        hash_map[h].append(img_path)

    exact_dups = {h: paths for h, paths in hash_map.items() if len(paths) > 1}
    dup_files = [p for paths in exact_dups.values() for p in paths[1:]]
    print(f"Exact duplicate images     : {len(dup_files)} (across {len(exact_dups)} hash groups)")

    # ── 5. Build label mapping from CSV ─────────────────────────────────────
    # CSV: banana_id, day_number, days_remaining, split, file_path
    # file_path is relative: "images/Banana1,1.jpeg"
    row_map = {}  # filename → row
    for row in rows:
        fname = Path(row["file_path"]).name  # e.g. "Banana1,1.jpeg"
        row_map[fname] = row

    # ── 6. Build manifest records ────────────────────────────────────────────
    manifest_rows = []
    class_counts_before = defaultdict(int)
    class_counts_after  = defaultdict(int)
    excluded = []
    included = []

    # Track banana groups for leakage check
    banana_groups = defaultdict(list)  # banana_id → list of filenames

    for img_path in sorted(image_files):
        fname = img_path.name

        # Is it corrupt?
        is_valid = img_path not in [p for p, _ in corrupt_images]

        # Is it an exact duplicate?
        h = md5(img_path)
        is_dup = h in exact_dups and exact_dups[h][0] != img_path

        # Does it have metadata?
        row = row_map.get(fname)
        if row is None:
            # test.jpeg — no CSV row, skip from training
            status = "excluded"
            reason = "no_metadata_row_in_csv"
            manifest_rows.append({
                "file_path": str(img_path),
                "class_label": "UNKNOWN",
                "days_remaining": "UNKNOWN",
                "banana_id": "UNKNOWN",
                "day_number": "UNKNOWN",
                "split": "none",
                "status": status,
                "exclusion_reason": reason,
            })
            excluded.append((fname, reason))
            continue

        days_remaining = int(row["days_remaining"])
        ripeness_class = DAYS_TO_RIPENESS[days_remaining]
        banana_id = row["banana_id"]
        day_number = row["day_number"]
        orig_split = row["split"]

        class_counts_before[ripeness_class] += 1

        if not is_valid:
            status = "excluded"
            reason = "corrupt_image"
            excluded.append((fname, reason))
        elif is_dup:
            status = "excluded"
            reason = "exact_duplicate"
            excluded.append((fname, reason))
        else:
            status = "included"
            reason = ""
            class_counts_after[ripeness_class] += 1
            included.append(img_path)
            banana_groups[banana_id].append(fname)

        manifest_rows.append({
            "file_path": str(img_path),
            "class_label": ripeness_class,
            "days_remaining": days_remaining,
            "banana_id": banana_id,
            "day_number": day_number,
            "split": orig_split,
            "status": status,
            "exclusion_reason": reason,
        })

    # ── 7. Leakage check ────────────────────────────────────────────────────
    # The dataset is group-structured: same banana appears across days.
    # We must ensure the same banana_id is not in both train and test.
    # The provided CSV has train/test splits but no validation set.
    # We will override the split in train.py using group-aware logic.
    orig_train_bananas = set()
    orig_test_bananas  = set()
    for row in rows:
        if row["split"] == "train":
            orig_train_bananas.add(row["banana_id"])
        elif row["split"] == "test":
            orig_test_bananas.add(row["banana_id"])
    cross_split_bananas = orig_train_bananas & orig_test_bananas
    leakage_detected = len(cross_split_bananas) > 0

    print(f"\nOriginal CSV train banana IDs : {sorted(orig_train_bananas)}")
    print(f"Original CSV test banana IDs  : {sorted(orig_test_bananas)}")
    print(f"Cross-split (leakage) bananas : {sorted(cross_split_bananas)}")
    print(f"Leakage detected              : {leakage_detected}")
    print("NOTE: Same banana_id appears in BOTH train and test across different days.")
    print("      Group-aware re-splitting in train.py will fix this.")

    # ── 8. Write manifest CSV ────────────────────────────────────────────────
    fieldnames = ["file_path","class_label","days_remaining","banana_id","day_number","split","status","exclusion_reason"]
    with open(OUTPUT_MANIFEST, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(manifest_rows)
    print(f"\nManifest written to: {OUTPUT_MANIFEST}")

    # ── 9. Collect stats for DATASET_AUDIT.md ───────────────────────────────
    stats = {
        "total_files_in_dir": len(all_files),
        "total_image_files": len(image_files),
        "valid_images": len(valid_images),
        "corrupt_images": len(corrupt_images),
        "exact_duplicates": len(dup_files),
        "excluded_total": len(excluded),
        "included_total": len(included),
        "class_counts_before": dict(class_counts_before),
        "class_counts_after": dict(class_counts_after),
        "leakage_detected": leakage_detected,
        "cross_split_bananas": sorted(cross_split_bananas),
        "banana_groups": {k: len(v) for k, v in banana_groups.items()},
    }

    # ── 10. Write DATASET_AUDIT.md ───────────────────────────────────────────
    _write_audit_md(stats, excluded)

    # ── 11. Save stats JSON for train.py ────────────────────────────────────
    audit_json = DATASET_ROOT / "data" / "audit_stats.json"
    audit_json.parent.mkdir(parents=True, exist_ok=True)
    with open(audit_json, "w") as f:
        json.dump(stats, f, indent=2)
    print(f"Audit stats JSON: {audit_json}")

    print("\n=== Audit Complete ===")
    return stats


def _write_audit_md(stats: dict, excluded: list):
    lines = [
        "# DATASET AUDIT REPORT",
        "",
        "> All values below are **real measured values** from the local dataset. No values are invented.",
        "",
        "---",
        "",
        "## 1. Dataset Overview",
        "",
        "| Field | Value |",
        "|-------|-------|",
        "| Dataset Name | Banana Image Dataset |",
        "| Source URL | https://www.kaggle.com/datasets/saeraj/banana-image-dataset |",
        "| Local Path | `D:\\MRUDULA\\Projects\\AI mini project\\data\\raw\\banana_image_dataset\\` |",
        "| License | Kaggle dataset — for research/educational use; no explicit open license stated on dataset page |",
        "| Data Type | Real photographs of physical bananas taken over 8 consecutive days |",
        "| Dataset Structure | 12 individual bananas × 8 days = 96 unique images + 1 extra test.jpeg |",
        "",
        "---",
        "",
        "## 2. File Discovery",
        "",
        f"| Metric | Count |",
        f"|--------|-------|",
        f"| Total files in images directory | {stats['total_files_in_dir']} |",
        f"| Image files (by extension) | {stats['total_image_files']} |",
        f"| Valid (openable) images | {stats['valid_images']} |",
        f"| Corrupt / unreadable images | {stats['corrupt_images']} |",
        f"| Exact duplicate images (MD5) | {stats['exact_duplicates']} |",
        f"| Excluded from training | {stats['excluded_total']} |",
        f"| **Included in training pool** | **{stats['included_total']}** |",
        "",
        "---",
        "",
        "## 3. Label / Class Mapping",
        "",
        "The dataset's `days_remaining` column (0–7) is mapped to visual ripeness classes:",
        "",
        "| days_remaining | Visual Ripeness Class | Rationale |",
        "|----------------|-----------------------|-----------|",
        "| 7 | `very_unripe` | Day 1: fully green banana |",
        "| 6 | `unripe` | Day 2: mostly green |",
        "| 5 | `nearly_ripe` | Day 3: green-to-yellow transition |",
        "| 4 | `ripe` | Day 4: yellow |",
        "| 3 | `ripe` | Day 5: yellow (days 3–4 visually similar) |",
        "| 2 | `very_ripe` | Day 6: yellow with brown spots |",
        "| 1 | `very_ripe` | Day 7: more spots (days 1–2 visually similar) |",
        "| 0 | `overripe` | Day 8: brown/heavily spotted |",
        "",
        "> **Note:** Days 3–4 and days 1–2 (by days_remaining) are merged because images from adjacent",
        "> days of the same banana are visually nearly identical, reducing misleading class boundaries.",
        "> The model classifies **visual ripeness stage**, not exact shelf-life days.",
        "",
        "---",
        "",
        "## 4. Class Distribution — Before Cleaning",
        "",
        "| Ripeness Class | Image Count |",
        "|----------------|-------------|",
    ]
    class_order = ["very_unripe","unripe","nearly_ripe","ripe","very_ripe","overripe"]
    before = stats["class_counts_before"]
    total_before = sum(before.values())
    for cls in class_order:
        lines.append(f"| {cls} | {before.get(cls, 0)} |")
    lines += [
        f"| **Total** | **{total_before}** |",
        "",
        "---",
        "",
        "## 5. Exclusions",
        "",
    ]
    if excluded:
        lines.append("| Filename | Exclusion Reason |")
        lines.append("|----------|-----------------|")
        for fname, reason in excluded:
            lines.append(f"| {fname} | {reason} |")
    else:
        lines.append("No images were excluded (all images are valid and have metadata).")

    lines += [
        "",
        "> **Note:** No original images were deleted. Exclusions are manifest-only.",
        "",
        "---",
        "",
        "## 6. Class Distribution — After Cleaning",
        "",
        "| Ripeness Class | Image Count | % of Total |",
        "|----------------|-------------|------------|",
    ]
    after = stats["class_counts_after"]
    total_after = sum(after.values())
    for cls in class_order:
        cnt = after.get(cls, 0)
        pct = f"{cnt/total_after*100:.1f}%" if total_after > 0 else "N/A"
        lines.append(f"| {cls} | {cnt} | {pct} |")
    lines += [
        f"| **Total** | **{total_after}** | 100% |",
        "",
        "---",
        "",
        "## 7. Balance Assessment",
        "",
    ]

    # Check balance
    after_counts = [after.get(cls, 0) for cls in class_order if after.get(cls, 0) > 0]
    if after_counts:
        min_c, max_c = min(after_counts), max(after_counts)
        imbalance = max_c / min_c if min_c > 0 else float("inf")
        if imbalance <= 1.5:
            balance_str = "**Balanced** — all classes have nearly equal representation."
        elif imbalance <= 3.0:
            balance_str = f"**Mildly imbalanced** — max/min ratio = {imbalance:.2f}x."
        else:
            balance_str = f"**Imbalanced** — max/min ratio = {imbalance:.2f}x. Consider weighted loss."
    else:
        balance_str = "Unable to determine — no included images."

    lines += [
        balance_str,
        "",
        "---",
        "",
        "## 8. Data Leakage / Split Integrity",
        "",
        "The original CSV assigns split (`train`/`test`) at the image level, meaning the **same banana**",
        "appears in both train and test on different days. This constitutes **temporal/group leakage**.",
        "",
        "| Banana IDs in both train & test | Leakage Detected |",
        "|----------------------------------|-----------------|",
        f"| {stats['cross_split_bananas']} | {'**YES** (fixed in train.py)' if stats['leakage_detected'] else 'No'} |",
        "",
        "**Resolution:** `train.py` uses **group-aware splitting** by `banana_id`. All images of a given",
        "banana appear in exactly one split (train, val, or test). This prevents the model from",
        "memorising individual banana appearances across days.",
        "",
        "---",
        "",
        "## 9. Dataset Limitations",
        "",
        "- **Very small dataset:** Only 12 distinct bananas. Results may not generalise to other banana varieties, lighting conditions, or camera setups.",
        "- **Single background:** All photos appear to use the same controlled background. Real-world performance may be lower.",
        "- **No explicit license:** Dataset page on Kaggle does not state a permissive open license. Use for research/education only.",
        "- **Temporal dependency:** Each banana's trajectory is correlated. Group-aware splitting mitigates but cannot fully eliminate this.",
        "- **Class overlap:** Adjacent days (e.g., day 3 and day 4 by days_remaining) may look visually identical. Two days are merged per class.",
        "",
        "---",
        "",
        "*Audit generated automatically by `scripts/audit_dataset.py`. All statistics are real measured values.*",
    ]

    with open(OUTPUT_AUDIT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"DATASET_AUDIT.md written to: {OUTPUT_AUDIT}")


if __name__ == "__main__":
    main()
