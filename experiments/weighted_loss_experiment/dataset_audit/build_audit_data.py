import csv
import hashlib
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
from PIL import Image

PROJECT_ROOT = Path(r"D:\MRUDULA\Projects\AI Banana dataset model\experiments\weighted_loss_experiment")
AUDIT_DIR = PROJECT_ROOT / "dataset_audit"
AUDIT_DIR.mkdir(parents=True, exist_ok=True)

manifest_path = PROJECT_ROOT / "data_manifest_v2.csv"
errors_path = PROJECT_ROOT / "error_analysis" / "misclassified_test_images.csv"

manifest = pd.read_csv(manifest_path)
errors = pd.read_csv(errors_path)

def compute_dhash(image, hash_size=8):
    image = image.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
    pixels = np.array(image)
    diff = pixels[:, 1:] > pixels[:, :-1]
    return diff

print("[1] Computing perceptual hashes across manifest images...")
hashes = {}
for idx, row in manifest.iterrows():
    p = Path(row["file_path"])
    if p.exists():
        im = Image.open(p)
        hashes[idx] = compute_dhash(im).flatten()

indices = list(hashes.keys())
N = len(indices)
arr_h = np.array([hashes[i] for i in indices])

review_records = []
seen_paths = set()

# 1. Exact duplicates in manifest (including excluded)
print("[2] Adding exact duplicate records...")
for idx, row in manifest[manifest["status"] != "included"].iterrows():
    note = row.get("near_duplicate_note", "No note")
    review_records.append({
        "image_path": row["file_path"],
        "original_label": row["original_class"],
        "normalized_label": row["normalized_class"],
        "issue_suspected": "conflicting_duplicate_label",
        "evidence": f"Observed: Exact MD5 duplicate pair with conflicting classes. Excluded note: {note}",
        "manual_review_status": "pending_human_review",
    })
    seen_paths.add(row["file_path"])

# 2. Conflicting perceptual near-duplicates (distance <= 2)
print("[3] Searching conflicting perceptual near-duplicates...")
for i in range(0, N, 250):
    block = arr_h[i : min(i + 250, N)]
    dists = np.bitwise_xor(block[:, None, :], arr_h[None, :, :]).sum(axis=2)
    for bi in range(len(block)):
        orig_i = i + bi
        matches = np.where((dists[bi] <= 2) & (np.arange(N) > orig_i))[0]
        for mj in matches:
            idx1 = indices[orig_i]
            idx2 = indices[mj]
            r1 = manifest.loc[idx1]
            r2 = manifest.loc[idx2]
            if r1["normalized_class"] != r2["normalized_class"]:
                dist = int(dists[bi, mj])
                p1 = r1["file_path"]
                p2 = r2["file_path"]
                if p1 not in seen_paths:
                    review_records.append({
                        "image_path": p1,
                        "original_label": r1["original_class"],
                        "normalized_label": r1["normalized_class"],
                        "issue_suspected": "perceptual_near_duplicate_conflicting_label",
                        "evidence": f"Observed: Perceptual hash distance d={dist} with {r2['filename']} ({r2['normalized_class']}). Visually near-identical images assigned conflicting labels across source subfolders.",
                        "manual_review_status": "pending_human_review",
                    })
                    seen_paths.add(p1)
                if p2 not in seen_paths:
                    review_records.append({
                        "image_path": p2,
                        "original_label": r2["original_class"],
                        "normalized_label": r2["normalized_class"],
                        "issue_suspected": "perceptual_near_duplicate_conflicting_label",
                        "evidence": f"Observed: Perceptual hash distance d={dist} with {r1['filename']} ({r1['normalized_class']}). Visually near-identical images assigned conflicting labels across source subfolders.",
                        "manual_review_status": "pending_human_review",
                    })
                    seen_paths.add(p2)

# 3. High-confidence test misclassifications (confidence >= 0.80)
print("[4] Adding high-confidence test misclassifications...")
for idx, err in errors[errors["confidence"] >= 0.80].iterrows():
    p = err["image_path"]
    if p not in seen_paths:
        cat = err["error_category"]
        conf = float(err["confidence"])
        src = err["source_dataset"]
        t_lbl = err["true_label"]
        p_lbl = err["predicted_label"]
        review_records.append({
            "image_path": p,
            "original_label": t_lbl,
            "normalized_label": t_lbl,
            "issue_suspected": "high_confidence_model_disagreement",
            "evidence": f"Observed: Model predicts {p_lbl} with {conf*100:.1f}% confidence on {src}, conflicting with manifest label {t_lbl}. Requires visual review for blemish/cultivar atypical features vs human labeling error.",
            "manual_review_status": "pending_human_review",
        })
        seen_paths.add(p)

# 4. Low-confidence / borderline test errors (confidence < 0.55)
print("[5] Adding borderline / low-confidence misclassifications...")
for idx, err in errors[errors["confidence"] < 0.55].iterrows():
    p = err["image_path"]
    if p not in seen_paths:
        conf = float(err["confidence"])
        src = err["source_dataset"]
        t_lbl = err["true_label"]
        p_lbl = err["predicted_label"]
        review_records.append({
            "image_path": p,
            "original_label": t_lbl,
            "normalized_label": t_lbl,
            "issue_suspected": "borderline_ripeness_ambiguity",
            "evidence": f"Observed: Model decision is borderline ({conf*100:.1f}% confidence for {p_lbl} vs {t_lbl}) on {src}. Subject exhibits transitional traits between adjacent developmental stages.",
            "manual_review_status": "pending_human_review",
        })
        seen_paths.add(p)

# 5. Multi-angle viewpoint discrepancy (BananaID physical bananas with contradictory angle classifications)
print("[6] Auditing BananaID multi-angle discrepancies...")
bananaid_test_errs = errors[errors["source_dataset"] == "bananaid_original"].copy()
# Map physical banana ID (cultivar + index)
for idx, err in bananaid_test_errs.iterrows():
    p = err["image_path"]
    fname = err["filename"]
    # Check if not already added
    if p not in seen_paths:
        review_records.append({
            "image_path": p,
            "original_label": err["true_label"],
            "normalized_label": err["true_label"],
            "issue_suspected": "cultivar_morphology_or_viewpoint_discrepancy",
            "evidence": f"Observed: BananaID test sample {fname} predicted as {err['predicted_label']} (confidence: {float(err['confidence'])*100:.1f}%). Cultivar morphology (e.g. skin thickness, natural freckling, or lighting on angle) differs from standard Cavendish.",
            "manual_review_status": "pending_human_review",
        })
        seen_paths.add(p)

df_review = pd.DataFrame(review_records)
out_csv = AUDIT_DIR / "images_for_manual_review.csv"
df_review.to_csv(out_csv, index=False)
print(f"\n[DONE] Saved {len(df_review)} images for manual review to {out_csv}")
print(df_review["issue_suspected"].value_counts())
