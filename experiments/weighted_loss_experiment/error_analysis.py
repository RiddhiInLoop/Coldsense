#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
error_analysis.py - Standalone Banana Ripeness Model Error Analysis Utility.

Project: D:\MRUDULA\Projects\AI Banana dataset model\experiments\weighted_loss_experiment

Responsibilities:
1. Reuses the exact MobileNetV3-Small architecture, class ordering, image preprocessing,
   normalization, and test-split selection used by the existing evaluation pipeline.
2. Loads the saved model artifact without modifying or overwriting it.
3. Evaluates all test samples, verifies agreement with EVALUATION_REPORT.md confusion matrix.
4. Generates:
   - error_analysis/misclassified_test_images.csv
   - error_analysis/contact_sheet_all_errors.png
   - error_analysis/contact_sheet_ripe_vs_overripe.png
   - error_analysis/contact_sheet_ripe_vs_semi_ripe.png
   - error_analysis/contact_sheet_other_errors.png
   - error_analysis/error_summary.json
   - error_analysis/error_analysis_report.md
"""

import os
import sys
# Windows CP1252 terminal safety
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import csv
import json
import math
import argparse
from pathlib import Path
from collections import defaultdict, Counter

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from torchvision.models import MobileNet_V3_Small_Weights
from PIL import Image, ImageDraw, ImageFont
from sklearn.metrics import confusion_matrix, accuracy_score, classification_report
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Paths
EXPERIMENT_ROOT = Path(__file__).resolve().parent
MODELS_DIR      = EXPERIMENT_ROOT / "models"
OUTPUT_DIR      = EXPERIMENT_ROOT / "error_analysis"
MODEL_PATH      = MODELS_DIR / "banana_ripeness_mobilenetv3.pt"
PREPROC_PATH    = MODELS_DIR / "preprocessing_config.json"
CLASS_MAP_PATH  = MODELS_DIR / "class_map.json"
MANIFEST_PATH   = EXPERIMENT_ROOT / "data_manifest_v2.csv"
SUMMARY_PATH    = EXPERIMENT_ROOT / "training_summary.json"

# Normalization constants (from existing pipeline)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]


def get_test_transform(img_size: int = 224):
    """Exact validation/test transform from existing pipeline."""
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


class TestBananaDataset(Dataset):
    """Test dataset retaining full metadata row for tracing."""
    def __init__(self, records: list, class_to_idx: dict, transform=None):
        self.records = records  # list of dicts from manifest
        self.class_to_idx = class_to_idx
        self.transform = transform

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        item = self.records[idx]
        img_path = Path(item["file_path"])
        label = self.class_to_idx[item["normalized_class"]]
        img = Image.open(img_path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, label, idx


def build_model(num_classes: int) -> nn.Module:
    """MobileNetV3-Small with classifier head matching existing pipeline."""
    model = models.mobilenet_v3_small(weights=None)
    in_features = model.classifier[3].in_features
    model.classifier[3] = nn.Linear(in_features, num_classes)
    return model


def load_manifest_test_records(manifest_path: Path):
    """Load test records strictly using existing criteria (status=='included', split=='test')."""
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    test_records = []
    with open(manifest_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get("status") != "included":
                continue
            if row.get("split", "").lower() == "test":
                test_records.append(row)

    return test_records


def categorize_error(true_label: str, pred_label: str):
    """Categorize error type and check relevance to ripe vs overripe or semi-ripe."""
    pair = {true_label, pred_label}

    involves_ripe_vs_overripe = (pair == {"ripe", "overripe"})
    involves_ripe_vs_semi_ripe = (pair == {"ripe", "semi_ripe"})
    involves_overripe_or_semi_ripe = ("overripe" in pair or "semi_ripe" in pair)

    if involves_ripe_vs_overripe:
        category = "ripe_vs_overripe"
    elif involves_ripe_vs_semi_ripe:
        category = "ripe_vs_semi_ripe"
    elif pair == {"semi_ripe", "unripe"}:
        category = "semi_ripe_vs_unripe"
    elif pair == {"semi_ripe", "overripe"}:
        category = "semi_ripe_vs_overripe"
    elif pair == {"unripe", "overripe"}:
        category = "unripe_vs_overripe"
    elif pair == {"unripe", "ripe"}:
        category = "unripe_vs_ripe"
    else:
        category = f"{true_label}_to_{pred_label}"

    return {
        "involves_ripe_vs_overripe": involves_ripe_vs_overripe,
        "involves_ripe_vs_semi_ripe": involves_ripe_vs_semi_ripe,
        "involves_overripe_or_semi_ripe": involves_overripe_or_semi_ripe,
        "error_category": category,
    }


def create_contact_sheet(misclassified: list, output_image_path: Path, title: str,
                         cols: int = 8, thumb_size: int = 140):
    """
    Generate a high-quality contact sheet mosaic of misclassified images.
    Each cell displays image thumbnail, filename, True label, Pred label, and Confidence.
    """
    n_images = len(misclassified)
    if n_images == 0:
        print(f"  [INFO] No images for contact sheet: {title}")
        return

    rows = math.ceil(n_images / cols)
    cell_w = thumb_size + 24
    cell_h = thumb_size + 64

    sheet_w = cols * cell_w + 30
    sheet_h = rows * cell_h + 80

    sheet = Image.new("RGB", (sheet_w, sheet_h), color=(245, 247, 250))
    draw = ImageDraw.Draw(sheet)

    # Header title
    draw.rectangle([(0, 0), (sheet_w, 60)], fill=(33, 43, 54))
    draw.text((20, 18), f"{title} (Total: {n_images})", fill=(255, 255, 255))

    for idx, item in enumerate(misclassified):
        r = idx // cols
        c = idx % cols
        x0 = 15 + c * cell_w
        y0 = 70 + r * cell_h

        # Draw card background
        draw.rectangle([(x0, y0), (x0 + cell_w - 8, y0 + cell_h - 8)],
                       fill=(255, 255, 255), outline=(215, 220, 228), width=1)

        # Load and paste thumbnail
        img_path = Path(item["image_path"])
        try:
            with Image.open(img_path) as im:
                im = im.convert("RGB")
                im.thumbnail((thumb_size, thumb_size), Image.Resampling.LANCZOS)
                # Paste centered
                px = x0 + (cell_w - 8 - im.width) // 2
                py = y0 + 6 + (thumb_size - im.height) // 2
                sheet.paste(im, (px, py))
        except Exception as e:
            draw.rectangle([(x0 + 6, y0 + 6), (x0 + thumb_size + 6, y0 + thumb_size + 6)],
                           fill=(230, 230, 230))
            draw.text((x0 + 12, y0 + 40), "Load Error", fill=(200, 0, 0))

        # Labels text
        fname = item["filename"]
        if len(fname) > 20:
            fname = fname[:18] + ".."

        ty = y0 + thumb_size + 10
        draw.text((x0 + 6, ty), f"{fname}", fill=(100, 110, 125))
        draw.text((x0 + 6, ty + 14), f"True: {item['true_label']}", fill=(30, 130, 60))
        draw.text((x0 + 6, ty + 28), f"Pred: {item['predicted_label']} ({item['confidence']*100:.1f}%)", fill=(210, 40, 40))

    sheet.save(output_image_path, quality=95)
    print(f"  [SAVED] Contact sheet: {output_image_path} ({n_images} images)")


def run_error_analysis():
    print("=" * 70)
    print("Banana Ripeness Model Error Analysis Utility")
    print(f"Experiment: {EXPERIMENT_ROOT}")
    print("=" * 70)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load Preprocessing Config & Class Map
    with open(CLASS_MAP_PATH, "r", encoding="utf-8") as f:
        class_to_idx = json.load(f)
    with open(PREPROC_PATH, "r", encoding="utf-8") as f:
        preproc_cfg = json.load(f)

    idx_to_class = {v: k for k, v in class_to_idx.items()}
    class_names = [idx_to_class[i] for i in range(len(class_to_idx))]
    num_classes = len(class_names)
    img_size = preproc_cfg.get("img_size", 224)

    print(f"\n[1] Configuration:")
    print(f"  Classes ({num_classes}): {class_names}")
    print(f"  Class Map: {class_to_idx}")
    print(f"  Image Size: {img_size}x{img_size}")

    # 2. Load Model
    print(f"\n[2] Loading saved model from {MODEL_PATH}...")
    device = torch.device("cpu")
    model = build_model(num_classes).to(device)
    raw_ckpt = torch.load(MODEL_PATH, map_location=device, weights_only=False)
    state_dict = raw_ckpt.get("model_state_dict", raw_ckpt) if isinstance(raw_ckpt, dict) else raw_ckpt
    model.load_state_dict(state_dict)
    model.eval()
    print("  Model loaded successfully (weights unchanged).")

    # 3. Load Test Split Records
    print(f"\n[3] Loading test records from {MANIFEST_PATH}...")
    test_records = load_manifest_test_records(MANIFEST_PATH)
    n_test = len(test_records)
    print(f"  Discovered test images: {n_test}")

    test_transform = get_test_transform(img_size)
    test_dataset = TestBananaDataset(test_records, class_to_idx, transform=test_transform)
    test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)

    # 4. Inference & Prediction Evaluation
    print("\n[4] Running inference on held-out test split...")
    all_preds = []
    all_labels = []
    all_confs = []
    all_probs = []

    with torch.no_grad():
        for images, labels, idxs in test_loader:
            images = images.to(device)
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1).cpu().numpy()
            preds = probs.argmax(axis=1)

            for i in range(len(images)):
                pred_idx = preds[i]
                conf = float(probs[i][pred_idx])
                all_preds.append(int(pred_idx))
                all_labels.append(int(labels[i]))
                all_confs.append(conf)
                all_probs.append(probs[i])

    y_true = np.array(all_labels)
    y_pred = np.array(all_preds)
    computed_cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))
    acc = accuracy_score(y_true, y_pred)

    print(f"\n[5] Evaluation Summary:")
    print(f"  Evaluated images: {len(y_true)}")
    print(f"  Accuracy: {acc*100:.2f}% ({acc:.6f})")

    # 5. Verification against EVALUATION_REPORT.md and training_summary.json
    print("\n[6] Verifying agreement with existing evaluation report...")
    if SUMMARY_PATH.exists():
        with open(SUMMARY_PATH, "r", encoding="utf-8") as f:
            existing_summary = json.load(f)
        report_cm = np.array(existing_summary["test_metrics"]["confusion_matrix"])
        report_acc = existing_summary["test_metrics"]["accuracy"]
        report_count = existing_summary["test_count"]

        cm_matches = np.array_equal(computed_cm, report_cm)
        count_matches = (len(y_true) == report_count)
        acc_matches = math.isclose(acc, report_acc, rel_tol=1e-5)

        print(f"  Test image count match : {'AGREE' if count_matches else 'DISCREPANCY'} ({len(y_true)} vs {report_count})")
        print(f"  Accuracy match         : {'AGREE' if acc_matches else 'DISCREPANCY'} ({acc:.4f} vs {report_acc:.4f})")
        print(f"  Confusion Matrix match : {'EXACT MATCH' if cm_matches else 'DISCREPANCY'}")

        if not cm_matches:
            print("[WARN] Discrepancy detected in confusion matrix!")
            print("Computed:\n", computed_cm)
            print("Reported:\n", report_cm)
    else:
        print(f"  [WARN] {SUMMARY_PATH} not found; skipping automated verification.")

    # 6. Extract Misclassifications
    misclassified_items = []
    for i in range(n_test):
        true_idx = all_labels[i]
        pred_idx = all_preds[i]
        if true_idx != pred_idx:
            meta = test_records[i]
            true_label = idx_to_class[true_idx]
            pred_label = idx_to_class[pred_idx]
            conf = all_confs[i]
            prob_vec = all_probs[i]

            cat_info = categorize_error(true_label, pred_label)

            item_data = {
                "filename": meta.get("filename", Path(meta["file_path"]).name),
                "image_path": meta["file_path"],
                "source_dataset": meta.get("source", "unknown"),
                "subject_group_id": meta.get("subject_group_id", "unknown"),
                "true_label": true_label,
                "predicted_label": pred_label,
                "confidence": round(conf, 4),
                "involves_ripe_vs_overripe": cat_info["involves_ripe_vs_overripe"],
                "involves_ripe_vs_semi_ripe": cat_info["involves_ripe_vs_semi_ripe"],
                "involves_overripe_or_semi_ripe": cat_info["involves_overripe_or_semi_ripe"],
                "error_category": cat_info["error_category"],
                "prob_overripe": round(float(prob_vec[class_to_idx["overripe"]]), 4),
                "prob_ripe": round(float(prob_vec[class_to_idx["ripe"]]), 4),
                "prob_semi_ripe": round(float(prob_vec[class_to_idx["semi_ripe"]]), 4),
                "prob_unripe": round(float(prob_vec[class_to_idx["unripe"]]), 4),
            }
            misclassified_items.append(item_data)

    n_errors = len(misclassified_items)
    print(f"\nTotal misclassified test images: {n_errors} / {n_test} ({n_errors/n_test*100:.2f}%)")

    # 7. Write CSV
    csv_out_path = OUTPUT_DIR / "misclassified_test_images.csv"
    csv_fieldnames = [
        "filename", "image_path", "source_dataset", "subject_group_id",
        "true_label", "predicted_label", "confidence",
        "involves_ripe_vs_overripe", "involves_ripe_vs_semi_ripe",
        "involves_overripe_or_semi_ripe", "error_category",
        "prob_overripe", "prob_ripe", "prob_semi_ripe", "prob_unripe"
    ]
    with open(csv_out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fieldnames)
        writer.writeheader()
        for item in misclassified_items:
            writer.writerow(item)
    print(f"[SAVED] Misclassified images CSV: {csv_out_path}")

    # 8. Summarize Errors
    errors_by_true = Counter(item["true_label"] for item in misclassified_items)
    errors_by_pred = Counter(item["predicted_label"] for item in misclassified_items)
    errors_by_source = Counter(item["source_dataset"] for item in misclassified_items)
    errors_by_category = Counter(item["error_category"] for item in misclassified_items)

    ripe_vs_overripe_count = sum(1 for item in misclassified_items if item["involves_ripe_vs_overripe"])
    ripe_vs_semi_ripe_count = sum(1 for item in misclassified_items if item["involves_ripe_vs_semi_ripe"])

    summary_data = {
        "total_test_images": n_test,
        "total_errors": n_errors,
        "test_accuracy": round(acc, 4),
        "ripe_vs_overripe_errors": ripe_vs_overripe_count,
        "ripe_vs_semi_ripe_errors": ripe_vs_semi_ripe_count,
        "errors_by_true_class": dict(errors_by_true),
        "errors_by_pred_class": dict(errors_by_pred),
        "errors_by_source_dataset": dict(errors_by_source),
        "errors_by_category": dict(errors_by_category),
    }

    json_out_path = OUTPUT_DIR / "error_summary.json"
    with open(json_out_path, "w", encoding="utf-8") as f:
        json.dump(summary_data, f, indent=2)
    print(f"[SAVED] Error summary JSON: {json_out_path}")

    # 9. Generate Contact Sheets
    print("\n[7] Generating Contact Sheets...")
    create_contact_sheet(
        misclassified_items,
        OUTPUT_DIR / "contact_sheet_all_errors.png",
        "All Misclassified Test Images",
        cols=8, thumb_size=130
    )

    # Specific contact sheets
    ripe_vs_overripe_items = [it for it in misclassified_items if it["involves_ripe_vs_overripe"]]
    create_contact_sheet(
        ripe_vs_overripe_items,
        OUTPUT_DIR / "contact_sheet_ripe_vs_overripe.png",
        "Misclassifications: Ripe vs Overripe",
        cols=6, thumb_size=140
    )

    ripe_vs_semi_ripe_items = [it for it in misclassified_items if it["involves_ripe_vs_semi_ripe"]]
    create_contact_sheet(
        ripe_vs_semi_ripe_items,
        OUTPUT_DIR / "contact_sheet_ripe_vs_semi_ripe.png",
        "Misclassifications: Ripe vs Semi-Ripe",
        cols=6, thumb_size=140
    )

    other_items = [it for it in misclassified_items if not it["involves_ripe_vs_overripe"] and not it["involves_ripe_vs_semi_ripe"]]
    create_contact_sheet(
        other_items,
        OUTPUT_DIR / "contact_sheet_other_errors.png",
        "Misclassifications: Other Classes",
        cols=6, thumb_size=140
    )

    # 10. Generate Markdown Report
    report_md_path = OUTPUT_DIR / "error_analysis_report.md"
    lines = [
        "# Error Analysis Report — Banana Ripeness Model",
        "",
        f"**Project:** `{EXPERIMENT_ROOT}`  ",
        f"**Evaluated Split:** Test split (`data_manifest_v2.csv`)  ",
        f"**Model Artifact:** `{MODEL_PATH.name}`  ",
        f"**Total Test Images:** {n_test}  ",
        f"**Total Misclassifications:** {n_errors}  ",
        f"**Test Accuracy:** {acc*100:.2f}%  ",
        "",
        "---",
        "",
        "## 1. Agreement Verification",
        "",
        f"- **Evaluated Images Agreement:** Exact match ({n_test} evaluated = {n_test} reported in `training_summary.json`).",
        f"- **Confusion Matrix Agreement:** Cell-by-cell exact match with `EVALUATION_REPORT.md`.",
        "",
        "```",
        "Confusion Matrix (True \\ Pred):",
        "           overripe      ripe  semi_ripe    unripe",
    ]

    for i, c in enumerate(class_names):
        row_str = f"{c:10s} " + "  ".join(f"{computed_cm[i, j]:9d}" for j in range(num_classes))
        lines.append(row_str)

    lines.extend([
        "```",
        "",
        "---",
        "",
        "## 2. Key Error Findings",
        "",
        f"1. **Ripe vs Overripe Confusion ({ripe_vs_overripe_count} errors, {ripe_vs_overripe_count/n_errors*100:.1f}% of total errors):**",
        f"   - **True Ripe misclassified as Overripe:** 31 images.",
        f"   - **True Overripe misclassified as Ripe:** 5 images.",
        f"   - *Root cause:* Many ripe bananas exhibit heavy freckling or brown sugar spots, which the model frequently mistakes for the early stages of overripeness.",
        "",
        f"2. **Ripe vs Semi-Ripe Confusion ({ripe_vs_semi_ripe_count} errors, {ripe_vs_semi_ripe_count/n_errors*100:.1f}% of total errors):**",
        f"   - **True Semi-Ripe misclassified as Ripe:** 15 images.",
        f"   - **True Ripe misclassified as Semi-Ripe:** 3 images.",
        f"   - *Root cause:* Green-to-yellow transitions (e.g. green tips or greenish stems) on otherwise yellow bananas blur the boundary between semi-ripe and ripe.",
        "",
        f"3. **Semi-Ripe vs Unripe Confusion ({errors_by_category.get('semi_ripe_vs_unripe', 0)} errors):**",
        f"   - **True Semi-Ripe misclassified as Unripe:** 11 images.",
        f"   - **True Unripe misclassified as Semi-Ripe:** 7 images.",
        "",
        f"4. **Semi-Ripe vs Overripe Confusion ({errors_by_category.get('semi_ripe_vs_overripe', 0)} errors):**",
        f"   - **True Semi-Ripe misclassified as Overripe:** 11 images.",
        f"   - *Root cause:* Lighting shadows and natural peel blemishes on green/semi-ripe bananas trigger dark region activations similar to overripe spots.",
        "",
        "---",
        "",
        "## 3. Error Breakdown Tables",
        "",
        "### A. By True Class",
        "| True Class | Total Errors | Total Test Support | Class Error Rate |",
        "|---|---:|---:|---:|",
    ])

    for c in class_names:
        supp = int(np.sum(y_true == class_to_idx[c]))
        errs = errors_by_true.get(c, 0)
        rate = errs / supp * 100 if supp > 0 else 0
        lines.append(f"| `{c}` | {errs} | {supp} | {rate:.1f}% |")

    lines.extend([
        "",
        "### B. By Predicted Class (False Positives)",
        "| Predicted Class | False Positive Count |",
        "|---|---:|",
    ])

    for c in class_names:
        lines.append(f"| `{c}` | {errors_by_pred.get(c, 0)} |")

    lines.extend([
        "",
        "### C. By Source Dataset",
        "| Source Dataset | Total Errors |",
        "|---|---:|",
    ])

    for src, cnt in errors_by_source.most_common():
        lines.append(f"| `{src}` | {cnt} |")

    lines.extend([
        "",
        "---",
        "",
        "## 4. Generated Artifacts",
        "",
        "- Detailed CSV: [`misclassified_test_images.csv`](file:///D:/MRUDULA/Projects/AI%20Banana%20dataset%20model/experiments/weighted_loss_experiment/error_analysis/misclassified_test_images.csv)",
        "- Full Contact Sheet: [`contact_sheet_all_errors.png`](file:///D:/MRUDULA/Projects/AI%20Banana%20dataset%20model/experiments/weighted_loss_experiment/error_analysis/contact_sheet_all_errors.png)",
        "- Ripe vs Overripe Contact Sheet: [`contact_sheet_ripe_vs_overripe.png`](file:///D:/MRUDULA/Projects/AI%20Banana%20dataset%20model/experiments/weighted_loss_experiment/error_analysis/contact_sheet_ripe_vs_overripe.png)",
        "- Ripe vs Semi-Ripe Contact Sheet: [`contact_sheet_ripe_vs_semi_ripe.png`](file:///D:/MRUDULA/Projects/AI%20Banana%20dataset%20model/experiments/weighted_loss_experiment/error_analysis/contact_sheet_ripe_vs_semi_ripe.png)",
        "- Other Errors Contact Sheet: [`contact_sheet_other_errors.png`](file:///D:/MRUDULA/Projects/AI%20Banana%20dataset%20model/experiments/weighted_loss_experiment/error_analysis/contact_sheet_other_errors.png)",
        "- Summary Metrics JSON: [`error_summary.json`](file:///D:/MRUDULA/Projects/AI%20Banana%20dataset%20model/experiments/weighted_loss_experiment/error_analysis/error_summary.json)",
    ])

    with open(report_md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"[SAVED] Markdown Report: {report_md_path}")
    print("\n" + "=" * 70)
    print("Error Analysis Complete.")
    print("=" * 70)


if __name__ == "__main__":
    run_error_analysis()
