#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
evaluate_expiry.py
==================
Independent Test Set Evaluation for Image-Based Banana Expiry Regressor.

Evaluates on held-out test bananas (Bananas 10, 11, 12 — 24 images).
Generates detailed predictions CSV and summary metrics report.
"""

import sys
import json
import csv
import pathlib
import argparse
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import models, transforms
from PIL import Image

# Re-use definitions
from train_expiry import (
    BananaExpiryRegressor,
    BananaExpiryDataset,
    AspectRatioPreservingPadResize,
    IMG_SIZE,
    NEUTRAL_FILL,
    IMAGENET_MEAN,
    IMAGENET_STD
)

EXPERIMENT_DIR = pathlib.Path(__file__).resolve().parent

def get_test_transform():
    return transforms.Compose([
        AspectRatioPreservingPadResize(IMG_SIZE, NEUTRAL_FILL),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
    ])

def evaluate_test_set(checkpoint_path=None, test_csv=None):
    if checkpoint_path is None:
        checkpoint_path = EXPERIMENT_DIR / "models" / "banana_expiry_mobilenetv3.pt"
    else:
        checkpoint_path = pathlib.Path(checkpoint_path)

    if test_csv is None:
        test_csv = EXPERIMENT_DIR / "manifests" / "test.csv"
    else:
        test_csv = pathlib.Path(test_csv)

    reports_dir = EXPERIMENT_DIR / "reports"
    models_dir = EXPERIMENT_DIR / "models"
    reports_dir.mkdir(parents=True, exist_ok=True)

    print(f"[Eval] Loading checkpoint: {checkpoint_path}")
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    
    model = BananaExpiryRegressor()
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    test_tf = get_test_transform()
    test_dataset = BananaExpiryDataset(test_csv, transform=test_tf)
    test_loader = DataLoader(test_dataset, batch_size=8, shuffle=False)

    print(f"[Eval] Evaluating {len(test_dataset)} test images from held-out bananas (Bananas 10-12)...")

    predictions = []
    targets_all = []
    preds_all = []

    with torch.no_grad():
        for i, (imgs, targets, banana_ids, day_numbers) in enumerate(test_loader):
            outputs = model(imgs)
            for j in range(len(targets)):
                item_idx = i * 8 + j
                sample_meta = test_dataset.samples[item_idx]
                t_val = float(targets[j].item())
                p_val = float(outputs[j].item())
                err = p_val - t_val
                abs_err = abs(err)
                sq_err = err ** 2

                targets_all.append(t_val)
                preds_all.append(p_val)

                predictions.append({
                    "banana_id": int(banana_ids[j].item()),
                    "day_number": int(day_numbers[j].item()),
                    "true_days_remaining": round(t_val, 2),
                    "predicted_days_remaining": round(p_val, 2),
                    "error_days": round(err, 3),
                    "absolute_error_days": round(abs_err, 3),
                    "squared_error": round(sq_err, 3),
                    "filename": sample_meta["filename"],
                    "image_path": sample_meta["image_path"]
                })

    targets_arr = np.array(targets_all)
    preds_arr = np.array(preds_all)
    abs_errors = np.abs(preds_arr - targets_arr)
    sq_errors = (preds_arr - targets_arr) ** 2

    # Primary metrics
    test_mae = float(np.mean(abs_errors))
    test_rmse = float(np.sqrt(np.mean(sq_errors)))
    test_bias = float(np.mean(preds_arr - targets_arr))
    test_max_err = float(np.max(abs_errors))

    # Baseline comparison: Mean prediction baseline
    train_mean = ckpt.get("train_mean_rsl", 3.5)
    baseline_abs_errors = np.abs(train_mean - targets_arr)
    baseline_sq_errors = (train_mean - targets_arr) ** 2
    baseline_mae = float(np.mean(baseline_abs_errors))
    baseline_rmse = float(np.sqrt(np.mean(baseline_sq_errors)))

    mae_reduction = (baseline_mae - test_mae) / baseline_mae * 100.0

    # Per-banana breakdown
    banana_stats = {}
    for bid in [10, 11, 12]:
        sub_preds = [p for p in predictions if p["banana_id"] == bid]
        if sub_preds:
            sub_abs = [p["absolute_error_days"] for p in sub_preds]
            sub_sq = [p["squared_error"] for p in sub_preds]
            banana_stats[f"banana_{bid}"] = {
                "count": len(sub_preds),
                "mae_days": round(float(np.mean(sub_abs)), 3),
                "rmse_days": round(float(np.sqrt(np.mean(sub_sq))), 3)
            }

    # Save detailed predictions CSV
    csv_out = reports_dir / "test_predictions.csv"
    with open(csv_out, "w", newline="", encoding="utf-8") as f:
        fieldnames = ["banana_id", "day_number", "true_days_remaining", "predicted_days_remaining",
                      "error_days", "absolute_error_days", "squared_error", "filename", "image_path"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(predictions)
    print(f"[Saved] Detailed test predictions: {csv_out}")

    # Summary metrics payload
    metrics = {
        "test_samples": len(predictions),
        "test_bananas": [10, 11, 12],
        "test_mae_days": round(test_mae, 4),
        "test_rmse_days": round(test_rmse, 4),
        "test_bias_days": round(test_bias, 4),
        "test_max_error_days": round(test_max_err, 4),
        "baseline_mae_days": round(baseline_mae, 4),
        "baseline_rmse_days": round(baseline_rmse, 4),
        "mae_reduction_percent": round(mae_reduction, 2),
        "val_mae_days": round(ckpt.get("val_mae", 0.0), 4),
        "per_banana_metrics": banana_stats,
        "checkpoint": str(checkpoint_path.name),
        "best_epoch": ckpt.get("epoch", -1)
    }

    metrics_out = models_dir / "test_evaluation_metrics.json"
    with open(metrics_out, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"[Saved] Evaluation summary JSON: {metrics_out}")

    # Print summary
    print("\n" + "=" * 60)
    print("       INDEPENDENT TEST SET EVALUATION SUMMARY       ")
    print("=" * 60)
    print(f"Test samples (held-out):    {len(predictions)} images")
    print(f"Independent test bananas:   Bananas 10, 11, 12 (3 subjects)")
    print(f"Model Test MAE:             {test_mae:.3f} days")
    print(f"Model Test RMSE:            {test_rmse:.3f} days")
    print(f"Model Bias (mean error):    {test_bias:+.3f} days")
    print(f"Maximum absolute error:     {test_max_err:.3f} days")
    print("-" * 60)
    print(f"Baseline Test MAE:          {baseline_mae:.3f} days (constant mean={train_mean:.1f}d)")
    print(f"Baseline Test RMSE:         {baseline_rmse:.3f} days")
    print(f"MAE Error Reduction:        {mae_reduction:.1f}% improvement over baseline")
    print("-" * 60)
    print("Performance by Banana:")
    for k, v in banana_stats.items():
        print(f"  {k}: MAE={v['mae_days']:.3f}d, RMSE={v['rmse_days']:.3f}d (n={v['count']})")
    print("=" * 60)

    return metrics

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--test_csv", type=str, default=None)
    args = parser.parse_args()
    evaluate_test_set(args.checkpoint, args.test_csv)
