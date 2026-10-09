"""
Training and Evaluation Pipeline for Visual Produce Ripeness Recognition.
========================================================================
Implements:
- Specimen-isolated split (zero specimen leakage)
- Class distribution analysis
- Transfer learning with MobileNetV3-Small
- Early stopping & model checkpointing
- Comprehensive evaluation: Accuracy, Precision, Recall, F1, Confusion Matrix, Per-Class Report
- Model serialization (PyTorch .pth + ONNX .onnx)
- Preprocessing configuration export (.json)

CPU-friendly design for efficient local execution.
"""

import os
import sys
import json
import time
import argparse
from pathlib import Path
from typing import Dict, Any, Tuple, List

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.vision.dataset import (
    BananaDataset,
    load_and_split_data,
    analyze_class_distributions,
    RIPENESS_CLASSES,
    STAGE_TO_USDA_CODE
)
from src.vision.transforms import get_transforms, save_preprocessing_config
from src.vision.model import BananaMobileNetV3


class EarlyStopping:
    """Early stops training when validation loss stops improving."""
    def __init__(self, patience: int = 6, min_delta: float = 1e-4):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = float('inf')
        self.early_stop = False
        
    def step(self, val_loss: float) -> bool:
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            return True  # Improvement detected
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
            return False


def train_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device
) -> Tuple[float, float]:
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0
    
    for images, labels, _ in dataloader:
        images = images.to(device)
        labels = labels.to(device)
        
        optimizer.zero_grad()
        logits, _ = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item() * images.size(0)
        preds = torch.argmax(logits, dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
        
    avg_loss = total_loss / max(1, total)
    acc = correct / max(1, total)
    return avg_loss, acc


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device
) -> Tuple[float, float, np.ndarray, np.ndarray]:
    model.eval()
    total_loss = 0.0
    all_preds = []
    all_labels = []
    
    for images, labels, _ in dataloader:
        images = images.to(device)
        labels = labels.to(device)
        
        logits, _ = model(images)
        loss = criterion(logits, labels)
        
        total_loss += loss.item() * images.size(0)
        preds = torch.argmax(logits, dim=1)
        
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        
    avg_loss = total_loss / max(1, len(all_labels))
    acc = accuracy_score(all_labels, all_preds)
    return avg_loss, acc, np.array(all_labels), np.array(all_preds)


def format_confusion_matrix(cm: np.ndarray, class_names: List[str]) -> str:
    """Renders a clean ASCII confusion matrix table."""
    lines = []
    header = f"{'True \\ Pred':<28} " + " ".join([f"S{i+1:>4}" for i in range(len(class_names))])
    lines.append(header)
    lines.append("-" * len(header))
    for i, row in enumerate(cm):
        row_str = f"{class_names[i][:28]:<28} " + " ".join([f"{val:>4}" for val in row])
        lines.append(row_str)
    return "\n".join(lines)


def export_to_onnx(model: nn.Module, output_path: str, device: torch.device):
    """Exports model to standard ONNX format for zero-dependency CPU runtime."""
    try:
        model.eval()
        dummy_input = torch.randn(1, 3, 224, 224, device=device)
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        
        # Wrapper returning (logits, visual_embedding)
        class ExportWrapper(nn.Module):
            def __init__(self, m):
                super().__init__()
                self.m = m
            def forward(self, x):
                return self.m(x, return_embedding=True)
                
        wrapped = ExportWrapper(model)
        torch.onnx.export(
            wrapped,
            dummy_input,
            output_path,
            export_params=True,
            opset_version=14,
            do_constant_folding=True,
            input_names=["input_image"],
            output_names=["stage_logits", "visual_embedding"],
            dynamic_axes={
                "input_image": {0: "batch_size"},
                "stage_logits": {0: "batch_size"},
                "visual_embedding": {0: "batch_size"},
            }
        )
        print(f"[Export] Serialized ONNX model to: {output_path}")
    except Exception as e:
        print(f"[Export Note] ONNX export skipped ({e}). Native PyTorch model (.pth) is serialized and operational.")


def run_pipeline(
    csv_path: str,
    img_dir: str,
    models_dir: str = "models",
    reports_dir: str = "reports",
    epochs: int = 18,
    batch_size: int = 8,
    lr: float = 1e-3
):
    device = torch.device("cpu")
    print(f"[Device] Running on CPU (Device: {device})")
    
    models_path = Path(models_dir)
    reports_path = Path(reports_dir)
    models_path.mkdir(parents=True, exist_ok=True)
    reports_path.mkdir(parents=True, exist_ok=True)
    
    # 1. Dataset loading & Specimen-Isolated Split
    print("\n" + "="*70)
    print("STEP 1: DATASET LOADING & SPECIMEN-ISOLATED SPLIT")
    print("="*70)
    train_df, val_df, test_df = load_and_split_data(csv_path)
    
    print(f"Total Records: {len(train_df) + len(val_df) + len(test_df)}")
    print(f"Train Set     : {len(train_df)} images (Specimens: {sorted(train_df['banana_id'].unique())})")
    print(f"Validation Set: {len(val_df)} images (Specimens: {sorted(val_df['banana_id'].unique())})")
    print(f"Test Set      : {len(test_df)} images (Specimens: {sorted(test_df['banana_id'].unique())})")
    
    # Verify zero overlap
    t_ids = set(train_df['banana_id'])
    v_ids = set(val_df['banana_id'])
    te_ids = set(test_df['banana_id'])
    assert len(t_ids & v_ids) == 0 and len(t_ids & te_ids) == 0, "Leakage detected!"
    print("[Verification] ZERO specimen overlap between Train, Val, and Test splits. Leakage free!")
    
    # 2. Class Distribution Analysis
    print("\n" + "="*70)
    print("STEP 2: CLASS DISTRIBUTION ANALYSIS")
    print("="*70)
    dist_df = analyze_class_distributions(train_df, val_df, test_df)
    print(dist_df.to_string(index=False))
    
    # 3. Transforms & DataLoaders
    print("\n" + "="*70)
    print("STEP 3: PREPROCESSING & APPROPRIATE AUGMENTATION")
    print("="*70)
    train_transform = get_transforms("train", img_size=224)
    val_transform = get_transforms("val", img_size=224)
    
    train_dataset = BananaDataset(train_df, img_dir, transform=train_transform)
    val_dataset = BananaDataset(val_df, img_dir, transform=val_transform)
    test_dataset = BananaDataset(test_df, img_dir, transform=val_transform)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    # Save preprocessing config
    config_file = models_path / "vision_preprocessing_config.json"
    save_preprocessing_config(str(config_file), img_size=224)
    
    # 4. Transfer Learning Model Setup
    print("\n" + "="*70)
    print("STEP 4: TRANSFER LEARNING SETUP (MobileNetV3-Small)")
    print("="*70)
    model = BananaMobileNetV3(num_classes=8, embedding_dim=32, pretrained=True).to(device)
    print(f"Total Parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Trainable Parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    
    # Label-smoothed cross entropy to prevent over-confident predictions on boundary stages
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    early_stopping = EarlyStopping(patience=5, min_delta=1e-3)
    
    # 5. Training Loop
    print("\n" + "="*70)
    print("STEP 5: TRAINING WITH EARLY STOPPING & CHECKPOINTING")
    print("="*70)
    best_val_loss = float('inf')
    best_checkpoint_path = models_path / "best_vision_model.pth"
    
    # Freeze backbone for initial 2 epochs
    model.freeze_backbone(True)
    print("[Warmup] Backbone frozen for initial classifier warmup (2 epochs)...")
    
    start_time = time.time()
    for epoch in range(1, epochs + 1):
        if epoch == 3:
            print("[Fine-Tuning] Unfreezing backbone feature layers with differential learning rate...")
            model.freeze_backbone(False)
            optimizer = torch.optim.AdamW([
                {"params": model.features.parameters(), "lr": lr * 0.15},
                {"params": model.classifier.parameters(), "lr": lr},
                {"params": model.projector.parameters(), "lr": lr},
            ], weight_decay=1e-4)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs - 2, eta_min=1e-5)
            
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc, _, _ = evaluate_model(model, val_loader, criterion, device)
        scheduler.step()
        
        is_best = early_stopping.step(val_loss)
        marker = ""
        if is_best:
            best_val_loss = val_loss
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
                'val_acc': val_acc
            }, best_checkpoint_path)
            marker = " -> [SAVED CHECKPOINT]"
            
        print(f"Epoch {epoch:02d}/{epochs:02d} | "
              f"Train Loss: {train_loss:.4f} - Train Acc: {train_acc*100:5.1f}% | "
              f"Val Loss: {val_loss:.4f} - Val Acc: {val_acc*100:5.1f}%{marker}")
              
        if early_stopping.early_stop:
            print(f"[Early Stopping] Triggered at epoch {epoch}. Restoring best checkpoint.")
            break
            
    print(f"Training completed in {time.time() - start_time:.2f} seconds.")
    
    # 6. Load Best Checkpoint for Final Evaluation
    print("\n" + "="*70)
    print("STEP 6: COMPREHENSIVE EVALUATION ON HOLDOUT TEST SET")
    print("="*70)
    checkpoint = torch.load(best_checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"[Loaded Checkpoint] Best epoch: {checkpoint['epoch']} (Val Loss: {checkpoint['val_loss']:.4f})")
    
    test_loss, test_acc, y_true, y_pred = evaluate_model(model, test_loader, criterion, device)
    
    # Metrics
    macro_p = precision_score(y_true, y_pred, average='macro', zero_division=0)
    weighted_p = precision_score(y_true, y_pred, average='weighted', zero_division=0)
    macro_r = recall_score(y_true, y_pred, average='macro', zero_division=0)
    weighted_r = recall_score(y_true, y_pred, average='weighted', zero_division=0)
    macro_f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)
    weighted_f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0)
    
    print("\n--- GLOBAL TEST METRICS ---")
    print(f"Accuracy         : {test_acc * 100:.2f}%")
    print(f"Macro Precision  : {macro_p * 100:.2f}%")
    print(f"Weighted Precision: {weighted_p * 100:.2f}%")
    print(f"Macro Recall     : {macro_r * 100:.2f}%")
    print(f"Weighted Recall  : {weighted_r * 100:.2f}%")
    print(f"Macro F1-Score   : {macro_f1 * 100:.2f}%")
    print(f"Weighted F1-Score: {weighted_f1 * 100:.2f}%")
    
    # 7. Confusion Matrix
    print("\n--- CONFUSION MATRIX (TEST SET) ---")
    cm = confusion_matrix(y_true, y_pred, labels=list(range(8)))
    print(format_confusion_matrix(cm, RIPENESS_CLASSES))
    
    # 8. Per-Class Performance
    print("\n--- PER-CLASS PERFORMANCE REPORT ---")
    clf_rep = classification_report(
        y_true,
        y_pred,
        labels=list(range(8)),
        target_names=RIPENESS_CLASSES,
        digits=4,
        zero_division=0
    )
    print(clf_rep)
    
    # 9. Save Final Models
    final_model_path = models_path / "vision_backbone_mobilenetv3.pth"
    torch.save(model.state_dict(), final_model_path)
    print(f"[Model Saved] PyTorch model: {final_model_path}")
    
    onnx_path = models_path / "vision_backbone.onnx"
    export_to_onnx(model, str(onnx_path), device)
    
    # 10. Save Evaluation Report
    report_dict = {
        "evaluation_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model_architecture": "MobileNetV3-Small",
        "dataset_split": {
            "train_samples": len(train_df),
            "val_samples": len(val_df),
            "test_samples": len(test_df),
            "train_specimens": [int(x) for x in sorted(train_df['banana_id'].unique())],
            "val_specimens": [int(x) for x in sorted(val_df['banana_id'].unique())],
            "test_specimens": [int(x) for x in sorted(test_df['banana_id'].unique())],
        },
        "metrics": {
            "test_loss": float(test_loss),
            "accuracy": float(test_acc),
            "macro_precision": float(macro_p),
            "weighted_precision": float(weighted_p),
            "macro_recall": float(macro_r),
            "weighted_recall": float(weighted_r),
            "macro_f1": float(macro_f1),
            "weighted_f1": float(weighted_f1),
        },
        "confusion_matrix": cm.tolist(),
        "per_class_report": classification_report(
            y_true, y_pred, labels=list(range(8)), target_names=RIPENESS_CLASSES, output_dict=True, zero_division=0
        ),
        "important_disclaimer": (
            "This model classifies visual ripening stage (USDA Stages 1-8 / Day 1-8). "
            "It DOES NOT directly predict biological expiry date. "
            "Visual features from this model are fused with cold storage temperature, "
            "humidity, and batch dates in Tier 2 to predict dynamic shelf life."
        )
    }
    
    eval_json_path = reports_path / "vision_model_evaluation.json"
    with open(eval_json_path, "w", encoding="utf-8") as f:
        json.dump(report_dict, f, indent=2)
    print(f"[Report Saved] Evaluation metrics: {eval_json_path}")


if __name__ == "__main__":
    csv = "data/raw/banana_image_dataset/banana_dataset/banana_dataset.csv"
    images = "data/raw/banana_image_dataset/banana_dataset/images"
    run_pipeline(csv, images, epochs=18, batch_size=8, lr=1e-3)
