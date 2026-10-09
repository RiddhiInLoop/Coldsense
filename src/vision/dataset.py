"""
Banana Ripening Dataset Loader & Specimen-Isolated Splitter.
===========================================================
Strictly respects the biological ground truth of the dataset:
- Labels represent observation day (Day 1 to 8) / USDA Ripening Stage (Stage 1 to 8).
- DOES NOT invent artificial shelf-life or expiry dates.
- Enforces strict specimen-isolated splits (zero specimen leakage).
"""

import os
from pathlib import Path
from typing import Dict, List, Tuple, Any, Optional
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset

# Canonical USDA 8-stage ripeness taxonomy
RIPENESS_CLASSES = [
    "Stage_1_All_Green",
    "Stage_2_Trace_Yellow",
    "Stage_3_More_Green_Than_Yellow",
    "Stage_4_More_Yellow_Than_Green",
    "Stage_5_Yellow_Green_Tips",
    "Stage_6_All_Yellow",
    "Stage_7_Yellow_Brown_Spots",
    "Stage_8_Overripe_Senescent"
]

STAGE_TO_USDA_CODE = {
    1: "G1_ALL_GREEN",
    2: "G2_GREEN_TRACE_YELLOW",
    3: "G3_MORE_GREEN_THAN_YELLOW",
    4: "G4_MORE_YELLOW_THAN_GREEN",
    5: "G5_YELLOW_GREEN_TIPS",
    6: "G6_ALL_YELLOW",
    7: "G7_YELLOW_BROWN_SPOTS",
    8: "G8_OVERRIPE_SENESCENT"
}


class BananaDataset(Dataset):
    """PyTorch Dataset for Produce Ripeness Condition Recognition."""
    
    def __init__(self, df: pd.DataFrame, base_img_dir: str, transform=None):
        self.df = df.reset_index(drop=True)
        self.base_img_dir = Path(base_img_dir)
        self.transform = transform
        
    def __len__(self) -> int:
        return len(self.df)
        
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, Dict[str, Any]]:
        row = self.df.iloc[idx]
        
        # Resolve image filename from relative path (e.g. 'images/Banana1,1.jpeg')
        rel_path = row['file_path']
        filename = os.path.basename(rel_path)
        img_full_path = self.base_img_dir / filename
        
        if not img_full_path.exists():
            raise FileNotFoundError(f"Image not found at path: {img_full_path}")
            
        with Image.open(img_full_path) as img:
            img = img.convert("RGB")
            if self.transform:
                img_tensor = self.transform(img)
            else:
                from torchvision import transforms
                img_tensor = transforms.ToTensor()(img)
                
        # Target label: 0-indexed day_number (1-8 -> 0-7)
        day_number = int(row['day_number'])
        label = day_number - 1
        
        metadata = {
            "banana_id": int(row['banana_id']),
            "day_number": day_number,
            "stage_name": RIPENESS_CLASSES[label],
            "usda_code": STAGE_TO_USDA_CODE[day_number],
            "file_path": str(img_full_path),
            "split": str(row.get('split', ''))
        }
        
        return img_tensor, label, metadata


def load_and_split_data(
    csv_path: str,
    train_specimens: Optional[List[int]] = None,
    val_specimens: Optional[List[int]] = None,
    test_specimens: Optional[List[int]] = None
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Loads dataset metadata and splits it strictly at the specimen_id level.
    
    Default partition:
    - Train (7 specimens, 56 observations): Bananas 1 to 7 (58.3%)
    - Val   (2 specimens, 16 observations): Bananas 8 to 9 (16.7%)
    - Test  (3 specimens, 24 observations): Bananas 10 to 12 (25.0%, matches Kaggle split)
    """
    df = pd.read_csv(csv_path)
    
    if train_specimens is None:
        train_specimens = [1, 2, 3, 4, 5, 6, 7]
    if val_specimens is None:
        val_specimens = [8, 9]
    if test_specimens is None:
        test_specimens = [10, 11, 12]
        
    # Verify no specimen overlap between splits
    s_train = set(train_specimens)
    s_val = set(val_specimens)
    s_test = set(test_specimens)
    
    overlap = (s_train & s_val) | (s_train & s_test) | (s_val & s_test)
    if overlap:
        raise ValueError(f"FATAL: Specimen leakage detected! Overlapping specimens: {overlap}")
        
    train_df = df[df['banana_id'].isin(train_specimens)].copy().reset_index(drop=True)
    val_df = df[df['banana_id'].isin(val_specimens)].copy().reset_index(drop=True)
    test_df = df[df['banana_id'].isin(test_specimens)].copy().reset_index(drop=True)
    
    # Assign split column
    train_df['pipeline_split'] = 'train'
    val_df['pipeline_split'] = 'val'
    test_df['pipeline_split'] = 'test'
    
    return train_df, val_df, test_df


def analyze_class_distributions(train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame) -> pd.DataFrame:
    """
    Computes class counts and percentages across all splits.
    """
    splits = {
        'Train': train_df,
        'Val': val_df,
        'Test': test_df,
        'Total': pd.concat([train_df, val_df, test_df], ignore_index=True)
    }
    
    records = []
    for day in range(1, 9):
        class_name = RIPENESS_CLASSES[day - 1]
        usda_code = STAGE_TO_USDA_CODE[day]
        row_data = {
            "Day": day,
            "USDA Code": usda_code,
            "Class Name": class_name
        }
        for split_name, df_split in splits.items():
            count = int((df_split['day_number'] == day).sum())
            pct = (count / len(df_split)) * 100 if len(df_split) > 0 else 0.0
            row_data[f"{split_name} (Count)"] = count
            row_data[f"{split_name} (%)"] = round(pct, 1)
        records.append(row_data)
        
    summary_df = pd.DataFrame(records)
    return summary_df
