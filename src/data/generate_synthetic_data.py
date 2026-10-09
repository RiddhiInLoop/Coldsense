"""
Synthetic Cold Storage Inventory & Expiry Dataset Generator.
============================================================
Physiologically grounded synthetic data generator using postharvest kinetic
degradation equations (Arrhenius / Q10 temperature-dependence, humidity stress,
and USDA visual progression stages).

Generated strictly for development and testing of the Expiry AI pipeline
prior to full-scale commercial facility data collection.
"""

import os
import math
import random
import datetime
from pathlib import Path
from typing import Dict, Any, List
import numpy as np
import pandas as pd

# Postharvest commodity physiological baselines
COMMODITY_PROFILES = {
    "banana": {
        "name": "Cavendish Banana",
        "optimal_temp_c": 13.5,
        "optimal_rh_pct": 90.0,
        "q10": 2.1,
        "typical_shelf_life_days": 24.0,
        "shelf_life_std": 3.5,
        "chilling_injury_threshold_c": 12.0
    },
    "apple": {
        "name": "Honeycrisp Apple",
        "optimal_temp_c": 2.0,
        "optimal_rh_pct": 92.0,
        "q10": 1.8,
        "typical_shelf_life_days": 90.0,
        "shelf_life_std": 10.0,
        "chilling_injury_threshold_c": 0.0
    },
    "avocado": {
        "name": "Hass Avocado",
        "optimal_temp_c": 6.0,
        "optimal_rh_pct": 88.0,
        "q10": 2.2,
        "typical_shelf_life_days": 21.0,
        "shelf_life_std": 3.0,
        "chilling_injury_threshold_c": 4.5
    },
    "tomato": {
        "name": "Roma Tomato",
        "optimal_temp_c": 10.0,
        "optimal_rh_pct": 85.0,
        "q10": 1.9,
        "typical_shelf_life_days": 18.0,
        "shelf_life_std": 2.5,
        "chilling_injury_threshold_c": 8.0
    },
    "leafy_greens": {
        "name": "Fresh Spinach",
        "optimal_temp_c": 1.5,
        "optimal_rh_pct": 95.0,
        "q10": 2.5,
        "typical_shelf_life_days": 12.0,
        "shelf_life_std": 2.0,
        "chilling_injury_threshold_c": -0.5
    }
}

SUPPLIERS = [
    {"id": "SUP-101", "name": "GreenValley Farms", "mean_quality": 0.95},
    {"id": "SUP-102", "name": "SunHarvest Organics", "mean_quality": 0.90},
    {"id": "SUP-103", "name": "Andes Orchards", "mean_quality": 0.82},
    {"id": "SUP-104", "name": "Delta Produce Wholesalers", "mean_quality": 0.75},
    {"id": "SUP-105", "name": "FreshRoots Cooperative", "mean_quality": 0.88},
]

STORAGE_ZONES = [
    "Zone_A_MainChamber",
    "Zone_B_PreCooling",
    "Zone_C_RipeningRoom",
    "Zone_D_BufferStorage"
]


def generate_synthetic_dataset(
    output_path: str,
    num_batches: int = 150,
    observations_per_batch: int = 10,
    seed: int = 42
) -> pd.DataFrame:
    rng = random.Random(seed)
    np_rng = np.random.RandomState(seed)
    
    rows: List[Dict[str, Any]] = []
    base_date = datetime.date(2026, 8, 1)
    
    for b_idx in range(1, num_batches + 1):
        batch_id = f"BATCH-2026-{b_idx:04d}"
        cat_key = rng.choice(list(COMMODITY_PROFILES.keys()))
        profile = COMMODITY_PROFILES[cat_key]
        supplier = rng.choice(SUPPLIERS)
        
        # Batch harvest date
        days_offset = rng.randint(0, 45)
        harvest_date = base_date + datetime.timedelta(days=days_offset)
        
        # Optional manufacturing / packaging date (1 to 3 days after harvest)
        has_mfg = rng.random() > 0.15
        if has_mfg:
            mfg_date = harvest_date + datetime.timedelta(days=rng.randint(1, 3))
            mfg_date_str = mfg_date.isoformat()
        else:
            mfg_date_str = None
            
        # Chamber assignment & storage environment baseline
        storage_zone = rng.choice(STORAGE_ZONES)
        zone_temp_offset = rng.uniform(-1.0, 3.5)  # Some zones deviate from optimal
        chamber_temp = profile["optimal_temp_c"] + zone_temp_offset
        chamber_rh = max(60.0, min(98.0, profile["optimal_rh_pct"] + rng.uniform(-8.0, 4.0)))
        
        # Supplier quality variation
        sup_quality = max(0.60, min(1.0, rng.gauss(supplier["mean_quality"], 0.05)))
        batch_total_life = profile["typical_shelf_life_days"] * sup_quality + rng.gauss(0, profile["shelf_life_std"] * 0.5)
        batch_total_life = max(5.0, batch_total_life)
        
        # Longitudinal observation timeline
        curr_obs_date = harvest_date + datetime.timedelta(days=rng.randint(1, 3))
        
        for obs_idx in range(observations_per_batch):
            obs_id = f"OBS-{b_idx:04d}-{obs_idx+1:02d}"
            batch_age_days = (curr_obs_date - harvest_date).days
            
            # Simulated environment with daily sensor noise & occasional spikes
            daily_temp = chamber_temp + rng.gauss(0, 0.4)
            daily_rh = chamber_rh + rng.gauss(0, 1.2)
            
            # Postharvest kinetic degradation formula
            temp_delta = daily_temp - profile["optimal_temp_c"]
            # Temperature acceleration factor
            k_temp = math.pow(profile["q10"], temp_delta / 10.0)
            
            # Chilling injury penalty if temperature dropped below critical threshold
            if daily_temp < profile["chilling_injury_threshold_c"]:
                k_temp *= 1.4  # Chilling damage accelerates internal breakdown
                
            # Low humidity stress accelerates peel browning and desiccation
            rh_stress = 1.0 + 0.4 * max(0.0, (profile["optimal_rh_pct"] - daily_rh) / 100.0)
            
            # Effective physiological age accumulated
            effective_decay = batch_age_days * k_temp * rh_stress
            
            # True remaining shelf life (days)
            rsl_exact = max(0.0, batch_total_life - effective_decay)
            rsl_days = round(float(rsl_exact), 2)
            
            # Fractional decay progress (0.0 = fresh intake, 1.0 = terminal expiry)
            decay_ratio = min(1.0, max(0.0, effective_decay / max(1.0, batch_total_life)))
            
            # Visual feature simulation
            has_photo = 1 if rng.random() > 0.18 else 0  # 18% missing photos
            
            if has_photo:
                # USDA Stage (1 to 8) aligned with biological decay progression
                # Stage 1: 0.0-0.15, Stage 2: 0.15-0.30, ..., Stage 8: >0.90
                stage_float = 1.0 + decay_ratio * 7.0 + rng.gauss(0, 0.3)
                vis_stage = int(max(1, min(8, round(stage_float))))
                
                # Softmax probabilities centered around vis_stage
                raw_logits = np.array([-abs(i - vis_stage) * 1.8 + rng.gauss(0, 0.15) for i in range(1, 9)])
                exp_l = np.exp(raw_logits - np.max(raw_logits))
                stage_probs = (exp_l / np.sum(exp_l)).round(4).tolist()
                
                # Defect score correlates with stage 7/8 and low humidity
                vis_defect = round(float(min(1.0, max(0.0, (decay_ratio ** 2) * 0.8 + (1.0 if daily_rh < 75 else 0.0) * 0.15 + rng.uniform(0, 0.08)))), 4)
                
                # 32-dimensional synthetic latent visual embedding
                vis_emb = np_rng.randn(32).astype(np.float32)
                vis_emb[vis_stage - 1] += 2.0  # Class signal embedded in specific latent dims
                vis_emb = (vis_emb / np.linalg.norm(vis_emb)).round(6).tolist()
            else:
                vis_stage = None
                stage_probs = [0.125] * 8
                vis_defect = 0.0
                vis_emb = [0.0] * 32
                
            # Ground truth sellability
            # Unsellable if RSL <= 1.0 days, or visual stage is Stage 8, or defect score >= 0.40
            is_sellable = 1
            if rsl_days <= 1.0 or (vis_stage is not None and vis_stage >= 8) or vis_defect >= 0.40:
                is_sellable = 0
                
            # Expiry Window Bounds (10th and 90th percentile estimates)
            window_min = max(0.0, round(rsl_days * 0.82 - 0.4, 2))
            window_max = round(rsl_days * 1.18 + 0.6, 2)
            
            # Storage zone with occasional missing sensor tag (~5%)
            obs_zone = storage_zone if rng.random() > 0.05 else None
            
            # Occasional missing telemetry reading (~3%)
            obs_temp = round(daily_temp, 2) if rng.random() > 0.03 else None
            obs_rh = round(daily_rh, 1) if rng.random() > 0.03 else None
            
            row = {
                # Identification
                "observation_id": obs_id,
                "batch_id": batch_id,
                # PRODUCT features
                "product_name": profile["name"],
                "product_category": cat_key,
                "supplier_name": supplier["name"],
                "supplier_id": supplier["id"],
                # DATE features
                "harvest_date": harvest_date.isoformat(),
                "manufacturing_date": mfg_date_str,
                "observation_date": curr_obs_date.isoformat(),
                "batch_age_days": batch_age_days,
                # STORAGE features
                "temperature_c": obs_temp,
                "humidity_pct": obs_rh,
                "storage_zone": obs_zone,
                # HISTORICAL features
                "typical_shelf_life_days": profile["typical_shelf_life_days"],
                "historical_category_mean": profile["typical_shelf_life_days"],
                "historical_category_std": profile["shelf_life_std"],
                "supplier_reliability_score": round(supplier["mean_quality"], 2),
                # VISUAL features
                "has_photo": has_photo,
                "vis_predicted_stage": vis_stage,
                "vis_defect_score": vis_defect,
                **{f"vis_stage_prob_{i+1}": stage_probs[i] for i in range(8)},
                **{f"vis_emb_{i}": vis_emb[i] for i in range(32)},
                # TARGETS
                "remaining_shelf_life_days": rsl_days,
                "expiry_window_min_days": window_min,
                "expiry_window_max_days": window_max,
                "sellable": is_sellable
            }
            rows.append(row)
            
            # Advance to next observation day
            curr_obs_date += datetime.timedelta(days=rng.randint(2, 4))
            
            # Stop observing if produce is completely senescent / spoiled
            if rsl_days <= 0.0 and decay_ratio >= 1.0:
                break
                
    df = pd.DataFrame(rows)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"[Synthetic Generator] Generated {len(df)} records across {num_batches} batches in {output_path}")
    return df


if __name__ == "__main__":
    out_csv = "data/synthetic/cold_storage_expiry_synthetic.csv"
    generate_synthetic_dataset(out_csv, num_batches=150, observations_per_batch=10)
