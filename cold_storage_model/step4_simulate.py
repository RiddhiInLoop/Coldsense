"""
ColdSense -- Step 4: Evidence-Constrained Synthetic Cold-Storage Simulator
==========================================================================
Generates synthetic cold-storage observation data for 11 fruits.

EVIDENCE HIERARCHY (per design document step4_design.md):
  A. REAL DATA       : None used in this simulator (Bath banana = Steps 1-2 only)
  B. PUBLISHED       : Storage temps, RH, life ranges, chilling thresholds (fruit_params.csv)
  C. DERIVED         : Q10 for Banana(2.23), Apple(2.334), Mango(5.049)
  D. ASSUMED         : Q10=2.5 for 8 fruits; AR(1) env params; door-opening params;
                       batch variation factors; spoilage risk exponent
  E. SYNTHETIC       : All output rows (source="SIMULATED")

CRITICAL CONSTRAINTS:
  - No IntelliStore data used (not present in workspace)
  - No Hohenheim data used (not present in workspace)
  - No invented fruit-specific Q10 values
  - All ASSUMED parameters explicitly labelled
  - No target leakage in feature engineering
"""

import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

import os
import json
import warnings
import datetime
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

RANDOM_SEED = 42
RNG = np.random.default_rng(RANDOM_SEED)
BASE = r"d:\Ai_project"
N_BATCHES_PER_FRUIT = 200   # minimum required

# ===========================================================================
# SECTION 1: LOAD AND VALIDATE fruit_params.csv
# ===========================================================================
print("\n" + "="*70)
print("SECTION 1 -- LOADING FRUIT PARAMETERS")
print("="*70)

params_df = pd.read_csv(os.path.join(BASE, "fruit_params.csv"))
print(f"Loaded fruit_params.csv: {len(params_df)} fruits")

# Build per-fruit parameter dict with explicit provenance
FRUIT_PARAMS = {}
for _, row in params_df.iterrows():
    product = row["product"]
    t_min   = float(row["t_opt_min_c"])
    t_max   = float(row["t_opt_max_c"])
    rh_min  = float(row["rh_opt_min_pct"])
    rh_max  = float(row["rh_opt_max_pct"])
    sl_min  = float(row["storage_life_min_days"])
    sl_max  = float(row["storage_life_max_days"])

    # T_ref = midpoint of optimum temperature range (PUBLISHED)
    t_ref = (t_min + t_max) / 2.0

    # L_ref = midpoint of storage life range (PUBLISHED)
    l_ref = (sl_min + sl_max) / 2.0

    # Q10: use published/derived if available; else ASSUMED = 2.5
    q10_raw    = row["q10"]
    q10_source = str(row["q10_source"]).strip()
    if pd.isna(q10_raw) or str(q10_raw).strip() in ("", "nan", "MISSING"):
        q10       = 2.5
        q10_prov  = "ASSUMED"
        q10_note  = (
            "Q10=2.5 assumed from FAO postharvest guide range 2-3 fold per 10C "
            "(fao.org/4/y5431e/y5431e04.htm). NOT fruit-specific."
        )
    else:
        q10      = float(q10_raw)
        q10_prov = q10_source   # "direct_reported" or "derived_from_source_respiration_data"
        q10_note = str(row["q10_note"])

    # Chilling threshold
    chill_thresh = row["chilling_threshold_c"]
    if pd.isna(chill_thresh):
        chill_thresh = None
    else:
        chill_thresh = float(chill_thresh)

    FRUIT_PARAMS[product] = {
        "t_opt_min"   : t_min,
        "t_opt_max"   : t_max,
        "t_ref"       : t_ref,
        "rh_min"      : rh_min,
        "rh_max"      : rh_max,
        "l_ref"       : l_ref,
        "sl_min"      : sl_min,
        "sl_max"      : sl_max,
        "q10"         : q10,
        "q10_prov"    : q10_prov,
        "q10_note"    : q10_note,
        "chill_thresh": chill_thresh,
    }
    chill_str = f"{chill_thresh:.1f}C" if chill_thresh else "None"
    print(f"  {product:<12} T_ref={t_ref:.2f}C  L_ref={l_ref:.1f}d  "
          f"Q10={q10:.3f}({q10_prov[:8]})  Chill={chill_str}")

# ===========================================================================
# SECTION 2: SIMULATION ASSUMPTIONS TABLE
# ===========================================================================
print("\n" + "="*70)
print("SECTION 2 -- SIMULATION ASSUMPTIONS")
print("="*70)

ASSUMPTIONS = {
    "env_ar1_phi": {
        "value"     : 0.92,
        "provenance": "ASSUMED",
        "basis"     : "Typical AR(1) autocorrelation coefficient for commercial cold rooms from refrigeration engineering. Hohenheim dataset not available.",
    },
    "env_sigma_c": {
        "value"     : 0.3,
        "provenance": "ASSUMED",
        "basis"     : "Standard cold-room temperature fluctuation ±0.5C interpreted as ~2-sigma. Hohenheim not available.",
    },
    "sensor_noise_c": {
        "value"     : 0.1,
        "provenance": "ASSUMED",
        "basis"     : "Typical IoT temperature sensor noise level (±0.1C). No specific sensor datasheet available.",
    },
    "door_lambda_per_day": {
        "value"     : 1.0,
        "provenance": "ASSUMED",
        "basis"     : "Average 1 door-opening event per day. Commercial cold rooms. Hohenheim not available.",
    },
    "door_temp_rise_min_c": {
        "value"     : 1.5,
        "provenance": "ASSUMED",
        "basis"     : "Minimum door-opening temperature disturbance. Industry practice.",
    },
    "door_temp_rise_max_c": {
        "value"     : 3.5,
        "provenance": "ASSUMED",
        "basis"     : "Maximum door-opening temperature disturbance. Industry practice.",
    },
    "door_duration_min_min": {
        "value"     : 15,
        "provenance": "ASSUMED",
        "basis"     : "Minimum door-open duration in minutes. Industry practice.",
    },
    "door_duration_max_min": {
        "value"     : 30,
        "provenance": "ASSUMED",
        "basis"     : "Maximum door-open duration in minutes. Industry practice.",
    },
    "door_recovery_tau_min": {
        "value"     : 20,
        "provenance": "ASSUMED",
        "basis"     : "Exponential recovery time constant after door close. Industry practice.",
    },
    "hum_ar1_phi": {
        "value"     : 0.85,
        "provenance": "ASSUMED",
        "basis"     : "Humidity AR(1) coefficient. Less persistent than temperature. Hohenheim not available.",
    },
    "hum_sigma_pct": {
        "value"     : 1.5,
        "provenance": "ASSUMED",
        "basis"     : "Humidity process noise standard deviation (%RH). Hohenheim not available.",
    },
    "hum_sensor_noise_pct": {
        "value"     : 0.5,
        "provenance": "ASSUMED",
        "basis"     : "Typical RH sensor noise. No specific datasheet available.",
    },
    "batch_initial_quality_min": {
        "value"     : 0.92,
        "provenance": "ASSUMED",
        "basis"     : "Minimum initial quality factor for batch variation. No source data available.",
    },
    "batch_initial_quality_max": {
        "value"     : 1.05,
        "provenance": "ASSUMED",
        "basis"     : "Maximum initial quality factor for batch variation. No source data available.",
    },
    "batch_rate_factor_min": {
        "value"     : 0.90,
        "provenance": "ASSUMED",
        "basis"     : "Minimum batch degradation rate modifier. No source data available.",
    },
    "batch_rate_factor_max": {
        "value"     : 1.10,
        "provenance": "ASSUMED",
        "basis"     : "Maximum batch degradation rate modifier. No source data available.",
    },
    "q10_assumed_fruits": {
        "value"     : 2.5,
        "provenance": "ASSUMED",
        "basis"     : "FAO postharvest guide: deterioration rate 2-3x per 10C increase. Midpoint 2.5 used for 8 fruits with missing Q10. NOT fruit-specific.",
    },
    "spoilage_risk_exponent": {
        "value"     : 0.6,
        "provenance": "ASSUMED",
        "basis"     : "Spoilage risk = min(1, fraction_consumed^0.6). Exponent 0.6 gives non-linear rise. Not calibrated from real data.",
    },
    "hohenheim_status": {
        "value"     : "NOT_PRESENT",
        "provenance": "CONFIRMED_ABSENT",
        "basis"     : "Hohenheim Cold Storage Room Dataset not found in workspace d:\\Ai_project. All env variability parameters are ASSUMED.",
    },
    "intellistore_status": {
        "value"     : "NOT_PRESENT",
        "provenance": "CONFIRMED_ABSENT",
        "basis"     : "IntelliStore Fruits.csv and IntelliStore Dataset.csv not found in workspace. No anchor check performed.",
    },
}

assump_rows = []
for k, v in ASSUMPTIONS.items():
    assump_rows.append({"assumption": k, "value": v["value"],
                        "provenance": v["provenance"], "basis": v["basis"]})
    print(f"  {k:<35} = {v['value']}  [{v['provenance']}]")

assump_df = pd.DataFrame(assump_rows)
assump_df.to_csv(os.path.join(BASE, "simulation_assumptions.csv"), index=False)
print("\n[saved] simulation_assumptions.csv")

# ===========================================================================
# SECTION 3: CORE SIMULATION FUNCTIONS
# ===========================================================================

def adjusted_shelf_life(t_c, l_ref, t_ref, q10):
    """
    L(T) = L_ref * Q10 ^ ((T_ref - T) / 10)
    Returns adjusted shelf life in days.
    Q10 > 1 means warmer temp => shorter life.
    """
    return l_ref * (q10 ** ((t_ref - t_c) / 10.0))


def simulate_batch(product, fp, batch_num, rng):
    """
    Simulate one cold-storage batch for a given fruit.
    Vectorised NumPy implementation for speed.
    Returns a DataFrame of hourly observations.
    All rows have source = "SIMULATED".
    """
    t_ref        = fp["t_ref"]
    l_ref        = fp["l_ref"]
    q10          = fp["q10"]
    q10_prov     = fp["q10_prov"]
    t_opt_min    = fp["t_opt_min"]
    t_opt_max    = fp["t_opt_max"]
    rh_min       = fp["rh_min"]
    rh_max       = fp["rh_max"]
    chill_thresh = fp["chill_thresh"]

    # Batch-specific variation (ASSUMED)
    iq_factor   = rng.uniform(0.92, 1.05)
    rate_factor = rng.uniform(0.90, 1.10)

    # Setpoint within optimum range
    t_range = t_opt_max - t_opt_min
    if t_range < 1.0:
        setpoint = rng.uniform(t_opt_min, t_opt_max)
    else:
        setpoint = rng.uniform(t_opt_min + 0.5, t_opt_max - 0.5)

    n_hours = int(l_ref * 24 * 1.5)
    n_hours = max(n_hours, 48)

    # --- Vectorised temperature AR(1) + door events ---
    # AR(1) base
    phi   = 0.92;  sigma = 0.3;  snoise = 0.1
    eps   = rng.normal(0, sigma, n_hours)
    T_base = np.zeros(n_hours)
    T_base[0] = setpoint
    for t in range(1, n_hours):          # AR(1) must be sequential
        T_base[t] = setpoint + phi * (T_base[t-1] - setpoint) + eps[t]

    # Door events (ASSUMED Poisson(1/day))
    n_days  = n_hours / 24.0
    n_doors = rng.poisson(1.0 * n_days)
    disturbance = np.zeros(n_hours)
    door_ev     = np.zeros(n_hours, dtype=np.int8)
    if n_doors > 0:
        door_starts = rng.integers(0, n_hours, size=n_doors)
        tau_min = 20.0
        for dh in door_starts:
            door_ev[dh] = 1
            rise  = rng.uniform(1.5, 3.5)
            dur_m = rng.uniform(15.0, 30.0)
            for h in range(dh, min(dh + int(dur_m/60*3*60)+1, n_hours)):
                elapsed_m = (h - dh) * 60.0   # hours -> minutes
                if elapsed_m < dur_m:
                    disturbance[h] += rise
                else:
                    d = rise * np.exp(-(elapsed_m - dur_m) / tau_min)
                    if d < 0.01:
                        break
                    disturbance[h] += d

    T_obs = T_base + disturbance + rng.normal(0, snoise, n_hours)

    # --- Vectorised humidity AR(1) ---
    rh_mid = (rh_min + rh_max) / 2.0
    phi_h  = 0.85;  sigma_h = 1.5;  snoise_h = 0.5
    eps_h  = rng.normal(0, sigma_h, n_hours)
    H_base = np.zeros(n_hours)
    H_base[0] = rh_mid
    for t in range(1, n_hours):
        H_base[t] = rh_mid + phi_h * (H_base[t-1] - rh_mid) + eps_h[t]
    H_obs = np.clip(H_base + rng.normal(0, snoise_h, n_hours),
                    rh_min - 2, rh_max + 2)

    # --- Vectorised degradation ---
    # L(T) = l_ref * q10^((t_ref - T) / 10)
    L_adj = np.maximum(l_ref * (q10 ** ((t_ref - T_obs) / 10.0)), 0.01)
    deltas = rate_factor / (L_adj * 24.0)

    # Cumulative sum with small initial deficit from quality factor
    init_deficit = (1.0 - iq_factor) * 0.05
    frac = np.minimum(init_deficit + np.cumsum(deltas), 1.5)

    # Derived targets (all vectorised)
    freshness_true      = np.clip(100.0 * (1.0 - frac), 0.0, 100.0)
    remaining_life_true = np.maximum(0.0, l_ref  * (1.0 - frac))
    spoiled_true        = (frac >= 1.0).astype(np.int8)
    spoilage_risk_true  = np.minimum(1.0, np.power(np.maximum(frac, 0.0), 0.6))

    # Chilling flag (vectorised)
    if chill_thresh is not None:
        chilling_flag = (T_obs < chill_thresh).astype(np.int8)
    else:
        chilling_flag = np.zeros(n_hours, dtype=np.int8)
    hours_in_chilling = np.cumsum(chilling_flag)

    # Cumulative degree-hours above T_ref (vectorised)
    cum_deg = np.cumsum(np.maximum(0.0, T_obs - t_ref))

    # Rolling features (vectorised via stride tricks / pandas)
    T_series        = pd.Series(T_obs)
    roll6_mean      = T_series.rolling(6, min_periods=1).mean().values
    roll6_std       = T_series.rolling(6, min_periods=2).std().fillna(0).values
    temp_max_sofar  = np.maximum.accumulate(T_obs)
    temp_min_sofar  = np.minimum.accumulate(T_obs)

    hours_arr = np.arange(n_hours)

    df = pd.DataFrame({
        "batch_id"               : f"{product}_{batch_num:04d}",
        "product"                : product,
        "storage_hour"           : hours_arr,
        "storage_day"            : (hours_arr / 24.0).round(4),
        "temp_c"                 : T_obs.round(3),
        "humidity_pct"           : H_obs.round(2),
        "temp_roll6_mean"        : roll6_mean.round(3),
        "temp_roll6_std"         : roll6_std.round(3),
        "temp_max_sofar"         : temp_max_sofar.round(3),
        "temp_min_sofar"         : temp_min_sofar.round(3),
        "cum_deg_hours_above_ref": cum_deg.round(3),
        "chilling_flag"          : chilling_flag,
        "hours_in_chilling"      : hours_in_chilling,
        "door_event"             : door_ev,
        "freshness_true"         : freshness_true.round(4),
        "remaining_life_true"    : remaining_life_true.round(4),
        "spoilage_risk_true"     : spoilage_risk_true.round(4),
        "spoiled_true"           : spoiled_true,
        "source"                 : "SIMULATED",
        "q10_provenance"         : q10_prov,
        "setpoint_c"             : round(setpoint, 3),
    })
    return df


# ===========================================================================
# SECTION 4: GENERATE ALL BATCHES
# ===========================================================================
print("\n" + "="*70)
print("SECTION 4 -- GENERATING SYNTHETIC BATCHES")
print("="*70)

all_batches = []
batch_registry = []

for product, fp in FRUIT_PARAMS.items():
    print(f"\n  Simulating {product} ({N_BATCHES_PER_FRUIT} batches)...")
    fruit_batches = []
    for b in range(N_BATCHES_PER_FRUIT):
        batch_df = simulate_batch(product, fp, b, RNG)
        fruit_batches.append(batch_df)
        batch_registry.append({
            "batch_id"    : f"{product}_{b:04d}",
            "product"     : product,
            "n_rows"      : len(batch_df),
            "t_ref"       : fp["t_ref"],
            "l_ref"       : fp["l_ref"],
            "q10"         : fp["q10"],
            "q10_prov"    : fp["q10_prov"],
            "chill_thresh": fp["chill_thresh"],
        })

    fruit_df = pd.concat(fruit_batches, ignore_index=True)
    all_batches.append(fruit_df)
    n_rows = len(fruit_df)
    n_batches = fruit_df["batch_id"].nunique()
    n_spoiled = (fruit_df["spoiled_true"] == 1).sum()
    print(f"    {n_batches} batches  {n_rows:,} rows  "
          f"spoiled rows: {n_spoiled:,} ({100*n_spoiled/n_rows:.1f}%)")

full_df = pd.concat(all_batches, ignore_index=True)
print(f"\nTotal dataset: {len(full_df):,} rows  "
      f"{full_df['batch_id'].nunique()} batches  "
      f"{full_df['product'].nunique()} fruits")

# ===========================================================================
# SECTION 5: SCIENTIFIC CONSISTENCY CHECKS
# ===========================================================================
print("\n" + "="*70)
print("SECTION 5 -- SCIENTIFIC CONSISTENCY CHECKS")
print("="*70)

issues = []

# Check 1: Unique batch IDs
n_unique_batches = full_df["batch_id"].nunique()
expected_batches = len(FRUIT_PARAMS) * N_BATCHES_PER_FRUIT
check1 = (n_unique_batches == expected_batches)
print(f"  [{'PASS' if check1 else 'FAIL'}] Unique batch IDs: {n_unique_batches} (expected {expected_batches})")
if not check1: issues.append("Batch ID uniqueness failed")

# Check 2: 200 batches per fruit
for product in FRUIT_PARAMS:
    n = full_df[full_df["product"]==product]["batch_id"].nunique()
    ok = (n >= N_BATCHES_PER_FRUIT)
    print(f"  [{'PASS' if ok else 'FAIL'}] {product}: {n} batches")
    if not ok: issues.append(f"{product}: fewer than {N_BATCHES_PER_FRUIT} batches")

# Check 3: All rows have source = SIMULATED
n_simulated = (full_df["source"] == "SIMULATED").sum()
check3 = (n_simulated == len(full_df))
print(f"  [{'PASS' if check3 else 'FAIL'}] All rows source=SIMULATED: {n_simulated}/{len(full_df)}")
if not check3: issues.append("Not all rows have source=SIMULATED")

# Check 4: No missing critical values
missing_critical = full_df[["temp_c","humidity_pct","freshness_true",
                              "remaining_life_true","spoiled_true"]].isnull().sum().sum()
check4 = (missing_critical == 0)
print(f"  [{'PASS' if check4 else 'FAIL'}] No missing critical values: {missing_critical}")
if not check4: issues.append(f"{missing_critical} missing critical values")

# Check 5: Temperature within physically possible range
# Temperatures should be within [setpoint-15, setpoint+15] for all fruits
temp_ok = (full_df["temp_c"] > -30) & (full_df["temp_c"] < 40)
check5 = temp_ok.all()
print(f"  [{'PASS' if check5 else 'FAIL'}] Temperature in (-30, 40)C: "
      f"{(~temp_ok).sum()} violations")
if not check5: issues.append("Impossible temperature values found")

# Check 6: Humidity in (0, 100)%
hum_ok = (full_df["humidity_pct"] > 0) & (full_df["humidity_pct"] < 100)
check6 = hum_ok.all()
print(f"  [{'PASS' if check6 else 'FAIL'}] Humidity in (0, 100)%: "
      f"{(~hum_ok).sum()} violations")
if not check6: issues.append("Impossible humidity values found")

# Check 7: Freshness in [0, 100]
fresh_ok = (full_df["freshness_true"] >= 0) & (full_df["freshness_true"] <= 100)
check7 = fresh_ok.all()
print(f"  [{'PASS' if check7 else 'FAIL'}] Freshness in [0,100]: "
      f"{(~fresh_ok).sum()} violations")
if not check7: issues.append("Freshness out of [0,100]")

# Check 8: Spoilage risk in [0, 1]
risk_ok = (full_df["spoilage_risk_true"] >= 0) & (full_df["spoilage_risk_true"] <= 1)
check8 = risk_ok.all()
print(f"  [{'PASS' if check8 else 'FAIL'}] Spoilage risk in [0,1]: "
      f"{(~risk_ok).sum()} violations")
if not check8: issues.append("Spoilage risk out of [0,1]")

# Check 9: Remaining life >= 0
life_ok = full_df["remaining_life_true"] >= 0
check9 = life_ok.all()
print(f"  [{'PASS' if check9 else 'FAIL'}] Remaining life >= 0: "
      f"{(~life_ok).sum()} violations")
if not check9: issues.append("Remaining life < 0 found")

# Check 10: Spoiled_true consistent with freshness
# spoiled=1 should have freshness=0
spoil_mask = full_df["spoiled_true"] == 1
fresh_at_spoil = full_df.loc[spoil_mask, "freshness_true"].max()
check10 = (fresh_at_spoil == 0.0)
print(f"  [{'PASS' if check10 else 'FAIL'}] Spoiled rows have freshness=0 (max={fresh_at_spoil:.4f})")
if not check10: issues.append("Inconsistent spoiled/freshness values")

# Check 11: Q10 values -- no fruit-specific invented values
for product, fp in FRUIT_PARAMS.items():
    if fp["q10_prov"] == "ASSUMED":
        assert fp["q10"] == 2.5, f"{product} assumed Q10 should be 2.5"
print(f"  [PASS] All ASSUMED Q10 values are exactly 2.5 (no invented fruit-specific values)")

# Check 12: No target leakage -- fraction_consumed not in columns
check12 = "fraction_consumed" not in full_df.columns
print(f"  [{'PASS' if check12 else 'FAIL'}] fraction_consumed not in dataset columns")
if not check12: issues.append("Target leakage: fraction_consumed in columns")

# Summary
if issues:
    print(f"\n  WARNINGS: {len(issues)} issue(s) found:")
    for iss in issues: print(f"    - {iss}")
else:
    print(f"\n  ALL CHECKS PASSED -- {12} checks OK")

# ===========================================================================
# SECTION 6: SAVE DATASET AND METADATA
# ===========================================================================
print("\n" + "="*70)
print("SECTION 6 -- SAVING OUTPUTS")
print("="*70)

# Save main dataset
dataset_path = os.path.join(BASE, "synthetic_cold_storage_dataset.csv")
full_df.to_csv(dataset_path, index=False)
print(f"[saved] synthetic_cold_storage_dataset.csv  "
      f"({os.path.getsize(dataset_path)/1e6:.1f} MB)")

# Save batch registry
pd.DataFrame(batch_registry).to_csv(
    os.path.join(BASE, "batch_registry.csv"), index=False)
print("[saved] batch_registry.csv")

# Simulation parameters JSON
sim_params = {
    "generated_at"         : datetime.datetime.now().isoformat(),
    "random_seed"          : RANDOM_SEED,
    "n_batches_per_fruit"  : N_BATCHES_PER_FRUIT,
    "total_batches"        : int(full_df["batch_id"].nunique()),
    "total_rows"           : int(len(full_df)),
    "fruits"               : list(FRUIT_PARAMS.keys()),
    "t_ref_method"         : "midpoint of documented optimum temperature range (PUBLISHED)",
    "l_ref_method"         : "midpoint of documented storage life range (PUBLISHED)",
    "q10_assumed_value"    : 2.5,
    "q10_assumed_basis"    : "FAO postharvest guide 2-3x per 10C; midpoint 2.5 (ASSUMED, not fruit-specific)",
    "fruits_with_published_q10" : ["Banana", "Apple", "Mango"],
    "fruits_with_assumed_q10"   : [
        "Tomato","Orange","Grapes","Lemon","Papaya","Plum","Litchi","Jackfruit"],
    "hohenheim_used"       : False,
    "hohenheim_status"     : "NOT PRESENT in workspace",
    "intellistore_used"    : False,
    "intellistore_status"  : "NOT PRESENT in workspace",
    "anchor_check"         : "NOT PERFORMED -- IntelliStore absent",
    "degradation_equation" : "fraction_consumed += rate_factor / (L_adj * 24); L_adj = L_ref * Q10^((T_ref-T)/10)",
    "freshness_equation"   : "freshness_true = 100 * max(0, 1 - fraction_consumed)",
    "remaining_life_eq"    : "remaining_life_true = max(0, L_ref * (1 - fraction_consumed))",
    "spoilage_risk_eq"     : "spoilage_risk_true = min(1, fraction_consumed^0.6)  [exponent ASSUMED]",
    "chilling_handling"    : "flag-only; no quantitative chilling damage equation (no source data available)",
    "humidity_in_degradation": False,
    "humidity_note"        : "Humidity retained as ML feature only; no defensible quantitative humidity->shelf-life model found",
    "fruit_params"         : {
        p: {"t_ref": fp["t_ref"], "l_ref": fp["l_ref"],
            "q10": fp["q10"], "q10_prov": fp["q10_prov"],
            "chill_thresh": fp["chill_thresh"]}
        for p, fp in FRUIT_PARAMS.items()
    },
}
with open(os.path.join(BASE, "simulation_parameters.json"), "w") as f:
    json.dump(sim_params, f, indent=2)
print("[saved] simulation_parameters.json")

# Per-fruit statistics
stats_rows = []
for product in FRUIT_PARAMS:
    sub = full_df[full_df["product"] == product]
    stats_rows.append({
        "product"           : product,
        "n_batches"         : sub["batch_id"].nunique(),
        "n_rows"            : len(sub),
        "temp_mean"         : round(sub["temp_c"].mean(), 3),
        "temp_std"          : round(sub["temp_c"].std(), 3),
        "temp_min"          : round(sub["temp_c"].min(), 3),
        "temp_max"          : round(sub["temp_c"].max(), 3),
        "hum_mean"          : round(sub["humidity_pct"].mean(), 2),
        "freshness_mean"    : round(sub["freshness_true"].mean(), 2),
        "pct_spoiled_rows"  : round(100*(sub["spoiled_true"]==1).mean(), 2),
        "remaining_life_mean": round(sub["remaining_life_true"].mean(), 3),
        "q10_used"          : FRUIT_PARAMS[product]["q10"],
        "q10_provenance"    : FRUIT_PARAMS[product]["q10_prov"],
    })

stats_df = pd.DataFrame(stats_rows)
print("\nPer-fruit dataset statistics:")
print(stats_df[["product","n_batches","n_rows","temp_mean","freshness_mean",
                 "pct_spoiled_rows","q10_used","q10_provenance"]].to_string(index=False))
stats_df.to_csv(os.path.join(BASE, "dataset_statistics.csv"), index=False)
print("\n[saved] dataset_statistics.csv")

# ===========================================================================
# SECTION 7: DIAGNOSTIC PLOTS
# ===========================================================================
print("\n" + "="*70)
print("SECTION 7 -- DIAGNOSTIC PLOTS")
print("="*70)

# Plot 1: Temperature history examples (2 fruits x 2 batches each)
fig, axes = plt.subplots(4, 1, figsize=(14, 10), sharex=False)
example_fruits = ["Banana", "Apple", "Mango", "Tomato"]
for idx, product in enumerate(example_fruits):
    ax = axes[idx]
    sub = full_df[full_df["product"] == product]
    batch0 = sub[sub["batch_id"] == f"{product}_0000"]
    batch1 = sub[sub["batch_id"] == f"{product}_0001"]
    ax.plot(batch0["storage_hour"], batch0["temp_c"],
            color="#2196F3", lw=0.8, label=f"Batch 0")
    ax.plot(batch1["storage_hour"], batch1["temp_c"],
            color="#FF9800", lw=0.8, label=f"Batch 1")
    fp = FRUIT_PARAMS[product]
    ax.axhline(fp["t_ref"], color="green", lw=1.0, linestyle="--",
               label=f"T_ref={fp['t_ref']:.1f}C")
    if fp["chill_thresh"] is not None:
        ax.axhline(fp["chill_thresh"], color="red", lw=1.0, linestyle=":",
                   label=f"Chill thresh={fp['chill_thresh']:.0f}C")
    ax.set_ylabel(f"{product}\nTemp (C)", fontsize=8)
    ax.legend(fontsize=7, loc="upper right")
    ax.set_xlabel("Storage Hour")
plt.suptitle("Temperature History Examples (AR(1) + door events)\n"
             "ASSUMED parameters: phi=0.92, sigma=0.3C, door events Poisson(1/day)",
             fontsize=10)
plt.tight_layout()
plt.savefig(os.path.join(BASE, "temperature_history_examples.png"), dpi=150)
plt.close()
print("[saved] temperature_history_examples.png")

# Plot 2: Freshness decay examples (4 fruits)
fig, axes = plt.subplots(2, 2, figsize=(13, 9))
axes = axes.flatten()
for idx, product in enumerate(["Banana","Apple","Mango","Tomato"]):
    ax = axes[idx]
    sub = full_df[full_df["product"] == product]
    # Sample 5 batches
    sample_batches = sub["batch_id"].unique()[:5]
    for bid in sample_batches:
        bdf = sub[sub["batch_id"] == bid]
        ax.plot(bdf["storage_day"], bdf["freshness_true"], lw=1.0, alpha=0.7)
    ax.axhline(0, color="red", lw=0.8, linestyle="--")
    ax.set_xlabel("Storage Day")
    ax.set_ylabel("Simulated Freshness Index")
    ax.set_title(f"{product}  (L_ref={FRUIT_PARAMS[product]['l_ref']:.0f}d, "
                 f"Q10={FRUIT_PARAMS[product]['q10']:.2f})")
    ax.set_ylim(-5, 105)
plt.suptitle("Freshness Decay Examples (5 batches per fruit)\n"
             "SIMULATION-DERIVED FRESHNESS INDEX -- not a laboratory measurement",
             fontsize=10)
plt.tight_layout()
plt.savefig(os.path.join(BASE, "freshness_decay_examples.png"), dpi=150)
plt.close()
print("[saved] freshness_decay_examples.png")

# Plot 3: Spoilage risk examples (4 fruits)
fig, axes = plt.subplots(2, 2, figsize=(13, 9))
axes = axes.flatten()
for idx, product in enumerate(["Orange","Grapes","Lemon","Papaya"]):
    ax = axes[idx]
    sub = full_df[full_df["product"] == product]
    sample_batches = sub["batch_id"].unique()[:5]
    for bid in sample_batches:
        bdf = sub[sub["batch_id"] == bid]
        ax.plot(bdf["storage_day"], bdf["spoilage_risk_true"], lw=1.0, alpha=0.7)
    ax.axhline(1.0, color="red", lw=0.8, linestyle="--", label="Spoiled")
    ax.axhline(0.5, color="orange", lw=0.8, linestyle=":", label="Risk=0.5")
    ax.set_xlabel("Storage Day")
    ax.set_ylabel("Simulated Spoilage Risk")
    ax.set_title(f"{product}  (Q10={FRUIT_PARAMS[product]['q10']:.2f} ASSUMED)")
    ax.set_ylim(-0.05, 1.1)
    ax.legend(fontsize=7)
plt.suptitle("Spoilage Risk Examples (5 batches per fruit)\n"
             "SIMULATED SPOILAGE RISK -- risk = min(1, consumed^0.6) ASSUMED exponent",
             fontsize=10)
plt.tight_layout()
plt.savefig(os.path.join(BASE, "spoilage_risk_examples.png"), dpi=150)
plt.close()
print("[saved] spoilage_risk_examples.png")

# Plot 4: Shelf-life comparison across fruits
fig, ax = plt.subplots(figsize=(12, 6))
products_sorted = sorted(FRUIT_PARAMS.keys(),
                          key=lambda p: FRUIT_PARAMS[p]["l_ref"])
x     = range(len(products_sorted))
l_refs = [FRUIT_PARAMS[p]["l_ref"] for p in products_sorted]
sl_min = [FRUIT_PARAMS[p]["sl_min"] for p in products_sorted]
sl_max = [FRUIT_PARAMS[p]["sl_max"] for p in products_sorted]
colors_bar = ["#2196F3" if FRUIT_PARAMS[p]["q10_prov"] != "ASSUMED"
               else "#FF9800" for p in products_sorted]
bars = ax.bar(x, l_refs, color=colors_bar, alpha=0.8)
for i, (p, lo, hi) in enumerate(zip(products_sorted, sl_min, sl_max)):
    ax.plot([i, i], [lo, hi], color="black", lw=2, zorder=5)
ax.set_xticks(list(x))
ax.set_xticklabels(products_sorted, rotation=30, ha="right")
ax.set_ylabel("Reference Storage Life (days)")
ax.set_title("Fruit Reference Storage Life (L_ref = midpoint of USDA/UC Davis range)\n"
             "Blue = published/derived Q10  |  Orange = ASSUMED Q10=2.5")
from matplotlib.patches import Patch
blue_p = Patch(color="#2196F3", label="Published/Derived Q10")
orng_p = Patch(color="#FF9800", label="ASSUMED Q10=2.5")
ax.legend(handles=[blue_p, orng_p])
plt.tight_layout()
plt.savefig(os.path.join(BASE, "fruit_shelf_life_comparison.png"), dpi=150)
plt.close()
print("[saved] fruit_shelf_life_comparison.png")

# ===========================================================================
# SECTION 8: INTERNAL CONSISTENCY CHECKS
# ===========================================================================
print("\n" + "="*70)
print("SECTION 8 -- INTERNAL CONSISTENCY CHECKS (plausibility, not external validation)")
print("="*70)

print("\n  Check A: Shelf life at T_ref should equal L_ref (±5%)")
for product, fp in FRUIT_PARAMS.items():
    l_at_tref = adjusted_shelf_life(fp["t_ref"], fp["l_ref"], fp["t_ref"], fp["q10"])
    err_pct = abs(l_at_tref - fp["l_ref"]) / fp["l_ref"] * 100
    status = "PASS" if err_pct < 0.01 else "FAIL"
    print(f"  [{status}] {product}: L(T_ref)={l_at_tref:.2f}d vs L_ref={fp['l_ref']:.2f}d "
          f"(error={err_pct:.4f}%)")

print("\n  Check B: Shelf life at T_ref+10C should be ~L_ref/Q10")
for product, fp in FRUIT_PARAMS.items():
    t_warm = fp["t_ref"] + 10
    l_warm = adjusted_shelf_life(t_warm, fp["l_ref"], fp["t_ref"], fp["q10"])
    expected = fp["l_ref"] / fp["q10"]
    err_pct = abs(l_warm - expected) / expected * 100
    status = "PASS" if err_pct < 0.01 else "FAIL"
    print(f"  [{status}] {product}: L(T_ref+10)={l_warm:.3f}d  "
          f"expected={expected:.3f}d  (error={err_pct:.4f}%)")

print("\n  NOTE: These are mathematical self-consistency checks.")
print("  They are NOT external validation against real measurements.")
print("  IntelliStore anchor check NOT performed (dataset absent).")

# ===========================================================================
# SECTION 9: FINAL SUMMARY
# ===========================================================================
print("\n" + "="*70)
print("SECTION 9 -- SIMULATOR SUMMARY")
print("="*70)
print(f"Total rows generated      : {len(full_df):,}")
print(f"Total batches             : {full_df['batch_id'].nunique():,}")
print(f"Fruits                    : {full_df['product'].nunique()}")
print(f"Rows per fruit (avg)      : {len(full_df)//full_df['product'].nunique():,}")
print(f"Consistency checks passed : {'ALL' if not issues else str(len(issues)) + ' FAILED'}")
print(f"Q10 fruits (published)    : Banana, Apple, Mango")
print(f"Q10 fruits (ASSUMED=2.5)  : Tomato, Orange, Grapes, Lemon, Papaya, Plum, Litchi, Jackfruit")
print(f"Hohenheim used            : NO (dataset absent)")
print(f"IntelliStore used         : NO (dataset absent)")
print(f"Anchor check              : NOT PERFORMED")
print("\nSIMULATOR STEP COMPLETE. Ready for ML step (step4_ml.py).")
