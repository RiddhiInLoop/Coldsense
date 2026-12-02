# ColdSense Step 4 — Simulation Architecture Design Document

**Date:** Before any simulator code is written  
**Purpose:** Fully specify every design decision, evidence category, and assumption
before implementation. This document is the authoritative record of what was
decided and why.

---

## 1. DATA AVAILABILITY CONFIRMED BY INSPECTION

| Dataset | Present? | How Used |
|---|---|---|
| fruit_params.csv | YES | Primary parameter source |
| q10_derivations.csv | YES | Q10 audit trail |
| missing_parameters.csv | YES | Documents what is absent |
| source_conflicts.csv | YES | Orange, Lemon temperature conflicts |
| Bath banana sensor ZIPs | YES | Steps 1-2 only; NOT used in Step 4 simulator |
| IntelliStore Fruits.csv | **NO** | Cannot be used — not present |
| IntelliStore Dataset.csv | **NO** | Cannot be used — not present |
| Hohenheim Cold Storage | **NO** | Cannot be used — not present |

---

## 2. EVIDENCE CATEGORIES (per step 4 instructions)

**A. REAL MEASURED DATA**  
None available for Step 4 cold-storage simulation (Bath dataset is banana ripeness only).

**B. PUBLISHED / SCIENTIFICALLY SOURCED PARAMETERS**  
- Storage temperatures (UC Davis / USDA ARS — fruit_params.csv)  
- RH ranges (UC Davis / USDA ARS — fruit_params.csv)  
- Storage life ranges (UC Davis / USDA ARS — fruit_params.csv)  
- Chilling thresholds where documented (fruit_params.csv)  
- Q10 for Banana, Apple, Mango (q10_derivations.csv)  
- Published cold-room ±0.5°C setpoint stability (standard refrigeration engineering)

**C. DERIVED PARAMETERS**  
- Q10 for Banana (2.23 from Pearson 1959 — directly reported)  
- Q10 for Apple (2.334 — derived from UC Davis respiration table)  
- Q10 for Mango (5.049 — derived from UC Davis respiration table)

**D. EXPLICIT SIMULATION ASSUMPTIONS** (labelled ASSUMED throughout)  
- Q10 for 8 fruits with missing values: use conservative published range 2.0–3.0,
  midpoint 2.5, labelled ASSUMED. Basis: FAO postharvest manual states
  "rate of deterioration increases 2–3-fold per 10°C" (fao.org/4/y5431e/y5431e04.htm).
  This is NOT fruit-specific and is explicitly documented as assumed.
- Cold-room setpoint stability: ±0.5°C around setpoint (standard refrigeration).
  AR(1) autocorrelation coefficient φ=0.92 (ASSUMED — typical cold-room behavior
  from engineering literature; Hohenheim not available).
- Door-opening disturbance: +2–4°C for 15–30 minutes, 0–3 events/day (ASSUMED).
- Sensor noise: ±0.1°C Gaussian (ASSUMED — typical IoT sensor specification).
- Humidity autocorrelation: AR(1) φ=0.85, noise σ=1.5% RH (ASSUMED).
- Initial quality variation between batches: ±5% of L_ref (ASSUMED).
- Batch degradation rate variation: ±10% multiplicative factor (ASSUMED).

**E. SYNTHETIC OBSERVATIONS**  
All rows in synthetic_cold_storage_dataset.csv. Column source = "SIMULATED".

---

## 3. FRUIT-SPECIFIC PARAMETER TABLE FOR SIMULATOR

| Fruit | T_ref(°C) | L_ref(days) | Q10 | Q10_status | Chill_thresh(°C) |
|---|---|---|---|---|---|
| Banana | 13.5 | 17.5 | 2.23 | PUBLISHED | 13.0 |
| Apple | 1.5 | 90 | 2.334 | DERIVED | None (cultivar-dep) |
| Mango | 11.5 | 21 | 5.049 | DERIVED | 10.0 |
| Tomato | 8.5 | 8 | 2.5 | **ASSUMED** | 10.0 |
| Orange | 6.0 | 52 | 2.5 | **ASSUMED** | None (cultivar-dep) |
| Grapes | -0.25 | 56 | 2.5 | **ASSUMED** | None (N/A) |
| Lemon | 10.5 | 90 | 2.5 | **ASSUMED** | 7.0 |
| Papaya | 10.0 | 14 | 2.5 | **ASSUMED** | 12.0 |
| Plum | -0.5 | 28 | 2.5 | **ASSUMED** | None (N/A) |
| Litchi | 3.25 | 17.5 | 2.5 | **ASSUMED** | None (not found) |
| Jackfruit | 13.0 | 21 | 2.5 | **ASSUMED** | None (not found) |

### T_ref definition:
Midpoint of documented optimum temperature range from fruit_params.csv.
Example: Banana t_opt = [13, 14] → T_ref = 13.5°C.
Rationale: T_ref is the temperature at which L_ref applies. Using the midpoint
of the documented optimum range is the most conservative defensible choice.

### L_ref definition:
Midpoint of documented storage life range from fruit_params.csv.
Example: Banana storage_life = [7, 28] days → L_ref = (7+28)/2 = 17.5 days.
Rationale: The midpoint avoids overstating or understating expected shelf life.
The range represents cultivar and handling variation; midpoint is the central
reference for the simulation.

### Assumed Q10 = 2.5:
Source: FAO Postharvest Management Guide (fao.org/4/y5431e/y5431e04.htm):
"Most perishable horticultural commodities have optimal shelf-life at ~0°C.
Rate of deterioration increases 2-3-fold for every 10°C increase in temperature."
Midpoint of 2–3 = 2.5.
**This is an explicit assumption. It is NOT fruit-specific. It is NOT from
respiration measurements. It is documented as ASSUMED throughout.**

---

## 4. TEMPERATURE SIMULATION DESIGN

### 4.1 Setpoint
Each batch is assigned a cold-room setpoint drawn from:
  setpoint ~ Uniform(T_opt_min + 0.5, T_opt_max - 0.5)
This keeps setpoints strictly within the documented optimum range.

### 4.2 AR(1) Base Process (ASSUMED)
At each hourly step:
  ε_t ~ N(0, σ_cold)  where σ_cold = 0.3°C (ASSUMED)
  T_base_t = setpoint + φ*(T_base_{t-1} - setpoint) + ε_t
  φ = 0.92 (ASSUMED — typical refrigeration AR(1) coefficient)

### 4.3 Sensor noise (ASSUMED)
  T_obs_t = T_base_t + N(0, 0.1)

### 4.4 Door-opening events (ASSUMED)
  n_events ~ Poisson(λ=1.0) per day
  Each event: +Uniform(1.5, 3.5)°C for duration Uniform(15, 30) minutes
  Recovery: exponential decay τ = 20 minutes (ASSUMED)

### 4.5 Batch length
  Duration = min(L_ref * 1.5, max_hours)
  Hourly resolution throughout.

### 4.6 Hohenheim note
Hohenheim dataset NOT present. All variability parameters are ASSUMED from
published refrigeration engineering knowledge. Label: source = "ASSUMED".

---

## 5. HUMIDITY SIMULATION DESIGN (ASSUMED)

  H_base_t = rh_midpoint + φ_h*(H_base_{t-1} - rh_midpoint) + ε_h
  φ_h = 0.85, σ_h = 1.5% RH (ASSUMED)
  H_obs_t = clip(H_base_t + N(0, 0.5), rh_min - 2, rh_max + 2)

Humidity is retained as an ML feature. It is NOT used in the degradation equation
because no scientifically defensible quantitative humidity→shelf-life model was
found in the available literature.

---

## 6. DEGRADATION MODEL

### 6.1 Temperature-adjusted shelf life
  L(T) = L_ref × Q10^((T_ref - T) / 10)

  Where:
  - L_ref = midpoint of documented storage life range (days)
  - T_ref = midpoint of documented optimum temperature range (°C)
  - T = current observed temperature (°C)
  - Q10 = fruit-specific (published/derived) or 2.5 (ASSUMED)

### 6.2 Chilling handling
  IF T < chilling_threshold AND chilling_threshold is documented:
    chilling_flag = 1
    The degradation rate is NOT further modified numerically
    (no quantitative chilling damage equation exists in available sources).
    The flag is available as an ML feature.
  IF chilling_threshold is None/cultivar-dependent/N/A:
    chilling_flag = 0 (no flag applied)
    Document this explicitly.

### 6.3 Cumulative degradation (hourly)
  fraction_consumed += 1 / (L(T) * 24)   [1 hour / L(T) in hours]

### 6.4 Freshness Index
  freshness_true = 100 * max(0, 1 - fraction_consumed)
  Range: [0, 100]. SIMULATION-DERIVED FRESHNESS INDEX.
  NOT a laboratory-measured freshness percentage.

### 6.5 Remaining shelf life
  remaining_life_true = max(0, L_ref * (1 - fraction_consumed))  [days]
  Cannot go negative.

### 6.6 Spoilage
  spoiled_true = 1 if fraction_consumed >= 1.0 else 0

### 6.7 Spoilage risk (continuous, 0–1)
  spoilage_risk_true = min(1.0, fraction_consumed^0.6)
  Rationale: non-linear sigmoid-like shape; rises faster than linear as
  degradation approaches 1.0 but does not immediately reach 1.0 at 50%
  consumed. Exponent 0.6 is an explicit ASSUMPTION — not calibrated from
  real data. Document clearly as SIMULATED SPOILAGE RISK.

---

## 7. BATCH VARIATION (ASSUMED)

Each batch receives:
  - initial_quality_factor ~ Uniform(0.92, 1.05): slight initial quality variation
  - rate_factor ~ Uniform(0.90, 1.10): batch-specific degradation rate modifier
  - setpoint ~ Uniform(T_opt_min + 0.5, T_opt_max - 0.5): cold-room setpoint

The degradation equation becomes:
  fraction_consumed += rate_factor / (L(T) * 24) * initial_quality_factor

Both factors are ASSUMED — no source data on between-batch variation was available.

---

## 8. FEATURE ENGINEERING (TARGET LEAKAGE AUDIT)

### Available at prediction time (SAFE to use):
- product (categorical)
- storage_hour (integer)
- storage_day (float)
- temp_c (current observed temperature)
- humidity_pct (current observed humidity)
- temp_rolling_mean_6h (6-hour rolling mean of temp — causal, uses past only)
- temp_rolling_std_6h (6-hour rolling std of temp)
- temp_max_so_far (max temp seen up to current hour)
- temp_min_so_far (min temp seen up to current hour)
- cumulative_degree_hours (sum of (temp - T_ref) over all past hours)
- chilling_flag (0/1 — based on past/current temp, not future)
- hours_above_chill_threshold (count of past hours in chilling zone)
- batch_id (used for grouping only — NOT a feature for the model)

### FORBIDDEN (leakage):
- freshness_true → TARGET for task B
- remaining_life_true → TARGET for task A
- spoilage_risk_true → TARGET / derived from fraction_consumed
- spoiled_true → TARGET for task C
- fraction_consumed → DIRECTLY encodes all targets; FORBIDDEN
- future temperatures → not available at prediction time
- L(T) at any timestep → encodes target directly

### Leakage audit: PASS — none of the above appear as features.

---

## 9. TRAIN/TEST SPLIT

- Batch-level 80/20 split (random seed 42)
- ALL rows from a batch stay in the same split
- Training batches: 80% of batch IDs per fruit
- Test batches: 20% of batch IDs per fruit
- No individual-row random splitting

---

## 10. ML TASKS AND ALGORITHMS

### Task A: Remaining shelf-life regression
Target: remaining_life_true (days)
Models: RandomForestRegressor, HistGradientBoostingRegressor, Ridge regression
Metrics: MAE, RMSE, R²

### Task B: Freshness regression
Target: freshness_true (0-100)
Models: RandomForestRegressor, HistGradientBoostingRegressor, Ridge regression
Metrics: MAE, RMSE, R²

### Task C: Spoilage classification
Target: spoiled_true (0/1)
Models: RandomForestClassifier, HistGradientBoostingClassifier, LogisticRegression
Metrics: Accuracy, Precision, Recall, F1, ROC-AUC
Class balance: Will be inspected; discuss if imbalanced

---

## 11. ANCHOR CHECK STATUS

**IntelliStore dataset: NOT PRESENT in workspace.**

Therefore: The IntelliStore anchor check described in the Step 4 instructions
CANNOT be performed. This will be clearly documented in step4_report.txt.

What will be done instead:
- A within-simulation plausibility check: verify that simulated shelf lives
  at T_ref match L_ref within ±5% (mathematical consistency check).
- A cross-temperature check: verify that simulated shelf life at T_ref + 10°C
  is approximately L_ref / Q10 (Q10 consistency check).
- These are internal consistency checks, NOT external validation.

---

## 12. SCIENTIFIC DISCLOSURE STATEMENTS (to be included in report)

1. "The non-banana cold-storage dataset used in this stage is an
   evidence-constrained synthetic simulation constructed from documented fruit
   storage parameters, available environmental observations, and explicitly
   stated assumptions. It is intended for proof-of-concept model development
   and system integration, not as a substitute for experimental measurements.
   Performance reported on this synthetic dataset represents performance against
   the simulation-generated targets and does not constitute real-world validation."

2. "The banana ripeness model was independently trained and evaluated using the
   real University of Bath sensor dataset. Its real-data performance should not
   be conflated with the synthetic cold-storage models developed in this step."

3. "Q10 values for 8 of 11 fruits (Tomato, Orange, Grapes, Lemon, Papaya, Plum,
   Litchi, Jackfruit) are ASSUMED from the published FAO range of 2–3 fold per
   10°C (midpoint 2.5). These are NOT fruit-specific respiration measurements.
   The simulation results for these fruits carry additional uncertainty."

4. "The IntelliStore and Hohenheim datasets were not available in this workspace.
   No IntelliStore anchor check was performed. No Hohenheim-derived environmental
   variability parameters were used. All cold-room environmental behavior
   parameters are ASSUMED from published refrigeration engineering literature."
