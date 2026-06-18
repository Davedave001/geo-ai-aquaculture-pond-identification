# GeoAI Aquaculture Pond Identification — Implementation Plan

**Challenge window:** Jun 8 – Aug 17, 2026 (~70 days)  
**Submission cap:** 10/day, 300 total  
**Score:** 60% F1 + 40% ROC-AUC (weighted average)  
**Required output:** `TargetF1` (binary, threshold=0.5) and `TargetRAUC` (raw probability)

---

## Data Overview

| File | Rows | Key columns |
|------|------|-------------|
| Train.csv | 953 | ID, lon, lat, label, 168 features |
| Test.csv  | 858 | ID, lon, lat, 168 features |
| SampleSubmission.csv | 858 | ID, TargetF1, TargetRAUC |

**Features:** 14 bands × 12 monthly composites = 168 raw features per location  
- **SAR (Sentinel-1):** VH, VV per month  
- **Optical (Sentinel-2):** blue, green, nir, nira, re1, re2, re3, red, swir1, swir2 per month  
- **lon/lat:** DO NOT use as model features (challenge rules)  
- **Target:** 1 = aquaculture pond, 0 = other land cover

**Key challenge:** Model trained on one time period, tested on another — temporal generalization is critical.

---

## Submission Budget

| Phase | Days | Submissions/Day | Total |
|-------|------|-----------------|-------|
| Phase 1: Baseline | Days 1–5 | 3 | ~15 |
| Phase 2: Feature Engineering | Days 6–15 | 5 | ~50 |
| Phase 3: Model Tuning | Days 16–35 | 6 | ~120 |
| Phase 4: Ensemble & Push | Days 36–55 | 5 | ~100 |
| Phase 5: Final Reserve | Days 56–70 | 2 | ~15 |
| **Total** | | | **~300** |

---

## Phase 1: Baseline (Days 1–5, ~15 subs)

### 1.1 Exploratory Data Analysis

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler

train = pd.read_csv("Train.csv")
test  = pd.read_csv("Test.csv")

# Class balance
print(train["label"].value_counts())
print(train["label"].mean())  # expected to be heavily imbalanced

# Missing values
print(train.isnull().sum().sum())

# Feature distributions by class
feat_cols = [c for c in train.columns if c not in ["ID","lon","lat","label"]]
print(train[feat_cols].describe())
```

**Things to check:**
- Class imbalance ratio (expect ~10–20% ponds)
- Any null/NaN values in features
- Distribution differences between pond vs non-pond for key bands
- VH/VV backscatter levels for ponds (expect lower values — calm water = specular reflection)
- Optical reflectance patterns for water vs vegetation

### 1.2 Baseline Models

Three quick baselines without any feature engineering, using raw 168 features:

**Submission B1 — Logistic Regression:**
```python
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import f1_score, roc_auc_score

X = train[feat_cols].values
y = train["label"].values

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# CV to gauge performance
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
model = LogisticRegression(class_weight="balanced", max_iter=1000, C=1.0, random_state=42)
proba_cv = cross_val_predict(model, X_scaled, y, cv=skf, method="predict_proba")[:,1]
print("F1:", f1_score(y, (proba_cv >= 0.5).astype(int)))
print("AUC:", roc_auc_score(y, proba_cv))

# Fit on full train, predict test
model.fit(X_scaled, y)
X_test_scaled = scaler.transform(test[feat_cols].values)
proba_test = model.predict_proba(X_test_scaled)[:,1]
```

**Submission B2 — Random Forest:**
```python
from sklearn.ensemble import RandomForestClassifier

model = RandomForestClassifier(
    n_estimators=500, class_weight="balanced",
    max_depth=None, min_samples_leaf=2, random_state=42, n_jobs=-1
)
```

**Submission B3 — XGBoost:**
```python
import xgboost as xgb

neg, pos = (y==0).sum(), (y==1).sum()
model = xgb.XGBClassifier(
    n_estimators=500, learning_rate=0.05, max_depth=6,
    scale_pos_weight=neg/pos, use_label_encoder=False,
    eval_metric="logloss", random_state=42, n_jobs=-1
)
```

### 1.3 Submission Format

```python
def make_submission(test_df, proba, filename):
    sub = pd.DataFrame({
        "ID": test_df["ID"],
        "TargetF1": (proba >= 0.5).astype(int),
        "TargetRAUC": proba.round(6)
    })
    sub.to_csv(filename, index=False)
    return sub

make_submission(test, proba_test, "submissions/sub_B3_xgb_baseline.csv")
```

---

## Phase 2: Feature Engineering (Days 6–15, ~50 subs)

This is the highest-leverage phase. Physical indices derived from spectral bands are more temporally stable than raw reflectance values.

### 2.1 Spectral Indices Per Month

Compute for each of 12 months (suffix `_01` through `_12`):

```python
def add_spectral_indices(df, months=range(1, 13)):
    df = df.copy()
    for m in months:
        sfx = f"_{m:02d}"
        
        # Raw band aliases
        nir   = df[f"nir{sfx}"].clip(lower=1)
        red   = df[f"red{sfx}"].clip(lower=1)
        green = df[f"green{sfx}"].clip(lower=1)
        blue  = df[f"blue{sfx}"].clip(lower=1)
        swir1 = df[f"swir1{sfx}"].clip(lower=1)
        swir2 = df[f"swir2{sfx}"].clip(lower=1)
        nira  = df[f"nira{sfx}"].clip(lower=1)
        re1   = df[f"re1{sfx}"].clip(lower=1)
        vh    = df[f"VH{sfx}"]
        vv    = df[f"VV{sfx}"]

        # --- Water indices (HIGH = water) ---
        # NDWI McFeeters: water appears positive, vegetation negative
        df[f"NDWI{sfx}"]  = (green - nir)  / (green + nir)
        # MNDWI: better than NDWI for built-up areas
        df[f"MNDWI{sfx}"] = (green - swir1) / (green + swir1)
        # AWEI-nsh: automated water extraction (no shadow)
        df[f"AWEI{sfx}"]  = 4*(green - swir1) - (0.25*nir + 2.75*swir2)
        # NDPI: pond index
        df[f"NDPI{sfx}"]  = (nir - green) / (nir + green)

        # --- Vegetation indices (LOW = water/non-vegetated) ---
        df[f"NDVI{sfx}"]  = (nir - red)   / (nir + red)
        df[f"EVI{sfx}"]   = 2.5 * (nir - red) / (nir + 6*red - 7.5*blue + 1)
        # Red-edge NDVI
        df[f"RENDVI{sfx}"] = (nira - re1) / (nira + re1)

        # --- SAR features (LOW VH, LOW VV = calm water) ---
        # VH-VV difference: ponds often have low cross-pol
        df[f"VH_VV_diff{sfx}"] = vh - vv
        # Cross-pol ratio (RVI-like): 4VH/(VH+VV)
        vh_lin = 10 ** (vh / 10)
        vv_lin = 10 ** (vv / 10)
        df[f"RVI{sfx}"] = 4 * vh_lin / (vh_lin + vv_lin + 1e-9)
        # SAR NDWI analog: (VV-VH)/(VV+VH) in linear
        df[f"SAR_NDI{sfx}"] = (vv_lin - vh_lin) / (vv_lin + vh_lin + 1e-9)

        # --- Brightness / turbidity ---
        df[f"brightness{sfx}"] = (blue + green + red + nir) / 4
        df[f"blue_ratio{sfx}"] = blue / (blue + green + red + 1e-9)

    return df
```

### 2.2 Temporal Statistics (Core Strategy for Generalization)

Aquaculture ponds are **permanent water features** — they show low temporal variance across all months. Cropland and vegetation cycle through seasons. This is the key discriminating signal that generalizes across time periods.

```python
def add_temporal_stats(df):
    df = df.copy()
    base_bands = ["VH","VV","blue","green","nir","nira","re1","re2","re3",
                  "red","swir1","swir2","NDWI","MNDWI","NDVI","AWEI",
                  "RVI","SAR_NDI","EVI","RENDVI","NDPI","brightness"]

    for band in base_bands:
        monthly_cols = [f"{band}_{m:02d}" for m in range(1, 13)
                        if f"{band}_{m:02d}" in df.columns]
        if len(monthly_cols) < 2:
            continue
        arr = df[monthly_cols].values
        df[f"{band}_mean"] = arr.mean(axis=1)
        df[f"{band}_std"]  = arr.std(axis=1)     # LOW std = stable = pond signal
        df[f"{band}_min"]  = arr.min(axis=1)
        df[f"{band}_max"]  = arr.max(axis=1)
        df[f"{band}_range"] = arr.max(axis=1) - arr.min(axis=1)
        df[f"{band}_p10"]  = np.percentile(arr, 10, axis=1)
        df[f"{band}_p90"]  = np.percentile(arr, 90, axis=1)
        # Temporal consistency: low CV = stable water body
        df[f"{band}_cv"]   = df[f"{band}_std"] / (np.abs(df[f"{band}_mean"]) + 1e-9)
    return df
```

### 2.3 Seasonal Aggregates

Split 12 months into seasons to capture wet/dry contrasts:

```python
def add_seasonal_features(df):
    df = df.copy()
    # Adjust month groupings to actual seasons for pilot regions
    seasons = {
        "Q1": [1, 2, 3],   # Jan-Mar
        "Q2": [4, 5, 6],   # Apr-Jun
        "Q3": [7, 8, 9],   # Jul-Sep
        "Q4": [10, 11, 12] # Oct-Dec
    }
    key_indices = ["NDWI", "MNDWI", "NDVI", "AWEI", "VH", "VV", "RVI"]

    for idx in key_indices:
        for season, months in seasons.items():
            cols = [f"{idx}_{m:02d}" for m in months if f"{idx}_{m:02d}" in df.columns]
            if cols:
                df[f"{idx}_{season}_mean"] = df[cols].mean(axis=1)
                df[f"{idx}_{season}_std"]  = df[cols].std(axis=1)

    # Seasonal contrasts (pond stays stable, crops switch)
    for idx in ["NDWI", "NDVI", "MNDWI", "AWEI"]:
        wet_col = f"{idx}_Q3_mean"  # adjust for region
        dry_col = f"{idx}_Q1_mean"
        if wet_col in df.columns and dry_col in df.columns:
            df[f"{idx}_wet_dry_diff"] = df[wet_col] - df[dry_col]
    return df
```

### 2.4 Key Physical Signatures for Ponds

| Feature | Expected pond value | Rationale |
|---------|--------------------|-----------| 
| `NDWI_mean` | > 0 (positive) | Water has high green, low NIR |
| `MNDWI_mean` | > 0 | Modified water index |
| `AWEI_mean` | High positive | Automated water extraction |
| `NDVI_mean` | < 0.2 | Not vegetated |
| `VH_mean` | Very low (< -20 dB) | Calm water = specular backscatter |
| `NDWI_std` | Low | Ponds are stable year-round |
| `NDVI_std` | Low | No seasonal crop cycling |
| `NDVI_range` | Low | Stability indicator |
| `RVI_mean` | Low | Minimal volume scattering |

**Submissions for this phase:**
- Sub E1: Raw + spectral indices (per-month only)
- Sub E2: Raw + spectral indices + temporal stats (mean, std)
- Sub E3: Raw + all engineered + seasonal features
- Sub E4: Temporal stats only (no raw features) — tests generalization
- Sub E5: Curated feature set (top-importance from RF)

---

## Phase 3: Model Tuning (Days 16–35, ~120 subs)

### 3.1 LightGBM (Primary Model)

LightGBM typically outperforms XGBoost on tabular data with many features:

```python
import lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, roc_auc_score

def train_lgbm(X, y, X_test, params=None):
    if params is None:
        params = {
            "objective": "binary",
            "metric": ["binary_logloss", "auc"],
            "n_estimators": 2000,
            "learning_rate": 0.02,
            "num_leaves": 63,
            "max_depth": -1,
            "min_child_samples": 10,
            "feature_fraction": 0.8,
            "bagging_fraction": 0.8,
            "bagging_freq": 5,
            "reg_alpha": 0.1,
            "reg_lambda": 0.1,
            "is_unbalance": True,   # handle class imbalance
            "random_state": 42,
            "n_jobs": -1,
            "verbose": -1
        }

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_proba = np.zeros(len(y))
    test_proba = np.zeros(len(X_test))

    for fold, (tr_idx, val_idx) in enumerate(skf.split(X, y)):
        X_tr, X_val = X[tr_idx], X[val_idx]
        y_tr, y_val = y[tr_idx], y[val_idx]

        model = lgb.LGBMClassifier(**params)
        model.fit(
            X_tr, y_tr,
            eval_set=[(X_val, y_val)],
            callbacks=[lgb.early_stopping(100, verbose=False),
                       lgb.log_evaluation(period=-1)]
        )
        oof_proba[val_idx] = model.predict_proba(X_val)[:, 1]
        test_proba += model.predict_proba(X_test)[:, 1] / skf.n_splits
        
        f1  = f1_score(y_val, (oof_proba[val_idx] >= 0.5).astype(int))
        auc = roc_auc_score(y_val, oof_proba[val_idx])
        print(f"Fold {fold+1}: F1={f1:.4f}, AUC={auc:.4f}, Trees={model.best_iteration_}")

    print(f"\nOOF F1: {f1_score(y, (oof_proba>=0.5).astype(int)):.4f}")
    print(f"OOF AUC: {roc_auc_score(y, oof_proba):.4f}")
    return oof_proba, test_proba
```

### 3.2 XGBoost with GPU (if available)

```python
import xgboost as xgb

params_xgb = {
    "n_estimators": 2000,
    "learning_rate": 0.02,
    "max_depth": 7,
    "min_child_weight": 3,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "gamma": 0.1,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "scale_pos_weight": (y==0).sum() / (y==1).sum(),
    "eval_metric": "logloss",
    "tree_method": "hist",
    "random_state": 42,
    "n_jobs": -1
}
```

### 3.3 CatBoost

```python
from catboost import CatBoostClassifier

model_cat = CatBoostClassifier(
    iterations=2000,
    learning_rate=0.02,
    depth=7,
    l2_leaf_reg=3,
    border_count=128,
    class_weights={0: 1, 1: (y==0).sum()/(y==1).sum()},
    random_seed=42,
    verbose=0
)
```

### 3.4 Extra Trees (for diversity in ensemble)

```python
from sklearn.ensemble import ExtraTreesClassifier

model_et = ExtraTreesClassifier(
    n_estimators=500,
    class_weight="balanced",
    min_samples_leaf=2,
    n_jobs=-1,
    random_state=42
)
```

### 3.5 Hyperparameter Tuning with Optuna

Use OOF F1+AUC weighted composite as the optimization target:

```python
import optuna

def objective(trial):
    params = {
        "objective": "binary",
        "n_estimators": 2000,
        "learning_rate": trial.suggest_float("lr", 0.005, 0.1, log=True),
        "num_leaves": trial.suggest_int("num_leaves", 15, 255),
        "min_child_samples": trial.suggest_int("min_child_samples", 5, 50),
        "feature_fraction": trial.suggest_float("feature_fraction", 0.5, 1.0),
        "bagging_fraction": trial.suggest_float("bagging_fraction", 0.5, 1.0),
        "bagging_freq": 5,
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10, log=True),
        "is_unbalance": True,
        "random_state": 42,
        "verbose": -1
    }
    oof_proba, _ = train_lgbm(X, y, X_test, params)
    f1  = f1_score(y, (oof_proba >= 0.5).astype(int))
    auc = roc_auc_score(y, oof_proba)
    return 0.6 * f1 + 0.4 * auc  # mirror challenge metric

study = optuna.create_study(direction="maximize")
study.optimize(objective, n_trials=100)
print("Best params:", study.best_params)
```

### 3.6 Feature Selection

After Phase 2 models, prune low-importance features:

```python
import lightgbm as lgb

# Get feature importance from best model
feat_imp = pd.Series(model.feature_importances_, index=feat_cols_engineered)
feat_imp = feat_imp.sort_values(ascending=False)

# Select top-N or those above median importance
top_features = feat_imp[feat_imp > feat_imp.median()].index.tolist()
print(f"Selected {len(top_features)} features from {len(feat_cols_engineered)}")
```

**Planned submissions this phase:**
- LightGBM with engineered features (base params)
- LightGBM with Optuna-tuned params
- XGBoost with engineered features
- CatBoost with engineered features
- Extra Trees with engineered features
- LightGBM with feature selection (top-k)
- Various `num_leaves`, `max_depth`, `learning_rate` sweeps

---

## Phase 4: Ensemble & Advanced Techniques (Days 36–55, ~100 subs)

### 4.1 Simple Ensemble (Rank + Average)

```python
def rank_average(*proba_arrays):
    from scipy.stats import rankdata
    ranked = [rankdata(p) / len(p) for p in proba_arrays]
    return np.mean(ranked, axis=0)

# Example: blend top 3 models
ensemble_proba = rank_average(lgbm_proba, xgb_proba, cat_proba)
```

### 4.2 Stacking (Meta-Learner)

Use OOF predictions as meta-features, then train a simple meta-model:

```python
from sklearn.linear_model import LogisticRegression

# Level 0: OOF probabilities from all base models
meta_train = np.column_stack([lgbm_oof, xgb_oof, cat_oof, et_oof])
meta_test  = np.column_stack([lgbm_test, xgb_test, cat_test, et_test])

# Level 1: simple logistic regression meta-learner
meta_model = LogisticRegression(C=1.0)
meta_model.fit(meta_train, y)
final_proba = meta_model.predict_proba(meta_test)[:, 1]
```

### 4.3 Semi-Supervised Learning (Pseudo-Labeling)

If confident test predictions exist, add them as pseudo-labeled training data:

```python
# Use high-confidence test predictions
confidence_mask = (ensemble_proba > 0.9) | (ensemble_proba < 0.1)
pseudo_X = X_test[confidence_mask]
pseudo_y = (ensemble_proba[confidence_mask] >= 0.5).astype(int)

X_aug = np.vstack([X, pseudo_X])
y_aug = np.concatenate([y, pseudo_y])

# Retrain on augmented data
oof_aug, test_aug = train_lgbm(X_aug, y_aug, X_test)
```

### 4.4 Threshold Optimization

Find optimal F1 threshold on OOF predictions (note: submission TargetF1 must use 0.5 per rules, but this helps understand calibration):

```python
from sklearn.metrics import f1_score

thresholds = np.linspace(0.1, 0.9, 100)
f1_scores = [f1_score(y, (oof_proba >= t).astype(int)) for t in thresholds]
best_thresh = thresholds[np.argmax(f1_scores)]
print(f"Best OOF threshold: {best_thresh:.2f}, F1: {max(f1_scores):.4f}")
# NOTE: Submit with 0.5 for TargetF1 per challenge rules
```

### 4.5 Advanced Feature Engineering

If earlier features plateau, try these additional signals:

```python
# Time-series features: detect water presence duration
def water_persistence(df):
    """Fraction of months where NDWI > 0 (permanent water = pond)"""
    water_months = sum(
        (df[f"NDWI_{m:02d}"] > 0).astype(int)
        for m in range(1, 13)
    )
    df["water_persistence"] = water_months / 12
    return df

# SAR temporal consistency
def sar_consistency(df):
    vh_cols = [f"VH_{m:02d}" for m in range(1, 13)]
    vv_cols = [f"VV_{m:02d}" for m in range(1, 13)]
    df["VH_consistency"] = df[vh_cols].std(axis=1)
    df["VV_consistency"] = df[vv_cols].std(axis=1)
    # Ponds have very stable, very low backscatter
    df["SAR_pond_score"] = -(df["VH_consistency"] + df[vh_cols].mean(axis=1))
    return df

# Spectral unmixing proxy: ratio of water-like months
def monthly_water_fraction(df):
    df["NDWI_positive_months"] = sum(
        (df[f"NDWI_{m:02d}"] > 0).astype(int) for m in range(1, 13)
    )
    df["MNDWI_positive_months"] = sum(
        (df[f"MNDWI_{m:02d}"] > 0).astype(int) for m in range(1, 13)
    )
    df["AWEI_positive_months"] = sum(
        (df[f"AWEI_{m:02d}"] > 0).astype(int) for m in range(1, 13)
    )
    return df
```

---

## Phase 5: Final Reserve (Days 56–70, ~15 subs)

Reserve these for final ensemble combinations and correcting any issues discovered late.

- Choose best 2 submissions before close (one safe, one aggressive)
- The challenge selects best of 2 chosen submissions for private leaderboard
- **Safe pick:** Best single model by public score
- **Aggressive pick:** Best ensemble / pseudo-label submission

---

## Pipeline Architecture

```
Train.csv / Test.csv
        │
        ▼
  [Step 1] Load & Split
        │  lon/lat excluded
        ▼
  [Step 2] Spectral Indices (per month)
        │  NDWI, MNDWI, NDVI, AWEI, RVI, EVI, NDPI ...
        ▼
  [Step 3] Temporal Aggregations
        │  mean, std, min, max, range, p10, p90, cv
        ▼
  [Step 4] Seasonal Features
        │  Q1/Q2/Q3/Q4 means, wet-dry contrast
        ▼
  [Step 5] Physical Signatures
        │  water_persistence, sar_consistency, ...
        ▼
  [Step 6] Feature Selection (Optuna / importance)
        │
        ▼
  [Step 7] Stratified 5-Fold CV Training
        │  LightGBM (primary) + XGB + CatBoost + ExtraTrees
        ▼
  [Step 8] OOF Validation & Ensemble
        │  rank-average or stacking
        ▼
  [Step 9] Submission Generation
        │  TargetF1 = (proba >= 0.5).astype(int)
        │  TargetRAUC = raw probability
        ▼
  submissions/sub_XXX.csv
```

---

## Reproducibility Checklist (Required for Top-5 Code Review)

- [ ] `random_state=42` set everywhere (sklearn, lgbm, xgb, catboost, numpy, optuna)
- [ ] Seeds set at script top: `np.random.seed(42)`
- [ ] No hardcoded absolute paths — use relative paths from project root
- [ ] `requirements.txt` with pinned versions
- [ ] Single script or numbered notebooks that run top-to-bottom
- [ ] Comments explaining each feature engineering step
- [ ] Output files saved with descriptive names

**requirements.txt:**
```
pandas==2.2.2
numpy==1.26.4
scikit-learn==1.5.0
lightgbm==4.3.0
xgboost==2.0.3
catboost==1.2.5
optuna==3.6.1
matplotlib==3.9.0
seaborn==0.13.2
```

---

## Submission Tracking Log

| # | File | Model | Features | CV F1 | CV AUC | Public Score | Notes |
|---|------|-------|----------|-------|--------|--------------|-------|
| 1 | sub_B1_logreg.csv | LogReg | Raw 168 | — | — | — | Baseline |
| 2 | sub_B2_rf.csv | RF | Raw 168 | — | — | — | Baseline |
| 3 | sub_B3_xgb.csv | XGB | Raw 168 | — | — | — | Baseline |
| 4 | sub_E1_lgbm_indices.csv | LightGBM | +Indices | — | — | — | |
| 5 | sub_E2_lgbm_temporal.csv | LightGBM | +Temporal | — | — | — | |
| ... | | | | | | | |

---

## Key Hypotheses

1. **Temporal stability is the strongest signal.** Ponds are permanent water; crops cycle. Low `NDVI_std`, low `NDWI_std`, and high `water_persistence` should dominate feature importance.

2. **MNDWI > NDWI for ponds.** Aquaculture ponds may have turbid water — MNDWI (using SWIR) is more robust to turbidity than McFeeters NDWI.

3. **SAR texture matters.** Calm pond water = very low VH backscatter with low temporal variance. This is independent of illumination/season, so it generalizes well across time periods.

4. **Raw reflectance will overfit.** A model trained only on raw monthly values will learn the specific reflectance levels of the training time period. Feature engineering into indices and statistics is the main defence against temporal drift.

5. **Class imbalance handling.** Use `is_unbalance=True` (LightGBM), `scale_pos_weight` (XGB), or `class_weight="balanced"` (sklearn). Also evaluate at the correct threshold (0.5) not an optimized one.

---

## Timeline Summary

| Period | Focus | Goal |
|--------|-------|------|
| Jun 8–12 | EDA + 3 baselines | Establish public score floor |
| Jun 13–22 | Feature engineering | Beat baseline with indices + temporal |
| Jun 23 – Jul 12 | Model tuning + Optuna | Optimize LightGBM, XGBoost, CatBoost |
| Jul 13 – Aug 1 | Ensemble + pseudo-labels | Push for top-3 leaderboard |
| Aug 2–15 | Reserve + choose final 2 | Lock in best submissions |
| Aug 17 | Challenge closes | — |
