"""
GeoAI Aquaculture Pond Identification — Full Training Pipeline
Generates 4 submission files (B1 LogReg, B2 RF, B3 XGBoost, E1 LightGBM+features)
"""
import os
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import f1_score, roc_auc_score
import xgboost as xgb
import lightgbm as lgb
import warnings
warnings.filterwarnings("ignore")

np.random.seed(42)

DATA_DIR  = "d:/PROJECTS/geo-ai-aquaculture-pond-identification"
SUB_DIR   = f"{DATA_DIR}/submissions"
os.makedirs(SUB_DIR, exist_ok=True)

# ─────────────────────────────────────────────
# 1. LOAD DATA
# ─────────────────────────────────────────────
train = pd.read_csv(f"{DATA_DIR}/Train.csv")
test  = pd.read_csv(f"{DATA_DIR}/Test.csv")

feat_cols = [c for c in train.columns if c not in ["ID", "lon", "lat", "label"]]
X_raw = train[feat_cols].values.astype(np.float64)
y     = train["label"].values
X_test_raw = test[feat_cols].values.astype(np.float64)

print(f"Train: {train.shape}, ponds={y.sum()} ({y.mean()*100:.1f}%)")
print(f"Test:  {test.shape}")
print(f"Raw features: {len(feat_cols)}")


# ─────────────────────────────────────────────
# 2. FEATURE ENGINEERING
# ─────────────────────────────────────────────
def add_spectral_indices(df):
    df = df.copy()
    for m in range(1, 13):
        s = f"_{m:02d}"

        nir   = df[f"nir{s}"].clip(lower=1)
        red   = df[f"red{s}"].clip(lower=1)
        green = df[f"green{s}"].clip(lower=1)
        blue  = df[f"blue{s}"].clip(lower=1)
        swir1 = df[f"swir1{s}"].clip(lower=1)
        swir2 = df[f"swir2{s}"].clip(lower=1)
        nira  = df[f"nira{s}"].clip(lower=1)
        re1   = df[f"re1{s}"].clip(lower=1)
        vh    = df[f"VH{s}"]
        vv    = df[f"VV{s}"]

        # Water indices (positive = water)
        df[f"NDWI{s}"]   = (green - nir)   / (green + nir)
        df[f"MNDWI{s}"]  = (green - swir1) / (green + swir1)
        df[f"AWEI{s}"]   = 4*(green - swir1) - (0.25*nir + 2.75*swir2)
        df[f"NDPI{s}"]   = (nir - green)   / (nir + green)   # inverse of NDWI

        # Vegetation indices (negative/low = water)
        df[f"NDVI{s}"]   = (nir - red)  / (nir + red)
        df[f"EVI{s}"]    = 2.5*(nir - red) / (nir + 6*red - 7.5*blue + 1).clip(lower=1e-9)
        df[f"RENDVI{s}"] = (nira - re1) / (nira + re1)

        # SAR features (low VH/VV = calm water)
        df[f"VH_VV_diff{s}"] = vh - vv
        vh_lin = 10 ** (vh / 10)
        vv_lin = 10 ** (vv / 10)
        denom  = (vh_lin + vv_lin).clip(lower=1e-9)
        df[f"RVI{s}"]    = 4 * vh_lin / denom
        df[f"SAR_NDI{s}"]= (vv_lin - vh_lin) / denom

        # Brightness / spectral shape
        df[f"brightness{s}"] = (blue + green + red + nir) / 4
        df[f"blue_ratio{s}"] = blue / (blue + green + red).clip(lower=1)

    return df


def add_temporal_stats(df):
    df = df.copy()
    base_bands = [
        "VH", "VV", "blue", "green", "nir", "nira", "re1", "re2", "re3",
        "red", "swir1", "swir2",
        "NDWI", "MNDWI", "NDVI", "AWEI", "NDPI",
        "RVI", "SAR_NDI", "EVI", "RENDVI", "VH_VV_diff", "brightness",
    ]
    for band in base_bands:
        cols = [f"{band}_{m:02d}" for m in range(1, 13) if f"{band}_{m:02d}" in df.columns]
        if len(cols) < 2:
            continue
        arr = df[cols].values.astype(np.float64)
        df[f"{band}_mean"]  = arr.mean(axis=1)
        df[f"{band}_std"]   = arr.std(axis=1)
        df[f"{band}_min"]   = arr.min(axis=1)
        df[f"{band}_max"]   = arr.max(axis=1)
        df[f"{band}_range"] = arr.max(axis=1) - arr.min(axis=1)
        df[f"{band}_p10"]   = np.percentile(arr, 10, axis=1)
        df[f"{band}_p90"]   = np.percentile(arr, 90, axis=1)
        df[f"{band}_cv"]    = arr.std(axis=1) / (np.abs(arr.mean(axis=1)) + 1e-9)
    return df


def add_seasonal_features(df):
    df = df.copy()
    seasons = {
        "Q1": [1, 2, 3], "Q2": [4, 5, 6],
        "Q3": [7, 8, 9], "Q4": [10, 11, 12],
    }
    key_idx = ["NDWI", "MNDWI", "NDVI", "AWEI", "VH", "VV", "RVI"]
    for idx in key_idx:
        for season, months in seasons.items():
            cols = [f"{idx}_{m:02d}" for m in months if f"{idx}_{m:02d}" in df.columns]
            if cols:
                df[f"{idx}_{season}_mean"] = df[cols].mean(axis=1)
                df[f"{idx}_{season}_std"]  = df[cols].std(axis=1)
    for idx in ["NDWI", "NDVI", "MNDWI", "AWEI"]:
        c1, c2 = f"{idx}_Q3_mean", f"{idx}_Q1_mean"
        if c1 in df.columns and c2 in df.columns:
            df[f"{idx}_Q3_Q1_diff"] = df[c1] - df[c2]
    return df


def add_physical_signatures(df):
    df = df.copy()
    # Fraction of months where location looks like water
    ndwi_cols  = [f"NDWI_{m:02d}"  for m in range(1, 13) if f"NDWI_{m:02d}"  in df.columns]
    mndwi_cols = [f"MNDWI_{m:02d}" for m in range(1, 13) if f"MNDWI_{m:02d}" in df.columns]
    awei_cols  = [f"AWEI_{m:02d}"  for m in range(1, 13) if f"AWEI_{m:02d}"  in df.columns]
    ndvi_cols  = [f"NDVI_{m:02d}"  for m in range(1, 13) if f"NDVI_{m:02d}"  in df.columns]

    df["water_persistence_NDWI"]  = (df[ndwi_cols]  > 0).sum(axis=1) / 12
    df["water_persistence_MNDWI"] = (df[mndwi_cols] > 0).sum(axis=1) / 12
    df["water_persistence_AWEI"]  = (df[awei_cols]  > 0).sum(axis=1) / 12
    df["low_veg_months"]          = (df[ndvi_cols]  < 0.2).sum(axis=1) / 12

    # SAR pond score: stable low backscatter = water
    vh_cols = [f"VH_{m:02d}" for m in range(1, 13)]
    vv_cols = [f"VV_{m:02d}" for m in range(1, 13)]
    vh_arr  = df[vh_cols].values
    vv_arr  = df[vv_cols].values
    df["SAR_pond_score"] = -(vh_arr.std(axis=1) + vh_arr.mean(axis=1))
    df["VH_VV_mean_diff"] = vh_arr.mean(axis=1) - vv_arr.mean(axis=1)

    return df


print("\n--- Building engineered feature set ---")
train_eng = add_spectral_indices(train)
train_eng = add_temporal_stats(train_eng)
train_eng = add_seasonal_features(train_eng)
train_eng = add_physical_signatures(train_eng)

test_eng  = add_spectral_indices(test)
test_eng  = add_temporal_stats(test_eng)
test_eng  = add_seasonal_features(test_eng)
test_eng  = add_physical_signatures(test_eng)

eng_feat_cols = [c for c in train_eng.columns if c not in ["ID", "lon", "lat", "label"]]
X_eng      = train_eng[eng_feat_cols].values.astype(np.float64)
X_test_eng = test_eng[eng_feat_cols].values.astype(np.float64)
print(f"Engineered features: {len(eng_feat_cols)}")


# ─────────────────────────────────────────────
# 3. HELPERS
# ─────────────────────────────────────────────
SKF = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

def cv_score(y_true, proba, label=""):
    f1  = f1_score(y_true, (proba >= 0.5).astype(int))
    auc = roc_auc_score(y_true, proba)
    weighted = 0.6*f1 + 0.4*auc
    print(f"  {label:30s} OOF F1={f1:.4f}  AUC={auc:.4f}  Weighted={weighted:.4f}")
    return f1, auc, weighted


def make_submission(test_df, proba, filename):
    sub = pd.DataFrame({
        "ID":        test_df["ID"],
        "TargetF1":  (proba >= 0.5).astype(int),
        "TargetRAUC": proba.round(6),
    })
    path = f"{SUB_DIR}/{filename}"
    sub.to_csv(path, index=False)
    print(f"  Saved: {filename}  (ponds predicted: {sub['TargetF1'].sum()})")
    return sub


# ─────────────────────────────────────────────
# 4. BASELINE B1 — LOGISTIC REGRESSION
# ─────────────────────────────────────────────
print("\n" + "="*55)
print("BASELINE B1: Logistic Regression (raw features)")
print("="*55)

scaler = StandardScaler()
X_scaled      = scaler.fit_transform(X_raw)
X_test_scaled = scaler.transform(X_test_raw)

lr = LogisticRegression(C=1.0, max_iter=2000, random_state=42)
oof_lr = cross_val_predict(lr, X_scaled, y, cv=SKF, method="predict_proba")[:, 1]
cv_score(y, oof_lr, "LogReg (raw)")

lr.fit(X_scaled, y)
proba_lr = lr.predict_proba(X_test_scaled)[:, 1]
make_submission(test, proba_lr, "sub_B1_logreg_raw.csv")


# ─────────────────────────────────────────────
# 5. BASELINE B2 — RANDOM FOREST
# ─────────────────────────────────────────────
print("\n" + "="*55)
print("BASELINE B2: Random Forest (raw features)")
print("="*55)

rf = RandomForestClassifier(
    n_estimators=500, max_depth=None, min_samples_leaf=2,
    n_jobs=-1, random_state=42
)
oof_rf = cross_val_predict(rf, X_raw, y, cv=SKF, method="predict_proba")[:, 1]
cv_score(y, oof_rf, "RandomForest (raw)")

rf.fit(X_raw, y)
proba_rf = rf.predict_proba(X_test_raw)[:, 1]
make_submission(test, proba_rf, "sub_B2_rf_raw.csv")


# ─────────────────────────────────────────────
# 6. BASELINE B3 — XGBOOST (RAW)
# ─────────────────────────────────────────────
print("\n" + "="*55)
print("BASELINE B3: XGBoost (raw features)")
print("="*55)

oof_xgb_raw  = np.zeros(len(y))
test_xgb_raw = np.zeros(len(X_test_raw))

for fold, (tr_idx, val_idx) in enumerate(SKF.split(X_raw, y)):
    m = xgb.XGBClassifier(
        n_estimators=1000, learning_rate=0.05, max_depth=6,
        subsample=0.8, colsample_bytree=0.8,
        eval_metric="logloss", random_state=42, n_jobs=-1,
        verbosity=0, early_stopping_rounds=50,
    )
    m.fit(
        X_raw[tr_idx], y[tr_idx],
        eval_set=[(X_raw[val_idx], y[val_idx])],
        verbose=False,
    )
    oof_xgb_raw[val_idx] = m.predict_proba(X_raw[val_idx])[:, 1]
    test_xgb_raw        += m.predict_proba(X_test_raw)[:, 1] / SKF.n_splits

cv_score(y, oof_xgb_raw, "XGBoost (raw)")
make_submission(test, test_xgb_raw, "sub_B3_xgb_raw.csv")


# ─────────────────────────────────────────────
# 7. E1 — LIGHTGBM WITH ENGINEERED FEATURES
# ─────────────────────────────────────────────
print("\n" + "="*55)
print("E1: LightGBM + engineered features")
print("="*55)

lgbm_params = {
    "objective":         "binary",
    "metric":            ["binary_logloss", "auc"],
    "n_estimators":      2000,
    "learning_rate":     0.02,
    "num_leaves":        63,
    "max_depth":         -1,
    "min_child_samples": 10,
    "feature_fraction":  0.8,
    "bagging_fraction":  0.8,
    "bagging_freq":      5,
    "reg_alpha":         0.1,
    "reg_lambda":        0.1,
    "random_state":      42,
    "n_jobs":            -1,
    "verbose":           -1,
}

oof_lgbm  = np.zeros(len(y))
test_lgbm = np.zeros(len(X_test_eng))

for fold, (tr_idx, val_idx) in enumerate(SKF.split(X_eng, y)):
    m = lgb.LGBMClassifier(**lgbm_params)
    m.fit(
        X_eng[tr_idx], y[tr_idx],
        eval_set=[(X_eng[val_idx], y[val_idx])],
        callbacks=[
            lgb.early_stopping(150, verbose=False),
            lgb.log_evaluation(period=-1),
        ],
    )
    oof_lgbm[val_idx] = m.predict_proba(X_eng[val_idx])[:, 1]
    test_lgbm        += m.predict_proba(X_test_eng)[:, 1] / SKF.n_splits
    best_it = m.best_iteration_
    fold_f1  = f1_score(y[val_idx], (oof_lgbm[val_idx] >= 0.5).astype(int))
    fold_auc = roc_auc_score(y[val_idx], oof_lgbm[val_idx])
    print(f"  Fold {fold+1}: F1={fold_f1:.4f}  AUC={fold_auc:.4f}  trees={best_it}")

cv_score(y, oof_lgbm, "LightGBM (engineered)")
make_submission(test, test_lgbm, "sub_E1_lgbm_engineered.csv")


# ─────────────────────────────────────────────
# 8. E2 — XGBOOST WITH ENGINEERED FEATURES
# ─────────────────────────────────────────────
print("\n" + "="*55)
print("E2: XGBoost + engineered features")
print("="*55)

oof_xgb_eng  = np.zeros(len(y))
test_xgb_eng = np.zeros(len(X_test_eng))

for fold, (tr_idx, val_idx) in enumerate(SKF.split(X_eng, y)):
    m = xgb.XGBClassifier(
        n_estimators=2000, learning_rate=0.02, max_depth=7,
        min_child_weight=3, subsample=0.8, colsample_bytree=0.8,
        gamma=0.1, reg_alpha=0.1, reg_lambda=1.0,
        eval_metric="logloss", random_state=42, n_jobs=-1,
        verbosity=0, early_stopping_rounds=100,
    )
    m.fit(
        X_eng[tr_idx], y[tr_idx],
        eval_set=[(X_eng[val_idx], y[val_idx])],
        verbose=False,
    )
    oof_xgb_eng[val_idx] = m.predict_proba(X_eng[val_idx])[:, 1]
    test_xgb_eng        += m.predict_proba(X_test_eng)[:, 1] / SKF.n_splits
    best_it = m.best_iteration
    fold_f1  = f1_score(y[val_idx], (oof_xgb_eng[val_idx] >= 0.5).astype(int))
    fold_auc = roc_auc_score(y[val_idx], oof_xgb_eng[val_idx])
    print(f"  Fold {fold+1}: F1={fold_f1:.4f}  AUC={fold_auc:.4f}  trees={best_it}")

cv_score(y, oof_xgb_eng, "XGBoost (engineered)")
make_submission(test, test_xgb_eng, "sub_E2_xgb_engineered.csv")


# ─────────────────────────────────────────────
# 9. ENSEMBLE — RANK-AVERAGE OF BEST MODELS
# ─────────────────────────────────────────────
print("\n" + "="*55)
print("ENSEMBLE: Rank-average (LightGBM + XGBoost_eng + RF)")
print("="*55)
from scipy.stats import rankdata

def rank_avg(*arrays):
    n = len(arrays[0])
    return np.mean([rankdata(a) / n for a in arrays], axis=0)

# OOF ensemble for validation
oof_ensemble = rank_avg(oof_lgbm, oof_xgb_eng, oof_rf)
cv_score(y, oof_ensemble, "Ensemble (LGBM+XGB+RF)")

# Test ensemble
test_ensemble = rank_avg(test_lgbm, test_xgb_eng, proba_rf)
make_submission(test, test_ensemble, "sub_E3_ensemble.csv")


# ─────────────────────────────────────────────
# 10. FEATURE IMPORTANCE SUMMARY
# ─────────────────────────────────────────────
print("\n" + "="*55)
print("TOP 20 FEATURES (LightGBM importance)")
print("="*55)

# Train final LightGBM on full data to get importances
final_lgbm = lgb.LGBMClassifier(**{**lgbm_params, "n_estimators": 800})
final_lgbm.fit(X_eng, y)
imp = pd.Series(final_lgbm.feature_importances_, index=eng_feat_cols)
imp = imp.sort_values(ascending=False)
print(imp.head(20).to_string())

imp.to_csv(f"{DATA_DIR}/feature_importance.csv", header=["importance"])

print("\n" + "="*55)
print("ALL SUBMISSIONS GENERATED")
print("="*55)
import os
for f in sorted(os.listdir(SUB_DIR)):
    print(f"  {f}")
