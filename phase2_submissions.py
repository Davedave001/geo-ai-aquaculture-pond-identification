"""
Phase 2 Submissions — Day 1 slots 7–10
Sub 7:  LightGBM on temporal-only features (pure generalization test)
Sub 8:  LightGBM on top-100 features by importance (signal-to-noise reduction)
Sub 9:  CatBoost with full engineered feature set
Sub 10: Stacking ensemble (LogReg meta-learner over OOF from all models)
"""
import os
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import f1_score, roc_auc_score
import xgboost as xgb
import lightgbm as lgb
import warnings
warnings.filterwarnings("ignore")

np.random.seed(42)

DATA_DIR = "d:/PROJECTS/geo-ai-aquaculture-pond-identification"
SUB_DIR  = f"{DATA_DIR}/submissions"
os.makedirs(SUB_DIR, exist_ok=True)

# ─────────────────────────────────────────────────────────────
# 1. LOAD & REBUILD FEATURE SETS
#    (same pipeline as train_models.py — kept self-contained)
# ─────────────────────────────────────────────────────────────
train = pd.read_csv(f"{DATA_DIR}/Train.csv")
test  = pd.read_csv(f"{DATA_DIR}/Test.csv")
y = train["label"].values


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
        vh, vv = df[f"VH{s}"], df[f"VV{s}"]

        df[f"NDWI{s}"]      = (green - nir)   / (green + nir)
        df[f"MNDWI{s}"]     = (green - swir1) / (green + swir1)
        df[f"AWEI{s}"]      = 4*(green - swir1) - (0.25*nir + 2.75*swir2)
        df[f"NDPI{s}"]      = (nir - green)   / (nir + green)
        df[f"NDVI{s}"]      = (nir - red)     / (nir + red)
        df[f"EVI{s}"]       = 2.5*(nir - red) / (nir + 6*red - 7.5*blue + 1).clip(lower=1e-9)
        df[f"RENDVI{s}"]    = (nira - re1)    / (nira + re1)
        df[f"VH_VV_diff{s}"]= vh - vv
        vh_lin = 10 ** (vh / 10)
        vv_lin = 10 ** (vv / 10)
        denom  = (vh_lin + vv_lin).clip(lower=1e-9)
        df[f"RVI{s}"]       = 4 * vh_lin / denom
        df[f"SAR_NDI{s}"]   = (vv_lin - vh_lin) / denom
        df[f"brightness{s}"]= (blue + green + red + nir) / 4
        df[f"blue_ratio{s}"]= blue / (blue + green + red).clip(lower=1)
    return df


def add_temporal_stats(df):
    df = df.copy()
    base_bands = [
        "VH","VV","blue","green","nir","nira","re1","re2","re3",
        "red","swir1","swir2",
        "NDWI","MNDWI","NDVI","AWEI","NDPI",
        "RVI","SAR_NDI","EVI","RENDVI","VH_VV_diff","brightness",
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
    seasons = {"Q1":[1,2,3],"Q2":[4,5,6],"Q3":[7,8,9],"Q4":[10,11,12]}
    key_idx = ["NDWI","MNDWI","NDVI","AWEI","VH","VV","RVI"]
    for idx in key_idx:
        for season, months in seasons.items():
            cols = [f"{idx}_{m:02d}" for m in months if f"{idx}_{m:02d}" in df.columns]
            if cols:
                df[f"{idx}_{season}_mean"] = df[cols].mean(axis=1)
                df[f"{idx}_{season}_std"]  = df[cols].std(axis=1)
    for idx in ["NDWI","NDVI","MNDWI","AWEI"]:
        c1, c2 = f"{idx}_Q3_mean", f"{idx}_Q1_mean"
        if c1 in df.columns and c2 in df.columns:
            df[f"{idx}_Q3_Q1_diff"] = df[c1] - df[c2]
    return df


def add_physical_signatures(df):
    df = df.copy()
    ndwi_cols  = [f"NDWI_{m:02d}"  for m in range(1,13) if f"NDWI_{m:02d}"  in df.columns]
    mndwi_cols = [f"MNDWI_{m:02d}" for m in range(1,13) if f"MNDWI_{m:02d}" in df.columns]
    awei_cols  = [f"AWEI_{m:02d}"  for m in range(1,13) if f"AWEI_{m:02d}"  in df.columns]
    ndvi_cols  = [f"NDVI_{m:02d}"  for m in range(1,13) if f"NDVI_{m:02d}"  in df.columns]
    vh_cols    = [f"VH_{m:02d}"    for m in range(1,13)]
    vv_cols    = [f"VV_{m:02d}"    for m in range(1,13)]
    vh_arr, vv_arr = df[vh_cols].values, df[vv_cols].values
    df["water_persistence_NDWI"]  = (df[ndwi_cols]  > 0).sum(axis=1) / 12
    df["water_persistence_MNDWI"] = (df[mndwi_cols] > 0).sum(axis=1) / 12
    df["water_persistence_AWEI"]  = (df[awei_cols]  > 0).sum(axis=1) / 12
    df["low_veg_months"]          = (df[ndvi_cols]  < 0.2).sum(axis=1) / 12
    df["SAR_pond_score"]          = -(vh_arr.std(axis=1) + vh_arr.mean(axis=1))
    df["VH_VV_mean_diff"]         = vh_arr.mean(axis=1) - vv_arr.mean(axis=1)
    return df


# Build full engineered DataFrames
train_eng = add_spectral_indices(train)
train_eng = add_temporal_stats(train_eng)
train_eng = add_seasonal_features(train_eng)
train_eng = add_physical_signatures(train_eng)

test_eng  = add_spectral_indices(test)
test_eng  = add_temporal_stats(test_eng)
test_eng  = add_seasonal_features(test_eng)
test_eng  = add_physical_signatures(test_eng)

# All engineered feature column names
all_eng_cols = [c for c in train_eng.columns if c not in ["ID","lon","lat","label"]]

# ── TEMPORAL-ONLY feature set ──────────────────────────────
# Exclude any column ending in _01 … _12 (per-month raw or index values)
month_sfxs = {f"_{m:02d}" for m in range(1, 13)}
temporal_cols = [
    c for c in all_eng_cols
    if not any(c.endswith(sfx) for sfx in month_sfxs)
]

print(f"All engineered features:  {len(all_eng_cols)}")
print(f"Temporal-only features:   {len(temporal_cols)}")

X_full        = train_eng[all_eng_cols].values.astype(np.float64)
X_test_full   = test_eng[all_eng_cols].values.astype(np.float64)
X_temporal    = train_eng[temporal_cols].values.astype(np.float64)
X_test_temporal = test_eng[temporal_cols].values.astype(np.float64)

# Raw features (for stacking baseline models)
raw_cols = [c for c in train.columns if c not in ["ID","lon","lat","label"]]
X_raw      = train[raw_cols].values.astype(np.float64)
X_test_raw = test[raw_cols].values.astype(np.float64)


# ─────────────────────────────────────────────────────────────
# 2. HELPERS
# ─────────────────────────────────────────────────────────────
SKF = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

def cv_score(y_true, proba, label=""):
    f1  = f1_score(y_true, (proba >= 0.5).astype(int))
    auc = roc_auc_score(y_true, proba)
    wt  = 0.6*f1 + 0.4*auc
    print(f"  {label:38s} F1={f1:.4f}  AUC={auc:.4f}  Weighted={wt:.4f}")
    return f1, auc, wt


def make_submission(test_df, proba, filename):
    sub = pd.DataFrame({
        "ID":         test_df["ID"],
        "TargetF1":   (proba >= 0.5).astype(int),
        "TargetRAUC": proba.round(6),
    })
    sub.to_csv(f"{SUB_DIR}/{filename}", index=False)
    ponds = sub["TargetF1"].sum()
    print(f"  Saved: {filename}  (ponds={ponds}, {ponds/len(sub)*100:.1f}%)")
    return sub


def run_lgbm_cv(X_tr, y_tr, X_te, params, label="LightGBM"):
    oof  = np.zeros(len(y_tr))
    test = np.zeros(len(X_te))
    for fold, (tri, vali) in enumerate(SKF.split(X_tr, y_tr)):
        m = lgb.LGBMClassifier(**params)
        m.fit(
            X_tr[tri], y_tr[tri],
            eval_set=[(X_tr[vali], y_tr[vali])],
            callbacks=[lgb.early_stopping(150, verbose=False),
                       lgb.log_evaluation(period=-1)],
        )
        oof[vali]  = m.predict_proba(X_tr[vali])[:, 1]
        test      += m.predict_proba(X_te)[:, 1] / SKF.n_splits
        fi = f1_score(y_tr[vali], (oof[vali] >= 0.5).astype(int))
        ai = roc_auc_score(y_tr[vali], oof[vali])
        print(f"    Fold {fold+1}: F1={fi:.4f}  AUC={ai:.4f}  trees={m.best_iteration_}")
    cv_score(y_tr, oof, label)
    return oof, test


LGBM_BASE = dict(
    objective="binary", metric=["binary_logloss","auc"],
    n_estimators=2000, learning_rate=0.02,
    num_leaves=63, max_depth=-1, min_child_samples=10,
    feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=5,
    reg_alpha=0.1, reg_lambda=0.1,
    random_state=42, n_jobs=-1, verbose=-1,
)


# ─────────────────────────────────────────────────────────────
# SUB 7 — LightGBM on TEMPORAL-ONLY features
# ─────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("SUB 7: LightGBM — temporal-only features")
print(f"       ({len(temporal_cols)} features, zero per-month raw values)")
print("="*60)

oof_temp, test_temp = run_lgbm_cv(
    X_temporal, y, X_test_temporal,
    params=LGBM_BASE,
    label="LightGBM (temporal-only)",
)
make_submission(test, test_temp, "sub_07_lgbm_temporal_only.csv")


# ─────────────────────────────────────────────────────────────
# SUB 8 — LightGBM on TOP-100 features by importance
# ─────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("SUB 8: LightGBM — top-100 features by importance")
print("="*60)

# Load importance computed in Phase 1 and select top-100
imp_df = pd.read_csv(f"{DATA_DIR}/feature_importance.csv", index_col=0)
imp_df.columns = ["importance"]
# Keep only features that exist in our full engineered set
imp_df = imp_df[imp_df.index.isin(all_eng_cols)]
top100 = imp_df.sort_values("importance", ascending=False).head(100).index.tolist()

print(f"  Top-100 features selected (from {len(imp_df)} total)")
print(f"  Top 10: {top100[:10]}")

X_top100      = train_eng[top100].values.astype(np.float64)
X_test_top100 = test_eng[top100].values.astype(np.float64)

oof_top100, test_top100 = run_lgbm_cv(
    X_top100, y, X_test_top100,
    params={**LGBM_BASE, "num_leaves": 31, "feature_fraction": 0.9},
    label="LightGBM (top-100)",
)
make_submission(test, test_top100, "sub_08_lgbm_top100.csv")


# ─────────────────────────────────────────────────────────────
# SUB 9 — CatBoost with full engineered features
# ─────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("SUB 9: CatBoost — full engineered features")
print("="*60)

try:
    from catboost import CatBoostClassifier

    oof_cat  = np.zeros(len(y))
    test_cat = np.zeros(len(X_test_full))

    cat_params = dict(
        iterations=2000,
        learning_rate=0.02,
        depth=7,
        l2_leaf_reg=3,
        border_count=128,
        random_seed=42,
        verbose=0,
        eval_metric="AUC",
        use_best_model=True,
        early_stopping_rounds=150,
    )

    for fold, (tri, vali) in enumerate(SKF.split(X_full, y)):
        m = CatBoostClassifier(**cat_params)
        m.fit(
            X_full[tri], y[tri],
            eval_set=(X_full[vali], y[vali]),
        )
        oof_cat[vali]  = m.predict_proba(X_full[vali])[:, 1]
        test_cat      += m.predict_proba(X_test_full)[:, 1] / SKF.n_splits
        fi = f1_score(y[vali], (oof_cat[vali] >= 0.5).astype(int))
        ai = roc_auc_score(y[vali], oof_cat[vali])
        print(f"    Fold {fold+1}: F1={fi:.4f}  AUC={ai:.4f}  trees={m.best_iteration_}")

    cv_score(y, oof_cat, "CatBoost (full engineered)")
    make_submission(test, test_cat, "sub_09_catboost_engineered.csv")
    catboost_available = True

except ImportError:
    print("  CatBoost not installed — skipping SUB 9")
    catboost_available = False
    oof_cat, test_cat = None, None


# ─────────────────────────────────────────────────────────────
# SUB 10 — Stacking ensemble (meta-learner)
# ─────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("SUB 10: Stacking ensemble — LogReg meta-learner")
print("="*60)

# --- Rebuild all Level-0 OOF predictions from scratch ---
print("  Rebuilding Level-0 OOF predictions...")

# LR on raw (scaled)
scaler = StandardScaler()
X_raw_sc      = scaler.fit_transform(X_raw)
X_test_raw_sc = scaler.transform(X_test_raw)
lr = LogisticRegression(C=1.0, max_iter=2000, random_state=42)
oof_lr = cross_val_predict(lr, X_raw_sc, y, cv=SKF, method="predict_proba")[:, 1]
lr.fit(X_raw_sc, y)
test_lr = lr.predict_proba(X_test_raw_sc)[:, 1]
print(f"  LR raw:            ", end=""); cv_score(y, oof_lr, "")

# RF on raw
rf = RandomForestClassifier(n_estimators=500, min_samples_leaf=2, n_jobs=-1, random_state=42)
oof_rf = cross_val_predict(rf, X_raw, y, cv=SKF, method="predict_proba")[:, 1]
rf.fit(X_raw, y)
test_rf = rf.predict_proba(X_test_raw)[:, 1]
print(f"  RF raw:            ", end=""); cv_score(y, oof_rf, "")

# LightGBM on full engineered
oof_lgbm_full, test_lgbm_full = run_lgbm_cv(
    X_full, y, X_test_full, params=LGBM_BASE, label="LGBM full eng"
)

# LightGBM on temporal-only (already computed)
# XGBoost on full engineered
oof_xgb_eng  = np.zeros(len(y))
test_xgb_eng = np.zeros(len(X_test_full))
for fold, (tri, vali) in enumerate(SKF.split(X_full, y)):
    m = xgb.XGBClassifier(
        n_estimators=2000, learning_rate=0.02, max_depth=7,
        min_child_weight=3, subsample=0.8, colsample_bytree=0.8,
        gamma=0.1, reg_alpha=0.1, reg_lambda=1.0,
        eval_metric="logloss", random_state=42, n_jobs=-1,
        verbosity=0, early_stopping_rounds=100,
    )
    m.fit(X_full[tri], y[tri], eval_set=[(X_full[vali], y[vali])], verbose=False)
    oof_xgb_eng[vali]  = m.predict_proba(X_full[vali])[:, 1]
    test_xgb_eng      += m.predict_proba(X_test_full)[:, 1] / SKF.n_splits
cv_score(y, oof_xgb_eng, "XGB full eng")

# --- Build meta-feature matrix ---
stacking_components = [oof_lr, oof_rf, oof_lgbm_full, oof_temp, oof_xgb_eng]
test_components     = [test_lr, test_rf, test_lgbm_full, test_temp, test_xgb_eng]
model_names         = ["LR_raw", "RF_raw", "LGBM_eng", "LGBM_temp", "XGB_eng"]

if catboost_available and oof_cat is not None:
    stacking_components.append(oof_cat)
    test_components.append(test_cat)
    model_names.append("CatBoost_eng")

meta_train = np.column_stack(stacking_components)
meta_test  = np.column_stack(test_components)

print(f"\n  Meta-feature matrix: train={meta_train.shape}, test={meta_test.shape}")
print(f"  Level-0 models: {model_names}")

# --- Train meta-learner (LogReg with C tuning) ---
# Scale meta-features
meta_scaler = StandardScaler()
meta_train_sc = meta_scaler.fit_transform(meta_train)
meta_test_sc  = meta_scaler.transform(meta_test)

best_wt, best_C, best_oof_meta = -1, None, None
for C in [0.01, 0.1, 1.0, 10.0]:
    meta_lr = LogisticRegression(C=C, max_iter=1000, random_state=42)
    oof_meta = cross_val_predict(meta_lr, meta_train_sc, y, cv=SKF, method="predict_proba")[:, 1]
    f1_  = f1_score(y, (oof_meta >= 0.5).astype(int))
    auc_ = roc_auc_score(y, oof_meta)
    wt_  = 0.6*f1_ + 0.4*auc_
    print(f"  Meta LogReg C={C:5.2f}  F1={f1_:.4f}  AUC={auc_:.4f}  Weighted={wt_:.4f}")
    if wt_ > best_wt:
        best_wt, best_C, best_oof_meta = wt_, C, oof_meta

print(f"\n  Best C={best_C}  Weighted={best_wt:.4f}")
meta_lr_final = LogisticRegression(C=best_C, max_iter=1000, random_state=42)
meta_lr_final.fit(meta_train_sc, y)
test_stacking = meta_lr_final.predict_proba(meta_test_sc)[:, 1]

cv_score(y, best_oof_meta, "Stacking (LogReg meta)")
make_submission(test, test_stacking, "sub_10_stacking_ensemble.csv")

# --- Also save a pure rank-average of the best 5 level-0 models ---
print("\n  Bonus: Rank-average of all Level-0 models")
rank_oof  = np.mean([rankdata(p)/len(p) for p in stacking_components], axis=0)
rank_test = np.mean([rankdata(p)/len(p) for p in test_components], axis=0)
cv_score(y, rank_oof, "Rank-avg all models")
# (not saved as a submission — just for diagnostic)

# ─────────────────────────────────────────────────────────────
# FINAL SUMMARY
# ─────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("TODAY'S SUBMISSIONS (slots 7–10)")
print("="*60)
for f in sorted(os.listdir(SUB_DIR)):
    if f.startswith("sub_0") or f.startswith("sub_1"):
        df = pd.read_csv(f"{SUB_DIR}/{f}")
        ponds = df["TargetF1"].sum()
        pmin  = df["TargetRAUC"].min()
        pmax  = df["TargetRAUC"].max()
        print(f"  {f:45s}  ponds={ponds} ({ponds/len(df)*100:.1f}%)  p=[{pmin:.3f},{pmax:.3f}]")
