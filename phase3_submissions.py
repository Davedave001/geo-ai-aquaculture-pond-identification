"""
Phase 3 Submissions — Day 2 slots 11-20
Sub 11: Optuna-tuned LightGBM  (temporal-only features)
Sub 12: Optuna-tuned LightGBM  (full engineered features)
Sub 13: LightGBM DART boosting (dropout regularisation, temporal features)
Sub 14: Extra Trees             (full engineered features)
Sub 15: Pseudo-labeling         (retrain on high-confidence test predictions)
Sub 16: LightGBM slow learner  (lr=0.005, 5000 trees, temporal features)
Sub 17: Optuna-tuned XGBoost   (temporal features)
Sub 18: Updated stacking        (meta-learner over all Optuna-tuned models)
Sub 19: Weighted rank ensemble  (weighted by OOF CV score)
Sub 20: Optuna-tuned CatBoost  (temporal features)
"""
import os, warnings
import numpy as np
import pandas as pd
import optuna
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import f1_score, roc_auc_score
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)
np.random.seed(42)

DATA_DIR = "d:/PROJECTS/geo-ai-aquaculture-pond-identification"
SUB_DIR  = f"{DATA_DIR}/submissions"
os.makedirs(SUB_DIR, exist_ok=True)

# ─────────────────────────────────────────────────────────────
# 1. LOAD DATA & REBUILD FEATURE PIPELINE
# ─────────────────────────────────────────────────────────────
train = pd.read_csv(f"{DATA_DIR}/Train.csv")
test  = pd.read_csv(f"{DATA_DIR}/Test.csv")
y     = train["label"].values


def add_spectral_indices(df):
    df = df.copy()
    for m in range(1, 13):
        s = f"_{m:02d}"
        nir   = df[f"nir{s}"].clip(lower=1);   red   = df[f"red{s}"].clip(lower=1)
        green = df[f"green{s}"].clip(lower=1);  blue  = df[f"blue{s}"].clip(lower=1)
        swir1 = df[f"swir1{s}"].clip(lower=1);  swir2 = df[f"swir2{s}"].clip(lower=1)
        nira  = df[f"nira{s}"].clip(lower=1);   re1   = df[f"re1{s}"].clip(lower=1)
        vh, vv = df[f"VH{s}"], df[f"VV{s}"]
        df[f"NDWI{s}"]      = (green-nir)/(green+nir)
        df[f"MNDWI{s}"]     = (green-swir1)/(green+swir1)
        df[f"AWEI{s}"]      = 4*(green-swir1)-(0.25*nir+2.75*swir2)
        df[f"NDPI{s}"]      = (nir-green)/(nir+green)
        df[f"NDVI{s}"]      = (nir-red)/(nir+red)
        df[f"EVI{s}"]       = 2.5*(nir-red)/(nir+6*red-7.5*blue+1).clip(lower=1e-9)
        df[f"RENDVI{s}"]    = (nira-re1)/(nira+re1)
        df[f"VH_VV_diff{s}"]= vh-vv
        vhl = 10**(vh/10); vvl = 10**(vv/10); den = (vhl+vvl).clip(lower=1e-9)
        df[f"RVI{s}"]       = 4*vhl/den
        df[f"SAR_NDI{s}"]   = (vvl-vhl)/den
        df[f"brightness{s}"]= (blue+green+red+nir)/4
        df[f"blue_ratio{s}"]= blue/(blue+green+red).clip(lower=1)
    return df


def add_temporal_stats(df):
    df = df.copy()
    bands = ["VH","VV","blue","green","nir","nira","re1","re2","re3","red","swir1","swir2",
             "NDWI","MNDWI","NDVI","AWEI","NDPI","RVI","SAR_NDI","EVI","RENDVI","VH_VV_diff","brightness"]
    for b in bands:
        cols = [f"{b}_{m:02d}" for m in range(1,13) if f"{b}_{m:02d}" in df.columns]
        if len(cols) < 2: continue
        arr = df[cols].values.astype(np.float64)
        df[f"{b}_mean"]  = arr.mean(1);  df[f"{b}_std"]   = arr.std(1)
        df[f"{b}_min"]   = arr.min(1);   df[f"{b}_max"]   = arr.max(1)
        df[f"{b}_range"] = arr.max(1)-arr.min(1)
        df[f"{b}_p10"]   = np.percentile(arr,10,1); df[f"{b}_p90"] = np.percentile(arr,90,1)
        df[f"{b}_cv"]    = arr.std(1)/(np.abs(arr.mean(1))+1e-9)
    return df


def add_seasonal_features(df):
    df = df.copy()
    seasons = {"Q1":[1,2,3],"Q2":[4,5,6],"Q3":[7,8,9],"Q4":[10,11,12]}
    for idx in ["NDWI","MNDWI","NDVI","AWEI","VH","VV","RVI"]:
        for sn, ms in seasons.items():
            cols = [f"{idx}_{m:02d}" for m in ms if f"{idx}_{m:02d}" in df.columns]
            if cols:
                df[f"{idx}_{sn}_mean"] = df[cols].mean(1)
                df[f"{idx}_{sn}_std"]  = df[cols].std(1)
    for idx in ["NDWI","NDVI","MNDWI","AWEI"]:
        c1,c2 = f"{idx}_Q3_mean", f"{idx}_Q1_mean"
        if c1 in df.columns and c2 in df.columns:
            df[f"{idx}_Q3_Q1_diff"] = df[c1]-df[c2]
    return df


def add_physical_signatures(df):
    df = df.copy()
    ndwi_c  = [f"NDWI_{m:02d}"  for m in range(1,13) if f"NDWI_{m:02d}"  in df.columns]
    mndwi_c = [f"MNDWI_{m:02d}" for m in range(1,13) if f"MNDWI_{m:02d}" in df.columns]
    awei_c  = [f"AWEI_{m:02d}"  for m in range(1,13) if f"AWEI_{m:02d}"  in df.columns]
    ndvi_c  = [f"NDVI_{m:02d}"  for m in range(1,13) if f"NDVI_{m:02d}"  in df.columns]
    vh_c    = [f"VH_{m:02d}"    for m in range(1,13)]
    vv_c    = [f"VV_{m:02d}"    for m in range(1,13)]
    vh_arr  = df[vh_c].values; vv_arr = df[vv_c].values
    df["water_persistence_NDWI"]  = (df[ndwi_c]  > 0).sum(1)/12
    df["water_persistence_MNDWI"] = (df[mndwi_c] > 0).sum(1)/12
    df["water_persistence_AWEI"]  = (df[awei_c]  > 0).sum(1)/12
    df["low_veg_months"]          = (df[ndvi_c]  < 0.2).sum(1)/12
    df["SAR_pond_score"]          = -(vh_arr.std(1)+vh_arr.mean(1))
    df["VH_VV_mean_diff"]         = vh_arr.mean(1)-vv_arr.mean(1)
    return df


print("Building feature sets...")
for df in [train, test]:
    pass  # will build inline

train_eng = add_physical_signatures(add_seasonal_features(add_temporal_stats(add_spectral_indices(train))))
test_eng  = add_physical_signatures(add_seasonal_features(add_temporal_stats(add_spectral_indices(test))))

all_eng_cols = [c for c in train_eng.columns if c not in ["ID","lon","lat","label"]]
month_sfxs   = {f"_{m:02d}" for m in range(1,13)}
temporal_cols = [c for c in all_eng_cols if not any(c.endswith(s) for s in month_sfxs)]

X_full         = train_eng[all_eng_cols].values.astype(np.float64)
X_test_full    = test_eng[all_eng_cols].values.astype(np.float64)
X_temp         = train_eng[temporal_cols].values.astype(np.float64)
X_test_temp    = test_eng[temporal_cols].values.astype(np.float64)

print(f"Full features: {len(all_eng_cols)}  |  Temporal features: {len(temporal_cols)}")

# ─────────────────────────────────────────────────────────────
# 2. HELPERS
# ─────────────────────────────────────────────────────────────
SKF = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

def challenge_score(y_true, proba):
    f1  = f1_score(y_true, (proba >= 0.5).astype(int))
    auc = roc_auc_score(y_true, proba)
    return 0.6*f1 + 0.4*auc

def cv_score(y_true, proba, label=""):
    f1  = f1_score(y_true, (proba >= 0.5).astype(int))
    auc = roc_auc_score(y_true, proba)
    wt  = 0.6*f1 + 0.4*auc
    print(f"  {label:42s} F1={f1:.4f}  AUC={auc:.4f}  W={wt:.4f}")
    return f1, auc, wt

def make_sub(test_df, proba, fname):
    pd.DataFrame({
        "ID": test_df["ID"],
        "TargetF1":   (proba >= 0.5).astype(int),
        "TargetRAUC": proba.round(6),
    }).to_csv(f"{SUB_DIR}/{fname}", index=False)
    ponds = (proba >= 0.5).sum()
    print(f"  Saved {fname}  ponds={ponds} ({ponds/len(proba)*100:.1f}%)")

def lgbm_cv(X_tr, y_tr, X_te, params, tag=""):
    oof = np.zeros(len(y_tr)); pred = np.zeros(len(X_te))
    for k,(tri,vali) in enumerate(SKF.split(X_tr,y_tr)):
        m = lgb.LGBMClassifier(**params)
        m.fit(X_tr[tri],y_tr[tri],eval_set=[(X_tr[vali],y_tr[vali])],
              callbacks=[lgb.early_stopping(150,verbose=False),lgb.log_evaluation(-1)])
        oof[vali] = m.predict_proba(X_tr[vali])[:,1]
        pred     += m.predict_proba(X_te)[:,1]/SKF.n_splits
        fi = f1_score(y_tr[vali],(oof[vali]>=0.5).astype(int))
        ai = roc_auc_score(y_tr[vali],oof[vali])
        print(f"    Fold {k+1}: F1={fi:.4f} AUC={ai:.4f} trees={m.best_iteration_}")
    cv_score(y_tr,oof,tag)
    return oof, pred

BASE_LGBM = dict(objective="binary",metric=["binary_logloss","auc"],
                 n_estimators=2000,learning_rate=0.02,num_leaves=63,
                 min_child_samples=10,feature_fraction=0.8,bagging_fraction=0.8,
                 bagging_freq=5,reg_alpha=0.1,reg_lambda=0.1,
                 random_state=42,n_jobs=-1,verbose=-1)

# ─────────────────────────────────────────────────────────────
# SUB 11 — Optuna-tuned LightGBM on temporal features
# ─────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("SUB 11: Optuna-tuned LightGBM — temporal features (40 trials)")
print("="*60)

def lgbm_optuna_objective(trial, X, y):
    params = dict(
        objective="binary", metric="binary_logloss",
        n_estimators=2000,
        learning_rate   = trial.suggest_float("lr",       0.005, 0.1,  log=True),
        num_leaves      = trial.suggest_int("num_leaves", 15,    127),
        min_child_samples=trial.suggest_int("min_child",  5,     50),
        feature_fraction= trial.suggest_float("feat_frac",0.5,   1.0),
        bagging_fraction= trial.suggest_float("bag_frac", 0.5,   1.0),
        bagging_freq    = 5,
        reg_alpha       = trial.suggest_float("alpha",    1e-3,  10,   log=True),
        reg_lambda      = trial.suggest_float("lambda",   1e-3,  10,   log=True),
        random_state=42, n_jobs=-1, verbose=-1,
    )
    oof = np.zeros(len(y))
    for tri,vali in SKF.split(X,y):
        m = lgb.LGBMClassifier(**params)
        m.fit(X[tri],y[tri],eval_set=[(X[vali],y[vali])],
              callbacks=[lgb.early_stopping(100,verbose=False),lgb.log_evaluation(-1)])
        oof[vali] = m.predict_proba(X[vali])[:,1]
    return challenge_score(y, oof)

study11 = optuna.create_study(direction="maximize",
                              sampler=optuna.samplers.TPESampler(seed=42))
study11.optimize(lambda t: lgbm_optuna_objective(t, X_temp, y), n_trials=40, show_progress_bar=False)

best11 = study11.best_params
print(f"  Best params: {best11}")
print(f"  Best CV weighted: {study11.best_value:.4f}")

params11 = dict(objective="binary",metric=["binary_logloss","auc"],n_estimators=2000,
                learning_rate=best11["lr"],num_leaves=best11["num_leaves"],
                min_child_samples=best11["min_child"],feature_fraction=best11["feat_frac"],
                bagging_fraction=best11["bag_frac"],bagging_freq=5,
                reg_alpha=best11["alpha"],reg_lambda=best11["lambda"],
                random_state=42,n_jobs=-1,verbose=-1)
oof11, pred11 = lgbm_cv(X_temp, y, X_test_temp, params11, "LGBM Optuna (temporal)")
make_sub(test, pred11, "sub_11_lgbm_optuna_temporal.csv")


# ─────────────────────────────────────────────────────────────
# SUB 12 — Optuna-tuned LightGBM on full engineered features
# ─────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("SUB 12: Optuna-tuned LightGBM — full engineered features (40 trials)")
print("="*60)

study12 = optuna.create_study(direction="maximize",
                              sampler=optuna.samplers.TPESampler(seed=42))
study12.optimize(lambda t: lgbm_optuna_objective(t, X_full, y), n_trials=40, show_progress_bar=False)

best12 = study12.best_params
print(f"  Best params: {best12}")
print(f"  Best CV weighted: {study12.best_value:.4f}")

params12 = dict(objective="binary",metric=["binary_logloss","auc"],n_estimators=2000,
                learning_rate=best12["lr"],num_leaves=best12["num_leaves"],
                min_child_samples=best12["min_child"],feature_fraction=best12["feat_frac"],
                bagging_fraction=best12["bag_frac"],bagging_freq=5,
                reg_alpha=best12["alpha"],reg_lambda=best12["lambda"],
                random_state=42,n_jobs=-1,verbose=-1)
oof12, pred12 = lgbm_cv(X_full, y, X_test_full, params12, "LGBM Optuna (full eng)")
make_sub(test, pred12, "sub_12_lgbm_optuna_full.csv")


# ─────────────────────────────────────────────────────────────
# SUB 13 — LightGBM DART boosting (temporal features)
# ─────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("SUB 13: LightGBM DART — temporal features")
print("="*60)

# DART uses tree dropout: at each iteration some previously built trees
# are randomly dropped, forcing the model to not rely on any single tree.
# This prevents later trees from simply correcting early ones, which is
# the main source of overfitting in standard gradient boosting.
dart_params = dict(
    boosting_type="dart",
    objective="binary", metric=["binary_logloss","auc"],
    n_estimators=500,           # DART doesn't support early stopping; use fixed count
    learning_rate=0.05,
    num_leaves=63, min_child_samples=10,
    feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=5,
    drop_rate=0.1,              # 10% of trees dropped each iteration
    skip_drop=0.5,              # 50% chance to skip dropout (keeps training stable)
    max_drop=50,                # drop at most 50 trees per iteration
    reg_alpha=0.1, reg_lambda=0.1,
    random_state=42, n_jobs=-1, verbose=-1,
)

oof13 = np.zeros(len(y)); pred13 = np.zeros(len(X_test_temp))
for k,(tri,vali) in enumerate(SKF.split(X_temp,y)):
    m = lgb.LGBMClassifier(**dart_params)
    m.fit(X_temp[tri], y[tri])  # DART: no eval_set/early stopping
    oof13[vali] = m.predict_proba(X_temp[vali])[:,1]
    pred13     += m.predict_proba(X_test_temp)[:,1]/SKF.n_splits
    fi = f1_score(y[vali],(oof13[vali]>=0.5).astype(int))
    ai = roc_auc_score(y[vali],oof13[vali])
    print(f"    Fold {k+1}: F1={fi:.4f} AUC={ai:.4f}")
cv_score(y, oof13, "LGBM DART (temporal)")
make_sub(test, pred13, "sub_13_lgbm_dart_temporal.csv")


# ─────────────────────────────────────────────────────────────
# SUB 14 — Extra Trees (full engineered features)
# ─────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("SUB 14: Extra Trees — full engineered features")
print("="*60)

# Extra Trees randomises both the feature AND the split threshold at each node,
# making it more diverse than Random Forest and faster to train.
# That extra randomness acts as strong regularisation, useful when features > samples.
et = ExtraTreesClassifier(n_estimators=1000, min_samples_leaf=1,
                          max_features="sqrt", n_jobs=-1, random_state=42)
oof14 = cross_val_predict(et, X_full, y, cv=SKF, method="predict_proba")[:,1]
cv_score(y, oof14, "Extra Trees (full eng)")
et.fit(X_full, y)
pred14 = et.predict_proba(X_test_full)[:,1]
make_sub(test, pred14, "sub_14_extratrees_full.csv")


# ─────────────────────────────────────────────────────────────
# SUB 15 — Pseudo-labeling
# ─────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("SUB 15: Pseudo-labeling — augment training with confident test preds")
print("="*60)

# Load the best previous submission (stacking ensemble, sub_10)
stacking_preds = pd.read_csv(f"{SUB_DIR}/sub_10_stacking_ensemble.csv")
test_proba_stack = stacking_preds["TargetRAUC"].values

# Only label test samples where the model is very confident
high_conf_mask = (test_proba_stack > 0.85) | (test_proba_stack < 0.15)
pseudo_proba   = test_proba_stack[high_conf_mask]
pseudo_labels  = (pseudo_proba >= 0.5).astype(int)
pseudo_X       = X_test_temp[high_conf_mask]

print(f"  High-confidence test samples: {high_conf_mask.sum()} / {len(test_proba_stack)}")
print(f"    pseudo pond=1: {pseudo_labels.sum()}  pseudo other=0: {(pseudo_labels==0).sum()}")

# Augment training set
X_aug = np.vstack([X_temp, pseudo_X])
y_aug = np.concatenate([y, pseudo_labels])
print(f"  Augmented training: {len(y_aug)} samples (was {len(y)})")

# Retrain with Optuna-tuned params from Sub 11 (best temporal model)
oof15 = np.zeros(len(y))  # only evaluate OOF on original training labels
pred15 = np.zeros(len(X_test_temp))
# Use the best temporal params found by Optuna
for k,(tri,vali) in enumerate(SKF.split(X_temp, y)):
    # Map original indices into augmented dataset (pseudo samples always appended)
    n_orig = len(y)
    aug_tri = np.concatenate([tri, np.arange(n_orig, len(y_aug))])
    m = lgb.LGBMClassifier(**params11)
    m.fit(X_aug[aug_tri], y_aug[aug_tri],
          eval_set=[(X_aug[vali], y_aug[vali])],
          callbacks=[lgb.early_stopping(150,verbose=False),lgb.log_evaluation(-1)])
    oof15[vali] = m.predict_proba(X_temp[vali])[:,1]
    pred15     += m.predict_proba(X_test_temp)[:,1]/SKF.n_splits
    fi = f1_score(y[vali],(oof15[vali]>=0.5).astype(int))
    ai = roc_auc_score(y[vali],oof15[vali])
    print(f"    Fold {k+1}: F1={fi:.4f} AUC={ai:.4f} trees={m.best_iteration_}")

cv_score(y, oof15, "Pseudo-labeled LGBM (temporal)")
make_sub(test, pred15, "sub_15_pseudo_label_lgbm.csv")


# ─────────────────────────────────────────────────────────────
# SUB 16 — LightGBM very slow learner (lr=0.005, 5000 trees)
# ─────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("SUB 16: LightGBM slow learner — lr=0.005, n_est=5000, temporal")
print("="*60)

# Very low learning rate forces many shallow corrections, each explaining
# a tiny fraction of the residual. This is the most conservative gradient
# boosting configuration and often produces the best-calibrated probabilities.
slow_params = dict(objective="binary",metric=["binary_logloss","auc"],
                   n_estimators=5000, learning_rate=0.005,
                   num_leaves=31, min_child_samples=15,
                   feature_fraction=0.7, bagging_fraction=0.7, bagging_freq=5,
                   reg_alpha=0.5, reg_lambda=0.5,
                   random_state=42, n_jobs=-1, verbose=-1)
oof16, pred16 = lgbm_cv(X_temp, y, X_test_temp, slow_params, "LGBM slow (temporal)")
make_sub(test, pred16, "sub_16_lgbm_slow_temporal.csv")


# ─────────────────────────────────────────────────────────────
# SUB 17 — Optuna-tuned XGBoost on temporal features
# ─────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("SUB 17: Optuna-tuned XGBoost — temporal features (30 trials)")
print("="*60)

def xgb_optuna_objective(trial, X, y):
    params = dict(
        n_estimators     = 2000,
        learning_rate    = trial.suggest_float("lr",        0.005, 0.1,  log=True),
        max_depth        = trial.suggest_int("max_depth",   3,     9),
        min_child_weight = trial.suggest_int("min_cw",      1,     20),
        subsample        = trial.suggest_float("subsample",  0.5,   1.0),
        colsample_bytree = trial.suggest_float("col_tree",   0.5,   1.0),
        gamma            = trial.suggest_float("gamma",      0,     2.0),
        reg_alpha        = trial.suggest_float("alpha",      1e-3,  10,  log=True),
        reg_lambda       = trial.suggest_float("lambda",     1e-3,  10,  log=True),
        eval_metric="logloss", random_state=42, n_jobs=-1,
        verbosity=0, early_stopping_rounds=80,
    )
    oof = np.zeros(len(y))
    for tri,vali in SKF.split(X,y):
        m = xgb.XGBClassifier(**params)
        m.fit(X[tri],y[tri],eval_set=[(X[vali],y[vali])],verbose=False)
        oof[vali] = m.predict_proba(X[vali])[:,1]
    return challenge_score(y, oof)

study17 = optuna.create_study(direction="maximize",
                              sampler=optuna.samplers.TPESampler(seed=42))
study17.optimize(lambda t: xgb_optuna_objective(t, X_temp, y), n_trials=30, show_progress_bar=False)

best17 = study17.best_params
print(f"  Best params: {best17}")
print(f"  Best CV weighted: {study17.best_value:.4f}")

oof17 = np.zeros(len(y)); pred17 = np.zeros(len(X_test_temp))
for k,(tri,vali) in enumerate(SKF.split(X_temp,y)):
    m = xgb.XGBClassifier(n_estimators=2000,learning_rate=best17["lr"],
                           max_depth=best17["max_depth"],min_child_weight=best17["min_cw"],
                           subsample=best17["subsample"],colsample_bytree=best17["col_tree"],
                           gamma=best17["gamma"],reg_alpha=best17["alpha"],
                           reg_lambda=best17["lambda"],eval_metric="logloss",
                           random_state=42,n_jobs=-1,verbosity=0,early_stopping_rounds=80)
    m.fit(X_temp[tri],y[tri],eval_set=[(X_temp[vali],y[vali])],verbose=False)
    oof17[vali] = m.predict_proba(X_temp[vali])[:,1]
    pred17     += m.predict_proba(X_test_temp)[:,1]/SKF.n_splits
    fi = f1_score(y[vali],(oof17[vali]>=0.5).astype(int))
    ai = roc_auc_score(y[vali],oof17[vali])
    print(f"    Fold {k+1}: F1={fi:.4f} AUC={ai:.4f} trees={m.best_iteration}")
cv_score(y, oof17, "XGB Optuna (temporal)")
make_sub(test, pred17, "sub_17_xgb_optuna_temporal.csv")


# ─────────────────────────────────────────────────────────────
# SUB 18 — Updated stacking with all Optuna-tuned base models
# ─────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("SUB 18: Updated stacking — 8 Optuna-tuned base models")
print("="*60)

# Rebuild OOF for the two legacy raw models (needed for stacking)
raw_cols = [c for c in train.columns if c not in ["ID","lon","lat","label"]]
X_raw     = train[raw_cols].values.astype(np.float64)
X_test_raw= test[raw_cols].values.astype(np.float64)

scaler = StandardScaler()
X_raw_sc      = scaler.fit_transform(X_raw)
X_test_raw_sc = scaler.transform(X_test_raw)
lr = LogisticRegression(C=1.0, max_iter=2000, random_state=42)
oof_lr = cross_val_predict(lr, X_raw_sc, y, cv=SKF, method="predict_proba")[:,1]
lr.fit(X_raw_sc, y); pred_lr = lr.predict_proba(X_test_raw_sc)[:,1]

rf = RandomForestClassifier(n_estimators=500,min_samples_leaf=2,n_jobs=-1,random_state=42)
oof_rf = cross_val_predict(rf, X_raw, y, cv=SKF, method="predict_proba")[:,1]
rf.fit(X_raw, y); pred_rf = rf.predict_proba(X_test_raw)[:,1]

# CatBoost Optuna on temporal features
print("  CatBoost Optuna (20 trials)...")
def cat_optuna_objective(trial, X, y):
    params = dict(
        iterations      = 1000,
        learning_rate   = trial.suggest_float("lr",       0.005, 0.1,  log=True),
        depth           = trial.suggest_int("depth",      4,     10),
        l2_leaf_reg     = trial.suggest_float("l2",       1,     10),
        border_count    = trial.suggest_int("border",     64,    255),
        random_seed=42, verbose=0, eval_metric="AUC",
        use_best_model=True, early_stopping_rounds=80,
    )
    oof = np.zeros(len(y))
    for tri,vali in SKF.split(X,y):
        m = CatBoostClassifier(**params)
        m.fit(X[tri],y[tri],eval_set=(X[vali],y[vali]))
        oof[vali] = m.predict_proba(X[vali])[:,1]
    return challenge_score(y, oof)

study_cat = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=42))
study_cat.optimize(lambda t: cat_optuna_objective(t, X_temp, y), n_trials=20, show_progress_bar=False)
best_cat = study_cat.best_params
print(f"  CatBoost best params: {best_cat}")

oof_cat_opt = np.zeros(len(y)); pred_cat_opt = np.zeros(len(X_test_temp))
for k,(tri,vali) in enumerate(SKF.split(X_temp,y)):
    m = CatBoostClassifier(iterations=1000,learning_rate=best_cat["lr"],
                           depth=best_cat["depth"],l2_leaf_reg=best_cat["l2"],
                           border_count=best_cat["border"],random_seed=42,verbose=0,
                           eval_metric="AUC",use_best_model=True,early_stopping_rounds=80)
    m.fit(X_temp[tri],y[tri],eval_set=(X_temp[vali],y[vali]))
    oof_cat_opt[vali] = m.predict_proba(X_temp[vali])[:,1]
    pred_cat_opt     += m.predict_proba(X_test_temp)[:,1]/SKF.n_splits
cv_score(y, oof_cat_opt, "CatBoost Optuna (temporal)")

# Build 8-model meta-matrix
level0_oof  = [oof_lr, oof_rf, oof11, oof12, oof13, oof14, oof15, oof17, oof_cat_opt]
level0_pred = [pred_lr, pred_rf, pred11, pred12, pred13, pred14, pred15, pred17, pred_cat_opt]
names18     = ["LR_raw","RF_raw","LGBM_opt_temp","LGBM_opt_full",
               "LGBM_DART","ExtraTrees","PseudoLabel","XGB_opt_temp","CatBoost_opt"]

meta_train18 = np.column_stack(level0_oof)
meta_test18  = np.column_stack(level0_pred)
print(f"  Meta-matrix: train={meta_train18.shape}, test={meta_test18.shape}")

meta_sc = StandardScaler()
mt_sc   = meta_sc.fit_transform(meta_train18)
mte_sc  = meta_sc.transform(meta_test18)

best_wt18, best_C18, best_oof18 = -1, None, None
for C in [0.01, 0.05, 0.1, 0.5, 1.0]:
    meta_lr = LogisticRegression(C=C, max_iter=1000, random_state=42)
    oof_m = cross_val_predict(meta_lr, mt_sc, y, cv=SKF, method="predict_proba")[:,1]
    wt = challenge_score(y, oof_m)
    f1_= f1_score(y,(oof_m>=0.5).astype(int)); auc_=roc_auc_score(y,oof_m)
    print(f"  C={C:.2f}  F1={f1_:.4f}  AUC={auc_:.4f}  W={wt:.4f}")
    if wt > best_wt18:
        best_wt18, best_C18, best_oof18 = wt, C, oof_m

print(f"  Best C={best_C18}  Weighted={best_wt18:.4f}")
meta_final = LogisticRegression(C=best_C18, max_iter=1000, random_state=42)
meta_final.fit(mt_sc, y)
pred18 = meta_final.predict_proba(mte_sc)[:,1]
cv_score(y, best_oof18, "Updated stacking (8 models)")
make_sub(test, pred18, "sub_18_stacking_updated.csv")


# ─────────────────────────────────────────────────────────────
# SUB 19 — Weighted rank ensemble (weighted by OOF CV score)
# ─────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("SUB 19: Weighted rank ensemble")
print("="*60)

# Instead of equal-weight rank average, weight each model by its OOF weighted score.
# Better models get proportionally more influence.
oofs  = [oof_lr, oof_rf, oof11, oof12, oof13, oof16, oof17, oof_cat_opt]
preds = [pred_lr, pred_rf, pred11, pred12, pred13, pred16, pred17, pred_cat_opt]
names = ["LR_raw","RF_raw","LGBM_opt_temp","LGBM_opt_full",
         "LGBM_DART","LGBM_slow","XGB_opt_temp","CatBoost_opt"]

weights = []
for name, oof in zip(names, oofs):
    w = challenge_score(y, oof)
    weights.append(w)
    f1_=f1_score(y,(oof>=0.5).astype(int)); auc_=roc_auc_score(y,oof)
    print(f"  {name:28s}  W={w:.4f}  (F1={f1_:.4f} AUC={auc_:.4f})")

weights = np.array(weights)
weights = weights / weights.sum()   # normalise to sum=1
print(f"\n  Normalised weights: {dict(zip(names, weights.round(4)))}")

n = len(y)
ranked_oofs  = np.column_stack([rankdata(o)/n for o in oofs])
ranked_preds = np.column_stack([rankdata(p)/len(preds[0]) for p in preds])

oof19  = ranked_oofs  @ weights
pred19 = ranked_preds @ weights
cv_score(y, oof19, "Weighted rank ensemble")
make_sub(test, pred19, "sub_19_weighted_rank_ensemble.csv")


# ─────────────────────────────────────────────────────────────
# SUB 20 — Optuna-tuned CatBoost on temporal features (standalone)
# ─────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("SUB 20: Optuna-tuned CatBoost — temporal features (standalone)")
print("="*60)

# Full CV with best CatBoost params for a clean standalone submission
oof20 = oof_cat_opt.copy()   # already computed above in Sub 18
pred20 = pred_cat_opt.copy()
cv_score(y, oof20, "CatBoost Optuna (temporal) standalone")
make_sub(test, pred20, "sub_20_catboost_optuna_temporal.csv")

# ─────────────────────────────────────────────────────────────
# FINAL SCOREBOARD
# ─────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("PHASE 3 SCOREBOARD (OOF weighted = 0.6*F1 + 0.4*AUC)")
print("="*60)

results = [
    ("11","LGBM Optuna temporal",  oof11),
    ("12","LGBM Optuna full",      oof12),
    ("13","LGBM DART temporal",    oof13),
    ("14","Extra Trees full",       oof14),
    ("15","Pseudo-label LGBM",     oof15),
    ("16","LGBM slow temporal",    oof16),
    ("17","XGB Optuna temporal",   oof17),
    ("18","Updated stacking",      best_oof18),
    ("19","Weighted rank ens",     oof19),
    ("20","CatBoost Optuna temp",  oof20),
]

for sub_id, name, oof in sorted(results, key=lambda r: -challenge_score(y, r[2])):
    f1_=f1_score(y,(oof>=0.5).astype(int)); auc_=roc_auc_score(y,oof)
    wt_=0.6*f1_+0.4*auc_
    print(f"  Sub {sub_id}  {name:30s}  F1={f1_:.4f}  AUC={auc_:.4f}  W={wt_:.4f}")

print("\n  Files in submissions/:")
for f in sorted(os.listdir(SUB_DIR)):
    print(f"    {f}")
