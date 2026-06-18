import pandas as pd
import numpy as np

DATA_DIR = "d:/PROJECTS/geo-ai-aquaculture-pond-identification"

train = pd.read_csv(f"{DATA_DIR}/Train.csv")
test  = pd.read_csv(f"{DATA_DIR}/Test.csv")

print("=== SHAPES ===")
print("Train:", train.shape)
print("Test: ", test.shape)

print()
print("=== CLASS BALANCE ===")
vc = train["label"].value_counts()
print(vc)
pond_rate = train["label"].mean() * 100
print(f"Pond rate: {pond_rate:.2f}%")
imbalance_ratio = (train["label"] == 0).sum() / (train["label"] == 1).sum()
print(f"Imbalance ratio (neg:pos): {imbalance_ratio:.2f}:1")

print()
print("=== MISSING VALUES ===")
print("Train NaN total:", train.isnull().sum().sum())
print("Test  NaN total:", test.isnull().sum().sum())
nan_by_col = train.isnull().sum()
print("Cols with NaN (train):", (nan_by_col > 0).sum())

print()
print("=== FEATURE COLUMN COUNT ===")
feat_cols = [c for c in train.columns if c not in ["ID","lon","lat","label"]]
print("Feature columns:", len(feat_cols))
print("First 5:", feat_cols[:5])
print("Last 5:", feat_cols[-5:])

print()
print("=== FEATURE STATS BY CLASS ===")
X_pond = train[train["label"] == 1][feat_cols]
X_other = train[train["label"] == 0][feat_cols]

# Compare means for key bands across all months
key_bands = ["VH", "VV", "NDVI_proxy", "NDWI_proxy"]
print("--- Mean VH by class (all 12 months) ---")
vh_cols = [c for c in feat_cols if c.startswith("VH_")]
print("Pond  VH mean:", X_pond[vh_cols].values.mean().round(3))
print("Other VH mean:", X_other[vh_cols].values.mean().round(3))

print()
print("--- Mean VV by class (all 12 months) ---")
vv_cols = [c for c in feat_cols if c.startswith("VV_")]
print("Pond  VV mean:", X_pond[vv_cols].values.mean().round(3))
print("Other VV mean:", X_other[vv_cols].values.mean().round(3))

print()
print("--- Mean NIR by class (all 12 months) ---")
nir_cols = [c for c in feat_cols if c.startswith("nir_")]
print("Pond  NIR mean:", X_pond[nir_cols].values.mean().round(1))
print("Other NIR mean:", X_other[nir_cols].values.mean().round(1))

print()
print("--- Mean blue by class (all 12 months) ---")
blue_cols = [c for c in feat_cols if c.startswith("blue_")]
print("Pond  blue mean:", X_pond[blue_cols].values.mean().round(1))
print("Other blue mean:", X_other[blue_cols].values.mean().round(1))

# Quick NDWI calculation
print()
print("=== QUICK NDWI PROXY (green-nir)/(green+nir) ===")
ndwi_pond_vals = []
ndwi_other_vals = []
for m in range(1, 13):
    sfx = f"_{m:02d}"
    pond_ndwi  = (train.loc[train["label"]==1, f"green{sfx}"] - train.loc[train["label"]==1, f"nir{sfx}"]) / \
                 (train.loc[train["label"]==1, f"green{sfx}"] + train.loc[train["label"]==1, f"nir{sfx}"] + 1e-9)
    other_ndwi = (train.loc[train["label"]==0, f"green{sfx}"] - train.loc[train["label"]==0, f"nir{sfx}"]) / \
                 (train.loc[train["label"]==0, f"green{sfx}"] + train.loc[train["label"]==0, f"nir{sfx}"] + 1e-9)
    ndwi_pond_vals.append(pond_ndwi.mean())
    ndwi_other_vals.append(other_ndwi.mean())

print(f"Pond  mean NDWI across 12 months: {np.mean(ndwi_pond_vals):.4f}")
print(f"Other mean NDWI across 12 months: {np.mean(ndwi_other_vals):.4f}")

print()
print("=== TEMPORAL STABILITY (std across 12 months) ===")
vh_std_pond  = X_pond[vh_cols].std(axis=1).mean()
vh_std_other = X_other[vh_cols].std(axis=1).mean()
print(f"Pond  VH temporal std (mean across samples): {vh_std_pond:.4f}")
print(f"Other VH temporal std (mean across samples): {vh_std_other:.4f}")

nir_std_pond  = X_pond[nir_cols].std(axis=1).mean()
nir_std_other = X_other[nir_cols].std(axis=1).mean()
print(f"Pond  NIR temporal std: {nir_std_pond:.2f}")
print(f"Other NIR temporal std: {nir_std_other:.2f}")

print()
print("=== LON/LAT RANGES ===")
print(f"Train lon: [{train['lon'].min():.4f}, {train['lon'].max():.4f}]")
print(f"Train lat: [{train['lat'].min():.4f}, {train['lat'].max():.4f}]")
print(f"Test  lon: [{test['lon'].min():.4f}, {test['lon'].max():.4f}]")
print(f"Test  lat: [{test['lat'].min():.4f}, {test['lat'].max():.4f}]")
