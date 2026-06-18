import pandas as pd
import os

ref = pd.read_csv("SampleSubmission.csv")
sub_dir = "submissions"

print("=== VALIDATION: slots 7-10 ===")
new_files = [f for f in sorted(os.listdir(sub_dir))
             if f.startswith("sub_0") or f.startswith("sub_1")]

for f in new_files:
    df  = pd.read_csv(f"{sub_dir}/{f}")
    cols_ok  = list(df.columns) == ["ID", "TargetF1", "TargetRAUC"]
    rows_ok  = len(df) == len(ref)
    ids_ok   = (df["ID"].values == ref["ID"].values).all()
    bin_ok   = df["TargetF1"].isin([0, 1]).all()
    prob_ok  = ((df["TargetRAUC"] >= 0) & (df["TargetRAUC"] <= 1)).all()
    status   = "OK" if all([cols_ok, rows_ok, ids_ok, bin_ok, prob_ok]) else "FAIL"
    ponds    = df["TargetF1"].sum()
    print(f"  [{status}] {f}  rows={len(df)}  ponds={ponds} ({ponds/len(df)*100:.1f}%)")

print()
print("=== FULL SUBMISSION ROSTER (all 10 today) ===")
all_files = sorted(os.listdir(sub_dir))
for f in all_files:
    print(f"  {f}")
print(f"\nTotal ready: {len(all_files)} / 10 daily slots")
