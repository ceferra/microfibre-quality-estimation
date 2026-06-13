#!/usr/bin/env python3
"""
HC-only (148-d) true pre-detection evaluation, 4 models x 2 datasets.
Uses raw_scores cache (which has correct fold_indices) and hc cache (same order).
"""
import joblib, numpy as np, pickle
from sklearn.linear_model import RidgeCV
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score
from scipy.stats import spearmanr
import pandas as pd

try:
    from xgboost import XGBRegressor
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

SEED = 42

DATASETS = {
    "CA":    ("/home/cesar/MFP/outputs_5fold_ca/cache_raw_scores_clean.pkl",
              "/home/cesar/MFP/outputs_5fold_ca/cache_handcrafted.pkl"),
    "Glass": ("/home/cesar/MFP/outputs_5fold_glass/cache_raw_scores_clean.pkl",
              "/home/cesar/MFP/outputs_5fold_glass/cache_handcrafted.pkl"),
}

MODELS = {
    "Ridge": Pipeline([("sc", RobustScaler()),  ("m", RidgeCV(alphas=[0.01,0.1,1,10,100,1000]))]),
    "RF":    Pipeline([("sc", StandardScaler()), ("m", RandomForestRegressor(n_estimators=300, max_depth=12, random_state=SEED, n_jobs=-1))]),
    "GBT":   Pipeline([("sc", StandardScaler()), ("m", GradientBoostingRegressor(n_estimators=300, max_depth=5, learning_rate=0.05, subsample=0.8, random_state=SEED))]),
}
if HAS_XGB:
    from xgboost import XGBRegressor
    MODELS["XGB"] = Pipeline([("sc", StandardScaler()), ("m", XGBRegressor(n_estimators=400, max_depth=6, learning_rate=0.03, subsample=0.8, colsample_bytree=0.7, random_state=SEED, verbosity=0))])

for ds_name, (raw_path, hc_path) in DATASETS.items():
    raw = joblib.load(raw_path)
    hc  = joblib.load(hc_path)

    y  = np.array(raw["ious"])
    fi = raw["fold_indices"]

    df_hc = pd.DataFrame(hc)
    mask_cols = [c for c in df_hc.columns if c.startswith("mask_")]
    if mask_cols: df_hc = df_hc.drop(columns=mask_cols)
    X = df_hc.values.astype(np.float64)

    print(f"\n=== {ds_name}  N={len(y)}  features={X.shape[1]}  IoU mean={y.mean():.3f} ===")
    for name, mdl in MODELS.items():
        oof = np.full(len(y), np.nan)
        for fold in range(5):
            tr = fi[fold]["train"]; te = fi[fold]["test"]
            m = pickle.loads(pickle.dumps(mdl))
            m.fit(X[tr], y[tr])
            oof[te] = np.clip(m.predict(X[te]), 0, 1)
        r2  = r2_score(y, oof)
        rho = spearmanr(y, oof).statistic
        print(f"  {name:<6s}  R²={r2:+.3f}  ρ={rho:.3f}")

print("\nDone.")
