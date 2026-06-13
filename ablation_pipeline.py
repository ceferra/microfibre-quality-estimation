#!/usr/bin/env python3
"""
Ablation: results for each pipeline stage, matching the timing table.
Stages:
  1. conf+CNN        (conf_* 11-d + cnn_pca 32-d = 43-d)   — 1 MRCNN pass
  2. conf+CNN+MT     (+ mt_*  12-d               = 55-d)   — 2 MRCNN passes
  3. conf+CNN+TTA    (+ tta_*  6-d               = 49-d)   — 5 MRCNN passes
  4. Full            (conf+CNN+MT+TTA = 61-d)              — 6 MRCNN passes
"""
import joblib
import numpy as np
from pathlib import Path
from sklearn.base import clone
from sklearn.linear_model import RidgeCV
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score
from scipy.stats import spearmanr

try:
    from xgboost import XGBRegressor
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

SEED    = 42
N_FOLDS = 5

def make_models():
    m = {
        "Ridge": RidgeCV(alphas=[0.01, 0.1, 1, 10, 100, 1000]),
        "RF":    RandomForestRegressor(n_estimators=300, random_state=SEED, n_jobs=-1),
        "GBT":   GradientBoostingRegressor(n_estimators=300, random_state=SEED),
    }
    if HAS_XGB:
        m["XGB"] = XGBRegressor(n_estimators=300, random_state=SEED, n_jobs=-1, verbosity=0)
    return m

def oof_predict(X, y, fold_indices):
    """fold_indices: dict {fold: {'train': array, 'test': array}} with dataset indices."""
    models = make_models()
    results = {}
    for name, base in models.items():
        oof = np.zeros(len(y))
        for fold in range(N_FOLDS):
            tr_idx = fold_indices[fold]['train']
            te_idx = fold_indices[fold]['test']
            sc = StandardScaler()
            Xtr = sc.fit_transform(X[tr_idx])
            Xte = sc.transform(X[te_idx])
            m = clone(base)
            m.fit(Xtr, y[tr_idx])
            oof[te_idx] = m.predict(Xte)
        r2  = r2_score(y, oof)
        rho = spearmanr(y, oof).statistic
        results[name] = (r2, rho)
    return results

def extract_feature_keys(d, prefix):
    return [k for k in sorted(d.keys()) if k.startswith(prefix)]

def run_dataset(base_path, ds_name):
    base = Path(base_path)
    print(f"\n{'='*65}")
    print(f"  Dataset: {ds_name}")
    print(f"{'='*65}")

    imp = joblib.load(base / "cache_improved_features.pkl")
    cnn = joblib.load(base / "cache_cnn_pca_clean.pkl")

    ious         = np.array(imp["ious"])           # (N,)
    fold_indices = imp["fold_indices"]              # dict {fold: {train, test}}
    conf_list    = imp["conf"]                      # list of N dicts (dataset order)
    cnn_pca      = np.array(cnn["cnn_pca"])         # (N, 32)
    N = len(ious)
    fold_sizes = [len(fold_indices[f]['test']) for f in range(N_FOLDS)]
    print(f"  N={N}  fold test sizes: {fold_sizes}  CNN={cnn_pca.shape}")

    sample       = conf_list[0]
    conf_keys    = extract_feature_keys(sample, "conf_")
    tta_keys     = extract_feature_keys(sample, "tta_")
    mt_keys      = extract_feature_keys(sample, "mt_")
    print(f"  conf_*: {len(conf_keys)}  tta_*: {len(tta_keys)}  mt_*: {len(mt_keys)}")

    def to_array(keys):
        return np.array([[d[k] for k in keys] for d in conf_list])

    X_conf = to_array(conf_keys)
    X_tta  = to_array(tta_keys)
    X_mt   = to_array(mt_keys)
    X_cnn  = cnn_pca

    stages = [
        ("conf+CNN       (43-d,  1 pass)",   np.concatenate([X_conf, X_cnn], axis=1)),
        ("conf+CNN+MT    (55-d,  2 passes)",  np.concatenate([X_conf, X_cnn, X_mt], axis=1)),
        ("conf+CNN+TTA   (49-d,  5 passes)",  np.concatenate([X_conf, X_cnn, X_tta], axis=1)),
        ("Full (all)     (61-d,  6 passes)",  np.concatenate([X_conf, X_cnn, X_tta, X_mt], axis=1)),
    ]

    all_results = {}
    for label, X in stages:
        res = oof_predict(X, ious, fold_indices)
        all_results[label] = res
        print(f"\n  {label}")
        for model, (r2, rho) in res.items():
            print(f"    {model:<6s}  R²={r2:+.3f}  ρ={rho:.3f}")

    return all_results


if __name__ == "__main__":
    DATASETS = {
        "CA":    "/home/cesar/MFP/outputs_5fold_ca",
        "Glass": "/home/cesar/MFP/outputs_5fold_glass",
    }
    all_ds = {}
    for name, path in DATASETS.items():
        all_ds[name] = run_dataset(path, name)

    import csv, sys
    writer = csv.writer(sys.stdout)
    writer.writerow(["dataset", "stage", "model", "R2", "rho"])
    for ds, stages in all_ds.items():
        for stage, models in stages.items():
            for model, (r2, rho) in models.items():
                writer.writerow([ds, stage.strip(), model, f"{r2:.4f}", f"{rho:.4f}"])

    print("\nDone.")
