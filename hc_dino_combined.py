#!/usr/bin/env python3
"""
Evaluate combined HC + DINOv2 ROI / Full features (pre-detection).

Key alignment:
- cache_handcrafted.pkl  → fold-concatenated order (argsort(img_to_fold))
- cache_dinov2_roi.pkl   → dataset order (0..N-1)
- cache_improved_features.pkl ious / conf → dataset order
- fold_indices           → dict {fold: {train, test}} with dataset-order indices

Fix: reindex HC into dataset order before evaluating.
"""
import joblib
import numpy as np
from pathlib import Path
from sklearn.base import clone
from sklearn.linear_model import RidgeCV
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import r2_score
from scipy.stats import spearmanr

try:
    from xgboost import XGBRegressor
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

SEED    = 42
N_FOLDS = 5
PCA_DIM = 256

def make_models():
    m = {
        "Ridge": RidgeCV(alphas=[0.01, 0.1, 1, 10, 100, 1000]),
        "RF":    RandomForestRegressor(n_estimators=300, random_state=SEED, n_jobs=-1),
        "GBT":   GradientBoostingRegressor(n_estimators=100, random_state=SEED),
    }
    if HAS_XGB:
        m["XGB"] = XGBRegressor(n_estimators=300, random_state=SEED, n_jobs=-1, verbosity=0)
    return m

def oof_eval(X, y, fold_indices, label, pca_on_dino_cols=None):
    print(f"\n    [{label}]  X={X.shape}")
    for name, base in make_models().items():
        oof = np.zeros(len(y))
        for fold in range(N_FOLDS):
            tr_idx = fold_indices[fold]['train']
            te_idx = fold_indices[fold]['test']
            Xtr, Xte = X[tr_idx].copy(), X[te_idx].copy()

            if pca_on_dino_cols is not None:
                s, e = pca_on_dino_cols
                sc_h = StandardScaler()
                Xtr_h = sc_h.fit_transform(Xtr[:, :s])
                Xte_h = sc_h.transform(Xte[:, :s])
                sc_d = StandardScaler()
                Xtr_d = sc_d.fit_transform(Xtr[:, s:e])
                Xte_d = sc_d.transform(Xte[:, s:e])
                pca = PCA(n_components=PCA_DIM, random_state=SEED)
                Xtr_d = pca.fit_transform(Xtr_d)
                Xte_d = pca.transform(Xte_d)
                Xtr_fold = np.concatenate([Xtr_h, Xtr_d], axis=1)
                Xte_fold = np.concatenate([Xte_h, Xte_d], axis=1)
            else:
                sc = StandardScaler()
                Xtr_fold = sc.fit_transform(Xtr)
                Xte_fold = sc.transform(Xte)

            m = clone(base)
            m.fit(Xtr_fold, y[tr_idx])
            oof[te_idx] = m.predict(Xte_fold)

        r2  = r2_score(y, oof)
        rho = spearmanr(y, oof).statistic
        print(f"      {name:<6s}  R²={r2:+.3f}  ρ={rho:.3f}")


def run_dataset(base_path, ds_name):
    base = Path(base_path)
    print(f"\n{'='*60}")
    print(f"  Dataset: {ds_name}")
    print(f"{'='*60}")

    imp     = joblib.load(base / "cache_improved_features.pkl")
    hc_list = joblib.load(base / "cache_handcrafted.pkl")
    dino    = joblib.load(base / "cache_dinov2_roi.pkl")

    ious         = np.array(imp["ious"])       # dataset order
    fold_indices = imp["fold_indices"]          # {fold: {train, test}} dataset indices
    img_to_fold  = np.array(imp["img_to_fold"]) # img_to_fold[i] = fold of dataset sample i
    N = len(ious)

    # HC is in fold-concatenated order: hc_list[j] = feature of dataset sample fold_concat_order[j]
    fold_concat_order = np.argsort(img_to_fold, kind='stable')
    hc_keys = sorted(hc_list[0].keys())
    X_hc_foldconcat = np.array([[d[k] for k in hc_keys] for d in hc_list])  # (N, 148) fold-concat order
    # Reindex into dataset order
    X_hc = np.empty_like(X_hc_foldconcat)
    X_hc[fold_concat_order] = X_hc_foldconcat
    print(f"  HC reindexed to dataset order: {X_hc.shape}")

    # DINOv2: dataset order
    emb_roi  = np.array(dino["embeddings_roi"])    # (N, 768)
    emb_full = np.array(dino["embeddings_full"])   # (N, 768)
    print(f"  DINOv2 ROI={emb_roi.shape}  Full={emb_full.shape}")

    # Sanity: HC only — expect RF≈0.191 CA / ≈0.297 Glass
    print(f"\n  SANITY: HC-only (expect RF≈0.191 CA, ≈0.297 Glass)")
    oof_eval(X_hc, ious, fold_indices, "HC only (148-d)")

    # Combined
    hc_dim = X_hc.shape[1]
    X_roi  = np.concatenate([X_hc, emb_roi],  axis=1)
    X_full = np.concatenate([X_hc, emb_full], axis=1)

    oof_eval(X_roi,  ious, fold_indices,
             f"HC + DINOv2 ROI  ({hc_dim}+768 → {hc_dim+PCA_DIM}-d after PCA)",
             pca_on_dino_cols=(hc_dim, hc_dim + 768))
    oof_eval(X_full, ious, fold_indices,
             f"HC + DINOv2 Full ({hc_dim}+768 → {hc_dim+PCA_DIM}-d after PCA)",
             pca_on_dino_cols=(hc_dim, hc_dim + 768))


if __name__ == "__main__":
    DATASETS = {
        "CA":    "/home/cesar/MFP/outputs_5fold_ca",
        "Glass": "/home/cesar/MFP/outputs_5fold_glass",
    }
    for name, path in DATASETS.items():
        run_dataset(path, name)
    print("\n\nDone.")
