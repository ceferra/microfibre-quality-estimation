"""
Microfibre IoU Meta-Learner — Detectron2 Mask-RCNN edition
===========================================================
Same pipeline as the U-Net version but the segmentation step uses the
pre-trained Mask-RCNN weights from CA_final_model/ (5 cross-validation folds).

Pipeline:
  Image → Mask-RCNN (ensemble of 5 folds) → per-image IoU labels
        → Metafeature extractor → Meta-model → Predicted IoU

Steps:
  1. Load dataset (femartip/microfibres_CA_filter)
  2. Load pre-trained Detectron2 Mask-RCNN (ensemble of 5 folds) — NO training
  3. Run inference on every image → compute per-image IoU (GT labels for meta-model)
  4. Extract metafeatures (texture, intensity, edges, frequency, mask stats)
  5. Baselines — naive predictors to establish minimum bars
  6. Train meta-models (Random Forest, XGBoost, MLP)
  7. Evaluate: MAE, RMSE, R², Spearman ρ, MAPE, Within-5% accuracy, calibration
  8. Visualise and save all figures + results
"""

import os
import math
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import cv2
import torch

from datasets import load_dataset
from sklearn.base import BaseEstimator
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import cross_val_score, KFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern
from skimage.filters import sobel
from scipy.stats import spearmanr, skew, kurtosis as scipy_kurt
import xgboost as xgb
import joblib

warnings.filterwarnings('ignore')

# ── Detectron2 imports ────────────────────────────────────────────────────────
from detectron2.config import get_cfg
from detectron2.engine import DefaultPredictor
from detectron2.utils.logger import setup_logger
setup_logger()

# ── Configuration ─────────────────────────────────────────────────────────────
MODEL_DIR     = '/home/cesar/MFP/CA_final_model'    # folder with fold subdirs
N_FOLDS       = 5
SCORE_THRESH  = 0.3       # Mask-RCNN confidence threshold
IOU_THRESHOLD = 0.5       # mask binarisation threshold for IoU computation
VAL_SPLIT     = 0.2
SEED          = 42
DATASET_ID    = 'femartip/microfibres_CA_filter'
EPSILON       = 0.05
DEVICE        = 'cuda:0'

OUTPUT_DIR = '/home/cesar/MFP/outputs_d2'
os.makedirs(OUTPUT_DIR, exist_ok=True)

def savefig(name):
    path = os.path.join(OUTPUT_DIR, name)
    plt.savefig(path, dpi=120, bbox_inches='tight')
    plt.close()
    print(f'  [saved] {path}')


# ── 1. Load Dataset ───────────────────────────────────────────────────────────
print('\n=== Loading dataset ===')
dataset_hf = load_dataset(DATASET_ID)
ds = dataset_hf['train']
print(f'Total samples: {len(ds)}')


# ── 2. Decode masks ───────────────────────────────────────────────────────────
def polygons_to_mask(example):
    img = np.array(example['image'])
    h, w = img.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    try:
        for poly in example['mask']['polygons']['points']:
            pts = np.array(poly, np.int32).reshape(-1, 2)
            cv2.fillPoly(mask, [pts], 1)
    except (KeyError, TypeError):
        pass
    return img, mask


print('Decoding dataset...')
raw_images, raw_masks = [], []
for ex in ds:
    img, msk = polygons_to_mask(ex)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    elif img.shape[2] == 4:
        img = img[:, :, :3]
    raw_images.append(img)
    raw_masks.append(msk)
print(f'Loaded {len(raw_images)} image-mask pairs.')

# Train/val split (same seed as U-Net script for reproducibility)
n = len(raw_images)
indices   = np.random.default_rng(SEED).permutation(n)
n_val     = int(n * VAL_SPLIT)
val_idx   = indices[:n_val]
train_idx = indices[n_val:]


# ── 3. Build Detectron2 predictors (one per fold) ────────────────────────────
def build_predictor(fold_idx):
    cfg = get_cfg()
    cfg_path = os.path.join(MODEL_DIR, f'config_0_{fold_idx}.yaml')
    if not os.path.exists(cfg_path):
        cfg_path = os.path.join(MODEL_DIR, 'config.yaml')
    cfg.merge_from_file(cfg_path)
    cfg.MODEL.WEIGHTS = os.path.join(MODEL_DIR, str(fold_idx),
                                     f'model_final0_{fold_idx}.pth')
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = SCORE_THRESH
    cfg.MODEL.DEVICE = DEVICE
    cfg.freeze()
    return DefaultPredictor(cfg)


print('\n=== Loading Mask-RCNN predictors ===')
predictors = []
for fold in range(N_FOLDS):
    print(f'  Loading fold {fold}...')
    predictors.append(build_predictor(fold))
print(f'Loaded {len(predictors)} fold predictors.')


# ── 4. Inference helpers ──────────────────────────────────────────────────────
def predict_mask_ensemble(img_rgb):
    """
    Run all fold predictors on a single image and return a soft-averaged
    binary mask (pixels predicted positive in majority of folds).
    img_rgb: HxWx3 uint8 numpy array (RGB).
    Returns: binary mask HxW uint8.
    """
    h, w = img_rgb.shape[:2]
    # Detectron2 expects BGR
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    vote_map = np.zeros((h, w), dtype=np.float32)

    for predictor in predictors:
        with torch.no_grad():
            out = predictor(img_bgr)
        instances = out['instances'].to('cpu')
        if len(instances) == 0:
            continue
        masks = instances.pred_masks.numpy()   # (N, H, W) bool
        # Merge all instance masks (union)
        fold_mask = masks.any(axis=0).astype(np.float32)
        vote_map += fold_mask

    # Majority vote: positive if >50% of folds agree
    binary = (vote_map > (N_FOLDS / 2)).astype(np.uint8)
    return binary


def compute_iou(y_true, y_pred_mask):
    intersection = np.logical_and(y_true, y_pred_mask).sum()
    union        = np.logical_or(y_true,  y_pred_mask).sum()
    return 1.0 if union == 0 else float(intersection) / float(union)


print('\n=== Computing per-image IoU for ALL samples (ensemble inference) ===')
all_ious      = []
all_pred_masks = []
for i, (img, msk) in enumerate(zip(raw_images, raw_masks)):
    if i % 50 == 0:
        print(f'  {i}/{len(raw_images)}...')
    pred_mask = predict_mask_ensemble(img)
    iou = compute_iou(msk, pred_mask)
    all_ious.append(iou)
    all_pred_masks.append(pred_mask)

all_ious = np.array(all_ious)
print(f'IoU  mean={all_ious.mean():.3f}  std={all_ious.std():.3f}  '
      f'min={all_ious.min():.3f}  max={all_ious.max():.3f}')

# IoU distribution
plt.figure(figsize=(8, 3))
plt.hist(all_ious, bins=30, edgecolor='k')
plt.xlabel('IoU'); plt.ylabel('Count')
plt.title('Distribution of per-image IoU scores (Mask-RCNN ensemble)')
plt.tight_layout()
savefig('02_iou_distribution.png')

# Mask overlay grid
fig, axes = plt.subplots(3, 3, figsize=(11, 11))
sample_indices = np.linspace(0, len(raw_images)-1, 9, dtype=int)
for ax, i in zip(axes.flat, sample_indices):
    overlay = raw_images[i].copy()
    overlay[raw_masks[i] == 1]     = [255, 0, 0]   # GT mask: red
    overlay[all_pred_masks[i] == 1] = np.clip(
        overlay[all_pred_masks[i] == 1].astype(int) + [0, 80, 0], 0, 255).astype(np.uint8)
    ax.imshow(overlay)
    ax.set_title(f'idx={i}  IoU={all_ious[i]:.3f}', fontsize=8)
    ax.axis('off')
plt.suptitle('Red=GT mask  Green tint=Mask-RCNN prediction', fontsize=11)
plt.tight_layout()
savefig('03_mask_overlay_grid.png')


# ── 5. Metafeature Extraction ─────────────────────────────────────────────────
def extract_intensity_features(gray):
    flat = gray.flatten().astype(np.float32)
    return {
        'int_mean':  float(flat.mean()),
        'int_std':   float(flat.std()),
        'int_p5':    float(np.percentile(flat,  5)),
        'int_p25':   float(np.percentile(flat, 25)),
        'int_p50':   float(np.percentile(flat, 50)),
        'int_p75':   float(np.percentile(flat, 75)),
        'int_p95':   float(np.percentile(flat, 95)),
        'int_skew':  float(skew(flat)),
        'int_kurt':  float(scipy_kurt(flat)),
        'int_range': float(flat.max() - flat.min()),
    }


def extract_glcm_features(gray):
    g64  = (gray // 4).astype(np.uint8)
    glcm = graycomatrix(g64, distances=[1, 3],
                        angles=[0, np.pi/4, np.pi/2, 3*np.pi/4],
                        levels=64, symmetric=True, normed=True)
    feats = {}
    for prop in ['contrast', 'dissimilarity', 'homogeneity', 'energy', 'correlation']:
        vals = graycoprops(glcm, prop).flatten()
        feats[f'glcm_{prop}_mean'] = float(vals.mean())
        feats[f'glcm_{prop}_std']  = float(vals.std())
    return feats


def extract_lbp_features(gray, n_points=24, radius=3, n_bins=32):
    lbp  = local_binary_pattern(gray, n_points, radius, method='uniform')
    hist, _ = np.histogram(lbp.ravel(), bins=n_bins,
                           range=(0, n_points + 2), density=True)
    return {f'lbp_{i}': float(v) for i, v in enumerate(hist)}


def extract_edge_features(gray):
    edge = sobel(gray.astype(np.float32) / 255.0).flatten()
    return {
        'edge_mean':  float(edge.mean()),
        'edge_std':   float(edge.std()),
        'edge_ratio': float((edge > 0.05).mean()),
        'edge_p75':   float(np.percentile(edge, 75)),
        'edge_p95':   float(np.percentile(edge, 95)),
    }


def extract_fft_features(gray):
    mag   = np.abs(np.fft.fftshift(np.fft.fft2(gray.astype(np.float32)))) ** 2
    h, w  = mag.shape
    cy, cx = h // 2, w // 2
    Y, X  = np.ogrid[:h, :w]
    dist  = np.sqrt((Y - cy)**2 + (X - cx)**2)
    r_max = min(cy, cx)
    low   = mag[dist < 0.1 * r_max].sum()
    mid   = mag[(dist >= 0.1 * r_max) & (dist < 0.5 * r_max)].sum()
    high  = mag[dist >= 0.5 * r_max].sum()
    total = low + mid + high + 1e-9
    return {
        'fft_low_ratio':  float(low  / total),
        'fft_mid_ratio':  float(mid  / total),
        'fft_high_ratio': float(high / total),
        'fft_log_energy': float(np.log1p(total)),
    }


def extract_mask_features(mask):
    feats = {'mask_pos_ratio': float(mask.mean())}
    rows, cols = np.any(mask, axis=1), np.any(mask, axis=0)
    if rows.any():
        rmin, rmax = np.where(rows)[0][[0, -1]]
        cmin, cmax = np.where(cols)[0][[0, -1]]
        h, w = rmax - rmin + 1, cmax - cmin + 1
        feats['mask_bbox_aspect']     = float(h / (w + 1e-9))
        feats['mask_bbox_area_ratio'] = float(h * w / (mask.shape[0] * mask.shape[1]))
    else:
        feats['mask_bbox_aspect']     = 0.0
        feats['mask_bbox_area_ratio'] = 0.0
    return feats


def extract_all_features(img_rgb, mask):
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    feat = {}
    feat.update(extract_intensity_features(gray))
    feat.update(extract_glcm_features(gray))
    feat.update(extract_lbp_features(gray))
    feat.update(extract_edge_features(gray))
    feat.update(extract_fft_features(gray))
    feat.update(extract_mask_features(mask))
    return feat


print('\n=== Extracting metafeatures ===')
X_meta = pd.DataFrame([extract_all_features(img, msk)
                        for img, msk in zip(raw_images, raw_masks)])
y_meta = all_ious
print(f'Feature matrix: {X_meta.shape}')


# ── 6. Train / Val Split ──────────────────────────────────────────────────────
X_tr = X_meta.iloc[train_idx].values
y_tr = y_meta[train_idx]
X_vl = X_meta.iloc[val_idx].values
y_vl = y_meta[val_idx]
print(f'Meta-train: {X_tr.shape[0]}   Meta-val: {X_vl.shape[0]}')


# ── 7. Metrics ────────────────────────────────────────────────────────────────
def compute_metrics(y_true, y_pred, epsilon=EPSILON):
    mae   = mean_absolute_error(y_true, y_pred)
    rmse  = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2    = r2_score(y_true, y_pred)
    rho, _= spearmanr(y_true, y_pred)
    nz    = y_true != 0
    mape  = float(np.mean(np.abs((y_true[nz] - y_pred[nz]) / y_true[nz])) * 100) if nz.any() else float('nan')
    w_eps = float(np.mean(np.abs(y_true - y_pred) <= epsilon) * 100)
    return dict(MAE=mae, RMSE=rmse, R2=r2, Spearman=float(rho), MAPE=mape, WithinEps=w_eps)


# ── 8. Baselines ──────────────────────────────────────────────────────────────
class RandomIntervalPredictor(BaseEstimator):
    def fit(self, X, y):
        self.lo_, self.hi_ = float(y.min()), float(y.max())
        return self
    def predict(self, X):
        rng = np.random.default_rng(SEED)
        return rng.uniform(self.lo_, self.hi_, size=len(X))


baselines = {
    'Mean predictor':    DummyRegressor(strategy='mean'),
    'Median predictor':  DummyRegressor(strategy='median'),
    'Random predictor':  RandomIntervalPredictor(),
    'Linear Regression': Pipeline([('sc', StandardScaler()), ('m', LinearRegression())]),
    'Ridge Regression':  Pipeline([('sc', StandardScaler()), ('m', Ridge(alpha=1.0))]),
}

print('\n=== Baselines ===')
header = f"{'Model':<22} {'MAE':>7} {'RMSE':>7} {'R2':>7} {'Spearman':>10} {'MAPE%':>8} {'Within5%':>10}"
print(header); print('-' * len(header))
baseline_results = {}
for name, mdl in baselines.items():
    mdl.fit(X_tr, y_tr)
    y_pred = mdl.predict(X_vl)
    m = compute_metrics(y_vl, y_pred)
    baseline_results[name] = {'y_pred': y_pred, **m}
    print(f"{name:<22} {m['MAE']:7.4f} {m['RMSE']:7.4f} {m['R2']:7.4f} "
          f"{m['Spearman']:10.4f} {m['MAPE']:8.2f} {m['WithinEps']:10.1f}")


# ── 9. Meta-Models ────────────────────────────────────────────────────────────
meta_models = {
    'Random Forest': Pipeline([
        ('sc', StandardScaler()),
        ('m',  RandomForestRegressor(n_estimators=200, max_depth=10,
                                     random_state=SEED, n_jobs=-1))
    ]),
    'XGBoost': Pipeline([
        ('sc', StandardScaler()),
        ('m',  xgb.XGBRegressor(n_estimators=300, max_depth=5, learning_rate=0.05,
                                 subsample=0.8, colsample_bytree=0.8,
                                 random_state=SEED, verbosity=0))
    ]),
    'MLP': Pipeline([
        ('sc', StandardScaler()),
        ('m',  MLPRegressor(hidden_layer_sizes=(128, 64, 32), activation='relu',
                            max_iter=500, early_stopping=True, random_state=SEED))
    ]),
}

print('\n=== Meta-Models ===')
print(header); print('-' * len(header))
results = {}
for name, pipe in meta_models.items():
    pipe.fit(X_tr, y_tr)
    y_pred = pipe.predict(X_vl)
    m = compute_metrics(y_vl, y_pred)
    results[name] = {'y_pred': y_pred, **m}
    print(f"{name:<22} {m['MAE']:7.4f} {m['RMSE']:7.4f} {m['R2']:7.4f} "
          f"{m['Spearman']:10.4f} {m['MAPE']:8.2f} {m['WithinEps']:10.1f}")


# ── 10. Visualisations ────────────────────────────────────────────────────────
all_results    = {**baseline_results, **results}
baseline_names = list(baselines.keys())
model_names    = list(all_results.keys())
bar_colors     = ['#b0b0b0'] * len(baseline_names) + ['#2196F3', '#4CAF50', '#FF5722']

df_all = pd.DataFrame(
    {name: {k: v for k, v in res.items() if k != 'y_pred'}
     for name, res in all_results.items()}
).T
print('\n=== Full Results Table ===')
print(df_all.round(4).to_string())
df_all.to_csv(os.path.join(OUTPUT_DIR, 'results_table.csv'))

# Bar chart
show_metrics = ['MAE', 'RMSE', 'R2', 'Spearman', 'Within5pct']
fig, axes = plt.subplots(1, 5, figsize=(20, 4))
for ax, metric in zip(axes, show_metrics):
    col_key = {'Within5pct': 'WithinEps'}.get(metric, metric)
    vals = [all_results[n].get(col_key, float('nan')) for n in model_names]
    bars = ax.bar(range(len(model_names)), vals, color=bar_colors, edgecolor='k', linewidth=0.5)
    ax.set_xticks(range(len(model_names)))
    ax.set_xticklabels([n.replace(' ', '\n') for n in model_names], fontsize=7)
    ax.axvline(len(baseline_names) - 0.5, color='k', linestyle='--', lw=0.8, alpha=0.5)
    ax.set_title(metric, fontsize=10)
    higher_better = metric in ('R2', 'Spearman', 'Within5pct')
    try:
        best = int(np.nanargmax(vals) if higher_better else np.nanargmin(vals))
        bars[best].set_edgecolor('gold'); bars[best].set_linewidth(2.5)
    except ValueError:
        pass
plt.suptitle('Baselines (grey) vs Meta-models (colour)  |  gold border = best', fontsize=10)
plt.tight_layout()
savefig('04_metrics_bar_chart.png')

# Scatter plots
fig, axes = plt.subplots(1, len(meta_models), figsize=(5 * len(meta_models), 4))
for ax, name in zip(axes, meta_models):
    res = results[name]
    ax.scatter(y_vl, res['y_pred'], alpha=0.6, s=20, edgecolors='k', linewidths=0.3)
    lo = min(y_vl.min(), res['y_pred'].min()) - 0.05
    hi = max(y_vl.max(), res['y_pred'].max()) + 0.05
    ax.plot([lo, hi], [lo, hi], 'r--', lw=1.5, label='Perfect')
    ax.set_xlabel('True IoU'); ax.set_ylabel('Predicted IoU')
    ax.set_title(f"{name}\nMAE={res['MAE']:.3f}  R2={res['R2']:.3f}  rho={res['Spearman']:.3f}")
    ax.legend(fontsize=8)
plt.suptitle('Predicted vs True IoU (validation set)', y=1.02)
plt.tight_layout()
savefig('05_scatter_predicted_vs_true.png')

# Residuals
n_all = len(all_results)
fig, axes = plt.subplots(1, n_all, figsize=(3.5 * n_all, 3))
for ax, (name, res) in zip(axes, all_results.items()):
    residuals = y_vl - res['y_pred']
    color = '#b0b0b0' if name in baseline_names else '#2196F3'
    ax.hist(residuals, bins=20, edgecolor='k', color=color)
    ax.axvline(0, color='r', linestyle='--')
    ax.set_xlabel('Residual')
    ax.set_title(name.replace(' ', '\n'), fontsize=8)
plt.suptitle('Residuals (True - Predicted IoU)', fontsize=10)
plt.tight_layout()
savefig('06_residuals.png')

# Calibration
best_name   = min(results, key=lambda k: results[k]['MAE'])
y_pred_best = results[best_name]['y_pred']
bin_edges = np.linspace(0, 1, 11)
bin_true, bin_pred = [], []
for lo, hi in zip(bin_edges[:-1], bin_edges[1:]):
    mask_bin = (y_pred_best >= lo) & (y_pred_best < hi)
    if mask_bin.sum() > 0:
        bin_true.append(y_vl[mask_bin].mean())
        bin_pred.append(y_pred_best[mask_bin].mean())
fig, ax = plt.subplots(figsize=(5, 4))
ax.plot([0, 1], [0, 1], 'r--', label='Perfect')
ax.plot(bin_pred, bin_true, 'o-', label=best_name)
ax.set_xlabel('Mean predicted IoU (bin)'); ax.set_ylabel('Mean true IoU (bin)')
ax.set_title(f'Calibration — {best_name}')
ax.legend(); plt.tight_layout()
savefig('07_calibration_curve.png')

# Feature importance
feature_names = X_meta.columns.tolist()
fig, axes = plt.subplots(1, 2, figsize=(16, 5))
for ax, name in zip(axes, ['Random Forest', 'XGBoost']):
    importances = meta_models[name].named_steps['m'].feature_importances_
    top_k = 20
    idx   = np.argsort(importances)[-top_k:]
    ax.barh([feature_names[i] for i in idx], importances[idx],
            color='steelblue', edgecolor='k')
    ax.set_title(f'{name}: Top-{top_k} Features')
    ax.set_xlabel('Importance')
plt.tight_layout()
savefig('08_feature_importance.png')


# ── 11. Qualitative analysis ──────────────────────────────────────────────────
errors = np.abs(y_vl - y_pred_best)
worst5 = np.argsort(errors)[-5:][::-1]
best5  = np.argsort(errors)[:5]

def show_cases(indices_in_val, title, filename):
    fig, axes = plt.subplots(len(indices_in_val), 3,
                             figsize=(10, 3.5 * len(indices_in_val)))
    if len(indices_in_val) == 1:
        axes = [axes]
    for row, vi in enumerate(indices_in_val):
        gidx = val_idx[vi]
        img  = raw_images[gidx]
        msk  = raw_masks[gidx]
        pred = all_pred_masks[gidx]
        axes[row][0].imshow(img); axes[row][0].axis('off')
        axes[row][0].set_title(f'Image (idx {gidx})')
        axes[row][1].imshow(msk, cmap='gray'); axes[row][1].axis('off')
        axes[row][1].set_title(f'GT mask | true IoU={y_vl[vi]:.3f}')
        axes[row][2].imshow(pred, cmap='gray'); axes[row][2].axis('off')
        axes[row][2].set_title(f'Mask-RCNN pred | pred IoU={y_pred_best[vi]:.3f}  err={errors[vi]:.3f}')
    plt.suptitle(title, fontsize=12)
    plt.tight_layout()
    savefig(filename)

show_cases(worst5, f'Worst-5 meta-model predictions ({best_name})', '09_worst5_predictions.png')
show_cases(best5,  f'Best-5 meta-model predictions ({best_name})',  '10_best5_predictions.png')


# ── 12. Cross-Validation ──────────────────────────────────────────────────────
print('\n=== 5-fold Cross-Validation ===')
X_all = X_meta.values
y_all = y_meta
kf    = KFold(n_splits=5, shuffle=True, random_state=SEED)

all_cv_models = {**baselines, **meta_models}
cv_records    = []
for name, mdl in all_cv_models.items():
    mae_s  = -cross_val_score(mdl, X_all, y_all, cv=kf,
                               scoring='neg_mean_absolute_error', n_jobs=-1)
    r2_s   =  cross_val_score(mdl, X_all, y_all, cv=kf, scoring='r2', n_jobs=-1)
    rmse_s = np.sqrt(-cross_val_score(mdl, X_all, y_all, cv=kf,
                                       scoring='neg_mean_squared_error', n_jobs=-1))
    cv_records.append(dict(
        Model=name,
        MAE_mean=mae_s.mean(),   MAE_std=mae_s.std(),
        RMSE_mean=rmse_s.mean(), RMSE_std=rmse_s.std(),
        R2_mean=r2_s.mean(),     R2_std=r2_s.std(),
        is_baseline=(name in baselines),
    ))

df_cv = pd.DataFrame(cv_records).set_index('Model')
print(df_cv.drop(columns=['is_baseline']).round(4).to_string())
df_cv.drop(columns=['is_baseline']).to_csv(os.path.join(OUTPUT_DIR, 'cv_results.csv'))

fig, ax = plt.subplots(figsize=(10, 4))
x = np.arange(len(cv_records))
cv_colors = ['#b0b0b0' if r['is_baseline'] else '#2196F3' for r in cv_records]
ax.bar(x, df_cv['MAE_mean'], yerr=df_cv['MAE_std'],
       color=cv_colors, edgecolor='k', capsize=4)
ax.set_xticks(x)
ax.set_xticklabels(df_cv.index, rotation=20, ha='right', fontsize=8)
ax.axvline(len(baselines) - 0.5, color='k', linestyle='--', lw=0.8, alpha=0.5)
ax.set_ylabel('MAE')
ax.set_title('5-fold CV MAE  (grey = baselines, blue = meta-models)')
plt.tight_layout()
savefig('11_cv_mae_bars.png')


# ── 13. Save best meta-model ──────────────────────────────────────────────────
best_name = min(results, key=lambda k: results[k]['MAE'])
model_path = os.path.join(OUTPUT_DIR, 'meta_model_iou_predictor.pkl')
joblib.dump(meta_models[best_name], model_path)
print(f'\nSaved best meta-model: {model_path}  ({best_name})')

sample_feat = pd.DataFrame([extract_all_features(raw_images[0], raw_masks[0])])
pred_iou = meta_models[best_name].predict(sample_feat.values)[0]
print(f'Sample -> predicted IoU: {pred_iou:.4f}  true IoU: {all_ious[0]:.4f}')

print('\n=== Done. All outputs saved to:', OUTPUT_DIR, '===')
