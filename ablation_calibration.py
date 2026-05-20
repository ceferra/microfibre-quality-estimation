"""
Ablation: Confidence Calibration Study
=======================================
Studies three calibration strategies for the microfibre IoU meta-model:

  A  – Post-hoc output calibration of the meta-model predictions
       (Isotonic Regression or Platt/linear calibration on GB predictions)

  B  – Temperature scaling of Mask-RCNN detection scores (input calibration)
       Finds T* per training fold that maximises Spearman(calibrated_mean_score, IoU),
       then recomputes I_single features using calibrated scores before meta-model training.

  A+B – Both combined: calibrated inputs → GB → isotonic output calibration

All three are compared against the uncalibrated baseline using 5-fold nested CV.

NOTE: Option B requires raw per-detection scores from the 5 Mask-RCNN models.
      If cache_raw_scores.pkl does not exist, this script runs full GPU inference
      (~20-40 min) and caches everything for future fast runs.

Outputs:
  outputs_d2_v2/ablation_calibration.csv
  outputs_d2_v2/16_ablation_calibration.png
  outputs_d2_v2/16b_temperature_distribution.png
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import cv2
import torch
import joblib

from scipy.stats   import spearmanr
from scipy.optimize import minimize_scalar
from sklearn.isotonic import IsotonicRegression
from sklearn.pipeline  import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.decomposition import PCA
import torchvision.models as tv_models
import torchvision.transforms as tv_transforms
import xgboost as xgb

warnings.filterwarnings('ignore')

# ── Config ────────────────────────────────────────────────────────────────────
OUTPUT_DIR   = '/home/cesar/MFP/outputs_d2_v2'
MODEL_DIR    = '/home/cesar/MFP/CA_final_model'
DATASET_ID   = 'femartip/microfibres_CA_filter'
N_FOLDS      = 5
SCORE_THRESH = 0.3
SEED         = 42
EPSILON      = 0.05
DEVICE       = 'cuda:0'
CNN_PCA_DIMS = 32

CACHE_HC         = os.path.join(OUTPUT_DIR, 'cache_handcrafted.pkl')
CACHE_CNN        = os.path.join(OUTPUT_DIR, 'cache_cnn_pca.pkl')
CACHE_RAW_SCORES = os.path.join(OUTPUT_DIR, 'cache_raw_scores.pkl')  # NEW: raw per-detection scores

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ═══════════════════════════════════════════════════════════════════════════════
# 1.  DATASET
# ═══════════════════════════════════════════════════════════════════════════════
print('\n=== Loading dataset ===')
from datasets import load_dataset
ds = load_dataset(DATASET_ID)['train']

def polygons_to_mask(example):
    img  = np.array(example['image'])
    h, w = img.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    try:
        for poly in example['mask']['polygons']['points']:
            pts = np.array(poly, np.int32).reshape(-1, 2)
            cv2.fillPoly(mask, [pts], 1)
    except (KeyError, TypeError):
        pass
    return img, mask

raw_images, raw_masks = [], []
for ex in ds:
    img, msk = polygons_to_mask(ex)
    if img.ndim == 2:    img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    elif img.shape[2]==4: img = img[:, :, :3]
    raw_images.append(img)
    raw_masks.append(msk)

n         = len(raw_images)
indices   = np.random.default_rng(SEED).permutation(n)
n_val     = int(n * 0.2)
val_idx   = indices[:n_val]
train_idx = indices[n_val:]
print(f'  {n} images  |  train={len(train_idx)}  val={len(val_idx)}')


# ═══════════════════════════════════════════════════════════════════════════════
# 2.  RAW SCORES CACHE  (build if missing — requires GPU inference)
# ═══════════════════════════════════════════════════════════════════════════════
# raw_scores_cache[i] = list of N_FOLDS lists, each with per-detection scores
# also stores all_ious and all_conf_single / all_conf_ensemble

if os.path.exists(CACHE_RAW_SCORES):
    print(f'\n=== Loading raw scores cache: {CACHE_RAW_SCORES} ===')
    raw_cache     = joblib.load(CACHE_RAW_SCORES)
    raw_scores    = raw_cache['raw_scores']     # list[n][N_FOLDS][k_detections]
    all_ious      = np.array(raw_cache['ious'])
    all_conf_single   = raw_cache['conf_single']
    all_conf_ensemble = raw_cache['conf_ensemble']

else:
    print('\n=== cache_raw_scores.pkl not found — running GPU inference ===')
    print('    This will take ~20-40 minutes...\n')

    from detectron2.config import get_cfg
    from detectron2.engine import DefaultPredictor
    from detectron2.utils.logger import setup_logger
    setup_logger()

    def build_predictor(fold_idx):
        cfg      = get_cfg()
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

    predictors = [build_predictor(f) for f in range(N_FOLDS)]

    def compute_iou(gt, pred):
        inter = np.logical_and(gt, pred).sum()
        union = np.logical_or(gt, pred).sum()
        return 1.0 if union == 0 else float(inter) / float(union)

    raw_scores, all_ious, all_conf_single, all_conf_ensemble = [], [], [], []

    for i, (img, msk) in enumerate(zip(raw_images, raw_masks)):
        if i % 100 == 0:
            print(f'  {i}/{n}...', flush=True)
        img_bgr  = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        vote_map = np.zeros(img.shape[:2], dtype=np.float32)

        fold_scores_raw   = []   # per-fold list of per-detection scores
        n_instances_fold  = []
        area_per_fold     = []

        for pred in predictors:
            with torch.no_grad():
                out = pred(img_bgr)
            inst = out['instances'].to('cpu')
            n_inst = len(inst)
            n_instances_fold.append(float(n_inst))

            if n_inst == 0:
                fold_scores_raw.append([0.0])
                area_per_fold.append(0.0)
            else:
                scores = inst.scores.numpy().tolist()
                fold_scores_raw.append(scores)
                fold_mask = inst.pred_masks.numpy().any(axis=0).astype(np.float32)
                vote_map += fold_mask
                area_per_fold.append(float(fold_mask.mean()))

        binary = (vote_map > (N_FOLDS / 2)).astype(np.uint8)
        all_ious.append(compute_iou(msk, binary))
        raw_scores.append(fold_scores_raw)

        # Build aggregated features (same as ablation_confidence_split.py)
        all_s = np.array([s for fold in fold_scores_raw for s in fold], dtype=np.float32)
        hist, _ = np.histogram(all_s, bins=10, range=(0, 1))
        hist = hist / (hist.sum() + 1e-9)
        entropy = float(-np.sum(hist * np.log(hist + 1e-9)))

        all_conf_single.append({
            'conf_n_inst_single':    float(np.mean(n_instances_fold)),
            'conf_score_mean':       float(all_s.mean()),
            'conf_score_max':        float(all_s.max()),
            'conf_score_min':        float(all_s.min()),
            'conf_score_std':        float(all_s.std()),
            'conf_score_p25':        float(np.percentile(all_s, 25)),
            'conf_score_p75':        float(np.percentile(all_s, 75)),
            'conf_score_entropy':    entropy,
            'conf_n_high_conf':      float((all_s > 0.7).sum()),
            'conf_n_low_conf':       float((all_s < 0.5).sum()),
            'conf_pred_area_single': float(np.mean(area_per_fold)),
        })
        all_conf_ensemble.append({
            'conf_n_inst_std':     float(np.std(n_instances_fold)),
            'conf_n_inst_max':     float(np.max(n_instances_fold)),
            'conf_n_inst_total':   float(np.sum(n_instances_fold)),
            'conf_pred_area_std':  float(np.std(area_per_fold)),
            'conf_fold_agreement': float(vote_map.std()),
        })

    all_ious = np.array(all_ious)
    joblib.dump({
        'raw_scores':    raw_scores,
        'ious':          all_ious,
        'conf_single':   all_conf_single,
        'conf_ensemble': all_conf_ensemble,
    }, CACHE_RAW_SCORES)
    print(f'  [saved] {CACHE_RAW_SCORES}')

print(f'  IoU  mean={all_ious.mean():.3f}  std={all_ious.std():.3f}')
y = all_ious


# ═══════════════════════════════════════════════════════════════════════════════
# 3.  HAND-CRAFTED + CNN PCA
# ═══════════════════════════════════════════════════════════════════════════════
print('\n=== Loading feature caches ===')
if not os.path.exists(CACHE_HC):
    raise FileNotFoundError(f'Run ablation_confidence_split.py first to build {CACHE_HC}')
if not os.path.exists(CACHE_CNN):
    raise FileNotFoundError(f'Run ablation_confidence_split.py first to build {CACHE_CNN}')

handcrafted_list = joblib.load(CACHE_HC)
cache_cnn        = joblib.load(CACHE_CNN)
cnn_pca          = cache_cnn['cnn_pca']
CNN_DIMS         = cnn_pca.shape[1]

df_hc       = pd.DataFrame(handcrafted_list)
df_single   = pd.DataFrame(all_conf_single)
df_ensemble = pd.DataFrame(all_conf_ensemble)
df_cnn      = pd.DataFrame(cnn_pca, columns=[f'cnn_pca_{i}' for i in range(CNN_DIMS)])

hc_cols       = df_hc.columns.tolist()
single_cols   = df_single.columns.tolist()
ensemble_cols = df_ensemble.columns.tolist()
cnn_cols      = df_cnn.columns.tolist()
SCORE_COLS    = [c for c in single_cols if c.startswith('conf_score')]

X_base = pd.concat([df_hc, df_single, df_ensemble, df_cnn], axis=1)
X_all  = X_base.values
print(f'  Feature matrix: {X_all.shape}  (score features: {len(SCORE_COLS)})')


# ═══════════════════════════════════════════════════════════════════════════════
# 4.  HELPER FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════════════

def compute_metrics(y_true, y_pred):
    mae   = mean_absolute_error(y_true, y_pred)
    rmse  = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2    = r2_score(y_true, y_pred)
    rho,_ = spearmanr(y_true, y_pred)
    w5    = float(np.mean(np.abs(y_true - y_pred) <= EPSILON) * 100)
    return dict(MAE=mae, RMSE=rmse, R2=r2, Spearman=float(rho), Within5=w5)


def make_gb():
    return Pipeline([
        ('sc', StandardScaler()),
        ('m',  xgb.XGBRegressor(
            n_estimators=400, max_depth=6, learning_rate=0.03,
            subsample=0.8, colsample_bytree=0.7,
            reg_alpha=0.1, reg_lambda=1.0,
            random_state=SEED, verbosity=0))
    ])


# ── Temperature scaling utilities ─────────────────────────────────────────────
def calibrate_scores_with_T(fold_scores_raw, T):
    """
    Apply temperature scaling: score_cal = score^(1/T).
    fold_scores_raw: list of N_FOLDS lists of per-detection scores for ONE image.
    Returns dict of calibrated I_single features (same keys as all_conf_single[i]).
    """
    all_s = np.array([s for fold in fold_scores_raw for s in fold], dtype=np.float32)
    all_s_cal = np.clip(all_s, 1e-6, 1-1e-6) ** (1.0 / T)

    hist, _ = np.histogram(all_s_cal, bins=10, range=(0, 1))
    hist = hist / (hist.sum() + 1e-9)
    entropy = float(-np.sum(hist * np.log(hist + 1e-9)))
    n_inst_fold = [len(fold) for fold in fold_scores_raw]

    return {
        'conf_n_inst_single':    float(np.mean(n_inst_fold)),
        'conf_score_mean':       float(all_s_cal.mean()),
        'conf_score_max':        float(all_s_cal.max()),
        'conf_score_min':        float(all_s_cal.min()),
        'conf_score_std':        float(all_s_cal.std()),
        'conf_score_p25':        float(np.percentile(all_s_cal, 25)),
        'conf_score_p75':        float(np.percentile(all_s_cal, 75)),
        'conf_score_entropy':    entropy,
        'conf_n_high_conf':      float((all_s_cal > 0.7).sum()),
        'conf_n_low_conf':       float((all_s_cal < 0.5).sum()),
        'conf_pred_area_single': float(df_single['conf_pred_area_single'].iloc[i]),  # area from mask, unchanged
    }


def fit_temperature(train_indices):
    """
    Find T* = argmax_{T} Spearman(mean_calibrated_score, IoU) on training images.
    Optimised using scipy.optimize.minimize_scalar (bounded Brent method).
    """
    iou_train = y[train_indices]

    def neg_spearman(T):
        means = []
        for i in train_indices:
            all_s = np.array([s for fold in raw_scores[i] for s in fold], dtype=np.float32)
            all_s_cal = np.clip(all_s, 1e-6, 1-1e-6) ** (1.0 / T)
            means.append(float(all_s_cal.mean()))
        rho, _ = spearmanr(iou_train, means)
        return -rho if not np.isnan(rho) else 0.0

    result = minimize_scalar(neg_spearman, bounds=(0.1, 10.0), method='bounded',
                             options={'xatol': 1e-3})
    return float(result.x)


def build_X_with_temperature(indices_list, T, i_offset=0):
    """
    Build feature matrix for a list of image indices using temperature-scaled scores.
    """
    rows = []
    for i in indices_list:
        cal_single = calibrate_scores_with_T(raw_scores[i], T)
        # Override conf_pred_area_single with the correct value for image i
        cal_single['conf_pred_area_single'] = float(df_single['conf_pred_area_single'].iloc[i])
        hc_row  = df_hc.iloc[i].to_dict()
        ens_row = df_ensemble.iloc[i].to_dict()
        cnn_row = df_cnn.iloc[i].to_dict()
        rows.append({**hc_row, **cal_single, **ens_row, **cnn_row})
    df = pd.DataFrame(rows)
    # ensure same column order as X_base
    return df[X_base.columns].values


# ── Isotonic output calibration ───────────────────────────────────────────────
def fit_isotonic(y_true, y_pred):
    ir = IsotonicRegression(out_of_bounds='clip')
    ir.fit(y_pred, y_true)
    return ir

def apply_isotonic(y_pred, ir):
    return np.clip(ir.predict(y_pred), 0.0, 1.0)


# ── Platt / linear output calibration ────────────────────────────────────────
def fit_linear_cal(y_true, y_pred):
    # simple linear recalibration: y_cal = a*y_pred + b
    return np.polyfit(y_pred, y_true, 1)

def apply_linear_cal(y_pred, coeffs):
    return np.clip(np.polyval(coeffs, y_pred), 0.0, 1.0)


# ═══════════════════════════════════════════════════════════════════════════════
# 5.  NESTED CV EXPERIMENTS
# ═══════════════════════════════════════════════════════════════════════════════
kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
all_indices = np.arange(n)

def agg(fold_metrics):
    keys = list(fold_metrics[0].keys())
    return {k: (np.mean([m[k] for m in fold_metrics]),
                np.std( [m[k] for m in fold_metrics])) for k in keys}


# ── BASELINE ──────────────────────────────────────────────────────────────────
print('\n' + '='*70)
print('BASELINE — Gradient Boosting, no calibration')
print('='*70)
bsl_metrics = []
for tr, te in kf.split(all_indices):
    m = make_gb(); m.fit(X_all[tr], y[tr])
    preds = m.predict(X_all[te])
    bsl_metrics.append(compute_metrics(y[te], preds))
    print(f'  R²={bsl_metrics[-1]["R2"]:.4f}', flush=True)
results = {'Baseline (no cal.)': agg(bsl_metrics)}


# ── OPTION A: Isotonic output calibration ─────────────────────────────────────
print('\n' + '='*70)
print('OPTION A — Isotonic output calibration (nested CV)')
print('='*70)
A_iso_metrics = []
for fold_i, (tr, te) in enumerate(kf.split(all_indices)):
    # Inner 4-fold to get OOF predictions on training set
    inner_kf  = KFold(n_splits=4, shuffle=True, random_state=SEED + fold_i)
    oof_pred  = np.zeros(len(tr))
    for itr, ival in inner_kf.split(tr):
        m_inner = make_gb(); m_inner.fit(X_all[tr[itr]], y[tr[itr]])
        oof_pred[ival] = m_inner.predict(X_all[tr[ival]])
    cal = fit_isotonic(y[tr], oof_pred)

    # Train on full train fold, calibrate test predictions
    m = make_gb(); m.fit(X_all[tr], y[tr])
    raw_preds = m.predict(X_all[te])
    cal_preds = apply_isotonic(raw_preds, cal)
    A_iso_metrics.append(compute_metrics(y[te], cal_preds))
    raw_r2 = r2_score(y[te], raw_preds)
    print(f'  Fold {fold_i+1}: R²={A_iso_metrics[-1]["R2"]:.4f}  (raw: {raw_r2:.4f})', flush=True)
results['A – Isotonic output'] = agg(A_iso_metrics)


# ── OPTION A: Linear/Platt output calibration ─────────────────────────────────
print('\n' + '='*70)
print('OPTION A – Linear output calibration')
print('='*70)
A_lin_metrics = []
for fold_i, (tr, te) in enumerate(kf.split(all_indices)):
    inner_kf = KFold(n_splits=4, shuffle=True, random_state=SEED + fold_i)
    oof_pred = np.zeros(len(tr))
    for itr, ival in inner_kf.split(tr):
        m_inner = make_gb(); m_inner.fit(X_all[tr[itr]], y[tr[itr]])
        oof_pred[ival] = m_inner.predict(X_all[tr[ival]])
    coeffs = fit_linear_cal(y[tr], oof_pred)

    m = make_gb(); m.fit(X_all[tr], y[tr])
    raw_preds = m.predict(X_all[te])
    cal_preds = apply_linear_cal(raw_preds, coeffs)
    A_lin_metrics.append(compute_metrics(y[te], cal_preds))
    raw_r2 = r2_score(y[te], raw_preds)
    print(f'  Fold {fold_i+1}: R²={A_lin_metrics[-1]["R2"]:.4f}  (raw: {raw_r2:.4f})', flush=True)
results['A – Linear output'] = agg(A_lin_metrics)


# ── OPTION B: Temperature scaling (input) ─────────────────────────────────────
print('\n' + '='*70)
print('OPTION B — Temperature scaling on Mask-RCNN scores (input features)')
print('='*70)
B_metrics = []
B_temps   = []
for fold_i, (tr, te) in enumerate(kf.split(all_indices)):
    print(f'  Fold {fold_i+1}: fitting T*...', end=' ', flush=True)
    T = fit_temperature(tr)
    B_temps.append(T)
    print(f'T*={T:.3f}', end='  ', flush=True)

    X_tr_cal = build_X_with_temperature(list(tr), T)
    X_te_cal = build_X_with_temperature(list(te), T)

    m = make_gb(); m.fit(X_tr_cal, y[tr])
    preds    = m.predict(X_te_cal)
    B_metrics.append(compute_metrics(y[te], preds))
    print(f'R²={B_metrics[-1]["R2"]:.4f}', flush=True)
results['B – Temp. scaling (input)'] = agg(B_metrics)
print(f'  Mean T* = {np.mean(B_temps):.3f} ± {np.std(B_temps):.3f}')


# ── OPTION A+B: Temperature scaling + Isotonic output ─────────────────────────
print('\n' + '='*70)
print('OPTION A+B — Temperature scaling + Isotonic output calibration')
print('='*70)
AB_metrics = []
AB_temps   = []
for fold_i, (tr, te) in enumerate(kf.split(all_indices)):
    print(f'  Fold {fold_i+1}: fitting T* and calibrator...', end=' ', flush=True)
    T = fit_temperature(tr)
    AB_temps.append(T)
    print(f'T*={T:.3f}', flush=True)

    X_tr_cal = build_X_with_temperature(list(tr), T)
    X_te_cal = build_X_with_temperature(list(te), T)

    # Inner OOF for isotonic calibrator (using T fitted on full train fold)
    inner_kf = KFold(n_splits=4, shuffle=True, random_state=SEED + fold_i)
    oof_pred = np.zeros(len(tr))
    for itr, ival in inner_kf.split(tr):
        # Fit T on inner train subset
        T_inner = fit_temperature(tr[itr])
        X_itr = build_X_with_temperature(list(tr[itr]), T_inner)
        X_ival= build_X_with_temperature(list(tr[ival]), T_inner)
        m_inner = make_gb(); m_inner.fit(X_itr, y[tr[itr]])
        oof_pred[ival] = m_inner.predict(X_ival)

    cal = fit_isotonic(y[tr], oof_pred)

    m = make_gb(); m.fit(X_tr_cal, y[tr])
    raw_preds = m.predict(X_te_cal)
    cal_preds = apply_isotonic(raw_preds, cal)
    AB_metrics.append(compute_metrics(y[te], cal_preds))
    print(f'     R²={AB_metrics[-1]["R2"]:.4f}  (before isotonic: {r2_score(y[te], raw_preds):.4f})',
          flush=True)
results['A+B – Temp. + Isotonic'] = agg(AB_metrics)
print(f'  Mean T* = {np.mean(AB_temps):.3f} ± {np.std(AB_temps):.3f}')


# ═══════════════════════════════════════════════════════════════════════════════
# 6.  RESULTS TABLE
# ═══════════════════════════════════════════════════════════════════════════════
print('\n' + '='*70)
print('RESULTS SUMMARY')
print('='*70)
rows = []
for name, m in results.items():
    row = dict(
        Method=name,
        MAE_mean=round(m['MAE'][0], 4), MAE_std=round(m['MAE'][1], 4),
        R2_mean=round(m['R2'][0], 4),   R2_std=round(m['R2'][1], 4),
        Spearman_mean=round(m['Spearman'][0], 4), Spearman_std=round(m['Spearman'][1], 4),
        Within5_mean=round(m['Within5'][0], 2),   Within5_std=round(m['Within5'][1], 2),
    )
    rows.append(row)
    print(f"  {name:35s}  R²={m['R2'][0]:.4f}±{m['R2'][1]:.4f}  "
          f"MAE={m['MAE'][0]:.4f}±{m['MAE'][1]:.4f}  "
          f"ρ={m['Spearman'][0]:.4f}±{m['Spearman'][1]:.4f}")

df_results = pd.DataFrame(rows)
out_csv    = os.path.join(OUTPUT_DIR, 'ablation_calibration.csv')
df_results.to_csv(out_csv, index=False)
print(f'\n  [saved] {out_csv}')


# ═══════════════════════════════════════════════════════════════════════════════
# 7.  PLOTS
# ═══════════════════════════════════════════════════════════════════════════════

# ── Main comparison bar chart ─────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle('Calibration Ablation Study — 5-fold nested CV\n'
             'Gradient Boosting (XGBoost) meta-model on 1,287 microfibre images',
             fontsize=12, fontweight='bold')

methods    = df_results['Method'].tolist()
cmap = {
    'Baseline (no cal.)':          '#7f8c8d',
    'A – Isotonic output':         '#2980b9',
    'A – Linear output':           '#5dade2',
    'B – Temp. scaling (input)':   '#e67e22',
    'A+B – Temp. + Isotonic':      '#1e8449',
}
bar_colors = [cmap.get(m, '#aaaaaa') for m in methods]
short = [m.replace(' – ', '\n').replace(' (', '\n(') for m in methods]

metrics_cfg = [
    ('R2_mean', 'R2_std', 'R²  (higher is better)'),
    ('MAE_mean', 'MAE_std', 'MAE  (lower is better)'),
    ('Spearman_mean', 'Spearman_std', 'Spearman ρ  (higher is better)'),
]

for ax, (col, ecol, title) in zip(axes, metrics_cfg):
    vals = df_results[col].values
    errs = df_results[ecol].values
    bars = ax.bar(range(len(methods)), vals, yerr=errs, color=bar_colors,
                  capsize=5, edgecolor='white', linewidth=0.8)
    ax.axhline(vals[0], color='#7f8c8d', linestyle='--', linewidth=1, alpha=0.7)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + max(errs)*0.3,
                f'{v:.3f}', ha='center', va='bottom', fontsize=7.5, fontweight='bold')
    ax.set_title(title, fontsize=10, fontweight='bold')
    ax.set_xticks(range(len(methods)))
    ax.set_xticklabels(short, fontsize=7.5, rotation=20, ha='right')
    ax.grid(axis='y', alpha=0.3)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

# Legend
from matplotlib.patches import Patch
legend_elements = [Patch(facecolor=c, label=m) for m, c in cmap.items()]
fig.legend(handles=legend_elements, loc='lower center', ncol=5,
           fontsize=8.5, bbox_to_anchor=(0.5, -0.05))

plt.tight_layout()
out_png = os.path.join(OUTPUT_DIR, '16_ablation_calibration.png')
plt.savefig(out_png, dpi=130, bbox_inches='tight')
plt.close()
print(f'  [saved] {out_png}')

# ── Temperature distribution ──────────────────────────────────────────────────
all_Ts = np.concatenate([B_temps, AB_temps])
fig2, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
fig2.suptitle('Temperature scaling analysis', fontsize=11, fontweight='bold')

ax1.hist(all_Ts, bins=15, color='#e67e22', edgecolor='white', alpha=0.85)
ax1.axvline(1.0, color='#c0392b', linestyle='--', lw=1.5, label='T=1 (no calibration)')
ax1.axvline(np.mean(all_Ts), color='#1e8449', linestyle='-', lw=1.5,
            label=f'Mean T*={np.mean(all_Ts):.3f}')
ax1.set_xlabel('Fitted T*', fontsize=10); ax1.set_ylabel('Count', fontsize=10)
ax1.set_title('Distribution of T* across folds', fontsize=10)
ax1.legend(fontsize=9); ax1.grid(alpha=0.3)
ax1.spines['top'].set_visible(False); ax1.spines['right'].set_visible(False)

# Effect of T on score distribution for a sample image
sample_i   = 0
raw_s_flat = np.array([s for fold in raw_scores[sample_i] for s in fold], dtype=np.float32)
for T_ex, lbl, col in [(0.5, 'T=0.5 (hotter)', '#2980b9'),
                        (1.0, 'T=1.0 (original)', '#7f8c8d'),
                        (2.0, 'T=2.0 (colder)', '#e67e22'),
                        (float(np.mean(all_Ts)), f'T*={np.mean(all_Ts):.2f} (fitted)', '#1e8449')]:
    s_cal = np.clip(raw_s_flat, 1e-6, 1-1e-6) ** (1.0/T_ex)
    ax2.hist(s_cal, bins=20, range=(0,1), alpha=0.5, label=lbl, color=col, density=True)
ax2.set_xlabel('Detection score', fontsize=10); ax2.set_ylabel('Density', fontsize=10)
ax2.set_title('Effect of T on score distribution (sample image)', fontsize=10)
ax2.legend(fontsize=8); ax2.grid(alpha=0.3)
ax2.spines['top'].set_visible(False); ax2.spines['right'].set_visible(False)

plt.tight_layout()
out_temp = os.path.join(OUTPUT_DIR, '16b_temperature_distribution.png')
plt.savefig(out_temp, dpi=130, bbox_inches='tight')
plt.close()
print(f'  [saved] {out_temp}')

print('\n=== ALL DONE ===')
print(f'Results : {out_csv}')
print(f'Plot    : {out_png}')
print(f'Temp.   : {out_temp}')
