"""
Improved feature extraction for honest 5-fold evaluation.
No retraining needed — reuses existing fold checkpoints.

Improvements over baseline:
  1. TTA pseudo-ensemble: run same model with H-flip, V-flip, rot90, rot90+flip
     → conf_tta_n_inst_std, conf_tta_area_std, conf_tta_iou_mean, conf_tta_agreement
  2. Remove null I_ensemble features (always 0 in honest eval → pure noise)
  3. Multi-threshold features: extract at thresh=0.2,0.3,0.5,0.7
     → how n_inst and pred_area vary with threshold (uncertainty proxy)

Usage:
    python3 extract_improved_features.py --dataset ca
    python3 extract_improved_features.py --dataset glass

Saves to: /home/cesar/MFP/outputs_5fold_{ca|glass}/
  cache_improved_features.pkl
  results_improved_cv.csv
  improved_results.png
"""

import os, sys, argparse, warnings, pickle
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import cv2, torch, joblib

warnings.filterwarnings('ignore')

# ── CLI ───────────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument('--dataset', choices=['ca','glass'], required=True)
args = parser.parse_args()

CONFIGS = {
    'ca': {
        'output_dir': '/home/cesar/MFP/outputs_5fold_ca',
        'hc_cache':   '/home/cesar/MFP/outputs_5fold_ca/cache_handcrafted.pkl',
        'cnn_cache':  '/home/cesar/MFP/outputs_5fold_ca/cache_cnn_pca_clean.pkl',
        'dataset_id': 'femartip/microfibres_CA_filter',
        'label':      'CA dataset',
    },
    'glass': {
        'output_dir': '/home/cesar/MFP/outputs_5fold_glass',
        'hc_cache':   '/home/cesar/MFP/outputs_5fold_glass/cache_handcrafted.pkl',
        'cnn_cache':  '/home/cesar/MFP/outputs_5fold_glass/cache_cnn_pca_clean.pkl',
        'dataset_id': 'femartip/microfibres_Glass_filter',
        'label':      'Glass dataset',
    },
}

cfg_ds     = CONFIGS[args.dataset]
OUTPUT_DIR = cfg_ds['output_dir']
LABEL      = cfg_ds['label']

# ── Detectron2 ────────────────────────────────────────────────────────────────
from detectron2.config import get_cfg
from detectron2.engine import DefaultPredictor
from detectron2.utils.logger import setup_logger
setup_logger()

# ── Other imports ─────────────────────────────────────────────────────────────
from datasets import load_dataset
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.dummy import DummyRegressor
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, r2_score
from scipy.stats import spearmanr
import xgboost as xgb

SEED         = 42
N_FOLDS      = 5
SCORE_THRESH = 0.3
DEVICE       = 'cuda:0'
EPSILON      = 0.05
CNN_PCA_DIMS = 32
BASE_CFG     = 'COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml'
TTA_THRESHOLDS = [0.2, 0.3, 0.5, 0.7]   # for multi-threshold features

print(f'\n{"="*65}')
print(f'  Improved Feature Extraction — {LABEL}')
print(f'{"="*65}')

# ── Load split info ───────────────────────────────────────────────────────────
split_info   = joblib.load(os.path.join(OUTPUT_DIR, 'split_info.pkl'))
fold_indices = split_info['fold_indices']
img_to_fold  = split_info['img_to_fold']
N            = split_info['N']

# ── Load dataset ─────────────────────────────────────────────────────────────
print('\n=== Loading dataset ===')
ds = load_dataset(cfg_ds['dataset_id'])['train']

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

print('  Decoding images...')
raw_images, raw_masks = [], []
for ex in ds:
    img, msk = polygons_to_mask(ex)
    if img.ndim == 2:       img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    elif img.shape[2] == 4: img = img[:, :, :3]
    raw_images.append(img); raw_masks.append(msk)
print(f'  {N} images loaded.')

# ── Load fold predictors ──────────────────────────────────────────────────────
def build_d2_cfg(fold_i, thresh):
    from detectron2 import model_zoo
    cfg = get_cfg()
    cfg.merge_from_file(model_zoo.get_config_file(BASE_CFG))
    cfg.MODEL.WEIGHTS = os.path.join(OUTPUT_DIR, f'fold{fold_i}', 'model_final.pth')
    cfg.MODEL.ROI_HEADS.NUM_CLASSES       = 2
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = thresh
    cfg.MODEL.DEVICE = DEVICE
    cfg.freeze()
    return cfg

print('\n=== Loading fold predictors (thresh=0.3) ===')
predictors = {}
for fold_i in range(N_FOLDS):
    predictors[fold_i] = DefaultPredictor(build_d2_cfg(fold_i, SCORE_THRESH))
    print(f'  fold{fold_i} loaded.')

# ── TTA augmentations ─────────────────────────────────────────────────────────
def apply_tta(img_bgr):
    """Returns list of (augmented_img, inverse_fn) pairs."""
    augs = [
        (img_bgr,                                           lambda m: m),
        (cv2.flip(img_bgr, 1),                              lambda m: cv2.flip(m, 1)),
        (cv2.flip(img_bgr, 0),                              lambda m: cv2.flip(m, 0)),
        (cv2.rotate(img_bgr, cv2.ROTATE_90_CLOCKWISE),     lambda m: cv2.rotate(m, cv2.ROTATE_90_COUNTERCLOCKWISE)),
        (cv2.rotate(img_bgr, cv2.ROTATE_90_COUNTERCLOCKWISE), lambda m: cv2.rotate(m, cv2.ROTATE_90_CLOCKWISE)),
    ]
    return augs

def run_predictor(img_bgr, predictor):
    with torch.no_grad():
        out = predictor(img_bgr)
    inst = out['instances'].to('cpu')
    n    = len(inst)
    if n == 0:
        return np.zeros(img_bgr.shape[:2], dtype=np.uint8), np.array([0.0]), 0.0
    scores = inst.scores.numpy().astype(np.float32)
    fmask  = inst.pred_masks.numpy().any(axis=0).astype(np.uint8)
    area   = float(fmask.mean())
    return fmask, scores, area

def mask_iou(a, b):
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return 1.0 if union == 0 else float(inter / union)

# ── Main feature extraction ───────────────────────────────────────────────────
CACHE_IMPROVED = os.path.join(OUTPUT_DIR, 'cache_improved_features.pkl')

if os.path.exists(CACHE_IMPROVED):
    print(f'\n=== Loading improved cache ===')
    cc = joblib.load(CACHE_IMPROVED)
    all_ious     = np.array(cc['ious'])
    all_conf     = cc['conf']
else:
    print('\n=== Extracting improved confidence features ===')
    all_ious = []
    all_conf = []

    def compute_iou(gt, pred):
        inter = np.logical_and(gt, pred).sum()
        union = np.logical_or(gt, pred).sum()
        return 1.0 if union == 0 else float(inter / union)

    for i in range(N):
        if i % 100 == 0: print(f'  {i}/{N}...', flush=True)

        img_rgb    = raw_images[i]
        gt_mask    = raw_masks[i]
        fold_model = int(img_to_fold[i])
        pred_main  = predictors[fold_model]
        img_bgr    = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)

        # ── Baseline prediction (thresh=0.3) ──────────────────────────────
        base_mask, base_scores, base_area = run_predictor(img_bgr, pred_main)
        iou = compute_iou(gt_mask, base_mask)
        all_ious.append(iou)

        n_inst = len(base_scores)
        hist, _ = np.histogram(base_scores, bins=10, range=(0,1))
        hist = hist / (hist.sum() + 1e-9)
        entropy = float(-np.sum(hist * np.log(hist + 1e-9)))

        # ── Improvement 1: TTA pseudo-ensemble ────────────────────────────
        tta_augs  = apply_tta(img_bgr)
        tta_masks = []
        tta_ninst = []
        tta_areas = []
        for aug_img, inv_fn in tta_augs:
            m, s, a = run_predictor(aug_img, pred_main)
            m_orig = inv_fn(m)   # restore to original orientation
            tta_masks.append(m_orig)
            tta_ninst.append(len(s))
            tta_areas.append(a)

        tta_n_inst_std  = float(np.std(tta_ninst))
        tta_area_std    = float(np.std(tta_areas))
        tta_area_mean   = float(np.mean(tta_areas))
        # Pairwise IoU between TTA predictions → agreement
        pairwise_ious = []
        for a_idx in range(len(tta_masks)):
            for b_idx in range(a_idx+1, len(tta_masks)):
                pairwise_ious.append(mask_iou(tta_masks[a_idx], tta_masks[b_idx]))
        tta_iou_mean    = float(np.mean(pairwise_ious))
        tta_iou_std     = float(np.std(pairwise_ious))
        tta_agreement   = float(np.mean(np.stack(tta_masks, axis=0), axis=0).mean())

        # ── Improvement 3: Multi-threshold features ────────────────────────
        # Build multi-thresh predictors on-the-fly (reuse same model weights,
        # just change threshold at inference time via filtering scores)
        # Faster: filter base_scores ourselves since we already have all instances
        #   (but we need the actual instance masks per threshold)
        # We re-run the predictor at the lowest threshold and filter up.
        # Use thresh=0.2 as the base to capture all instances, then filter.
        mt_cfg = build_d2_cfg(fold_model, 0.2)
        mt_pred = DefaultPredictor(mt_cfg)
        mt_out  = mt_pred(img_bgr)
        mt_inst = mt_out['instances'].to('cpu')
        mt_scores_all = mt_inst.scores.numpy() if len(mt_inst) > 0 else np.array([])
        mt_masks_all  = mt_inst.pred_masks.numpy() if len(mt_inst) > 0 else None

        mt_feats = {}
        for thr in TTA_THRESHOLDS:
            keep = mt_scores_all >= thr
            n_t  = int(keep.sum())
            if n_t > 0 and mt_masks_all is not None:
                area_t = float(mt_masks_all[keep].any(axis=0).mean())
            else:
                area_t = 0.0
            mt_feats[f'mt_n_inst_{int(thr*10)}'] = float(n_t)
            mt_feats[f'mt_area_{int(thr*10)}']   = area_t

        # Derived: sensitivity to threshold
        n_vals   = [mt_feats[f'mt_n_inst_{int(t*10)}'] for t in TTA_THRESHOLDS]
        a_vals   = [mt_feats[f'mt_area_{int(t*10)}']   for t in TTA_THRESHOLDS]
        mt_feats['mt_n_inst_range']  = float(max(n_vals) - min(n_vals))
        mt_feats['mt_n_inst_std']    = float(np.std(n_vals))
        mt_feats['mt_area_range']    = float(max(a_vals) - min(a_vals))
        mt_feats['mt_area_std']      = float(np.std(a_vals))

        # ── Assemble all features (improvement 2: NO null I_ensemble) ─────
        conf = {
            # I_single (original)
            'conf_n_inst':        float(n_inst),
            'conf_score_mean':    float(base_scores.mean()),
            'conf_score_max':     float(base_scores.max()),
            'conf_score_min':     float(base_scores.min()),
            'conf_score_std':     float(base_scores.std()),
            'conf_score_p25':     float(np.percentile(base_scores, 25)),
            'conf_score_p75':     float(np.percentile(base_scores, 75)),
            'conf_score_entropy': entropy,
            'conf_n_high_conf':   float((base_scores > 0.7).sum()),
            'conf_n_low_conf':    float((base_scores < 0.5).sum()),
            'conf_pred_area':     base_area,
            # TTA features (improvement 1)
            'tta_n_inst_std':     tta_n_inst_std,
            'tta_area_std':       tta_area_std,
            'tta_area_mean':      tta_area_mean,
            'tta_iou_mean':       tta_iou_mean,
            'tta_iou_std':        tta_iou_std,
            'tta_agreement':      tta_agreement,
            # Multi-threshold features (improvement 3)
            **mt_feats,
        }
        all_conf.append(conf)

    all_ious = np.array(all_ious)
    joblib.dump({'ious': all_ious, 'conf': all_conf,
                 'img_to_fold': img_to_fold, 'fold_indices': fold_indices}, CACHE_IMPROVED)
    print(f'  [saved] {CACHE_IMPROVED}')

print(f'  IoU  mean={all_ious.mean():.3f}  std={all_ious.std():.3f}')

# ── Load hand-crafted and CNN features ────────────────────────────────────────
hc_list  = joblib.load(cfg_ds['hc_cache'])
cnn_data = joblib.load(cfg_ds['cnn_cache'])
cnn_pca  = cnn_data['cnn_pca']

df_hc  = pd.DataFrame(hc_list)
mask_cols = [c for c in df_hc.columns if c.startswith('mask_')]
if mask_cols: df_hc = df_hc.drop(columns=mask_cols)

df_conf = pd.DataFrame(all_conf)
df_cnn  = pd.DataFrame(cnn_pca, columns=[f'cnn_pca_{i}' for i in range(CNN_PCA_DIMS)])

X = pd.concat([df_hc, df_conf, df_cnn], axis=1).values.astype(np.float64)
y = all_ious
print(f'\nFeature matrix: {X.shape}  (baseline had 196, improved has {X.shape[1]})')

# ── Meta-model evaluation ─────────────────────────────────────────────────────
def compute_metrics(y_true, y_pred):
    r2   = r2_score(y_true, y_pred)
    mae  = mean_absolute_error(y_true, y_pred)
    rho, _ = spearmanr(y_true, y_pred)
    w5   = float(np.mean(np.abs(y_true - y_pred) <= EPSILON) * 100)
    return dict(R2=r2, MAE=mae, Spearman=float(rho), Within5=w5)

models = {
    'Mean predictor':    DummyRegressor(strategy='mean'),
    'Ridge Regression':  Pipeline([('sc', RobustScaler()), ('m', Ridge(alpha=10.0))]),
    'Random Forest':     Pipeline([('sc', StandardScaler()),
                                   ('m', RandomForestRegressor(n_estimators=300, max_depth=12,
                                                               random_state=SEED, n_jobs=-1))]),
    'XGBoost':           Pipeline([('sc', StandardScaler()),
                                   ('m', xgb.XGBRegressor(n_estimators=400, max_depth=6,
                                                           learning_rate=0.03, subsample=0.8,
                                                           colsample_bytree=0.7, random_state=SEED,
                                                           verbosity=0))]),
    'Gradient Boosting': Pipeline([('sc', StandardScaler()),
                                   ('m', GradientBoostingRegressor(n_estimators=300, max_depth=5,
                                                                    learning_rate=0.05, subsample=0.8,
                                                                    random_state=SEED))]),
}

print(f'\n=== 5-Fold CV (improved features) — {LABEL} ===')
print(f'{"Model":<22} {"R²":>14} {"MAE":>8} {"ρ":>8} {"W5%":>8}')
print('-'*62)

all_rows = []
for name, mdl in models.items():
    fold_metrics = []
    for fold_i in range(N_FOLDS):
        tr_idx = fold_indices[fold_i]['train']
        te_idx = fold_indices[fold_i]['test']
        m = pickle.loads(pickle.dumps(mdl))
        m.fit(X[tr_idx], y[tr_idx])
        yp = np.clip(m.predict(X[te_idx]), 0, 1)
        fold_metrics.append(compute_metrics(y[te_idx], yp))

    agg = {k: (np.mean([f[k] for f in fold_metrics]),
               np.std( [f[k] for f in fold_metrics])) for k in fold_metrics[0]}
    print(f'{name:<22} {agg["R2"][0]:+.4f}±{agg["R2"][1]:.4f}  '
          f'{agg["MAE"][0]:.4f}  {agg["Spearman"][0]:.4f}  {agg["Within5"][0]:.1f}%')
    all_rows.append({'Model': name,
                     'R2_mean': agg['R2'][0], 'R2_std': agg['R2'][1],
                     'MAE_mean': agg['MAE'][0], 'MAE_std': agg['MAE'][1],
                     'Spearman_mean': agg['Spearman'][0], 'Spearman_std': agg['Spearman'][1],
                     'Within5_mean': agg['Within5'][0], 'Within5_std': agg['Within5'][1]})

df_res = pd.DataFrame(all_rows)
df_res.to_csv(os.path.join(OUTPUT_DIR, 'results_improved_cv.csv'), index=False)
print(f'\n  [saved] results_improved_cv.csv')

# ── Also load baseline for comparison ────────────────────────────────────────
baseline_csv = os.path.join(OUTPUT_DIR, 'results_5fold_cv.csv')
if os.path.exists(baseline_csv):
    df_base = pd.read_csv(baseline_csv)
    print(f'\n=== Comparison: baseline vs improved ===')
    print(f'{"Model":<22} {"Base R²":>10} {"Impr R²":>10} {"ΔR²":>8}')
    print('-'*52)
    for _, row in df_res.iterrows():
        base_r2 = df_base.loc[df_base['Model']==row['Model'], 'R2_mean']
        b = float(base_r2.values[0]) if len(base_r2) > 0 else float('nan')
        i = row['R2_mean']
        print(f'{row["Model"]:<22} {b:+.4f}     {i:+.4f}     {i-b:+.4f}')

# ── Plot ──────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(14, 5))
fig.suptitle(f'5-Fold Honest CV — Improved features (TTA + multi-threshold)\n{LABEL}',
             fontsize=11, fontweight='bold')
names   = df_res['Model'].tolist()
palette = ['#b0b0b0','#5dade2','#2196F3','#4CAF50','#FF9800']

for ax, (col_m, col_s, lbl) in zip(axes, [
    ('R2_mean',      'R2_std',      'R² (higher is better)'),
    ('MAE_mean',     'MAE_std',     'MAE (lower is better)'),
    ('Spearman_mean','Spearman_std','Spearman ρ'),
]):
    vals = df_res[col_m].values
    errs = df_res[col_s].values
    bars = ax.bar(range(len(names)), vals, yerr=errs, color=palette, capsize=5,
                  edgecolor='k', lw=0.5)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels([n.replace(' ','\n') for n in names], fontsize=8)
    ax.set_title(lbl, fontsize=10, fontweight='bold')
    ax.grid(axis='y', alpha=0.3)
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
    for bar, v, e in zip(bars, vals, errs):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+max(errs)*0.3,
                f'{v:.3f}', ha='center', fontsize=8, fontweight='bold')

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'improved_results.png'), dpi=130, bbox_inches='tight')
plt.close()
print(f'  [saved] improved_results.png')
print(f'\n=== ALL DONE — {LABEL} ===')
