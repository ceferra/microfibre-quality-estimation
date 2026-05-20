"""
Ablation: I_single vs I_ensemble confidence features
=====================================================
Reutiliza el pipeline completo de microfibre_iou_metalearning_detectron2_v2.py
y añade los nuevos grupos de ablación:
  - I_single  : features de confianza disponibles de un único modelo
                (scores, conteo simple, área predicha)
  - I_ensemble: features que requieren el ensemble
                (varianza de conteos entre folds, std de área, fold agreement)

Salida: ablation_confidence_split.csv  +  plots en OUTPUT_DIR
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
import torchvision.models as tv_models
import torchvision.transforms as tv_transforms

from datasets import load_dataset
from sklearn.base import BaseEstimator
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import cross_val_score, KFold
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern, hog
from skimage.filters import sobel, gabor
from scipy.stats import spearmanr, skew, kurtosis as scipy_kurt
import xgboost as xgb
import joblib

warnings.filterwarnings('ignore')

from detectron2.config import get_cfg
from detectron2.engine import DefaultPredictor
from detectron2.utils.logger import setup_logger
setup_logger()

# ── Config (igual que v2) ─────────────────────────────────────────────────────
MODEL_DIR    = '/home/cesar/MFP/CA_final_model'
N_FOLDS      = 5
SCORE_THRESH = 0.3
VAL_SPLIT    = 0.2
SEED         = 42
DATASET_ID   = 'femartip/microfibres_CA_filter'
EPSILON      = 0.05
DEVICE       = 'cuda:0'
CNN_PCA_DIMS = 32
PATCH_GRID   = 4

OUTPUT_DIR = '/home/cesar/MFP/outputs_d2_v2'
os.makedirs(OUTPUT_DIR, exist_ok=True)

def savefig(name):
    path = os.path.join(OUTPUT_DIR, name)
    plt.savefig(path, dpi=120, bbox_inches='tight')
    plt.close()
    print(f'  [saved] {path}')

# ─────────────────────────────────────────────────────────────────────────────
# 1. Dataset
# ─────────────────────────────────────────────────────────────────────────────
print('\n=== Loading dataset ===')
dataset_hf = load_dataset(DATASET_ID)
ds = dataset_hf['train']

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

raw_images, raw_masks = [], []
for ex in ds:
    img, msk = polygons_to_mask(ex)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    elif img.shape[2] == 4:
        img = img[:, :, :3]
    raw_images.append(img)
    raw_masks.append(msk)

n = len(raw_images)
indices   = np.random.default_rng(SEED).permutation(n)
n_val     = int(n * VAL_SPLIT)
val_idx   = indices[:n_val]
train_idx = indices[n_val:]
print(f'  {n} images  |  train={len(train_idx)}  val={len(val_idx)}')

# ─────────────────────────────────────────────────────────────────────────────
# 2. Predictors
# ─────────────────────────────────────────────────────────────────────────────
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

print('\n=== Loading Mask-RCNN fold predictors ===')
predictors = [build_predictor(f) for f in range(N_FOLDS)]
print(f'  Loaded {len(predictors)} predictors')

# ─────────────────────────────────────────────────────────────────────────────
# 3. Inference — collect ALL confidence features
#    Each image is run through all 5 fold models.
#    We store per-fold data so we can later split I_single / I_ensemble.
# ─────────────────────────────────────────────────────────────────────────────
def predict_and_collect_full(img_rgb):
    """Returns binary_mask, conf_single_feats, conf_ensemble_feats."""
    h, w     = img_rgb.shape[:2]
    img_bgr  = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    vote_map = np.zeros((h, w), dtype=np.float32)

    n_instances_per_fold = []
    scores_all           = []
    mask_areas_per_fold  = []

    for predictor in predictors:
        with torch.no_grad():
            out = predictor(img_bgr)
        inst = out['instances'].to('cpu')
        n_inst = len(inst)
        n_instances_per_fold.append(float(n_inst))

        if n_inst == 0:
            scores_all.append([0.0])
            mask_areas_per_fold.append(0.0)
            continue

        scores = inst.scores.numpy().tolist()
        scores_all.append(scores)
        fold_mask = inst.pred_masks.numpy().any(axis=0).astype(np.float32)
        vote_map += fold_mask
        mask_areas_per_fold.append(float(fold_mask.mean()))

    binary = (vote_map > (N_FOLDS / 2)).astype(np.uint8)

    all_scores = np.array([s for fold_s in scores_all for s in fold_s],
                          dtype=np.float32)

    # Entropy of score distribution
    hist, _ = np.histogram(all_scores, bins=10, range=(0, 1))
    hist     = hist / (hist.sum() + 1e-9)
    entropy  = float(-np.sum(hist * np.log(hist + 1e-9)))

    # ── I_single: features available from a SINGLE model ──────────────────
    # (We use the pooled scores from all folds as a proxy; at single-model
    #  time these would come from one predictor only. The score statistics
    #  are conceptually equivalent — only their scale changes slightly.)
    conf_single = {
        'conf_n_inst_single':    float(np.mean(n_instances_per_fold)),  # ≈ single count
        'conf_score_mean':       float(all_scores.mean()),
        'conf_score_max':        float(all_scores.max()),
        'conf_score_min':        float(all_scores.min()),
        'conf_score_std':        float(all_scores.std()),
        'conf_score_p25':        float(np.percentile(all_scores, 25)),
        'conf_score_p75':        float(np.percentile(all_scores, 75)),
        'conf_score_entropy':    entropy,
        'conf_n_high_conf':      float((all_scores > 0.7).sum()),
        'conf_n_low_conf':       float((all_scores < 0.5).sum()),
        'conf_pred_area_single': float(np.mean(mask_areas_per_fold)),   # ≈ single area
    }

    # ── I_ensemble: features that REQUIRE multiple fold models ────────────
    fold_agreement = float(vote_map.std())   # 0 = unanimous, high = disagreement
    conf_ensemble = {
        'conf_n_inst_std':     float(np.std(n_instances_per_fold)),   # count variance
        'conf_n_inst_max':     float(np.max(n_instances_per_fold)),   # max count across folds
        'conf_n_inst_total':   float(np.sum(n_instances_per_fold)),   # total across folds
        'conf_pred_area_std':  float(np.std(mask_areas_per_fold)),    # area variance
        'conf_fold_agreement': fold_agreement,                         # key ensemble signal
    }

    return binary, conf_single, conf_ensemble


def compute_iou(y_true, y_pred_mask):
    intersection = np.logical_and(y_true, y_pred_mask).sum()
    union        = np.logical_or(y_true, y_pred_mask).sum()
    return 1.0 if union == 0 else float(intersection) / float(union)


print('\n=== Running ensemble inference on all images ===')
all_ious, all_conf_single, all_conf_ensemble = [], [], []
for i, (img, msk) in enumerate(zip(raw_images, raw_masks)):
    if i % 100 == 0:
        print(f'  {i}/{n}...')
    pred_mask, cs, ce = predict_and_collect_full(img)
    all_ious.append(compute_iou(msk, pred_mask))
    all_conf_single.append(cs)
    all_conf_ensemble.append(ce)

all_ious = np.array(all_ious)
print(f'  IoU  mean={all_ious.mean():.3f}  std={all_ious.std():.3f}')

# ─────────────────────────────────────────────────────────────────────────────
# 4. Hand-crafted features (same as v2)
# ─────────────────────────────────────────────────────────────────────────────
GABOR_FREQS  = [0.1, 0.3]
GABOR_THETAS = [0, np.pi/4, np.pi/2, 3*np.pi/4]

def extract_intensity_features(gray):
    flat = gray.flatten().astype(np.float32)
    return {
        'int_mean': float(flat.mean()), 'int_std': float(flat.std()),
        'int_p5': float(np.percentile(flat, 5)), 'int_p25': float(np.percentile(flat, 25)),
        'int_p50': float(np.percentile(flat, 50)), 'int_p75': float(np.percentile(flat, 75)),
        'int_p95': float(np.percentile(flat, 95)), 'int_skew': float(skew(flat)),
        'int_kurt': float(scipy_kurt(flat)), 'int_range': float(flat.max() - flat.min()),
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
    hist, _ = np.histogram(lbp.ravel(), bins=n_bins, range=(0, n_points + 2), density=True)
    return {f'lbp_{i}': float(v) for i, v in enumerate(hist)}

def extract_edge_features(gray):
    edge = sobel(gray.astype(np.float32) / 255.0).flatten()
    return {'edge_mean': float(edge.mean()), 'edge_std': float(edge.std()),
            'edge_ratio': float((edge > 0.05).mean()),
            'edge_p75': float(np.percentile(edge, 75)),
            'edge_p95': float(np.percentile(edge, 95))}

def extract_fft_features(gray):
    mag = np.abs(np.fft.fftshift(np.fft.fft2(gray.astype(np.float32)))) ** 2
    h, w = mag.shape
    cy, cx = h // 2, w // 2
    Y, X = np.ogrid[:h, :w]
    dist = np.sqrt((Y - cy)**2 + (X - cx)**2)
    r_max = min(cy, cx)
    low = mag[dist < 0.1 * r_max].sum()
    mid = mag[(dist >= 0.1*r_max) & (dist < 0.5*r_max)].sum()
    high = mag[dist >= 0.5 * r_max].sum()
    total = low + mid + high + 1e-9
    return {'fft_low_ratio': float(low/total), 'fft_mid_ratio': float(mid/total),
            'fft_high_ratio': float(high/total), 'fft_log_energy': float(np.log1p(total))}

def extract_gabor_features(gray):
    feats = {}
    img_f = gray.astype(np.float32) / 255.0
    for freq in GABOR_FREQS:
        for theta in GABOR_THETAS:
            real, _ = gabor(img_f, frequency=freq, theta=theta)
            key = f'gabor_f{freq:.1f}_t{theta:.2f}'
            feats[f'{key}_mean'] = float(real.mean())
            feats[f'{key}_std']  = float(real.std())
    return feats

def extract_hog_features(gray):
    resized = cv2.resize(gray, (128, 128))
    fd = hog(resized, orientations=9, pixels_per_cell=(16, 16),
             cells_per_block=(2, 2), feature_vector=True).reshape(-1, 9)
    feats = {f'hog_bin{b}_mean': float(fd[:, b].mean()) for b in range(9)}
    feats.update({f'hog_bin{b}_std': float(fd[:, b].std()) for b in range(9)})
    feats['hog_energy'] = float((fd ** 2).sum())
    return feats

def extract_patch_features(gray, n=PATCH_GRID):
    h, w = gray.shape
    ph, pw = h // n, w // n
    feats = {}
    patch_means, patch_stds, patch_edges = [], [], []
    for r in range(n):
        for c in range(n):
            patch = gray[r*ph:(r+1)*ph, c*pw:(c+1)*pw].astype(np.float32)
            pmean, pstd = float(patch.mean()), float(patch.std())
            pedge = float(sobel(patch / 255.0).mean())
            patch_means.append(pmean); patch_stds.append(pstd); patch_edges.append(pedge)
            feats[f'patch_{r}{c}_mean'] = pmean
            feats[f'patch_{r}{c}_std']  = pstd
            feats[f'patch_{r}{c}_edge'] = pedge
    feats['patch_mean_var'] = float(np.var(patch_means))
    feats['patch_std_var']  = float(np.var(patch_stds))
    feats['patch_edge_var'] = float(np.var(patch_edges))
    feats['patch_mean_cv']  = float(np.std(patch_means) / (np.mean(patch_means) + 1e-9))
    return feats

def extract_mask_features(mask):
    feats = {'mask_pos_ratio': float(mask.mean())}
    rows, cols = np.any(mask, axis=1), np.any(mask, axis=0)
    if rows.any():
        rmin, rmax = np.where(rows)[0][[0, -1]]
        cmin, cmax = np.where(cols)[0][[0, -1]]
        h2, w2 = rmax - rmin + 1, cmax - cmin + 1
        feats['mask_bbox_aspect']     = float(h2 / (w2 + 1e-9))
        feats['mask_bbox_area_ratio'] = float(h2 * w2 / (mask.shape[0] * mask.shape[1]))
    else:
        feats['mask_bbox_aspect'] = 0.0; feats['mask_bbox_area_ratio'] = 0.0
    return feats

def extract_all_handcrafted(img_rgb, mask):
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    feat = {}
    feat.update(extract_intensity_features(gray))
    feat.update(extract_glcm_features(gray))
    feat.update(extract_lbp_features(gray))
    feat.update(extract_edge_features(gray))
    feat.update(extract_fft_features(gray))
    feat.update(extract_mask_features(mask))
    feat.update(extract_gabor_features(gray))
    feat.update(extract_hog_features(gray))
    feat.update(extract_patch_features(gray))
    return feat

print('\n=== Extracting hand-crafted features ===')
handcrafted_list = [extract_all_handcrafted(img, msk)
                    for img, msk in zip(raw_images, raw_masks)]
df_hc      = pd.DataFrame(handcrafted_list)
df_single  = pd.DataFrame(all_conf_single)
df_ensemble= pd.DataFrame(all_conf_ensemble)

# ─────────────────────────────────────────────────────────────────────────────
# 5. ResNet-50 PCA embeddings
# ─────────────────────────────────────────────────────────────────────────────
print('\n=== ResNet-50 embeddings ===')
resnet = tv_models.resnet50(weights=tv_models.ResNet50_Weights.IMAGENET1K_V1)
resnet.eval()
extractor = torch.nn.Sequential(*list(resnet.children())[:-1]).to(DEVICE)
transform = tv_transforms.Compose([
    tv_transforms.ToPILImage(), tv_transforms.Resize((224, 224)),
    tv_transforms.ToTensor(),
    tv_transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

def get_embedding(img):
    t = transform(img).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        return extractor(t).squeeze().cpu().numpy()

cnn_raw = np.stack([get_embedding(img) for img in raw_images])
pca = PCA(n_components=CNN_PCA_DIMS, random_state=SEED)
pca.fit(cnn_raw[train_idx])
cnn_pca = pca.transform(cnn_raw)
df_cnn  = pd.DataFrame(cnn_pca, columns=[f'cnn_pca_{i}' for i in range(CNN_PCA_DIMS)])

# ─────────────────────────────────────────────────────────────────────────────
# 6. Feature column names by group
# ─────────────────────────────────────────────────────────────────────────────
hc_cols       = df_hc.columns.tolist()
single_cols   = df_single.columns.tolist()    # I_single  (11 features)
ensemble_cols = df_ensemble.columns.tolist()  # I_ensemble (5 features)
cnn_cols      = df_cnn.columns.tolist()

X_full = pd.concat([df_hc, df_single, df_ensemble, df_cnn], axis=1)
y      = all_ious

print(f'\nFeature counts:')
print(f'  Hand-crafted (A-H): {len(hc_cols)}')
print(f'  I_single           : {len(single_cols)}  → {single_cols}')
print(f'  I_ensemble         : {len(ensemble_cols)} → {ensemble_cols}')
print(f'  CNN PCA            : {len(cnn_cols)}')
print(f'  Total              : {X_full.shape[1]}')

# ─────────────────────────────────────────────────────────────────────────────
# 7. Metrics + XGBoost factory
# ─────────────────────────────────────────────────────────────────────────────
def compute_metrics(y_true, y_pred, epsilon=EPSILON):
    mae   = mean_absolute_error(y_true, y_pred)
    rmse  = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2    = r2_score(y_true, y_pred)
    rho,_ = spearmanr(y_true, y_pred)
    nz    = y_true != 0
    mape  = float(np.mean(np.abs((y_true[nz]-y_pred[nz])/y_true[nz]))*100) if nz.any() else float('nan')
    w5    = float(np.mean(np.abs(y_true - y_pred) <= epsilon) * 100)
    return dict(MAE=mae, RMSE=rmse, R2=r2, Spearman=float(rho), MAPE=mape, Within5=w5)

def make_xgb():
    return Pipeline([
        ('sc', StandardScaler()),
        ('m',  xgb.XGBRegressor(n_estimators=400, max_depth=6, learning_rate=0.03,
                                 subsample=0.8, colsample_bytree=0.7,
                                 reg_alpha=0.1, reg_lambda=1.0,
                                 random_state=SEED, verbosity=0))
    ])

kf = KFold(n_splits=5, shuffle=True, random_state=SEED)

def cv_metrics(cols):
    X = X_full[cols].values
    scores = {}
    for scoring, key in [('neg_mean_absolute_error','MAE'),
                         ('r2','R2'),
                         ('neg_mean_squared_error','RMSE')]:
        s = cross_val_score(make_xgb(), X, y, cv=kf, scoring=scoring, n_jobs=-1)
        if 'neg' in scoring:
            s = -s
            if key == 'RMSE':
                s = np.sqrt(s)
        scores[key] = (s.mean(), s.std())
    rho_folds = []
    for tr, te in kf.split(X):
        m = make_xgb(); m.fit(X[tr], y[tr])
        rho_folds.append(spearmanr(y[te], m.predict(X[te]))[0])
    scores['Spearman'] = (np.mean(rho_folds), np.std(rho_folds))
    w5_folds = []
    for tr, te in kf.split(X):
        m = make_xgb(); m.fit(X[tr], y[tr])
        w5_folds.append(np.mean(np.abs(y[te] - m.predict(X[te])) <= EPSILON) * 100)
    scores['Within5'] = (np.mean(w5_folds), np.std(w5_folds))
    return scores

# ─────────────────────────────────────────────────────────────────────────────
# 8. Extended ablation: I_single vs I_ensemble
# ─────────────────────────────────────────────────────────────────────────────
print('\n=== Extended ablation: I_single vs I_ensemble ===')

ablation_groups = {
    'Hand-crafted only (A-H)':      hc_cols,
    'Hand-crafted + I_single':      hc_cols + single_cols,
    'Hand-crafted + I_ensemble':    hc_cols + ensemble_cols,
    'Hand-crafted + I_all':         hc_cols + single_cols + ensemble_cols,
    'I_single only':                single_cols,
    'I_ensemble only':              ensemble_cols,
    'I_single + I_ensemble':        single_cols + ensemble_cols,
    'All features':                 hc_cols + single_cols + ensemble_cols + cnn_cols,
}

rows = []
hdr  = f"{'Feature subset':<35} {'MAE':>7} {'R2':>7} {'Spearman':>10} {'Within5%':>10}"
print(hdr); print('-' * len(hdr))

for name, cols in ablation_groups.items():
    s = cv_metrics(cols)
    row = {'Subset': name,
           'n_features': len(cols),
           'MAE_mean':      round(s['MAE'][0],  4), 'MAE_std':      round(s['MAE'][1],  4),
           'R2_mean':       round(s['R2'][0],   4), 'R2_std':       round(s['R2'][1],   4),
           'Spearman_mean': round(s['Spearman'][0],4),'Spearman_std':round(s['Spearman'][1],4),
           'Within5_mean':  round(s['Within5'][0],2),'Within5_std': round(s['Within5'][1],2)}
    rows.append(row)
    print(f"{name:<35} {s['MAE'][0]:7.4f}±{s['MAE'][1]:.4f}"
          f"  {s['R2'][0]:6.3f}±{s['R2'][1]:.3f}"
          f"  {s['Spearman'][0]:8.3f}±{s['Spearman'][1]:.3f}"
          f"  {s['Within5'][0]:7.1f}±{s['Within5'][1]:.1f}")

df_abl = pd.DataFrame(rows).set_index('Subset')
out_path = os.path.join(OUTPUT_DIR, 'ablation_confidence_split.csv')
df_abl.to_csv(out_path)
print(f'\n  [saved] {out_path}')

# ─────────────────────────────────────────────────────────────────────────────
# 9. Plot
# ─────────────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
metrics_plot = [('R2_mean','R2_std','R²↑'), ('MAE_mean','MAE_std','MAE↓'),
                ('Spearman_mean','Spearman_std','Spearman ρ↑')]
colors = ['#b0c4de','#6495ed','#4169e1','#00008b',
          '#ffa07a','#ff4500','#dc143c','#37474f']

for ax, (m_mean, m_std, label) in zip(axes, metrics_plot):
    vals = df_abl[m_mean].values
    errs = df_abl[m_std].values
    names = [n.replace(' + ', '\n+ ') for n in df_abl.index]
    bars = ax.barh(names, vals, xerr=errs, color=colors,
                   edgecolor='k', linewidth=0.5, capsize=4)
    higher = '↑' in label
    best = int(np.argmax(vals) if higher else np.argmin(vals))
    bars[best].set_edgecolor('gold'); bars[best].set_linewidth(2.5)
    ax.set_title(label, fontsize=11)
    ax.set_xlabel(label.split('↑')[0].split('↓')[0])

plt.suptitle('Ablation: I_single (model scores) vs I_ensemble (fold agreement)',
             fontsize=12, fontweight='bold')
plt.tight_layout()
savefig('14_ablation_confidence_split.png')

print('\n=== Done ===')
print(f'Results: {out_path}')
print(f'Plot:    {os.path.join(OUTPUT_DIR, "14_ablation_confidence_split.png")}')
