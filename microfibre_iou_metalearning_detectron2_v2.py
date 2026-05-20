"""
Microfibre IoU Meta-Learner — Detectron2 Mask-RCNN v2
======================================================
Extended metafeature set:
  Group A  — Intensity stats (10)
  Group B  — GLCM texture (10)
  Group C  — LBP texture (32)
  Group D  — Sobel edges (5)
  Group E  — FFT frequency (4)
  Group F  — GT mask stats (3)
  Group G  — Gabor filter bank (8 orientations × 2 freqs × 2 stats = 32)
  Group H  — HOG descriptor (compact, 36 bins)
  Group I  — Patch-level statistics (4×4 grid: mean/std/edge per patch = 48)
  Group J  — Mask-RCNN confidence features (16): instance count, score
             statistics, predicted mask area, fold agreement, score entropy
  Group K  — ResNet-50 pool5 embeddings → PCA 32 components

Total: ~229 hand-crafted + 32 CNN = ~261 features (before PCA)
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
import torchvision.models as tv_models
import torchvision.transforms as tv_transforms

from datasets import load_dataset
from sklearn.base import BaseEstimator
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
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

# ── Configuration ─────────────────────────────────────────────────────────────
MODEL_DIR    = '/home/cesar/MFP/CA_final_model'
N_FOLDS      = 5
SCORE_THRESH = 0.3
VAL_SPLIT    = 0.2
SEED         = 42
DATASET_ID   = 'femartip/microfibres_CA_filter'
EPSILON      = 0.05
DEVICE       = 'cuda:0'
CNN_PCA_DIMS = 32      # ResNet embedding PCA output dims
PATCH_GRID   = 4       # NxN patch grid for patch-level stats

OUTPUT_DIR = '/home/cesar/MFP/outputs_d2_v2'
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

n = len(raw_images)
indices   = np.random.default_rng(SEED).permutation(n)
n_val     = int(n * VAL_SPLIT)
val_idx   = indices[:n_val]
train_idx = indices[n_val:]


# ── 3. Mask-RCNN predictors ───────────────────────────────────────────────────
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


# ── 4. Inference + confidence feature collection ──────────────────────────────
def predict_and_collect(img_rgb):
    """
    Run the 5-fold ensemble on one image.
    Returns:
      binary_mask  : HxW uint8 (majority vote)
      conf_feats   : dict of confidence/instance features (Group J)
    """
    h, w = img_rgb.shape[:2]
    img_bgr  = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    vote_map = np.zeros((h, w), dtype=np.float32)

    n_instances_per_fold = []
    scores_all           = []
    mask_areas_per_fold  = []

    for predictor in predictors:
        with torch.no_grad():
            out = predictor(img_bgr)
        inst = out['instances'].to('cpu')
        n    = len(inst)
        n_instances_per_fold.append(float(n))

        if n == 0:
            scores_all.append([0.0])
            mask_areas_per_fold.append(0.0)
            continue

        scores = inst.scores.numpy().tolist()
        scores_all.append(scores)
        fold_mask = inst.pred_masks.numpy().any(axis=0).astype(np.float32)
        vote_map += fold_mask
        mask_areas_per_fold.append(float(fold_mask.mean()))

    binary = (vote_map > (N_FOLDS / 2)).astype(np.uint8)

    # Flatten scores for global stats
    all_scores = [s for fold_s in scores_all for s in fold_s]
    all_scores = np.array(all_scores, dtype=np.float32)

    # Fold agreement: std of vote_map (0=unanimous, high=disagreement)
    fold_agreement = float(vote_map.std())

    # Score entropy (uncertainty proxy)
    hist, _ = np.histogram(all_scores, bins=10, range=(0, 1))
    hist = hist / (hist.sum() + 1e-9)
    score_entropy = float(-np.sum(hist * np.log(hist + 1e-9)))

    conf_feats = {
        'conf_n_inst_mean':    float(np.mean(n_instances_per_fold)),
        'conf_n_inst_std':     float(np.std(n_instances_per_fold)),
        'conf_n_inst_max':     float(np.max(n_instances_per_fold)),
        'conf_n_inst_total':   float(np.sum(n_instances_per_fold)),
        'conf_score_mean':     float(all_scores.mean()),
        'conf_score_max':      float(all_scores.max()),
        'conf_score_min':      float(all_scores.min()),
        'conf_score_std':      float(all_scores.std()),
        'conf_score_p25':      float(np.percentile(all_scores, 25)),
        'conf_score_p75':      float(np.percentile(all_scores, 75)),
        'conf_score_entropy':  score_entropy,
        'conf_n_high_conf':    float((all_scores > 0.7).sum()),
        'conf_n_low_conf':     float((all_scores < 0.5).sum()),
        'conf_pred_area_mean': float(np.mean(mask_areas_per_fold)),
        'conf_pred_area_std':  float(np.std(mask_areas_per_fold)),
        'conf_fold_agreement': fold_agreement,
    }
    return binary, conf_feats


def compute_iou(y_true, y_pred_mask):
    intersection = np.logical_and(y_true, y_pred_mask).sum()
    union        = np.logical_or(y_true, y_pred_mask).sum()
    return 1.0 if union == 0 else float(intersection) / float(union)


print('\n=== Ensemble inference on all images ===')
all_ious       = []
all_pred_masks = []
all_conf_feats = []
for i, (img, msk) in enumerate(zip(raw_images, raw_masks)):
    if i % 100 == 0:
        print(f'  {i}/{len(raw_images)}...')
    pred_mask, conf = predict_and_collect(img)
    all_ious.append(compute_iou(msk, pred_mask))
    all_pred_masks.append(pred_mask)
    all_conf_feats.append(conf)

all_ious = np.array(all_ious)
print(f'IoU  mean={all_ious.mean():.3f}  std={all_ious.std():.3f}  '
      f'min={all_ious.min():.3f}  max={all_ious.max():.3f}')

plt.figure(figsize=(8, 3))
plt.hist(all_ious, bins=30, edgecolor='k')
plt.xlabel('IoU'); plt.ylabel('Count')
plt.title('Distribution of per-image IoU scores (Mask-RCNN ensemble v2)')
plt.tight_layout(); savefig('02_iou_distribution.png')

fig, axes = plt.subplots(3, 3, figsize=(11, 11))
for ax, i in zip(axes.flat, np.linspace(0, n-1, 9, dtype=int)):
    overlay = raw_images[i].copy()
    overlay[raw_masks[i] == 1]     = [255, 0, 0]
    overlay[all_pred_masks[i] == 1] = np.clip(
        overlay[all_pred_masks[i] == 1].astype(int) + [0, 80, 0], 0, 255).astype(np.uint8)
    ax.imshow(overlay)
    ax.set_title(f'idx={i}  IoU={all_ious[i]:.3f}', fontsize=8)
    ax.axis('off')
plt.suptitle('Red=GT  Green=Mask-RCNN prediction', fontsize=11)
plt.tight_layout(); savefig('03_mask_overlay_grid.png')


# ── 5. ResNet-50 embeddings (Group K) ────────────────────────────────────────
print('\n=== Extracting ResNet-50 pool5 embeddings ===')
resnet = tv_models.resnet50(weights=tv_models.ResNet50_Weights.IMAGENET1K_V1)
resnet.eval()
# Remove final FC layer → output of avgpool is 2048-dim
feature_extractor = torch.nn.Sequential(*list(resnet.children())[:-1])
feature_extractor = feature_extractor.to(DEVICE)

cnn_transform = tv_transforms.Compose([
    tv_transforms.ToPILImage(),
    tv_transforms.Resize((224, 224)),
    tv_transforms.ToTensor(),
    tv_transforms.Normalize(mean=[0.485, 0.456, 0.406],
                            std= [0.229, 0.224, 0.225]),
])

def extract_cnn_embedding(img_rgb):
    t = cnn_transform(img_rgb).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        emb = feature_extractor(t).squeeze().cpu().numpy()  # (2048,)
    return emb

print('  Computing CNN embeddings for all images...')
cnn_embeddings = np.stack([extract_cnn_embedding(img) for img in raw_images])
print(f'  Embeddings shape: {cnn_embeddings.shape}')

# PCA fitted on training set only, applied to all
pca = PCA(n_components=CNN_PCA_DIMS, random_state=SEED)
pca.fit(cnn_embeddings[train_idx])
cnn_pca = pca.transform(cnn_embeddings)
print(f'  PCA explained variance: {pca.explained_variance_ratio_.sum():.3f}')
cnn_feature_names = [f'cnn_pca_{i}' for i in range(CNN_PCA_DIMS)]


# ── 6. Hand-crafted metafeature extraction ───────────────────────────────────

# Group A — Intensity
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

# Group B — GLCM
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

# Group C — LBP
def extract_lbp_features(gray, n_points=24, radius=3, n_bins=32):
    lbp  = local_binary_pattern(gray, n_points, radius, method='uniform')
    hist, _ = np.histogram(lbp.ravel(), bins=n_bins,
                           range=(0, n_points + 2), density=True)
    return {f'lbp_{i}': float(v) for i, v in enumerate(hist)}

# Group D — Sobel edges
def extract_edge_features(gray):
    edge = sobel(gray.astype(np.float32) / 255.0).flatten()
    return {
        'edge_mean':  float(edge.mean()),
        'edge_std':   float(edge.std()),
        'edge_ratio': float((edge > 0.05).mean()),
        'edge_p75':   float(np.percentile(edge, 75)),
        'edge_p95':   float(np.percentile(edge, 95)),
    }

# Group E — FFT
def extract_fft_features(gray):
    mag   = np.abs(np.fft.fftshift(np.fft.fft2(gray.astype(np.float32)))) ** 2
    h, w  = mag.shape
    cy, cx = h // 2, w // 2
    Y, X  = np.ogrid[:h, :w]
    dist  = np.sqrt((Y - cy)**2 + (X - cx)**2)
    r_max = min(cy, cx)
    low   = mag[dist < 0.1 * r_max].sum()
    mid   = mag[(dist >= 0.1*r_max) & (dist < 0.5*r_max)].sum()
    high  = mag[dist >= 0.5 * r_max].sum()
    total = low + mid + high + 1e-9
    return {
        'fft_low_ratio':  float(low  / total),
        'fft_mid_ratio':  float(mid  / total),
        'fft_high_ratio': float(high / total),
        'fft_log_energy': float(np.log1p(total)),
    }

# Group F — GT mask stats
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

# Group G — Gabor filter bank
GABOR_FREQS  = [0.1, 0.3]
GABOR_THETAS = [0, np.pi/4, np.pi/2, 3*np.pi/4]

def extract_gabor_features(gray):
    feats = {}
    img_f = gray.astype(np.float32) / 255.0
    for freq in GABOR_FREQS:
        for theta in GABOR_THETAS:
            real, _ = gabor(img_f, frequency=freq, theta=theta)
            key = f'gabor_f{freq:.1f}_t{theta:.2f}'
            feats[f'{key}_mean'] = float(real.mean())
            feats[f'{key}_std']  = float(real.std())
    return feats  # 2 freqs × 4 angles × 2 stats = 16

# Group H — HOG
def extract_hog_features(gray):
    resized = cv2.resize(gray, (128, 128))
    fd = hog(resized, orientations=9, pixels_per_cell=(16, 16),
             cells_per_block=(2, 2), feature_vector=True)
    # Summarise into compact stats (mean/std per orientation bin)
    fd = fd.reshape(-1, 9)
    feats = {}
    for b in range(9):
        feats[f'hog_bin{b}_mean'] = float(fd[:, b].mean())
        feats[f'hog_bin{b}_std']  = float(fd[:, b].std())
    feats['hog_energy'] = float((fd ** 2).sum())
    return feats  # 9×2 + 1 = 19

# Group I — Patch-level statistics (PATCH_GRID × PATCH_GRID)
def extract_patch_features(gray, n=PATCH_GRID):
    h, w = gray.shape
    ph, pw = h // n, w // n
    feats = {}
    patch_means, patch_stds, patch_edges = [], [], []
    for r in range(n):
        for c in range(n):
            patch = gray[r*ph:(r+1)*ph, c*pw:(c+1)*pw].astype(np.float32)
            pmean = float(patch.mean())
            pstd  = float(patch.std())
            pedge = float(sobel(patch / 255.0).mean())
            patch_means.append(pmean)
            patch_stds.append(pstd)
            patch_edges.append(pedge)
            feats[f'patch_{r}{c}_mean'] = pmean
            feats[f'patch_{r}{c}_std']  = pstd
            feats[f'patch_{r}{c}_edge'] = pedge

    # Spatial summary statistics
    feats['patch_mean_var']  = float(np.var(patch_means))
    feats['patch_std_var']   = float(np.var(patch_stds))
    feats['patch_edge_var']  = float(np.var(patch_edges))
    feats['patch_mean_cv']   = float(np.std(patch_means) / (np.mean(patch_means) + 1e-9))
    return feats  # n²×3 + 4 spatial = 52

def extract_all_handcrafted(img_rgb, mask):
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    feat = {}
    feat.update(extract_intensity_features(gray))   # A: 10
    feat.update(extract_glcm_features(gray))        # B: 10
    feat.update(extract_lbp_features(gray))         # C: 32
    feat.update(extract_edge_features(gray))        # D: 5
    feat.update(extract_fft_features(gray))         # E: 4
    feat.update(extract_mask_features(mask))        # F: 3
    feat.update(extract_gabor_features(gray))       # G: 16
    feat.update(extract_hog_features(gray))         # H: 19
    feat.update(extract_patch_features(gray))       # I: 52
    return feat


print('\n=== Extracting hand-crafted metafeatures ===')
handcrafted_list = [extract_all_handcrafted(img, msk)
                    for img, msk in zip(raw_images, raw_masks)]
df_handcrafted = pd.DataFrame(handcrafted_list)

# Confidence features (Group J)
df_conf = pd.DataFrame(all_conf_feats)

# CNN PCA features (Group K)
df_cnn = pd.DataFrame(cnn_pca, columns=cnn_feature_names)

# Combine all feature groups
X_meta = pd.concat([df_handcrafted, df_conf, df_cnn], axis=1)
y_meta = all_ious

print(f'Total feature matrix: {X_meta.shape}')
print(f'  Hand-crafted: {df_handcrafted.shape[1]}')
print(f'  Confidence:   {df_conf.shape[1]}')
print(f'  CNN PCA:      {df_cnn.shape[1]}')


# ── 7. Train / Val Split ──────────────────────────────────────────────────────
X_tr = X_meta.iloc[train_idx].values
y_tr = y_meta[train_idx]
X_vl = X_meta.iloc[val_idx].values
y_vl = y_meta[val_idx]
print(f'Meta-train: {X_tr.shape[0]}   Meta-val: {X_vl.shape[0]}')


# ── 8. Metrics ────────────────────────────────────────────────────────────────
def compute_metrics(y_true, y_pred, epsilon=EPSILON):
    mae   = mean_absolute_error(y_true, y_pred)
    rmse  = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2    = r2_score(y_true, y_pred)
    rho, _= spearmanr(y_true, y_pred)
    nz    = y_true != 0
    mape  = float(np.mean(np.abs((y_true[nz] - y_pred[nz]) / y_true[nz])) * 100) if nz.any() else float('nan')
    w_eps = float(np.mean(np.abs(y_true - y_pred) <= epsilon) * 100)
    return dict(MAE=mae, RMSE=rmse, R2=r2, Spearman=float(rho), MAPE=mape, WithinEps=w_eps)


# ── 9. Baselines ──────────────────────────────────────────────────────────────
class RandomIntervalPredictor(BaseEstimator):
    def fit(self, X, y):
        self.lo_, self.hi_ = float(y.min()), float(y.max())
        return self
    def predict(self, X):
        return np.random.default_rng(SEED).uniform(self.lo_, self.hi_, size=len(X))


baselines = {
    'Mean predictor':    DummyRegressor(strategy='mean'),
    'Median predictor':  DummyRegressor(strategy='median'),
    'Random predictor':  RandomIntervalPredictor(),
    'Linear Regression': Pipeline([('sc', StandardScaler()), ('m', LinearRegression())]),
    'Ridge Regression':  Pipeline([('sc', StandardScaler()), ('m', Ridge(alpha=1.0))]),
}

print('\n=== Baselines ===')
hdr = f"{'Model':<24} {'MAE':>7} {'RMSE':>7} {'R2':>7} {'Spearman':>10} {'MAPE%':>8} {'Within5%':>10}"
print(hdr); print('-' * len(hdr))
baseline_results = {}
for name, mdl in baselines.items():
    mdl.fit(X_tr, y_tr)
    yp = mdl.predict(X_vl)
    m  = compute_metrics(y_vl, yp)
    baseline_results[name] = {'y_pred': yp, **m}
    print(f"{name:<24} {m['MAE']:7.4f} {m['RMSE']:7.4f} {m['R2']:7.4f} "
          f"{m['Spearman']:10.4f} {m['MAPE']:8.2f} {m['WithinEps']:10.1f}")


# ── 10. Meta-Models ───────────────────────────────────────────────────────────
meta_models = {
    'Random Forest': Pipeline([
        ('sc', StandardScaler()),
        ('m',  RandomForestRegressor(n_estimators=300, max_depth=12,
                                     random_state=SEED, n_jobs=-1))
    ]),
    'XGBoost': Pipeline([
        ('sc', StandardScaler()),
        ('m',  xgb.XGBRegressor(n_estimators=400, max_depth=6, learning_rate=0.03,
                                 subsample=0.8, colsample_bytree=0.7,
                                 reg_alpha=0.1, reg_lambda=1.0,
                                 random_state=SEED, verbosity=0))
    ]),
    'Gradient Boosting': Pipeline([
        ('sc', StandardScaler()),
        ('m',  GradientBoostingRegressor(n_estimators=300, max_depth=5,
                                          learning_rate=0.05, subsample=0.8,
                                          random_state=SEED))
    ]),
    'MLP': Pipeline([
        ('sc', StandardScaler()),
        ('m',  MLPRegressor(hidden_layer_sizes=(256, 128, 64), activation='relu',
                            max_iter=800, early_stopping=True,
                            validation_fraction=0.1, random_state=SEED))
    ]),
}

print('\n=== Meta-Models ===')
print(hdr); print('-' * len(hdr))
results = {}
for name, pipe in meta_models.items():
    pipe.fit(X_tr, y_tr)
    yp = pipe.predict(X_vl)
    m  = compute_metrics(y_vl, yp)
    results[name] = {'y_pred': yp, **m}
    print(f"{name:<24} {m['MAE']:7.4f} {m['RMSE']:7.4f} {m['R2']:7.4f} "
          f"{m['Spearman']:10.4f} {m['MAPE']:8.2f} {m['WithinEps']:10.1f}")


# ── 11. Visualisations ────────────────────────────────────────────────────────
all_results    = {**baseline_results, **results}
baseline_names = list(baselines.keys())
model_names    = list(all_results.keys())
bar_colors     = ['#b0b0b0'] * len(baseline_names) + \
                 ['#2196F3', '#4CAF50', '#FF9800', '#FF5722']

df_all = pd.DataFrame(
    {name: {k: v for k, v in res.items() if k != 'y_pred'}
     for name, res in all_results.items()}
).T
print('\n=== Full Results Table ===')
print(df_all.round(4).to_string())
df_all.to_csv(os.path.join(OUTPUT_DIR, 'results_table.csv'))
print(f"  [saved] {os.path.join(OUTPUT_DIR, 'results_table.csv')}")

# Bar chart
show_metrics = ['MAE', 'RMSE', 'R2', 'Spearman', 'Within5pct']
fig, axes = plt.subplots(1, 5, figsize=(22, 4))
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
plt.tight_layout(); savefig('04_metrics_bar_chart.png')

# Scatter
fig, axes = plt.subplots(1, len(meta_models), figsize=(5 * len(meta_models), 4))
for ax, name in zip(axes, meta_models):
    res = results[name]
    ax.scatter(y_vl, res['y_pred'], alpha=0.6, s=20, edgecolors='k', linewidths=0.3)
    lo = min(y_vl.min(), res['y_pred'].min()) - 0.05
    hi = max(y_vl.max(), res['y_pred'].max()) + 0.05
    ax.plot([lo, hi], [lo, hi], 'r--', lw=1.5, label='Perfect')
    ax.set_xlabel('True IoU'); ax.set_ylabel('Predicted IoU')
    ax.set_title(f"{name}\nMAE={res['MAE']:.3f}  R²={res['R2']:.3f}  ρ={res['Spearman']:.3f}")
    ax.legend(fontsize=8)
plt.suptitle('Predicted vs True IoU (validation set)', y=1.02)
plt.tight_layout(); savefig('05_scatter_predicted_vs_true.png')

# Residuals
fig, axes = plt.subplots(1, len(all_results), figsize=(3.2 * len(all_results), 3))
for ax, (name, res) in zip(axes, all_results.items()):
    residuals = y_vl - res['y_pred']
    color = '#b0b0b0' if name in baseline_names else '#2196F3'
    ax.hist(residuals, bins=20, edgecolor='k', color=color)
    ax.axvline(0, color='r', linestyle='--')
    ax.set_xlabel('Residual')
    ax.set_title(name.replace(' ', '\n'), fontsize=7)
plt.suptitle('Residuals (True - Predicted IoU)', fontsize=10)
plt.tight_layout(); savefig('06_residuals.png')

# Calibration
best_name   = min(results, key=lambda k: results[k]['MAE'])
y_pred_best = results[best_name]['y_pred']
bin_edges   = np.linspace(0, 1, 11)
bin_true, bin_pred = [], []
for lo, hi in zip(bin_edges[:-1], bin_edges[1:]):
    m_bin = (y_pred_best >= lo) & (y_pred_best < hi)
    if m_bin.sum() > 0:
        bin_true.append(y_vl[m_bin].mean())
        bin_pred.append(y_pred_best[m_bin].mean())
fig, ax = plt.subplots(figsize=(5, 4))
ax.plot([0, 1], [0, 1], 'r--', label='Perfect')
ax.plot(bin_pred, bin_true, 'o-', label=best_name)
ax.set_xlabel('Mean predicted IoU'); ax.set_ylabel('Mean true IoU')
ax.set_title(f'Calibration — {best_name}'); ax.legend()
plt.tight_layout(); savefig('07_calibration_curve.png')

# Feature importance — top-30, grouped by colour
feature_names = X_meta.columns.tolist()
group_colors  = {}
for fn in feature_names:
    if fn.startswith('int_'):         group_colors[fn] = '#1565c0'
    elif fn.startswith('glcm_'):      group_colors[fn] = '#0277bd'
    elif fn.startswith('lbp_'):       group_colors[fn] = '#00838f'
    elif fn.startswith('edge_'):      group_colors[fn] = '#2e7d32'
    elif fn.startswith('fft_'):       group_colors[fn] = '#558b2f'
    elif fn.startswith('mask_'):      group_colors[fn] = '#6a1b9a'
    elif fn.startswith('gabor_'):     group_colors[fn] = '#ad1457'
    elif fn.startswith('hog_'):       group_colors[fn] = '#e65100'
    elif fn.startswith('patch_'):     group_colors[fn] = '#f9a825'
    elif fn.startswith('conf_'):      group_colors[fn] = '#c62828'
    elif fn.startswith('cnn_pca_'):   group_colors[fn] = '#37474f'
    else:                             group_colors[fn] = '#78909c'

fig, axes = plt.subplots(1, 2, figsize=(18, 7))
for ax, name in zip(axes, ['Random Forest', 'XGBoost']):
    imp  = meta_models[name].named_steps['m'].feature_importances_
    top_k = 30
    idx   = np.argsort(imp)[-top_k:]
    fnames = [feature_names[i] for i in idx]
    fcolors= [group_colors[feature_names[i]] for i in idx]
    ax.barh(fnames, imp[idx], color=fcolors, edgecolor='k', linewidth=0.3)
    ax.set_title(f'{name}: Top-{top_k} Features')
    ax.set_xlabel('Importance')
    ax.tick_params(axis='y', labelsize=7)
plt.tight_layout(); savefig('08_feature_importance.png')

# Colour legend for feature groups
legend_items = [
    ('#1565c0', 'Intensity'), ('#0277bd', 'GLCM'), ('#00838f', 'LBP'),
    ('#2e7d32', 'Sobel edges'), ('#558b2f', 'FFT'), ('#6a1b9a', 'Mask stats'),
    ('#ad1457', 'Gabor'), ('#e65100', 'HOG'), ('#f9a825', 'Patch stats'),
    ('#c62828', 'Confidence (new)'), ('#37474f', 'CNN PCA (new)'),
]
fig, ax = plt.subplots(figsize=(8, 2))
for i, (col, lbl) in enumerate(legend_items):
    ax.barh([i], [1], color=col)
    ax.text(1.05, i, lbl, va='center', fontsize=9)
ax.set_xlim(0, 3); ax.axis('off')
ax.set_title('Feature group colour legend', fontsize=10)
plt.tight_layout(); savefig('08b_feature_legend.png')

# Confidence features — correlation with IoU
conf_cols = [c for c in X_meta.columns if c.startswith('conf_')]
corrs = {c: float(spearmanr(X_meta[c], y_meta)[0]) for c in conf_cols}
corrs = dict(sorted(corrs.items(), key=lambda x: abs(x[1]), reverse=True))
fig, ax = plt.subplots(figsize=(8, 4))
names_c = list(corrs.keys())
vals_c  = list(corrs.values())
cols_c  = ['#c62828' if v >= 0 else '#1565c0' for v in vals_c]
ax.barh(names_c, vals_c, color=cols_c, edgecolor='k', linewidth=0.3)
ax.axvline(0, color='k', lw=0.8)
ax.set_xlabel('Spearman ρ with IoU')
ax.set_title('Confidence feature correlations with true IoU')
plt.tight_layout(); savefig('09_confidence_feature_correlations.png')

# Qualitative analysis
errors = np.abs(y_vl - y_pred_best)
worst5 = np.argsort(errors)[-5:][::-1]
best5  = np.argsort(errors)[:5]

def show_cases(indices_in_val, title, filename):
    fig, axes = plt.subplots(len(indices_in_val), 3,
                             figsize=(10, 3.5 * len(indices_in_val)))
    if len(indices_in_val) == 1: axes = [axes]
    for row, vi in enumerate(indices_in_val):
        gidx = val_idx[vi]
        axes[row][0].imshow(raw_images[gidx]); axes[row][0].axis('off')
        axes[row][0].set_title(f'Image (idx {gidx})')
        axes[row][1].imshow(raw_masks[gidx], cmap='gray'); axes[row][1].axis('off')
        axes[row][1].set_title(f'GT mask | true IoU={y_vl[vi]:.3f}')
        axes[row][2].imshow(all_pred_masks[gidx], cmap='gray'); axes[row][2].axis('off')
        axes[row][2].set_title(f'Pred | meta-pred={y_pred_best[vi]:.3f}  err={errors[vi]:.3f}')
    plt.suptitle(title, fontsize=12)
    plt.tight_layout(); savefig(filename)

show_cases(worst5, f'Worst-5 ({best_name})', '10_worst5_predictions.png')
show_cases(best5,  f'Best-5 ({best_name})',  '11_best5_predictions.png')


# ── 12. Cross-Validation ──────────────────────────────────────────────────────
print('\n=== 5-fold Cross-Validation ===')
X_all = X_meta.values
y_all = y_meta
kf    = KFold(n_splits=5, shuffle=True, random_state=SEED)

cv_records = []
for name, mdl in {**baselines, **meta_models}.items():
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

fig, ax = plt.subplots(figsize=(11, 4))
x = np.arange(len(cv_records))
cv_colors = ['#b0b0b0' if r['is_baseline'] else '#2196F3' for r in cv_records]
ax.bar(x, df_cv['MAE_mean'], yerr=df_cv['MAE_std'],
       color=cv_colors, edgecolor='k', capsize=4)
ax.set_xticks(x)
ax.set_xticklabels(df_cv.index, rotation=20, ha='right', fontsize=8)
ax.axvline(len(baselines) - 0.5, color='k', linestyle='--', lw=0.8, alpha=0.5)
ax.set_ylabel('MAE')
ax.set_title('5-fold CV MAE  (grey = baselines, blue = meta-models)')
plt.tight_layout(); savefig('12_cv_mae_bars.png')


# ── 13. Feature group ablation ────────────────────────────────────────────────
print('\n=== Feature group ablation (XGBoost, val set) ===')
groups = {
    'Hand-crafted only':       [c for c in X_meta.columns if not c.startswith('conf_') and not c.startswith('cnn_')],
    '+ Confidence':            [c for c in X_meta.columns if not c.startswith('cnn_')],
    '+ CNN PCA':               [c for c in X_meta.columns if not c.startswith('conf_')],
    'All features':            list(X_meta.columns),
    'Confidence only':         [c for c in X_meta.columns if c.startswith('conf_')],
    'CNN PCA only':            [c for c in X_meta.columns if c.startswith('cnn_')],
    'Conf + CNN':              [c for c in X_meta.columns if c.startswith('conf_') or c.startswith('cnn_')],
}
ablation_results = {}
xgb_pipe_base = lambda: Pipeline([
    ('sc', StandardScaler()),
    ('m',  xgb.XGBRegressor(n_estimators=400, max_depth=6, learning_rate=0.03,
                             subsample=0.8, colsample_bytree=0.7,
                             random_state=SEED, verbosity=0))
])
for gname, gcols in groups.items():
    Xtr_g = X_meta[gcols].iloc[train_idx].values
    Xvl_g = X_meta[gcols].iloc[val_idx].values
    pipe  = xgb_pipe_base()
    pipe.fit(Xtr_g, y_tr)
    yp    = pipe.predict(Xvl_g)
    m     = compute_metrics(y_vl, yp)
    ablation_results[gname] = m
    print(f"  {gname:<25}  MAE={m['MAE']:.4f}  R2={m['R2']:.4f}  ρ={m['Spearman']:.4f}")

df_abl = pd.DataFrame(ablation_results).T
df_abl.to_csv(os.path.join(OUTPUT_DIR, 'ablation_results.csv'))

fig, axes = plt.subplots(1, 3, figsize=(14, 4))
for ax, metric in zip(axes, ['MAE', 'R2', 'Spearman']):
    vals  = df_abl[metric].values
    names = df_abl.index.tolist()
    higher = metric in ('R2', 'Spearman')
    best  = int(np.argmax(vals) if higher else np.argmin(vals))
    bars  = ax.barh(names, vals, color='#2196F3', edgecolor='k', linewidth=0.5)
    bars[best].set_color('gold'); bars[best].set_edgecolor('k')
    ax.set_title(metric); ax.set_xlabel(metric)
plt.suptitle('Feature group ablation — XGBoost (gold = best)', fontsize=10)
plt.tight_layout(); savefig('13_ablation.png')


# ── 14. Save best model ───────────────────────────────────────────────────────
best_name = min(results, key=lambda k: results[k]['MAE'])
model_path = os.path.join(OUTPUT_DIR, 'meta_model_iou_predictor.pkl')
joblib.dump(meta_models[best_name], model_path)
# Also save PCA so it can be applied to new images
joblib.dump(pca, os.path.join(OUTPUT_DIR, 'resnet_pca.pkl'))
print(f'\nSaved: {model_path}  ({best_name})')
print(f'Saved: {os.path.join(OUTPUT_DIR, "resnet_pca.pkl")}')

sample_feat_hand = pd.DataFrame([extract_all_handcrafted(raw_images[0], raw_masks[0])])
sample_conf      = pd.DataFrame([all_conf_feats[0]])
sample_cnn       = pd.DataFrame(pca.transform(cnn_embeddings[[0]]), columns=cnn_feature_names)
sample_feat      = pd.concat([sample_feat_hand, sample_conf, sample_cnn], axis=1)
pred_iou = meta_models[best_name].predict(sample_feat.values)[0]
print(f'Sample -> predicted IoU: {pred_iou:.4f}  true IoU: {all_ious[0]:.4f}')

print('\n=== Done. All outputs saved to:', OUTPUT_DIR, '===')
