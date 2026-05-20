"""
Microfibre IoU Meta-Learner — Glass dataset
============================================
Equivalent pipeline to the CA study but using:
  - Dataset : femartip/microfibres_Glass_filter  (1,203 images)
  - Model   : Glass_final_model (5-fold Mask-RCNN ensemble)

Outputs saved to: outputs_glass/
Caches:
  cache_raw_scores.pkl   — raw per-detection scores + IoUs + conf features
  cache_handcrafted.pkl  — hand-crafted features
  cache_cnn_pca.pkl      — ResNet-50 PCA embeddings

Ablation 1 (feature groups): 7 subsets
Ablation 2 (I_single vs I_ensemble): 8 subsets
"""

import os, warnings, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import cv2, torch, joblib
import torchvision.models as tv_models
import torchvision.transforms as tv_transforms

from datasets import load_dataset
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import KFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern, hog
from skimage.filters import sobel, gabor
from scipy.stats import spearmanr, skew, kurtosis as scipy_kurt
import xgboost as xgb

warnings.filterwarnings('ignore')

from detectron2.config import get_cfg
from detectron2.engine import DefaultPredictor
from detectron2.utils.logger import setup_logger
setup_logger()

# ── Config ─────────────────────────────────────────────────────────────────────
DATASET_ID   = 'femartip/microfibres_Glass_filter'
MODEL_DIR    = '/home/cesar/MFP/Glass_final_model'
OUTPUT_DIR   = '/home/cesar/MFP/outputs_glass'
N_FOLDS      = 5
SCORE_THRESH = 0.3
SEED         = 42
EPSILON      = 0.05
DEVICE       = 'cuda:0'
CNN_PCA_DIMS = 32
PATCH_GRID   = 4
GABOR_FREQS  = [0.1, 0.3]
GABOR_THETAS = [0, np.pi/4, np.pi/2, 3*np.pi/4]

os.makedirs(OUTPUT_DIR, exist_ok=True)

CACHE_RAW  = os.path.join(OUTPUT_DIR, 'cache_raw_scores.pkl')
CACHE_HC   = os.path.join(OUTPUT_DIR, 'cache_handcrafted.pkl')
CACHE_CNN  = os.path.join(OUTPUT_DIR, 'cache_cnn_pca.pkl')

def savefig(name):
    path = os.path.join(OUTPUT_DIR, name)
    plt.savefig(path, dpi=120, bbox_inches='tight')
    plt.close()
    print(f'  [saved] {path}')

# ═══════════════════════════════════════════════════════════════════════════════
# 1. Dataset
# ═══════════════════════════════════════════════════════════════════════════════
print('\n=== Loading Glass dataset ===')
ds = load_dataset(DATASET_ID)['train']
print(f'  {len(ds)} images')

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
    if img.ndim == 2:     img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    elif img.shape[2]==4: img = img[:, :, :3]
    raw_images.append(img); raw_masks.append(msk)

n         = len(raw_images)
indices   = np.random.default_rng(SEED).permutation(n)
n_val     = int(n * 0.2)
val_idx   = indices[:n_val]
train_idx = indices[n_val:]
print(f'  train={len(train_idx)}  val={len(val_idx)}')

# ═══════════════════════════════════════════════════════════════════════════════
# 2. Mask-RCNN predictors
#    NOTE: Glass model has checkpoints in MODEL_DIR root (not in subfolders)
# ═══════════════════════════════════════════════════════════════════════════════
def build_predictor(fold_idx):
    cfg      = get_cfg()
    cfg_path = os.path.join(MODEL_DIR, f'config_0_{fold_idx}.yaml')
    if not os.path.exists(cfg_path):
        cfg_path = os.path.join(MODEL_DIR, 'config.yaml')
    cfg.merge_from_file(cfg_path)
    # Glass checkpoints are directly in MODEL_DIR (no subfolder per fold)
    cfg.MODEL.WEIGHTS = os.path.join(MODEL_DIR, f'model_final0_{fold_idx}.pth')
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = SCORE_THRESH
    cfg.MODEL.DEVICE = DEVICE
    cfg.freeze()
    return DefaultPredictor(cfg)

# ═══════════════════════════════════════════════════════════════════════════════
# 3. Raw scores cache (GPU inference)
# ═══════════════════════════════════════════════════════════════════════════════
def compute_iou(gt, pred):
    inter = np.logical_and(gt, pred).sum()
    union = np.logical_or(gt, pred).sum()
    return 1.0 if union == 0 else float(inter) / float(union)

if os.path.exists(CACHE_RAW):
    print(f'\n=== Loading raw scores cache ===')
    raw_cache         = joblib.load(CACHE_RAW)
    raw_scores        = raw_cache['raw_scores']
    all_ious          = np.array(raw_cache['ious'])
    all_conf_single   = raw_cache['conf_single']
    all_conf_ensemble = raw_cache['conf_ensemble']
    all_pred_masks    = raw_cache['pred_masks']
else:
    print('\n=== GPU inference (Glass ensemble) ===')
    predictors = [build_predictor(f) for f in range(N_FOLDS)]
    raw_scores, all_ious, all_conf_single, all_conf_ensemble, all_pred_masks = [], [], [], [], []

    for i, (img, msk) in enumerate(zip(raw_images, raw_masks)):
        if i % 100 == 0: print(f'  {i}/{n}...', flush=True)
        img_bgr  = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        vote_map = np.zeros(img.shape[:2], dtype=np.float32)
        fold_scores_raw, n_inst_fold, area_fold = [], [], []

        for pred in predictors:
            with torch.no_grad():
                out = pred(img_bgr)
            inst   = out['instances'].to('cpu')
            n_inst = len(inst)
            n_inst_fold.append(float(n_inst))
            if n_inst == 0:
                fold_scores_raw.append([0.0]); area_fold.append(0.0)
            else:
                fold_scores_raw.append(inst.scores.numpy().tolist())
                fmask = inst.pred_masks.numpy().any(axis=0).astype(np.float32)
                vote_map += fmask
                area_fold.append(float(fmask.mean()))

        binary = (vote_map > (N_FOLDS / 2)).astype(np.uint8)
        all_ious.append(compute_iou(msk, binary))
        all_pred_masks.append(binary)
        raw_scores.append(fold_scores_raw)

        all_s = np.array([s for fold in fold_scores_raw for s in fold], dtype=np.float32)
        hist, _ = np.histogram(all_s, bins=10, range=(0,1))
        hist = hist / (hist.sum() + 1e-9)
        entropy = float(-np.sum(hist * np.log(hist + 1e-9)))

        all_conf_single.append({
            'conf_n_inst_single':    float(np.mean(n_inst_fold)),
            'conf_score_mean':       float(all_s.mean()),
            'conf_score_max':        float(all_s.max()),
            'conf_score_min':        float(all_s.min()),
            'conf_score_std':        float(all_s.std()),
            'conf_score_p25':        float(np.percentile(all_s, 25)),
            'conf_score_p75':        float(np.percentile(all_s, 75)),
            'conf_score_entropy':    entropy,
            'conf_n_high_conf':      float((all_s > 0.7).sum()),
            'conf_n_low_conf':       float((all_s < 0.5).sum()),
            'conf_pred_area_single': float(np.mean(area_fold)),
        })
        all_conf_ensemble.append({
            'conf_n_inst_std':     float(np.std(n_inst_fold)),
            'conf_n_inst_max':     float(np.max(n_inst_fold)),
            'conf_n_inst_total':   float(np.sum(n_inst_fold)),
            'conf_pred_area_std':  float(np.std(area_fold)),
            'conf_fold_agreement': float(vote_map.std()),
        })

    all_ious = np.array(all_ious)
    joblib.dump({'raw_scores': raw_scores, 'ious': all_ious,
                 'conf_single': all_conf_single, 'conf_ensemble': all_conf_ensemble,
                 'pred_masks': all_pred_masks}, CACHE_RAW)
    print(f'  [saved] {CACHE_RAW}')

y = all_ious
print(f'  IoU  mean={y.mean():.3f}  std={y.std():.3f}  min={y.min():.3f}  max={y.max():.3f}')

# ── Plots: IoU distribution + overlay grid ────────────────────────────────────
plt.figure(figsize=(8,3))
plt.hist(y, bins=30, edgecolor='k', color='#2980b9')
plt.xlabel('IoU'); plt.ylabel('Count')
plt.title('IoU distribution — Glass dataset (Mask-RCNN ensemble)')
plt.tight_layout(); savefig('02_iou_distribution.png')

fig, axes = plt.subplots(3, 3, figsize=(11,11))
for ax, i in zip(axes.flat, np.linspace(0, n-1, 9, dtype=int)):
    overlay = raw_images[i].copy()
    overlay[raw_masks[i]==1] = [255,0,0]
    pm = all_pred_masks[i]
    overlay[pm==1] = np.clip(overlay[pm==1].astype(int)+[0,80,0],0,255).astype(np.uint8)
    ax.imshow(overlay); ax.set_title(f'idx={i}  IoU={y[i]:.3f}', fontsize=8); ax.axis('off')
plt.suptitle('Red=GT  Green=Prediction  (Glass dataset)', fontsize=11)
plt.tight_layout(); savefig('03_mask_overlay_grid.png')

# ═══════════════════════════════════════════════════════════════════════════════
# 4. Hand-crafted features
# ═══════════════════════════════════════════════════════════════════════════════
def extract_intensity_features(gray):
    flat = gray.flatten().astype(np.float32)
    return {'int_mean': float(flat.mean()), 'int_std': float(flat.std()),
            'int_p5': float(np.percentile(flat,5)), 'int_p25': float(np.percentile(flat,25)),
            'int_p50': float(np.percentile(flat,50)), 'int_p75': float(np.percentile(flat,75)),
            'int_p95': float(np.percentile(flat,95)), 'int_skew': float(skew(flat)),
            'int_kurt': float(scipy_kurt(flat)), 'int_range': float(flat.max()-flat.min())}

def extract_glcm_features(gray):
    g64  = (gray//4).astype(np.uint8)
    glcm = graycomatrix(g64, distances=[1,3], angles=[0,np.pi/4,np.pi/2,3*np.pi/4],
                        levels=64, symmetric=True, normed=True)
    feats = {}
    for prop in ['contrast','dissimilarity','homogeneity','energy','correlation']:
        vals = graycoprops(glcm, prop).flatten()
        feats[f'glcm_{prop}_mean'] = float(vals.mean())
        feats[f'glcm_{prop}_std']  = float(vals.std())
    return feats

def extract_lbp_features(gray, n_points=24, radius=3, n_bins=32):
    lbp = local_binary_pattern(gray, n_points, radius, method='uniform')
    hist, _ = np.histogram(lbp.ravel(), bins=n_bins, range=(0,n_points+2), density=True)
    return {f'lbp_{i}': float(v) for i, v in enumerate(hist)}

def extract_edge_features(gray):
    edge = sobel(gray.astype(np.float32)/255.0).flatten()
    return {'edge_mean': float(edge.mean()), 'edge_std': float(edge.std()),
            'edge_ratio': float((edge>0.05).mean()), 'edge_p75': float(np.percentile(edge,75)),
            'edge_p95': float(np.percentile(edge,95))}

def extract_fft_features(gray):
    mag = np.abs(np.fft.fftshift(np.fft.fft2(gray.astype(np.float32))))**2
    h, w = mag.shape; cy, cx = h//2, w//2
    Y, X = np.ogrid[:h,:w]; dist = np.sqrt((Y-cy)**2+(X-cx)**2)
    r_max = min(cy, cx)
    low  = mag[dist < 0.1*r_max].sum()
    mid  = mag[(dist>=0.1*r_max)&(dist<0.5*r_max)].sum()
    high = mag[dist >= 0.5*r_max].sum()
    total = low+mid+high+1e-9
    return {'fft_low_ratio': float(low/total), 'fft_mid_ratio': float(mid/total),
            'fft_high_ratio': float(high/total), 'fft_log_energy': float(np.log1p(total))}

def extract_gabor_features(gray):
    feats = {}; img_f = gray.astype(np.float32)/255.0
    for freq in GABOR_FREQS:
        for theta in GABOR_THETAS:
            real, _ = gabor(img_f, frequency=freq, theta=theta)
            key = f'gabor_f{freq:.1f}_t{theta:.2f}'
            feats[f'{key}_mean'] = float(real.mean()); feats[f'{key}_std'] = float(real.std())
    return feats

def extract_hog_features(gray):
    resized = cv2.resize(gray,(128,128))
    fd = hog(resized, orientations=9, pixels_per_cell=(16,16),
             cells_per_block=(2,2), feature_vector=True).reshape(-1,9)
    feats = {f'hog_bin{b}_mean': float(fd[:,b].mean()) for b in range(9)}
    feats.update({f'hog_bin{b}_std': float(fd[:,b].std()) for b in range(9)})
    feats['hog_energy'] = float((fd**2).sum()); return feats

def extract_patch_features(gray, ng=PATCH_GRID):
    h, w = gray.shape; ph, pw = h//ng, w//ng
    feats = {}; pmeans, pstds, pedges = [], [], []
    for r in range(ng):
        for c in range(ng):
            patch = gray[r*ph:(r+1)*ph, c*pw:(c+1)*pw].astype(np.float32)
            pm, ps, pe = float(patch.mean()), float(patch.std()), float(sobel(patch/255.0).mean())
            pmeans.append(pm); pstds.append(ps); pedges.append(pe)
            feats[f'patch_{r}{c}_mean']=pm; feats[f'patch_{r}{c}_std']=ps; feats[f'patch_{r}{c}_edge']=pe
    feats['patch_mean_var']=float(np.var(pmeans)); feats['patch_std_var']=float(np.var(pstds))
    feats['patch_edge_var']=float(np.var(pedges))
    feats['patch_mean_cv']=float(np.std(pmeans)/(np.mean(pmeans)+1e-9))
    return feats

def extract_all_handcrafted(img_rgb):
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    feat = {}
    feat.update(extract_intensity_features(gray))
    feat.update(extract_glcm_features(gray))
    feat.update(extract_lbp_features(gray))
    feat.update(extract_edge_features(gray))
    feat.update(extract_fft_features(gray))
    feat.update(extract_gabor_features(gray))
    feat.update(extract_hog_features(gray))
    feat.update(extract_patch_features(gray))
    return feat

if os.path.exists(CACHE_HC):
    print(f'\n=== Loading hand-crafted cache ===')
    handcrafted_list = joblib.load(CACHE_HC)
else:
    print('\n=== Extracting hand-crafted features ===')
    handcrafted_list = []
    for i, img in enumerate(raw_images):
        if i % 100 == 0: print(f'  {i}/{n}...', flush=True)
        handcrafted_list.append(extract_all_handcrafted(img))
    joblib.dump(handcrafted_list, CACHE_HC); print(f'  [saved] {CACHE_HC}')

# ═══════════════════════════════════════════════════════════════════════════════
# 5. CNN PCA embeddings
# ═══════════════════════════════════════════════════════════════════════════════
if os.path.exists(CACHE_CNN):
    print(f'\n=== Loading CNN PCA cache ===')
    cnn_cache = joblib.load(CACHE_CNN); cnn_pca = cnn_cache['cnn_pca']
else:
    print('\n=== ResNet-50 embeddings ===')
    resnet = tv_models.resnet50(weights=tv_models.ResNet50_Weights.IMAGENET1K_V1).eval()
    extractor = torch.nn.Sequential(*list(resnet.children())[:-1]).to(DEVICE)
    transform = tv_transforms.Compose([
        tv_transforms.ToPILImage(), tv_transforms.Resize((224,224)),
        tv_transforms.ToTensor(),
        tv_transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
    ])
    def get_emb(img):
        t = transform(img).unsqueeze(0).to(DEVICE)
        with torch.no_grad(): return extractor(t).squeeze().cpu().numpy()
    cnn_raw = np.stack([get_emb(img) for img in raw_images])
    pca = PCA(n_components=CNN_PCA_DIMS, random_state=SEED)
    pca.fit(cnn_raw[train_idx]); cnn_pca = pca.transform(cnn_raw)
    joblib.dump({'cnn_pca': cnn_pca, 'pca': pca}, CACHE_CNN); print(f'  [saved] {CACHE_CNN}')

# ═══════════════════════════════════════════════════════════════════════════════
# 6. Feature matrices
# ═══════════════════════════════════════════════════════════════════════════════
df_hc       = pd.DataFrame(handcrafted_list)
df_single   = pd.DataFrame(all_conf_single)
df_ensemble = pd.DataFrame(all_conf_ensemble)
df_cnn      = pd.DataFrame(cnn_pca, columns=[f'cnn_pca_{i}' for i in range(CNN_PCA_DIMS)])

hc_cols  = df_hc.columns.tolist()
s_cols   = df_single.columns.tolist()
e_cols   = df_ensemble.columns.tolist()
cnn_cols = df_cnn.columns.tolist()
conf_cols= s_cols + e_cols

X_full = pd.concat([df_hc, df_single, df_ensemble, df_cnn], axis=1)
print(f'\nFeature matrix: {X_full.shape}')
print(f'  HC={len(hc_cols)}  I_single={len(s_cols)}  I_ensemble={len(e_cols)}  CNN={len(cnn_cols)}')

# ═══════════════════════════════════════════════════════════════════════════════
# 7. Helpers
# ═══════════════════════════════════════════════════════════════════════════════
def compute_metrics(y_true, y_pred):
    mae   = mean_absolute_error(y_true, y_pred)
    rmse  = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2    = r2_score(y_true, y_pred)
    rho,_ = spearmanr(y_true, y_pred)
    nz    = y_true != 0
    mape  = float(np.mean(np.abs((y_true[nz]-y_pred[nz])/y_true[nz]))*100) if nz.any() else float('nan')
    w5    = float(np.mean(np.abs(y_true-y_pred)<=EPSILON)*100)
    return dict(MAE=mae, RMSE=rmse, R2=r2, Spearman=float(rho), MAPE=mape, WithinEps=w5)

def make_xgb():
    return Pipeline([('sc', StandardScaler()),
                     ('m', xgb.XGBRegressor(n_estimators=400, max_depth=6, learning_rate=0.03,
                                             subsample=0.8, colsample_bytree=0.7,
                                             reg_alpha=0.1, reg_lambda=1.0,
                                             random_state=SEED, verbosity=0))])

kf = KFold(n_splits=5, shuffle=True, random_state=SEED)

# ═══════════════════════════════════════════════════════════════════════════════
# 8. Main model comparison (full dataset split + CV)
# ═══════════════════════════════════════════════════════════════════════════════
print('\n=== Model comparison ===')
X_all = X_full.values
X_tr  = X_all[train_idx]; y_tr = y[train_idx]
X_vl  = X_all[val_idx];   y_vl = y[val_idx]

models = {
    'Mean predictor':    DummyRegressor(strategy='mean'),
    'Median predictor':  DummyRegressor(strategy='median'),
    'Linear Regression': Pipeline([('sc',StandardScaler()),('m',LinearRegression())]),
    'Ridge Regression':  Pipeline([('sc',StandardScaler()),('m',Ridge())]),
    'Random Forest':     Pipeline([('sc',StandardScaler()),('m',RandomForestRegressor(n_estimators=300,random_state=SEED,n_jobs=-1))]),
    'XGBoost':           Pipeline([('sc',StandardScaler()),('m',xgb.XGBRegressor(n_estimators=400,max_depth=6,learning_rate=0.03,subsample=0.8,colsample_bytree=0.7,random_state=SEED,verbosity=0))]),
    'Gradient Boosting': Pipeline([('sc',StandardScaler()),('m',GradientBoostingRegressor(n_estimators=300,max_depth=5,learning_rate=0.05,subsample=0.8,random_state=SEED))]),
    'MLP':               Pipeline([('sc',StandardScaler()),('m',MLPRegressor(hidden_layer_sizes=(256,128,64),max_iter=800,early_stopping=True,random_state=SEED))]),
}

results_full = {}
for name, mdl in models.items():
    mdl.fit(X_tr, y_tr); yp = mdl.predict(X_vl)
    m = compute_metrics(y_vl, yp); results_full[name] = m
    print(f"  {name:<22} R²={m['R2']:.4f}  MAE={m['MAE']:.4f}  ρ={m['Spearman']:.4f}")

df_res = pd.DataFrame(results_full).T
df_res.to_csv(os.path.join(OUTPUT_DIR, 'results_table.csv'))

# CV
print('\n=== 5-fold CV ===')
cv_rows = []
for name, mdl in models.items():
    m_scores = cross_val_score(mdl, X_all, y, cv=kf, scoring='r2')
    mae_scores = -cross_val_score(mdl, X_all, y, cv=kf, scoring='neg_mean_absolute_error')
    rho_scores = []
    for tr, te in kf.split(X_all):
        mdl.fit(X_all[tr], y[tr]); rho_scores.append(spearmanr(y[te], mdl.predict(X_all[te]))[0])
    cv_rows.append({'Model': name,
                    'R2_mean': np.mean(m_scores), 'R2_std': np.std(m_scores),
                    'MAE_mean': np.mean(mae_scores), 'MAE_std': np.std(mae_scores),
                    'Spearman_mean': np.mean(rho_scores), 'Spearman_std': np.std(rho_scores)})
    print(f"  {name:<22} R²={np.mean(m_scores):.4f}±{np.std(m_scores):.4f}")

pd.DataFrame(cv_rows).to_csv(os.path.join(OUTPUT_DIR, 'cv_results.csv'), index=False)

# Bar chart
fig, axes = plt.subplots(1,3,figsize=(14,4))
fig.suptitle('Model comparison — Glass dataset', fontsize=12, fontweight='bold')
names  = list(results_full.keys())
colors = ['#b0b0b0']*4 + ['#2196F3','#4CAF50','#FF9800','#FF5722']
for ax, metric in zip(axes, ['R2','MAE','Spearman']):
    vals = [results_full[n][metric] for n in names]
    bars = ax.bar(range(len(names)), vals, color=colors, edgecolor='k', lw=0.5)
    ax.set_xticks(range(len(names))); ax.set_xticklabels([n.replace(' ','\n') for n in names], fontsize=7)
    ax.axvline(3.5, color='k', linestyle='--', lw=0.8, alpha=0.5)
    ax.set_title(metric, fontsize=10); ax.grid(axis='y', alpha=0.3)
plt.tight_layout(); savefig('04_metrics_bar_chart.png')

# Best model scatter
best_name = max(results_full, key=lambda k: results_full[k]['R2'])
best_mdl  = models[best_name]
best_mdl.fit(X_tr, y_tr); y_pred_best = best_mdl.predict(X_vl)
plt.figure(figsize=(5,5))
plt.scatter(y_vl, y_pred_best, alpha=0.4, s=18, color='#2980b9')
lims = [min(y_vl.min(),y_pred_best.min())-0.02, max(y_vl.max(),y_pred_best.max())+0.02]
plt.plot(lims, lims, 'r--', lw=1); plt.xlim(lims); plt.ylim(lims)
plt.xlabel('True IoU'); plt.ylabel('Predicted IoU')
plt.title(f'{best_name} — R²={results_full[best_name]["R2"]:.3f}  (Glass)')
plt.tight_layout(); savefig('05_scatter_predicted_vs_true.png')

# ═══════════════════════════════════════════════════════════════════════════════
# 9. Feature importance
# ═══════════════════════════════════════════════════════════════════════════════
gb = Pipeline([('sc',StandardScaler()),
               ('m', GradientBoostingRegressor(n_estimators=300,max_depth=5,
                                               learning_rate=0.05,subsample=0.8,
                                               random_state=SEED))])
gb.fit(X_tr, y_tr)
feat_names = X_full.columns.tolist()
importances = gb.named_steps['m'].feature_importances_
top_idx = np.argsort(importances)[::-1][:30]

group_colors = {}
for col in feat_names:
    if col.startswith('int_'):    group_colors[col] = '#3498db'
    elif col.startswith('glcm_'): group_colors[col] = '#2ecc71'
    elif col.startswith('lbp_'):  group_colors[col] = '#e74c3c'
    elif col.startswith('edge_'): group_colors[col] = '#f39c12'
    elif col.startswith('fft_'):  group_colors[col] = '#9b59b6'
    elif col.startswith('gabor_'):group_colors[col] = '#1abc9c'
    elif col.startswith('hog_'):  group_colors[col] = '#e67e22'
    elif col.startswith('patch_'):group_colors[col] = '#34495e'
    elif col.startswith('conf_'): group_colors[col] = '#c0392b'
    elif col.startswith('cnn_'):  group_colors[col] = '#7f8c8d'
    else:                         group_colors[col] = '#95a5a6'

plt.figure(figsize=(12,5))
top_names = [feat_names[i] for i in top_idx]
top_vals  = [importances[i] for i in top_idx]
top_colors= [group_colors[feat_names[i]] for i in top_idx]
plt.bar(range(30), top_vals, color=top_colors, edgecolor='k', lw=0.4)
plt.xticks(range(30), top_names, rotation=60, ha='right', fontsize=7)
plt.ylabel('Feature importance'); plt.title('Top-30 feature importances (Glass, Gradient Boosting)')
plt.tight_layout(); savefig('08_feature_importance.png')

# ═══════════════════════════════════════════════════════════════════════════════
# 10. Ablation 1 — feature group contributions (7 subsets)
# ═══════════════════════════════════════════════════════════════════════════════
def cv_r2(cols):
    X = X_full[cols].values
    scores = {'MAE':[], 'R2':[], 'Spearman':[], 'Within5':[]}
    for tr, te in kf.split(X):
        m = make_xgb(); m.fit(X[tr], y[tr]); yp = m.predict(X[te])
        scores['MAE'].append(mean_absolute_error(y[te], yp))
        scores['R2'].append(r2_score(y[te], yp))
        scores['Spearman'].append(spearmanr(y[te], yp)[0])
        scores['Within5'].append(np.mean(np.abs(y[te]-yp)<=EPSILON)*100)
    return {k: (np.mean(v), np.std(v)) for k, v in scores.items()}

print('\n=== Ablation 1: feature groups ===')
ablation_subsets = {
    'Hand-crafted only (A-H)': hc_cols,
    '+ Confidence':            hc_cols + conf_cols,
    '+ CNN PCA':               hc_cols + cnn_cols,
    'All features':            hc_cols + conf_cols + cnn_cols,
    'Confidence only':         conf_cols,
    'CNN PCA only':            cnn_cols,
    'Conf + CNN':              conf_cols + cnn_cols,
}
abl_rows = []
for label, cols in ablation_subsets.items():
    m = cv_r2(cols)
    abl_rows.append({'Subset': label, 'n_features': len(cols),
                     'MAE': m['MAE'][0], 'R2': m['R2'][0], 'Spearman': m['Spearman'][0],
                     'WithinEps': m['Within5'][0]})
    print(f"  {label:<35} R²={m['R2'][0]:.4f}±{m['R2'][1]:.4f}")

pd.DataFrame(abl_rows).to_csv(os.path.join(OUTPUT_DIR, 'ablation_results.csv'))

fig, (ax1,ax2) = plt.subplots(1,2,figsize=(13,4))
labels = [r['Subset'] for r in abl_rows]
r2vals = [r['R2'] for r in abl_rows]
rhovals= [r['Spearman'] for r in abl_rows]
cols_abl = ['#7f8c8d','#1e8449','#2980b9','#c0392b','#e67e22','#8e44ad','#16a085']
ax1.bar(range(len(labels)), r2vals, color=cols_abl, edgecolor='k',lw=0.5)
ax1.set_xticks(range(len(labels))); ax1.set_xticklabels([l.replace(' (','\n(') for l in labels], fontsize=7, rotation=20,ha='right')
ax1.set_title('R² by feature subset (Glass)'); ax1.grid(axis='y',alpha=0.3)
ax2.bar(range(len(labels)), rhovals, color=cols_abl, edgecolor='k',lw=0.5)
ax2.set_xticks(range(len(labels))); ax2.set_xticklabels([l.replace(' (','\n(') for l in labels], fontsize=7, rotation=20,ha='right')
ax2.set_title('Spearman ρ by feature subset (Glass)'); ax2.grid(axis='y',alpha=0.3)
plt.suptitle('Ablation 1 — Feature group contributions (Glass dataset)', fontsize=11, fontweight='bold')
plt.tight_layout(); savefig('13_ablation.png')

# ═══════════════════════════════════════════════════════════════════════════════
# 11. Ablation 2 — I_single vs I_ensemble
# ═══════════════════════════════════════════════════════════════════════════════
print('\n=== Ablation 2: I_single vs I_ensemble ===')
conf_split_subsets = {
    'Hand-crafted only (A-H)':  hc_cols,
    'Hand-crafted + I_single':  hc_cols + s_cols,
    'Hand-crafted + I_ensemble':hc_cols + e_cols,
    'Hand-crafted + I_all':     hc_cols + s_cols + e_cols,
    'I_single only':            s_cols,
    'I_ensemble only':          e_cols,
    'I_single + I_ensemble':    s_cols + e_cols,
    'All features':             hc_cols + s_cols + e_cols + cnn_cols,
}
cs_rows = []
for label, cols in conf_split_subsets.items():
    m = cv_r2(cols)
    cs_rows.append({'Subset': label, 'n_features': len(cols),
                    'MAE_mean': m['MAE'][0], 'MAE_std': m['MAE'][1],
                    'R2_mean': m['R2'][0], 'R2_std': m['R2'][1],
                    'Spearman_mean': m['Spearman'][0], 'Spearman_std': m['Spearman'][1],
                    'Within5_mean': m['Within5'][0], 'Within5_std': m['Within5'][1]})
    print(f"  {label:<35} R²={m['R2'][0]:.4f}±{m['R2'][1]:.4f}")

pd.DataFrame(cs_rows).to_csv(os.path.join(OUTPUT_DIR, 'ablation_confidence_split.csv'), index=False)

fig, ax = plt.subplots(figsize=(12,4))
labels_cs = [r['Subset'] for r in cs_rows]
r2_cs  = [r['R2_mean'] for r in cs_rows]
err_cs = [r['R2_std']  for r in cs_rows]
bar_colors_cs = ['#7f8c8d','#27ae60','#e67e22','#1e8449','#c0392b','#8e44ad','#2980b9','#34495e']
bars = ax.bar(range(len(labels_cs)), r2_cs, yerr=err_cs, color=bar_colors_cs, edgecolor='k', lw=0.5, capsize=4)
ax.set_xticks(range(len(labels_cs))); ax.set_xticklabels([l.replace('(','\n(') for l in labels_cs], fontsize=8, rotation=20, ha='right')
ax.set_title('Ablation 2: I_single vs I_ensemble — Glass dataset', fontsize=11, fontweight='bold')
ax.set_ylabel('R² (5-fold CV)'); ax.grid(axis='y', alpha=0.3)
for bar, v in zip(bars, r2_cs): ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.01, f'{v:.3f}', ha='center', fontsize=7.5)
plt.tight_layout(); savefig('14_ablation_confidence_split.png')

# ═══════════════════════════════════════════════════════════════════════════════
# 12. Confidence feature correlations
# ═══════════════════════════════════════════════════════════════════════════════
conf_corrs = {col: spearmanr(y, X_full[col].values)[0] for col in conf_cols}
conf_corrs_sorted = dict(sorted(conf_corrs.items(), key=lambda x: abs(x[1]), reverse=True))
plt.figure(figsize=(9,4))
keys = list(conf_corrs_sorted.keys()); vals = list(conf_corrs_sorted.values())
cols_bar = ['#1e8449' if v>=0 else '#c0392b' for v in vals]
plt.bar(range(len(keys)), vals, color=cols_bar, edgecolor='k', lw=0.4)
plt.xticks(range(len(keys)), keys, rotation=60, ha='right', fontsize=8)
plt.axhline(0, color='k', lw=0.8); plt.ylabel('Spearman ρ with IoU')
plt.title('Confidence feature correlations with IoU (Glass)')
plt.tight_layout(); savefig('09_confidence_feature_correlations.png')

print('\n=== ALL DONE ===')
print(f'Results in: {OUTPUT_DIR}')
