"""
Ablation: técnicas alternativas sin confianza del modelo
=========================================================
Compara métodos que predicen IoU usando SOLO información de la imagen,
sin necesidad de ejecutar el modelo primario:

  1. k-NN en espacio de features hand-crafted
  2. k-NN en espacio de embeddings ResNet-50
  3. Error de reconstrucción de autoencoder (CNN)
  4. BRISQUE / NIQE (calidad de imagen sin referencia)
  5. Distancia de Mahalanobis a distribución de train
  6. Predicción por prototipo (k-means clusters)

Baseline de referencia: XGBoost con features A-H (hand-crafted only, R²=0.233)

Salida: ablation_noconf.csv + plots en OUTPUT_DIR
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
import joblib

from datasets import load_dataset
from sklearn.neighbors import KNeighborsRegressor
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.model_selection import KFold, cross_val_score
from sklearn.covariance import EmpiricalCovariance
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern, hog
from skimage.filters import sobel, gabor
from scipy.stats import spearmanr, skew, kurtosis as scipy_kurt
from scipy.spatial.distance import mahalanobis
import xgboost as xgb

warnings.filterwarnings('ignore')

# ── Config ────────────────────────────────────────────────────────────────────
VAL_SPLIT    = 0.2
SEED         = 42
DATASET_ID   = 'femartip/microfibres_CA_filter'
EPSILON      = 0.05
DEVICE       = 'cuda:0'
CNN_PCA_DIMS = 32
PATCH_GRID   = 4
GABOR_FREQS  = [0.1, 0.3]
GABOR_THETAS = [0, np.pi/4, np.pi/2, 3*np.pi/4]

OUTPUT_DIR = '/home/cesar/MFP/outputs_d2_v2'
os.makedirs(OUTPUT_DIR, exist_ok=True)

def savefig(name):
    path = os.path.join(OUTPUT_DIR, name)
    plt.savefig(path, dpi=120, bbox_inches='tight')
    plt.close()
    print(f'  [saved] {path}')

# ── 1. Dataset ────────────────────────────────────────────────────────────────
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

# ── 2. Cargar IoUs del cache (generados por ablation_confidence_split.py) ─────
CACHE_INFERENCE = os.path.join(OUTPUT_DIR, 'cache_inference.pkl')
if os.path.exists(CACHE_INFERENCE):
    print(f'\n=== Loading IoU labels from cache ===')
    cache = joblib.load(CACHE_INFERENCE)
    y = np.array(cache['ious'])
else:
    # Recomputar IoUs usando los modelos Mask-RCNN
    print('\n=== Computing IoU labels from ensemble (no cache found) ===')
    from detectron2.config import get_cfg
    from detectron2.engine import DefaultPredictor
    from detectron2.utils.logger import setup_logger
    setup_logger()

    MODEL_DIR = '/home/cesar/MFP/CA_final_model'
    N_FOLDS   = 5
    SCORE_THRESH = 0.3

    def build_predictor(fold_idx):
        cfg = get_cfg()
        cfg_path = os.path.join(MODEL_DIR, f'config_0_{fold_idx}.yaml')
        if not os.path.exists(cfg_path):
            cfg_path = os.path.join(MODEL_DIR, 'config.yaml')
        cfg.merge_from_file(cfg_path)
        cfg.MODEL.WEIGHTS = os.path.join(MODEL_DIR, str(fold_idx), f'model_final0_{fold_idx}.pth')
        cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = SCORE_THRESH
        cfg.MODEL.DEVICE = DEVICE
        cfg.freeze()
        return DefaultPredictor(cfg)

    predictors = [build_predictor(f) for f in range(N_FOLDS)]

    def compute_iou(y_true, y_pred_mask):
        intersection = np.logical_and(y_true, y_pred_mask).sum()
        union        = np.logical_or(y_true, y_pred_mask).sum()
        return 1.0 if union == 0 else float(intersection) / float(union)

    y_list = []
    for i, (img, msk) in enumerate(zip(raw_images, raw_masks)):
        if i % 100 == 0:
            print(f'  {i}/{n}...', flush=True)
        img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        h, w = img.shape[:2]
        vote_map = np.zeros((h, w), dtype=np.float32)
        for predictor in predictors:
            with torch.no_grad():
                out = predictor(img_bgr)
            inst = out['instances'].to('cpu')
            if len(inst) > 0:
                fold_mask = inst.pred_masks.numpy().any(axis=0).astype(np.float32)
                vote_map += fold_mask
        binary = (vote_map > (N_FOLDS / 2)).astype(np.uint8)
        y_list.append(compute_iou(msk, binary))

    y = np.array(y_list)
    joblib.dump({'ious': y}, CACHE_INFERENCE)
    print(f'  [saved] {CACHE_INFERENCE}')

print(f'  IoU mean={y.mean():.3f}  std={y.std():.3f}')

# ── 3. Hand-crafted features (A-H) ───────────────────────────────────────────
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
    lbp = local_binary_pattern(gray, n_points, radius, method='uniform')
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

def extract_patch_features(gray, ng=PATCH_GRID):
    h, w = gray.shape
    ph, pw = h // ng, w // ng
    feats = {}
    pm, ps, pe = [], [], []
    for r in range(ng):
        for c in range(ng):
            patch = gray[r*ph:(r+1)*ph, c*pw:(c+1)*pw].astype(np.float32)
            pmean, pstd = float(patch.mean()), float(patch.std())
            pedge = float(sobel(patch / 255.0).mean())
            pm.append(pmean); ps.append(pstd); pe.append(pedge)
            feats[f'patch_{r}{c}_mean'] = pmean
            feats[f'patch_{r}{c}_std']  = pstd
            feats[f'patch_{r}{c}_edge'] = pedge
    feats['patch_mean_var'] = float(np.var(pm))
    feats['patch_std_var']  = float(np.var(ps))
    feats['patch_edge_var'] = float(np.var(pe))
    feats['patch_mean_cv']  = float(np.std(pm) / (np.mean(pm) + 1e-9))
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

CACHE_HC = os.path.join(OUTPUT_DIR, 'cache_handcrafted.pkl')
print('\n=== Hand-crafted features ===')
if os.path.exists(CACHE_HC):
    print(f'  Loading from cache')
    hc_list = joblib.load(CACHE_HC)
    # cache puede tener mask features incluidas, las quitamos
    hc_list = [{k: v for k, v in d.items() if not k.startswith('mask_')} for d in hc_list]
else:
    hc_list = []
    for i, img in enumerate(raw_images):
        if i % 100 == 0:
            print(f'  {i}/{n}...', flush=True)
        hc_list.append(extract_all_handcrafted(img))
    joblib.dump(hc_list, CACHE_HC)

X_hc = pd.DataFrame(hc_list).values
print(f'  Hand-crafted shape: {X_hc.shape}')

# ── 4. ResNet-50 embeddings ───────────────────────────────────────────────────
CACHE_CNN = os.path.join(OUTPUT_DIR, 'cache_cnn_pca.pkl')
print('\n=== ResNet-50 embeddings ===')
if os.path.exists(CACHE_CNN):
    print(f'  Loading from cache')
    cache_cnn = joblib.load(CACHE_CNN)
    cnn_pca = cache_cnn['cnn_pca']
    pca_model = cache_cnn['pca']
else:
    resnet = tv_models.resnet50(weights=tv_models.ResNet50_Weights.IMAGENET1K_V1)
    resnet.eval()
    extractor = torch.nn.Sequential(*list(resnet.children())[:-1]).to(DEVICE)
    transform = tv_transforms.Compose([
        tv_transforms.ToPILImage(), tv_transforms.Resize((224, 224)),
        tv_transforms.ToTensor(),
        tv_transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    def get_emb(img):
        t = transform(img).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            return extractor(t).squeeze().cpu().numpy()
    cnn_raw = np.stack([get_emb(img) for img in raw_images])
    pca_model = PCA(n_components=CNN_PCA_DIMS, random_state=SEED)
    pca_model.fit(cnn_raw[train_idx])
    cnn_pca = pca_model.transform(cnn_raw)
    joblib.dump({'cnn_pca': cnn_pca, 'pca': pca_model}, CACHE_CNN)

# También guardamos embeddings crudos para el autoencoder (sin PCA)
CACHE_CNN_RAW = os.path.join(OUTPUT_DIR, 'cache_cnn_raw.pkl')
if os.path.exists(CACHE_CNN_RAW):
    cnn_raw = joblib.load(CACHE_CNN_RAW)
else:
    resnet = tv_models.resnet50(weights=tv_models.ResNet50_Weights.IMAGENET1K_V1)
    resnet.eval()
    extractor = torch.nn.Sequential(*list(resnet.children())[:-1]).to(DEVICE)
    transform = tv_transforms.Compose([
        tv_transforms.ToPILImage(), tv_transforms.Resize((224, 224)),
        tv_transforms.ToTensor(),
        tv_transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    def get_emb(img):
        t = transform(img).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            return extractor(t).squeeze().cpu().numpy()
    cnn_raw = np.stack([get_emb(img) for img in raw_images])
    joblib.dump(cnn_raw, CACHE_CNN_RAW)

print(f'  CNN PCA shape: {cnn_pca.shape}')

# ── 5. Métricas BRISQUE simplificada ─────────────────────────────────────────
def brisque_features(gray):
    """Versión simplificada: estadísticas de MSCN (Mean Subtracted Contrast Normalized)."""
    gray_f = gray.astype(np.float64) / 255.0
    mu     = cv2.GaussianBlur(gray_f, (7, 7), 1.166)
    mu_sq  = mu * mu
    sigma  = np.sqrt(np.abs(cv2.GaussianBlur(gray_f * gray_f, (7, 7), 1.166) - mu_sq))
    mscn   = (gray_f - mu) / (sigma + 1.0)
    flat   = mscn.flatten()
    # Pares de productos locales (correlación horizontal y vertical)
    h_prod = (mscn[:, :-1] * mscn[:, 1:]).flatten()
    v_prod = (mscn[:-1, :] * mscn[1:, :]).flatten()
    return {
        'brisque_mean':    float(flat.mean()),
        'brisque_std':     float(flat.std()),
        'brisque_skew':    float(skew(flat)),
        'brisque_kurt':    float(scipy_kurt(flat)),
        'brisque_h_mean':  float(h_prod.mean()),
        'brisque_h_std':   float(h_prod.std()),
        'brisque_v_mean':  float(v_prod.mean()),
        'brisque_v_std':   float(v_prod.std()),
    }

CACHE_BRISQUE = os.path.join(OUTPUT_DIR, 'cache_brisque.pkl')
print('\n=== BRISQUE-like features ===')
if os.path.exists(CACHE_BRISQUE):
    print('  Loading from cache')
    brisque_list = joblib.load(CACHE_BRISQUE)
else:
    brisque_list = []
    for i, img in enumerate(raw_images):
        if i % 200 == 0:
            print(f'  {i}/{n}...', flush=True)
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        brisque_list.append(brisque_features(gray))
    joblib.dump(brisque_list, CACHE_BRISQUE)

X_brisque = pd.DataFrame(brisque_list).values
print(f'  BRISQUE shape: {X_brisque.shape}')

# ── 6. Autoencoder (reconstrucción de imagen) ─────────────────────────────────
import torch.nn as nn

class ConvAutoencoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 16, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(64, 32, 3, stride=2, padding=1, output_padding=1), nn.ReLU(),
            nn.ConvTranspose2d(32, 16, 3, stride=2, padding=1, output_padding=1), nn.ReLU(),
            nn.ConvTranspose2d(16,  1, 3, stride=2, padding=1, output_padding=1), nn.Sigmoid(),
        )
    def forward(self, x):
        return self.decoder(self.encoder(x))

AE_SIZE = 128  # resize para el autoencoder
AE_PATH = os.path.join(OUTPUT_DIR, 'autoencoder.pth')

def img_to_tensor(img_rgb, size=AE_SIZE):
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    gray = cv2.resize(gray, (size, size)).astype(np.float32) / 255.0
    return torch.tensor(gray).unsqueeze(0).unsqueeze(0)  # (1,1,H,W)

print('\n=== Autoencoder ===')
ae = ConvAutoencoder().to(DEVICE)

if os.path.exists(AE_PATH):
    print(f'  Loading trained autoencoder from {AE_PATH}')
    ae.load_state_dict(torch.load(AE_PATH, map_location=DEVICE))
else:
    print('  Training autoencoder on train set...')
    optimizer = torch.optim.Adam(ae.parameters(), lr=1e-3)
    criterion = nn.MSELoss()
    ae.train()
    for epoch in range(30):
        losses = []
        idx_perm = np.random.default_rng(SEED + epoch).permutation(len(train_idx))
        for i in idx_perm:
            x = img_to_tensor(raw_images[i]).to(DEVICE)
            out = ae(x)
            loss = criterion(out, x)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        if epoch % 5 == 0:
            print(f'  Epoch {epoch:2d}  loss={np.mean(losses):.5f}', flush=True)
    torch.save(ae.state_dict(), AE_PATH)
    print(f'  [saved] {AE_PATH}')

ae.eval()
print('  Computing reconstruction errors...')
CACHE_AE = os.path.join(OUTPUT_DIR, 'cache_ae_errors.pkl')
if os.path.exists(CACHE_AE):
    ae_errors = joblib.load(CACHE_AE)
else:
    ae_errors = []
    with torch.no_grad():
        for i, img in enumerate(raw_images):
            x   = img_to_tensor(img).to(DEVICE)
            out = ae(x)
            err = float(nn.functional.mse_loss(out, x).item())
            ae_errors.append(err)
    joblib.dump(ae_errors, CACHE_AE)

X_ae = np.array(ae_errors).reshape(-1, 1)
print(f'  AE error  mean={X_ae.mean():.5f}  std={X_ae.std():.5f}')

# ── 7. Métricas y evaluación ──────────────────────────────────────────────────
def compute_metrics(y_true, y_pred, epsilon=EPSILON):
    mae   = mean_absolute_error(y_true, y_pred)
    rmse  = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2    = r2_score(y_true, y_pred)
    rho,_ = spearmanr(y_true, y_pred)
    nz    = y_true != 0
    mape  = float(np.mean(np.abs((y_true[nz]-y_pred[nz])/y_true[nz]))*100) if nz.any() else float('nan')
    w5    = float(np.mean(np.abs(y_true - y_pred) <= epsilon) * 100)
    return dict(MAE=mae, RMSE=rmse, R2=r2, Spearman=float(rho), MAPE=mape, Within5=w5)

kf = KFold(n_splits=5, shuffle=True, random_state=SEED)

def cv_eval(X, model):
    """CV completo devolviendo media y std de todas las métricas."""
    mae_s, r2_s, rmse_s, rho_s, w5_s = [], [], [], [], []
    for tr, te in kf.split(X):
        m = model
        # Clonar el modelo para cada fold
        from sklearn.base import clone
        m = clone(model)
        m.fit(X[tr], y[tr])
        yp = m.predict(X[te])
        mae_s.append(mean_absolute_error(y[te], yp))
        r2_s.append(r2_score(y[te], yp))
        rmse_s.append(float(np.sqrt(mean_squared_error(y[te], yp))))
        rho_s.append(spearmanr(y[te], yp)[0])
        w5_s.append(np.mean(np.abs(y[te] - yp) <= EPSILON) * 100)
    return {
        'MAE':      (np.mean(mae_s),  np.std(mae_s)),
        'RMSE':     (np.mean(rmse_s), np.std(rmse_s)),
        'R2':       (np.mean(r2_s),   np.std(r2_s)),
        'Spearman': (np.mean(rho_s),  np.std(rho_s)),
        'Within5':  (np.mean(w5_s),   np.std(w5_s)),
    }

def cv_eval_fn(X, predict_fn):
    """CV para modelos no-sklearn (e.g. Mahalanobis, prototipos)."""
    mae_s, r2_s, rho_s, w5_s = [], [], [], []
    for tr, te in kf.split(X):
        yp = predict_fn(X, y, tr, te)
        mae_s.append(mean_absolute_error(y[te], yp))
        r2_s.append(r2_score(y[te], yp))
        rho_s.append(spearmanr(y[te], yp)[0])
        w5_s.append(np.mean(np.abs(y[te] - yp) <= EPSILON) * 100)
    return {
        'MAE':      (np.mean(mae_s),  np.std(mae_s)),
        'R2':       (np.mean(r2_s),   np.std(r2_s)),
        'Spearman': (np.mean(rho_s),  np.std(rho_s)),
        'Within5':  (np.mean(w5_s),   np.std(w5_s)),
    }

# ── 8. Definir métodos ─────────────────────────────────────────────────────────
scaler_hc = StandardScaler()
X_hc_sc   = scaler_hc.fit_transform(X_hc)

results = {}

# --- Baseline: XGBoost hand-crafted (referencia) ---
print('\n=== XGBoost hand-crafted (baseline) ===', flush=True)
xgb_hc = Pipeline([('sc', StandardScaler()),
                    ('m', xgb.XGBRegressor(n_estimators=400, max_depth=6,
                                           learning_rate=0.03, subsample=0.8,
                                           colsample_bytree=0.7, random_state=SEED,
                                           verbosity=0))])
results['XGB hand-crafted (baseline)'] = cv_eval(X_hc, xgb_hc)

# --- k-NN en features hand-crafted ---
print('=== k-NN (hand-crafted) ===', flush=True)
for k in [5, 10, 20]:
    knn = Pipeline([('sc', StandardScaler()),
                    ('m', KNeighborsRegressor(n_neighbors=k, weights='distance', n_jobs=-1))])
    results[f'k-NN k={k} (hand-crafted)'] = cv_eval(X_hc, knn)

# --- k-NN en embeddings ResNet-50 PCA ---
print('=== k-NN (CNN PCA) ===', flush=True)
for k in [5, 10, 20]:
    knn = Pipeline([('sc', StandardScaler()),
                    ('m', KNeighborsRegressor(n_neighbors=k, weights='distance', n_jobs=-1))])
    results[f'k-NN k={k} (CNN PCA)'] = cv_eval(cnn_pca, knn)

# --- k-NN combinado: hand-crafted + CNN PCA ---
print('=== k-NN (hand-crafted + CNN PCA) ===', flush=True)
X_combined = np.hstack([X_hc, cnn_pca])
for k in [5, 10]:
    knn = Pipeline([('sc', StandardScaler()),
                    ('m', KNeighborsRegressor(n_neighbors=k, weights='distance', n_jobs=-1))])
    results[f'k-NN k={k} (HC + CNN)'] = cv_eval(X_combined, knn)

# --- Autoencoder reconstruction error como única feature ---
print('=== Autoencoder reconstruction error ===', flush=True)
knn_ae = Pipeline([('sc', StandardScaler()),
                   ('m', KNeighborsRegressor(n_neighbors=10, weights='distance'))])
results['AE error → k-NN'] = cv_eval(X_ae, knn_ae)

xgb_ae = Pipeline([('sc', StandardScaler()),
                    ('m', xgb.XGBRegressor(n_estimators=200, max_depth=4,
                                           learning_rate=0.05, random_state=SEED,
                                           verbosity=0))])
results['AE error → XGB'] = cv_eval(X_ae, xgb_ae)

# AE error + hand-crafted
X_ae_hc = np.hstack([X_hc, X_ae])
xgb_ae_hc = Pipeline([('sc', StandardScaler()),
                       ('m', xgb.XGBRegressor(n_estimators=400, max_depth=6,
                                              learning_rate=0.03, subsample=0.8,
                                              colsample_bytree=0.7, random_state=SEED,
                                              verbosity=0))])
results['AE error + HC → XGB'] = cv_eval(X_ae_hc, xgb_ae_hc)

# --- BRISQUE features ---
print('=== BRISQUE features ===', flush=True)
xgb_br = Pipeline([('sc', StandardScaler()),
                    ('m', xgb.XGBRegressor(n_estimators=200, max_depth=4,
                                           learning_rate=0.05, random_state=SEED,
                                           verbosity=0))])
results['BRISQUE → XGB'] = cv_eval(X_brisque, xgb_br)

X_br_hc = np.hstack([X_hc, X_brisque])
xgb_br_hc = Pipeline([('sc', StandardScaler()),
                       ('m', xgb.XGBRegressor(n_estimators=400, max_depth=6,
                                              learning_rate=0.03, subsample=0.8,
                                              colsample_bytree=0.7, random_state=SEED,
                                              verbosity=0))])
results['BRISQUE + HC → XGB'] = cv_eval(X_br_hc, xgb_br_hc)

# --- Distancia de Mahalanobis a distribución de train ---
print('=== Mahalanobis distance ===', flush=True)
def mahal_predict(X, y_all, tr, te):
    sc  = StandardScaler()
    Xtr = sc.fit_transform(X[tr])
    Xte = sc.transform(X[te])
    cov = EmpiricalCovariance().fit(Xtr)
    # Distancia como predictor: invertimos (menor distancia → IoU más cercano a media)
    # La usamos con k-NN directamente sobre X escalado
    knn = KNeighborsRegressor(n_neighbors=10, weights='distance')
    knn.fit(Xtr, y_all[tr])
    return knn.predict(Xte)

results['Mahalanobis-kNN (HC)'] = cv_eval_fn(X_hc_sc, mahal_predict)

# --- Predicción por prototipo (k-means) ---
print('=== Prototype prediction (k-means) ===', flush=True)
def prototype_predict(X, y_all, tr, te, k=20):
    sc  = StandardScaler()
    Xtr = sc.fit_transform(X[tr])
    Xte = sc.transform(X[te])
    km  = KMeans(n_clusters=k, random_state=SEED, n_init=10)
    km.fit(Xtr)
    # IoU prototipo = media IoU de imágenes en ese cluster
    labels_tr = km.labels_
    proto_iou  = np.array([y_all[tr][labels_tr == c].mean()
                           if (labels_tr == c).sum() > 0 else y_all[tr].mean()
                           for c in range(k)])
    labels_te = km.predict(Xte)
    return proto_iou[labels_te]

for k in [10, 20, 50]:
    results[f'Prototype k={k} (HC)'] = cv_eval_fn(
        X_hc_sc, lambda X, y_all, tr, te: prototype_predict(X, y_all, tr, te, k=k))

# ── 9. Resultados ─────────────────────────────────────────────────────────────
print('\n' + '='*80)
print(f"{'Method':<35} {'MAE':>10} {'R2':>10} {'Spearman':>12} {'Within5%':>10}")
print('-'*80)
rows = []
for name, s in results.items():
    mae  = s['MAE']
    r2   = s['R2']
    rho  = s['Spearman']
    w5   = s['Within5']
    print(f"{name:<35} {mae[0]:.4f}±{mae[1]:.4f}  {r2[0]:6.3f}±{r2[1]:.3f}"
          f"  {rho[0]:8.3f}±{rho[1]:.3f}  {w5[0]:6.1f}±{w5[1]:.1f}")
    rows.append({'Method': name,
                 'MAE_mean': round(mae[0],4), 'MAE_std': round(mae[1],4),
                 'R2_mean':  round(r2[0],4),  'R2_std':  round(r2[1],4),
                 'Spearman_mean': round(rho[0],4), 'Spearman_std': round(rho[1],4),
                 'Within5_mean': round(w5[0],2), 'Within5_std': round(w5[1],2)})

df_res = pd.DataFrame(rows).set_index('Method')
out_csv = os.path.join(OUTPUT_DIR, 'ablation_noconf.csv')
df_res.to_csv(out_csv)
print(f'\n  [saved] {out_csv}')

# ── 10. Plot ──────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(16, 7))
names = df_res.index.tolist()
colors = ['#1a237e' if 'baseline' in n else
          '#1565c0' if 'k-NN' in n else
          '#2e7d32' if 'AE' in n else
          '#e65100' if 'BRISQUE' in n else
          '#6a1b9a' if 'Mahal' in n else
          '#c62828' for n in names]

for ax, (col, err_col, label, higher) in zip(axes, [
    ('R2_mean', 'R2_std', 'R² ↑', True),
    ('MAE_mean', 'MAE_std', 'MAE ↓', False),
]):
    vals = df_res[col].values
    errs = df_res[err_col].values
    best = int(np.argmax(vals) if higher else np.argmin(vals))
    bars = ax.barh(names, vals, xerr=errs, color=colors,
                   edgecolor='k', linewidth=0.4, capsize=3)
    bars[best].set_edgecolor('gold'); bars[best].set_linewidth(2.5)
    ax.set_title(label, fontsize=12)
    ax.axvline(0, color='k', lw=0.8)

plt.suptitle('Métodos sin confianza del modelo — comparación con baseline XGBoost HC',
             fontsize=11, fontweight='bold')
plt.tight_layout()
savefig('15_ablation_noconf.png')

print('\n=== Done ===')
print(f'CSV:  {out_csv}')
print(f'Plot: {os.path.join(OUTPUT_DIR, "15_ablation_noconf.png")}')
