"""
Microfibre IoU Meta-Learner
============================
Pipeline:
  Image → Metafeature extractor → Meta-model → Predicted IoU

Steps:
  1. Load dataset (femartip/microfibres_CA_filter)
  2. Train a U-Net segmentation model
  3. Run U-Net on every image → compute per-image IoU (ground-truth labels)
  4. Extract metafeatures (texture, intensity, edges, frequency, mask stats)
  5. Baselines — naive predictors to establish minimum bars
  6. Train meta-models (Random Forest, XGBoost, MLP)
  7. Evaluate: MAE, RMSE, R², Spearman ρ, MAPE, Within-5% accuracy, calibration
  8. Visualise: scatter plots, residuals, bar chart, feature importances, 5-fold CV
"""

import os
import math
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # headless backend for server
import matplotlib.pyplot as plt
import cv2
import tensorflow as tf
from tensorflow.keras import layers, models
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

# ── GPU memory growth (avoids grabbing all VRAM at startup) ──────────────────
for _gpu in tf.config.list_physical_devices('GPU'):
    tf.config.experimental.set_memory_growth(_gpu, True)

# ── Output directory for figures ─────────────────────────────────────────────
OUTPUT_DIR = 'outputs'
os.makedirs(OUTPUT_DIR, exist_ok=True)

def savefig(name):
    path = os.path.join(OUTPUT_DIR, name)
    plt.savefig(path, dpi=120, bbox_inches='tight')
    plt.close()
    print(f'  [saved] {path}')

# ── Configuration ─────────────────────────────────────────────────────────────
IMG_H         = 256       # reducido para más velocidad y menos VRAM
IMG_W         = 448       # mantiene el aspect ratio (~1280/720 * 256)
BATCH_SIZE    = 8         # batch más grande con imágenes más pequeñas
EPOCHS        = 100
LR            = 1e-3      # LR más alto para arrancar antes
VAL_SPLIT     = 0.2
SEED          = 42
DATASET_ID    = 'femartip/microfibres_CA_filter'
IOU_THRESHOLD = 0.3
EPSILON       = 0.05
POS_WEIGHT    = 500.0     # mayor peso positivo para el desequilibrio de clases
IMG_SIZE      = (IMG_H, IMG_W)


# ── 1. Environment info ───────────────────────────────────────────────────────
print('TF:', tf.__version__)
print('GPU:', tf.config.list_physical_devices('GPU'))


# ── 2. Load Dataset ───────────────────────────────────────────────────────────
print('\n=== Loading dataset ===')
dataset_hf = load_dataset(DATASET_ID)
ds = dataset_hf['train']
print(f'Total samples: {len(ds)}')
print('Keys:', list(ds[0].keys()))


# ── 3. Data Preprocessing ─────────────────────────────────────────────────────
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


def preprocess_tf(image, mask):
    image = tf.image.resize(image, (IMG_H, IMG_W))
    image = tf.image.convert_image_dtype(image, tf.float32)
    mask  = tf.expand_dims(mask, -1)
    mask  = tf.image.resize(mask, (IMG_H, IMG_W), method='nearest')
    mask  = tf.cast(mask, tf.float32)
    return image, mask


print('\nDecoding dataset...')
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


# ── 4. Build TF Dataset for U-Net Training ────────────────────────────────────
def make_tf_dataset(images, masks, shuffle=True):
    output_sig = (
        tf.TensorSpec(shape=(None, None, 3), dtype=tf.uint8),
        tf.TensorSpec(shape=(None, None),    dtype=tf.uint8),
    )
    def gen():
        for img, msk in zip(images, masks):
            yield img, msk
    d = tf.data.Dataset.from_generator(gen, output_signature=output_sig)
    d = d.map(preprocess_tf, num_parallel_calls=tf.data.AUTOTUNE)
    if shuffle:
        d = d.shuffle(256, seed=SEED)
    return d.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)


n = len(raw_images)
indices   = np.random.default_rng(SEED).permutation(n)
n_val     = int(n * VAL_SPLIT)
val_idx   = indices[:n_val]
train_idx = indices[n_val:]

train_imgs = [raw_images[i] for i in train_idx]
train_msks = [raw_masks[i]  for i in train_idx]
val_imgs   = [raw_images[i] for i in val_idx]
val_msks   = [raw_masks[i]  for i in val_idx]

tf_train = make_tf_dataset(train_imgs, train_msks, shuffle=True)
tf_val   = make_tf_dataset(val_imgs,   val_msks,   shuffle=False)

n_train_batches = math.ceil(len(train_imgs) / BATCH_SIZE)
n_val_batches   = math.ceil(len(val_imgs)   / BATCH_SIZE)
print(f'Train batches: {n_train_batches}   Val batches: {n_val_batches}')


# ── 5. U-Net Architecture ─────────────────────────────────────────────────────
def unet_model(input_size=(IMG_H, IMG_W, 3)):
    inputs = layers.Input(input_size)
    c1 = layers.Conv2D(16, 3, activation='relu', padding='same', kernel_initializer='he_normal')(inputs)
    c1 = layers.Conv2D(16, 3, activation='relu', padding='same', kernel_initializer='he_normal')(c1)
    p1 = layers.MaxPooling2D(2)(c1)
    c2 = layers.Conv2D(32, 3, activation='relu', padding='same', kernel_initializer='he_normal')(p1)
    c2 = layers.Conv2D(32, 3, activation='relu', padding='same', kernel_initializer='he_normal')(c2)
    p2 = layers.MaxPooling2D(2)(c2)
    c5 = layers.Conv2D(64, 3, activation='relu', padding='same', kernel_initializer='he_normal')(p2)
    c5 = layers.Conv2D(64, 3, activation='relu', padding='same', kernel_initializer='he_normal')(c5)
    u6 = layers.Conv2DTranspose(32, 2, strides=2, padding='same')(c5)
    u6 = layers.concatenate([u6, c2])
    c6 = layers.Conv2D(32, 3, activation='relu', padding='same', kernel_initializer='he_normal')(u6)
    c6 = layers.Conv2D(32, 3, activation='relu', padding='same', kernel_initializer='he_normal')(c6)
    u7 = layers.Conv2DTranspose(16, 2, strides=2, padding='same')(c6)
    u7 = layers.concatenate([u7, c1])
    c7 = layers.Conv2D(16, 3, activation='relu', padding='same', kernel_initializer='he_normal')(u7)
    c7 = layers.Conv2D(16, 3, activation='relu', padding='same', kernel_initializer='he_normal')(c7)
    outputs = layers.Conv2D(1, 1, activation='sigmoid')(c7)
    return models.Model(inputs, outputs)


unet = unet_model()
unet.summary()


# ── 6. Train U-Net ────────────────────────────────────────────────────────────
def dice_coef(y_true, y_pred, smooth=1e-6):
    y_true_f = tf.keras.backend.flatten(y_true)
    y_pred_f = tf.keras.backend.flatten(y_pred)
    intersection = tf.reduce_sum(y_true_f * y_pred_f)
    return (2. * intersection + smooth) / (
             tf.reduce_sum(y_true_f) + tf.reduce_sum(y_pred_f) + smooth)


def dice_loss(y_true, y_pred, smooth=1e-6):
    return 1.0 - dice_coef(y_true, y_pred, smooth)


def weighted_focal_dice_loss(y_true, y_pred):
    eps   = tf.keras.backend.epsilon()
    p     = tf.clip_by_value(y_pred, eps, 1.0 - eps)
    bce   = -(POS_WEIGHT * y_true * tf.math.log(p)
              + (1.0 - y_true) * tf.math.log(1.0 - p))
    p_t   = y_true * p + (1.0 - y_true) * (1.0 - p)
    focal = tf.reduce_mean(bce * (1.0 - p_t) ** 2)
    focal = focal / POS_WEIGHT
    return focal + dice_loss(y_true, y_pred)


callbacks = [
    tf.keras.callbacks.EarlyStopping(monitor='val_dice_coef', patience=20,
                                     restore_best_weights=True, verbose=1,
                                     mode='max'),
    tf.keras.callbacks.ReduceLROnPlateau(monitor='val_dice_coef', factor=0.5,
                                          patience=8, min_lr=1e-7, verbose=1,
                                          mode='max'),
]

unet.compile(
    optimizer=tf.keras.optimizers.Adam(LR),
    loss=weighted_focal_dice_loss,
    metrics=[dice_coef]
)

print('\n=== Training U-Net ===')
history = unet.fit(tf_train, epochs=EPOCHS, validation_data=tf_val, callbacks=callbacks)

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(history.history['loss'],     label='Train Loss')
axes[0].plot(history.history['val_loss'], label='Val Loss')
axes[0].set_title('Loss'); axes[0].legend()
axes[1].plot(history.history['dice_coef'],     label='Train Dice')
axes[1].plot(history.history['val_dice_coef'], label='Val Dice')
axes[1].set_title('Dice Coefficient'); axes[1].legend()
plt.tight_layout()
savefig('01_unet_training_curves.png')

print('\n=== POST-TRAINING SANITY CHECK ===')
for i in range(5):
    img_r = cv2.resize(raw_images[i], (IMG_W, IMG_H)).astype(np.float32) / 255.
    prob  = unet.predict(img_r[None], verbose=0)[0, :, :, 0]
    pred  = (prob > IOU_THRESHOLD).astype(np.uint8)
    msk_r = cv2.resize(raw_masks[i], (IMG_W, IMG_H), interpolation=cv2.INTER_NEAREST)
    inter = np.logical_and(msk_r, pred).sum()
    union = np.logical_or(msk_r, pred).sum()
    iou   = inter / union if union > 0 else 1.0
    print(f'  img {i}: prob_max={prob.max():.4f}  pred_sum={pred.sum():5d}  '
          f'mask_sum={msk_r.sum():5d}  IoU={iou:.4f}')


# ── 7. Compute Per-Image IoU Labels ──────────────────────────────────────────
def compute_iou(y_true, y_pred_prob, threshold=IOU_THRESHOLD):
    pred         = (y_pred_prob > threshold).astype(np.uint8)
    intersection = np.logical_and(y_true, pred).sum()
    union        = np.logical_or(y_true,  pred).sum()
    return 1.0 if union == 0 else float(intersection) / float(union)


def predict_all_ious(images_np, masks_np, model, img_h=IMG_H, img_w=IMG_W, batch_size=16):
    ious = []
    for start in range(0, len(images_np), batch_size):
        batch_imgs = images_np[start:start + batch_size]
        batch_msks = masks_np[start:start + batch_size]
        resized = np.stack([
            cv2.resize(img, (img_w, img_h)).astype(np.float32) / 255.0
            for img in batch_imgs
        ])
        preds = model.predict(resized, verbose=0)
        for msk, pred in zip(batch_msks, preds):
            msk_r = cv2.resize(msk, (img_w, img_h), interpolation=cv2.INTER_NEAREST)
            ious.append(compute_iou(msk_r, pred.squeeze()))
    return np.array(ious)


print('\n=== Computing per-image IoU for ALL samples ===')
all_ious = predict_all_ious(raw_images, raw_masks, unet)
print(f'IoU  mean={all_ious.mean():.3f}  std={all_ious.std():.3f}  '
      f'min={all_ious.min():.3f}  max={all_ious.max():.3f}')

plt.figure(figsize=(8, 3))
plt.hist(all_ious, bins=30, edgecolor='k')
plt.xlabel('IoU'); plt.ylabel('Count')
plt.title('Distribution of per-image IoU scores')
plt.tight_layout()
savefig('02_iou_distribution.png')

# Mask diagnostics
print('\n=== MASK STATS ===')
pos_fracs = [m.mean() for m in raw_masks]
print(f'Masks with ANY positive pixel : {sum(p > 0 for p in pos_fracs)} / {len(pos_fracs)}')
print(f'Mean positive-pixel fraction  : {np.mean(pos_fracs):.4f}')
print(f'Median positive-pixel fraction: {np.median(pos_fracs):.4f}')

fig, axes = plt.subplots(3, 3, figsize=(11, 11))
sample_indices = np.linspace(0, len(raw_images) - 1, 9, dtype=int)
for ax, i in zip(axes.flat, sample_indices):
    img_r = cv2.resize(raw_images[i], (IMG_W, IMG_H))
    msk_r = cv2.resize(raw_masks[i],  (IMG_W, IMG_H), interpolation=cv2.INTER_NEAREST)
    overlay = img_r.copy()
    overlay[msk_r == 1] = [255, 0, 0]
    ax.imshow(overlay)
    ax.set_title(f'idx={i}  pos={raw_masks[i].mean():.3f}  IoU={all_ious[i]:.3f}', fontsize=8)
    ax.axis('off')
plt.suptitle('Red overlay = GT mask  |  IoU from trained U-Net', fontsize=11)
plt.tight_layout()
savefig('03_mask_overlay_grid.png')

print('\n=== U-NET PREDICTION STATS (first 5 images) ===')
for i in range(5):
    img_r = cv2.resize(raw_images[i], (IMG_W, IMG_H)).astype(np.float32) / 255.
    prob  = unet.predict(img_r[None], verbose=0)[0, :, :, 0]
    pred  = (prob > IOU_THRESHOLD).astype(np.uint8)
    print(f'  img {i}: pred_sum={pred.sum():6d}  prob_max={prob.max():.4f}  '
          f'prob_mean={prob.mean():.4f}  mask_sum={raw_masks[i].sum():6d}  IoU={all_ious[i]:.4f}')


# ── 8. Metafeature Extraction ─────────────────────────────────────────────────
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
print(X_meta.describe().T.round(3).head(10).to_string())


# ── 9. Train / Val Split for Meta-Model ──────────────────────────────────────
X_tr = X_meta.iloc[train_idx].values
y_tr = y_meta[train_idx]
X_vl = X_meta.iloc[val_idx].values
y_vl = y_meta[val_idx]
print(f'\nMeta-train: {X_tr.shape[0]}   Meta-val: {X_vl.shape[0]}')


# ── 10. Metrics Helper ────────────────────────────────────────────────────────
def compute_metrics(y_true, y_pred, epsilon=EPSILON):
    mae   = mean_absolute_error(y_true, y_pred)
    rmse  = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2    = r2_score(y_true, y_pred)
    rho, _= spearmanr(y_true, y_pred)
    nz    = y_true != 0
    mape  = float(np.mean(np.abs((y_true[nz] - y_pred[nz]) / y_true[nz])) * 100) if nz.any() else float('nan')
    w_eps = float(np.mean(np.abs(y_true - y_pred) <= epsilon) * 100)
    return dict(MAE=mae, RMSE=rmse, R2=r2, Spearman=float(rho), MAPE=mape, WithinEps=w_eps)


# ── 11. Baselines ─────────────────────────────────────────────────────────────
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
print(header)
print('-' * len(header))
baseline_results = {}
for name, mdl in baselines.items():
    mdl.fit(X_tr, y_tr)
    y_pred = mdl.predict(X_vl)
    m = compute_metrics(y_vl, y_pred)
    baseline_results[name] = {'y_pred': y_pred, **m}
    print(f"{name:<22} {m['MAE']:7.4f} {m['RMSE']:7.4f} {m['R2']:7.4f} "
          f"{m['Spearman']:10.4f} {m['MAPE']:8.2f} {m['WithinEps']:10.1f}")


# ── 12. Train Meta-Models ─────────────────────────────────────────────────────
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
header = f"{'Model':<22} {'MAE':>7} {'RMSE':>7} {'R2':>7} {'Spearman':>10} {'MAPE%':>8} {'Within5%':>10}"
print(header)
print('-' * len(header))
results = {}
for name, pipe in meta_models.items():
    pipe.fit(X_tr, y_tr)
    y_pred = pipe.predict(X_vl)
    m = compute_metrics(y_vl, y_pred)
    results[name] = {'y_pred': y_pred, **m}
    print(f"{name:<22} {m['MAE']:7.4f} {m['RMSE']:7.4f} {m['R2']:7.4f} "
          f"{m['Spearman']:10.4f} {m['MAPE']:8.2f} {m['WithinEps']:10.1f}")


# ── 13. Evaluate & Visualise ──────────────────────────────────────────────────
all_results    = {**baseline_results, **results}
baseline_names = list(baselines.keys())

df_all = pd.DataFrame(
    {name: {k: v for k, v in res.items() if k != 'y_pred'}
     for name, res in all_results.items()}
).T
print('\n=== Full Results Table ===')
print(df_all.round(4).to_string())
df_all.to_csv(os.path.join(OUTPUT_DIR, 'results_table.csv'))
print(f"  [saved] {os.path.join(OUTPUT_DIR, 'results_table.csv')}")

# Bar chart
show_metrics   = ['MAE', 'RMSE', 'R2', 'Spearman', 'Within5pct']
model_names    = list(all_results.keys())
bar_colors     = ['#b0b0b0'] * len(baseline_names) + ['#2196F3', '#4CAF50', '#FF5722']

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
        pass  # all-NaN column, skip highlighting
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

# Residual histograms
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

# Calibration curve for best meta-model
best_name   = min(results, key=lambda k: results[k]['MAE'])
y_pred_best = results[best_name]['y_pred']

n_bins    = 10
bin_edges = np.linspace(0, 1, n_bins + 1)
bin_true, bin_pred = [], []
for lo, hi in zip(bin_edges[:-1], bin_edges[1:]):
    mask_bin = (y_pred_best >= lo) & (y_pred_best < hi)
    if mask_bin.sum() > 0:
        bin_true.append(y_vl[mask_bin].mean())
        bin_pred.append(y_pred_best[mask_bin].mean())

fig, ax = plt.subplots(figsize=(5, 4))
ax.plot([0, 1], [0, 1], 'r--', label='Perfect calibration')
ax.plot(bin_pred, bin_true, 'o-', label=best_name)
ax.set_xlabel('Mean predicted IoU (bin)'); ax.set_ylabel('Mean true IoU (bin)')
ax.set_title(f'Calibration curve - {best_name}')
ax.legend()
plt.tight_layout()
savefig('07_calibration_curve.png')


# ── 14. Feature Importance ────────────────────────────────────────────────────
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


# ── 15. Qualitative Analysis: Hard vs Easy Images ────────────────────────────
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
        img_r = cv2.resize(img, (IMG_W, IMG_H))
        pred_prob = unet.predict(img_r[None].astype(np.float32) / 255., verbose=0)[0, :, :, 0]
        pred_mask = (pred_prob > IOU_THRESHOLD).astype(np.uint8)
        axes[row][0].imshow(img_r); axes[row][0].axis('off')
        axes[row][0].set_title(f'Image (idx {gidx})')
        axes[row][1].imshow(cv2.resize(msk, (IMG_W, IMG_H),
                                       interpolation=cv2.INTER_NEAREST), cmap='gray')
        axes[row][1].axis('off')
        axes[row][1].set_title(f'GT | true={y_vl[vi]:.3f} pred={y_pred_best[vi]:.3f}')
        axes[row][2].imshow(pred_mask, cmap='gray'); axes[row][2].axis('off')
        axes[row][2].set_title(f'U-Net | err={errors[vi]:.3f}')
    plt.suptitle(title, fontsize=12)
    plt.tight_layout()
    savefig(filename)


show_cases(worst5, f'Worst 5 meta-model predictions ({best_name})', '09_worst5_predictions.png')
show_cases(best5,  f'Best 5 meta-model predictions ({best_name})',  '10_best5_predictions.png')


# ── 16. Cross-Validation ──────────────────────────────────────────────────────
print('\n=== 5-fold Cross-Validation ===')
X_all = X_meta.values
y_all = y_meta
kf    = KFold(n_splits=5, shuffle=True, random_state=SEED)

all_cv_models = {**baselines, **meta_models}
cv_records    = []
for name, mdl in all_cv_models.items():
    mae_s  = -cross_val_score(mdl, X_all, y_all, cv=kf,
                               scoring='neg_mean_absolute_error', n_jobs=-1)
    r2_s   =  cross_val_score(mdl, X_all, y_all, cv=kf,
                               scoring='r2', n_jobs=-1)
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
print(f"  [saved] {os.path.join(OUTPUT_DIR, 'cv_results.csv')}")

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


# ── 17. Save Best Meta-Model ──────────────────────────────────────────────────
best_name = min(results, key=lambda k: results[k]['MAE'])
model_path = os.path.join(OUTPUT_DIR, 'meta_model_iou_predictor.pkl')
joblib.dump(meta_models[best_name], model_path)
print(f'\nSaved best meta-model: {model_path}  ({best_name})')

sample_feat = pd.DataFrame([extract_all_features(raw_images[0], raw_masks[0])])
pred_iou = meta_models[best_name].predict(sample_feat.values)[0]
print(f'Sample -> predicted IoU: {pred_iou:.4f}  true IoU: {all_ious[0]:.4f}')

print('\n=== Done. All outputs saved to:', OUTPUT_DIR, '===')
