"""
5-Fold Honest Mask-RCNN Retraining — CA and Glass datasets
===========================================================
Each fold's test images are evaluated ONLY by the model trained on the other 4 folds.
→ Zero in-distribution leakage in confidence features.

Usage:
    python3 train_5fold_mrcnn.py --dataset ca
    python3 train_5fold_mrcnn.py --dataset glass

Saves to: /home/cesar/MFP/outputs_5fold_{ca|glass}/
  fold{0..4}/           — Mask-RCNN checkpoints
  split_info.pkl        — exact fold assignments
  cache_raw_scores_clean.pkl
  cache_handcrafted.pkl
  cache_cnn_pca_clean.pkl
  results_5fold_cv.csv
  5fold_results.png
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

DATASET_CONFIGS = {
    'ca': {
        'dataset_id':  'femartip/microfibres_CA_filter',
        'output_dir':  '/home/cesar/MFP/outputs_5fold_ca',
        'hc_cache':    '/home/cesar/MFP/outputs_d2_v2/cache_handcrafted.pkl',
        'cnn_cache':   '/home/cesar/MFP/outputs_d2_v2/cache_cnn_pca.pkl',
        'label':       'CA dataset',
    },
    'glass': {
        'dataset_id':  'femartip/microfibres_Glass_filter',
        'output_dir':  '/home/cesar/MFP/outputs_5fold_glass',
        'hc_cache':    '/home/cesar/MFP/outputs_glass/cache_handcrafted.pkl',
        'cnn_cache':   '/home/cesar/MFP/outputs_glass/cache_cnn_pca.pkl',
        'label':       'Glass dataset',
    },
}

cfg_ds     = DATASET_CONFIGS[args.dataset]
DATASET_ID = cfg_ds['dataset_id']
OUTPUT_DIR = cfg_ds['output_dir']
LABEL      = cfg_ds['label']

# ── Detectron2 ────────────────────────────────────────────────────────────────
from detectron2.config import get_cfg
from detectron2.data import MetadataCatalog, DatasetCatalog
from detectron2.engine import DefaultPredictor, DefaultTrainer
from detectron2.evaluation import COCOEvaluator
from detectron2.utils.logger import setup_logger
from detectron2.structures import BoxMode
setup_logger()

# ── Other imports ─────────────────────────────────────────────────────────────
from datasets import load_dataset
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.dummy import DummyRegressor
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from scipy.stats import spearmanr
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern, hog
from skimage.filters import sobel, gabor
from scipy.stats import skew, kurtosis as scipy_kurt
import torchvision.models as tv_models
import torchvision.transforms as tv_transforms
import xgboost as xgb

# ── Constants ────────────────────────────────────────────────────────────────
BASE_WEIGHTS = 'https://dl.fbaipublicfiles.com/detectron2/COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x/137849600/model_final_f10217.pkl'
BASE_CFG     = 'COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml'
SEED         = 42
N_FOLDS      = 5
SCORE_THRESH = 0.3
DEVICE       = 'cuda:0'
MAX_ITER     = 3000
LR           = 0.01
IMS_PER_BATCH= 2
BATCH_PER_IMG= 512
CNN_PCA_DIMS = 32
PATCH_GRID   = 4
GABOR_FREQS  = [0.1, 0.3]
GABOR_THETAS = [0, np.pi/4, np.pi/2, 3*np.pi/4]
EPSILON      = 0.05
NUM_CLASSES  = 2

os.makedirs(OUTPUT_DIR, exist_ok=True)
for f in range(N_FOLDS):
    os.makedirs(os.path.join(OUTPUT_DIR, f'fold{f}'), exist_ok=True)

print(f'\n{"="*65}')
print(f'  5-Fold Honest MRCNN Retraining — {LABEL}')
print(f'{"="*65}')

# ═══════════════════════════════════════════════════════════════════════════════
# 1. Load dataset
# ═══════════════════════════════════════════════════════════════════════════════
print('\n=== Loading dataset ===')
ds = load_dataset(DATASET_ID)['train']
N  = len(ds)
print(f'  {N} images')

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
    if img.ndim == 2:      img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    elif img.shape[2] == 4: img = img[:, :, :3]
    raw_images.append(img); raw_masks.append(msk)

# 5-fold split
kf       = KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
all_idx  = np.arange(N)
fold_indices = {}
for fold_i, (tr, te) in enumerate(kf.split(all_idx)):
    fold_indices[fold_i] = {'train': tr, 'test': te}
    print(f'  Fold {fold_i}: train={len(tr)}  test={len(te)}')

# image → fold assignment (which fold model is clean for each image)
img_to_fold = np.zeros(N, dtype=int)
for fold_i, d in fold_indices.items():
    img_to_fold[d['test']] = fold_i

joblib.dump({'fold_indices': fold_indices, 'img_to_fold': img_to_fold, 'N': N, 'SEED': SEED},
            os.path.join(OUTPUT_DIR, 'split_info.pkl'))
print(f'  [saved] split_info.pkl')

# ═══════════════════════════════════════════════════════════════════════════════
# 2. Save images to disk & register datasets
# ═══════════════════════════════════════════════════════════════════════════════
def build_coco_dict(indices, images, masks):
    records = []
    for idx in indices:
        img  = images[idx]
        mask = masks[idx]
        h, w = img.shape[:2]
        img_path = os.path.join(OUTPUT_DIR, 'images', f'{idx:05d}.jpg')
        if not os.path.exists(img_path):
            cv2.imwrite(img_path, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        annotations = []
        for cnt in contours:
            if cnt.shape[0] < 3: continue
            poly = cnt.flatten().tolist()
            if len(poly) < 6:   continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            annotations.append({
                'bbox':         [int(x), int(y), int(bw), int(bh)],
                'bbox_mode':    BoxMode.XYWH_ABS,
                'segmentation': [poly],
                'category_id':  0,
                'iscrowd':      0,
            })
        records.append({
            'file_name':   img_path,
            'image_id':    int(idx),
            'height':      int(h),
            'width':       int(w),
            'annotations': annotations,
        })
    return records

print('\n=== Saving images to disk ===')
img_dir = os.path.join(OUTPUT_DIR, 'images')
os.makedirs(img_dir, exist_ok=True)
for i, img in enumerate(raw_images):
    p = os.path.join(img_dir, f'{i:05d}.jpg')
    if not os.path.exists(p):
        cv2.imwrite(p, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    if i % 300 == 0: print(f'  {i}/{N}...', flush=True)
print('  Images saved.')

print('\n=== Registering datasets ===')
for fold_i in range(N_FOLDS):
    tr_idx = fold_indices[fold_i]['train']
    te_idx = fold_indices[fold_i]['test']
    tr_name = f'mfp_5fold_{args.dataset}_train_{fold_i}'
    te_name = f'mfp_5fold_{args.dataset}_val_{fold_i}'
    if tr_name not in DatasetCatalog.list():
        DatasetCatalog.register(tr_name, lambda idx=tr_idx: build_coco_dict(idx, raw_images, raw_masks))
        MetadataCatalog.get(tr_name).set(thing_classes=['fibre'], thing_dataset_id_to_contiguous_id={0:0})
    if te_name not in DatasetCatalog.list():
        DatasetCatalog.register(te_name, lambda idx=te_idx: build_coco_dict(idx, raw_images, raw_masks))
        MetadataCatalog.get(te_name).set(thing_classes=['fibre'], thing_dataset_id_to_contiguous_id={0:0})

# ═══════════════════════════════════════════════════════════════════════════════
# 3. Training
# ═══════════════════════════════════════════════════════════════════════════════
class TrainerWithEval(DefaultTrainer):
    @classmethod
    def build_evaluator(cls, cfg, dataset_name, output_folder=None):
        if output_folder is None:
            output_folder = os.path.join(cfg.OUTPUT_DIR, 'inference')
        return COCOEvaluator(dataset_name, output_dir=output_folder)

def build_d2_cfg(fold_i):
    from detectron2 import model_zoo
    cfg = get_cfg()
    cfg.merge_from_file(model_zoo.get_config_file(BASE_CFG))
    cfg.DATASETS.TRAIN      = (f'mfp_5fold_{args.dataset}_train_{fold_i}',)
    cfg.DATASETS.TEST       = (f'mfp_5fold_{args.dataset}_val_{fold_i}',)
    cfg.DATALOADER.NUM_WORKERS = 2
    cfg.MODEL.WEIGHTS       = BASE_WEIGHTS
    cfg.MODEL.ROI_HEADS.NUM_CLASSES        = NUM_CLASSES
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST  = SCORE_THRESH
    cfg.MODEL.ROI_HEADS.BATCH_SIZE_PER_IMAGE = BATCH_PER_IMG
    cfg.MODEL.DEVICE        = DEVICE
    cfg.SOLVER.IMS_PER_BATCH  = IMS_PER_BATCH
    cfg.SOLVER.BASE_LR        = LR
    cfg.SOLVER.MAX_ITER       = MAX_ITER
    cfg.SOLVER.STEPS          = (2000, 2500)
    cfg.SOLVER.GAMMA          = 0.1
    cfg.SOLVER.WARMUP_ITERS   = 100
    cfg.SOLVER.CHECKPOINT_PERIOD = MAX_ITER
    cfg.OUTPUT_DIR = os.path.join(OUTPUT_DIR, f'fold{fold_i}')
    cfg.freeze()
    return cfg

def train_fold(fold_i):
    ckpt = os.path.join(OUTPUT_DIR, f'fold{fold_i}', 'model_final.pth')
    if os.path.exists(ckpt):
        print(f'  [skip] fold{fold_i} already trained: {ckpt}')
        return
    n_tr = len(fold_indices[fold_i]['train'])
    n_te = len(fold_indices[fold_i]['test'])
    print(f'\n{"="*60}')
    print(f'  TRAINING FOLD {fold_i}  (train={n_tr}  test={n_te})')
    print(f'{"="*60}')
    cfg = build_d2_cfg(fold_i)
    cfg = cfg.clone(); cfg.defrost()
    cfg.OUTPUT_DIR = os.path.join(OUTPUT_DIR, f'fold{fold_i}')
    cfg.freeze()
    trainer = TrainerWithEval(cfg)
    trainer.resume_or_load(resume=False)
    trainer.train()
    print(f'  [done] fold{fold_i}: {ckpt}')

print('\n=== Training 5 folds ===')
for fold_i in range(N_FOLDS):
    train_fold(fold_i)

# ═══════════════════════════════════════════════════════════════════════════════
# 4. Extract clean confidence features
# ═══════════════════════════════════════════════════════════════════════════════
CACHE_CLEAN = os.path.join(OUTPUT_DIR, 'cache_raw_scores_clean.pkl')

def compute_iou(gt, pred):
    inter = np.logical_and(gt, pred).sum()
    union = np.logical_or(gt, pred).sum()
    return 1.0 if union == 0 else float(inter) / float(union)

def extract_confidence(img_rgb, predictor):
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    with torch.no_grad():
        out = predictor(img_bgr)
    inst   = out['instances'].to('cpu')
    n_inst = len(inst)
    if n_inst == 0:
        scores = np.array([0.0], dtype=np.float32)
        area   = 0.0
        binary = np.zeros(img_rgb.shape[:2], dtype=np.uint8)
    else:
        scores = inst.scores.numpy().astype(np.float32)
        fmask  = inst.pred_masks.numpy().any(axis=0)
        area   = float(fmask.mean())
        binary = fmask.astype(np.uint8)

    hist, _ = np.histogram(scores, bins=10, range=(0,1))
    hist = hist / (hist.sum() + 1e-9)
    entropy = float(-np.sum(hist * np.log(hist + 1e-9)))

    conf_single = {
        'conf_n_inst_single':    float(n_inst),
        'conf_score_mean':       float(scores.mean()),
        'conf_score_max':        float(scores.max()),
        'conf_score_min':        float(scores.min()),
        'conf_score_std':        float(scores.std()),
        'conf_score_p25':        float(np.percentile(scores, 25)),
        'conf_score_p75':        float(np.percentile(scores, 75)),
        'conf_score_entropy':    entropy,
        'conf_n_high_conf':      float((scores > 0.7).sum()),
        'conf_n_low_conf':       float((scores < 0.5).sum()),
        'conf_pred_area_single': area,
    }
    # I_ensemble set to 0 (only 1 clean model per image in CV setting)
    conf_ensemble = {
        'conf_n_inst_std':     0.0,
        'conf_n_inst_max':     float(n_inst),
        'conf_n_inst_total':   float(n_inst),
        'conf_pred_area_std':  0.0,
        'conf_fold_agreement': 0.0,
    }
    return binary, scores, conf_single, conf_ensemble

if os.path.exists(CACHE_CLEAN):
    print(f'\n=== Loading clean cache ===')
    cc = joblib.load(CACHE_CLEAN)
    all_ious        = np.array(cc['ious'])
    all_conf_single = cc['conf_single']
    all_conf_ens    = cc['conf_ensemble']
else:
    print('\n=== Extracting clean confidence features ===')
    print('  Loading fold predictors...')
    predictors = {}
    for fold_i in range(N_FOLDS):
        cfg = build_d2_cfg(fold_i)
        cfg = cfg.clone(); cfg.defrost()
        cfg.MODEL.WEIGHTS = os.path.join(OUTPUT_DIR, f'fold{fold_i}', 'model_final.pth')
        cfg.freeze()
        predictors[fold_i] = DefaultPredictor(cfg)

    all_ious, all_conf_single, all_conf_ens, all_pred_masks = [], [], [], []
    for i in range(N):
        if i % 100 == 0: print(f'  {i}/{N}...', flush=True)
        fold_model = int(img_to_fold[i])
        binary, scores, cs, ce = extract_confidence(raw_images[i], predictors[fold_model])
        iou = compute_iou(raw_masks[i], binary)
        all_ious.append(iou); all_pred_masks.append(binary)
        all_conf_single.append(cs); all_conf_ens.append(ce)

    all_ious = np.array(all_ious)
    joblib.dump({
        'ious': all_ious, 'conf_single': all_conf_single,
        'conf_ensemble': all_conf_ens, 'pred_masks': all_pred_masks,
        'img_to_fold': img_to_fold, 'fold_indices': fold_indices,
    }, CACHE_CLEAN)
    print(f'  [saved] {CACHE_CLEAN}')

print(f'  IoU  mean={all_ious.mean():.3f}  std={all_ious.std():.3f}')

# ═══════════════════════════════════════════════════════════════════════════════
# 5. Hand-crafted features
# ═══════════════════════════════════════════════════════════════════════════════
HC_CACHE    = os.path.join(OUTPUT_DIR, 'cache_handcrafted.pkl')
SRC_HC      = cfg_ds['hc_cache']

if os.path.exists(HC_CACHE):
    print(f'\n=== Loading hand-crafted cache ===')
    hc_list = joblib.load(HC_CACHE)
elif os.path.exists(SRC_HC):
    print(f'\n=== Reusing existing hand-crafted cache ===')
    hc_list = joblib.load(SRC_HC)
    joblib.dump(hc_list, HC_CACHE); print(f'  Copied to {HC_CACHE}')
else:
    print('\n=== Extracting hand-crafted features ===')
    def extract_intensity(gray):
        flat = gray.flatten().astype(np.float32)
        return {'int_mean':float(flat.mean()),'int_std':float(flat.std()),
                'int_p5':float(np.percentile(flat,5)),'int_p25':float(np.percentile(flat,25)),
                'int_p50':float(np.percentile(flat,50)),'int_p75':float(np.percentile(flat,75)),
                'int_p95':float(np.percentile(flat,95)),'int_skew':float(skew(flat)),
                'int_kurt':float(scipy_kurt(flat)),'int_range':float(flat.max()-flat.min())}
    def extract_glcm(gray):
        g64  = (gray//4).astype(np.uint8)
        glcm = graycomatrix(g64,distances=[1,3],angles=[0,np.pi/4,np.pi/2,3*np.pi/4],
                            levels=64,symmetric=True,normed=True)
        feats = {}
        for prop in ['contrast','dissimilarity','homogeneity','energy','correlation']:
            v = graycoprops(glcm,prop).flatten()
            feats[f'glcm_{prop}_mean'] = float(v.mean()); feats[f'glcm_{prop}_std'] = float(v.std())
        return feats
    def extract_lbp(gray):
        lbp  = local_binary_pattern(gray,24,3,method='uniform')
        hist,_= np.histogram(lbp.ravel(),bins=32,range=(0,26),density=True)
        return {f'lbp_{i}':float(v) for i,v in enumerate(hist)}
    def extract_edge(gray):
        e = sobel(gray.astype(np.float32)/255).flatten()
        return {'edge_mean':float(e.mean()),'edge_std':float(e.std()),
                'edge_ratio':float((e>0.05).mean()),'edge_p75':float(np.percentile(e,75)),
                'edge_p95':float(np.percentile(e,95))}
    def extract_fft(gray):
        mag = np.abs(np.fft.fftshift(np.fft.fft2(gray.astype(np.float32))))**2
        h,w = mag.shape; cy,cx = h//2,w//2
        Y,X  = np.ogrid[:h,:w]; dist = np.sqrt((Y-cy)**2+(X-cx)**2); rm = min(cy,cx)
        low  = mag[dist<0.1*rm].sum(); mid = mag[(dist>=0.1*rm)&(dist<0.5*rm)].sum()
        high = mag[dist>=0.5*rm].sum(); tot = low+mid+high+1e-9
        return {'fft_low_ratio':float(low/tot),'fft_mid_ratio':float(mid/tot),
                'fft_high_ratio':float(high/tot),'fft_log_energy':float(np.log1p(tot))}
    def extract_gabor(gray):
        feats = {}; img_f = gray.astype(np.float32)/255
        for freq in GABOR_FREQS:
            for theta in GABOR_THETAS:
                real,_ = gabor(img_f,frequency=freq,theta=theta)
                k = f'gabor_f{freq:.1f}_t{theta:.2f}'
                feats[f'{k}_mean'] = float(real.mean()); feats[f'{k}_std'] = float(real.std())
        return feats
    def extract_hog(gray):
        fd = hog(cv2.resize(gray,(128,128)),orientations=9,pixels_per_cell=(16,16),
                 cells_per_block=(2,2),feature_vector=True).reshape(-1,9)
        feats = {f'hog_bin{b}_mean':float(fd[:,b].mean()) for b in range(9)}
        feats.update({f'hog_bin{b}_std':float(fd[:,b].std()) for b in range(9)})
        feats['hog_energy'] = float((fd**2).sum()); return feats
    def extract_patch(gray):
        h,w = gray.shape; ph,pw = h//PATCH_GRID,w//PATCH_GRID
        feats = {}; pm,ps,pe = [],[],[]
        for r in range(PATCH_GRID):
            for c in range(PATCH_GRID):
                p = gray[r*ph:(r+1)*ph,c*pw:(c+1)*pw].astype(np.float32)
                pm.append(float(p.mean())); ps.append(float(p.std()))
                pe.append(float(sobel(p/255).mean()))
                feats[f'patch_{r}{c}_mean'] = pm[-1]; feats[f'patch_{r}{c}_std'] = ps[-1]
                feats[f'patch_{r}{c}_edge'] = pe[-1]
        feats.update({'patch_mean_var':float(np.var(pm)),'patch_std_var':float(np.var(ps)),
                      'patch_edge_var':float(np.var(pe)),
                      'patch_mean_cv':float(np.std(pm)/(np.mean(pm)+1e-9))})
        return feats

    hc_list = []
    for i, img in enumerate(raw_images):
        if i % 100 == 0: print(f'  {i}/{N}...', flush=True)
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY); feats = {}
        feats.update(extract_intensity(gray)); feats.update(extract_glcm(gray))
        feats.update(extract_lbp(gray));       feats.update(extract_edge(gray))
        feats.update(extract_fft(gray));        feats.update(extract_gabor(gray))
        feats.update(extract_hog(gray));        feats.update(extract_patch(gray))
        hc_list.append(feats)
    joblib.dump(hc_list, HC_CACHE); print(f'  [saved] {HC_CACHE}')

# ═══════════════════════════════════════════════════════════════════════════════
# 6. CNN PCA
# ═══════════════════════════════════════════════════════════════════════════════
CNN_CACHE = os.path.join(OUTPUT_DIR, 'cache_cnn_pca_clean.pkl')
SRC_CNN   = cfg_ds['cnn_cache']

if os.path.exists(CNN_CACHE):
    print(f'\n=== Loading CNN PCA cache ===')
    cnn_cache = joblib.load(CNN_CACHE); cnn_pca = cnn_cache['cnn_pca']
elif os.path.exists(SRC_CNN):
    print(f'\n=== Reusing existing CNN PCA cache ===')
    cnn_cache = joblib.load(SRC_CNN); cnn_pca = cnn_cache['cnn_pca']
    joblib.dump(cnn_cache, CNN_CACHE); print(f'  Copied to {CNN_CACHE}')
else:
    print('\n=== ResNet-50 CNN PCA ===')
    from sklearn.decomposition import PCA
    resnet    = tv_models.resnet50(weights=tv_models.ResNet50_Weights.IMAGENET1K_V1).eval()
    extractor = torch.nn.Sequential(*list(resnet.children())[:-1]).to(DEVICE)
    transform = tv_transforms.Compose([
        tv_transforms.ToPILImage(), tv_transforms.Resize((224,224)),
        tv_transforms.ToTensor(),
        tv_transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])])
    def get_emb(img):
        t = transform(img).unsqueeze(0).to(DEVICE)
        with torch.no_grad(): return extractor(t).squeeze().cpu().numpy()
    cnn_raw = np.stack([get_emb(img) for img in raw_images])
    pca     = PCA(n_components=CNN_PCA_DIMS, random_state=SEED); pca.fit(cnn_raw)
    cnn_pca = pca.transform(cnn_raw)
    joblib.dump({'cnn_pca': cnn_pca, 'pca': pca}, CNN_CACHE)
    print(f'  [saved] {CNN_CACHE}')

# ═══════════════════════════════════════════════════════════════════════════════
# 7. Meta-model evaluation (5-fold CV aligned with MRCNN split)
# ═══════════════════════════════════════════════════════════════════════════════
df_hc  = pd.DataFrame(hc_list)
# Remove GT mask leakage features
mask_cols = [c for c in df_hc.columns if c.startswith('mask_')]
if mask_cols:
    print(f'  Removing GT mask columns: {mask_cols}')
    df_hc = df_hc.drop(columns=mask_cols)

df_s   = pd.DataFrame(all_conf_single)
df_e   = pd.DataFrame(all_conf_ens)
df_cnn = pd.DataFrame(cnn_pca, columns=[f'cnn_pca_{i}' for i in range(CNN_PCA_DIMS)])
X      = pd.concat([df_hc, df_s, df_e, df_cnn], axis=1).values.astype(np.float64)
y      = all_ious
print(f'\nFeature matrix: {X.shape}')

def compute_metrics(y_true, y_pred):
    mae  = mean_absolute_error(y_true, y_pred)
    r2   = r2_score(y_true, y_pred)
    rho, _ = spearmanr(y_true, y_pred)
    w5   = float(np.mean(np.abs(y_true-y_pred) <= EPSILON) * 100)
    return dict(MAE=mae, R2=r2, Spearman=float(rho), Within5=w5)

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

print(f'\n=== 5-Fold CV meta-model evaluation — {LABEL} ===')
print(f'{"Model":<22} {"R²":>14} {"MAE":>8} {"ρ":>8} {"W5%":>8}')
print('-'*62)

all_rows = []
for name, mdl in models.items():
    fold_metrics = []
    oof_pred     = np.full(N, np.nan)

    for fold_i in range(N_FOLDS):
        tr_idx = fold_indices[fold_i]['train']
        te_idx = fold_indices[fold_i]['test']
        m = pickle.loads(pickle.dumps(mdl))
        m.fit(X[tr_idx], y[tr_idx])
        yp = np.clip(m.predict(X[te_idx]), 0, 1)
        oof_pred[te_idx] = yp
        fold_metrics.append(compute_metrics(y[te_idx], yp))

    keys = ['MAE','R2','Spearman','Within5']
    agg  = {k: (np.mean([f[k] for f in fold_metrics if not np.isnan(f[k])]),
                np.std( [f[k] for f in fold_metrics if not np.isnan(f[k])])) for k in keys}
    print(f'{name:<22} {agg["R2"][0]:+.4f}±{agg["R2"][1]:.4f}  '
          f'{agg["MAE"][0]:.4f}  {agg["Spearman"][0]:.4f}  {agg["Within5"][0]:.1f}%')
    all_rows.append({'Model': name,
                     'R2_mean': agg['R2'][0], 'R2_std': agg['R2'][1],
                     'MAE_mean': agg['MAE'][0], 'MAE_std': agg['MAE'][1],
                     'Spearman_mean': agg['Spearman'][0], 'Spearman_std': agg['Spearman'][1],
                     'Within5_mean': agg['Within5'][0], 'Within5_std': agg['Within5'][1]})

df_results = pd.DataFrame(all_rows)
df_results.to_csv(os.path.join(OUTPUT_DIR, 'results_5fold_cv.csv'), index=False)
print(f'\n  [saved] results_5fold_cv.csv')

# ── Plot ──────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(14, 5))
fig.suptitle(f'5-Fold CV — CLEAN evaluation (MRCNN retrained from scratch)\n{LABEL}',
             fontsize=11, fontweight='bold')
names   = df_results['Model'].tolist()
palette = ['#b0b0b0','#5dade2','#2196F3','#4CAF50','#FF9800']

for ax, (col_m, col_s, label_) in zip(axes, [
    ('R2_mean',      'R2_std',      'R² (higher is better)'),
    ('MAE_mean',     'MAE_std',     'MAE (lower is better)'),
    ('Spearman_mean','Spearman_std','Spearman ρ'),
]):
    vals = df_results[col_m].values
    errs = df_results[col_s].values
    bars = ax.bar(range(len(names)), vals, yerr=errs, color=palette, capsize=5,
                  edgecolor='k', lw=0.5)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels([n.replace(' ','\n') for n in names], fontsize=8)
    ax.set_title(label_, fontsize=10, fontweight='bold')
    ax.grid(axis='y', alpha=0.3)
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
    for bar, v, e in zip(bars, vals, errs):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+max(errs)*0.3,
                f'{v:.3f}', ha='center', fontsize=8, fontweight='bold')

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, '5fold_results.png'), dpi=130, bbox_inches='tight')
plt.close()
print(f'  [saved] 5fold_results.png')

print(f'\n=== ALL DONE — {LABEL} ===')
print(f'  Output dir: {OUTPUT_DIR}')
