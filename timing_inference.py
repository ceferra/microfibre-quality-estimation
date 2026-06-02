"""
Mide tiempos de inferencia por imagen (ms) para cada bloque de features.
Ejecutar en Falco donde están los modelos y el dataset.

  python timing_inference.py

Salida: timing_results.csv + tabla impresa en consola.
"""

import time, joblib, numpy as np, cv2, torch, warnings
from pathlib import Path
from datasets import load_dataset
from torchvision import transforms
from PIL import Image
from sklearn.ensemble import RandomForestRegressor
warnings.filterwarnings('ignore')

DEVICE   = 'cuda' if torch.cuda.is_available() else 'cpu'
N_IMGS   = 50        # imágenes a medir (muestra aleatoria)
SEED     = 42
CA_PATH  = '/home/cesar/MFP/outputs_5fold_ca'
HF_ID    = 'femartip/microfibres_CA_filter'

print(f'Device: {DEVICE}  |  N_IMGS: {N_IMGS}')

# ── Carga imágenes de muestra ─────────────────────────────────────────────────
print('Loading dataset sample...')
ds   = load_dataset(HF_ID)['train']
rng  = np.random.default_rng(SEED)
idxs = rng.choice(len(ds), N_IMGS, replace=False)
imgs_pil = [ds[int(i)]['image'].convert('RGB') for i in idxs]
imgs_np  = [np.array(p) for p in imgs_pil]
print(f'  Loaded {N_IMGS} images  (first: {imgs_np[0].shape})')


# ─────────────────────────────────────────────────────────────────────────────
# 1. HAND-CRAFTED features  (proxy: key OpenCV ops used in F_HC)
# ─────────────────────────────────────────────────────────────────────────────
def hc_proxy(img_np):
    """Subset of HC ops to estimate F_HC timing."""
    gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY).astype(np.float32)
    # intensity stats
    _ = gray.mean(), gray.std(), np.percentile(gray, [10,25,50,75,90])
    # Sobel edge density
    dx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    dy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    _ = np.hypot(dx, dy).mean()
    # FFT magnitude stats
    fft = np.abs(np.fft.fft2(gray))
    _ = fft.mean(), fft.std()
    # Gabor (2 scales × 4 orientations = 8 filters, representative sample)
    for theta in [0, np.pi/4, np.pi/2, 3*np.pi/4]:
        kern = cv2.getGaborKernel((15,15), 4, theta, 10, 0.5, 0)
        _ = cv2.filter2D(gray, cv2.CV_32F, kern).mean()

print('\n[1/6] Hand-crafted features...')
# warm-up
hc_proxy(imgs_np[0])
t0 = time.perf_counter()
for img in imgs_np:
    hc_proxy(img)
hc_ms = (time.perf_counter() - t0) / N_IMGS * 1000
print(f'  HC proxy: {hc_ms:.1f} ms/img')


# ─────────────────────────────────────────────────────────────────────────────
# 2. DINOv2 ViT-B/14
# ─────────────────────────────────────────────────────────────────────────────
print('\n[2/6] DINOv2 ViT-B/14...')
dinov2 = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitb14',
                         verbose=False).to(DEVICE).eval()

tfm = transforms.Compose([
    transforms.Resize(560, interpolation=transforms.InterpolationMode.BICUBIC),
    transforms.CenterCrop(518),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
])

@torch.no_grad()
def dino_embed(pil):
    t = tfm(pil).unsqueeze(0).to(DEVICE)
    return dinov2(t).squeeze(0).cpu().numpy()

# warm-up
dino_embed(imgs_pil[0])
if DEVICE == 'cuda':
    torch.cuda.synchronize()

t0 = time.perf_counter()
for p in imgs_pil:
    dino_embed(p)
if DEVICE == 'cuda':
    torch.cuda.synchronize()
dino_ms = (time.perf_counter() - t0) / N_IMGS * 1000
print(f'  DINOv2 ({DEVICE}): {dino_ms:.1f} ms/img')


# ─────────────────────────────────────────────────────────────────────────────
# 3. Mask-RCNN single pass (Detectron2)
# ─────────────────────────────────────────────────────────────────────────────
print('\n[3/6] Mask-RCNN single pass...')
try:
    from detectron2.engine import DefaultPredictor
    from detectron2.config import get_cfg
    from detectron2 import model_zoo

    # Use fold-0 model
    model_path = None
    for candidate in [
        f'{CA_PATH}/fold0/model_final.pth',
        f'{CA_PATH}/fold_0/model_final.pth',
        f'{CA_PATH}/model_fold0.pth',
    ]:
        if Path(candidate).exists():
            model_path = candidate
            break

    if model_path is None:
        pths = list(Path(CA_PATH).rglob('model_final.pth'))
        if pths:
            model_path = str(sorted(pths)[0])

    if model_path:
        cfg = get_cfg()
        cfg.merge_from_file(model_zoo.get_config_file(
            'COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml'))
        cfg.MODEL.WEIGHTS   = model_path
        cfg.MODEL.ROI_HEADS.NUM_CLASSES = 1
        cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.5
        cfg.MODEL.DEVICE    = DEVICE
        predictor = DefaultPredictor(cfg)

        # warm-up
        predictor(imgs_np[0])
        if DEVICE == 'cuda':
            torch.cuda.synchronize()

        t0 = time.perf_counter()
        for img in imgs_np:
            predictor(img)
        if DEVICE == 'cuda':
            torch.cuda.synchronize()
        mrcnn1_ms = (time.perf_counter() - t0) / N_IMGS * 1000
        print(f'  MRCNN 1 pass ({DEVICE}): {mrcnn1_ms:.1f} ms/img')

        # 4. TTA: 5 passes (identity + 4 augmentations)
        print('\n[4/6] TTA — 5 Mask-RCNN passes...')
        augments = [
            lambda x: x,
            lambda x: cv2.flip(x, 1),
            lambda x: cv2.flip(x, 0),
            lambda x: cv2.rotate(x, cv2.ROTATE_90_CLOCKWISE),
            lambda x: cv2.rotate(x, cv2.ROTATE_90_COUNTERCLOCKWISE),
        ]
        # warm-up
        for aug in augments:
            predictor(aug(imgs_np[0]))
        if DEVICE == 'cuda':
            torch.cuda.synchronize()

        t0 = time.perf_counter()
        for img in imgs_np:
            for aug in augments:
                predictor(aug(img))
        if DEVICE == 'cuda':
            torch.cuda.synchronize()
        tta5_ms = (time.perf_counter() - t0) / N_IMGS * 1000
        print(f'  TTA 5 passes ({DEVICE}): {tta5_ms:.1f} ms/img')

        # 5. Multi-threshold: 1 extra pass with tau=0.2
        print('\n[5/6] Multi-threshold — 1 extra pass (tau=0.2)...')
        cfg_mt = cfg.clone()
        cfg_mt.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.2
        pred_mt = DefaultPredictor(cfg_mt)

        pred_mt(imgs_np[0])
        if DEVICE == 'cuda':
            torch.cuda.synchronize()

        t0 = time.perf_counter()
        for img in imgs_np:
            pred_mt(img)
        if DEVICE == 'cuda':
            torch.cuda.synchronize()
        mt1_ms = (time.perf_counter() - t0) / N_IMGS * 1000
        print(f'  MT 1 extra pass ({DEVICE}): {mt1_ms:.1f} ms/img')

        full_ms = tta5_ms + mt1_ms
        print(f'  Full pipeline (TTA×5 + MT×1 = 6 passes): {full_ms:.1f} ms/img')

    else:
        print('  No model_final.pth found — skipping MRCNN timing')
        mrcnn1_ms = tta5_ms = mt1_ms = full_ms = float('nan')

except ImportError:
    print('  Detectron2 not available — skipping MRCNN timing')
    mrcnn1_ms = tta5_ms = mt1_ms = full_ms = float('nan')


# ─────────────────────────────────────────────────────────────────────────────
# 6. RF meta-regressor predict
# ─────────────────────────────────────────────────────────────────────────────
print('\n[6/6] RF meta-regressor predict...')
imp = joblib.load(f'{CA_PATH}/cache_improved_features.pkl')
X_rf = np.array(imp['X'] if 'X' in imp else
                np.random.rand(len(imp['ious']), 212))  # fallback
rf = RandomForestRegressor(n_estimators=300, max_depth=10,
                            random_state=SEED, n_jobs=-1)
rf.fit(X_rf[:200], np.array(imp['ious'])[:200])  # small fit for timing

t0 = time.perf_counter()
for _ in range(N_IMGS):
    rf.predict(X_rf[:1])
rf_ms = (time.perf_counter() - t0) / N_IMGS * 1000
print(f'  RF predict (1 image): {rf_ms:.3f} ms/img')


# ─────────────────────────────────────────────────────────────────────────────
# Summary table
# ─────────────────────────────────────────────────────────────────────────────
print('\n' + '='*62)
print(f'{"Feature set":<38} {"ms/img":>8}  {"Notes"}')
print('='*62)
rows = [
    ('Hand-crafted (F_HC)',               hc_ms,      'CPU, OpenCV/NumPy'),
    (f'DINOv2 ViT-B/14 ({DEVICE})',       dino_ms,    'Separate ViT-B model'),
    (f'MRCNN baseline — 1 pass ({DEVICE})',mrcnn1_ms, 'Mandatory for segmentation'),
    (f'MRCNN × 5 — TTA ({DEVICE})',        tta5_ms,   '+4 augmented passes'),
    (f'MRCNN × 1 — MT tau=0.2 ({DEVICE})', mt1_ms,   '+1 low-threshold pass'),
    (f'Full pipeline — 6 passes ({DEVICE})',full_ms,  'TTA×5 + MT×1'),
    ('RF meta-regressor predict',          rf_ms,     'CPU, sklearn'),
]
for name, ms, note in rows:
    ms_str = f'{ms:.1f}' if not np.isnan(ms) else '  N/A'
    print(f'  {name:<36} {ms_str:>6} ms  {note}')
print('='*62)

# Save CSV
import pandas as pd
df = pd.DataFrame(rows, columns=['Feature set', 'ms_per_img', 'Notes'])
df.to_csv('/home/cesar/MFP/timing_results.csv', index=False)
print('\nSaved: /home/cesar/MFP/timing_results.csv')
