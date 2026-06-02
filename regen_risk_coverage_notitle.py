"""
Risk-coverage figure — mismo estilo que v7b pero SIN título superior.
Salida: ~/MFP/falco_risk_coverage_v10.png
"""
import joblib, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold
from sklearn.preprocessing import RobustScaler

SEED   = 42
CA_DIR = '/home/cesar/MFP/outputs_5fold_ca'
GL_DIR = '/home/cesar/MFP/outputs_5fold_glass'

# ── Data loading ──────────────────────────────────────────────────────────────
def load_data(path):
    imp  = joblib.load(f'{path}/cache_improved_features.pkl')
    hc   = joblib.load(f'{path}/cache_handcrafted.pkl')
    cnn  = joblib.load(f'{path}/cache_cnn_pca_clean.pkl')

    ious      = np.array(imp['ious'])
    conf_list = imp['conf']

    # HC features (148-d)
    hc_keys = sorted(hc[0].keys())
    X_hc = np.array([[row[k] for k in hc_keys] for row in hc], dtype=float)

    # CNN features (32-d)
    X_cnn = np.array(cnn['cnn_pca'], dtype=float)

    # conf + TTA + MT features from imp['conf']
    conf_keys = sorted(conf_list[0].keys())
    X_conf = np.array([[c.get(k, 0.0) for k in conf_keys] for c in conf_list], dtype=float)

    X = np.hstack([X_hc, X_cnn, X_conf])

    tta_iou_mean = np.array([c.get('tta_iou_mean', 0.0) for c in conf_list])
    conf_mean    = np.array([c.get('conf_score_mean', 0.0) for c in conf_list])
    return ious, X, tta_iou_mean, conf_mean

def oof_rf(ious, X):
    preds = np.zeros_like(ious)
    kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
    for tr_idx, te_idx in kf.split(X):
        sc = RobustScaler().fit(X[tr_idx])
        rf = RandomForestRegressor(n_estimators=300, max_depth=10,
                                   min_samples_leaf=5, random_state=SEED, n_jobs=-1)
        rf.fit(sc.transform(X[tr_idx]), ious[tr_idx])
        preds[te_idx] = rf.predict(sc.transform(X[te_idx]))
    return preds

def rc_curve(ious, signal, coverages):
    order = np.argsort(signal)[::-1]
    n = len(ious)
    return np.array([ious[order[:max(1, int(np.ceil(c*n)))]].mean() for c in coverages])

# ── Plot one dataset ──────────────────────────────────────────────────────────
def plot_panel(ax, ious, tta, conf, rf_pred, title):
    coverages = np.linspace(0.05, 1.0, 80)
    mu        = ious.mean()
    n         = len(ious)
    rng       = np.random.default_rng(SEED)

    # Random band (500 shuffles)
    rand_curves = np.array([
        [ious[rng.permutation(n)[:max(1, int(np.ceil(c*n)))]].mean()
         for c in coverages]
        for _ in range(500)
    ])
    p5, p95 = np.percentile(rand_curves, [5, 95], axis=0)

    ax.fill_between(coverages*100, p5, p95, color='grey', alpha=0.18,
                    label='Random baseline')
    ax.axhline(mu, color='grey', linewidth=1.0, linestyle='--')
    ax.axhline(mu, color='black', linewidth=1.0, linestyle=':',
               label=f'All images (μ={mu:.3f})')

    rc_conf = rc_curve(ious, conf, coverages)
    rc_tta  = rc_curve(ious, tta,  coverages)
    rc_rf   = rc_curve(ious, rf_pred, coverages)

    ax.plot(coverages*100, rc_conf, color='green',  linewidth=1.8,
            linestyle='-.', label='Detection confidence')
    ax.plot(coverages*100, rc_tta,  color='steelblue', linewidth=2.0,
            label='TTA consistency')
    ax.plot(coverages*100, rc_rf,   color='crimson', linewidth=2.4,
            label='Meta-regressor (RF)')


    ax.set_xlim(5, 100)
    ax.set_title(title, fontsize=12, fontweight='bold')
    ax.set_xlabel('Coverage (% of images accepted)', fontsize=10)
    ax.set_ylabel('Mean IoU (accepted images)', fontsize=10)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'{int(x)}%'))
    ax.legend(fontsize=8.5, loc='lower right')
    ax.grid(True, alpha=0.25)

# ── Main ──────────────────────────────────────────────────────────────────────
print('Loading CA...')
ious_ca, X_ca, tta_ca, conf_ca = load_data(CA_DIR)
print('  OOF RF CA...')
rf_ca = oof_rf(ious_ca, X_ca)

print('Loading Glass...')
ious_gl, X_gl, tta_gl, conf_gl = load_data(GL_DIR)
print('  OOF RF Glass...')
rf_gl = oof_rf(ious_gl, X_gl)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))
plot_panel(ax1, ious_ca, tta_ca, conf_ca, rf_ca, 'CA dataset')
plot_panel(ax2, ious_gl, tta_gl, conf_gl, rf_gl, 'Glass dataset')

plt.tight_layout()
out = '/home/cesar/MFP/falco_risk_coverage_v10.png'
plt.savefig(out, dpi=150, bbox_inches='tight')
print(f'Saved: {out}')
