"""
Regenera la figura de risk-coverage SIN zona sombreada.
Salida: ~/MFP/falco_risk_coverage_v9.png
"""
import joblib, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold
from sklearn.preprocessing import RobustScaler

SEED   = 42
CA_DIR = '/home/cesar/MFP/outputs_5fold_ca'
GL_DIR = '/home/cesar/MFP/outputs_5fold_glass'

def load_data(path):
    d = joblib.load(f'{path}/cache_improved_features.pkl')
    ious         = np.array(d['ious'])
    conf_list    = d['conf']
    fold_indices = d['fold_indices']

    feat_keys = [
        'conf_score_mean','conf_score_max','conf_score_min','conf_score_std',
        'conf_n_inst','conf_pred_area',
        'tta_iou_mean','tta_iou_std','tta_area_std','tta_agreement',
        'mt_area_range','mt_area_std',
    ]
    X = np.array([[c.get(k, 0.0) for k in feat_keys] for c in conf_list])

    tta_iou_mean = np.array([c.get('tta_iou_mean', 0.0) for c in conf_list])
    conf_mean    = np.array([c.get('conf_score_mean', 0.0) for c in conf_list])
    return ious, X, tta_iou_mean, conf_mean, fold_indices


def oof_rf(ious, X, fold_indices):
    preds = np.zeros_like(ious)
    kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
    for tr_idx, te_idx in kf.split(X):
        sc = RobustScaler().fit(X[tr_idx])
        rf = RandomForestRegressor(n_estimators=300, max_depth=10,
                                   min_samples_leaf=5, random_state=SEED,
                                   n_jobs=-1)
        rf.fit(sc.transform(X[tr_idx]), ious[tr_idx])
        preds[te_idx] = rf.predict(sc.transform(X[te_idx]))
    return preds


def risk_coverage_curve(ious, signal, coverages):
    """Mean IoU when accepting the top `c` fraction by descending signal."""
    order = np.argsort(signal)[::-1]
    n = len(ious)
    means = []
    for c in coverages:
        k = max(1, int(np.ceil(c * n)))
        means.append(ious[order[:k]].mean())
    return np.array(means)


def plot_dataset(ax, ious, tta, conf, rf_pred, label, baseline_color='grey'):
    coverages = np.linspace(0.05, 1.0, 50)
    mu = ious.mean()

    # random baseline with shaded band (5th-95th pct over 500 shuffles)
    n = len(ious)
    n_shuffles = 500
    rng = np.random.default_rng(42)
    random_curves = np.array([
        [ious[rng.permutation(n)[:max(1, int(np.ceil(c * n)))]].mean()
         for c in coverages]
        for _ in range(n_shuffles)
    ])
    p5  = np.percentile(random_curves, 5,  axis=0)
    p95 = np.percentile(random_curves, 95, axis=0)
    ax.fill_between(coverages * 100, p5, p95,
                    color=baseline_color, alpha=0.2, label='Random (5th–95th pct)')
    ax.axhline(mu, color=baseline_color, linewidth=1.2, linestyle='--')

    ax.plot(coverages * 100,
            risk_coverage_curve(ious, conf, coverages),
            color='steelblue', linewidth=1.8, label='Detection confidence')

    ax.plot(coverages * 100,
            risk_coverage_curve(ious, tta, coverages),
            color='darkorange', linewidth=1.8, label='TTA consistency')

    ax.plot(coverages * 100,
            risk_coverage_curve(ious, rf_pred, coverages),
            color='crimson', linewidth=2.2, label='Meta-regressor (RF)')

    ax.set_xlim(5, 100)
    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel('Coverage (%)', fontsize=11)
    ax.set_ylabel('Mean IoU', fontsize=11)
    ax.set_title(label, fontsize=12)
    ax.legend(fontsize=9, loc='lower right')
    ax.grid(True, alpha=0.3)


# ── CA ───────────────────────────────────────────────────────────────────────
print('Loading CA...')
ious_ca, X_ca, tta_ca, conf_ca, fi_ca = load_data(CA_DIR)
print('  OOF RF CA...')
rf_ca = oof_rf(ious_ca, X_ca, fi_ca)

# ── Glass ─────────────────────────────────────────────────────────────────────
print('Loading Glass...')
ious_gl, X_gl, tta_gl, conf_gl, fi_gl = load_data(GL_DIR)
print('  OOF RF Glass...')
rf_gl = oof_rf(ious_gl, X_gl, fi_gl)

# ── Plot ─────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
plot_dataset(axes[0], ious_ca, tta_ca, conf_ca, rf_ca, 'CA dataset')
plot_dataset(axes[1], ious_gl, tta_gl, conf_gl, rf_gl, 'Glass dataset')
plt.tight_layout()
out = '/home/cesar/MFP/falco_risk_coverage_v9.png'
plt.savefig(out, dpi=150, bbox_inches='tight')
print(f'Saved: {out}')
