"""
Feature importance analysis for improved honest 5-fold evaluation.
Compares feature groups and top individual features for CA and Glass.

Outputs (per dataset):
  fi_improved_top30.png       — top 30 feature importances (Random Forest)
  fi_improved_groups.png      — importance by feature group
  fi_improved_correlation.png — Spearman correlation with IoU (new features highlighted)
  fi_improved_results.csv     — per-feature importance + correlation

Usage:
    python3 feature_importance_improved.py --dataset ca
    python3 feature_importance_improved.py --dataset glass
"""

import os, argparse, warnings, pickle
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import joblib
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from scipy.stats import spearmanr
import xgboost as xgb

warnings.filterwarnings('ignore')

parser = argparse.ArgumentParser()
parser.add_argument('--dataset', choices=['ca','glass'], required=True)
args = parser.parse_args()

CONFIGS = {
    'ca': {
        'output_dir': '/home/cesar/MFP/outputs_5fold_ca',
        'label':      'CA dataset',
        'best_model': 'Random Forest',
    },
    'glass': {
        'output_dir': '/home/cesar/MFP/outputs_5fold_glass',
        'label':      'Glass dataset',
        'best_model': 'XGBoost',
    },
}

cfg      = CONFIGS[args.dataset]
OUT      = cfg['output_dir']
LABEL    = cfg['label']
SEED     = 42
N_FOLDS  = 5
CNN_DIMS = 32
EPSILON  = 0.05

print(f'\n{"="*65}')
print(f'  Feature Importance Analysis — {LABEL}')
print(f'{"="*65}')

# ── Load data ─────────────────────────────────────────────────────────────────
split_info   = joblib.load(os.path.join(OUT, 'split_info.pkl'))
fold_indices = split_info['fold_indices']

imp_cache = joblib.load(os.path.join(OUT, 'cache_improved_features.pkl'))
all_ious  = np.array(imp_cache['ious'])
all_conf  = imp_cache['conf']

hc_list   = joblib.load(os.path.join(OUT, 'cache_handcrafted.pkl'))
cnn_data  = joblib.load(os.path.join(OUT, 'cache_cnn_pca_clean.pkl'))
cnn_pca   = cnn_data['cnn_pca']

df_hc  = pd.DataFrame(hc_list)
mask_cols = [c for c in df_hc.columns if c.startswith('mask_')]
if mask_cols: df_hc = df_hc.drop(columns=mask_cols)

df_conf = pd.DataFrame(all_conf)
df_cnn  = pd.DataFrame(cnn_pca, columns=[f'cnn_pca_{i}' for i in range(CNN_DIMS)])

X_full = pd.concat([df_hc, df_conf, df_cnn], axis=1)
y      = all_ious
feature_names = list(X_full.columns)
X = X_full.values.astype(np.float64)

print(f'  Features: {X.shape[1]}  |  Samples: {X.shape[0]}')

# ── Feature group assignment ──────────────────────────────────────────────────
def assign_group(name):
    if name.startswith('tta_'):         return 'TTA'
    if name.startswith('mt_'):          return 'Multi-threshold'
    if name.startswith('conf_'):        return 'I_single'
    if name.startswith('cnn_pca_'):     return 'CNN PCA'
    if name.startswith('int_'):         return 'Intensity'
    if name.startswith('glcm_'):        return 'GLCM texture'
    if name.startswith('lbp_'):         return 'LBP'
    if name.startswith('edge_'):        return 'Edge'
    if name.startswith('fft_'):         return 'FFT'
    if name.startswith('gabor_'):       return 'Gabor'
    if name.startswith('hog_'):         return 'HOG'
    if name.startswith('patch_'):       return 'Patch stats'
    return 'Other'

groups = [assign_group(n) for n in feature_names]

GROUP_COLORS = {
    'TTA':            '#e74c3c',
    'Multi-threshold':'#e67e22',
    'I_single':       '#c0392b',
    'CNN PCA':        '#8e44ad',
    'Intensity':      '#2980b9',
    'GLCM texture':   '#1abc9c',
    'LBP':            '#27ae60',
    'Edge':           '#f39c12',
    'FFT':            '#16a085',
    'Gabor':          '#2ecc71',
    'HOG':            '#3498db',
    'Patch stats':    '#95a5a6',
    'Other':          '#bdc3c7',
}

# ── Train on full data for importance (not CV — just for visualization) ───────
print('\n=== Training Random Forest on full data for importance ===')
scaler = StandardScaler()
X_sc   = scaler.fit_transform(X)

rf = RandomForestRegressor(n_estimators=500, max_depth=12, random_state=SEED, n_jobs=-1)
rf.fit(X_sc, y)
importances = rf.feature_importances_

# Also train XGBoost for Glass
xgb_model = xgb.XGBRegressor(n_estimators=400, max_depth=6, learning_rate=0.03,
                               subsample=0.8, colsample_bytree=0.7,
                               random_state=SEED, verbosity=0)
xgb_model.fit(X_sc, y)
xgb_importances = xgb_model.feature_importances_

# Use the dataset's best model for main importance
main_imp = xgb_importances if cfg['best_model'] == 'XGBoost' else importances

# ── Spearman correlations ─────────────────────────────────────────────────────
print('=== Computing Spearman correlations ===')
correlations = []
for j in range(X.shape[1]):
    rho, _ = spearmanr(X[:, j], y)
    correlations.append(float(rho) if not np.isnan(rho) else 0.0)
correlations = np.array(correlations)

# ── Save per-feature results CSV ──────────────────────────────────────────────
df_fi = pd.DataFrame({
    'feature':    feature_names,
    'group':      groups,
    'rf_importance':   importances,
    'xgb_importance':  xgb_importances,
    'spearman_rho':    correlations,
})
df_fi = df_fi.sort_values('rf_importance', ascending=False)
df_fi.to_csv(os.path.join(OUT, 'fi_improved_results.csv'), index=False)
print(f'  [saved] fi_improved_results.csv')

# ── Plot 1: Top-30 feature importances ───────────────────────────────────────
top30 = df_fi.head(30)
colors_bar = [GROUP_COLORS.get(g, '#bdc3c7') for g in top30['group']]

fig, ax = plt.subplots(figsize=(10, 8))
bars = ax.barh(range(len(top30)), top30['rf_importance'].values[::-1] if cfg['best_model']=='Random Forest'
               else top30['xgb_importance'].values[::-1],
               color=colors_bar[::-1], edgecolor='k', lw=0.4)
# Use main importance for display
imp_col = 'rf_importance' if cfg['best_model'] == 'Random Forest' else 'xgb_importance'
bars = ax.barh(range(len(top30)), top30[imp_col].values[::-1],
               color=colors_bar[::-1], edgecolor='k', lw=0.4)

ax.set_yticks(range(len(top30)))
ax.set_yticklabels(top30['feature'].values[::-1], fontsize=8)
ax.set_xlabel('Feature Importance', fontsize=10)
ax.set_title(f'Top-30 Feature Importances ({cfg["best_model"]}) — {LABEL}', fontsize=11, fontweight='bold')
ax.grid(axis='x', alpha=0.3)
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)

# Legend
from matplotlib.patches import Patch
seen_groups = list(dict.fromkeys(top30['group'].values[::-1]))
legend_elems = [Patch(facecolor=GROUP_COLORS.get(g,'#bdc3c7'), label=g) for g in seen_groups]
ax.legend(handles=legend_elems, loc='lower right', fontsize=8, framealpha=0.9)

plt.tight_layout()
plt.savefig(os.path.join(OUT, 'fi_improved_top30.png'), dpi=130, bbox_inches='tight')
plt.close()
print(f'  [saved] fi_improved_top30.png')

# ── Plot 2: Importance by feature group ──────────────────────────────────────
df_fi['group_str'] = groups
group_imp = df_fi.groupby('group_str')[['rf_importance','xgb_importance','spearman_rho']].agg({
    'rf_importance':  'sum',
    'xgb_importance': 'sum',
    'spearman_rho':   lambda x: float(np.mean(np.abs(x))),
}).reset_index()
group_imp = group_imp.sort_values('rf_importance', ascending=False)

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle(f'Feature Group Analysis — {LABEL}', fontsize=12, fontweight='bold')

# Left: total importance by group
g_colors = [GROUP_COLORS.get(g,'#bdc3c7') for g in group_imp['group_str']]
ax = axes[0]
bars = ax.bar(range(len(group_imp)), group_imp['rf_importance'], color=g_colors, edgecolor='k', lw=0.5)
ax.set_xticks(range(len(group_imp)))
ax.set_xticklabels([g.replace(' ','\n') for g in group_imp['group_str']], fontsize=8)
ax.set_title('Total RF Importance by Group', fontsize=10, fontweight='bold')
ax.set_ylabel('Summed importance')
ax.grid(axis='y', alpha=0.3)
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
for bar, v in zip(bars, group_imp['rf_importance']):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.001,
            f'{v:.3f}', ha='center', fontsize=7.5, fontweight='bold')

# Right: mean |Spearman| by group
ax = axes[1]
bars = ax.bar(range(len(group_imp)), group_imp['spearman_rho'], color=g_colors, edgecolor='k', lw=0.5)
ax.set_xticks(range(len(group_imp)))
ax.set_xticklabels([g.replace(' ','\n') for g in group_imp['group_str']], fontsize=8)
ax.set_title('Mean |Spearman ρ| with IoU by Group', fontsize=10, fontweight='bold')
ax.set_ylabel('Mean |ρ|')
ax.grid(axis='y', alpha=0.3)
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
for bar, v in zip(bars, group_imp['spearman_rho']):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.003,
            f'{v:.3f}', ha='center', fontsize=7.5, fontweight='bold')

plt.tight_layout()
plt.savefig(os.path.join(OUT, 'fi_improved_groups.png'), dpi=130, bbox_inches='tight')
plt.close()
print(f'  [saved] fi_improved_groups.png')

# ── Plot 3: Spearman correlation — new features highlighted ──────────────────
# Focus on confidence + TTA + MT features (the interesting ones)
interesting_groups = ['I_single', 'TTA', 'Multi-threshold']
df_int = df_fi[df_fi['group'].isin(interesting_groups)].copy()
df_int = df_int.reindex(df_int['spearman_rho'].abs().sort_values(ascending=False).index)
df_int = df_int.head(30)

colors_corr = [GROUP_COLORS.get(g,'#bdc3c7') for g in df_int['group']]

fig, ax = plt.subplots(figsize=(10, 7))
rhos = df_int['spearman_rho'].values
ax.barh(range(len(df_int)), rhos[::-1], color=colors_corr[::-1], edgecolor='k', lw=0.4)
ax.axvline(0, color='k', lw=0.8)
ax.set_yticks(range(len(df_int)))
ax.set_yticklabels(df_int['feature'].values[::-1], fontsize=8)
ax.set_xlabel('Spearman ρ with IoU', fontsize=10)
ax.set_title(f'Spearman Correlation — Confidence, TTA & Multi-threshold Features\n{LABEL}',
             fontsize=10, fontweight='bold')
ax.grid(axis='x', alpha=0.3)
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)

legend_elems = [Patch(facecolor=GROUP_COLORS[g], label=g) for g in interesting_groups]
ax.legend(handles=legend_elems, loc='lower right', fontsize=9, framealpha=0.9)

plt.tight_layout()
plt.savefig(os.path.join(OUT, 'fi_improved_correlation.png'), dpi=130, bbox_inches='tight')
plt.close()
print(f'  [saved] fi_improved_correlation.png')

# ── Print top-20 summary ──────────────────────────────────────────────────────
print(f'\n=== Top-20 features by importance ({cfg["best_model"]}) ===')
print(f'{"Feature":<35} {"Group":<18} {"Importance":>11} {"Spearman ρ":>11}')
print('-'*77)
for _, row in df_fi.head(20).iterrows():
    imp_val = row['xgb_importance'] if cfg['best_model'] == 'XGBoost' else row['rf_importance']
    print(f'{row["feature"]:<35} {row["group"]:<18} {imp_val:>11.4f} {row["spearman_rho"]:>+11.4f}')

print(f'\n=== Group summary ===')
print(f'{"Group":<18} {"RF Imp":>8} {"Mean |ρ|":>10}')
print('-'*38)
for _, row in group_imp.iterrows():
    print(f'{row["group_str"]:<18} {row["rf_importance"]:>8.4f} {row["spearman_rho"]:>10.4f}')

print(f'\n=== ALL DONE — {LABEL} ===')
