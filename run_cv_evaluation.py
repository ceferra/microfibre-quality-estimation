"""
Unified 5-fold CV evaluation for both CA and Glass datasets.
============================================================
Replaces the single train/val split evaluation with proper 5-fold CV
for ALL models. Uses cached features — no GPU inference needed.

Outputs (per dataset):
  results_cv.csv          — mean ± std for all models, all metrics
  results_cv_full.csv     — per-fold raw scores
  04_metrics_bar_chart.png — updated bar chart
  05_scatter_predicted_vs_true.png — best model scatter (OOF predictions)

Usage:
  python run_cv_evaluation.py --dataset ca
  python run_cv_evaluation.py --dataset glass
  python run_cv_evaluation.py --dataset both
"""

import os, sys, argparse, warnings
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import joblib
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from scipy.stats import spearmanr
import xgboost as xgb

warnings.filterwarnings('ignore')

SEED    = 42
EPSILON = 0.05

CONFIGS = {
    'ca': {
        'output_dir':  '/home/cesar/MFP/outputs_d2_v2',
        'cache_raw':   '/home/cesar/MFP/outputs_d2_v2/cache_raw_scores.pkl',
        'cache_hc':    '/home/cesar/MFP/outputs_d2_v2/cache_handcrafted.pkl',
        'cache_cnn':   '/home/cesar/MFP/outputs_d2_v2/cache_cnn_pca.pkl',
        'label':       'CA dataset',
    },
    'glass': {
        'output_dir':  '/home/cesar/MFP/outputs_glass',
        'cache_raw':   '/home/cesar/MFP/outputs_glass/cache_raw_scores.pkl',
        'cache_hc':    '/home/cesar/MFP/outputs_glass/cache_handcrafted.pkl',
        'cache_cnn':   '/home/cesar/MFP/outputs_glass/cache_cnn_pca.pkl',
        'label':       'Glass dataset',
    },
}

# ── Metrics ───────────────────────────────────────────────────────────────────
def compute_metrics(y_true, y_pred):
    mae   = mean_absolute_error(y_true, y_pred)
    rmse  = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2    = r2_score(y_true, y_pred)
    rho,_ = spearmanr(y_true, y_pred)
    nz    = y_true != 0
    mape  = float(np.mean(np.abs((y_true[nz]-y_pred[nz])/y_true[nz]))*100) if nz.any() else float('nan')
    w5    = float(np.mean(np.abs(y_true-y_pred) <= EPSILON)*100)
    return dict(MAE=mae, RMSE=rmse, R2=r2, Spearman=float(rho), MAPE=mape, Within5=w5)

# ── Model definitions ─────────────────────────────────────────────────────────
def make_models():
    return {
        'Mean predictor':    DummyRegressor(strategy='mean'),
        'Median predictor':  DummyRegressor(strategy='median'),
        # RobustScaler for linear models — immune to outliers like hog_energy z=34
        'Linear Regression': Pipeline([('sc', RobustScaler()), ('m', LinearRegression())]),
        'Ridge Regression':  Pipeline([('sc', RobustScaler()), ('m', Ridge(alpha=10.0))]),
        'Random Forest':     Pipeline([('sc', StandardScaler()),
                                       ('m', RandomForestRegressor(n_estimators=300, max_depth=12,
                                                                    random_state=SEED, n_jobs=-1))]),
        'XGBoost':           Pipeline([('sc', StandardScaler()),
                                       ('m', xgb.XGBRegressor(n_estimators=400, max_depth=6,
                                                               learning_rate=0.03, subsample=0.8,
                                                               colsample_bytree=0.7, reg_alpha=0.1,
                                                               reg_lambda=1.0, random_state=SEED,
                                                               verbosity=0))]),
        'Gradient Boosting': Pipeline([('sc', StandardScaler()),
                                       ('m', GradientBoostingRegressor(n_estimators=300, max_depth=5,
                                                                        learning_rate=0.05, subsample=0.8,
                                                                        random_state=SEED))]),
        'MLP':               Pipeline([('sc', RobustScaler()),
                                       ('m', MLPRegressor(hidden_layer_sizes=(256,128,64),
                                                          activation='relu', max_iter=800,
                                                          early_stopping=True, random_state=SEED))]),
    }

# ── Main CV function ──────────────────────────────────────────────────────────
def run_cv(dataset_key):
    cfg = CONFIGS[dataset_key]
    out = cfg['output_dir']
    print(f'\n{"="*70}')
    print(f'  5-fold CV evaluation — {cfg["label"]}')
    print(f'{"="*70}')

    # Load caches
    print('\n--- Loading feature caches ---')
    if not all(os.path.exists(cfg[k]) for k in ['cache_raw','cache_hc','cache_cnn']):
        raise FileNotFoundError(f'Missing cache files for {dataset_key}. Run the pipeline first.')

    raw_cache = joblib.load(cfg['cache_raw'])
    hc_list   = joblib.load(cfg['cache_hc'])
    cnn_cache = joblib.load(cfg['cache_cnn'])

    y          = np.array(raw_cache['ious'])
    conf_s     = pd.DataFrame(raw_cache['conf_single'])
    conf_e     = pd.DataFrame(raw_cache['conf_ensemble'])
    df_hc      = pd.DataFrame(hc_list)
    cnn_pca    = cnn_cache['cnn_pca']
    CNN_DIMS   = cnn_pca.shape[1]
    df_cnn     = pd.DataFrame(cnn_pca, columns=[f'cnn_pca_{i}' for i in range(CNN_DIMS)])

    # Remove GT mask features if present (they leak ground truth)
    mask_cols = [c for c in df_hc.columns if c.startswith('mask_')]
    if mask_cols:
        print(f'  Removing GT mask features: {mask_cols}')
        df_hc = df_hc.drop(columns=mask_cols)

    X = pd.concat([df_hc, conf_s, conf_e, df_cnn], axis=1)
    print(f'  n={len(y)}  features={X.shape[1]}')
    print(f'  IoU  mean={y.mean():.3f}  std={y.std():.3f}')

    X_np = X.values.astype(np.float64)
    kf   = KFold(n_splits=5, shuffle=True, random_state=SEED)
    models = make_models()

    # ── 5-fold CV for each model ──────────────────────────────────────────────
    summary_rows = []
    fold_rows    = []
    oof_preds    = {}   # for scatter plots

    for name, mdl in models.items():
        fold_metrics = []
        oof_pred_arr = np.full(len(y), np.nan)

        for fold_i, (tr, te) in enumerate(kf.split(X_np)):
            import pickle
            mdl_clone = pickle.loads(pickle.dumps(mdl))  # fresh clone each fold
            mdl_clone.fit(X_np[tr], y[tr])
            yp = mdl_clone.predict(X_np[te])
            yp = np.clip(yp, 0.0, 1.0)
            oof_pred_arr[te] = yp
            m  = compute_metrics(y[te], yp)
            m['fold'] = fold_i
            fold_metrics.append(m)
            fold_rows.append({'model': name, 'fold': fold_i, **m})

        oof_preds[name] = oof_pred_arr.copy()

        # Aggregate
        keys = ['MAE','RMSE','R2','Spearman','MAPE','Within5']
        row  = {'Model': name}
        for k in keys:
            vals = [fm[k] for fm in fold_metrics if not np.isnan(fm[k])]
            row[f'{k}_mean'] = np.mean(vals) if vals else float('nan')
            row[f'{k}_std']  = np.std(vals)  if vals else float('nan')
        summary_rows.append(row)

        print(f"  {name:<22} R²={row['R2_mean']:+.4f}±{row['R2_std']:.4f}  "
              f"MAE={row['MAE_mean']:.4f}  ρ={row['Spearman_mean']:.4f}")

    df_summary = pd.DataFrame(summary_rows)
    df_folds   = pd.DataFrame(fold_rows)

    df_summary.to_csv(os.path.join(out, 'results_cv.csv'), index=False)
    df_folds.to_csv(os.path.join(out, 'results_cv_full.csv'), index=False)
    print(f"\n  [saved] results_cv.csv")
    print(f"  [saved] results_cv_full.csv")

    # ── Bar chart ─────────────────────────────────────────────────────────────
    model_names = df_summary['Model'].tolist()
    n_models    = len(model_names)
    bar_colors  = ['#b0b0b0']*4 + ['#2196F3','#4CAF50','#FF9800','#FF5722']

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle(f'5-fold CV model comparison — {cfg["label"]}', fontsize=12, fontweight='bold')

    for ax, (metric, label) in zip(axes, [
        ('R2',       'R²  (higher is better)'),
        ('MAE',      'MAE  (lower is better)'),
        ('Spearman', 'Spearman ρ  (higher is better)'),
    ]):
        means = df_summary[f'{metric}_mean'].values
        stds  = df_summary[f'{metric}_std'].values
        valid = ~np.isnan(means) & (np.abs(means) < 100)   # clip crazy linear values
        display_means = np.where(valid, means, 0.0)
        display_stds  = np.where(valid, stds, 0.0)

        bars = ax.bar(range(n_models), display_means, yerr=display_stds,
                      color=bar_colors[:n_models], capsize=4,
                      edgecolor='k', linewidth=0.5)
        ax.axvline(3.5, color='k', linestyle='--', lw=0.8, alpha=0.4)
        ax.set_title(label, fontsize=10, fontweight='bold')
        ax.set_xticks(range(n_models))
        ax.set_xticklabels([n.replace(' ','\n') for n in model_names], fontsize=7.5)
        ax.grid(axis='y', alpha=0.3)
        ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)

        for bar, v, ok in zip(bars, display_means, valid):
            label_txt = f'{v:.3f}' if ok else 'unstable'
            ax.text(bar.get_x()+bar.get_width()/2,
                    bar.get_height() + max(display_stds)*0.3,
                    label_txt, ha='center', va='bottom', fontsize=7, fontweight='bold')

    plt.tight_layout()
    plt.savefig(os.path.join(out, '04_metrics_bar_chart.png'), dpi=130, bbox_inches='tight')
    plt.close()
    print(f'  [saved] 04_metrics_bar_chart.png')

    # ── OOF scatter: best model ───────────────────────────────────────────────
    tree_models = ['Random Forest','XGBoost','Gradient Boosting']
    best_name   = max(tree_models,
                      key=lambda n: df_summary.loc[df_summary['Model']==n,'R2_mean'].values[0])
    best_r2     = df_summary.loc[df_summary['Model']==best_name,'R2_mean'].values[0]
    best_r2_std = df_summary.loc[df_summary['Model']==best_name,'R2_std'].values[0]
    y_oof       = oof_preds[best_name]

    valid_mask = ~np.isnan(y_oof)
    plt.figure(figsize=(5,5))
    plt.scatter(y[valid_mask], y_oof[valid_mask], alpha=0.35, s=15, color='#2980b9')
    lims = [min(y.min(), y_oof[valid_mask].min())-0.02,
            max(y.max(), y_oof[valid_mask].max())+0.02]
    plt.plot(lims, lims, 'r--', lw=1.2)
    plt.xlim(lims); plt.ylim(lims)
    plt.xlabel('True IoU', fontsize=11); plt.ylabel('Predicted IoU (OOF)', fontsize=11)
    plt.title(f'{best_name}\nR² = {best_r2:.3f} ± {best_r2_std:.3f}  ({cfg["label"]})',
              fontsize=10, fontweight='bold')
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(out, '05_scatter_predicted_vs_true.png'), dpi=130, bbox_inches='tight')
    plt.close()
    print(f'  [saved] 05_scatter_predicted_vs_true.png')

    # ── Fold stability plot ───────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(11, 4))
    tree_df = df_folds[df_folds['model'].isin(tree_models)]
    fold_colors = ['#2196F3','#4CAF50','#FF9800']
    for (model_name, group), col in zip(tree_df.groupby('model'), fold_colors):
        folds = group['fold'].values
        r2s   = group['R2'].values
        ax.plot(folds, r2s, 'o-', label=model_name, color=col, lw=1.5, ms=6)
    ax.set_xlabel('Fold', fontsize=10); ax.set_ylabel('R²', fontsize=10)
    ax.set_title(f'R² per fold — tree models ({cfg["label"]})', fontsize=11, fontweight='bold')
    ax.set_xticks(range(5)); ax.legend(fontsize=9); ax.grid(alpha=0.3)
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
    plt.tight_layout()
    plt.savefig(os.path.join(out, '12_cv_fold_stability.png'), dpi=130, bbox_inches='tight')
    plt.close()
    print(f'  [saved] 12_cv_fold_stability.png')

    return df_summary


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', choices=['ca','glass','both'], default='both')
    args = parser.parse_args()

    datasets = ['ca','glass'] if args.dataset == 'both' else [args.dataset]
    results  = {}
    for ds in datasets:
        results[ds] = run_cv(ds)

    if len(results) == 2:
        # Print side-by-side summary
        print('\n' + '='*70)
        print('COMPARATIVE SUMMARY (Gradient Boosting, 5-fold CV)')
        print('='*70)
        for ds, df in results.items():
            gb = df[df['Model']=='Gradient Boosting'].iloc[0]
            print(f"  {CONFIGS[ds]['label']:20s}  "
                  f"R²={gb['R2_mean']:.4f}±{gb['R2_std']:.4f}  "
                  f"MAE={gb['MAE_mean']:.4f}  "
                  f"ρ={gb['Spearman_mean']:.4f}")

    print('\n=== DONE ===')
