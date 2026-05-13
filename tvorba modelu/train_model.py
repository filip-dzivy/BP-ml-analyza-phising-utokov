"""
Tréning 4 modelov pre detekciu phishingu
Random Forest | Logistic Regression | Decision Tree | XGBoost
10-fold stratified CV + vizualizácie ROC / PR / Feature Importance
"""
import os, json, warnings
import numpy as np
import pandas as pd
import joblib
warnings.filterwarnings('ignore')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, make_scorer,
    roc_curve, precision_recall_curve, average_precision_score,
)

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False
    print('[WARN] xgboost nie je nainštalovaný — pip install xgboost')

# ── Cesty ─────────────────────────────────────────────────────
BASE     = os.path.dirname(os.path.abspath(__file__))
DATASET  = os.path.join(BASE, '..', 'dataset', 'url_scraping', 'dataset_balanced-v2.csv')
MODELS_D = os.path.join(BASE, '..', 'phisherman', 'models')
PLOTS_D  = os.path.join(BASE, '..', 'phisherman', 'static', 'plots')
os.makedirs(MODELS_D, exist_ok=True)
os.makedirs(PLOTS_D,  exist_ok=True)

# Stĺpce vyradené z trénovania (broken v datasete alebo chýbajú v extraktore)
DROP_FEATURES = [
    'domain_age_days', 'domain_expiry_days', 'num_redirects',
    'dns_a_count', 'dns_ns_count', 'dns_mx_count', 'dns_ttl', 'dns_has_spf',
]
CV_FOLDS = 10
TOP_N_FI = 20  # top features v grafoch

# ── Načítanie dát ─────────────────────────────────────────────
print('Načítavam dataset...')
df = pd.read_csv(DATASET)
feat_cols = [c for c in df.columns if c not in DROP_FEATURES + ['url', 'label']]
X = df[feat_cols]
y = df['label']
print(f'Riadkov  : {len(df):,}')
print(f'Features : {len(feat_cols)}')
print(f'Phishing : {(y==1).sum():,}  ({100*(y==1).mean():.1f}%)')
print(f'Legit    : {(y==0).sum():,}  ({100*(y==0).mean():.1f}%)')

# ── Split 70 / 30 ─────────────────────────────────────────────
print('\nDelím dataset (70/30, stratifikované)...')
X_temp, X_test, y_temp, y_test = train_test_split(
    X, y, test_size=0.30, random_state=42, stratify=y,
)

# Mierne nevyvážená trénovacia množina (55 % ph / 45 % le)
idx_ph     = y_temp[y_temp == 1].index
idx_le     = y_temp[y_temp == 0].index
n_ph       = len(idx_ph)
n_le       = int(n_ph * (45 / 55))
rng        = np.random.RandomState(42)
idx_le_sub = rng.choice(idx_le, size=n_le, replace=False)
train_idx  = rng.permutation(np.concatenate([idx_ph, idx_le_sub]))
X_train    = X_temp.loc[train_idx]
y_train    = y_temp.loc[train_idx]

print(f'Tréning : {len(X_train):,}  '
      f'(ph={(y_train==1).sum():,} = {100*(y_train==1).mean():.1f}%  |  '
      f'le={(y_train==0).sum():,} = {100*(y_train==0).mean():.1f}%)')
print(f'Test    : {len(X_test):,}   '
      f'(ph={(y_test==1).sum():,} = {100*(y_test==1).mean():.1f}%  |  '
      f'le={(y_test==0).sum():,} = {100*(y_test==0).mean():.1f}%)')

# ── Triedne váhy ──────────────────────────────────────────────
cw  = {0: 1.0, 1: len(y_train[y_train==0]) / len(y_train[y_train==1])}
spw = len(y_train[y_train==0]) / len(y_train[y_train==1])
print(f'\nTriedne váhy: legit={cw[0]:.3f}, phishing={cw[1]:.3f}')

# ── Definícia modelov ─────────────────────────────────────────
MODELS = {
    'rf': {
        'name':  'Random Forest',
        'short': 'RF',
        'color': '#2ecc71',
        'estimator': RandomForestClassifier(
            n_estimators=300, min_samples_leaf=2,
            class_weight=cw, random_state=42, n_jobs=-1,
        ),
    },
    'dt': {
        'name':  'Decision Tree',
        'short': 'DT',
        'color': '#3498db',
        'estimator': DecisionTreeClassifier(
            max_depth=20, min_samples_leaf=2,
            class_weight=cw, random_state=42,
        ),
    },
    'lr': {
        'name':  'Logistic Regression',
        'short': 'LR',
        'color': '#f39c12',
        'estimator': Pipeline([
            ('scaler', StandardScaler()),
            ('clf', LogisticRegression(
                max_iter=1000, C=1.0,
                class_weight=cw, random_state=42, n_jobs=-1,
            )),
        ]),
    },
}

if HAS_XGB:
    MODELS['xgb'] = {
        'name':  'XGBoost',
        'short': 'XGB',
        'color': '#e74c3c',
        'estimator': XGBClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.1,
            scale_pos_weight=spw, random_state=42, n_jobs=-1,
            eval_metric='logloss', verbosity=0,
        ),
    }

# ── Scoring ───────────────────────────────────────────────────
def _fpr(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return fp / (fp + tn)

scoring = {
    'accuracy':  'accuracy',
    'precision': 'precision',
    'recall':    'recall',
    'f1':        'f1',
    'roc_auc':   'roc_auc',
    'fpr':       make_scorer(_fpr),
}

skf = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=42)

# ── Tréning každého modelu ────────────────────────────────────
trained = {}

for key, cfg in MODELS.items():
    print(f'\n{"="*60}')
    print(f'  {cfg["name"]}')
    print(f'{"="*60}')

    # 10-fold CV
    print(f'  {CV_FOLDS}-fold CV...')
    cv_res = cross_validate(
        cfg['estimator'], X_train, y_train,
        cv=skf, scoring=scoring, n_jobs=1,
    )

    cv_summary = {}
    print(f'  {"metric":<12} {"mean":>8} {"±std":>8} {"min":>8} {"max":>8}')
    for m in ['accuracy', 'precision', 'recall', 'f1', 'roc_auc', 'fpr']:
        vals = cv_res[f'test_{m}']
        cv_summary[m] = {
            'mean':     round(float(vals.mean()), 4),
            'std':      round(float(vals.std()),  4),
            'per_fold': [round(float(v), 4) for v in vals],
        }
        print(f'  {m:<12} {vals.mean():>8.4f} {vals.std():>8.4f}'
              f' {vals.min():>8.4f} {vals.max():>8.4f}')

    # Finálny model na celej trénovacej množine
    print('  Trénujem finálny model...')
    cfg['estimator'].fit(X_train, y_train)
    trained[key] = cfg['estimator']

    # Testové metriky
    y_pred  = cfg['estimator'].predict(X_test)
    y_proba = cfg['estimator'].predict_proba(X_test)[:, 1]
    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec  = recall_score(y_test, y_pred)
    f1   = f1_score(y_test, y_pred)
    auc_ = roc_auc_score(y_test, y_proba)
    cm   = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()
    fpr_ = fp / (fp + tn)

    print(f'  Test -> acc={acc:.4f}  prec={prec:.4f}  rec={rec:.4f}'
          f'  f1={f1:.4f}  auc={auc_:.4f}  fpr={fpr_:.4f}')
    print(f'  Confusion matrix: TN={tn} FP={fp} FN={fn} TP={tp}')

    # Uloženie
    joblib.dump(cfg['estimator'], os.path.join(MODELS_D, f'{key}_model.pkl'))
    with open(os.path.join(MODELS_D, f'{key}_meta.json'), 'w') as fh:
        json.dump({
            'key':           key,
            'name':          cfg['name'],
            'features':      feat_cols,
            'n_features':    len(feat_cols),
            'train_samples': len(X_train),
            'test_samples':  len(X_test),
            'cv_folds':      CV_FOLDS,
            'cv_metrics':    cv_summary,
            'test_metrics': {
                'accuracy':  round(acc,  4),
                'precision': round(prec, 4),
                'recall':    round(rec,  4),
                'f1':        round(f1,   4),
                'roc_auc':   round(auc_, 4),
                'fpr':       round(fpr_, 4),
            },
        }, fh, indent=2)
    print(f'  Ulozeny: {key}_model.pkl + {key}_meta.json')

print('\nVsetky modely natrenované.')

# ── Vizualizácie ──────────────────────────────────────────────
print('\nGenerujem vizualizácie...')

plt.rcParams.update({
    'figure.facecolor': 'white',
    'axes.facecolor':   '#f8f9fa',
    'axes.grid':        True,
    'grid.color':       '#dee2e6',
    'grid.linewidth':   0.8,
    'axes.spines.top':   False,
    'axes.spines.right': False,
    'font.size':        11,
})

# Predikcie na testovacej množine
preds = {}
for key, est in trained.items():
    preds[key] = {
        'y_pred':  est.predict(X_test),
        'y_proba': est.predict_proba(X_test)[:, 1],
    }

# ── ROC Curve (všetky modely) ─────────────────────────────────
fig, ax = plt.subplots(figsize=(8, 6))
ax.plot([0, 1], [0, 1], 'k--', lw=1, alpha=0.5, label='Náhodný klasifikátor (AUC = 0.50)')
for key, cfg in MODELS.items():
    fpr_v, tpr_v, _ = roc_curve(y_test, preds[key]['y_proba'])
    auc_v = roc_auc_score(y_test, preds[key]['y_proba'])
    ax.plot(fpr_v, tpr_v, lw=2.2, color=cfg['color'],
            label=f'{cfg["name"]} (AUC = {auc_v:.4f})')
ax.set_xlabel('False Positive Rate (1 - Špecifickosť)', fontsize=12)
ax.set_ylabel('True Positive Rate (Senzitivita / Recall)', fontsize=12)
ax.set_title('ROC krivka — porovnanie modelov', fontsize=14, fontweight='bold')
ax.legend(loc='lower right', fontsize=10)
ax.set_xlim([0, 1])
ax.set_ylim([0, 1.02])
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_D, 'roc_curve.png'), dpi=150, bbox_inches='tight')
plt.close()
print('  roc_curve.png')

# ── Precision-Recall Curve (všetky modely) ────────────────────
fig, ax = plt.subplots(figsize=(8, 6))
baseline = float((y_test == 1).mean())
ax.axhline(baseline, color='k', ls='--', lw=1, alpha=0.5,
           label=f'Baseline (AP = {baseline:.2f})')
for key, cfg in MODELS.items():
    prec_v, rec_v, _ = precision_recall_curve(y_test, preds[key]['y_proba'])
    ap = average_precision_score(y_test, preds[key]['y_proba'])
    ax.plot(rec_v, prec_v, lw=2.2, color=cfg['color'],
            label=f'{cfg["name"]} (AP = {ap:.4f})')
ax.set_xlabel('Recall', fontsize=12)
ax.set_ylabel('Precision', fontsize=12)
ax.set_title('Precision-Recall krivka — porovnanie modelov', fontsize=14, fontweight='bold')
ax.legend(loc='lower left', fontsize=10)
ax.set_xlim([0, 1])
ax.set_ylim([0, 1.02])
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_D, 'pr_curve.png'), dpi=150, bbox_inches='tight')
plt.close()
print('  pr_curve.png')

# ── Feature Importance (každý model zvlášť) ───────────────────
for key, cfg in MODELS.items():
    est = trained[key]

    if key == 'lr':
        imp    = np.abs(est.named_steps['clf'].coef_[0])
        xlabel = 'Absolútna hodnota koeficientu'
    else:
        imp    = est.feature_importances_
        xlabel = 'Feature importance (Gini)'

    idxs   = np.argsort(imp)[-TOP_N_FI:]
    labels = [feat_cols[i] for i in idxs]
    vals   = imp[idxs]

    fig, ax = plt.subplots(figsize=(9, 7))
    bars = ax.barh(labels, vals, color=cfg['color'], alpha=0.85, edgecolor='white', linewidth=0.5)
    ax.set_xlabel(xlabel, fontsize=12)
    ax.set_title(f'{cfg["name"]} — Top {TOP_N_FI} príznakov', fontsize=14, fontweight='bold')
    ax.tick_params(axis='y', labelsize=10)
    for bar, val in zip(bars, vals):
        ax.text(val + max(vals) * 0.01, bar.get_y() + bar.get_height() / 2,
                f'{val:.4f}', va='center', ha='left', fontsize=8, color='#333')
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_D, f'fi_{key}.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f'  fi_{key}.png')

print(f'\nHotovo.')
print(f'Modely : {MODELS_D}')
print(f'Grafy  : {PLOTS_D}')
