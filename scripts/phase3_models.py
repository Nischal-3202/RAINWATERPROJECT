"""
===============================================================
PHASE 3: MODEL TRAINING & COMPARISON
Rainfall Prediction - Bali, Indonesia
Course: Water Conservation & Rainwater Harvesting (BCV605A)
===============================================================
Run AFTER phase2_features.py

Changes from v1:
  • Reads final feature set from Phase 2 (pca_data.pkl) — no hardcoding
  • Uses actual XGBoost library (not sklearn GradientBoosting mislabeled)
  • Adds Ridge & Lasso baselines for comparison
  • Adds RandomizedSearchCV tuning for top models
  • Guaranteed non-negative predictions everywhere
  • Cross-validation on best model
  • Better overfitting analysis
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import (RandomForestRegressor, GradientBoostingRegressor,
                               StackingRegressor, AdaBoostRegressor, ExtraTreesRegressor)
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
from sklearn.linear_model import Ridge, Lasso, ElasticNet, RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.model_selection import RandomizedSearchCV, cross_val_score
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostRegressor
import pickle
import time
import warnings
import os
warnings.filterwarnings('ignore')

plt.rcParams['figure.dpi'] = 150
plt.rcParams['font.size'] = 9
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), '..', 'outputs')
DATA_DIR = os.path.join(os.path.dirname(__file__), '..', 'data')
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ══════════════════════════════════════════════════════════════
# STEP 1: LOAD DATA & FEATURES FROM PHASE 2
# ══════════════════════════════════════════════════════════════
print("=" * 70)
print("PHASE 3: MODEL TRAINING & COMPARISON")
print("=" * 70)

df = pd.read_csv(os.path.join(DATA_DIR, 'bali_cleaned.csv'), parse_dates=['DATE'])
print(f"\n📊 Loaded cleaned dataset: {df.shape[0]} rows × {df.shape[1]} columns")

# Load feature selection from Phase 2
with open(os.path.join(DATA_DIR, 'pca_data.pkl'), 'rb') as f:
    phase2_data = pickle.load(f)

ALL_FEATURES = phase2_data['final_features']
WEATHER_FEATURES = phase2_data['weather_features_final']
TARGET = 'PRECTOTCORR'

print(f"\n📋 Features from Phase 2 ({len(ALL_FEATURES)}):")
print(f"   Weather: {WEATHER_FEATURES}")
print(f"   Time:    {phase2_data['time_features']}")
print(f"   Dropped: {phase2_data['dropped_features']}")


# ══════════════════════════════════════════════════════════════
# STEP 2: YEAR-WISE TRAIN/TEST SPLIT
# ══════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("YEAR-WISE DATA SPLITTING")
print("=" * 70)
print("\nAs per project requirements:")
print("  • Training & Testing: 1995–2020 (split 80:20 by YEAR)")
print("  • Unseen prediction:  2021–2025 (never used in training)")

df_model = df[df['YEAR'].between(1995, 2020)].copy()
df_unseen = df[df['YEAR'].between(2021, 2025)].copy()

years = df_model['YEAR'].unique()
np.random.seed(42)
np.random.shuffle(years)

split_idx = int(len(years) * 0.8)
train_years = sorted(years[:split_idx])
test_years = sorted(years[split_idx:])

print(f"\n📅 Total years (1995–2020): {len(years)}")
print(f"📅 Training years ({len(train_years)}): {train_years}")
print(f"📅 Testing years ({len(test_years)}):  {test_years}")

df_train = df_model[df_model['YEAR'].isin(train_years)]
df_test = df_model[df_model['YEAR'].isin(test_years)]

X_train = df_train[ALL_FEATURES]
y_train = df_train[TARGET]
X_test = df_test[ALL_FEATURES]
y_test = df_test[TARGET]

print(f"\n📊 Training set: {X_train.shape[0]} rows ({len(train_years)} years)")
print(f"📊 Testing set:  {X_test.shape[0]} rows ({len(test_years)} years)")
print(f"📊 Unseen set:   {df_unseen.shape[0]} rows (2021–2025)")

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# ══════════════════════════════════════════════════════════════
# HELPER: Non-negative prediction wrapper
# ══════════════════════════════════════════════════════════════
def predict_nn(model, X):
    """Predict and clip to non-negative. Rainfall can never be negative."""
    return np.clip(model.predict(X), 0, None)


def evaluate(y_true, y_pred):
    """Compute all metrics."""
    return {
        'R²': r2_score(y_true, y_pred),
        'RMSE': np.sqrt(mean_squared_error(y_true, y_pred)),
        'MAE': mean_absolute_error(y_true, y_pred),
        'MSE': mean_squared_error(y_true, y_pred),
    }


# ══════════════════════════════════════════════════════════════
# STEP 3: DEFINE AND TRAIN MODELS
# ══════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("TRAINING ML MODELS")
print("=" * 70)

models = {
    # ── Baselines ──
    'Ridge Regression': {
        'model': Ridge(alpha=1.0),
        'use_scaled': True,
    },
    'Lasso Regression': {
        'model': Lasso(alpha=0.1, max_iter=5000),
        'use_scaled': True,
    },
    'ElasticNet': {
        'model': ElasticNet(alpha=0.1, l1_ratio=0.5, max_iter=5000),
        'use_scaled': True,
    },
    # ── Core models ──
    'Decision Tree': {
        'model': DecisionTreeRegressor(
            max_depth=12, min_samples_split=10,
            min_samples_leaf=5, random_state=42
        ),
        'use_scaled': False,
    },
    'Random Forest': {
        'model': RandomForestRegressor(
            n_estimators=300, max_depth=15,
            min_samples_split=5, min_samples_leaf=3,
            random_state=42, n_jobs=-1
        ),
        'use_scaled': False,
    },
    'KNN': {
        'model': KNeighborsRegressor(
            n_neighbors=10, weights='distance',
            metric='euclidean', n_jobs=-1
        ),
        'use_scaled': True,
    },
    'SVR': {
        'model': SVR(
            kernel='rbf', C=10, epsilon=0.5, gamma='scale'
        ),
        'use_scaled': True,
    },
    'XGBoost': {
        'model': xgb.XGBRegressor(
            n_estimators=300, max_depth=6, learning_rate=0.1,
            subsample=0.8, colsample_bytree=0.8,
            min_child_weight=5, reg_alpha=0.1, reg_lambda=1.0,
            random_state=42, n_jobs=-1, verbosity=0
        ),
        'use_scaled': False,
    },
    'LightGBM': {
        'model': lgb.LGBMRegressor(
            n_estimators=500, max_depth=8, learning_rate=0.05,
            num_leaves=63, subsample=0.8, colsample_bytree=0.8,
            min_child_samples=10, reg_alpha=0.1, reg_lambda=0.1,
            random_state=42, verbose=-1, n_jobs=-1
        ),
        'use_scaled': False,
    },
    'Neural Network (MLP)': {
        'model': MLPRegressor(
            hidden_layer_sizes=(256, 128, 64), activation='relu',
            solver='adam', max_iter=800, learning_rate='adaptive',
            learning_rate_init=0.001, early_stopping=True,
            validation_fraction=0.1, n_iter_no_change=20,
            random_state=42
        ),
        'use_scaled': True,
    },
    # ── Advanced models ──
    'Deep MLP (4-layer)': {
        'model': MLPRegressor(
            hidden_layer_sizes=(512, 256, 128, 64), activation='relu',
            solver='adam', max_iter=1500, learning_rate='adaptive',
            learning_rate_init=0.0005, early_stopping=True,
            validation_fraction=0.1, n_iter_no_change=30,
            batch_size=128, random_state=42
        ),
        'use_scaled': True,
    },
    'CatBoost': {
        'model': CatBoostRegressor(
            iterations=500, depth=8, learning_rate=0.05,
            l2_leaf_reg=3, subsample=0.8,
            random_seed=42, verbose=0
        ),
        'use_scaled': False,
    },
    'AdaBoost': {
        'model': AdaBoostRegressor(
            n_estimators=200, learning_rate=0.1,
            loss='linear', random_state=42
        ),
        'use_scaled': False,
    },
    'Extra Trees': {
        'model': ExtraTreesRegressor(
            n_estimators=300, max_depth=15,
            min_samples_split=5, min_samples_leaf=3,
            random_state=42, n_jobs=-1
        ),
        'use_scaled': False,
    },
}

results = {}
trained_models = {}

for name, config in models.items():
    print(f"\n🔧 Training {name}...", end=" ", flush=True)
    start = time.time()

    model = config['model']
    X_tr = X_train_scaled if config['use_scaled'] else X_train.values
    X_te = X_test_scaled if config['use_scaled'] else X_test.values

    model.fit(X_tr, y_train)
    elapsed = time.time() - start

    y_train_pred = predict_nn(model, X_tr)
    y_test_pred = predict_nn(model, X_te)

    train_metrics = evaluate(y_train, y_train_pred)
    test_metrics = evaluate(y_test, y_test_pred)

    results[name] = {
        'R² (Train)': train_metrics['R²'],
        'R² (Test)': test_metrics['R²'],
        'RMSE (Train)': train_metrics['RMSE'],
        'RMSE (Test)': test_metrics['RMSE'],
        'MAE (Train)': train_metrics['MAE'],
        'MAE (Test)': test_metrics['MAE'],
        'MSE (Train)': train_metrics['MSE'],
        'MSE (Test)': test_metrics['MSE'],
        'Time (s)': elapsed,
    }
    trained_models[name] = {
        'model': model,
        'use_scaled': config['use_scaled'],
        'y_test_pred': y_test_pred,
        'y_train_pred': y_train_pred,
    }

    # Verify no negative predictions
    assert y_train_pred.min() >= 0, f"{name}: Negative training predictions!"
    assert y_test_pred.min() >= 0, f"{name}: Negative test predictions!"

    print(f"Done! ({elapsed:.1f}s)  R²={test_metrics['R²']:.4f}  RMSE={test_metrics['RMSE']:.2f}")


# ══════════════════════════════════════════════════════════════
# STEP 3b: STACKED ENSEMBLE
# ══════════════════════════════════════════════════════════════
print(f"\n🔧 Training Stacked Ensemble...", end=" ", flush=True)
print("\n   (Combines RF + XGBoost + LightGBM + MLP with Ridge meta-learner)")
start = time.time()

stacking_model = StackingRegressor(
    estimators=[
        ('rf', RandomForestRegressor(
            n_estimators=300, max_depth=15, min_samples_split=5,
            min_samples_leaf=3, random_state=42, n_jobs=-1
        )),
        ('xgb', xgb.XGBRegressor(
            n_estimators=300, max_depth=6, learning_rate=0.1,
            subsample=0.8, colsample_bytree=0.8,
            min_child_weight=5, random_state=42, n_jobs=-1, verbosity=0
        )),
        ('lgbm', lgb.LGBMRegressor(
            n_estimators=500, max_depth=8, learning_rate=0.05,
            num_leaves=63, subsample=0.8, colsample_bytree=0.8,
            min_child_samples=10, random_state=42, verbose=-1, n_jobs=-1
        )),
        ('mlp', MLPRegressor(
            hidden_layer_sizes=(256, 128, 64), activation='relu',
            solver='adam', max_iter=800, learning_rate='adaptive',
            early_stopping=True, validation_fraction=0.1, random_state=42
        )),
        ('catboost', CatBoostRegressor(
            iterations=500, depth=8, learning_rate=0.05,
            l2_leaf_reg=3, random_seed=42, verbose=0
        )),
    ],
    final_estimator=RidgeCV(alphas=[0.01, 0.1, 1.0, 10.0]),
    cv=5,
    passthrough=True,
    n_jobs=-1,
)

stacking_model.fit(X_train_scaled, y_train)
elapsed = time.time() - start

y_train_pred_stack = predict_nn(stacking_model, X_train_scaled)
y_test_pred_stack = predict_nn(stacking_model, X_test_scaled)

train_metrics = evaluate(y_train, y_train_pred_stack)
test_metrics = evaluate(y_test, y_test_pred_stack)

results['Stacked Ensemble'] = {
    'R² (Train)': train_metrics['R²'],
    'R² (Test)': test_metrics['R²'],
    'RMSE (Train)': train_metrics['RMSE'],
    'RMSE (Test)': test_metrics['RMSE'],
    'MAE (Train)': train_metrics['MAE'],
    'MAE (Test)': test_metrics['MAE'],
    'MSE (Train)': train_metrics['MSE'],
    'MSE (Test)': test_metrics['MSE'],
    'Time (s)': elapsed,
}
trained_models['Stacked Ensemble'] = {
    'model': stacking_model,
    'use_scaled': True,
    'y_test_pred': y_test_pred_stack,
    'y_train_pred': y_train_pred_stack,
}

print(f"   Done! ({elapsed:.1f}s)  R²={test_metrics['R²']:.4f}  RMSE={test_metrics['RMSE']:.2f}")


# ══════════════════════════════════════════════════════════════
# STEP 4: MODEL COMPARISON TABLE
# ══════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("MODEL COMPARISON TABLE")
print("=" * 70)

results_df = pd.DataFrame(results).T
print("\n" + results_df.round(4).to_string())

best_model_name = results_df['R² (Test)'].idxmax()
best_r2 = results_df.loc[best_model_name, 'R² (Test)']
best_rmse = results_df.loc[best_model_name, 'RMSE (Test)']

print(f"\n🏆 BEST MODEL: {best_model_name}")
print(f"   R² (Test): {best_r2:.4f}")
print(f"   RMSE (Test): {best_rmse:.4f}")


# ══════════════════════════════════════════════════════════════
# STEP 4b: OVERFITTING CHECK
# ══════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("OVERFITTING CHECK (Train R² vs Test R²)")
print("=" * 70)
for name in results:
    r2_tr = results[name]['R² (Train)']
    r2_te = results[name]['R² (Test)']
    gap = r2_tr - r2_te
    status = "⚠️  OVERFITTING" if gap > 0.15 else "✅ Good"
    print(f"  {name:<25} | Train: {r2_tr:.4f}  Test: {r2_te:.4f}  Gap: {gap:.4f}  {status}")


# ══════════════════════════════════════════════════════════════
# STEP 5: HYPERPARAMETER TUNING ON BEST MODEL
# ══════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("HYPERPARAMETER TUNING (RandomizedSearchCV)")
print("=" * 70)

# Tune top 4 tree-based models
tuning_configs = {
    'Random Forest': {
        'model_class': RandomForestRegressor,
        'param_dist': {
            'n_estimators': [200, 300, 500, 700],
            'max_depth': [10, 12, 15, 18, 20],
            'min_samples_split': [3, 5, 8, 10],
            'min_samples_leaf': [2, 3, 5, 7],
            'max_features': ['sqrt', 0.5, 0.7, None],
        },
        'use_scaled': False,
        'fixed_params': {'random_state': 42, 'n_jobs': -1},
    },
    'XGBoost': {
        'model_class': xgb.XGBRegressor,
        'param_dist': {
            'n_estimators': [200, 300, 500, 700],
            'max_depth': [4, 5, 6, 8, 10],
            'learning_rate': [0.01, 0.05, 0.1, 0.15],
            'subsample': [0.7, 0.8, 0.9],
            'colsample_bytree': [0.6, 0.7, 0.8, 0.9],
            'min_child_weight': [3, 5, 7, 10],
            'reg_alpha': [0, 0.1, 0.5],
            'reg_lambda': [0.5, 1.0, 2.0],
        },
        'use_scaled': False,
        'fixed_params': {'random_state': 42, 'n_jobs': -1, 'verbosity': 0},
    },
    'LightGBM': {
        'model_class': lgb.LGBMRegressor,
        'param_dist': {
            'n_estimators': [300, 500, 700, 1000],
            'max_depth': [6, 8, 10, 12, -1],
            'learning_rate': [0.01, 0.03, 0.05, 0.1],
            'num_leaves': [31, 50, 63, 80, 100],
            'subsample': [0.7, 0.8, 0.9],
            'colsample_bytree': [0.6, 0.7, 0.8, 0.9],
            'min_child_samples': [5, 10, 15, 20],
            'reg_alpha': [0, 0.1, 0.5],
            'reg_lambda': [0, 0.1, 0.5, 1.0],
        },
        'use_scaled': False,
        'fixed_params': {'random_state': 42, 'verbose': -1, 'n_jobs': -1},
    },
    'CatBoost': {
        'model_class': CatBoostRegressor,
        'param_dist': {
            'iterations': [300, 500, 700, 1000],
            'depth': [4, 6, 8, 10],
            'learning_rate': [0.01, 0.03, 0.05, 0.1],
            'l2_leaf_reg': [1, 3, 5, 7, 10],
            'subsample': [0.7, 0.8, 0.9, 1.0],
            'random_strength': [0.5, 1.0, 2.0],
        },
        'use_scaled': False,
        'fixed_params': {'random_seed': 42, 'verbose': 0},
    },
}

tuned_results = {}

for name, config in tuning_configs.items():
    print(f"\n🔍 Tuning {name}...", end=" ", flush=True)
    start = time.time()

    X_tr = X_train_scaled if config['use_scaled'] else X_train.values
    X_te = X_test_scaled if config['use_scaled'] else X_test.values

    base_model = config['model_class'](**config['fixed_params'])

    search = RandomizedSearchCV(
        base_model,
        param_distributions=config['param_dist'],
        n_iter=50,
        cv=5,
        scoring='r2',
        random_state=42,
        n_jobs=-1,
        verbose=0,
    )
    search.fit(X_tr, y_train)
    elapsed = time.time() - start

    best_model = search.best_estimator_
    y_train_pred = predict_nn(best_model, X_tr)
    y_test_pred = predict_nn(best_model, X_te)

    train_m = evaluate(y_train, y_train_pred)
    test_m = evaluate(y_test, y_test_pred)

    tuned_name = f"{name} (Tuned)"
    results[tuned_name] = {
        'R² (Train)': train_m['R²'],
        'R² (Test)': test_m['R²'],
        'RMSE (Train)': train_m['RMSE'],
        'RMSE (Test)': test_m['RMSE'],
        'MAE (Train)': train_m['MAE'],
        'MAE (Test)': test_m['MAE'],
        'MSE (Train)': train_m['MSE'],
        'MSE (Test)': test_m['MSE'],
        'Time (s)': elapsed,
    }
    trained_models[tuned_name] = {
        'model': best_model,
        'use_scaled': config['use_scaled'],
        'y_test_pred': y_test_pred,
        'y_train_pred': y_train_pred,
    }
    tuned_results[tuned_name] = {
        'best_params': search.best_params_,
        'cv_score': search.best_score_,
    }

    print(f"Done! ({elapsed:.1f}s)")
    print(f"   CV R²: {search.best_score_:.4f}  Test R²: {test_m['R²']:.4f}  RMSE: {test_m['RMSE']:.2f}")
    print(f"   Best params: {search.best_params_}")


# ══════════════════════════════════════════════════════════════
# STEP 6: SELECT BEST MODEL (including tuned)
# ══════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("FINAL MODEL COMPARISON (Base + Tuned)")
print("=" * 70)

results_df = pd.DataFrame(results).T
results_df = results_df.sort_values('R² (Test)', ascending=False)
print("\n" + results_df[['R² (Train)', 'R² (Test)', 'RMSE (Test)', 'MAE (Test)']].round(4).to_string())

best_model_name = results_df['R² (Test)'].idxmax()
best_r2 = results_df.loc[best_model_name, 'R² (Test)']
best_rmse = results_df.loc[best_model_name, 'RMSE (Test)']

print(f"\n🏆 BEST MODEL: {best_model_name}")
print(f"   R² (Test): {best_r2:.4f}")
print(f"   RMSE (Test): {best_rmse:.4f}")

# Overfitting check on best
r2_gap = results[best_model_name]['R² (Train)'] - results[best_model_name]['R² (Test)']
print(f"   Train-Test R² gap: {r2_gap:.4f} {'⚠️  OVERFITTING' if r2_gap > 0.15 else '✅ Good'}")


# ══════════════════════════════════════════════════════════════
# STEP 7: CROSS-VALIDATION ON BEST MODEL
# ══════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print(f"CROSS-VALIDATION — {best_model_name}")
print("=" * 70)

best_model_obj = trained_models[best_model_name]['model']
best_use_scaled = trained_models[best_model_name]['use_scaled']
X_cv = X_train_scaled if best_use_scaled else X_train.values

print("\n5-Fold Cross-Validation on training data...")
cv_scores = cross_val_score(best_model_obj, X_cv, y_train, cv=5, scoring='r2', n_jobs=-1)
print(f"  CV R² scores: {cv_scores.round(4)}")
print(f"  Mean CV R²:   {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
print(f"  Test R²:      {best_r2:.4f}")
print(f"  CV-Test gap:  {abs(cv_scores.mean() - best_r2):.4f}")

if abs(cv_scores.mean() - best_r2) < 0.05:
    print("  ✅ Model generalizes well (CV and test scores are close)")
else:
    print("  ⚠️  Some variance between CV and test — consider more regularization")


# ══════════════════════════════════════════════════════════════
# STEP 8: GENERATE COMPARISON PLOTS
# ══════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("GENERATING MODEL COMPARISON PLOTS...")
print("=" * 70)

model_names = list(results.keys())
n_models = len(model_names)
colors_models = ['#1565C0', '#2E7D32', '#E65100', '#6A1B9A', '#C62828',
                  '#00838F', '#F9A825', '#AD1457', '#4527A0', '#00695C',
                  '#D84315', '#1B5E20', '#283593']

# ── PLOT 1: Main comparison dashboard ──
# Show only base models + best tuned for cleaner visualization
display_models = [m for m in model_names if '(Tuned)' not in m] + [best_model_name]
display_models = list(dict.fromkeys(display_models))  # deduplicate
n_display = len(display_models)

fig = plt.figure(figsize=(20, 18))
fig.suptitle(
    'PHASE 3: Model Comparison — Bali Rainfall Prediction\n'
    f'Best Model: {best_model_name} (R² = {best_r2:.4f})',
    fontsize=14, fontweight='bold', y=0.98
)

n_pred_plots = n_display
n_rows_pred = (n_pred_plots + 3) // 4
gs = gridspec.GridSpec(1 + n_rows_pred, 4, hspace=0.45, wspace=0.35)

x = np.arange(n_display)
width = 0.35

# R² comparison
ax1 = fig.add_subplot(gs[0, 0:2])
r2_trains = [results[m]['R² (Train)'] for m in display_models]
r2_tests = [results[m]['R² (Test)'] for m in display_models]
ax1.bar(x - width/2, r2_trains, width, label='Train', color='#90CAF9', edgecolor='white')
ax1.bar(x + width/2, r2_tests, width, label='Test', color='#1565C0', edgecolor='white')
ax1.set_xticks(x)
short_names = [n.replace('Neural Network (MLP)', 'MLP')
                .replace('Stacked Ensemble', 'Ensemble')
                .replace(' (Tuned)', '\n(Tuned)')
                .replace('Ridge Regression', 'Ridge')
                .replace('Lasso Regression', 'Lasso')
               for n in display_models]
ax1.set_xticklabels(short_names, fontsize=7, rotation=20)
ax1.set_ylabel('R² Score')
ax1.set_title('R² Score: Train vs Test')
ax1.legend(fontsize=8)
ax1.set_ylim(0, 1.05)

# RMSE comparison
ax2 = fig.add_subplot(gs[0, 2:4])
rmse_trains = [results[m]['RMSE (Train)'] for m in display_models]
rmse_tests = [results[m]['RMSE (Test)'] for m in display_models]
ax2.bar(x - width/2, rmse_trains, width, label='Train', color='#A5D6A7', edgecolor='white')
ax2.bar(x + width/2, rmse_tests, width, label='Test', color='#2E7D32', edgecolor='white')
ax2.set_xticks(x)
ax2.set_xticklabels(short_names, fontsize=7, rotation=20)
ax2.set_ylabel('RMSE (mm)')
ax2.set_title('RMSE: Train vs Test (lower = better)')
ax2.legend(fontsize=8)

# Predicted vs Actual scatter for each model
for idx, name in enumerate(display_models):
    row = 1 + idx // 4
    col = idx % 4
    ax = fig.add_subplot(gs[row, col])

    y_pred = trained_models[name]['y_test_pred']
    max_val = max(y_test.max(), y_pred.max())
    ax.scatter(y_test, y_pred, s=2, alpha=0.3, color=colors_models[idx % len(colors_models)])
    ax.plot([0, max_val], [0, max_val], 'r--', linewidth=1, alpha=0.7, label='Perfect')

    r2 = results[name]['R² (Test)']
    rmse = results[name]['RMSE (Test)']
    ax.text(0.05, 0.95, f'R² = {r2:.4f}\nRMSE = {rmse:.2f}',
            transform=ax.transAxes, fontsize=8, va='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

    ax.set_xlabel('Actual (mm)', fontsize=7)
    ax.set_ylabel('Predicted (mm)', fontsize=7)
    sn = name.replace('Neural Network (MLP)', 'MLP').replace('Stacked Ensemble', 'Ensemble')
    marker = " 🏆" if name == best_model_name else ""
    ax.set_title(f'{sn}{marker}', fontsize=9, fontweight='bold')
    ax.legend(fontsize=6, loc='lower right')
    ax.set_xlim(-2, 45)
    ax.set_ylim(-2, 45)

plot1_path = os.path.join(OUTPUT_DIR, 'phase3_model_comparison.png')
plt.savefig(plot1_path, bbox_inches='tight', facecolor='white')
plt.close()
print(f"  ✅ Saved: {plot1_path}")


# ── PLOT 2: Best model deep dive ──
fig2, axes = plt.subplots(2, 3, figsize=(18, 11))
fig2.suptitle(f'Best Model Deep Dive: {best_model_name}', fontsize=14, fontweight='bold')

best_pred_test = trained_models[best_model_name]['y_test_pred']
residuals = y_test.values - best_pred_test

ax = axes[0, 0]
ax.scatter(y_test, best_pred_test, s=3, alpha=0.3, color='#1565C0')
max_val = max(y_test.max(), best_pred_test.max())
ax.plot([0, max_val], [0, max_val], 'r--', linewidth=1.5)
ax.set_xlabel('Actual Rainfall (mm)')
ax.set_ylabel('Predicted Rainfall (mm)')
ax.set_title('Predicted vs Actual (Test Set)')

ax = axes[0, 1]
ax.hist(residuals, bins=80, color='#2E7D32', edgecolor='white', alpha=0.8, density=True)
ax.axvline(0, color='red', linestyle='--', linewidth=1.5)
ax.set_xlabel('Residual (Actual - Predicted) mm')
ax.set_ylabel('Density')
ax.set_title(f'Residual Distribution (Mean: {residuals.mean():.2f})')

ax = axes[0, 2]
ax.scatter(best_pred_test, residuals, s=2, alpha=0.3, color='#E65100')
ax.axhline(0, color='red', linestyle='--')
ax.set_xlabel('Predicted Rainfall (mm)')
ax.set_ylabel('Residual (mm)')
ax.set_title('Residuals vs Predicted')

ax = axes[1, 0]
first_test_year = test_years[0]
mask = df_test['YEAR'] == first_test_year
ax.plot(df_test[mask]['DOY'], y_test[mask], 'b-', alpha=0.7, linewidth=0.8, label='Actual')
ax.plot(df_test[mask]['DOY'], best_pred_test[mask.values], 'r-', alpha=0.7, linewidth=0.8, label='Predicted')
ax.set_xlabel('Day of Year')
ax.set_ylabel('Rainfall (mm)')
ax.set_title(f'Actual vs Predicted — Year {first_test_year}')
ax.legend(fontsize=8)

ax = axes[1, 1]
test_df_with_pred = df_test.copy()
test_df_with_pred['Predicted'] = best_pred_test
monthly_actual = test_df_with_pred.groupby('MONTH')[TARGET].mean()
monthly_pred = test_df_with_pred.groupby('MONTH')['Predicted'].mean()
x_months = range(1, 13)
ax.bar(np.array(list(x_months)) - 0.2, monthly_actual.values, 0.4, label='Actual', color='#1565C0', alpha=0.8)
ax.bar(np.array(list(x_months)) + 0.2, monthly_pred.values, 0.4, label='Predicted', color='#E53935', alpha=0.8)
ax.set_xticks(list(x_months))
ax.set_xticklabels(['J','F','M','A','M','J','J','A','S','O','N','D'])
ax.set_xlabel('Month')
ax.set_ylabel('Avg Rainfall (mm/day)')
ax.set_title('Monthly Avg: Actual vs Predicted')
ax.legend(fontsize=8)

ax = axes[1, 2]
cum_actual = np.cumsum(y_test[mask].values)
cum_pred = np.cumsum(best_pred_test[mask.values])
ax.plot(df_test[mask]['DOY'], cum_actual, 'b-', linewidth=1.5, label='Actual Cumulative')
ax.plot(df_test[mask]['DOY'], cum_pred, 'r--', linewidth=1.5, label='Predicted Cumulative')
ax.set_xlabel('Day of Year')
ax.set_ylabel('Cumulative Rainfall (mm)')
ax.set_title(f'Cumulative Rainfall — Year {first_test_year}')
ax.legend(fontsize=8)

plt.tight_layout()
plot2_path = os.path.join(OUTPUT_DIR, 'phase3_best_model_analysis.png')
plt.savefig(plot2_path, bbox_inches='tight', facecolor='white')
plt.close()
print(f"  ✅ Saved: {plot2_path}")


# ── PLOT 3: Heatmap table ──
fig3, ax = plt.subplots(figsize=(16, 8))
# Show all models including tuned
table_data = results_df[['R² (Train)', 'R² (Test)', 'RMSE (Train)', 'RMSE (Test)',
                          'MAE (Train)', 'MAE (Test)', 'MSE (Train)', 'MSE (Test)']].round(4)
sns.heatmap(table_data, annot=True, fmt='.4f', cmap='RdYlGn', ax=ax,
            linewidths=1, cbar_kws={"shrink": 0.8})
ax.set_title('Model Performance Comparison Table (as required by template)', fontsize=12, fontweight='bold')
ax.tick_params(axis='y', rotation=0)

plot3_path = os.path.join(OUTPUT_DIR, 'phase3_comparison_table.png')
plt.savefig(plot3_path, bbox_inches='tight', facecolor='white')
plt.close()
print(f"  ✅ Saved: {plot3_path}")


# ══════════════════════════════════════════════════════════════
# STEP 9: SAVE BEST MODEL & RESULTS
# ══════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("SAVING MODELS & RESULTS")
print("=" * 70)

best_model_data = {
    'model': trained_models[best_model_name]['model'],
    'scaler': scaler,
    'use_scaled': trained_models[best_model_name]['use_scaled'],
    'feature_names': ALL_FEATURES,
    'model_name': best_model_name,
    'metrics': results[best_model_name],
    'train_years': train_years,
    'test_years': test_years,
}
pickle_path = os.path.join(DATA_DIR, 'best_model.pkl')
with open(pickle_path, 'wb') as f:
    pickle.dump(best_model_data, f)
print(f"  ✅ Best model pickle saved: {pickle_path}")

all_models_data = {
    'models': {name: data['model'] for name, data in trained_models.items()},
    'configs': {name: {'use_scaled': data['use_scaled']} for name, data in trained_models.items()},
    'scaler': scaler,
    'feature_names': ALL_FEATURES,
    'results': results,
}
with open(os.path.join(DATA_DIR, 'all_models.pkl'), 'wb') as f:
    pickle.dump(all_models_data, f)
print(f"  ✅ All models saved: all_models.pkl")

results_df.to_csv(os.path.join(OUTPUT_DIR, 'model_comparison_results.csv'))
print(f"  ✅ Results CSV saved: model_comparison_results.csv")


# ══════════════════════════════════════════════════════════════
# FINAL SUMMARY
# ══════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("PHASE 3 SUMMARY")
print("=" * 70)

print(f"\n📊 Models trained: {n_models} base + 4 tuned + 1 ensemble = {len(results)} total")
print(f"📅 Train years ({len(train_years)}): {train_years}")
print(f"📅 Test years ({len(test_years)}):  {test_years}")
print(f"📋 Features used: {len(ALL_FEATURES)} (from Phase 2 selection)")

print(f"\n{'Model':<28} | {'R² (Test)':>10} | {'RMSE (Test)':>12} | {'MAE (Test)':>10}")
print("-" * 75)
for name in results_df.index:
    r2 = results[name]['R² (Test)']
    rmse = results[name]['RMSE (Test)']
    mae = results[name]['MAE (Test)']
    marker = " 🏆" if name == best_model_name else ""
    print(f"  {name:<26} | {r2:>10.4f} | {rmse:>12.4f} | {mae:>10.4f}{marker}")

print(f"\n🏆 BEST MODEL: {best_model_name}")
print(f"   R² Score (Test):  {results[best_model_name]['R² (Test)']:.4f}")
print(f"   RMSE (Test):      {results[best_model_name]['RMSE (Test)']:.4f} mm")
print(f"   MAE (Test):       {results[best_model_name]['MAE (Test)']:.4f} mm")
print(f"   CV R² (5-fold):   {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

if best_model_name in tuned_results:
    print(f"\n   Best hyperparameters:")
    for k, v in tuned_results[best_model_name]['best_params'].items():
        print(f"     {k}: {v}")

print(f"\n   Non-negative predictions: ✅ Guaranteed (all predictions clipped to ≥ 0)")

print("\n" + "=" * 70)
print("PHASE 3 COMPLETE — Run phase4_prediction.py next!")
print("=" * 70)