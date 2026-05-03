import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.model_selection import RandomizedSearchCV, cross_val_score
from sklearn.ensemble import StackingRegressor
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


print("=" * 70)
print("PHASE 3b: ENHANCED MODEL WITH LAG FEATURES")
print("=" * 70)

df = pd.read_csv(os.path.join(DATA_DIR, 'bali_cleaned.csv'), parse_dates=['DATE'])
df = df.sort_values('DATE').reset_index(drop=True)

print(f"\n📊 Loaded cleaned dataset: {df.shape[0]} rows × {df.shape[1]} columns")

with open(os.path.join(DATA_DIR, 'pca_data.pkl'), 'rb') as f:
    phase2_data = pickle.load(f)

BASE_FEATURES = phase2_data['final_features']
print(f"📋 Base features from Phase 2: {len(BASE_FEATURES)}")

print("\n" + "=" * 70)
print("ADDING LAG FEATURES")
print("=" * 70)
print("\nLag features use previous days' data to predict today's rainfall.")
print("This captures weather persistence — if it rained yesterday, it's")
print("more likely to rain today.\n")

TARGET = 'PRECTOTCORR'

df['RAIN_LAG1'] = df[TARGET].shift(1)
df['RAIN_LAG2'] = df[TARGET].shift(2)
df['RAIN_LAG3'] = df[TARGET].shift(3)


df['RAIN_ROLL3'] = df[TARGET].rolling(3).mean().shift(1)
df['RAIN_ROLL7'] = df[TARGET].rolling(7).mean().shift(1)


df['RH2M_LAG1'] = df['RH2M'].shift(1)
df['GWETTOP_LAG1'] = df['GWETTOP'].shift(1)

LAG_FEATURES = ['RAIN_LAG1', 'RAIN_LAG2', 'RAIN_LAG3',
                'RAIN_ROLL3', 'RAIN_ROLL7',
                'RH2M_LAG1', 'GWETTOP_LAG1']

ALL_FEATURES = BASE_FEATURES + LAG_FEATURES

rows_before = len(df)
df = df.dropna(subset=LAG_FEATURES).reset_index(drop=True)
rows_lost = rows_before - len(df)
print(f"  Lag features added: {LAG_FEATURES}")
print(f"  Rows lost to NaN:  {rows_lost} (first {rows_lost} days of 1995)")
print(f"  Remaining rows:    {len(df)}")

print(f"\n  Correlation with rainfall:")
for feat in LAG_FEATURES:
    r = df[feat].corr(df[TARGET])
    bar = "█" * int(abs(r) * 40)
    print(f"    {feat:<15}: r = {r:+.4f}  {bar}")

print(f"\n  TOTAL FEATURES: {len(ALL_FEATURES)} ({len(BASE_FEATURES)} base + {len(LAG_FEATURES)} lag)")


print("\n" + "=" * 70)
print("YEAR-WISE DATA SPLITTING (same as Phase 3)")
print("=" * 70)

df_model = df[df['YEAR'].between(1995, 2020)].copy()
df_unseen = df[df['YEAR'].between(2021, 2025)].copy()

years = df_model['YEAR'].unique()
np.random.seed(42)
np.random.shuffle(years)

split_idx = int(len(years) * 0.8)
train_years = sorted(years[:split_idx])
test_years = sorted(years[split_idx:])

print(f"📅 Training years ({len(train_years)}): {train_years}")
print(f"📅 Testing years ({len(test_years)}):  {test_years}")

df_train = df_model[df_model['YEAR'].isin(train_years)]
df_test = df_model[df_model['YEAR'].isin(test_years)]

X_train = df_train[ALL_FEATURES]
y_train = df_train[TARGET]
X_test = df_test[ALL_FEATURES]
y_test = df_test[TARGET]

print(f"\n📊 Training: {len(X_train)} rows  |  Testing: {len(X_test)} rows  |  Unseen: {len(df_unseen)} rows")

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


def predict_nn(model, X):
    return np.clip(model.predict(X), 0, None)

def evaluate(y_true, y_pred):
    return {
        'R²': r2_score(y_true, y_pred),
        'RMSE': np.sqrt(mean_squared_error(y_true, y_pred)),
        'MAE': mean_absolute_error(y_true, y_pred),
        'MSE': mean_squared_error(y_true, y_pred),
    }

print("\n" + "=" * 70)
print("TRAINING ALL MODELS WITH LAG FEATURES")
print("=" * 70)

from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import AdaBoostRegressor, ExtraTreesRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.linear_model import Ridge, Lasso, ElasticNet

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
            n_estimators=500, max_depth=12, min_samples_split=5,
            min_samples_leaf=3, max_features='sqrt',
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
            n_estimators=500, max_depth=5, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8,
            min_child_weight=5, reg_alpha=0.1, reg_lambda=1.0,
            random_state=42, n_jobs=-1, verbosity=0
        ),
        'use_scaled': False,
    },
    'LightGBM': {
        'model': lgb.LGBMRegressor(
            n_estimators=700, max_depth=10, learning_rate=0.03,
            num_leaves=50, subsample=0.8, colsample_bytree=0.8,
            min_child_samples=10, reg_alpha=0.1, reg_lambda=0.5,
            random_state=42, verbose=-1, n_jobs=-1
        ),
        'use_scaled': False,
    },
    'CatBoost': {
        'model': CatBoostRegressor(
            iterations=700, depth=8, learning_rate=0.03,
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
            n_estimators=500, max_depth=12,
            min_samples_split=5, min_samples_leaf=3,
            random_state=42, n_jobs=-1
        ),
        'use_scaled': False,
    },
    'Neural Network (MLP)': {
        'model': MLPRegressor(
            hidden_layer_sizes=(256, 128, 64), activation='relu',
            solver='adam', max_iter=1000, learning_rate='adaptive',
            learning_rate_init=0.001, early_stopping=True,
            validation_fraction=0.1, n_iter_no_change=25,
            random_state=42
        ),
        'use_scaled': True,
    },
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

    train_m = evaluate(y_train, y_train_pred)
    test_m = evaluate(y_test, y_test_pred)

    results[name] = {
        'R² (Train)': train_m['R²'], 'R² (Test)': test_m['R²'],
        'RMSE (Train)': train_m['RMSE'], 'RMSE (Test)': test_m['RMSE'],
        'MAE (Train)': train_m['MAE'], 'MAE (Test)': test_m['MAE'],
        'MSE (Train)': train_m['MSE'], 'MSE (Test)': test_m['MSE'],
        'Time (s)': elapsed,
    }
    trained_models[name] = {
        'model': model, 'use_scaled': config['use_scaled'],
        'y_test_pred': y_test_pred, 'y_train_pred': y_train_pred,
    }

    gap = train_m['R²'] - test_m['R²']
    status = "⚠️ OVERFIT" if gap > 0.15 else "✅"
    print(f"Done! ({elapsed:.1f}s)  R²={test_m['R²']:.4f}  RMSE={test_m['RMSE']:.2f}  Gap={gap:.3f} {status}")

print(f"\n🔧 Training Stacked Ensemble...", flush=True)
start = time.time()

stacking_model = StackingRegressor(
    estimators=[
        ('rf', RandomForestRegressor(
            n_estimators=500, max_depth=12, min_samples_split=5,
            min_samples_leaf=3, random_state=42, n_jobs=-1)),
        ('xgb', xgb.XGBRegressor(
            n_estimators=500, max_depth=5, learning_rate=0.05,
            subsample=0.8, random_state=42, n_jobs=-1, verbosity=0)),
        ('lgbm', lgb.LGBMRegressor(
            n_estimators=700, max_depth=10, learning_rate=0.03,
            num_leaves=50, random_state=42, verbose=-1, n_jobs=-1)),
        ('catboost', CatBoostRegressor(
            iterations=700, depth=8, learning_rate=0.03,
            random_seed=42, verbose=0)),
        ('mlp', MLPRegressor(
            hidden_layer_sizes=(256, 128, 64), activation='relu',
            solver='adam', max_iter=1000, learning_rate='adaptive',
            early_stopping=True, validation_fraction=0.1, random_state=42)),
    ],
    final_estimator=RidgeCV(alphas=[0.01, 0.1, 1.0, 10.0]),
    cv=5, passthrough=True, n_jobs=-1,
)

stacking_model.fit(X_train_scaled, y_train)
elapsed = time.time() - start

y_train_pred_stack = predict_nn(stacking_model, X_train_scaled)
y_test_pred_stack = predict_nn(stacking_model, X_test_scaled)

train_m = evaluate(y_train, y_train_pred_stack)
test_m = evaluate(y_test, y_test_pred_stack)

results['Stacked Ensemble'] = {
    'R² (Train)': train_m['R²'], 'R² (Test)': test_m['R²'],
    'RMSE (Train)': train_m['RMSE'], 'RMSE (Test)': test_m['RMSE'],
    'MAE (Train)': train_m['MAE'], 'MAE (Test)': test_m['MAE'],
    'MSE (Train)': train_m['MSE'], 'MSE (Test)': test_m['MSE'],
    'Time (s)': elapsed,
}
trained_models['Stacked Ensemble'] = {
    'model': stacking_model, 'use_scaled': True,
    'y_test_pred': y_test_pred_stack, 'y_train_pred': y_train_pred_stack,
}

gap = train_m['R²'] - test_m['R²']
print(f"   Done! ({elapsed:.1f}s)  R²={test_m['R²']:.4f}  RMSE={test_m['RMSE']:.2f}  Gap={gap:.3f}")


print("\n" + "=" * 70)
print("RESULTS: LAG-ENHANCED MODELS")
print("=" * 70)

results_df = pd.DataFrame(results).T.sort_values('R² (Test)', ascending=False)
print("\n" + results_df[['R² (Train)', 'R² (Test)', 'RMSE (Test)', 'MAE (Test)']].round(4).to_string())

best_name = results_df['R² (Test)'].idxmax()
best_r2 = results_df.loc[best_name, 'R² (Test)']
best_rmse = results_df.loc[best_name, 'RMSE (Test)']

print(f"\n🏆 BEST MODEL (with lag features): {best_name}")
print(f"   R² (Test):  {best_r2:.4f}")
print(f"   RMSE (Test): {best_rmse:.4f}")

# Load Phase 3 results for comparison
with open(os.path.join(DATA_DIR, 'best_model.pkl'), 'rb') as f:
    phase3_best = pickle.load(f)

old_r2 = phase3_best['metrics']['R² (Test)']
old_rmse = phase3_best['metrics']['RMSE (Test)']
old_name = phase3_best['model_name']

print(f"\n📊 IMPROVEMENT vs Phase 3:")
print(f"   Phase 3 best: {old_name} — R²={old_r2:.4f}, RMSE={old_rmse:.2f}")
print(f"   Phase 3b best: {best_name} — R²={best_r2:.4f}, RMSE={best_rmse:.2f}")
print(f"   R² improvement: {best_r2 - old_r2:+.4f} ({(best_r2 - old_r2)/old_r2*100:+.1f}%)")
print(f"   RMSE improvement: {best_rmse - old_rmse:+.4f} mm ({(best_rmse - old_rmse)/old_rmse*100:+.1f}%)")

print("\n" + "=" * 70)
print(f"CROSS-VALIDATION — {best_name}")
print("=" * 70)

best_model_obj = trained_models[best_name]['model']
best_use_scaled = trained_models[best_name]['use_scaled']
X_cv = X_train_scaled if best_use_scaled else X_train.values

cv_scores = cross_val_score(best_model_obj, X_cv, y_train, cv=5, scoring='r2', n_jobs=-1)
print(f"  CV R² scores: {cv_scores.round(4)}")
print(f"  Mean CV R²:   {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
print(f"  Test R²:      {best_r2:.4f}")

print("\n" + "=" * 70)
print("PREDICTION ON UNSEEN DATA (2021-2025)")
print("=" * 70)

X_unseen = df_unseen[ALL_FEATURES]
y_actual = df_unseen[TARGET]

if best_use_scaled:
    X_unseen_input = scaler.transform(X_unseen)
else:
    X_unseen_input = X_unseen.values

y_predicted = predict_nn(trained_models[best_name]['model'], X_unseen_input)

unseen_r2 = r2_score(y_actual, y_predicted)
unseen_rmse = np.sqrt(mean_squared_error(y_actual, y_predicted))
unseen_mae = mean_absolute_error(y_actual, y_predicted)

print(f"\n  R² Score:  {unseen_r2:.4f}")
print(f"  RMSE:      {unseen_rmse:.2f} mm")
print(f"  MAE:       {unseen_mae:.2f} mm")

print(f"\n  Year-wise breakdown:")
for yr in range(2021, 2026):
    mask = df_unseen['YEAR'] == yr
    ya = y_actual[mask.values]
    yp = y_predicted[mask.values]
    yr_r2 = r2_score(ya, yp)
    yr_rmse = np.sqrt(mean_squared_error(ya, yp))
    print(f"    {yr}: R²={yr_r2:.4f}  RMSE={yr_rmse:.2f}  Total: {ya.sum():.0f} actual / {yp.sum():.0f} predicted")


print("\n" + "=" * 70)
print("SAVING ENHANCED MODEL")
print("=" * 70)

# Overwrite best_model.pkl with the improved version
best_model_data = {
    'model': trained_models[best_name]['model'],
    'scaler': scaler,
    'use_scaled': best_use_scaled,
    'feature_names': ALL_FEATURES,
    'base_features': BASE_FEATURES,
    'lag_features': LAG_FEATURES,
    'model_name': f"{best_name} (lag-enhanced)",
    'metrics': results[best_name],
    'train_years': train_years,
    'test_years': test_years,
    'unseen_metrics': {
        'R²': unseen_r2, 'RMSE': unseen_rmse, 'MAE': unseen_mae,
    },
}

pickle_path = os.path.join(DATA_DIR, 'best_model.pkl')
with open(pickle_path, 'wb') as f:
    pickle.dump(best_model_data, f)
print(f"  ✅ Enhanced model saved: {pickle_path}")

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


enhanced_path = os.path.join(DATA_DIR, 'bali_cleaned.csv')
df.to_csv(enhanced_path, index=False)
print(f"  ✅ Enhanced dataset saved: {enhanced_path}")
print(f"     ({len(df)} rows × {len(df.columns)} columns, including lag features)")


df_unseen_out = df_unseen.copy()
df_unseen_out['Predicted_Rainfall'] = y_predicted
pred_table = df_unseen_out[['DATE', 'YEAR', 'MONTH', 'DOY',
                             'PRECTOTCORR', 'Predicted_Rainfall']].copy()
pred_table.columns = ['Date', 'Year', 'Month', 'DOY',
                       'Actual_Rainfall_mm', 'Predicted_Rainfall_mm']
pred_table.to_csv(os.path.join(OUTPUT_DIR, 'prediction_2021_2025.csv'), index=False)
print(f"  ✅ Prediction table saved: prediction_2021_2025.csv")

results_df.to_csv(os.path.join(OUTPUT_DIR, 'model_comparison_results_enhanced.csv'))
print(f"  ✅ Results CSV saved: model_comparison_results_enhanced.csv")


print("\n" + "=" * 70)
print("GENERATING PLOTS...")
print("=" * 70)

fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle(f'Phase 3b: Lag-Enhanced Model — {best_name}\n'
             f'R² = {best_r2:.4f} (improved from {old_r2:.4f})',
             fontsize=14, fontweight='bold')

ax = axes[0, 0]
best_pred = trained_models[best_name]['y_test_pred']
ax.scatter(y_test, best_pred, s=3, alpha=0.3, color='#1565C0')
max_val = max(y_test.max(), best_pred.max())
ax.plot([0, max_val], [0, max_val], 'r--', linewidth=1.5)
ax.set_xlabel('Actual Rainfall (mm)')
ax.set_ylabel('Predicted Rainfall (mm)')
ax.set_title(f'Test Set — R²={best_r2:.4f}')

ax = axes[0, 1]
ax.scatter(y_actual, y_predicted, s=3, alpha=0.3, color='#2E7D32')
max_val = max(y_actual.max(), y_predicted.max())
ax.plot([0, max_val], [0, max_val], 'r--', linewidth=1.5)
ax.set_xlabel('Actual Rainfall (mm)')
ax.set_ylabel('Predicted Rainfall (mm)')
ax.set_title(f'Unseen Data (2021-2025) — R²={unseen_r2:.4f}')

ax = axes[1, 0]
if hasattr(trained_models[best_name]['model'], 'feature_importances_'):
    importances = trained_models[best_name]['model'].feature_importances_
    feat_imp = pd.Series(importances, index=ALL_FEATURES).sort_values(ascending=True)
    colors = ['#E53935' if f in LAG_FEATURES else '#1565C0' for f in feat_imp.index]
    feat_imp.plot(kind='barh', ax=ax, color=colors, edgecolor='white')
    ax.set_title('Feature Importance\n(Red = Lag features, Blue = Base)')
    ax.set_xlabel('Importance')
else:
    # For MLP/ensemble, show correlation instead
    feat_corr = pd.Series(
        [abs(df_model[f].corr(df_model[TARGET])) for f in ALL_FEATURES],
        index=ALL_FEATURES
    ).sort_values(ascending=True)
    colors = ['#E53935' if f in LAG_FEATURES else '#1565C0' for f in feat_corr.index]
    feat_corr.plot(kind='barh', ax=ax, color=colors, edgecolor='white')
    ax.set_title('Feature Correlation with Rainfall\n(Red = Lag features, Blue = Base)')
    ax.set_xlabel('|Correlation|')

# Model comparison bar chart
ax = axes[1, 1]
model_names_sorted = results_df.index.tolist()
r2_tests = [results[m]['R² (Test)'] for m in model_names_sorted]
colors = ['#2E7D32' if m == best_name else '#90CAF9' for m in model_names_sorted]
ax.barh(model_names_sorted, r2_tests, color=colors, edgecolor='white')
ax.axvline(old_r2, color='red', linestyle='--', linewidth=1.5, label=f'Phase 3 best ({old_r2:.4f})')
ax.set_xlabel('R² (Test)')
ax.set_title('Model Comparison (with lag features)')
ax.legend(fontsize=8)

plt.tight_layout()
plot_path = os.path.join(OUTPUT_DIR, 'phase3b_lag_enhancement.png')
plt.savefig(plot_path, bbox_inches='tight', facecolor='white')
plt.close()
print(f"  ✅ Saved: {plot_path}")

print("\n" + "=" * 70)
print("PHASE 3b SUMMARY")
print("=" * 70)

print(f"""
📊 Enhancement: Added {len(LAG_FEATURES)} temporal lag features
   {LAG_FEATURES}

📊 Total features: {len(ALL_FEATURES)} ({len(BASE_FEATURES)} base + {len(LAG_FEATURES)} lag)

🏆 Best model: {best_name}
   Test R²:    {best_r2:.4f} (was {old_r2:.4f}, improvement: {best_r2-old_r2:+.4f})
   Test RMSE:  {best_rmse:.2f} mm (was {old_rmse:.2f})
   CV R²:      {cv_scores.mean():.4f} ± {cv_scores.std():.4f}
   Unseen R²:  {unseen_r2:.4f}

📊 All predictions guaranteed non-negative ✅

📁 Updated files:
   • best_model.pkl (now uses lag-enhanced model)
   • all_models.pkl (all lag-enhanced models)
   • bali_cleaned.csv (now includes lag feature columns)
   • prediction_2021_2025.csv (updated predictions)
""")

print("=" * 70)
print("PHASE 3b COMPLETE!")
print("Note: future_predictor.py and streamlit_app.py need updating")
print("to compute lag features for future dates.")
print("=" * 70)