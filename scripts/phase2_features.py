import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import mutual_info_regression
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import pickle
import warnings
import os
warnings.filterwarnings('ignore')

plt.rcParams['figure.dpi'] = 150
plt.rcParams['font.size'] = 9
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), '..', 'outputs')
DATA_DIR = os.path.join(os.path.dirname(__file__), '..', 'data')
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("=" * 60)
print("PHASE 2: FEATURE RANKING & PCA ANALYSIS")
print("=" * 60)

cleaned_path = os.path.join(DATA_DIR, 'bali_cleaned.csv')
df = pd.read_csv(cleaned_path, parse_dates=['DATE'])

print(f"\n📊 Loaded cleaned dataset: {df.shape[0]} rows × {df.shape[1]} columns")

WEATHER_FEATURES_ALL = [
    'ALLSKY_SFC_SW_DWN',  # Solar irradiance
    'T2M',                 # Temperature at 2m
    'T2MDEW',              # Dew point temperature
    'T2MWET',              # Wet bulb temperature
    'T2M_MAX',             # Max temperature
    'T2M_MIN',             # Min temperature
    'RH2M',                # Relative humidity
    'QV2M',                # Specific humidity
    'WS2M',                # Wind speed
    'GWETTOP',             # Surface soil wetness
]

TIME_FEATURES = [
    'MONTH_SIN', 'MONTH_COS',
    'DOY_SIN', 'DOY_COS',
    'SEASON',
]

ALL_CANDIDATE_FEATURES = WEATHER_FEATURES_ALL + TIME_FEATURES
TARGET = 'PRECTOTCORR'

df_train_period = df[df['YEAR'] <= 2020].copy()
print(f"📅 Using training period (1995–2020): {len(df_train_period)} rows")

X_all = df_train_period[ALL_CANDIDATE_FEATURES]
y = df_train_period[TARGET]


print("\n" + "=" * 60)
print("FEATURE RANKING METHOD 1: CORRELATION ANALYSIS")
print("=" * 60)
print("\nPearson correlation measures linear relationship between")
print("each feature and rainfall. Range: -1 to +1.\n")

correlations = X_all.corrwith(y).abs().sort_values(ascending=False)
print("Feature                    | Correlation with Rainfall")
print("-" * 55)
for feat, corr_val in correlations.items():
    bar = "█" * int(corr_val * 40)
    print(f"  {feat:<25} | {corr_val:.4f}  {bar}")


print("\n" + "=" * 60)
print("FEATURE RANKING METHOD 2: MUTUAL INFORMATION")
print("=" * 60)
print("\nMutual Information captures both linear AND non-linear")
print("relationships. Higher = more informative.\n")

mi_scores = mutual_info_regression(X_all, y, random_state=42)
mi_series = pd.Series(mi_scores, index=ALL_CANDIDATE_FEATURES).sort_values(ascending=False)

print("Feature                    | MI Score")
print("-" * 55)
for feat, score in mi_series.items():
    bar = "█" * int(score * 30)
    print(f"  {feat:<25} | {score:.4f}  {bar}")

print("\n" + "=" * 60)
print("FEATURE RANKING METHOD 3: RANDOM FOREST IMPORTANCE")
print("=" * 60)
print("\nRandom Forest importance shows how much each feature")
print("contributes to reducing prediction error.\n")

rf = RandomForestRegressor(n_estimators=200, max_depth=15, random_state=42, n_jobs=-1)
rf.fit(X_all, y)

rf_importance = pd.Series(rf.feature_importances_, index=ALL_CANDIDATE_FEATURES).sort_values(ascending=False)

print("Feature                    | Importance")
print("-" * 55)
for feat, imp in rf_importance.items():
    bar = "█" * int(imp * 80)
    print(f"  {feat:<25} | {imp:.4f}  {bar}")

print("\n" + "=" * 60)
print("COMBINED FEATURE RANKING (All 3 Methods)")
print("=" * 60)

def normalize(s):
    return (s - s.min()) / (s.max() - s.min())

combined = pd.DataFrame({
    'Correlation': normalize(correlations),
    'Mutual_Info': normalize(mi_series),
    'RF_Importance': normalize(rf_importance),
})
combined['Average_Score'] = combined.mean(axis=1)
combined = combined.sort_values('Average_Score', ascending=False)

print("\nFeature                    | Corr  | MI    | RF    | AVG")
print("-" * 68)
for feat in combined.index:
    row = combined.loc[feat]
    print(f"  {feat:<25} | {row['Correlation']:.3f} | {row['Mutual_Info']:.3f} | {row['RF_Importance']:.3f} | {row['Average_Score']:.3f}")


print("\n" + "=" * 60)
print("MULTICOLLINEARITY ANALYSIS (Feature Redundancy)")
print("=" * 60)
print("\nHighly correlated features carry duplicate information.")
print("Keeping both hurts model performance and interpretability.\n")

# Check pairwise correlations among weather features
weather_corr = df_train_period[WEATHER_FEATURES_ALL].corr()

print("High correlation pairs (|r| > 0.85):")
print("-" * 60)
checked = set()
redundant_pairs = []
for i, f1 in enumerate(WEATHER_FEATURES_ALL):
    for j, f2 in enumerate(WEATHER_FEATURES_ALL):
        if i >= j:
            continue
        r = abs(weather_corr.loc[f1, f2])
        if r > 0.85:
            pair_key = tuple(sorted([f1, f2]))
            if pair_key not in checked:
                checked.add(pair_key)
                # Determine which to drop (lower correlation with target)
                r1 = abs(df_train_period[f1].corr(y))
                r2 = abs(df_train_period[f2].corr(y))
                drop = f1 if r1 < r2 else f2
                keep = f2 if r1 < r2 else f1
                redundant_pairs.append((f1, f2, r, keep, drop))
                print(f"  {f1} ↔ {f2}: r = {r:.3f}")
                print(f"    → Keep {keep} (|r_rain|={max(r1,r2):.4f}), "
                      f"Drop {drop} (|r_rain|={min(r1,r2):.4f})")
                print()


print("\n" + "=" * 60)
print("FEATURE SELECTION DECISION")
print("=" * 60)
print("\nBased on the ranking and redundancy analysis above, we apply")
print("expert-guided selection to avoid cascade-dropping useful features.\n")

# Selection criteria:
#   1. Drop features with |correlation with rainfall| < 0.15 (negligible impact)
#   2. From highly-correlated PAIRS, drop only the weaker one — but only if
#      the stronger one is being KEPT (avoid cascade drops)
#   3. Keep features with high RF importance or domain significance even if
#      they have some intercorrelation, as long as they carry unique signal
#
# Expert decisions:
#   • T2M_MIN:  DROP — weak (|r|=0.10), also redundant with T2MWET (r=0.85)
#   • WS2M:     DROP — weak (|r|=0.10), lowest combined score
#   • QV2M:     DROP — near-identical to T2MDEW (r=0.998), keeps no unique info
#   • T2M:      DROP — redundant with T2M_MAX (r=0.907), lower rainfall correlation
#   • T2MDEW:   KEEP — strong MI score (#1), captures moisture signal differently from RH2M
#   • T2M_MAX:  KEEP — strong rainfall correlation (0.53), captures temperature extremes
#   • GWETTOP:  KEEP — #2 RF importance (0.19), soil wetness is a key hydrological predictor
#   • RH2M:     KEEP — #1 across all methods, strongest single predictor

DROP_FEATURES = ['T2M_MIN', 'WS2M', 'QV2M', 'T2M']
DROP_REASONS = {
    'T2M_MIN': 'Low impact (|r|=0.11) + redundant with T2MWET (r=0.85)',
    'WS2M':    'Low impact (|r|=0.10), lowest combined ranking score',
    'QV2M':    'Near-identical to T2MDEW (r=0.998), no unique information',
    'T2M':     'Redundant with T2M_MAX (r=0.907), lower rainfall correlation',
}

print("📉 DROPPED FEATURES:")
for feat in DROP_FEATURES:
    print(f"  ✂️  {feat}: {DROP_REASONS[feat]}")

print("\n✅ KEPT FEATURES (with justification):")
kept_reasons = {
    'ALLSKY_SFC_SW_DWN': 'Solar irradiance — strong negative correlation (-0.43), #3 RF importance',
    'T2MDEW':            'Dew point — #1 MI score, captures atmospheric moisture',
    'T2MWET':            'Wet bulb temp — unique signal, not highly redundant with kept features',
    'T2M_MAX':           'Max temperature — strong rainfall correlation (0.53)',
    'RH2M':              'Relative humidity — #1 predictor across all methods',
    'GWETTOP':           'Soil wetness — #2 RF importance, key hydrological indicator',
}
for feat, reason in kept_reasons.items():
    print(f"  ✅ {feat}: {reason}")

# ── Final feature set ──
WEATHER_FEATURES_FINAL = [f for f in WEATHER_FEATURES_ALL if f not in DROP_FEATURES]
ALL_FEATURES_FINAL = WEATHER_FEATURES_FINAL + TIME_FEATURES

print(f"\n{'='*60}")
print("FINAL FEATURE SET")
print(f"{'='*60}")
print(f"\n  DROPPED ({len(DROP_FEATURES)}):")
for f in DROP_FEATURES:
    print(f"    ✂️  {f}: {DROP_REASONS[f]}")

print(f"\n  KEPT — Weather features ({len(WEATHER_FEATURES_FINAL)}):")
for f in WEATHER_FEATURES_FINAL:
    r = abs(df_train_period[f].corr(y))
    print(f"    ✅ {f} (|r| = {r:.4f})")

print(f"\n  KEPT — Time features ({len(TIME_FEATURES)}):")
for f in TIME_FEATURES:
    print(f"    ✅ {f}")

print(f"\n  TOTAL: {len(ALL_FEATURES_FINAL)} features "
      f"(reduced from {len(ALL_CANDIDATE_FEATURES)})")


print("\n" + "=" * 60)
print("PRINCIPAL COMPONENT ANALYSIS (PCA)")
print("=" * 60)
print("\nPCA reduces the dimensionality of the feature space while")
print("retaining as much variance (information) as possible.")
print(f"Running on the final {len(ALL_FEATURES_FINAL)} features.\n")

X_final = df_train_period[ALL_FEATURES_FINAL]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_final)

pca_full = PCA(random_state=42)
pca_full.fit(X_scaled)

explained_var = pca_full.explained_variance_ratio_
cumulative_var = np.cumsum(explained_var)

print("Component | Explained Var | Cumulative Var")
print("-" * 50)
for i, (ev, cv) in enumerate(zip(explained_var, cumulative_var)):
    marker = " ← 95% threshold" if i > 0 and cumulative_var[i-1] < 0.95 and cv >= 0.95 else ""
    print(f"  PC{i+1:<5} | {ev*100:>10.2f}%   | {cv*100:>10.2f}%{marker}")

n_components_95 = np.argmax(cumulative_var >= 0.95) + 1
print(f"\n📊 Components needed for 95% variance: {n_components_95} (out of {len(ALL_FEATURES_FINAL)})")
print(f"   Dimensionality reduction: {len(ALL_FEATURES_FINAL)} → {n_components_95} features")

pca = PCA(n_components=n_components_95, random_state=42)
X_pca = pca.fit_transform(X_scaled)

loadings = pd.DataFrame(
    pca.components_.T,
    index=ALL_FEATURES_FINAL,
    columns=[f'PC{i+1}' for i in range(n_components_95)]
)
print(f"\n📊 PCA Loadings (top contributors per component):")
for col in loadings.columns[:3]:  # Show first 3 PCs
    top = loadings[col].abs().sort_values(ascending=False).head(3)
    contributors = ", ".join([f"{feat} ({loadings[col][feat]:.3f})" for feat in top.index])
    print(f"  {col}: {contributors}")

print("\n" + "=" * 60)
print("GENERATING FEATURE RANKING & PCA PLOTS...")
print("=" * 60)

fig = plt.figure(figsize=(20, 16))
fig.suptitle(
    'PHASE 2: Feature Ranking & PCA Analysis — Bali Rainfall Prediction\n'
    f'Final feature set: {len(ALL_FEATURES_FINAL)} features '
    f'(dropped {len(DROP_FEATURES)}: {", ".join(DROP_FEATURES)})',
    fontsize=13, fontweight='bold', y=0.98
)
gs = gridspec.GridSpec(3, 3, hspace=0.4, wspace=0.35)

ax1 = fig.add_subplot(gs[0, 0])
colors_corr = ['#1565C0' if v > 0.3 else '#90CAF9' if v > 0.15 else '#FFCDD2'
               for v in correlations.values]
correlations.plot(kind='barh', ax=ax1, color=colors_corr, edgecolor='white')
ax1.axvline(0.15, color='red', linestyle='--', alpha=0.7, linewidth=1, label='Drop threshold')
ax1.set_xlabel('Absolute Correlation')
ax1.set_title('Correlation with Rainfall')
ax1.invert_yaxis()
ax1.legend(fontsize=7)

ax2 = fig.add_subplot(gs[0, 1])
colors_mi = ['#E65100' if v > mi_series.median() else '#FFB74D' for v in mi_series.values]
mi_series.plot(kind='barh', ax=ax2, color=colors_mi, edgecolor='white')
ax2.set_xlabel('Mutual Information Score')
ax2.set_title('Mutual Information with Rainfall')
ax2.invert_yaxis()

ax3 = fig.add_subplot(gs[0, 2])
colors_rf = ['#2E7D32' if v > rf_importance.median() else '#A5D6A7' for v in rf_importance.values]
rf_importance.plot(kind='barh', ax=ax3, color=colors_rf, edgecolor='white')
ax3.set_xlabel('Feature Importance')
ax3.set_title('Random Forest Importance')
ax3.invert_yaxis()

ax4 = fig.add_subplot(gs[1, 0:2])
full_corr = df_train_period[WEATHER_FEATURES_ALL].corr()
mask = np.triu(np.ones_like(full_corr, dtype=bool))
cmap = sns.diverging_palette(220, 10, as_cmap=True)
sns.heatmap(
    full_corr, mask=mask, annot=True, fmt='.2f', cmap=cmap, center=0,
    ax=ax4, square=True, linewidths=0.5, cbar_kws={"shrink": 0.8},
    annot_kws={"size": 7}, vmin=-1, vmax=1
)
ax4.set_title('Feature Intercorrelation (Red = redundant pairs to prune)')
ax4.tick_params(axis='both', labelsize=7)

ax5 = fig.add_subplot(gs[1, 2])
all_weather_scores = []
all_weather_colors = []
all_weather_labels = []
for feat in WEATHER_FEATURES_ALL:
    score = combined.loc[feat, 'Average_Score'] if feat in combined.index else 0
    all_weather_scores.append(score)
    all_weather_labels.append(feat)
    if feat in DROP_FEATURES:
        all_weather_colors.append('#E53935')  # Red = dropped
    else:
        all_weather_colors.append('#2E7D32')  # Green = kept

sorted_idx = np.argsort(all_weather_scores)[::-1]
ax5.barh(
    range(len(all_weather_labels)),
    [all_weather_scores[i] for i in sorted_idx],
    color=[all_weather_colors[i] for i in sorted_idx],
    edgecolor='white'
)
ax5.set_yticks(range(len(all_weather_labels)))
ax5.set_yticklabels([all_weather_labels[i] for i in sorted_idx], fontsize=8)
ax5.set_xlabel('Combined Score')
ax5.set_title('Feature Selection\n(Green = Kept, Red = Dropped)')
ax5.invert_yaxis()

ax6 = fig.add_subplot(gs[2, 0])
ax6.bar(range(1, len(explained_var)+1), explained_var * 100,
        color='#5C6BC0', edgecolor='white', alpha=0.8, label='Individual')
ax6.plot(range(1, len(cumulative_var)+1), cumulative_var * 100,
         'ro-', markersize=5, label='Cumulative')
ax6.axhline(95, color='green', linestyle='--', alpha=0.7, label='95% threshold')
ax6.axvline(n_components_95, color='green', linestyle=':', alpha=0.7)
ax6.set_xlabel('Principal Component')
ax6.set_ylabel('Explained Variance (%)')
ax6.set_title('PCA Scree Plot')
ax6.legend(fontsize=7)

ax7 = fig.add_subplot(gs[2, 1])
rain_colors = df_train_period[TARGET].values
scatter = ax7.scatter(X_pca[:, 0], X_pca[:, 1], c=rain_colors,
                      cmap='Blues', s=2, alpha=0.3, vmax=30)
plt.colorbar(scatter, ax=ax7, label='Rainfall (mm)', shrink=0.8)

scale = 3
for i, feat in enumerate(ALL_FEATURES_FINAL):
    ax7.arrow(0, 0, pca.components_[0, i]*scale, pca.components_[1, i]*scale,
              head_width=0.08, head_length=0.05, fc='red', ec='red', alpha=0.6)
    ax7.text(pca.components_[0, i]*scale*1.15, pca.components_[1, i]*scale*1.15,
             feat, fontsize=5, ha='center', color='red')

ax7.set_xlabel(f'PC1 ({explained_var[0]*100:.1f}%)')
ax7.set_ylabel(f'PC2 ({explained_var[1]*100:.1f}%)')
ax7.set_title('PCA Biplot (PC1 vs PC2)')
ax7.axhline(0, color='gray', linewidth=0.5)
ax7.axvline(0, color='gray', linewidth=0.5)

ax8 = fig.add_subplot(gs[2, 2])
loading_display = loadings.iloc[:, :min(5, n_components_95)]
sns.heatmap(
    loading_display, annot=True, fmt='.2f', cmap='RdBu_r', center=0,
    ax=ax8, linewidths=0.5, annot_kws={"size": 6},
    cbar_kws={"shrink": 0.8}
)
ax8.set_title('PCA Loadings (Feature → Component)')
ax8.tick_params(axis='both', labelsize=7)

plot_path = os.path.join(OUTPUT_DIR, 'phase2_feature_ranking_pca.png')
plt.savefig(plot_path, bbox_inches='tight', facecolor='white')
plt.close()
print(f"  ✅ Saved: {plot_path}")


fig2, axes = plt.subplots(2, 4, figsize=(18, 9))
fig2.suptitle('Feature vs Rainfall — Scatter Plots (Kept Features Only)',
              fontsize=13, fontweight='bold')

plot_features = WEATHER_FEATURES_FINAL + ['MONTH_SIN', 'DOY_SIN']
for idx, feat in enumerate(plot_features):
    if idx >= 8:
        break
    row, col = idx // 4, idx % 4
    ax = axes[row, col]
    ax.scatter(df_train_period[feat], df_train_period[TARGET],
               s=1, alpha=0.15, color='#1565C0')
    ax.set_xlabel(feat, fontsize=8)
    ax.set_ylabel('Rainfall (mm)' if col == 0 else '', fontsize=8)
    ax.tick_params(labelsize=7)

    corr_val = df_train_period[feat].corr(df_train_period[TARGET])
    ax.text(0.05, 0.95, f'r = {corr_val:.3f}', transform=ax.transAxes,
            fontsize=8, va='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

for idx in range(len(plot_features), 8):
    row, col = idx // 4, idx % 4
    axes[row, col].set_visible(False)

plt.tight_layout()
plot2_path = os.path.join(OUTPUT_DIR, 'phase2_feature_scatter.png')
plt.savefig(plot2_path, bbox_inches='tight', facecolor='white')
plt.close()
print(f"  ✅ Saved: {plot2_path}")

combined.to_csv(os.path.join(DATA_DIR, 'feature_rankings.csv'))
print(f"  ✅ Saved: feature_rankings.csv")

pca_data = {
    'scaler': scaler,
    'pca': pca,
    'n_components': n_components_95,
    'all_candidate_features': ALL_CANDIDATE_FEATURES,
    'dropped_features': DROP_FEATURES,
    'drop_reasons': DROP_REASONS,
    'final_features': ALL_FEATURES_FINAL,
    'weather_features_final': WEATHER_FEATURES_FINAL,
    'time_features': TIME_FEATURES,
    'explained_variance': explained_var,
}
with open(os.path.join(DATA_DIR, 'pca_data.pkl'), 'wb') as f:
    pickle.dump(pca_data, f)
print(f"  ✅ Saved: pca_data.pkl")

print("\n" + "=" * 60)
print("PHASE 2 SUMMARY")
print("=" * 60)

print(f"\n📊 Feature Analysis:")
print(f"   Started with: {len(ALL_CANDIDATE_FEATURES)} candidate features")
print(f"   Dropped: {len(DROP_FEATURES)} features")
for f in DROP_FEATURES:
    print(f"     ✂️  {f}: {DROP_REASONS[f]}")
print(f"   Final set: {len(ALL_FEATURES_FINAL)} features")

print(f"\n🏆 Top features for rainfall prediction:")
for i, feat in enumerate(combined.head(8).index, 1):
    score = combined.loc[feat, 'Average_Score']
    status = "✅ KEPT" if feat not in DROP_FEATURES else "✂️  DROPPED (redundant/weak)"
    print(f"   {i}. {feat} (score: {score:.3f}) — {status}")

print(f"\n📊 PCA: {n_components_95} components capture 95% variance")
print(f"   (Reduced from {len(ALL_FEATURES_FINAL)} features)")

print("\n" + "=" * 60)
print("FEATURE SELECTION REPORT (for template)")
print("=" * 60)
print(f"""
Feature Importance:
  Three methods were used to rank feature importance:
  1. Pearson Correlation: Measures linear relationship with rainfall
  2. Mutual Information: Captures linear and non-linear dependencies
  3. Random Forest Importance: Measures contribution to prediction accuracy

  Additionally, multicollinearity analysis identified redundant feature pairs
  (|r| > 0.85 between features) to remove duplicate information.

Features Dropped ({len(DROP_FEATURES)}):""")
for f in DROP_FEATURES:
    print(f"  • {f}: {DROP_REASONS[f]}")
print(f"""
Top Features Retained ({len(ALL_FEATURES_FINAL)}):
  Weather: {', '.join(WEATHER_FEATURES_FINAL)}
  Time:    {', '.join(TIME_FEATURES)}
""")

print("=" * 60)
print("PHASE 2 COMPLETE — Run phase3_models.py next!")
print("=" * 60)