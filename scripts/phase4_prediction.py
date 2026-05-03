import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.dates as mdates
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import pickle
import warnings
import os
warnings.filterwarnings('ignore')

plt.rcParams['figure.dpi'] = 150
plt.rcParams['font.size'] = 9
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), '..', 'outputs')
DATA_DIR = os.path.join(os.path.dirname(__file__), '..', 'data')
os.makedirs(OUTPUT_DIR, exist_ok=True)


print("=" * 70)
print("PHASE 4: PREDICTION ON UNSEEN DATA (2021-2025)")
print("=" * 70)

# Load best model
with open(os.path.join(DATA_DIR, 'best_model.pkl'), 'rb') as f:
    best_model_data = pickle.load(f)

model = best_model_data['model']
scaler = best_model_data['scaler']
use_scaled = best_model_data['use_scaled']
feature_names = best_model_data['feature_names']
model_name = best_model_data['model_name']
lag_features = best_model_data.get('lag_features', [])

print(f"\n🏆 Loaded best model: {model_name}")
print(f"   Features ({len(feature_names)}): {feature_names}")
print(f"   Lag features: {lag_features if lag_features else 'None'}")
print(f"   Uses scaling: {use_scaled}")

# Load cleaned data
df = pd.read_csv(os.path.join(DATA_DIR, 'bali_cleaned.csv'), parse_dates=['DATE'])
df = df.sort_values('DATE').reset_index(drop=True)


if lag_features and lag_features[0] not in df.columns:
    print("\n🔧 Computing lag features (not found in CSV)...")
    TARGET = 'PRECTOTCORR'
    df['RAIN_LAG1'] = df[TARGET].shift(1)
    df['RAIN_LAG2'] = df[TARGET].shift(2)
    df['RAIN_LAG3'] = df[TARGET].shift(3)
    df['RAIN_ROLL3'] = df[TARGET].rolling(3).mean().shift(1)
    df['RAIN_ROLL7'] = df[TARGET].rolling(7).mean().shift(1)
    df['RH2M_LAG1'] = df['RH2M'].shift(1)
    df['GWETTOP_LAG1'] = df['GWETTOP'].shift(1)
    df = df.dropna(subset=lag_features).reset_index(drop=True)
    print(f"   Added {len(lag_features)} lag features. Rows after dropping NaN: {len(df)}")

# Separate unseen period (2021-2025)
df_unseen = df[df['YEAR'].between(2021, 2025)].copy()
print(f"\n📅 Unseen data period: 2021–2025")
print(f"📊 Unseen data rows: {len(df_unseen)}")
print(f"📅 Date range: {df_unseen['DATE'].min().date()} to {df_unseen['DATE'].max().date()}")

X_unseen = df_unseen[feature_names]
y_actual = df_unseen['PRECTOTCORR']


print("\n" + "=" * 70)
print("GENERATING PREDICTIONS...")
print("=" * 70)

if use_scaled:
    X_unseen_input = scaler.transform(X_unseen)
else:
    X_unseen_input = X_unseen.values

# Guaranteed non-negative predictions
y_predicted = np.clip(model.predict(X_unseen_input), 0, None)

# Verify
assert y_predicted.min() >= 0, "ERROR: Negative predictions detected!"
print(f"✅ All predictions non-negative (min = {y_predicted.min():.4f} mm)")

df_unseen = df_unseen.copy()
df_unseen['Predicted_Rainfall'] = y_predicted
df_unseen['Residual'] = y_actual.values - y_predicted
df_unseen['Abs_Error'] = np.abs(df_unseen['Residual'])

print("\n" + "=" * 70)
print(f"PREDICTION PERFORMANCE ON UNSEEN DATA (2021-2025)")
print(f"Model: {model_name}")
print("=" * 70)

r2 = r2_score(y_actual, y_predicted)
rmse = np.sqrt(mean_squared_error(y_actual, y_predicted))
mae = mean_absolute_error(y_actual, y_predicted)
mse = mean_squared_error(y_actual, y_predicted)

print(f"\n  R² Score:    {r2:.4f}")
print(f"  RMSE:        {rmse:.4f} mm")
print(f"  MAE:         {mae:.4f} mm")
print(f"  MSE:         {mse:.4f} mm²")

print(f"\n{'Year':<8} | {'R²':>8} | {'RMSE':>8} | {'MAE':>8} | {'Total Actual':>14} | {'Total Predicted':>16}")
print("-" * 80)
for year in range(2021, 2026):
    mask = df_unseen['YEAR'] == year
    y_a = y_actual[mask.values]
    y_p = y_predicted[mask.values]
    yr_r2 = r2_score(y_a, y_p)
    yr_rmse = np.sqrt(mean_squared_error(y_a, y_p))
    yr_mae = mean_absolute_error(y_a, y_p)
    total_actual = y_a.sum()
    total_pred = y_p.sum()
    print(f"  {year:<6} | {yr_r2:>8.4f} | {yr_rmse:>8.2f} | {yr_mae:>8.2f} | {total_actual:>12.1f} mm | {total_pred:>14.1f} mm")


print("\n" + "=" * 70)
print("MONTHLY PREDICTION SUMMARY (2021-2025)")
print("=" * 70)

monthly_summary = df_unseen.groupby([df_unseen['YEAR'], df_unseen['MONTH']]).agg(
    Actual_Total=('PRECTOTCORR', 'sum'),
    Predicted_Total=('Predicted_Rainfall', 'sum'),
    Actual_Avg=('PRECTOTCORR', 'mean'),
    Predicted_Avg=('Predicted_Rainfall', 'mean'),
    Days=('PRECTOTCORR', 'count'),
).round(2)

print("\n" + monthly_summary.head(24).to_string())
print("  ... (showing first 24 months)")


print("\n" + "=" * 70)
print("SAMPLE DAILY PREDICTIONS (as required by template)")
print("=" * 70)

print(f"\n{'Date':<14} | {'Actual (mm)':>12} | {'Predicted (mm)':>15} | {'Error (mm)':>11}")
print("-" * 60)
for year in range(2021, 2026):
    mask = df_unseen['YEAR'] == year
    year_data = df_unseen[mask].head(3)
    for _, row in year_data.iterrows():
        date_str = row['DATE'].strftime('%d-%m-%Y')
        print(f"  {date_str:<12} | {row['PRECTOTCORR']:>12.2f} | {row['Predicted_Rainfall']:>15.2f} | {row['Abs_Error']:>11.2f}")
    print(f"  {'...':>12}")

prediction_table = df_unseen[['DATE', 'YEAR', 'MONTH', 'DOY',
                               'PRECTOTCORR', 'Predicted_Rainfall',
                               'Residual', 'Abs_Error']].copy()
prediction_table.columns = ['Date', 'Year', 'Month', 'DOY',
                             'Actual_Rainfall_mm', 'Predicted_Rainfall_mm',
                             'Residual_mm', 'Absolute_Error_mm']
pred_csv_path = os.path.join(OUTPUT_DIR, 'prediction_2021_2025.csv')
prediction_table.to_csv(pred_csv_path, index=False)
print(f"\n✅ Full prediction table saved: {pred_csv_path}")

print("\n" + "=" * 70)
print("CREATING STANDALONE PICKLE PREDICTOR")
print("=" * 70)
print("\nThis is the pickle file required by the template (Section 10).")
print("It allows a user to input feature values and get a rainfall prediction.\n")

predictor = {
    'model': model,
    'scaler': scaler,
    'use_scaled': use_scaled,
    'feature_names': feature_names,
    'model_name': model_name,
    'lag_features': lag_features,
    'feature_descriptions': {
        'ALLSKY_SFC_SW_DWN': 'Solar Irradiance (MJ/m²/day)',
        'T2MDEW': 'Dew Point Temperature (°C)',
        'T2MWET': 'Wet Bulb Temperature (°C)',
        'T2M_MAX': 'Max Temperature (°C)',
        'RH2M': 'Relative Humidity (%)',
        'GWETTOP': 'Surface Soil Wetness (0-1)',
        'MONTH_SIN': 'Month (sine encoded)',
        'MONTH_COS': 'Month (cosine encoded)',
        'DOY_SIN': 'Day of Year (sine encoded)',
        'DOY_COS': 'Day of Year (cosine encoded)',
        'SEASON': 'Season (0=Transition, 1=Wet, 2=Dry)',
        'RAIN_LAG1': 'Rainfall yesterday (mm)',
        'RAIN_LAG2': 'Rainfall 2 days ago (mm)',
        'RAIN_LAG3': 'Rainfall 3 days ago (mm)',
        'RAIN_ROLL3': '3-day rolling avg rainfall (mm)',
        'RAIN_ROLL7': '7-day rolling avg rainfall (mm)',
        'RH2M_LAG1': 'Humidity yesterday (%)',
        'GWETTOP_LAG1': 'Soil wetness yesterday (0-1)',
    },
    'sample_input': {f: 0.0 for f in feature_names},
}

sample_values = {
    'ALLSKY_SFC_SW_DWN': 12.5, 'T2MDEW': 24.5, 'T2MWET': 25.8,
    'T2M_MAX': 29.0, 'RH2M': 85.0, 'GWETTOP': 0.9,
    'MONTH_SIN': 0.5, 'MONTH_COS': 0.866, 'DOY_SIN': 0.27,
    'DOY_COS': 0.96, 'SEASON': 1,
    'RAIN_LAG1': 8.0, 'RAIN_LAG2': 5.0, 'RAIN_LAG3': 10.0,
    'RAIN_ROLL3': 7.7, 'RAIN_ROLL7': 6.5,
    'RH2M_LAG1': 84.0, 'GWETTOP_LAG1': 0.88,
}
for f in feature_names:
    predictor['sample_input'][f] = sample_values.get(f, 0.0)

predictor_path = os.path.join(DATA_DIR, 'rainfall_predictor.pkl')
with open(predictor_path, 'wb') as f:
    pickle.dump(predictor, f)
print(f"✅ Predictor pickle saved: {predictor_path}")

# Demo the predictor
print("\n--- DEMO: Using the pickle predictor ---")
sample = predictor['sample_input']
sample_array = np.array([[sample[f] for f in feature_names]])
if use_scaled:
    sample_array = scaler.transform(sample_array)
prediction = max(0, model.predict(sample_array)[0])
print(f"   Input: Typical wet season day (RH=85%, Soil=0.9, T_max=29°C)")
print(f"   Predicted rainfall: {prediction:.2f} mm")
print(f"   (Non-negative guarantee: ✅)")
print("--- END DEMO ---")


print("\n" + "=" * 70)
print("REBUILDING CLIMATOLOGY (for future_predictor.py)")
print("=" * 70)

# Get weather features from the feature list (exclude time AND lag features)
TIME_FEATURES = ['MONTH_SIN', 'MONTH_COS', 'DOY_SIN', 'DOY_COS', 'SEASON']
WEATHER_FEATURES = [f for f in feature_names if f not in TIME_FEATURES and f not in lag_features]

df_train = df[df['YEAR'] <= 2020]
climatology = df_train.groupby('DOY')[WEATHER_FEATURES].mean()
climatology.index.name = 'DOY'

clim_path = os.path.join(DATA_DIR, 'climatology.csv')
climatology.to_csv(clim_path)
print(f"✅ Climatology saved: {clim_path}")
print(f"   {len(climatology)} days × {len(WEATHER_FEATURES)} base weather features")
print(f"   Features: {WEATHER_FEATURES}")
print(f"   (Lag features computed dynamically by future_predictor.py)")


print("\n" + "=" * 70)
print("GENERATING PREDICTION PLOTS...")
print("=" * 70)

# ── PLOT 1: Main prediction dashboard ──
fig = plt.figure(figsize=(20, 16))
fig.suptitle(
    f'PHASE 4: Rainfall Prediction (2021-2025) — {model_name}\n'
    f'R² = {r2:.4f} | RMSE = {rmse:.2f} mm | MAE = {mae:.2f} mm',
    fontsize=14, fontweight='bold', y=0.98
)
gs = gridspec.GridSpec(3, 3, hspace=0.4, wspace=0.35)

# 1a. Full time series: Actual vs Predicted
ax = fig.add_subplot(gs[0, :])
dates = df_unseen['DATE']
ax.plot(dates, y_actual.values, color='#1565C0', alpha=0.6, linewidth=0.5, label='Actual')
ax.plot(dates, y_predicted, color='#E53935', alpha=0.6, linewidth=0.5, label='Predicted')
window = 30
actual_rolling = pd.Series(y_actual.values).rolling(window).mean()
pred_rolling = pd.Series(y_predicted).rolling(window).mean()
ax.plot(dates, actual_rolling, color='#1565C0', linewidth=2, label=f'Actual ({window}d avg)')
ax.plot(dates, pred_rolling, color='#E53935', linewidth=2, linestyle='--', label=f'Predicted ({window}d avg)')
ax.set_xlabel('Date')
ax.set_ylabel('Rainfall (mm/day)')
ax.set_title('Daily Rainfall: Actual vs Predicted (2021-2025)')
ax.legend(fontsize=8, loc='upper right')
ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
ax.xaxis.set_major_locator(mdates.MonthLocator(interval=6))
plt.setp(ax.xaxis.get_majorticklabels(), rotation=45)

ax = fig.add_subplot(gs[1, 0])
colors_year = df_unseen['YEAR'].values
scatter = ax.scatter(y_actual, y_predicted, c=colors_year, cmap='viridis',
                     s=5, alpha=0.4)
max_val = max(y_actual.max(), y_predicted.max())
ax.plot([0, max_val], [0, max_val], 'r--', linewidth=1.5, label='Perfect')
plt.colorbar(scatter, ax=ax, label='Year', shrink=0.8)
ax.set_xlabel('Actual Rainfall (mm)')
ax.set_ylabel('Predicted Rainfall (mm)')
ax.set_title('Predicted vs Actual (colored by year)')
ax.legend(fontsize=8)

# 1c. Monthly total comparison
ax = fig.add_subplot(gs[1, 1])
monthly_totals = df_unseen.groupby(df_unseen['DATE'].dt.to_period('M')).agg(
    actual=('PRECTOTCORR', 'sum'),
    predicted=('Predicted_Rainfall', 'sum')
)
x_pos = range(len(monthly_totals))
ax.bar(np.array(list(x_pos)) - 0.2, monthly_totals['actual'].values, 0.4,
       label='Actual', color='#1565C0', alpha=0.8)
ax.bar(np.array(list(x_pos)) + 0.2, monthly_totals['predicted'].values, 0.4,
       label='Predicted', color='#E53935', alpha=0.8)
ax.set_xlabel('Month')
ax.set_ylabel('Total Rainfall (mm)')
ax.set_title('Monthly Total Rainfall: Actual vs Predicted')
ax.legend(fontsize=8)
tick_labels = [str(p) for p in monthly_totals.index]
ax.set_xticks(list(x_pos)[::6])
ax.set_xticklabels(tick_labels[::6], rotation=45, fontsize=7)

# 1d. Year-wise R² scores
ax = fig.add_subplot(gs[1, 2])
year_r2 = []
year_labels = []
for yr in range(2021, 2026):
    mask = df_unseen['YEAR'] == yr
    yr_r2_val = r2_score(y_actual[mask.values], y_predicted[mask.values])
    year_r2.append(yr_r2_val)
    year_labels.append(str(yr))
colors_yr = ['#2E7D32' if r > 0.5 else '#FF8F00' if r > 0.3 else '#E53935' for r in year_r2]
ax.bar(year_labels, year_r2, color=colors_yr, edgecolor='white')
ax.axhline(r2, color='red', linestyle='--', alpha=0.7, label=f'Overall R² = {r2:.4f}')
ax.set_xlabel('Year')
ax.set_ylabel('R² Score')
ax.set_title('R² Score by Year')
ax.legend(fontsize=8)

# 1e. Yearly cumulative rainfall
ax = fig.add_subplot(gs[2, 0:2])
for yr in range(2021, 2026):
    mask = df_unseen['YEAR'] == yr
    yr_data = df_unseen[mask]
    cum_actual = np.cumsum(yr_data['PRECTOTCORR'].values)
    cum_pred = np.cumsum(yr_data['Predicted_Rainfall'].values)
    color = plt.cm.viridis((yr - 2021) / 4)
    ax.plot(yr_data['DOY'].values, cum_actual, '-', color=color, linewidth=1.5, label=f'{yr} Actual')
    ax.plot(yr_data['DOY'].values, cum_pred, '--', color=color, linewidth=1.5, alpha=0.7)
ax.set_xlabel('Day of Year')
ax.set_ylabel('Cumulative Rainfall (mm)')
ax.set_title('Yearly Cumulative Rainfall (Solid=Actual, Dashed=Predicted)')
ax.legend(fontsize=7, ncol=2)

# 1f. Error distribution
ax = fig.add_subplot(gs[2, 2])
residuals = y_actual.values - y_predicted
ax.hist(residuals, bins=80, color='#5C6BC0', edgecolor='white', alpha=0.8, density=True)
ax.axvline(0, color='red', linestyle='--', linewidth=1.5)
ax.axvline(residuals.mean(), color='orange', linestyle='--',
           label=f'Mean error: {residuals.mean():.2f} mm')
ax.set_xlabel('Prediction Error (mm)')
ax.set_ylabel('Density')
ax.set_title('Prediction Error Distribution')
ax.legend(fontsize=8)

plot1_path = os.path.join(OUTPUT_DIR, 'phase4_prediction_dashboard.png')
plt.savefig(plot1_path, bbox_inches='tight', facecolor='white')
plt.close()
print(f"  ✅ Saved: {plot1_path}")


# ── PLOT 2: Individual year predictions ──
fig2, axes = plt.subplots(5, 1, figsize=(18, 20), sharex=False)
fig2.suptitle('Daily Predictions by Year (2021-2025)', fontsize=14, fontweight='bold')

for idx, yr in enumerate(range(2021, 2026)):
    ax = axes[idx]
    mask = df_unseen['YEAR'] == yr
    yr_data = df_unseen[mask]
    yr_actual = yr_data['PRECTOTCORR'].values
    yr_pred = yr_data['Predicted_Rainfall'].values
    doy = yr_data['DOY'].values

    ax.fill_between(doy, yr_actual, alpha=0.3, color='#1565C0', label='Actual')
    ax.plot(doy, yr_actual, color='#1565C0', linewidth=0.5, alpha=0.7)
    ax.plot(doy, yr_pred, color='#E53935', linewidth=1, alpha=0.8, label='Predicted')

    yr_r2 = r2_score(yr_actual, yr_pred)
    yr_rmse = np.sqrt(mean_squared_error(yr_actual, yr_pred))
    yr_total_a = yr_actual.sum()
    yr_total_p = yr_pred.sum()

    ax.text(0.02, 0.95,
            f'{yr}  |  R²={yr_r2:.4f}  RMSE={yr_rmse:.2f}mm  '
            f'Total: {yr_total_a:.0f}mm actual / {yr_total_p:.0f}mm predicted',
            transform=ax.transAxes, fontsize=9, va='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

    ax.set_ylabel('Rainfall (mm)')
    ax.legend(fontsize=7, loc='upper right')
    if idx == 4:
        ax.set_xlabel('Day of Year')

plt.tight_layout()
plot2_path = os.path.join(OUTPUT_DIR, 'phase4_yearly_predictions.png')
plt.savefig(plot2_path, bbox_inches='tight', facecolor='white')
plt.close()
print(f"  ✅ Saved: {plot2_path}")


fig3, axes = plt.subplots(1, 3, figsize=(16, 5))
fig3.suptitle('Prediction Accuracy by Season', fontsize=13, fontweight='bold')

season_names = {1: 'Wet Season\n(Nov-Mar)', 2: 'Dry Season\n(Jun-Sep)', 0: 'Transition\n(Apr, Oct)'}
season_colors = {1: '#1565C0', 2: '#FF8F00', 0: '#66BB6A'}

for idx, (season_id, season_name) in enumerate(season_names.items()):
    ax = axes[idx]
    mask = df_unseen['SEASON'] == season_id
    s_actual = y_actual[mask.values]
    s_pred = y_predicted[mask.values]

    ax.scatter(s_actual, s_pred, s=3, alpha=0.3, color=season_colors[season_id])
    max_val = max(s_actual.max(), s_pred.max()) if len(s_actual) > 0 else 50
    ax.plot([0, max_val], [0, max_val], 'r--', linewidth=1)

    s_r2 = r2_score(s_actual, s_pred) if len(s_actual) > 1 else 0
    s_rmse = np.sqrt(mean_squared_error(s_actual, s_pred)) if len(s_actual) > 1 else 0
    ax.text(0.05, 0.95, f'R² = {s_r2:.4f}\nRMSE = {s_rmse:.2f}\nn = {len(s_actual)}',
            transform=ax.transAxes, fontsize=9, va='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

    ax.set_xlabel('Actual (mm)')
    ax.set_ylabel('Predicted (mm)')
    ax.set_title(season_name)

plt.tight_layout()
plot3_path = os.path.join(OUTPUT_DIR, 'phase4_seasonal_accuracy.png')
plt.savefig(plot3_path, bbox_inches='tight', facecolor='white')
plt.close()
print(f"  ✅ Saved: {plot3_path}")

print("\n" + "=" * 70)
print("PHASE 4 SUMMARY")
print("=" * 70)

print(f"\n🏆 Model: {model_name}")
print(f"📅 Prediction period: 2021–2025 ({len(df_unseen)} days)")
print(f"\n📊 Overall Performance on Unseen Data:")
print(f"   R² Score:  {r2:.4f}")
print(f"   RMSE:      {rmse:.2f} mm/day")
print(f"   MAE:       {mae:.2f} mm/day")
print(f"   Non-negative: ✅ All predictions ≥ 0")

total_actual = y_actual.sum()
total_predicted = y_predicted.sum()
pct_diff = (total_predicted - total_actual) / total_actual * 100
print(f"\n📊 Total Rainfall (5 years):")
print(f"   Actual:    {total_actual:.0f} mm")
print(f"   Predicted: {total_predicted:.0f} mm")
print(f"   Difference: {pct_diff:+.1f}%")

print(f"\n📁 Files generated:")
print(f"   • prediction_2021_2025.csv (full daily predictions)")
print(f"   • rainfall_predictor.pkl (standalone predictor)")
print(f"   • climatology.csv (rebuilt with {len(WEATHER_FEATURES)} features)")
print(f"   • phase4_prediction_dashboard.png")
print(f"   • phase4_yearly_predictions.png")
print(f"   • phase4_seasonal_accuracy.png")

print("\n" + "=" * 70)
print("PHASE 4 COMPLETE!")
print("Next: Update future_predictor.py, streamlit_app.py, ascii_weather.py")
print("=" * 70)