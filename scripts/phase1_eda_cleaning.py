import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from matplotlib.patches import Patch
import warnings
import os

warnings.filterwarnings('ignore')

plt.rcParams['figure.dpi'] = 150
plt.rcParams['font.size'] = 9
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'outputs')
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data')
os.makedirs(OUTPUT_DIR, exist_ok=True)


print("=" * 60)
print("PHASE 1: DATA EXPLORATION & CLEANING")
print("=" * 60)

raw_path = os.path.join(DATA_DIR, 'Bali.csv')
df = pd.read_csv(raw_path, skiprows=20)
# NASA POWER CSV has 20 metadata header lines before the column names.

print(f"\n📊 Raw dataset shape: {df.shape[0]} rows × {df.shape[1]} columns")
print(f"📋 Columns: {list(df.columns)}")
print(f"📅 Year range: {df['YEAR'].min()} to {df['YEAR'].max()}")


print("\n" + "=" * 60)
print("MISSING VALUE ANALYSIS (-999 markers)")
print("=" * 60)
print("NASA POWER uses -999 to indicate missing/unavailable data.\n")

missing_report = {}
for col in df.columns:
    count_missing = (df[col] == -999).sum()
    if count_missing > 0:
        pct = count_missing / len(df) * 100
        missing_report[col] = (count_missing, pct)
        print(f"  ⚠️  {col}: {count_missing} missing ({pct:.1f}%)")

if not missing_report:
    print("  ✅ No -999 markers found in any column.")

nan_total = df.isnull().sum().sum()
print(f"\n  Actual NaN values in dataset: {nan_total}")


df_explore = df.replace(-999, np.nan)

print("\n" + "=" * 60)
print("DESCRIPTIVE STATISTICS (after replacing -999 with NaN)")
print("=" * 60)
print(df_explore.describe().round(2).to_string())

print("\n" + "=" * 60)
print("TARGET VARIABLE: PRECTOTCORR (Rainfall mm/day)")
print("=" * 60)

rain = df_explore['PRECTOTCORR']
print(f"  Mean:              {rain.mean():.2f} mm/day")
print(f"  Median:            {rain.median():.2f} mm/day")
print(f"  Std Deviation:     {rain.std():.2f} mm/day")
print(f"  Max:               {rain.max():.2f} mm/day")
print(f"  Min:               {rain.min():.2f} mm/day")
print(f"  Zero rain days:    {(rain == 0).sum()} ({(rain == 0).sum() / len(rain) * 100:.1f}%)")
print(f"  Heavy rain >20mm:  {(rain > 20).sum()} ({(rain > 20).sum() / len(rain) * 100:.1f}%)")

# Percentile breakdown
print("\n  Percentiles:")
for p in [50, 75, 90, 95, 99, 99.5]:
    print(f"    P{p:>4}: {rain.quantile(p / 100):>7.2f} mm")



print("\n" + "=" * 60)
print("PHYSICAL SANITY CHECK (realistic value ranges)")
print("=" * 60)
print("Bali is tropical (lat -7.24°). Expected ranges:\n")

# Define physically plausible ranges for Bali
SANE_RANGES = {
    'ALLSKY_SFC_SW_DWN': (0, 35,    'MJ/m²/day', 'Solar irradiance'),
    'T2M':               (15, 42,   '°C',         'Mean temperature'),
    'T2MDEW':            (5, 30,    '°C',         'Dew point temperature'),
    'T2MWET':            (10, 35,   '°C',         'Wet bulb temperature'),
    'T2M_MAX':           (18, 45,   '°C',         'Max temperature'),
    'T2M_MIN':           (12, 35,   '°C',         'Min temperature'),
    'PRECTOTCORR':       (0, 150,   'mm/day',     'Rainfall'),
    'RH2M':              (0, 100,   '%',          'Relative humidity'),
    'QV2M':              (0, 30,    'g/kg',       'Specific humidity'),
    'WS2M':              (0, 25,    'm/s',        'Wind speed'),
    'GWETTOP':           (0, 1,     'fraction',   'Soil wetness'),
}

total_insane = 0
for col, (lo, hi, unit, desc) in SANE_RANGES.items():
    if col not in df_explore.columns:
        continue
    vals = df_explore[col].dropna()
    n_below = (vals < lo).sum()
    n_above = (vals > hi).sum()
    n_bad = n_below + n_above
    total_insane += n_bad

    status = f"✅ All OK ({vals.min():.1f} – {vals.max():.1f} {unit})" if n_bad == 0 \
        else f"⚠️  {n_bad} values outside [{lo}, {hi}] {unit}"
    print(f"  {desc:<25} ({col}): {status}")

if total_insane == 0:
    print(f"\n  ✅ All feature values are within physically plausible ranges.")
    print(f"     No unrealistic data points found.")
else:
    print(f"\n  ⚠️  Total physically implausible values: {total_insane}")



print("\n" + "=" * 60)
print("OUTLIER ANALYSIS — RAINFALL")
print("=" * 60)

Q1 = rain.quantile(0.25)
Q3 = rain.quantile(0.75)
IQR = Q3 - Q1
moderate_bound = Q3 + 1.5 * IQR   # ~18.2 mm
extreme_bound = Q3 + 3.0 * IQR    # ~29.1 mm
p99 = rain.quantile(0.99)          # ~35.2 mm

print(f"  Q1:                     {Q1:.2f} mm")
print(f"  Q3:                     {Q3:.2f} mm")
print(f"  IQR:                    {IQR:.2f} mm")
print(f"  Moderate bound (1.5×IQR): {moderate_bound:.2f} mm")
print(f"  Extreme bound  (3.0×IQR): {extreme_bound:.2f} mm")
print(f"  99th percentile:        {p99:.2f} mm")

n_moderate = ((rain > moderate_bound) & (rain <= extreme_bound)).sum()
n_extreme_iqr = (rain > extreme_bound).sum()
n_over_100 = (rain > 100).sum()

print(f"\n  Moderate outliers ({moderate_bound:.0f}–{extreme_bound:.0f} mm):  {n_moderate}")
print(f"  Extreme outliers (>{extreme_bound:.0f} mm, IQR):       {n_extreme_iqr}")
print(f"  Extreme outliers (>100 mm):              {n_over_100}")

# Show the extreme values
extreme_rows = df_explore[rain > 100][['YEAR', 'DOY', 'PRECTOTCORR']].copy()
if len(extreme_rows) > 0:
    print(f"\n  🔍 Rows with rainfall > 100 mm (likely measurement errors):")
    for _, row in extreme_rows.iterrows():
        print(f"     Year {int(row['YEAR'])}, DOY {int(row['DOY'])}: "
              f"{row['PRECTOTCORR']:.2f} mm  ← {row['PRECTOTCORR']/p99:.0f}× the 99th percentile")
    print(f"\n  The next-highest value in the entire 30-year dataset is "
          f"{rain[rain <= 100].max():.2f} mm.")
    print(f"  These {len(extreme_rows)} values are 3–7× larger than anything else — "
          f"almost certainly sensor errors.")

print("\n" + "=" * 60)
print("ROWS PER YEAR (checking data completeness)")
print("=" * 60)

year_counts = df['YEAR'].value_counts().sort_index()
for yr, cnt in year_counts.items():
    expected = 366 if (yr % 4 == 0 and (yr % 100 != 0 or yr % 400 == 0)) else 365
    marker = " ⚠️  (incomplete)" if cnt < expected else ""
    print(f"  {yr}: {cnt} days{marker}")


print("\n" + "=" * 60)
print("GENERATING EDA PLOTS...")
print("=" * 60)

# Create date and month columns for plotting
df_explore['DATE'] = pd.to_datetime(
    df_explore['YEAR'].astype(int).astype(str) +
    df_explore['DOY'].astype(int).astype(str).str.zfill(3),
    format='%Y%j'
)
df_explore['MONTH'] = df_explore['DATE'].dt.month

def month_color(m):
    if m in [11, 12, 1, 2, 3]:
        return '#1565C0'   # Wet season — blue
    elif m in [5, 6, 7, 8, 9]:
        return '#FF8F00'   # Dry season — amber
    else:
        return '#66BB6A'   # Transition — green

month_colors = [month_color(m) for m in range(1, 13)]


fig = plt.figure(figsize=(18, 14))
fig.suptitle(
    'PHASE 1: Exploratory Data Analysis — Bali, Indonesia\n'
    'NASA POWER Daily Data (1995–2025)',
    fontsize=14, fontweight='bold', y=0.98
)
gs = gridspec.GridSpec(3, 3, hspace=0.35, wspace=0.3)

ax1 = fig.add_subplot(gs[0, 0])
rain_nonzero = rain[rain > 0]
ax1.hist(rain_nonzero, bins=80, color='#2196F3', edgecolor='white', alpha=0.8)
ax1.axvline(rain.mean(), color='red', linestyle='--', label=f'Mean: {rain.mean():.1f} mm')
ax1.axvline(rain.median(), color='orange', linestyle='--', label=f'Median: {rain.median():.1f} mm')
ax1.axvline(p99, color='green', linestyle=':', linewidth=2, label=f'P99: {p99:.0f} mm')
ax1.set_xlabel('Rainfall (mm/day)')
ax1.set_ylabel('Frequency')
ax1.set_title('Rainfall Distribution (excluding 0)')
ax1.legend(fontsize=7)

ax2 = fig.add_subplot(gs[0, 1])
monthly_rain = df_explore.groupby('MONTH')['PRECTOTCORR'].mean()
ax2.bar(range(1, 13), monthly_rain.values, color=month_colors, edgecolor='white')
ax2.set_xlabel('Month')
ax2.set_ylabel('Avg Rainfall (mm/day)')
ax2.set_title('Monthly Avg Rainfall (Seasonal Pattern)')
ax2.set_xticks(range(1, 13))
ax2.set_xticklabels(['J', 'F', 'M', 'A', 'M', 'J', 'J', 'A', 'S', 'O', 'N', 'D'])
legend_elements = [
    Patch(facecolor='#1565C0', label='Wet Season (Nov–Mar)'),
    Patch(facecolor='#FF8F00', label='Dry Season (Jun–Sep)'),
    Patch(facecolor='#66BB6A', label='Transition (Apr, Oct)')
]
ax2.legend(handles=legend_elements, fontsize=7)

ax3 = fig.add_subplot(gs[0, 2])
yearly_rain = df_explore.groupby('YEAR')['PRECTOTCORR'].sum()
ax3.plot(yearly_rain.index, yearly_rain.values, 'o-', color='#1565C0', markersize=3)
ax3.fill_between(yearly_rain.index, yearly_rain.values, alpha=0.2, color='#2196F3')
ax3.axhline(yearly_rain.mean(), color='red', linestyle='--', alpha=0.6,
            label=f'Avg: {yearly_rain.mean():.0f} mm/yr')
ax3.set_xlabel('Year')
ax3.set_ylabel('Total Rainfall (mm)')
ax3.set_title('Yearly Total Rainfall Trend')
ax3.legend(fontsize=7)

ax4 = fig.add_subplot(gs[1, 0:2])
features_for_corr = [
    'ALLSKY_SFC_SW_DWN', 'T2M', 'T2MDEW', 'T2MWET', 'T2M_MAX', 'T2M_MIN',
    'PRECTOTCORR', 'RH2M', 'QV2M', 'WS2M', 'GWETTOP'
]
corr = df_explore[features_for_corr].corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(
    corr, mask=mask, annot=True, fmt='.2f', cmap='RdBu_r', center=0,
    ax=ax4, square=True, linewidths=0.5, cbar_kws={"shrink": 0.8},
    annot_kws={"size": 7}
)
ax4.set_title('Feature Correlation Matrix')
ax4.tick_params(axis='both', labelsize=7)

ax5 = fig.add_subplot(gs[1, 2])
month_data = [df_explore[df_explore['MONTH'] == m]['PRECTOTCORR'].values for m in range(1, 13)]
bp = ax5.boxplot(month_data, patch_artist=True, showfliers=False)
for i, patch in enumerate(bp['boxes']):
    patch.set_facecolor(month_colors[i])
    patch.set_alpha(0.7)
ax5.set_xticklabels(['J', 'F', 'M', 'A', 'M', 'J', 'J', 'A', 'S', 'O', 'N', 'D'])
ax5.set_xlabel('Month')
ax5.set_ylabel('Rainfall (mm/day)')
ax5.set_title('Rainfall Distribution by Month')

ax6 = fig.add_subplot(gs[2, :])
ax6.plot(df_explore['DATE'], df_explore['PRECTOTCORR'],
         color='#2196F3', alpha=0.4, linewidth=0.3)
rolling = df_explore.set_index('DATE')['PRECTOTCORR'].rolling(window=90).mean()
ax6.plot(rolling.index, rolling.values, color='red', linewidth=1.2, label='90-day Rolling Mean')
ax6.axvline(pd.Timestamp('2021-01-01'), color='green', linestyle='--',
            linewidth=1.5, label='Unseen data starts (2021)')
ax6.set_xlabel('Date')
ax6.set_ylabel('Rainfall (mm/day)')
ax6.set_title('Daily Rainfall Time Series (1995–2025) with 90-day Moving Average')
ax6.legend(fontsize=8)

plot1_path = os.path.join(OUTPUT_DIR, 'phase1_eda_dashboard.png')
plt.savefig(plot1_path, bbox_inches='tight', facecolor='white')
plt.close()
print(f"  ✅ Saved: {plot1_path}")

fig2, axes = plt.subplots(2, 2, figsize=(14, 10))
fig2.suptitle('Data Quality Analysis — Missing Values & Outliers',
              fontsize=13, fontweight='bold')

ax = axes[0, 0]
missing_by_year = df.groupby('YEAR').apply(
    lambda x: (x['ALLSKY_SFC_SW_DNI'] == -999).sum() if 'ALLSKY_SFC_SW_DNI' in x.columns else 0
)
ax.bar(missing_by_year.index, missing_by_year.values, color='#E53935', alpha=0.8)
ax.set_xlabel('Year')
ax.set_ylabel('Missing Days')
ax.set_title('ALLSKY_SFC_SW_DNI: Missing Values by Year')
ax.tick_params(axis='x', rotation=45)

ax = axes[0, 1]
colors_scatter = np.where(
    rain > 100, 'red',                                   # Extreme — to remove
    np.where(rain > p99, 'orange', '#2196F3')             # Moderate — to cap
)
ax.scatter(range(len(rain)), rain, c=colors_scatter, s=1, alpha=0.5)
ax.axhline(100, color='red', linestyle='--', linewidth=1.5,
           label=f'Remove threshold: 100 mm ({n_over_100} rows)')
ax.axhline(p99, color='orange', linestyle='--', linewidth=1.5,
           label=f'Cap at P99: {p99:.1f} mm')
ax.set_xlabel('Data Point Index')
ax.set_ylabel('Rainfall (mm/day)')
ax.set_title('Outlier Detection: Remove Extreme + Cap Moderate')
ax.legend(fontsize=7, loc='upper left')

ax = axes[1, 0]
for feat, color in [('T2M', '#E53935'), ('RH2M', '#1565C0'),
                     ('WS2M', '#66BB6A'), ('GWETTOP', '#FF8F00')]:
    vals = df_explore[feat].dropna()
    ax.hist(vals, bins=50, alpha=0.5, label=feat, density=True, color=color)
ax.set_xlabel('Value')
ax.set_ylabel('Density')
ax.set_title('Feature Distributions (Key Variables)')
ax.legend(fontsize=7)

ax = axes[1, 1]
rain_after_remove = rain[rain <= 100]
rain_after_cap = rain_after_remove.clip(upper=p99)
ax.hist(rain[rain > 0], bins=80, alpha=0.4, color='red', density=True,
        label=f'Before (max={rain.max():.0f}mm)')
ax.hist(rain_after_cap[rain_after_cap > 0], bins=80, alpha=0.6, color='#2196F3',
        density=True, label=f'After (max={rain_after_cap.max():.0f}mm)')
ax.set_xlabel('Rainfall (mm/day)')
ax.set_ylabel('Density')
ax.set_title('Rainfall Distribution: Before vs After Cleaning')
ax.legend(fontsize=8)

plt.tight_layout()
plot2_path = os.path.join(OUTPUT_DIR, 'phase1_data_quality.png')
plt.savefig(plot2_path, bbox_inches='tight', facecolor='white')
plt.close()
print(f"  ✅ Saved: {plot2_path}")


print("\n" + "=" * 60)
print("DATA CLEANING")
print("=" * 60)

rows_before = len(df)

print("\n🔧 Step A: Replace -999 with NaN")
df.replace(-999, np.nan, inplace=True)

print("🔧 Step B: Drop ALLSKY_SFC_SW_DNI (19.6% missing, concentrated in 1995–2001)")
print("           ALLSKY_SFC_SW_DWN is a similar feature with 0% missing — we keep that.")
df.drop(columns=['ALLSKY_SFC_SW_DNI'], inplace=True)

remaining_nan = df.isna().sum().sum()
print(f"🔧 Step C: Remaining NaN after drop: {remaining_nan}")
if remaining_nan > 0:
    print("           Filling remaining NaN with forward-fill...")
    df.fillna(method='ffill', inplace=True)
    df.fillna(method='bfill', inplace=True)

print(f"🔧 Step D: Remove extreme rainfall outliers (> 100 mm/day)")
extreme_mask = df['PRECTOTCORR'] > 100
n_extreme = extreme_mask.sum()
if n_extreme > 0:
    removed_rows = df[extreme_mask][['YEAR', 'DOY', 'PRECTOTCORR']]
    for _, row in removed_rows.iterrows():
        print(f"           REMOVED: Year {int(row['YEAR'])}, DOY {int(row['DOY'])}, "
              f"Rainfall = {row['PRECTOTCORR']:.2f} mm")
    df = df[~extreme_mask].copy()
print(f"           Removed {n_extreme} rows. Remaining: {len(df)} rows.")

p99_clean = df['PRECTOTCORR'].quantile(0.99)
print(f"🔧 Step E: Cap moderate rainfall outliers at 99th percentile ({p99_clean:.2f} mm)")
n_capped = (df['PRECTOTCORR'] > p99_clean).sum()
df['PRECTOTCORR'] = df['PRECTOTCORR'].clip(upper=p99_clean)
print(f"           Capped {n_capped} values. New max rainfall: {df['PRECTOTCORR'].max():.2f} mm")

print("🔧 Step F: Adding engineered time features")
df['DATE'] = pd.to_datetime(
    df['YEAR'].astype(int).astype(str) +
    df['DOY'].astype(int).astype(str).str.zfill(3),
    format='%Y%j'
)
df['MONTH'] = df['DATE'].dt.month
df['DAY'] = df['DATE'].dt.day

df['MONTH_SIN'] = np.sin(2 * np.pi * df['MONTH'] / 12)
df['MONTH_COS'] = np.cos(2 * np.pi * df['MONTH'] / 12)
df['DOY_SIN'] = np.sin(2 * np.pi * df['DOY'] / 365)
df['DOY_COS'] = np.cos(2 * np.pi * df['DOY'] / 365)

def get_season(month):
    if month in [11, 12, 1, 2, 3]:
        return 1   # Wet season
    elif month in [5, 6, 7, 8, 9]:
        return 2   # Dry season
    else:
        return 0   # Transition (Apr, Oct)

df['SEASON'] = df['MONTH'].apply(get_season)
print("           Added: MONTH, DAY, MONTH_SIN/COS, DOY_SIN/COS, SEASON")

print("\n" + "=" * 60)
print("DATA CLEANING SUMMARY (for report)")
print("=" * 60)

print(f"""
  Handling Missing Values:
    • Replaced NASA's -999 sentinel values with NaN
    • Dropped ALLSKY_SFC_SW_DNI column (19.6% missing, 1995–2001)
    • ALLSKY_SFC_SW_DWN retained as equivalent feature with 0% missing
    • No other columns had missing values

  Outlier Detection and Removal:
    • Method: IQR analysis + domain knowledge
    • Extreme outliers (>100 mm/day): {n_extreme} rows REMOVED
      - These values were 3–7× larger than any other reading in 30 years
      - Both occurred in Dec 2023, likely sensor malfunction
    • Moderate outliers: Capped at 99th percentile ({p99_clean:.2f} mm)
      - {n_capped} values winsorized
      - Preserves data volume while reducing tail influence
    • Physical sanity check: All feature values within plausible ranges

  Data Normalization/Standardization:
    • StandardScaler (Z-score) will be applied in Phase 3 for models
      that require it (KNN, SVR, Neural Network)
    • Tree-based models (RF, XGBoost, LightGBM) use raw values

  Feature Engineering:
    • Cyclical time encoding: MONTH_SIN/COS, DOY_SIN/COS
    • Season categorical: Wet (Nov–Mar), Dry (Jun–Sep), Transition (Apr, Oct)
""")

print("=" * 60)
print("GENERATING CLIMATOLOGY (historical daily averages)")
print("=" * 60)
df_train_period = df[df['YEAR'] <= 2020]

WEATHER_FEATURES = [
    'ALLSKY_SFC_SW_DWN', 'T2M', 'T2MDEW', 'T2MWET',
    'T2M_MAX', 'T2M_MIN', 'RH2M', 'QV2M', 'WS2M', 'GWETTOP'
]

climatology = df_train_period.groupby('DOY')[WEATHER_FEATURES].mean()
climatology.index.name = 'DOY'

clim_path = os.path.join(DATA_DIR, 'climatology.csv')
climatology.to_csv(clim_path)
print(f"  ✅ Climatology saved: {clim_path}")
print(f"     {len(climatology)} days × {len(WEATHER_FEATURES)} features")
print(f"     Based on training period: 1995–2020 ({len(df_train_period)} days)")

print("\n" + "=" * 60)
print("CLEANED DATASET SUMMARY")
print("=" * 60)

print(f"  Original rows:  {rows_before}")
print(f"  Cleaned rows:   {df.shape[0]} (removed {rows_before - df.shape[0]})")
print(f"  Columns:        {df.shape[1]}")
print(f"  Features:       {list(df.columns)}")
print(f"  Year range:     {df['YEAR'].min()} – {df['YEAR'].max()}")
print(f"  Missing values: {df.isna().sum().sum()}")
print(f"  Rainfall range: {df['PRECTOTCORR'].min():.2f} – {df['PRECTOTCORR'].max():.2f} mm")

print(f"\n  Training/Testing (1995–2020): {df[df['YEAR'] <= 2020].shape[0]} rows")
print(f"  Unseen / Prediction (2021–2025): {df[df['YEAR'] >= 2021].shape[0]} rows")

cleaned_path = os.path.join(DATA_DIR, 'bali_cleaned.csv')
df.to_csv(cleaned_path, index=False)
print(f"\n✅ Cleaned dataset saved: {cleaned_path}")

print("\n" + "=" * 60)
print("PHASE 1 COMPLETE — Run phase2_features.py next!")
print("=" * 60)