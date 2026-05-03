import pandas as pd
import numpy as np
import pickle
import os
import warnings
warnings.filterwarnings('ignore')
from datetime import datetime, timedelta

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, '..', 'data')


def load_predictor():
    """Load model, scaler, and climatology."""
    with open(os.path.join(DATA_DIR, 'best_model.pkl'), 'rb') as f:
        best = pickle.load(f)

    climatology = pd.read_csv(os.path.join(DATA_DIR, 'climatology.csv'), index_col='DOY')

    return {
        'model': best['model'],
        'scaler': best['scaler'],
        'use_scaled': best['use_scaled'],
        'features': best['feature_names'],
        'model_name': best['model_name'],
        'climatology': climatology,
        'lag_features': best.get('lag_features', []),
        'base_features': best.get('base_features', best['feature_names']),
    }


def _get_climatology_row(doy, climatology):
    """Get climatology row for a day-of-year, with fallback."""
    if doy > 365 and doy not in climatology.index:
        doy = 365
    if doy in climatology.index:
        return climatology.loc[doy]
    nearest = climatology.index[np.argmin(np.abs(climatology.index - doy))]
    return climatology.loc[nearest]


def _get_time_features(date):
    """Compute cyclical time features for a date."""
    if isinstance(date, str):
        date = pd.Timestamp(date)

    doy = date.timetuple().tm_yday
    month = date.month

    month_sin = np.sin(2 * np.pi * month / 12)
    month_cos = np.cos(2 * np.pi * month / 12)
    doy_sin = np.sin(2 * np.pi * doy / 365)
    doy_cos = np.cos(2 * np.pi * doy / 365)

    if month in [11, 12, 1, 2, 3]:
        season = 1  # Wet
    elif month in [5, 6, 7, 8, 9]:
        season = 2  # Dry
    else:
        season = 0  # Transition

    return {
        'MONTH_SIN': month_sin,
        'MONTH_COS': month_cos,
        'DOY_SIN': doy_sin,
        'DOY_COS': doy_cos,
        'SEASON': season,
    }


def _get_climatology_rain(doy, climatology):
    """Get average rainfall for a DOY. Estimate from RH2M if not available."""
    row = _get_climatology_row(doy, climatology)
    if 'PRECTOTCORR' in row.index:
        return row['PRECTOTCORR']
    rh = row.get('RH2M', 75)
    if rh > 83:
        return 8.0
    elif rh > 75:
        return 4.0
    else:
        return 1.5


def estimate_features_for_date(date, climatology, lag_values=None, lag_features=None):
    if isinstance(date, str):
        date = pd.Timestamp(date)

    doy = date.timetuple().tm_yday
    row = _get_climatology_row(doy, climatology)

    features = {}
    for col in row.index:
        features[col] = row[col]

    features.update(_get_time_features(date))

    if lag_features:
        if lag_values:
            for lf in lag_features:
                features[lf] = lag_values.get(lf, 0.0)
        else:
            for lf in lag_features:
                if 'RAIN_LAG' in lf:
                    lag_days = int(lf.replace('RAIN_LAG', ''))
                    prev_doy = doy - lag_days
                    if prev_doy < 1:
                        prev_doy += 365
                    features[lf] = _get_climatology_rain(prev_doy, climatology)
                elif 'RAIN_ROLL3' in lf:
                    vals = [_get_climatology_rain((doy - d - 1) % 365 + 1, climatology) for d in range(3)]
                    features[lf] = np.mean(vals)
                elif 'RAIN_ROLL7' in lf:
                    vals = [_get_climatology_rain((doy - d - 1) % 365 + 1, climatology) for d in range(7)]
                    features[lf] = np.mean(vals)
                elif 'RH2M_LAG1' in lf:
                    prev_doy = doy - 1 if doy > 1 else 365
                    features[lf] = _get_climatology_row(prev_doy, climatology).get('RH2M', 75)
                elif 'GWETTOP_LAG1' in lf:
                    prev_doy = doy - 1 if doy > 1 else 365
                    features[lf] = _get_climatology_row(prev_doy, climatology).get('GWETTOP', 0.7)
                else:
                    features[lf] = 0.0

    return features


def predict_date(date, predictor_data):
    lag_features = predictor_data.get('lag_features', [])
    features = estimate_features_for_date(
        date, predictor_data['climatology'],
        lag_values=None, lag_features=lag_features
    )
    feature_names = predictor_data['features']

    input_df = pd.DataFrame([[features[f] for f in feature_names]], columns=feature_names)

    if predictor_data['use_scaled']:
        input_df = pd.DataFrame(
            predictor_data['scaler'].transform(input_df),
            columns=feature_names
        )

    prediction = max(0, predictor_data['model'].predict(input_df)[0])

    return {
        'date': pd.Timestamp(date) if isinstance(date, str) else date,
        'predicted_rainfall_mm': prediction,
        'features': features,
        'season': {0: 'Transition', 1: 'Wet', 2: 'Dry'}[features['SEASON']],
    }


def predict_date_range(start_date, end_date, predictor_data):
    dates = pd.date_range(start=start_date, end=end_date, freq='D')
    lag_features = predictor_data.get('lag_features', [])
    feature_names = predictor_data['features']
    results = []

    recent_predictions = []
    recent_rh = []
    recent_gwettop = []

    for date in dates:
        # Build lag values from previous predictions
        lag_values = {}
        if lag_features and recent_predictions:
            for lf in lag_features:
                if lf == 'RAIN_LAG1' and len(recent_predictions) >= 1:
                    lag_values[lf] = recent_predictions[-1]
                elif lf == 'RAIN_LAG2' and len(recent_predictions) >= 2:
                    lag_values[lf] = recent_predictions[-2]
                elif lf == 'RAIN_LAG3' and len(recent_predictions) >= 3:
                    lag_values[lf] = recent_predictions[-3]
                elif lf == 'RAIN_ROLL3' and len(recent_predictions) >= 3:
                    lag_values[lf] = np.mean(recent_predictions[-3:])
                elif lf == 'RAIN_ROLL7' and len(recent_predictions) >= 7:
                    lag_values[lf] = np.mean(recent_predictions[-7:])
                elif lf == 'RH2M_LAG1' and recent_rh:
                    lag_values[lf] = recent_rh[-1]
                elif lf == 'GWETTOP_LAG1' and recent_gwettop:
                    lag_values[lf] = recent_gwettop[-1]

        features = estimate_features_for_date(
            date, predictor_data['climatology'],
            lag_values=lag_values if lag_values else None,
            lag_features=lag_features
        )

        input_df = pd.DataFrame([[features[f] for f in feature_names]], columns=feature_names)
        if predictor_data['use_scaled']:
            input_df = pd.DataFrame(
                predictor_data['scaler'].transform(input_df),
                columns=feature_names
            )
        prediction = max(0, predictor_data['model'].predict(input_df)[0])

        recent_predictions.append(prediction)
        if len(recent_predictions) > 10:
            recent_predictions = recent_predictions[-10:]
        recent_rh.append(features.get('RH2M', 75))
        recent_gwettop.append(features.get('GWETTOP', 0.7))
        if len(recent_rh) > 5:
            recent_rh = recent_rh[-5:]
            recent_gwettop = recent_gwettop[-5:]

        results.append({
            'Date': pd.Timestamp(date),
            'Predicted_Rainfall_mm': prediction,
            'Season': {0: 'Transition', 1: 'Wet', 2: 'Dry'}[features['SEASON']],
            'Temperature': features.get('T2M_MAX', features.get('T2M', 28)),
            'Humidity': features.get('RH2M', 75),
            'Soil_Wetness': features.get('GWETTOP', 0.7),
        })

    return pd.DataFrame(results)


if __name__ == "__main__":
    print("Loading predictor...")
    pred = load_predictor()
    print(f"Model: {pred['model_name']}")
    print(f"Features ({len(pred['features'])}): {pred['features']}")
    print(f"Lag features: {pred.get('lag_features', 'None')}")

    print("\n--- Testing future predictions ---\n")

    test_dates = ['2026-01-15', '2026-07-15', '2026-12-25', '2027-03-01', '2030-06-01']
    for d in test_dates:
        result = predict_date(d, pred)
        print(f"  {d} ({result['season']:>10}): "
              f"{result['predicted_rainfall_mm']:.2f} mm  "
              f"[T_max={result['features'].get('T2M_MAX', 0):.1f}°C  "
              f"RH={result['features'].get('RH2M', 0):.0f}%]")

    print("\n--- Monthly forecast for 2026 (recursive) ---\n")
    df = predict_date_range('2026-01-01', '2026-12-31', pred)
    monthly = df.groupby(df['Date'].dt.month)['Predicted_Rainfall_mm'].agg(['sum', 'mean']).round(1)
    monthly.columns = ['Total (mm)', 'Avg/day (mm)']
    monthly.index.name = 'Month'
    print(monthly)
    print(f"\n  Total annual prediction for 2026: {df['Predicted_Rainfall_mm'].sum():.0f} mm")