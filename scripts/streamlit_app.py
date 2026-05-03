import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import pickle
import os


st.set_page_config(
    page_title="🌧️ Bali Rainfall Predictor",
    page_icon="🌧️",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, '..', 'data')
OUTPUT_DIR = os.path.join(BASE_DIR, '..', 'outputs')

@st.cache_data
def load_data():
    df = pd.read_csv(os.path.join(DATA_DIR, 'bali_cleaned.csv'), parse_dates=['DATE'])
    return df

@st.cache_resource
def load_models():
    with open(os.path.join(DATA_DIR, 'best_model.pkl'), 'rb') as f:
        best = pickle.load(f)
    with open(os.path.join(DATA_DIR, 'all_models.pkl'), 'rb') as f:
        all_m = pickle.load(f)
    predictor_path = os.path.join(DATA_DIR, 'rainfall_predictor.pkl')
    with open(predictor_path, 'rb') as f:
        predictor = pickle.load(f)
    return best, all_m, predictor

df = load_data()
best_model_data, all_models_data, predictor = load_models()

st.sidebar.title("🌧️ Bali Rainfall")
st.sidebar.markdown("**Course:** BCV605A")
st.sidebar.markdown("**Project:** ML Rainfall Prediction")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigate",
    ["🏠 Overview", "📊 EDA", "🔬 Feature Analysis",
     "🤖 Model Comparison", "🔮 Predictions", "⚡ Live Predictor",
     "🔭 Future Forecast", "🗺️ Bali Weather Map",
     "🌊 Water Harvesting", "📈 Climate Trends"]
)

st.sidebar.markdown("---")
st.sidebar.markdown("**Dataset:** NASA POWER")
st.sidebar.markdown("**Location:** Bali, Indonesia")
st.sidebar.markdown("**Period:** 1995–2025")
st.sidebar.markdown(f"**Best Model:** {best_model_data['model_name']}")

if page == "🏠 Overview":
    st.title("🌧️ Rainfall Prediction Using Machine Learning")
    st.subheader("Bali, Indonesia — NASA POWER Daily Data (1995–2025)")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Records", f"{len(df):,}")
    col2.metric("Features", "11")
    col3.metric("Models Trained", "19")
    col4.metric("Best R² (Test)", f"{best_model_data['metrics']['R² (Test)']:.4f}")

    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### 📋 Project Pipeline")
        st.markdown("""
        1. **Data Collection** — NASA POWER API (1995–2025)
        2. **Data Cleaning** — Handle missing values, outlier removal & capping
        3. **Feature Ranking** — Correlation, Mutual Info, RF Importance
        4. **Feature Selection** — Dropped 4 weak/redundant features (15 → 11)
        5. **PCA Analysis** — Dimensionality reduction (11 → 5 components)
        6. **Model Training** — 19 ML models with year-wise split + hyperparameter tuning
        7. **Prediction** — Forecast 2021–2025 with best model
        8. **Visualization** — This dashboard + ASCII weather animator
        """)

    with col2:
        st.markdown("### 📊 Dataset Summary")
        st.dataframe(df.describe().round(2), use_container_width=True)

    # Quick rainfall overview
    st.markdown("### 🌧️ Annual Rainfall Trend")
    yearly = df.groupby('YEAR')['PRECTOTCORR'].sum().reset_index()
    fig = px.bar(yearly, x='YEAR', y='PRECTOTCORR',
                 color='PRECTOTCORR', color_continuous_scale='Blues',
                 labels={'PRECTOTCORR': 'Total Rainfall (mm)', 'YEAR': 'Year'})
    fig.add_hline(y=yearly['PRECTOTCORR'].mean(), line_dash="dash", line_color="red",
                  annotation_text=f"Average: {yearly['PRECTOTCORR'].mean():.0f} mm")
    fig.update_layout(height=400)
    st.plotly_chart(fig, use_container_width=True)

elif page == "📊 EDA":
    st.title("📊 Exploratory Data Analysis")

    tab1, tab2, tab3 = st.tabs(["Rainfall Patterns", "Feature Distributions", "Correlations"])

    with tab1:
        # Monthly rainfall pattern
        st.subheader("Monthly Rainfall Pattern (Bali Seasons)")
        monthly = df.groupby('MONTH')['PRECTOTCORR'].agg(['mean', 'std']).reset_index()
        fig = go.Figure()
        colors = ['#1565C0' if m in [11, 12, 1, 2, 3] else '#FF8F00' if m in [6, 7, 8, 9] else '#66BB6A'
                  for m in monthly['MONTH']]
        fig.add_trace(go.Bar(x=monthly['MONTH'], y=monthly['mean'],
                             marker_color=colors, name='Mean Rainfall',
                             error_y=dict(type='data', array=monthly['std'], visible=True)))
        fig.update_layout(xaxis_title='Month', yaxis_title='Rainfall (mm/day)',
                         xaxis=dict(ticktext=['Jan','Feb','Mar','Apr','May','Jun',
                                              'Jul','Aug','Sep','Oct','Nov','Dec'],
                                   tickvals=list(range(1, 13))),
                         height=450)
        st.plotly_chart(fig, use_container_width=True)

        # Time series with range slider
        st.subheader("Interactive Time Series")
        fig = px.line(df, x='DATE', y='PRECTOTCORR', labels={'PRECTOTCORR': 'Rainfall (mm)'})
        fig.update_layout(xaxis=dict(rangeslider=dict(visible=True)), height=400)
        fig.update_traces(line=dict(width=0.5))
        st.plotly_chart(fig, use_container_width=True)

    with tab2:
        st.subheader("Feature Distributions")
        feature = st.selectbox("Select feature",
                               ['PRECTOTCORR', 'T2M_MAX', 'RH2M', 'GWETTOP',
                                'ALLSKY_SFC_SW_DWN', 'T2MDEW', 'T2MWET'])
        fig = px.histogram(df, x=feature, nbins=80, color_discrete_sequence=['#1565C0'],
                          marginal='box')
        fig.update_layout(height=450)
        st.plotly_chart(fig, use_container_width=True)

    with tab3:
        st.subheader("Feature Correlation Matrix")
        features = ['ALLSKY_SFC_SW_DWN', 'T2MDEW', 'T2MWET', 'T2M_MAX',
                    'PRECTOTCORR', 'RH2M', 'GWETTOP']
        corr = df[features].corr()
        fig = px.imshow(corr, text_auto='.2f', color_continuous_scale='RdBu_r',
                       zmin=-1, zmax=1, aspect='auto')
        fig.update_layout(height=600)
        st.plotly_chart(fig, use_container_width=True)

elif page == "🔬 Feature Analysis":
    st.title("🔬 Feature Ranking & PCA")

    ranking_path = os.path.join(DATA_DIR, 'feature_rankings.csv')
    if os.path.exists(ranking_path):
        rankings = pd.read_csv(ranking_path, index_col=0)

        st.subheader("Combined Feature Ranking")
        fig = px.bar(rankings.sort_values('Average_Score', ascending=True),
                     y=rankings.sort_values('Average_Score', ascending=True).index,
                     x='Average_Score', orientation='h',
                     color='Average_Score', color_continuous_scale='Viridis',
                     labels={'Average_Score': 'Importance Score', 'index': 'Feature'})
        fig.update_layout(height=500)
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Ranking Breakdown by Method")
        fig = go.Figure()
        for col in ['Correlation', 'Mutual_Info', 'RF_Importance']:
            sorted_r = rankings.sort_values('Average_Score', ascending=True)
            fig.add_trace(go.Bar(y=sorted_r.index, x=sorted_r[col],
                                name=col, orientation='h'))
        fig.update_layout(barmode='group', height=500,
                         xaxis_title='Normalized Score', yaxis_title='Feature')
        st.plotly_chart(fig, use_container_width=True)

    pca_path = os.path.join(DATA_DIR, 'pca_data.pkl')
    if os.path.exists(pca_path):
        with open(pca_path, 'rb') as f:
            pca_data = pickle.load(f)

        st.subheader("PCA — Explained Variance")
        ev = pca_data['explained_variance']
        cum_ev = np.cumsum(ev)
        fig = go.Figure()
        fig.add_trace(go.Bar(x=list(range(1, len(ev)+1)), y=ev*100,
                             name='Individual', marker_color='#5C6BC0'))
        fig.add_trace(go.Scatter(x=list(range(1, len(ev)+1)), y=cum_ev*100,
                                mode='lines+markers', name='Cumulative',
                                line=dict(color='red', width=2)))
        fig.add_hline(y=95, line_dash="dash", line_color="green",
                      annotation_text="95% threshold")
        fig.update_layout(xaxis_title='Principal Component',
                         yaxis_title='Explained Variance (%)', height=400)
        st.plotly_chart(fig, use_container_width=True)

        st.info(f"**{pca_data['n_components']} components** capture 95% of variance "
                f"(reduced from {len(pca_data.get('final_features', pca_data.get('feature_names', [])))} features)")

elif page == "🤖 Model Comparison":
    st.title("🤖 Model Comparison")

    results = all_models_data['results']
    results_df = pd.DataFrame(results).T

    # Metric selector
    col1, col2 = st.columns([1, 3])
    with col1:
        metric = st.radio("Select Metric",
                          ['R² (Test)', 'RMSE (Test)', 'MAE (Test)', 'MSE (Test)'])

    with col2:
        sorted_df = results_df.sort_values(metric, ascending=(metric != 'R² (Test)'))
        best = sorted_df.index[0] if metric != 'R² (Test)' else sorted_df.index[-1]

        fig = go.Figure()
        colors = ['#2E7D32' if name == best else '#90CAF9' for name in sorted_df.index]
        fig.add_trace(go.Bar(x=sorted_df.index, y=sorted_df[metric],
                             marker_color=colors, text=sorted_df[metric].round(4),
                             textposition='auto'))
        fig.update_layout(title=f'{metric} by Model', height=450,
                         yaxis_title=metric)
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Full Comparison Table")
    display_cols = ['R² (Train)', 'R² (Test)', 'RMSE (Train)', 'RMSE (Test)',
                    'MAE (Train)', 'MAE (Test)', 'MSE (Train)', 'MSE (Test)']
    st.dataframe(results_df[display_cols].round(4).style.highlight_max(
        subset=['R² (Test)'], color='#C8E6C9').highlight_min(
        subset=['RMSE (Test)', 'MAE (Test)'], color='#C8E6C9'),
        use_container_width=True)

    st.subheader("Overfitting Analysis (Train vs Test R²)")
    fig = go.Figure()
    fig.add_trace(go.Bar(x=results_df.index, y=results_df['R² (Train)'],
                         name='Train R²', marker_color='#90CAF9'))
    fig.add_trace(go.Bar(x=results_df.index, y=results_df['R² (Test)'],
                         name='Test R²', marker_color='#1565C0'))
    fig.update_layout(barmode='group', height=400,
                     yaxis_title='R² Score', yaxis_range=[0, 1.05])
    st.plotly_chart(fig, use_container_width=True)


elif page == "🔮 Predictions":
    st.title("🔮 Predictions on Unseen Data (2021-2025)")

    model = best_model_data['model']
    scaler = best_model_data['scaler']
    use_scaled = best_model_data['use_scaled']
    features = best_model_data['feature_names']
    bmd_lag_features = best_model_data.get('lag_features', [])

    # Recompute lag features if needed
    df_sorted = df.sort_values('DATE').reset_index(drop=True)
    if bmd_lag_features and bmd_lag_features[0] not in df_sorted.columns:
        df_sorted['RAIN_LAG1'] = df_sorted['PRECTOTCORR'].shift(1)
        df_sorted['RAIN_LAG2'] = df_sorted['PRECTOTCORR'].shift(2)
        df_sorted['RAIN_LAG3'] = df_sorted['PRECTOTCORR'].shift(3)
        df_sorted['RAIN_ROLL3'] = df_sorted['PRECTOTCORR'].rolling(3).mean().shift(1)
        df_sorted['RAIN_ROLL7'] = df_sorted['PRECTOTCORR'].rolling(7).mean().shift(1)
        df_sorted['RH2M_LAG1'] = df_sorted['RH2M'].shift(1)
        df_sorted['GWETTOP_LAG1'] = df_sorted['GWETTOP'].shift(1)
        df_sorted = df_sorted.dropna(subset=bmd_lag_features)

    df_unseen = df_sorted[df_sorted['YEAR'].between(2021, 2025)].copy()
    X_unseen = df_unseen[features]

    if use_scaled:
        X_input = scaler.transform(X_unseen)
    else:
        X_input = X_unseen.values

    y_actual = df_unseen['PRECTOTCORR'].values
    y_pred = np.clip(model.predict(X_input), 0, None)
    df_unseen['Predicted'] = y_pred

    # Metrics
    r2 = r2_score(y_actual, y_pred)
    rmse = np.sqrt(mean_squared_error(y_actual, y_pred))
    mae = mean_absolute_error(y_actual, y_pred)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("R² Score", f"{r2:.4f}")
    col2.metric("RMSE", f"{rmse:.2f} mm")
    col3.metric("MAE", f"{mae:.2f} mm")
    col4.metric("Model", best_model_data['model_name'])

    # Year selector
    year_select = st.slider("Select Year", 2021, 2025, (2021, 2025))
    mask = df_unseen['YEAR'].between(year_select[0], year_select[1])
    df_view = df_unseen[mask]

    # Time series
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df_view['DATE'], y=df_view['PRECTOTCORR'],
                             mode='lines', name='Actual', line=dict(color='#1565C0', width=0.8),
                             opacity=0.7))
    fig.add_trace(go.Scatter(x=df_view['DATE'], y=df_view['Predicted'],
                             mode='lines', name='Predicted', line=dict(color='#E53935', width=0.8),
                             opacity=0.7))
    fig.update_layout(title='Daily Rainfall: Actual vs Predicted',
                     xaxis_title='Date', yaxis_title='Rainfall (mm)',
                     height=450, hovermode='x unified')
    st.plotly_chart(fig, use_container_width=True)

    # Scatter
    col1, col2 = st.columns(2)
    with col1:
        fig = px.scatter(df_view, x='PRECTOTCORR', y='Predicted',
                        color='YEAR', labels={'PRECTOTCORR': 'Actual (mm)', 'Predicted': 'Predicted (mm)'},
                        title='Predicted vs Actual')
        fig.add_shape(type='line', x0=0, y0=0, x1=80, y1=80,
                     line=dict(color='red', dash='dash'))
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        # Monthly comparison
        monthly = df_view.groupby(df_view['DATE'].dt.to_period('M')).agg(
            Actual=('PRECTOTCORR', 'sum'), Predicted=('Predicted', 'sum')
        ).reset_index()
        monthly['DATE'] = monthly['DATE'].astype(str)
        fig = go.Figure()
        fig.add_trace(go.Bar(x=monthly['DATE'], y=monthly['Actual'], name='Actual', marker_color='#1565C0'))
        fig.add_trace(go.Bar(x=monthly['DATE'], y=monthly['Predicted'], name='Predicted', marker_color='#E53935'))
        fig.update_layout(barmode='group', title='Monthly Totals', height=400,
                         xaxis=dict(tickangle=45))
        st.plotly_chart(fig, use_container_width=True)

elif page == "⚡ Live Predictor":
    st.title("⚡ Live Rainfall Predictor")
    st.markdown("Enter weather conditions to predict rainfall. "
                "This uses the trained **pickle model** as required by the project template.")

    model = predictor['model']
    scaler = predictor['scaler']
    use_scaled = predictor['use_scaled']
    features = predictor['feature_names']
    descriptions = predictor.get('feature_descriptions', {})
    has_lag = bool(predictor.get('lag_features', []))

    st.markdown("### Enter Weather Features")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("**☀️ Solar & Temperature**")
        solar = st.slider("Solar Irradiance (MJ/m²/day)", 4.0, 28.0, 18.0, 0.5)
        t2m_max = st.slider("Max Temperature (°C)", 25.0, 37.0, 30.0, 0.1)
        t2m_dew = st.slider("Dew Point (°C)", 14.0, 27.0, 24.0, 0.1)

    with col2:
        st.markdown("**💧 Moisture**")
        t2m_wet = st.slider("Wet Bulb Temp (°C)", 21.0, 28.0, 26.0, 0.1)
        rh2m = st.slider("Relative Humidity (%)", 45.0, 95.0, 80.0, 0.5)
        gwettop = st.slider("Soil Wetness (0-1)", 0.1, 1.0, 0.7, 0.01)

    with col3:
        st.markdown("**📅 Time**")
        month = st.slider("Month", 1, 12, 1)
        day_of_year = st.slider("Day of Year", 1, 365, 1)

        # Calculate cyclical encodings
        month_sin = np.sin(2 * np.pi * month / 12)
        month_cos = np.cos(2 * np.pi * month / 12)
        doy_sin = np.sin(2 * np.pi * day_of_year / 365)
        doy_cos = np.cos(2 * np.pi * day_of_year / 365)

        if month in [11, 12, 1, 2, 3]:
            season = 1
            season_name = "🌧️ Wet Season"
        elif month in [5, 6, 7, 8, 9]:
            season = 2
            season_name = "☀️ Dry Season"
        else:
            season = 0
            season_name = "🔄 Transition"

        st.info(f"**Season:** {season_name}")

    # Lag features (if model uses them)
    if has_lag:
        st.markdown("### 📊 Recent Weather History (Lag Features)")
        st.caption("These capture what happened in the previous days — "
                   "key for prediction accuracy.")
        lag_col1, lag_col2, lag_col3 = st.columns(3)
        with lag_col1:
            rain_lag1 = st.slider("Yesterday's Rainfall (mm)", 0.0, 35.0, 5.0, 0.5)
            rain_lag2 = st.slider("2 Days Ago Rainfall (mm)", 0.0, 35.0, 3.0, 0.5)
            rain_lag3 = st.slider("3 Days Ago Rainfall (mm)", 0.0, 35.0, 4.0, 0.5)
        with lag_col2:
            rain_roll3 = st.slider("3-Day Avg Rainfall (mm)", 0.0, 30.0, 4.0, 0.5)
            rain_roll7 = st.slider("7-Day Avg Rainfall (mm)", 0.0, 25.0, 3.5, 0.5)
        with lag_col3:
            rh2m_lag1 = st.slider("Yesterday's Humidity (%)", 45.0, 95.0, 78.0, 0.5)
            gwettop_lag1 = st.slider("Yesterday's Soil Wetness", 0.1, 1.0, 0.65, 0.01)

    st.markdown("---")
    if st.button("🌧️ Predict Rainfall", type="primary", use_container_width=True):
        feature_values = {
            'ALLSKY_SFC_SW_DWN': solar,
            'T2MDEW': t2m_dew,
            'T2MWET': t2m_wet,
            'T2M_MAX': t2m_max,
            'RH2M': rh2m,
            'GWETTOP': gwettop,
            'MONTH_SIN': month_sin,
            'MONTH_COS': month_cos,
            'DOY_SIN': doy_sin,
            'DOY_COS': doy_cos,
            'SEASON': season,
        }
        if has_lag:
            feature_values.update({
                'RAIN_LAG1': rain_lag1,
                'RAIN_LAG2': rain_lag2,
                'RAIN_LAG3': rain_lag3,
                'RAIN_ROLL3': rain_roll3,
                'RAIN_ROLL7': rain_roll7,
                'RH2M_LAG1': rh2m_lag1,
                'GWETTOP_LAG1': gwettop_lag1,
            })

        input_values = np.array([[feature_values[f] for f in features]])

        if use_scaled:
            input_values = scaler.transform(input_values)

        prediction = max(0, model.predict(input_values)[0])

        st.markdown("---")
        col1, col2, col3 = st.columns([1, 2, 1])
        with col2:
            if prediction > 20:
                st.markdown("## 🌧️🌧️🌧️ Heavy Rain!")
            elif prediction > 5:
                st.markdown("## 🌦️ Moderate Rain")
            elif prediction > 1:
                st.markdown("## 🌤️ Light Rain")
            else:
                st.markdown("## ☀️ Dry / No Rain")

            st.metric("Predicted Rainfall", f"{prediction:.2f} mm/day")

            # Context
            avg_rain = df['PRECTOTCORR'].mean()
            if prediction > avg_rain:
                st.caption(f"⬆️ Above average ({avg_rain:.1f} mm/day)")
            else:
                st.caption(f"⬇️ Below average ({avg_rain:.1f} mm/day)")

elif page == "🔭 Future Forecast":
    st.title("🔭 Future Rainfall Forecast")
    st.markdown("Predict rainfall for **any future date** — even years from now. "
                "The model uses historical climate averages (climatology) to estimate "
                "what weather conditions would typically look like on that day, "
                "then predicts rainfall from those conditions.")

    from future_predictor import load_predictor, predict_date, predict_date_range
    fp = load_predictor()

    tab1, tab2 = st.tabs(["📅 Single Date", "📆 Date Range / Annual Forecast"])

    with tab1:
        st.subheader("Predict a Single Date")
        col1, col2 = st.columns(2)
        with col1:
            future_date = st.date_input("Pick any date",
                                         value=pd.Timestamp('2026-06-15'),
                                         min_value=pd.Timestamp('2026-01-01'),
                                         max_value=pd.Timestamp('2050-12-31'))
        with col2:
            if st.button("🌧️ Predict", type="primary", use_container_width=True):
                result = predict_date(str(future_date), fp)
                rain = result['predicted_rainfall_mm']
                season = result['season']
                temp = result['features']['T2M_MAX']
                rh = result['features']['RH2M']

                if rain > 20:
                    icon = "⛈️"
                elif rain > 10:
                    icon = "🌧️"
                elif rain > 5:
                    icon = "🌦️"
                elif rain > 1:
                    icon = "🌤️"
                else:
                    icon = "☀️"

                st.markdown(f"### {icon} {future_date.strftime('%A, %B %d, %Y')}")
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Predicted Rainfall", f"{rain:.2f} mm")
                c2.metric("Season", season)
                c3.metric("Avg Max Temp", f"{temp:.1f}°C")
                c4.metric("Avg Humidity", f"{rh:.0f}%")

    with tab2:
        st.subheader("Annual / Range Forecast")
        col1, col2 = st.columns(2)
        with col1:
            forecast_year = st.number_input("Forecast Year", 2026, 2050, 2026)
        with col2:
            if st.button("📊 Generate Annual Forecast", type="primary", use_container_width=True):
                with st.spinner("Generating 365 daily predictions..."):
                    forecast_df = predict_date_range(
                        f'{forecast_year}-01-01', f'{forecast_year}-12-31', fp
                    )

                st.success(f"Total predicted rainfall for {forecast_year}: "
                          f"**{forecast_df['Predicted_Rainfall_mm'].sum():.0f} mm**")

                # Monthly summary
                forecast_df['Month'] = forecast_df['Date'].dt.month
                monthly = forecast_df.groupby('Month')['Predicted_Rainfall_mm'].agg(['sum', 'mean']).round(1)
                monthly.columns = ['Total (mm)', 'Avg/day (mm)']

                # Plot
                fig = go.Figure()
                month_names = ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec']
                colors = ['#1565C0' if m in [11, 12, 1, 2, 3] else '#FF8F00' if m in [6, 7, 8, 9] else '#66BB6A'
                          for m in range(1, 13)]
                fig.add_trace(go.Bar(x=month_names, y=monthly['Total (mm)'].values,
                                     marker_color=colors, name='Predicted Total'))
                fig.update_layout(title=f'Monthly Rainfall Forecast — {forecast_year}',
                                 yaxis_title='Total Rainfall (mm)', height=450)
                st.plotly_chart(fig, use_container_width=True)

                # Daily time series
                fig2 = go.Figure()
                fig2.add_trace(go.Scatter(x=forecast_df['Date'], y=forecast_df['Predicted_Rainfall_mm'],
                                          mode='lines', line=dict(color='#1565C0', width=0.8),
                                          fill='tozeroy', fillcolor='rgba(21,101,192,0.2)'))
                fig2.update_layout(title=f'Daily Forecast — {forecast_year}',
                                  xaxis_title='Date', yaxis_title='Predicted Rainfall (mm)',
                                  height=350)
                st.plotly_chart(fig2, use_container_width=True)

                # Table
                st.dataframe(monthly, use_container_width=True)

elif page == "🗺️ Bali Weather Map":
    st.title("🗺️ Bali Weather Map")
    st.markdown("Interactive map showing predicted weather conditions across Bali. "
                "Select a date to see the rainfall overlay.")

    import folium
    from streamlit_folium import st_folium
    from future_predictor import load_predictor, predict_date

    fp = load_predictor()

    map_date = st.date_input("Select date", value=pd.Timestamp('2026-01-15'),
                              min_value=pd.Timestamp('1995-01-01'),
                              max_value=pd.Timestamp('2050-12-31'))

    result = predict_date(str(map_date), fp)
    rain = result['predicted_rainfall_mm']
    temp = result['features']['T2M_MAX']
    rh = result['features']['RH2M']
    season = result['season']

    # Metrics row
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("🌧️ Rainfall", f"{rain:.1f} mm")
    c2.metric("🌡️ Max Temp", f"{temp:.1f}°C")
    c3.metric("💧 Humidity", f"{rh:.0f}%")
    c4.metric("📅 Season", season)

    # Color based on rainfall
    if rain > 20:
        color = 'darkblue'
        fill_color = '#1a237e'
        opacity = 0.6
        weather_desc = "Heavy Rainfall"
    elif rain > 10:
        color = 'blue'
        fill_color = '#1565C0'
        opacity = 0.45
        weather_desc = "Moderate Rain"
    elif rain > 3:
        color = 'cadetblue'
        fill_color = '#4FC3F7'
        opacity = 0.3
        weather_desc = "Light Showers"
    elif rain > 0.5:
        color = 'lightblue'
        fill_color = '#B3E5FC'
        opacity = 0.2
        weather_desc = "Drizzle"
    else:
        color = 'orange'
        fill_color = '#FFB74D'
        opacity = 0.15
        weather_desc = "Dry / Sunny"

    m = folium.Map(location=[-8.4095, 115.1889], zoom_start=10,
                   tiles='CartoDB positron')

    folium.Circle(
        location=[-8.4095, 115.1889],
        radius=35000,
        color=color,
        fill=True,
        fill_color=fill_color,
        fill_opacity=opacity,
        popup=f"<b>{weather_desc}</b><br>"
              f"Rainfall: {rain:.1f} mm<br>"
              f"Temp: {temp:.1f}°C<br>"
              f"Humidity: {rh:.0f}%",
        tooltip=f"{weather_desc} — {rain:.1f} mm"
    ).add_to(m)

    bali_locations = [
        {"name": "Denpasar", "lat": -8.6500, "lon": 115.2167, "type": "city"},
        {"name": "Ubud", "lat": -8.5069, "lon": 115.2625, "type": "city"},
        {"name": "Kuta Beach", "lat": -8.7180, "lon": 115.1686, "type": "beach"},
        {"name": "Seminyak", "lat": -8.6914, "lon": 115.1568, "type": "beach"},
        {"name": "Uluwatu Temple", "lat": -8.8291, "lon": 115.0849, "type": "temple"},
        {"name": "Mount Agung", "lat": -8.3433, "lon": 115.5078, "type": "mountain"},
        {"name": "Tanah Lot", "lat": -8.6213, "lon": 115.0868, "type": "temple"},
        {"name": "Nusa Dua", "lat": -8.8003, "lon": 115.2336, "type": "beach"},
    ]

    icons = {
        "city": "cloud" if rain > 3 else "sun",
        "beach": "tint" if rain > 5 else "umbrella-beach" if rain > 1 else "sun",
        "temple": "cloud-rain" if rain > 10 else "cloud" if rain > 2 else "sun",
        "mountain": "cloud-showers-heavy" if rain > 15 else "cloud" if rain > 5 else "mountain",
    }
    icon_colors = {
        "city": "blue" if rain > 3 else "orange",
        "beach": "darkblue" if rain > 5 else "lightblue" if rain > 1 else "orange",
        "temple": "purple" if rain > 10 else "gray" if rain > 2 else "orange",
        "mountain": "darkblue" if rain > 15 else "gray" if rain > 5 else "green",
    }

    for loc in bali_locations:
        # Add slight variation per location
        np.random.seed(hash(loc['name']) % 10000)
        local_rain = rain * (0.7 + np.random.random() * 0.6)

        folium.Marker(
            location=[loc['lat'], loc['lon']],
            popup=f"<b>{loc['name']}</b><br>"
                  f"Est. Rainfall: {local_rain:.1f} mm<br>"
                  f"Temp: {temp:.1f}°C",
            tooltip=f"{loc['name']} — {local_rain:.1f} mm",
            icon=folium.Icon(color=icon_colors.get(loc['type'], 'blue'),
                           icon='info-sign')
        ).add_to(m)

    if rain > 2:
        np.random.seed(42)
        n_particles = min(int(rain * 3), 80)
        for _ in range(n_particles):
            lat = -8.1 + np.random.random() * (-8.85 + 8.1)
            lon = 114.4 + np.random.random() * (115.7 - 114.4)
            folium.CircleMarker(
                location=[lat, lon],
                radius=1 + np.random.random() * 2,
                color='#2196F3',
                fill=True,
                fill_opacity=0.4 + np.random.random() * 0.3,
                weight=0
            ).add_to(m)

    st_folium(m, width=None, height=500, use_container_width=True)

    # Legend
    st.markdown(f"""
    **Map Legend:** The overlay shows predicted rainfall intensity.
    Darker blue = heavier rain. Orange = dry conditions.
    Markers show estimated local rainfall at key locations.
    {'🌧️ Rain particles scattered across Bali represent active precipitation.' if rain > 2 else '☀️ Clear skies across the island.'}
    """)

elif page == "🌊 Water Harvesting":
    st.title("🌊 Rainwater Harvesting Calculator")
    st.markdown("Calculate how much rainwater you could collect from a rooftop in Bali, "
                "using ML-predicted rainfall data. This directly connects machine learning "
                "to the course objective: **Water Conservation & Rainwater Harvesting.**")

    from future_predictor import load_predictor, predict_date_range
    fp = load_predictor()

    st.markdown("### 🏠 Setup Your Rooftop")
    col1, col2, col3 = st.columns(3)
    with col1:
        roof_length = st.number_input("Roof Length (m)", 5.0, 100.0, 15.0, 0.5)
        roof_width = st.number_input("Roof Width (m)", 5.0, 100.0, 10.0, 0.5)
    with col2:
        runoff_coeff = st.slider("Runoff Coefficient", 0.5, 0.95, 0.85, 0.05,
                                  help="How much rain actually gets collected. "
                                       "0.85 is typical for concrete/tile roofs.")
        filter_eff = st.slider("Filter Efficiency", 0.7, 0.99, 0.90, 0.01,
                                help="First-flush diverter and filter losses.")
    with col3:
        tank_size = st.number_input("Tank Capacity (liters)", 500, 100000, 10000, 500)
        daily_usage = st.number_input("Daily Water Usage (liters)", 50, 2000, 500, 50)

    roof_area = roof_length * roof_width
    st.info(f"**Roof Area:** {roof_area:.0f} m² | **Effective Collection Area:** "
            f"{roof_area * runoff_coeff * filter_eff:.0f} m²")

    st.markdown("### 📅 Select Forecast Period")
    col1, col2 = st.columns(2)
    with col1:
        start_date = st.date_input("Start Date", value=pd.Timestamp('2026-01-01'))
    with col2:
        end_date = st.date_input("End Date", value=pd.Timestamp('2026-12-31'))

    if st.button("🌧️ Calculate Water Harvest", type="primary", use_container_width=True):
        with st.spinner("Predicting rainfall and calculating harvest..."):
            forecast = predict_date_range(str(start_date), str(end_date), fp)

            forecast['Harvest_Liters'] = (
                forecast['Predicted_Rainfall_mm'] * roof_area * runoff_coeff * filter_eff
            )

            # Simulate tank levels
            tank_level = 0
            tank_levels = []
            overflow_days = 0
            empty_days = 0
            total_overflow = 0

            for _, row in forecast.iterrows():
                # Add harvested water
                tank_level += row['Harvest_Liters']
                # Check overflow
                if tank_level > tank_size:
                    total_overflow += tank_level - tank_size
                    tank_level = tank_size
                    overflow_days += 1
                # Subtract daily usage
                tank_level -= daily_usage
                if tank_level < 0:
                    empty_days += 1
                    tank_level = 0
                tank_levels.append(tank_level)

            forecast['Tank_Level'] = tank_levels
            total_harvest = forecast['Harvest_Liters'].sum()
            total_demand = daily_usage * len(forecast)
            self_sufficiency = min(total_harvest / total_demand * 100, 100) if total_demand > 0 else 0

        # Results
        st.markdown("### 📊 Results")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Harvest", f"{total_harvest:,.0f} L",
                  help="Total rainwater collected over the period")
        c2.metric("Total Demand", f"{total_demand:,.0f} L")
        c3.metric("Self-Sufficiency", f"{self_sufficiency:.1f}%",
                  delta=f"{'✅ Surplus' if self_sufficiency >= 100 else '⚠️ Need backup'}")
        c4.metric("Predicted Rainfall", f"{forecast['Predicted_Rainfall_mm'].sum():.0f} mm")

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Tank Overflows", f"{overflow_days} days")
        c2.metric("Water Wasted", f"{total_overflow:,.0f} L")
        c3.metric("Tank Empty Days", f"{empty_days} days",
                  delta="Critical!" if empty_days > 30 else "OK" if empty_days < 10 else "Monitor")
        c4.metric("Avg Daily Harvest", f"{total_harvest/len(forecast):,.0f} L")

        # Tank level chart
        st.markdown("### 📈 Tank Level Over Time")
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=forecast['Date'], y=forecast['Tank_Level'],
            fill='tozeroy', fillcolor='rgba(33, 150, 243, 0.2)',
            line=dict(color='#1565C0', width=1.5),
            name='Tank Level'
        ))
        fig.add_hline(y=tank_size, line_dash="dash", line_color="red",
                      annotation_text=f"Tank Capacity: {tank_size:,} L")
        fig.add_hline(y=tank_size * 0.2, line_dash="dot", line_color="orange",
                      annotation_text="Low Level Warning (20%)")
        fig.update_layout(yaxis_title='Tank Level (liters)', height=400,
                         xaxis_title='Date')
        st.plotly_chart(fig, use_container_width=True)

        # Monthly breakdown
        st.markdown("### 📅 Monthly Breakdown")
        forecast['Month'] = forecast['Date'].dt.month
        monthly = forecast.groupby('Month').agg(
            Rainfall=('Predicted_Rainfall_mm', 'sum'),
            Harvest=('Harvest_Liters', 'sum'),
        ).round(0)
        monthly['Demand'] = daily_usage * forecast.groupby('Month').size()
        monthly['Surplus_Deficit'] = monthly['Harvest'] - monthly['Demand']

        month_names = ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec']
        fig = go.Figure()
        fig.add_trace(go.Bar(x=month_names, y=monthly['Harvest'].values,
                             name='Harvest', marker_color='#2196F3'))
        fig.add_trace(go.Bar(x=month_names, y=monthly['Demand'].values,
                             name='Demand', marker_color='#FF5722'))
        fig.update_layout(barmode='group', title='Monthly: Harvest vs Demand',
                         yaxis_title='Liters', height=400)
        st.plotly_chart(fig, use_container_width=True)

        # Recommendation
        st.markdown("### 💡 Recommendation")
        if self_sufficiency >= 100:
            st.success(f"🎉 Your {roof_area:.0f}m² rooftop with a {tank_size:,}L tank can fully "
                      f"meet your daily demand of {daily_usage}L! You're {self_sufficiency-100:.0f}% "
                      f"above self-sufficiency.")
        elif self_sufficiency >= 70:
            needed_tank = int(tank_size * (100 / self_sufficiency) * 1.2)
            st.warning(f"Your system covers {self_sufficiency:.0f}% of demand. "
                      f"Consider upgrading to a **{needed_tank:,}L tank** "
                      f"or reducing usage during dry months (Jun-Sep).")
        else:
            st.error(f"Only {self_sufficiency:.0f}% self-sufficient. "
                    f"The dry season (Jun-Sep) depletes reserves. "
                    f"Consider: larger roof area, bigger tank ({int(tank_size*2):,}L+), "
                    f"or supplementary water source for dry months.")

elif page == "📈 Climate Trends":
    st.title("📈 Climate Trend Analysis (1995–2025)")
    st.markdown("Analyzing 30 years of Bali weather data to detect climate change signals. "
                "Is the wet season getting wetter? Is the dry season shifting? "
                "These trends have direct implications for water conservation planning.")

    df_hist = df[df['YEAR'].between(1995, 2025)].copy()
    df_hist['DECADE'] = (df_hist['YEAR'] // 10) * 10

    tab1, tab2, tab3 = st.tabs(["🌧️ Rainfall Trends", "🌡️ Temperature Trends", "📊 Seasonal Shifts"])

    with tab1:
        st.subheader("Annual Rainfall Trend")

        yearly = df_hist.groupby('YEAR').agg(
            total=('PRECTOTCORR', 'sum'),
            rainy_days=('PRECTOTCORR', lambda x: (x > 1).sum()),
            mean_daily=('PRECTOTCORR', 'mean'),
            max_daily=('PRECTOTCORR', 'max'),
            heavy_days=('PRECTOTCORR', lambda x: (x > 20).sum())
        ).reset_index()

        # Trend line
        z = np.polyfit(yearly['YEAR'], yearly['total'], 1)
        trend_line = np.poly1d(z)
        trend_per_decade = z[0] * 10

        fig = go.Figure()
        fig.add_trace(go.Bar(x=yearly['YEAR'], y=yearly['total'],
                             marker_color=yearly['total'],
                             marker_colorscale='Blues', name='Annual Rainfall'))
        fig.add_trace(go.Scatter(x=yearly['YEAR'],
                                y=trend_line(yearly['YEAR']),
                                mode='lines', name=f'Trend ({trend_per_decade:+.0f} mm/decade)',
                                line=dict(color='red', width=2, dash='dash')))
        fig.update_layout(yaxis_title='Total Rainfall (mm)', height=400)
        st.plotly_chart(fig, use_container_width=True)

        if trend_per_decade > 0:
            st.info(f"📈 Bali's annual rainfall is **increasing** by approximately "
                   f"**{trend_per_decade:.0f} mm per decade**. This suggests intensifying "
                   f"monsoon patterns consistent with regional climate projections.")
        else:
            st.info(f"📉 Bali's annual rainfall is **decreasing** by approximately "
                   f"**{abs(trend_per_decade):.0f} mm per decade**.")

        # Extreme events
        st.subheader("Extreme Rainfall Events (>20mm/day)")
        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(x=yearly['YEAR'], y=yearly['heavy_days'],
                                  mode='lines+markers', name='Heavy Rain Days',
                                  line=dict(color='#E53935', width=2),
                                  marker=dict(size=8)))
        z2 = np.polyfit(yearly['YEAR'], yearly['heavy_days'], 1)
        trend2 = np.poly1d(z2)
        fig2.add_trace(go.Scatter(x=yearly['YEAR'], y=trend2(yearly['YEAR']),
                                  mode='lines', name='Trend',
                                  line=dict(color='red', dash='dash')))
        fig2.update_layout(yaxis_title='Days with >20mm rainfall', height=350)
        st.plotly_chart(fig2, use_container_width=True)

    with tab2:
        st.subheader("Temperature Trends")

        yearly_temp = df_hist.groupby('YEAR').agg(
            mean_temp=('T2M', 'mean'),
            max_temp=('T2M_MAX', 'max'),
            min_temp=('T2M_MIN', 'min'),
            mean_max=('T2M_MAX', 'mean'),
            mean_min=('T2M_MIN', 'mean'),
        ).reset_index()

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=yearly_temp['YEAR'], y=yearly_temp['mean_max'],
                                fill=None, mode='lines', name='Avg Daily Max',
                                line=dict(color='#FF5722')))
        fig.add_trace(go.Scatter(x=yearly_temp['YEAR'], y=yearly_temp['mean_min'],
                                fill='tonexty', mode='lines', name='Avg Daily Min',
                                line=dict(color='#2196F3'),
                                fillcolor='rgba(255,87,34,0.15)'))
        fig.add_trace(go.Scatter(x=yearly_temp['YEAR'], y=yearly_temp['mean_temp'],
                                mode='lines+markers', name='Mean Temperature',
                                line=dict(color='#FF9800', width=2),
                                marker=dict(size=5)))

        # Temperature trend
        z_temp = np.polyfit(yearly_temp['YEAR'], yearly_temp['mean_temp'], 1)
        temp_trend = z_temp[0] * 10
        fig.update_layout(yaxis_title='Temperature (°C)', height=400)
        st.plotly_chart(fig, use_container_width=True)

        st.info(f"🌡️ Mean temperature trend: **{temp_trend:+.2f}°C per decade**. "
               f"{'Warming detected — consistent with global climate trends.' if temp_trend > 0 else 'Slight cooling detected.'}")

        # Humidity trend
        st.subheader("Humidity Trend")
        yearly_rh = df_hist.groupby('YEAR')['RH2M'].mean().reset_index()
        fig = px.scatter(yearly_rh, x='YEAR', y='RH2M', trendline='ols',
                        labels={'RH2M': 'Avg Relative Humidity (%)'},
                        title='Annual Average Relative Humidity')
        fig.update_layout(height=350)
        st.plotly_chart(fig, use_container_width=True)

    with tab3:
        st.subheader("Seasonal Shift Analysis")
        st.markdown("Comparing seasonal rainfall patterns between decades to detect shifts.")

        # Monthly rainfall by decade
        df_hist['Month'] = df_hist['DATE'].dt.month
        decade_monthly = df_hist.groupby(['DECADE', 'Month'])['PRECTOTCORR'].mean().reset_index()

        fig = go.Figure()
        month_names = ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec']
        colors_dec = {'1990': '#90CAF9', '2000': '#42A5F5', '2010': '#1565C0', '2020': '#0D47A1'}

        for decade in sorted(decade_monthly['DECADE'].unique()):
            dec_data = decade_monthly[decade_monthly['DECADE'] == decade]
            fig.add_trace(go.Scatter(
                x=month_names, y=dec_data['PRECTOTCORR'].values,
                mode='lines+markers', name=f"{decade}s",
                line=dict(width=2),
            ))

        fig.update_layout(title='Monthly Rainfall Pattern by Decade',
                         yaxis_title='Avg Daily Rainfall (mm)',
                         height=450, hovermode='x unified')
        st.plotly_chart(fig, use_container_width=True)

        # Wet vs Dry season comparison
        st.subheader("Wet vs Dry Season Intensity")
        df_hist['Season_Type'] = df_hist['MONTH'].map(
            lambda m: 'Wet' if m in [11, 12, 1, 2, 3] else 'Dry' if m in [6, 7, 8, 9] else 'Transition'
        )
        season_yearly = df_hist.groupby(['YEAR', 'Season_Type'])['PRECTOTCORR'].mean().reset_index()

        fig = px.line(season_yearly, x='YEAR', y='PRECTOTCORR', color='Season_Type',
                     color_discrete_map={'Wet': '#1565C0', 'Dry': '#FF8F00', 'Transition': '#66BB6A'},
                     labels={'PRECTOTCORR': 'Avg Daily Rainfall (mm)'},
                     title='Seasonal Rainfall Intensity Over Time')
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)

        # Wet-dry ratio
        st.subheader("Wet/Dry Season Ratio")
        wet_yearly = season_yearly[season_yearly['Season_Type'] == 'Wet'].set_index('YEAR')['PRECTOTCORR']
        dry_yearly = season_yearly[season_yearly['Season_Type'] == 'Dry'].set_index('YEAR')['PRECTOTCORR']
        ratio = (wet_yearly / dry_yearly.replace(0, 0.01)).reset_index()
        ratio.columns = ['YEAR', 'Ratio']

        fig = px.scatter(ratio, x='YEAR', y='Ratio', trendline='ols',
                        title='Wet/Dry Season Rainfall Ratio (higher = more contrast)',
                        labels={'Ratio': 'Wet:Dry Ratio'})
        fig.update_layout(height=350)
        st.plotly_chart(fig, use_container_width=True)

        st.markdown("**Interpretation:** An increasing ratio means the wet season is getting "
                   "relatively wetter compared to the dry season — a sign of more extreme "
                   "seasonal contrast, which affects water harvesting planning.")


st.sidebar.markdown("---")
st.sidebar.caption("BMS Institute of Technology & Management")
st.sidebar.caption("Dept. of Civil Engineering")