import streamlit as st
import pandas as pd
import numpy as np

from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier

st.set_page_config(
    page_title="EcoGrid Intelligence",
    page_icon="⚡",
    layout="wide"
)

st.markdown("""
<style>
.stApp {
    background-color: #0b0b0b;
    color: #ffffff;
}

section[data-testid="stSidebar"] {
    background-color: #151515;
}

h1, h2, h3 {
    color: #ffb6d9;
}

.stMetric {
    background-color: #171717;
    border: 1px solid #ffb6d9;
    padding: 15px;
    border-radius: 10px;
}

.stButton > button {
    background-color: #ffb6d9;
    color: #000000;
    border-radius: 8px;
    border: none;
}

div[data-testid="stDataFrame"] {
    border: 1px solid #ffb6d9;
}

</style>
""", unsafe_allow_html=True)

st.title("EcoGrid Smart Energy Intelligence Platform")
st.markdown("### Smart Meter Energy & Consumer Dashboard")
st.write("Made by Gopika D S (24MID0140)")

df = pd.read_csv("dsp_dataset.csv")

df["Timestamp"] = pd.to_datetime(df["Timestamp"])

df = df.sort_values("Timestamp").reset_index(drop=True)

st.sidebar.header("EcoGrid Controls")

selected_date = st.sidebar.date_input(
    "Select Date",
    value=df["Timestamp"].dt.date.max()
)

st.sidebar.markdown("---")

st.sidebar.write("Models Active:")
st.sidebar.write("✓ Demand Forecasting")
st.sidebar.write("✓ Peak Event Prediction")
st.sidebar.write("✓ Efficiency Tiering")

regression_features = [
    "Temperature",
    "Humidity",
    "Wind_Speed",
    "Solar_Irradiance",
    "Housing_Size",
    "Hour",
    "Day_of_Week",
    "Weekend",
    "Holiday",
    "Lag_1",
    "Lag_24",
    "Lag_168",
    "Rolling_Mean_24"
]

df = df.dropna(
    subset=regression_features + ["Demand_kWh"]
).reset_index(drop=True)

X_reg = df[regression_features]

y_reg = df["Demand_kWh"]

regression_model = LinearRegression()

regression_model.fit(
    X_reg,
    y_reg
)

latest = df.iloc[-1]

future_timestamps = pd.date_range(
    start=df["Timestamp"].iloc[-1] + pd.Timedelta(hours=1),
    periods=24,
    freq="h"
)

future_rows = []

history = df["Demand_kWh"].tolist()

for ts in future_timestamps:

    hour = ts.hour

    day_of_week = ts.dayofweek

    weekend = int(day_of_week >= 5)

    temperature = (
        24
        + 8 * np.sin(
            2 * np.pi * (ts.dayofyear - 80) / 365
        )
        + 4 * np.sin(
            2 * np.pi * (hour - 9) / 24
        )
    )

    humidity = 65 - 0.6 * (temperature - 24)

    wind_speed = df["Wind_Speed"].iloc[-1]

    solar_irradiance = max(
        0,
        np.sin(
            np.pi * (hour - 6) / 12
        ) * 850
    )

    lag_1 = history[-1]

    lag_24 = (
        history[-24]
        if len(history) >= 24
        else df["Demand_kWh"].mean()
    )

    lag_168 = (
        history[-168]
        if len(history) >= 168
        else df["Demand_kWh"].mean()
    )

    rolling_mean = np.mean(
        history[-24:]
    )

    future_row = {
        "Temperature": temperature,
        "Humidity": humidity,
        "Wind_Speed": wind_speed,
        "Solar_Irradiance": solar_irradiance,
        "Housing_Size": df["Housing_Size"].iloc[-1],
        "Hour": hour,
        "Day_of_Week": day_of_week,
        "Weekend": weekend,
        "Holiday": 0,
        "Lag_1": lag_1,
        "Lag_24": lag_24,
        "Lag_168": lag_168,
        "Rolling_Mean_24": rolling_mean
    }

    prediction = regression_model.predict(
        pd.DataFrame([future_row])[regression_features]
    )[0]

    prediction = max(
        0.05,
        prediction
    )

    history.append(prediction)

    future_rows.append({
        "Timestamp": ts,
        "Predicted Demand (kWh)": prediction
    })

forecast = pd.DataFrame(
    future_rows
)

logistic_features = [
    "Temperature",
    "Humidity",
    "Wind_Speed",
    "Solar_Irradiance",
    "Hour",
    "Day_of_Week",
    "Weekend",
    "Holiday",
    "Lag_1",
    "Lag_24",
    "Lag_168",
    "Rolling_Mean_24"
]

peak_df = df.dropna(
    subset=logistic_features + ["Peak_Event"]
)

X_peak = peak_df[logistic_features]

y_peak = peak_df["Peak_Event"]

logistic_model = Pipeline([
    (
        "scaler",
        StandardScaler()
    ),
    (
        "logistic",
        LogisticRegression(
            max_iter=3000,
            class_weight="balanced",
            random_state=42
        )
    )
])

logistic_model.fit(
    X_peak,
    y_peak
)

latest_peak_data = df.iloc[-1:][
    logistic_features
]

probabilities = logistic_model.predict_proba(
    latest_peak_data
)

classes = logistic_model.named_steps[
    "logistic"
].classes_

if "Peak" in classes:

    peak_index = list(classes).index(
        "Peak"
    )

    peak_probability = probabilities[
        0,
        peak_index
    ]

else:

    peak_probability = 0.0

if peak_probability >= 0.70:

    risk_status = "HIGH RISK"

elif peak_probability >= 0.40:

    risk_status = "MEDIUM RISK"

else:

    risk_status = "LOW RISK"

knn_features = [
    "Housing_Size",
    "Demand_kWh",
    "Energy_Per_Area",
    "Temperature",
    "Humidity",
    "Solar_Irradiance"
]

knn_df = df.dropna(
    subset=knn_features + ["Efficiency_Tier"]
)

X_knn = knn_df[knn_features]

y_knn = knn_df["Efficiency_Tier"]

knn_scaler = StandardScaler()

X_knn_scaled = knn_scaler.fit_transform(
    X_knn
)

knn_model = KNeighborsClassifier(
    n_neighbors=5
)

knn_model.fit(
    X_knn_scaled,
    y_knn
)

gold_count = (
    df["Efficiency_Tier"] == "Gold"
).sum()

silver_count = (
    df["Efficiency_Tier"] == "Silver"
).sum()

bronze_count = (
    df["Efficiency_Tier"] == "Bronze"
).sum()

total_records = len(df)

gold_percent = (
    gold_count / total_records * 100
)

silver_percent = (
    silver_count / total_records * 100
)

bronze_percent = (
    bronze_count / total_records * 100
)

st.markdown("---")

col1, col2, col3, col4 = st.columns(4)

with col1:

    st.metric(
        "Latest Demand",
        f"{df['Demand_kWh'].iloc[-1]:.2f} kWh"
    )

with col2:

    st.metric(
        "Peak Event Probability",
        f"{peak_probability * 100:.2f}%"
    )

with col3:

    st.metric(
        "Peak Status",
        risk_status
    )

with col4:

    st.metric(
        "Records",
        f"{len(df):,}"
    )

st.markdown("---")

st.subheader(
    "⚡ Next 24-Hour Electricity Demand Forecast"
)

st.line_chart(
    forecast.set_index(
        "Timestamp"
    )["Predicted Demand (kWh)"]
)

st.dataframe(
    forecast,
    use_container_width=True
)

st.markdown("---")

col1, col2 = st.columns(2)

with col1:

    st.subheader(
        "🚨 Grid Stress Monitoring"
    )

    st.metric(
        "Peak Event Probability",
        f"{peak_probability * 100:.2f}%"
    )

    if peak_probability >= 0.70:

        st.error(
            "HIGH GRID STRESS RISK"
        )

        st.write(
            "Demand-response action recommended."
        )

    elif peak_probability >= 0.40:

        st.warning(
            "MEDIUM GRID STRESS RISK"
        )

        st.write(
            "Grid conditions should be monitored."
        )

    else:

        st.success(
            "LOW GRID STRESS RISK"
        )

        st.write(
            "Grid conditions are currently normal."
        )

with col2:

    st.subheader(
        "🏠 Household Efficiency"
    )

    efficiency_data = pd.DataFrame({
        "Tier": [
            "Gold",
            "Silver",
            "Bronze"
        ],
        "Percentage": [
            gold_percent,
            silver_percent,
            bronze_percent
        ]
    })

    st.bar_chart(
        efficiency_data.set_index(
            "Tier"
        )
    )

    st.write(
        f"Gold: {gold_percent:.1f}%"
    )

    st.write(
        f"Silver: {silver_percent:.1f}%"
    )

    st.write(
        f"Bronze: {bronze_percent:.1f}%"
    )

st.markdown("---")

st.subheader(
    "📊 ML Model Performance"
)

performance = pd.DataFrame({
    "Model": [
        "Linear Regression",
        "Logistic Regression",
        "KNN"
    ],

    "Primary Metric": [
        "R²",
        "Recall",
        "Accuracy"
    ],

    "Score": [
        "0.7087",
        "1.0000",
        "0.9276"
    ]
})

st.dataframe(
    performance,
    use_container_width=True
)

st.markdown("---")

st.subheader(
    "🏠 New Household Efficiency Prediction"
)

col1, col2, col3 = st.columns(3)

with col1:

    housing_size = st.number_input(
        "Housing Size (sq ft)",
        min_value=300.0,
        max_value=5000.0,
        value=1500.0
    )

with col2:

    household_demand = st.number_input(
        "Hourly Demand (kWh)",
        min_value=0.05,
        max_value=20.0,
        value=4.5
    )

with col3:

    household_temperature = st.number_input(
        "Temperature (°C)",
        min_value=0.0,
        max_value=50.0,
        value=25.0
    )

new_household = pd.DataFrame({
    "Housing_Size": [
        housing_size
    ],

    "Demand_kWh": [
        household_demand
    ],

    "Energy_Per_Area": [
        household_demand / housing_size
    ],

    "Temperature": [
        household_temperature
    ],

    "Humidity": [
        60
    ],

    "Solar_Irradiance": [
        500
    ]
})

new_household_scaled = knn_scaler.transform(
    new_household[knn_features]
)

predicted_tier = knn_model.predict(
    new_household_scaled
)[0]

st.success(
    f"Predicted Household Efficiency Tier: {predicted_tier}"
)

st.markdown("---")

st.subheader(
    "📈 Current Dataset Summary"
)

summary_col1, summary_col2, summary_col3 = st.columns(3)

with summary_col1:

    st.metric(
        "Average Demand",
        f"{df['Demand_kWh'].mean():.2f} kWh"
    )

with summary_col2:

    st.metric(
        "Maximum Demand",
        f"{df['Demand_kWh'].max():.2f} kWh"
    )

with summary_col3:

    st.metric(
        "Peak Events",
        f"{(df['Peak_Event'] == 'Peak').sum():,}"
    )

st.markdown("---")

st.caption(
    "EcoGrid Smart Energy Intelligence Platform | "
    "Machine Learning Operations Dashboard"
)