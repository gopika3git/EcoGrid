"""
Synthetic Smart-Meter Energy Demand Dataset Generator
Generates 8,000 hourly records and removes rows without
required lag/rolling history, leaving 7,832 usable records.
"""

import numpy as np
import pandas as pd

SEED = 42
rng = np.random.default_rng(SEED)
N_RAW = 8000

start = pd.Timestamp("2025-01-01 00:00:00")
timestamps = pd.date_range(start=start, periods=N_RAW, freq="h")
df = pd.DataFrame({"Timestamp": timestamps})

df["Hour"] = df["Timestamp"].dt.hour
df["Day_of_Week"] = df["Timestamp"].dt.dayofweek
df["Month"] = df["Timestamp"].dt.month
df["Weekend"] = (df["Day_of_Week"] >= 5).astype(int)

holiday_dates = pd.to_datetime([
    "2025-01-01", "2025-01-14", "2025-01-26", "2025-03-14",
    "2025-03-31", "2025-04-14", "2025-05-01", "2025-08-15",
    "2025-10-02", "2025-10-20", "2025-11-01", "2025-12-25"
])

df["Holiday"] = df["Timestamp"].dt.normalize().isin(holiday_dates).astype(int)

day_of_year = df["Timestamp"].dt.dayofyear.values
hour = df["Hour"].values

seasonal_temp = 24 + 8 * np.sin(2 * np.pi * (day_of_year - 80) / 365)
diurnal_temp = 4 * np.sin(2 * np.pi * (hour - 9) / 24)

df["Temperature"] = np.round(
    seasonal_temp + diurnal_temp + rng.normal(0, 1.5, N_RAW), 2
)

df["Humidity"] = np.round(
    np.clip(
        65 - 0.6 * (df["Temperature"] - 24) + rng.normal(0, 6, N_RAW),
        20, 100
    ), 2
)

df["Wind_Speed"] = np.round(
    np.clip(rng.gamma(2.0, 2.2, N_RAW), 0, None), 2
)

solar_curve = np.clip(np.sin(np.pi * (hour - 6) / 12), 0, None)
seasonal_solar_scale = 1 + 0.3 * np.sin(
    2 * np.pi * (day_of_year - 172) / 365
)

df["Solar_Irradiance"] = np.round(
    np.clip(
        solar_curve * 850 * seasonal_solar_scale + rng.normal(0, 25, N_RAW),
        0, None
    ), 2
)

df["Housing_Size"] = 132.5
df["Heating_Type"] = "Electric"

diurnal_demand = (
    0.9 * np.exp(-((hour - 8) ** 2) / (2 * 2.2 ** 2)) +
    1.4 * np.exp(-((hour - 19) ** 2) / (2 * 2.5 ** 2)) +
    0.35
)

weekend_boost = df["Weekend"].values * 0.15
holiday_boost = df["Holiday"].values * 0.25

temp_dev = np.abs(df["Temperature"].values - 22)

heating_multiplier = np.select(
    [
        df["Heating_Type"].values == "Electric",
        df["Heating_Type"].values == "Gas",
        df["Heating_Type"].values == "Heat_Pump",
        df["Heating_Type"].values == "None"
    ],
    [1.6, 0.5, 1.1, 0.7]
)

weather_load = 0.05 * temp_dev * heating_multiplier

size_effect = df["Housing_Size"].values / 140.0
size_effect *= rng.normal(1.0, 0.05, N_RAW)

base_demand = (
    diurnal_demand +
    weekend_boost +
    holiday_boost +
    weather_load
) * size_effect

df["Demand_kWh"] = np.round(
    np.clip(base_demand + rng.normal(0, 0.12, N_RAW), 0.05, None), 3
)

for lag in [1, 24, 168]:
    df[f"Lag_{lag}"] = df["Demand_kWh"].shift(lag)

df["Rolling_Mean_24"] = (
    df["Demand_kWh"].shift(1)
    .rolling(24, min_periods=24)
    .mean()
)

df["Energy_Per_Area"] = np.round(
    df["Demand_kWh"] / df["Housing_Size"], 5
)

lag_cols = ["Lag_1", "Lag_24", "Lag_168", "Rolling_Mean_24"]

before = len(df)
df_clean = df.dropna(subset=lag_cols).reset_index(drop=True)
after = len(df_clean)

target_peak_share = 0.103
lo, hi = 1.0, 3.0

for _ in range(40):
    mid = (lo + hi) / 2
    share = (
        df_clean["Demand_kWh"] >
        df_clean["Rolling_Mean_24"] * mid
    ).mean()

    if share > target_peak_share:
        lo = mid
    else:
        hi = mid

best_mult = (lo + hi) / 2

df_clean["Peak_Event"] = np.where(
    df_clean["Demand_kWh"] >
    df_clean["Rolling_Mean_24"] * best_mult,
    "Peak",
    "Normal"
)

n_total = len(df_clean)
n_gold = round(n_total * 0.40)
n_silver = round(n_total * 0.35)

order = df_clean["Energy_Per_Area"].sort_values().index
tier_labels = pd.Series(index=order, dtype=object)

tier_labels.iloc[:n_gold] = "Gold"
tier_labels.iloc[n_gold:n_gold + n_silver] = "Silver"
tier_labels.iloc[n_gold + n_silver:] = "Bronze"

df_clean["Efficiency_Tier"] = tier_labels.reindex(df_clean.index)

final_cols = [
    "Timestamp",
    "Demand_kWh", "Lag_1", "Lag_24", "Lag_168",
    "Temperature", "Humidity", "Wind_Speed", "Solar_Irradiance",
    "Hour", "Day_of_Week", "Month", "Weekend", "Holiday",
    "Housing_Size", "Heating_Type",
    "Rolling_Mean_24", "Energy_Per_Area",
    "Peak_Event", "Efficiency_Tier"
]

df_clean = df_clean[final_cols]

out_path = "/mnt/user-data/outputs/smart_meter_demand_dataset.csv"
df_clean.to_csv(out_path, index=False)

print("Raw records generated:", before)
print("Records dropped:", before - after)
print("Usable records:", after)
print("Dataset shape:", df_clean.shape)
print("\nPeak Event distribution:")
print(df_clean["Peak_Event"].value_counts())
print("\nEfficiency Tier distribution:")
print(df_clean["Efficiency_Tier"].value_counts())
print("\nFirst 3 records:")
print(df_clean.head(3).to_string())
