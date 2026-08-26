import pandas as pd
import numpy as np

# Load dataset
df = pd.read_csv("smart_meter_demand_dataset.csv")

# Convert timestamp
df["Timestamp"] = pd.to_datetime(df["Timestamp"])

# Sort chronologically
df = df.sort_values("Timestamp").reset_index(drop=True)

# 1. Calendar features
df["Hour"] = df["Timestamp"].dt.hour
df["Day_of_Week"] = df["Timestamp"].dt.dayofweek
df["Month"] = df["Timestamp"].dt.month
df["Weekend"] = (df["Day_of_Week"] >= 5).astype(int)

# 2. Lag features
df["Lag_1"] = df["Demand_kWh"].shift(1)
df["Lag_24"] = df["Demand_kWh"].shift(24)
df["Lag_168"] = df["Demand_kWh"].shift(168)

# 3. Rolling demand feature
df["Rolling_Mean_24"] = (
    df["Demand_kWh"]
    .shift(1)
    .rolling(window=24)
    .mean()
)

# 4. Energy efficiency feature
df["Energy_Per_Area"] = (
    df["Demand_kWh"] / df["Housing_Size"]
)

# 5. Peak-event feature
df["Peak_Event"] = np.where(
    df["Demand_kWh"] >
    df["Rolling_Mean_24"] * 1.5,
    "Peak",
    "Normal"
)

# 6. Efficiency tier
df["Efficiency_Tier"] = pd.qcut(
    df["Energy_Per_Area"],
    q=3,
    labels=["Gold", "Silver", "Bronze"]
)

# Remove rows created with missing lag/rolling values
df = df.dropna().reset_index(drop=True)

# Save engineered dataset
df.to_csv("smart_meter_engineered.csv", index=False)

print("Feature engineering completed.")
print("Final dataset shape:", df.shape)
print("\nColumns:")
print(df.columns.tolist())
