import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

print("EcoGrid - Linear Regression Demand Forecasting")

# Load 8,000-record smart-meter dataset
df = pd.read_csv("dsp_dataset.csv")

# Convert timestamp
df["Timestamp"] = pd.to_datetime(df["Timestamp"])

# Sort data chronologically
df = df.sort_values("Timestamp").reset_index(drop=True)

# Features used for demand forecasting
features = [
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

# Remove rows with missing values
df = df.dropna(subset=features + ["Demand_kWh"])

X = df[features]
y = df["Demand_kWh"]

# Time-based 80:20 split
split = int(len(df) * 0.80)

X_train = X.iloc[:split]
X_test = X.iloc[split:]

y_train = y.iloc[:split]
y_test = y.iloc[split:]

print("\nDataset Information")
print("-------------------")
print("Total records :", len(df))
print("Training records:", len(X_train))
print("Testing records :", len(X_test))

# Create Linear Regression model
model = LinearRegression()

# Train model
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Evaluation
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print("\nModel Evaluation")
print("----------------")
print(f"MAE : {mae:.4f}")
print(f"RMSE: {rmse:.4f}")
print(f"R2  : {r2:.4f}")

# Sample predictions
results = pd.DataFrame({
    "Actual_Demand": y_test.values[:10],
    "Predicted_Demand": y_pred[:10]
})

print("\nSample Predictions:")
print(results)

print("Completed by: Gopika D S 24MID0140")

# Plot actual vs predicted demand
plt.figure(figsize=(12, 6))

plt.plot(
    y_test.values[:100],
    label="Actual Demand"
)

plt.plot(
    y_pred[:100],
    label="Predicted Demand"
)

plt.title("EcoGrid Electricity Demand Forecast")
plt.xlabel("Hour")
plt.ylabel("Demand (kWh)")
plt.legend()
plt.tight_layout()
plt.show()


