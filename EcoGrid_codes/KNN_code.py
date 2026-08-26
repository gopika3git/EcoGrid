import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

print("EcoGrid - KNN Energy Efficiency Classification")

# Load dataset
df = pd.read_csv("dsp_dataset.csv")

# Features
features = [
    "Housing_Size",
    "Demand_kWh",
    "Energy_Per_Area",
    "Temperature",
    "Humidity",
    "Solar_Irradiance"
]

# Remove missing values
df = df.dropna(
    subset=features + ["Efficiency_Tier"]
)

X = df[features]
y = df["Efficiency_Tier"]

print("\nDataset Information")
print("-------------------")
print("Total records:", len(df))
print("Gold:", (y == "Gold").sum())
print("Silver:", (y == "Silver").sum())
print("Bronze:", (y == "Bronze").sum())

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training records:", len(X_train))
print("Testing records :", len(X_test))

# Feature scaling
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# KNN model
model = KNeighborsClassifier(
    n_neighbors=5
)

model.fit(
    X_train_scaled,
    y_train
)

# Predictions
y_pred = model.predict(X_test_scaled)

# Evaluation
accuracy = accuracy_score(
    y_test,
    y_pred
)

precision = precision_score(
    y_test,
    y_pred,
    average="weighted",
    zero_division=0
)

recall = recall_score(
    y_test,
    y_pred,
    average="weighted",
    zero_division=0
)

f1 = f1_score(
    y_test,
    y_pred,
    average="weighted",
    zero_division=0
)

print("\nModel Evaluation")
print("----------------")
print(f"Accuracy : {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall   : {recall:.4f}")
print(f"F1 Score : {f1:.4f}")

# Classification report
print("\nClassification Report")
print("---------------------")

print(
    classification_report(
        y_test,
        y_pred,
        labels=["Gold", "Silver", "Bronze"],
        zero_division=0
    )
)

# Confusion matrix
cm = confusion_matrix(
    y_test,
    y_pred,
    labels=["Gold", "Silver", "Bronze"]
)

print("\nConfusion Matrix")
print(cm)

# Sample predictions
sample_results = pd.DataFrame({
    "Actual_Tier": y_test.values[:10],
    "Predicted_Tier": y_pred[:10]
})

print("\nSample Efficiency Predictions:")
print(sample_results)

# Save predictions
sample_results.to_csv(
    "ecogrid_efficiency_predictions.csv",
    index=False
)

print("\nEfficiency prediction results saved as:")
print("ecogrid_efficiency_predictions.csv")

# New household prediction
housing_size = 132.5
demand = 2.5
temperature = 25
humidity = 60
solar_irradiance = 500

new_household = pd.DataFrame({
    "Housing_Size": [housing_size],
    "Demand_kWh": [demand],
    "Energy_Per_Area": [demand / housing_size],
    "Temperature": [temperature],
    "Humidity": [humidity],
    "Solar_Irradiance": [solar_irradiance]
})

new_scaled = scaler.transform(
    new_household[features]
)

new_prediction = model.predict(
    new_scaled
)[0]

print("\nNew Household Classification")
print("----------------------------")
print(f"Housing Size: {housing_size} m²")
print(f"Demand: {demand} kWh")
print(f"Energy Per Area: {demand / housing_size:.5f}")
print(f"Predicted Efficiency Tier: {new_prediction}")

print("Completed by: Gopika D S - 24MID0140")

# Plot confusion matrix
plt.figure(figsize=(7, 6))

plt.imshow(cm)

plt.title(
    "EcoGrid Energy Efficiency Tier Confusion Matrix"
)

plt.xlabel("Predicted Label")
plt.ylabel("True Label")

plt.xticks(
    [0, 1, 2],
    ["Gold", "Silver", "Bronze"]
)

plt.yticks(
    [0, 1, 2],
    ["Gold", "Silver", "Bronze"]
)

for i in range(3):
    for j in range(3):
        plt.text(
            j,
            i,
            cm[i, j],
            ha="center",
            va="center"
        )

plt.colorbar()
plt.tight_layout()
plt.show()
