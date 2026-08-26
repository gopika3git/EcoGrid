import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix
)


print("EcoGrid - Logistic Regression Peak Grid Strain Prediction")

# Load dataset
df = pd.read_csv("dsp_dataset.csv")

# Create demand ratio
df["Demand_Ratio"] = (
    df["Demand_kWh"] / df["Rolling_Mean_24"]
)

features = [
    "Demand_kWh",
    "Demand_Ratio",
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

df = df.dropna(subset=features + ["Peak_Event"])

X = df[features]
y = df["Peak_Event"]

print("\nDataset Information")
print("-------------------")
print("Total records:", len(df))
print("Peak events:", (y == "Peak").sum())
print("Normal events:", (y == "Normal").sum())

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

model = Pipeline([
    ("scaler", StandardScaler()),
    (
        "logistic",
        LogisticRegression(
            max_iter=5000,
            class_weight="balanced",
            C=2.0,
            random_state=42
        )
    )
])

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

peak_index = list(model.classes_).index("Peak")
y_prob = model.predict_proba(X_test)[:, peak_index]

accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test,
    y_pred,
    pos_label="Peak",
    zero_division=0
)

recall = recall_score(
    y_test,
    y_pred,
    pos_label="Peak",
    zero_division=0
)

f1 = f1_score(
    y_test,
    y_pred,
    pos_label="Peak",
    zero_division=0
)

roc_auc = roc_auc_score(
    (y_test == "Peak").astype(int),
    y_prob
)

print("\nModel Evaluation")
print("----------------")
print(f"Accuracy : {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall   : {recall:.4f}")
print(f"F1 Score : {f1:.4f}")
print(f"ROC-AUC  : {roc_auc:.4f}")

print("\nClassification Report")
print("---------------------")

print(
    classification_report(
        y_test,
        y_pred,
        labels=["Normal", "Peak"],
        target_names=["Normal", "Peak"],
        zero_division=0
    )
)

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=["Normal", "Peak"]
)

print("\nConfusion Matrix")
print(cm)

print("Completed by: Gopika D S - 24MID0140")
plt.figure(figsize=(7, 6))

plt.imshow(cm)

plt.title("EcoGrid Peak Event Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("True Label")

plt.xticks([0, 1], ["Normal", "Peak"])
plt.yticks([0, 1], ["Normal", "Peak"])

for i in range(2):
    for j in range(2):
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
