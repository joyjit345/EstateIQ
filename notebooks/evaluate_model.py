
import os
import joblib
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ==========================================
# 1. SET PROJECT PATHS
# ==========================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH = os.path.join(
    BASE_DIR, "dataset", "processed", "kolkata_cleaned.csv"
)

MODEL_PATH = os.path.join(
    BASE_DIR, "ml", "saved_models", "xgboost.joblib"
)

REPORT_DIR = os.path.join(BASE_DIR, "reports")
FIGURE_DIR = os.path.join(REPORT_DIR, "figures")

os.makedirs(FIGURE_DIR, exist_ok=True)


# ==========================================
# 2. LOAD DATA AND SAVED MODEL
# ==========================================

df = pd.read_csv(DATA_PATH)

model = joblib.load(MODEL_PATH)

features = [
    "Location",
    "Property_Type",
    "Configuration",
    "Total_Area",
    "Baths",
    "Balcony"
]

X = df[features]
y = df["Price_INR"]


# ==========================================
# 3. RECREATE THE SAME TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)


# ==========================================
# 4. GENERATE PREDICTIONS
# ==========================================

predictions = model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)

rmse = np.sqrt(
    mean_squared_error(y_test, predictions)
)

r2 = r2_score(y_test, predictions)

print("\n========== XGBOOST EVALUATION ==========")

print(f"MAE:  Rs. {mae:,.2f}")
print(f"RMSE: Rs. {rmse:,.2f}")
print(f"R2 Score: {r2:.4f}")


# ==========================================
# 5. CREATE PREDICTION DATAFRAME
# ==========================================

evaluation = X_test.copy()

evaluation["Actual_Price"] = y_test.values
evaluation["Predicted_Price"] = predictions

evaluation["Error"] = (
    evaluation["Actual_Price"]
    - evaluation["Predicted_Price"]
)

evaluation["Absolute_Error"] = (
    evaluation["Error"].abs()
)

evaluation["Absolute_Percentage_Error"] = (
    evaluation["Absolute_Error"]
    / evaluation["Actual_Price"]
) * 100


# ==========================================
# 6. DISPLAY SAMPLE PREDICTIONS
# ==========================================

print("\n========== SAMPLE PREDICTIONS ==========")

print(
    evaluation[
        [
            "Location",
            "Configuration",
            "Total_Area",
            "Actual_Price",
            "Predicted_Price",
            "Absolute_Error"
        ]
    ].head(10).to_string(index=False)
)


# ==========================================
# 7. FIND LARGEST PREDICTION ERRORS
# ==========================================

print("\n========== TOP 10 LARGEST ERRORS ==========")

largest_errors = evaluation.nlargest(
    10, "Absolute_Error"
)

print(
    largest_errors[
        [
            "Location",
            "Configuration",
            "Actual_Price",
            "Predicted_Price",
            "Absolute_Error"
        ]
    ].to_string(index=False)
)


# ==========================================
# 8. PRICE RANGE ERROR ANALYSIS
# ==========================================

evaluation["Price_Range"] = pd.cut(
    evaluation["Actual_Price"],
    bins=[0, 3_000_000, 5_000_000, 10_000_000, np.inf],
    labels=[
        "Below 30 Lakh",
        "30-50 Lakh",
        "50 Lakh-1 Crore",
        "Above 1 Crore"
    ]
)

range_analysis = evaluation.groupby(
    "Price_Range",
    observed=True
).agg(
    Listing_Count=("Actual_Price", "count"),
    Mean_Absolute_Error=("Absolute_Error", "mean"),
    Median_Absolute_Error=("Absolute_Error", "median")
).reset_index()

print("\n========== ERROR BY PRICE RANGE ==========")

print(range_analysis.to_string(index=False))


# ==========================================
# 9. SAVE PREDICTIONS
# ==========================================

prediction_path = os.path.join(
    REPORT_DIR,
    "xgboost_predictions.csv"
)

evaluation.to_csv(prediction_path, index=False)

print("\nPredictions saved:", prediction_path)


# ==========================================
# 10. ACTUAL VS PREDICTED PLOT
# ==========================================

sns.set_theme(style="whitegrid")

plt.figure(figsize=(9, 6))

plt.scatter(
    evaluation["Actual_Price"],
    evaluation["Predicted_Price"],
    alpha=0.6
)

minimum = min(
    evaluation["Actual_Price"].min(),
    evaluation["Predicted_Price"].min()
)

maximum = max(
    evaluation["Actual_Price"].max(),
    evaluation["Predicted_Price"].max()
)

plt.plot(
    [minimum, maximum],
    [minimum, maximum],
    linestyle="--"
)

plt.xlabel("Actual Price (INR)")
plt.ylabel("Predicted Price (INR)")
plt.title("XGBoost: Actual vs Predicted Prices")

plt.tight_layout()

plt.savefig(
    os.path.join(FIGURE_DIR, "08_actual_vs_predicted.png"),
    dpi=300
)

plt.close()


# ==========================================
# 11. RESIDUAL DISTRIBUTION
# ==========================================

plt.figure(figsize=(9, 6))

sns.histplot(
    evaluation["Error"],
    bins=30,
    kde=True
)

plt.xlabel("Prediction Error (INR)")
plt.title("XGBoost Residual Distribution")

plt.tight_layout()

plt.savefig(
    os.path.join(FIGURE_DIR, "09_residual_distribution.png"),
    dpi=300
)

plt.close()


# ==========================================
# 12. ABSOLUTE ERROR DISTRIBUTION
# ==========================================

plt.figure(figsize=(9, 6))

sns.histplot(
    evaluation["Absolute_Error"],
    bins=30,
    kde=True
)

plt.xlabel("Absolute Prediction Error (INR)")
plt.title("XGBoost Absolute Error Distribution")

plt.tight_layout()

plt.savefig(
    os.path.join(FIGURE_DIR, "10_absolute_error_distribution.png"),
    dpi=300
)

plt.close()


print("\n========== EVALUATION COMPLETED ==========")
print("Diagnostic charts saved inside reports/figures/")

